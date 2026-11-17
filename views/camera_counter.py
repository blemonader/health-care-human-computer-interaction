# -*- coding: utf-8 -*-
"""
抬手动作计数助手 —— 主项目页面模块
=================================
从 archives/camera_test.py 提取核心逻辑，适配主项目 render 函数风格。

技术要点：
  - MediaPipe 1.x tasks API（PoseLandmarker IMAGE 模式）
  - streamlit-webrtc + video_frame_callback
  - 方案 C：callback 里只读写普通 dict + Lock，不碰 st.session_state
    （根因：worker thread 里访问 st.session_state 会触发 Streamlit
     Runtime 内部锁竞争，导致 WebRTC 管道卡死、画面定格）
  - Frame skip：每 3 帧只跑 1 次 MediaPipe，其他帧复用上一次的骨架

依赖：streamlit, streamlit-webrtc, opencv-python, mediapipe 1.x, numpy
"""

import urllib.request
import os
import time
from threading import Lock

import cv2
import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoHTMLAttributes

from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import mediapipe as mp

# ============================================================
# 模块级初始化（import 此模块时触发，只做一次）
# ============================================================
_HERE = os.path.dirname(os.path.abspath(__file__))          # views/
_PROJECT_ROOT = os.path.dirname(_HERE)                      # 项目根

# ---------- Pose 模型（.task 文件，放在项目根，首次运行自动下载） ----------
_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/latest/"
    "pose_landmarker_lite.task"
)
_TASK_LOCAL = os.path.join(_PROJECT_ROOT, "pose_landmarker_lite.task")


def _ensure_pose_task():
    """确保 pose landmarker .task 文件本地存在，不存在就下载。"""
    if not os.path.exists(_TASK_LOCAL):
        st.info(f"首次运行，正在下载 Pose 模型（~5MB）到 {_TASK_LOCAL} ...")
        urllib.request.urlretrieve(_TASK_URL, _TASK_LOCAL)
        st.success("下载完成")


# 注意：MediaPipe 初始化放在函数内部（render_camera_counter_page 里），
# 这样 st.info 下载提示才能正常显示
# 模块级只做常量定义，不调用 st.xxx

# ---------- MediaPipe 17 点索引 ----------
IDX_L_SHOULDER = 11
IDX_R_SHOULDER = 12
IDX_L_WRIST = 15
IDX_R_WRIST = 16
IDX_L_HIP = 23
IDX_R_HIP = 24

# 骨架连接（1.x 没了 drawing_utils.POSE_CONNECTIONS，自己定义）
POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15),          # 左臂
    (12, 14), (14, 16),                     # 右臂
    (11, 23), (12, 24), (23, 24),           # 躯干
    (23, 25), (25, 27), (27, 29), (29, 31), # 左腿
    (24, 26), (26, 28), (28, 30), (30, 32), # 右腿
]

# ---------- Frame skip 常量 ----------
FRAME_SKIP = 3


# ============================================================
# 视觉辅助函数（纯函数，没有副作用）
# ============================================================
def _is_hand_raised(lm, shoulder_idx, wrist_idx, hip_idx):
    """判断某一侧手是否举起（手腕 y 显著低于肩膀 y）。
    返回 (raised bool, threshold float, diff float)。
    """
    shoulder = lm[shoulder_idx]
    wrist = lm[wrist_idx]
    hip = lm[hip_idx]

    if shoulder.visibility < 0.3 or wrist.visibility < 0.3 or hip.visibility < 0.3:
        return False, None, None

    shoulder_to_hip = abs(shoulder.y - hip.y)
    threshold = shoulder_to_hip * 0.3
    diff = wrist.y - shoulder.y

    return diff < -threshold, threshold, diff


def _draw_skeleton(img, landmarks_norm):
    """在 BGR 图上画骨架连线 + 关键点。"""
    h, w, _ = img.shape
    for i, j in POSE_CONNECTIONS:
        if i >= len(landmarks_norm) or j >= len(landmarks_norm):
            continue
        li, lj = landmarks_norm[i], landmarks_norm[j]
        if li.visibility < 0.3 or lj.visibility < 0.3:
            continue
        pi = (int(li.x * w), int(li.y * h))
        pj = (int(lj.x * w), int(lj.y * h))
        cv2.line(img, pi, pj, (255, 255, 0), 2, cv2.LINE_AA)
    for lm in landmarks_norm:
        if lm.visibility < 0.3:
            continue
        p = (int(lm.x * w), int(lm.y * h))
        cv2.circle(img, p, 4, (0, 255, 0), -1, cv2.LINE_AA)


def _draw_wrist_line(img, landmarks_norm, side):
    """抬手时在肩-腕之间画红色连线提示。side='L' / 'R'。"""
    h, w, _ = img.shape
    if side == "L":
        s_idx, w_idx = IDX_L_SHOULDER, IDX_L_WRIST
    else:
        s_idx, w_idx = IDX_R_SHOULDER, IDX_R_WRIST
    s = landmarks_norm[s_idx]
    wr = landmarks_norm[w_idx]
    if s.visibility < 0.3 or wr.visibility < 0.3:
        return
    cv2.line(
        img,
        (int(s.x * w), int(s.y * h)),
        (int(wr.x * w), int(wr.y * h)),
        (0, 0, 255), 4, cv2.LINE_AA,
    )


# ============================================================
# 主入口
# ============================================================
def render_camera_counter_page(user_type):
    """抬手动作计数助手页面（主项目路由入口）。

    参数：
        user_type: str - 当前身份（"老年" / "中年" / "学生" / "管理员"），
                        用于做文案差异化。
    """
    # ---------- 确保 Pose 模型文件存在 ----------
    _ensure_pose_task()

    # ---------- 初始化 PoseLandmarker（IMAGE 模式，每帧显式 detect） ----------
    base_options = python.BaseOptions(model_asset_path=_TASK_LOCAL)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    pose_detector = vision.PoseLandmarker.create_from_options(options)

    # ---------- 状态容器（方案 C：dict + Lock，callback 不碰 st.session_state） ----------
    _state_dict = {
        "counter": 0,
        "is_counting": False,
        "state": "DOWN",     # DOWN / UP
        "warnings": "",
    }
    _state_lock = Lock()

    # ---------- Frame skip 跨帧记忆 ----------
    _frame_count = 0
    _last_result = None

    # ============================================================
    # video_callback（闭包捕获上面的局部变量）
    # ============================================================
    def video_callback(frame):
        nonlocal _frame_count, _last_result

        img = frame.to_ndarray(format="bgr24")

        # ---------- Frame skip ----------
        _frame_count += 1
        run_mediapipe = (_frame_count % FRAME_SKIP == 0)

        if run_mediapipe:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            _last_result = pose_detector.detect(mp_img)

        annotated = img.copy()
        warning_text = ""
        hand_raised = False

        # ---------- 骨架 + 判断 ----------
        if _last_result is not None and _last_result.pose_landmarks:
            lm = _last_result.pose_landmarks[0]

            _draw_skeleton(annotated, lm)

            l_raised, _, _ = _is_hand_raised(
                lm, IDX_L_SHOULDER, IDX_L_WRIST, IDX_L_HIP,
            )
            r_raised, _, _ = _is_hand_raised(
                lm, IDX_R_SHOULDER, IDX_R_WRIST, IDX_R_HIP,
            )

            if l_raised or r_raised:
                hand_raised = True
                if l_raised:
                    _draw_wrist_line(annotated, lm, "L")
                if r_raised:
                    _draw_wrist_line(annotated, lm, "R")

            min_vis = min(
                lm[i].visibility for i in
                [IDX_L_SHOULDER, IDX_R_SHOULDER, IDX_L_WRIST, IDX_R_WRIST,
                 IDX_L_HIP, IDX_R_HIP]
            )
            if min_vis < 0.3:
                warning_text = "画面没看全您的身体，请让肩膀和手腕都进画面"
        else:
            warning_text = "画面里没看到您，请坐到摄像头前"

        # ---------- 状态机（只操作 _state_dict，不碰 st.session_state） ----------
        with _state_lock:
            _state_dict["warnings"] = warning_text

            if _state_dict["is_counting"] and not warning_text:
                current = _state_dict["state"]

                if current == "DOWN" and hand_raised:
                    _state_dict["state"] = "UP"
                    _state_dict["counter"] += 1
                elif current == "UP" and not hand_raised:
                    _state_dict["state"] = "DOWN"

        # ---------- overlay 大字（从 _state_dict 读） ----------
        h, w, _ = annotated.shape

        cv2.rectangle(annotated, (0, 0), (280, 100), (0, 0, 0), -1)
        cv2.putText(
            annotated, f"Count: {_state_dict['counter']}",
            (15, 68), cv2.FONT_HERSHEY_SIMPLEX, 1.7,
            (0, 255, 255), 3, cv2.LINE_AA,
        )

        state_color = (0, 255, 0) if _state_dict["state"] == "DOWN" else (0, 0, 255)
        state_text = "UP" if _state_dict["state"] == "UP" else "DOWN"
        cv2.rectangle(annotated, (w - 160, 0), (w, 55), (0, 0, 0), -1)
        cv2.putText(annotated, state_text, (w - 120, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, state_color, 3, cv2.LINE_AA)

        if warning_text:
            cv2.rectangle(annotated, (0, h - 60), (w, h), (0, 0, 200), -1)
            cv2.putText(annotated, warning_text, (20, h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)

        return frame.from_ndarray(annotated, format="bgr24")

    # ============================================================
    # Streamlit 界面
    # ============================================================
    st.title("抬手动作计数助手")
    st.caption(
        "站在摄像头前，手从放下到举起一次记 1 次。"
        "系统实时识别 17 个身体关键点判断手腕和肩膀的相对位置。"
    )

    st.markdown("**计数规则：**")
    st.markdown(
        "- 手从放下（DOWN）到举起（UP）计 **1 次**\n"
        "- 举起后保持不动不重复计数\n"
        "- 放下后才能触发下一次\n"
        "- 手腕必须显著高于肩膀（自适应身高阈值：肩-髋距离 × 30%）"
    )

    st.divider()

    # ---------- 控制按钮（操作 _state_dict） ----------
    c1, c2, c3, c4 = st.columns([1, 1, 1, 1])
    with c1:
        if st.button("开始计数", type="primary", use_container_width=True):
            with _state_lock:
                _state_dict["is_counting"] = True
                _state_dict["state"] = "DOWN"
            st.success("开始计数！")
    with c2:
        if st.button("暂停", use_container_width=True):
            with _state_lock:
                _state_dict["is_counting"] = False
            st.info("已暂停。")
    with c3:
        if st.button("撤销误计 (-1)", use_container_width=True):
            with _state_lock:
                _state_dict["counter"] = max(0, _state_dict["counter"] - 1)
            st.warning(f"撤销 1 次，当前计数 {_state_dict['counter']}")
    with c4:
        if st.button("补记漏计 (+1)", use_container_width=True):
            with _state_lock:
                _state_dict["counter"] += 1
            st.success(f"补记 1 次，当前计数 {_state_dict['counter']}")

    if st.button("全部清零", use_container_width=False):
        with _state_lock:
            _state_dict["counter"] = 0
            _state_dict["state"] = "DOWN"
            _state_dict["is_counting"] = False
        st.success("已清零。")

    st.divider()

    # ---------- 实时状态显示（st.empty() 容器 + 轮询刷新） ----------
    status_container = st.empty()
    warning_container = st.empty()

    st.divider()

    # ---------- 摄像头画面 ----------
    ctx = webrtc_streamer(
        key="camera_counter",
        video_frame_callback=video_callback,
        video_html_attrs=VideoHTMLAttributes(
            autoPlay=True,
            controls=False,
            style={"width": "100%"},
        ),
        rtc_configuration={
            "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}],
        },
    )

    # ---------- 轮询刷新：每 0.1 秒从 dict 读一次 ----------
    if ctx.state.playing:
        while ctx.state.playing:
            with _state_lock:
                counter = _state_dict["counter"]
                is_counting = _state_dict["is_counting"]
                state = _state_dict["state"]
                warnings = _state_dict["warnings"]

            with status_container.container():
                sc1, sc2, sc3 = st.columns(3)
                sc1.metric("当前计数", counter)
                sc2.metric("计数中？", "是" if is_counting else "否")
                sc3.metric("当前状态机", state)

            with warning_container.container():
                if warnings:
                    st.warning(f"⚠️ {warnings}")
                else:
                    st.empty()

            time.sleep(0.1)

    st.divider()

    # ---------- 技术说明（管理员默认展开，普通用户默认折叠） ----------
    default_expanded = (user_type == "管理员")
    with st.expander("技术说明", expanded=default_expanded):
        st.markdown(f"""
**视觉模型**：MediaPipe Pose（Lite 版），17 个身体关键点，CPU 可跑。

**定格修复（技术细节）**
- 根因：`video_callback` 跑在独立 worker thread，直接读写 `st.session_state`
  会触发 Streamlit Runtime 内部锁竞争，导致 WebRTC 管道卡死。
- 修复：callback 里只读写普通 `dict` + `threading.Lock`，主线程轮询刷新 UI。

**Frame skip：每 {FRAME_SKIP} 帧只跑 1 次 MediaPipe**
- Pose 模型 CPU 单帧约 60-80ms，跳过中间帧让回调平均 ~20ms
- 骨架每 {FRAME_SKIP} 帧更新一次，视觉上连贯

**状态机**
```
DOWN ──(检测到手举起)──▶ UP   counter += 1
UP   ──(检测到手放下)──▶ DOWN  允许下一次
保持状态不动 → 不触发计数
```
""")
