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

        cv2.rectangle(annotated, (0, 0), (320, 100), (0, 0, 0), -1)
        cv2.putText(
            annotated, f"已完成 {_state_dict['counter']} 次",
            (15, 68), cv2.FONT_HERSHEY_SIMPLEX, 1.3,
            (0, 255, 255), 3, cv2.LINE_AA,
        )

        state_color = (0, 255, 0) if _state_dict["state"] == "DOWN" else (0, 0, 255)
        state_text = "抬手中" if _state_dict["state"] == "UP" else "准备下一次"
        cv2.rectangle(annotated, (w - 220, 0), (w, 55), (0, 0, 0), -1)
        cv2.putText(annotated, state_text, (w - 200, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, state_color, 3, cv2.LINE_AA)

        if warning_text:
            cv2.rectangle(annotated, (0, h - 60), (w, h), (0, 0, 200), -1)
            cv2.putText(annotated, warning_text, (20, h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)

        return frame.from_ndarray(annotated, format="bgr24")

    # ============================================================
    # Streamlit 界面（青年健身伴侣风格）
    # ============================================================
    # ---------- 标题 + 右上角问号 tooltip ----------
    title_col, tip_col = st.columns([8, 1])
    with title_col:
        st.title("一起健身")
    with tip_col:
        st.markdown("""
        <style>
        .tip-wrap { display:flex; justify-content:flex-end; padding-top:18px; }
        .tip-icon {
          display:inline-block; width:22px; height:22px; border-radius:50%;
          border:1.5px solid #90a4ae; color:#546e7a; text-align:center; line-height:20px;
          font-size:14px; font-weight:700; cursor:help; position:relative; user-select:none;
        }
        .tip-icon .tip-body {
          visibility:hidden; opacity:0; position:absolute; top:30px; right:0;
          width:280px; padding:10px 12px; background:#263238; color:#fff;
          font-size:12px; font-weight:400; line-height:1.5; border-radius:8px;
          box-shadow:0 4px 12px rgba(0,0,0,.25); transition:opacity .15s ease; z-index:10;
        }
        .tip-icon:hover .tip-body { visibility:visible; opacity:1; }
        </style>
        <div class="tip-wrap">
          <span class="tip-icon">?
            <span class="tip-body">
              技术说明（管理员可见以下详情）：<br>
              • 视觉模型：MediaPipe Pose Lite，17 个身体关键点<br>
              • 计数原理：手腕显著高于肩膀记一次（自适应身高阈值）<br>
              • 帧率优化：每 {frame_skip} 帧跑一次 MediaPipe，骨架复用<br>
              • 定格修复：callback 不碰 st.session_state，用 dict + Lock 同步
            </span>
          </span>
        </div>
        """.replace("{frame_skip}", str(FRAME_SKIP)), unsafe_allow_html=True)

    st.markdown(
        "欢迎来健身！这里是你的视频健身小伴侣。\n"
        "每次你抬起手，我都会帮你记录下来～"
    )

    # ---------- 视频画面（放在按钮上方，优先展示） ----------
    status_container = st.empty()
    warning_container = st.empty()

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

    # ---------- 轮询刷新：每 0.1 秒从 dict 读一次，更新 st.empty() 容器 ----------
    if ctx.state.playing:
        while ctx.state.playing:
            with _state_lock:
                counter = _state_dict["counter"]
                is_counting = _state_dict["is_counting"]
                state = _state_dict["state"]
                warnings = _state_dict["warnings"]

            with status_container.container():
                col1, col2 = st.columns(2)
                col1.metric("已完成次数", counter)
                col2.metric("状态",
                            "正在计数，抬抬手吧" if is_counting else "已暂停，点击开始继续")

            with warning_container.container():
                if warnings:
                    st.warning(f"调整一下位置，让我能看清你～{warnings}")
                else:
                    st.empty()

            time.sleep(0.1)

    st.divider()

    # ---------- 控制按钮（简化：只留开始/暂停两个主按钮） ----------
    c1, c2 = st.columns([1, 1])
    with c1:
        if st.button("开始计数", type="primary", use_container_width=True):
            with _state_lock:
                _state_dict["is_counting"] = True
                _state_dict["state"] = "DOWN"
            st.success("好，开始啦！")
    with c2:
        if st.button("暂停", use_container_width=True):
            with _state_lock:
                _state_dict["is_counting"] = False
            st.info("先休息一下～")

    # ---------- 折叠面板：错误反馈区 ----------
    with st.expander("有错误？反馈以帮助我们改进"):
        st.caption("有时候我可能没认准你的动作，或者数错了次数。\n"
                   "下面的按钮帮你告诉我哪里数错了，我会变得更聪明。")

        f1, f2 = st.columns([1, 1])
        with f1:
            if st.button("刚才那次是误计，减掉", use_container_width=True):
                with _state_lock:
                    _state_dict["counter"] = max(0, _state_dict["counter"] - 1)
                st.warning(f"好的，已经减掉 1 次。当前 {_state_dict['counter']} 次")
        with f2:
            if st.button("刚才那次我做了没算上，补加", use_container_width=True):
                with _state_lock:
                    _state_dict["counter"] += 1
                st.success(f"好的，已经补加 1 次。当前 {_state_dict['counter']} 次")

        if st.button("全部清零，重新开始", use_container_width=False):
            with _state_lock:
                _state_dict["counter"] = 0
                _state_dict["state"] = "DOWN"
                _state_dict["is_counting"] = False
            st.success("已清零，准备好了就点开始吧")

    # 技术说明已做成右上角 hover 问号 tooltip，不再单独占一个面板
