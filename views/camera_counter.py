# -*- coding: utf-8 -*-
"""
一起健身 —— 抬手计数页面（主项目页面模块）
==========================================
机制与 archives/camera_test.py（已验证可用）一致：

  - 所有运行状态放在【模块级全局】，只创建一次。
    绝不能放进 render 函数里，否则每次 Streamlit rerun 都会重建：
      · 视频回调的闭包握着旧 dict，界面读的是新 dict → 计数永远显示不出来
      · PoseLandmarker 每跑一次要 300ms+ → 页面长期处于“运行中”，按钮变灰
  - PoseLandmarker 用 @st.cache_resource 缓存，全进程只初始化一次。
  - 方案 C：video_callback 只读写普通 dict + Lock，不碰 st.session_state
    （worker thread 里访问 st.session_state 会触发 Runtime 内部锁竞争，
     导致 WebRTC 管道卡死、画面定格）
  - Frame skip：每 3 帧只跑 1 次 MediaPipe，其他帧复用上一次骨架
  - UI 刷新用 @st.fragment(run_every=0.5)，不用 while + sleep（会堵死主脚本）

依赖：streamlit, streamlit-webrtc, opencv-python, mediapipe 1.x, numpy
"""

import urllib.request
import os
from threading import Lock

import cv2
import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoHTMLAttributes

from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import mediapipe as mp

# ============================================================
# 常量
# ============================================================
_HERE = os.path.dirname(os.path.abspath(__file__))          # views/
_PROJECT_ROOT = os.path.dirname(_HERE)                      # 项目根

_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/latest/"
    "pose_landmarker_lite.task"
)
_TASK_LOCAL = os.path.join(_PROJECT_ROOT, "pose_landmarker_lite.task")

# MediaPipe 17 点索引
IDX_L_SHOULDER = 11
IDX_R_SHOULDER = 12
IDX_L_WRIST = 15
IDX_R_WRIST = 16
IDX_L_HIP = 23
IDX_R_HIP = 24

# 骨架连接（mediapipe 1.x 移除了 drawing_utils.POSE_CONNECTIONS，自己定义）
POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15),
    (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31),
    (24, 26), (26, 28), (28, 30), (30, 32),
]

FRAME_SKIP = 3

# ============================================================
# 模块级运行状态（只创建一次，跨 rerun 共享）
# ============================================================
_STATE = {
    "counter": 0,
    "is_counting": False,
    "state": "DOWN",     # DOWN / UP
    "warnings": "",
}
_STATE_LOCK = Lock()

_FRAME_COUNT = 0
_LAST_RESULT = None

# PoseLandmarker 单例（主线程初始化一次，worker 线程只读）
_DETECTOR = None


# ============================================================
# 模型：下载 + 初始化（进程内只做一次）
# ============================================================
def _ensure_pose_task():
    """确保 .task 模型文件在本地；不存在就从 Google 下载（~5MB）。"""
    if os.path.exists(_TASK_LOCAL):
        return
    urllib.request.urlretrieve(_TASK_URL, _TASK_LOCAL)


@st.cache_resource(show_spinner="正在准备视觉模型…")
def _build_pose_detector():
    """真正的模型初始化，全进程只执行一次。

    初始化约 300ms，每次 rerun 重建会让页面持续卡在“运行中”，按钮始终是灰的。
    """
    _ensure_pose_task()
    base_options = python.BaseOptions(model_asset_path=_TASK_LOCAL)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.PoseLandmarker.create_from_options(options)


def _get_pose_detector():
    """主线程调用：拿到进程内唯一实例，并缓存到模块级 _DETECTOR。

    只允许在主线程（render 函数）里调用。worker 线程只读 _DETECTOR，
    不碰任何 st.* API：没有 ScriptRunContext 的线程去访问 cache_resource
    可能拿不到缓存而反复加载模型，终端会不停刷 model_load.cc 的警告。
    """
    global _DETECTOR
    if _DETECTOR is None:
        _DETECTOR = _build_pose_detector()
    return _DETECTOR


# ============================================================
# 视觉辅助函数
# ============================================================
def _is_hand_raised(lm, shoulder_idx, wrist_idx, hip_idx):
    """手腕是否显著高于肩膀（画面 y 轴向下为正）。

    阈值自适应身高：肩-髋垂直距离 × 30%。
    """
    shoulder = lm[shoulder_idx]
    wrist = lm[wrist_idx]
    hip = lm[hip_idx]

    if shoulder.visibility < 0.3 or wrist.visibility < 0.3 or hip.visibility < 0.3:
        return False, None, None

    threshold = abs(shoulder.y - hip.y) * 0.3
    diff = wrist.y - shoulder.y
    return diff < -threshold, threshold, diff


def _draw_skeleton(img, landmarks_norm):
    """画骨架连线 + 关键点。"""
    h, w, _ = img.shape
    for i, j in POSE_CONNECTIONS:
        if i >= len(landmarks_norm) or j >= len(landmarks_norm):
            continue
        li, lj = landmarks_norm[i], landmarks_norm[j]
        if li.visibility < 0.3 or lj.visibility < 0.3:
            continue
        cv2.line(
            img,
            (int(li.x * w), int(li.y * h)),
            (int(lj.x * w), int(lj.y * h)),
            (255, 255, 0), 2, cv2.LINE_AA,
        )
    for lm in landmarks_norm:
        if lm.visibility < 0.3:
            continue
        cv2.circle(img, (int(lm.x * w), int(lm.y * h)), 4, (0, 255, 0), -1, cv2.LINE_AA)


def _draw_wrist_line(img, landmarks_norm, side):
    """抬手时画肩→腕红色连线。side 取 'L' / 'R'。"""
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
# 视频回调（模块级函数：对象身份稳定，不会每次 rerun 触发重建）
# ============================================================
def video_callback(frame):
    """每帧调用一次。只读写 _STATE + _STATE_LOCK，绝不碰 st.session_state。"""
    global _FRAME_COUNT, _LAST_RESULT

    img = frame.to_ndarray(format="bgr24")

    # 只读模块级实例。worker 线程里绝不能调 st.cache_resource 之类的 API。
    detector = _DETECTOR
    if detector is None:                 # 主线程还没准备好，先原样输出画面
        return frame.from_ndarray(img, format="bgr24")

    # ---------- Frame skip ----------
    _FRAME_COUNT += 1
    if _FRAME_COUNT % FRAME_SKIP == 0:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        _LAST_RESULT = detector.detect(mp_img)

    annotated = img.copy()
    warning_text = ""
    hand_raised = False

    # ---------- 骨架 + 抬手判断 ----------
    if _LAST_RESULT is not None and _LAST_RESULT.pose_landmarks:
        lm = _LAST_RESULT.pose_landmarks[0]
        _draw_skeleton(annotated, lm)

        l_raised, _, _ = _is_hand_raised(lm, IDX_L_SHOULDER, IDX_L_WRIST, IDX_L_HIP)
        r_raised, _, _ = _is_hand_raised(lm, IDX_R_SHOULDER, IDX_R_WRIST, IDX_R_HIP)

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

    # ---------- 状态机 ----------
    with _STATE_LOCK:
        _STATE["warnings"] = warning_text

        if _STATE["is_counting"] and not warning_text:
            current = _STATE["state"]
            if current == "DOWN" and hand_raised:
                _STATE["state"] = "UP"
                _STATE["counter"] += 1
            elif current == "UP" and not hand_raised:
                _STATE["state"] = "DOWN"

        counter_now = _STATE["counter"]
        state_now = _STATE["state"]

    # ---------- 画面 overlay ----------
    h, w, _ = annotated.shape

    cv2.rectangle(annotated, (0, 0), (320, 100), (0, 0, 0), -1)
    cv2.putText(
        annotated, f"已完成 {counter_now} 次",
        (15, 68), cv2.FONT_HERSHEY_SIMPLEX, 1.3,
        (0, 255, 255), 3, cv2.LINE_AA,
    )

    state_color = (0, 255, 0) if state_now == "DOWN" else (0, 0, 255)
    state_text = "抬手中" if state_now == "UP" else "准备下一次"
    cv2.rectangle(annotated, (w - 220, 0), (w, 55), (0, 0, 0), -1)
    cv2.putText(annotated, state_text, (w - 200, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, state_color, 3, cv2.LINE_AA)

    if warning_text:
        cv2.rectangle(annotated, (0, h - 60), (w, h), (0, 0, 200), -1)
        cv2.putText(annotated, warning_text, (20, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)

    return frame.from_ndarray(annotated, format="bgr24")


# ============================================================
# 页面入口
# ============================================================
def render_camera_counter_page(user_type):
    """一起健身页面。user_type 目前只保留接口，文案对青年群体统一。"""

    # 先把模型准备好（缓存，只有第一次真初始化）
    _get_pose_detector()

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
              技术说明：<br>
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
    webrtc_streamer(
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

    # ---------- 实时状态面板 ----------
    # 用 fragment 定时刷新；绝对不要用 while + sleep 轮询（会堵死主脚本，
    # 导致后面的按钮不渲染，表现为按钮一直是灰的）
    @st.fragment(run_every=0.5)
    def _render_live_status():
        with _STATE_LOCK:
            counter = _STATE["counter"]
            is_counting = _STATE["is_counting"]
            warnings = _STATE["warnings"]

        col1, col2 = st.columns(2)
        col1.metric("已完成次数", counter)
        col2.metric(
            "状态",
            "正在计数，抬抬手吧" if is_counting else "已暂停，点击开始继续",
        )

        if warnings:
            st.warning(f"调整一下位置，让我能看清你～{warnings}")

    _render_live_status()

    st.divider()

    # ---------- 控制按钮 ----------
    c1, c2 = st.columns([1, 1])
    with c1:
        if st.button("开始计数", type="primary", use_container_width=True):
            with _STATE_LOCK:
                _STATE["is_counting"] = True
                _STATE["state"] = "DOWN"
            st.success("好，开始啦！")
    with c2:
        if st.button("暂停", use_container_width=True):
            with _STATE_LOCK:
                _STATE["is_counting"] = False
            st.info("先休息一下～")

    # ---------- 错误反馈（折叠） ----------
    with st.expander("有错误？反馈以帮助我们改进"):
        st.caption("有时候我可能没认准你的动作，或者数错了次数。\n"
                   "下面的按钮帮你告诉我哪里数错了，我会变得更聪明。")

        f1, f2 = st.columns([1, 1])
        with f1:
            if st.button("刚才那次是误计，减掉", use_container_width=True):
                with _STATE_LOCK:
                    _STATE["counter"] = max(0, _STATE["counter"] - 1)
                    current = _STATE["counter"]
                st.warning(f"好的，已经减掉 1 次。当前 {current} 次")
        with f2:
            if st.button("刚才那次我做了没算上，补加", use_container_width=True):
                with _STATE_LOCK:
                    _STATE["counter"] += 1
                    current = _STATE["counter"]
                st.success(f"好的，已经补加 1 次。当前 {current} 次")

        if st.button("全部清零，重新开始", use_container_width=False):
            with _STATE_LOCK:
                _STATE["counter"] = 0
                _STATE["state"] = "DOWN"
                _STATE["is_counting"] = False
            st.success("已清零，准备好了就点开始吧")
