# -*- coding: utf-8 -*-
"""
分步定格诊断测试
=================
逐步增加复杂度，找出定格发生在哪一步：
  Test 1: webrtc_streamer + 空 callback（只返回原图）
  Test 2: + frame skip + MediaPipe detect（不画图）
  Test 3: + 画骨架 + overlay
  Test 4: + st.session_state 访问
"""
import os, sys, time, threading
import cv2
import numpy as np
import streamlit as st
from streamlit_webrtc import webrtc_streamer

# ============ MediaPipe ============
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

os.chdir(r"E:\VS code workspace\HCI")
TASK_LOCAL = "pose_landmarker_lite.task"

base_options = python.BaseOptions(model_asset_path=TASK_LOCAL)
options = vision.PoseLandmarkerOptions(
    base_options=base_options, running_mode=vision.RunningMode.IMAGE, num_poses=1
)
pose_detector = vision.PoseLandmarker.create_from_options(options)

# ============ 诊断变量 ============
_log_lock = threading.Lock()
_log = []
_frame_count = 0
_detect_times = []


def log(msg):
    with _log_lock:
        _log.append(f"[{time.monotonic():.3f}] {msg}")
        if len(_log) > 500:
            _log.pop(0)


# ============ Test 1: 空 callback ============
def callback_test1(frame):
    """只返回原图，完全不处理。"""
    return frame


# ============ Test 2: + MediaPipe detect（不画图） ============
_last_result = None

def callback_test2(frame):
    global _frame_count, _last_result
    _frame_count += 1
    if _frame_count % 3 == 0:
        img = frame.to_ndarray(format="bgr24")
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        t0 = time.monotonic()
        _last_result = pose_detector.detect(mp_img)
        dt = (time.monotonic() - t0) * 1000
        _detect_times.append(dt)
        if len(_detect_times) > 100:
            _detect_times.pop(0)
    return frame


# ============ Test 3: + 画骨架 ============
POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15),
    (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31),
    (24, 26), (26, 28), (28, 30), (30, 32),
]

def callback_test3(frame):
    global _frame_count, _last_result
    _frame_count += 1
    img = frame.to_ndarray(format="bgr24")

    if _frame_count % 3 == 0:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        _last_result = pose_detector.detect(mp_img)

    annotated = img.copy()
    if _last_result is not None and _last_result.pose_landmarks:
        lm = _last_result.pose_landmarks[0]
        h, w, _ = annotated.shape
        for i, j in POSE_CONNECTIONS:
            if i >= len(lm) or j >= len(lm):
                continue
            li, lj = lm[i], lm[j]
            if li.visibility < 0.3 or lj.visibility < 0.3:
                continue
            cv2.line(annotated,
                     (int(li.x * w), int(li.y * h)),
                     (int(lj.x * w), int(lj.y * h)),
                     (255, 255, 0), 2, cv2.LINE_AA)
        for pt in lm:
            if pt.visibility < 0.3:
                continue
            cv2.circle(annotated, (int(pt.x * w), int(pt.y * h)),
                       4, (0, 255, 0), -1, cv2.LINE_AA)

    return frame.from_ndarray(annotated, format="bgr24")


# ============ Test 4: + st.session_state ============
_state_lock = threading.Lock()

def callback_test4(frame):
    global _frame_count, _last_result
    _frame_count += 1
    img = frame.to_ndarray(format="bgr24")

    if _frame_count % 3 == 0:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        _last_result = pose_detector.detect(mp_img)

    annotated = img.copy()
    # 画图...
    if _last_result is not None and _last_result.pose_landmarks:
        lm = _last_result.pose_landmarks[0]
        h, w, _ = annotated.shape
        for i, j in POSE_CONNECTIONS:
            if i >= len(lm) or j >= len(lm):
                continue
            li, lj = lm[i], lm[j]
            if li.visibility < 0.3 or lj.visibility < 0.3:
                continue
            cv2.line(annotated,
                     (int(li.x * w), int(li.y * h)),
                     (int(lj.x * w), int(lj.y * h)),
                     (255, 255, 0), 2, cv2.LINE_AA)

    # overlay + st.session_state
    with _state_lock:
        counter = st.session_state.get("diag_counter", 0)
        st.session_state.diag_counter = counter + 1

    h, w, _ = annotated.shape
    cv2.putText(annotated, f"Frame: {_frame_count}",
                (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
    cv2.putText(annotated, f"Counter: {counter}",
                (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 0), 3)

    return frame.from_ndarray(annotated, format="bgr24")


# ============ Streamlit 界面 ============
st.set_page_config(page_title="定格诊断", layout="wide")
st.title("streamlit-webrtc 定格分步诊断")

test_mode = st.selectbox(
    "选择测试模式（选最难的如果定格，然后看哪个选项最先定格）",
    ["Test 1: 空 callback", "Test 2: + MediaPipe detect",
     "Test 3: + 画骨架", "Test 4: + st.session_state"],
    index=3,
)

if test_mode.startswith("Test 1"):
    cb = callback_test1
elif test_mode.startswith("Test 2"):
    cb = callback_test2
elif test_mode.startswith("Test 3"):
    cb = callback_test3
else:
    cb = callback_test4

ctx = webrtc_streamer(
    key="diag",
    video_frame_callback=cb,
    mode="SENDRECV",
    rtc_configuration={
        "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}],
    },
)

# ============ 诊断面板 ============
st.divider()
st.subheader("实时诊断")

col1, col2, col3 = st.columns(3)
col1.metric("frame_count", _frame_count)
with _log_lock:
    col2.metric("log_lines", len(_log))
col3.metric("playing", ctx.state.playing)

# 显示 detect 时间统计
if _detect_times:
    st.write(f"MediaPipe detect 时间: avg={np.mean(_detect_times):.1f}ms, "
             f"max={max(_detect_times):.1f}ms, "
             f"count={len(_detect_times)}")

# 最后 10 条日志
with _log_lock:
    recent = list(_log)[-10:]
for line in recent:
    st.text(line)

# 画面是否还在动？自动检测定格
if ctx.state.playing:
    st.info("视频流正在运行中... 如果画面停了但 playing=True，就是定格问题。")

pose_detector.close()
