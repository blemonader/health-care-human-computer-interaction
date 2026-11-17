# -*- coding: utf-8 -*-
"""MediaPipe 多线程安全测试"""
import time
import threading
import queue as queue_mod
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import os, urllib.request

os.chdir(r"E:\VS code workspace\HCI")

TASK_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
TASK_LOCAL = "pose_landmarker_lite.task"
if not os.path.exists(TASK_LOCAL):
    print("Downloading model...")
    urllib.request.urlretrieve(TASK_URL, TASK_LOCAL)

base_options = python.BaseOptions(model_asset_path=TASK_LOCAL)
options = vision.PoseLandmarkerOptions(
    base_options=base_options, running_mode=vision.RunningMode.IMAGE, num_poses=1
)
pose_detector = vision.PoseLandmarker.create_from_options(options)

fake_bgr = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

# ======== 测试1：单线程连续调用 ========
print("=== Test 1: Single-threaded sequential calls ===")
for i in range(10):
    rgb = cv2.cvtColor(fake_bgr, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    t0 = time.monotonic()
    result = pose_detector.detect(mp_img)
    dt = (time.monotonic() - t0) * 1000
    print(f"  Frame {i}: {dt:.1f}ms, has_poses={len(result.pose_landmarks)}")

# ======== 测试2：模拟 streamlit-webrtc 的 worker thread ========
print("\n=== Test 2: Single worker thread (90 frames) ===")

_stop = threading.Event()
_results = []
_errors = []
_lock = threading.Lock()

def worker_single():
    last_result = None
    count = 0
    stall_count = 0
    while not _stop.is_set():
        item = _in_queue1.get()
        if item is None:
            break
        count += 1
        if count % 3 == 0:
            rgb = cv2.cvtColor(item, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            t0 = time.monotonic()
            try:
                last_result = pose_detector.detect(mp_img)
                dt = (time.monotonic() - t0) * 1000
                if dt > 200:
                    stall_count += 1
                    print(f"  ** SLOW: Frame {count}: {dt:.0f}ms")
                with _lock:
                    _results.append((count, dt, len(last_result.pose_landmarks)))
            except Exception as e:
                with _lock:
                    _errors.append((count, str(e)))
                _stop.set()
        # 模拟 drawing 工作
        if last_result is not None:
            _ = [lm.x for lm in last_result.pose_landmarks[0]] if last_result.pose_landmarks else None

_in_queue1 = queue_mod.Queue()
t = threading.Thread(target=worker_single, daemon=True)
t.start()

t0 = time.monotonic()
for i in range(90):
    _in_queue1.put(fake_bgr.copy())
    time.sleep(0.033)

_in_queue1.put(None)
t.join(timeout=5)
elapsed = time.monotonic() - t0

print(f"  Sent 90 frames in {elapsed:.2f}s")
print(f"  Results collected: {len(_results)} (expected ~30)")
print(f"  First 10 results:")
for count, dt, nposes in _results[:10]:
    print(f"    Frame {count}: {dt:.1f}ms, poses={nposes}")
print(f"  Errors: {_errors}")
print(f"  Thread alive after 5s join: {t.is_alive()}")

# ======== 测试3：MediaPipe 内部是否有隐藏的锁导致卡死 ========
print("\n=== Test 3: Does detect() ever hang? (stress test 300 frames) ===")
_stop3 = threading.Event()
hang_detected = [False]

def worker_hang():
    count = 0
    while not _stop3.is_set():
        item = _in_queue3.get()
        if item is None:
            break
        count += 1
        rgb = cv2.cvtColor(item, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        pose_detector.detect(mp_img)
        if count % 100 == 0:
            print(f"    Completed {count} detects...")

_in_queue3 = queue_mod.Queue()
t3 = threading.Thread(target=worker_hang, daemon=True)
t3.start()

# 300 frames at 30fps = 10s
t0 = time.monotonic()
for i in range(300):
    _in_queue3.put(fake_bgr.copy())
    time.sleep(0.033)

_in_queue3.put(None)
t3.join(timeout=60)  # 给足时间
elapsed = time.monotonic() - t0

print(f"  300 frames sent in {elapsed:.2f}s")
print(f"  Thread alive after 60s join: {t3.is_alive()}")

pose_detector.close()
print("\nDone!")
