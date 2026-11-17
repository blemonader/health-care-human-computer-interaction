# -*- coding: utf-8 -*-
"""诊断：测量 MediaPipe Pose 单帧推理耗时（CPU）。
用于判断 webrtc 回调是否拖慢主脚本，导致页面一直处于“运行中”而按钮变灰。
"""
import time
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL = "pose_landmarker_lite.task"

base_options = python.BaseOptions(model_asset_path=MODEL)
options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    num_poses=1,
)
t0 = time.time()
detector = vision.PoseLandmarker.create_from_options(options)
print(f"模型初始化耗时: {(time.time() - t0) * 1000:.0f} ms")

for h, w in [(480, 640), (360, 480), (240, 320)]:
    img = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    # 预热
    detector.detect(mp_img)

    costs = []
    for _ in range(10):
        t = time.time()
        detector.detect(mp_img)
        costs.append((time.time() - t) * 1000)

    costs.sort()
    print(f"{w}x{h}: 中位 {costs[len(costs)//2]:.0f} ms  最大 {costs[-1]:.0f} ms")
