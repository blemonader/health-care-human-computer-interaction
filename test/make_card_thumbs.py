# -*- coding: utf-8 -*-
"""一次性工具：把首页三张身份配图统一裁成 3:2（600x400），
让它们在卡片里尺寸完全一致。生成到 assets/cards/。
"""
import os
from PIL import Image

PAIRS = [
    ("assets/24471b97c3b68eb7b581dfad1a0ce8d7.png", "assets/cards/old.jpg"),
    ("assets/dd4be2046a66de617a2571658cd9b41d.jpeg", "assets/cards/middle.jpg"),
    ("assets/f2aaa4e14a6571afeee7ef7f30b7f108.png", "assets/cards/student.jpg"),
]

TW, TH = 600, 400

os.makedirs("assets/cards", exist_ok=True)

for src, dst in PAIRS:
    im = Image.open(src).convert("RGB")
    scale = max(TW / im.width, TH / im.height)
    resized = im.resize(
        (max(TW, int(im.width * scale)), max(TH, int(im.height * scale))),
        Image.LANCZOS,
    )
    left = (resized.width - TW) // 2
    top = (resized.height - TH) // 2
    resized.crop((left, top, left + TW, top + TH)).save(dst, quality=90)
    print(f"{dst}  <- {src}  ({im.width}x{im.height})")
