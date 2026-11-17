# -*- coding: utf-8 -*-
"""测试文件：用 Streamlit AppTest 无浏览器执行 camera_counter 页面，
捕捉渲染期异常（如 % 格式化报错）。

运行：python test/test_camera_page.py
"""

import os
import sys

# 让项目根目录进入 sys.path，才能 import views.xxx
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

from streamlit.testing.v1 import AppTest


# 包装脚本：直接渲染目标页面，避免依赖 app.py 的身份选择流程。
# 注意：webrtc_streamer 需要真实浏览器会话（Runtime._session_mgr），
# AppTest 环境下会被 mock 掉，所以这里用桩函数替换，只验证页面渲染逻辑。
_WRAPPER = """
import sys
sys.path.insert(0, r"%s")
import views.camera_counter as cc

class _FakeCtx:
    class state:
        playing = False
    video_processor = None

cc.webrtc_streamer = lambda **kwargs: _FakeCtx()
cc.render_camera_counter_page("学生")
""" % _ROOT


def main():
    at = AppTest.from_string(_WRAPPER, default_timeout=120)
    at.run()

    if at.exception:
        print("[FAIL] 页面渲染抛出异常：")
        for e in at.exception:
            print(" -", e.message)
            print(e.stack_trace)
        sys.exit(1)

    # 检查关键元素是否渲染出来
    titles = [t.value for t in at.title]
    markdowns = [m.value for m in at.markdown]
    buttons = [b.label for b in at.button]

    print("title:", titles)
    print("buttons:", buttons)

    has_tooltip = any("tip-icon" in m for m in markdowns)
    has_welcome = any("欢迎来健身" in m for m in markdowns)
    has_frame_skip_text = any("每 3 帧" in m for m in markdowns)

    print("tooltip 渲染:", has_tooltip)
    print("欢迎语渲染:", has_welcome)
    print("FRAME_SKIP 替换正确:", has_frame_skip_text)

    ok = (
        "一起健身" in titles
        and has_tooltip
        and has_welcome
        and has_frame_skip_text
        and "开始计数" in buttons
        and "暂停" in buttons
    )

    print("[PASS] 页面渲染无异常" if ok else "[FAIL] 关键元素缺失")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
