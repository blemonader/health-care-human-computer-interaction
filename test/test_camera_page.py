# -*- coding: utf-8 -*-
"""测试文件：用 Streamlit AppTest 无浏览器执行 camera_counter 页面。

覆盖三点：
  1) 页面渲染不抛异常，关键文案/按钮都在；
  2) 状态跨 rerun 保持（模块级全局变量）——状态若定义在 render 函数内，
     每次 rerun 都会重置为 0，计数永远显示不出来；
  3) 先开摄像头再点按钮不能卡死——旧版用 while ctx.state.playing 轮询，
     脚本永不返回：按钮变灰、侧边栏无法切换、浏览器无法刷新。

运行：python test/test_camera_page.py
"""

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

from streamlit.testing.v1 import AppTest

# 包装脚本：直接渲染目标页面，避开 app.py 的身份选择流程。
# webrtc_streamer 需要真实浏览器会话（Runtime._session_mgr），
# AppTest 下用桩函数替换，只验证页面渲染与状态逻辑。
# playing 模拟浏览器里摄像头是否已经 START。
_WRAPPER_TMPL = """
import sys
sys.path.insert(0, r"%s")
import views.camera_counter as cc

class _FakeCtx:
    class state:
        playing = %s
    video_processor = None

cc.webrtc_streamer = lambda **kwargs: _FakeCtx()
cc.render_camera_counter_page("学生")
"""

_WRAPPER = _WRAPPER_TMPL % (_ROOT, "False")
_WRAPPER_PLAYING = _WRAPPER_TMPL % (_ROOT, "True")


def _find_button(at, label):
    for b in at.button:
        if b.label == label:
            return b
    raise AssertionError(f"找不到按钮：{label}，现有：{[b.label for b in at.button]}")


def main():
    at = AppTest.from_string(_WRAPPER, default_timeout=120)
    at.run()

    if at.exception:
        print("[FAIL] 页面渲染抛出异常：")
        for e in at.exception:
            print(" -", e.message)
            print(e.stack_trace)
        sys.exit(1)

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

    render_ok = (
        "一起健身" in titles
        and has_tooltip
        and has_welcome
        and has_frame_skip_text
        and "开始计数" in buttons
        and "暂停" in buttons
    )

    # ---------- 状态持久化检查 ----------
    _find_button(at, "全部清零，重新开始").click().run()
    _find_button(at, "刚才那次我做了没算上，补加").click().run()
    _find_button(at, "刚才那次我做了没算上，补加").click().run()
    # 状态面板渲染在按钮之前，数值会比按钮操作慢一拍；
    # 再跑一次（相当于 fragment 的下一个刷新周期）后再断言
    at.run()

    metrics = {m.label: m.value for m in at.metric}
    print("metrics:", metrics)

    counter_ok = metrics.get("已完成次数") == "2"

    # 再点一次清零，确认能归零
    _find_button(at, "全部清零，重新开始").click().run()
    at.run()
    metrics_after = {m.label: m.value for m in at.metric}
    print("清零后 metrics:", metrics_after)
    reset_ok = metrics_after.get("已完成次数") == "0"

    # ---------- 回归：先开摄像头（playing=True）也不能卡死 ----------
    # 旧版 while 轮询会让脚本永不返回，AppTest 直接超时/异常
    at_playing = AppTest.from_string(_WRAPPER_PLAYING, default_timeout=60)
    at_playing.run()

    playing_ok = not at_playing.exception
    if playing_ok:
        # 脚本正常结束后，按钮必须还在且可点击
        try:
            _find_button(at_playing, "开始计数").click().run()
            playing_ok = not at_playing.exception
        except AssertionError as exc:
            print("摄像头已开启时的按钮检查失败：", exc)
            playing_ok = False

    print("摄像头已开启时页面可交互:", playing_ok)

    if render_ok and counter_ok and reset_ok and playing_ok:
        print("[PASS] 渲染正常，计数状态跨 rerun 保持，摄像头先开不卡死")
        sys.exit(0)

    print(
        f"[FAIL] render={render_ok} counter_persist={counter_ok} "
        f"reset={reset_ok} camera_first={playing_ok}"
    )
    sys.exit(1)


if __name__ == "__main__":
    main()
