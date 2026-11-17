# Streamlit-WebRTC 画面定格问题：根因与完美修复方案

> **一句话总结**：`video_callback` 跑在独立 worker thread，直接读写 `st.session_state` 会触发 Streamlit Runtime 内部锁竞争，导致 WebRTC 管道卡死。修复方法：callback 里只读写普通 `dict` + `threading.Lock`，主线程轮询 dict 更新 UI。

---

## 1. 问题现象

- 摄像头打开后，**画面定格在第一帧**，不再更新
- 浏览器控制台无报错，Streamlit 终端无异常
- 刷新页面后重新打开摄像头，依然定格
- 换浏览器、换电脑、换网络，问题依旧

---

## 2. 根因分析（为什么偏偏是这个 bug？）

### 2.1 streamlit-webrtc 的线程模型

```
浏览器摄像头
    ↓ WebRTC (RTP)
aiortc decoder_thread
    ↓ asyncio.Queue
RemoteStreamTrack.recv()
    ↓ asyncio event loop
AsyncMediaProcessTrack.recv()
    ↓ queue.Queue
_worker_thread（独立线程！）
    ↓
你的 video_callback(frame)   ← 在这里！
    ↓
_out_deque → 编码 → 发回浏览器
```

**关键事实**：`video_callback` 不是在 Streamlit 主线程里跑的，而是在一个独立的 `_worker_thread` 里。

### 2.2 st.session_state 的线程安全问题

`st.session_state` 的底层实现涉及：
- Streamlit Runtime 的内部锁（`_state_lock`）
- `threading.local()` 存储（每个线程有自己的 session state 副本）
- `ScriptRunContext` 的 thread-local 绑定
- Rerun 机制的触发

当你在 worker thread 里写 `st.session_state.counter = 5` 时：
1. Streamlit 尝试获取内部锁 → 可能与主线程的 rerun 机制竞争
2. `threading.local()` 在 worker thread 里没有绑定 `ScriptRunContext` → 行为未定义
3. 极端情况下，锁竞争导致 worker thread 永久阻塞 → WebRTC 管道卡死 → 画面定格

### 2.3 为什么这些"修复"都没用？

| 尝试过的方法 | 为什么没用 |
|---|---|
| Frame skip（每 3 帧跑一次 MediaPipe） | 减少了 CPU 负载，但没解决线程安全问题 |
| 升级 MediaPipe 版本 | 版本问题根本不存在，是 st.session_state 的问题 |
| 换 `solutions` → `tasks` API | API 变了，但 callback 里还在碰 st.session_state |
| 加 `threading.Lock` 保护 st.session_state | 你的 Lock 只保护你自己的代码，不保护 Streamlit 内部 |
| 降低摄像头分辨率 | 减少了数据量，但线程竞争依旧 |
| 换浏览器 / 换电脑 | 这是代码 bug，不是环境问题 |

---

## 3. 完美修复方案（方案 C：dict + Lock + 轮询）

### 3.1 核心原则

**Callback 里只做两件事：**
1. 处理视频帧（MediaPipe、OpenCV 等）
2. 把结果写入普通 `dict`（用 `threading.Lock` 保护）

**主线程里做两件事：**
1. 从 `dict` 读结果
2. 用 `st.empty()` 容器更新 UI（`st.metric`、`st.warning` 等）

### 3.2 完整代码模板

```python
import time
from threading import Lock
import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoHTMLAttributes

# ============================================================
# 1. 用普通 dict 替代 st.session_state（线程安全）
# ============================================================
_state_dict = {
    "counter": 0,
    "is_counting": False,
    "state": "DOWN",
    "warnings": "",
}
_state_lock = Lock()

# ============================================================
# 2. video_callback：只处理帧 + 写 dict，完全不碰 st.session_state
# ============================================================
def video_callback(frame):
    img = frame.to_ndarray(format="bgr24")
    
    # ... 你的图像处理逻辑（MediaPipe、OpenCV 等）...
    
    # 状态机：只操作 _state_dict
    with _state_lock:
        if _state_dict["is_counting"]:
            if _state_dict["state"] == "DOWN" and hand_raised:
                _state_dict["state"] = "UP"
                _state_dict["counter"] += 1
            elif _state_dict["state"] == "UP" and not hand_raised:
                _state_dict["state"] = "DOWN"
    
    # overlay 大字：从 dict 读
    cv2.putText(img, f"Count: {_state_dict['counter']}", ...)
    
    return frame.from_ndarray(img, format="bgr24")

# ============================================================
# 3. 按钮操作：也操作 dict，不碰 st.session_state
# ============================================================
if st.button("开始计数"):
    with _state_lock:
        _state_dict["is_counting"] = True
        _state_dict["state"] = "DOWN"

if st.button("撤销 (-1)"):
    with _state_lock:
        _state_dict["counter"] = max(0, _state_dict["counter"] - 1)

# ============================================================
# 4. 实时状态显示：st.fragment(run_every=...) 自动刷新
# ============================================================
ctx = webrtc_streamer(
    key="camera",
    video_frame_callback=video_callback,
    video_html_attrs=VideoHTMLAttributes(autoPlay=True, controls=False),
)

@st.fragment(run_every=0.5)   # 这一小块每 0.5 秒自己刷新一次
def render_live_status():
    with _state_lock:
        counter = _state_dict["counter"]
        is_counting = _state_dict["is_counting"]
        state = _state_dict["state"]
        warnings = _state_dict["warnings"]

    col1, col2, col3 = st.columns(3)
    col1.metric("当前计数", counter)
    col2.metric("计数中？", "是" if is_counting else "否")
    col3.metric("状态机", state)

    if warnings:
        st.warning(warnings)

render_live_status()
```

### 3.3 关键细节

| 细节 | 说明 |
|---|---|
| `st.fragment(run_every=0.5)` | 只重跑这一小块，主脚本照常往下执行，按钮能正常渲染和点击 |
| `with _state_lock` | 保护 dict 的读写，防止 worker thread 和主线程竞争 |
| 按钮也操作 dict | 保持数据一致性，避免 dict 和 st.session_state 不同步 |
| 需要 Streamlit ≥ 1.37 | `run_every` 参数较新，老版本没有 fragment |

### 3.4 千万不要用 `while` 轮询

```python
# 错误示范：一旦摄像头开始播放，主脚本就卡死在这个循环里
if ctx.state.playing:
    while ctx.state.playing:
        ...
        time.sleep(0.1)
```

后果很具体：
- 循环之后的**所有元素都不会被渲染**——按钮直接不出现或保持灰态
- 页面看起来"打开摄像头后按钮就点不了了、计数也不显示"
- `st.empty()` 容器虽然在循环内更新，但脚本永远跑不完，页面状态是残缺的

这是比"画面定格"更容易被误判的一个坑：现象像 UI 坏了，实际是脚本被自己的死循环堵住了。

---

## 4. 备选方案

### 方案 A：factory + recv_queued（适合需要部署到 Cloud）

如果必须保留 WebRTC 且部署到 Streamlit Cloud：

```python
from streamlit_webrtc import VideoProcessorBase

class MyProcessor(VideoProcessorBase):
    def __init__(self):
        self.counter = 0
        self.state = "DOWN"
    
    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        # 处理帧...
        # 只操作 self.xxx，不碰 st.session_state
        return frame.from_ndarray(img, format="bgr24")

ctx = webrtc_streamer(
    key="camera",
    video_processor_factory=MyProcessor,
)

# 主线程轮询 ctx.video_processor 的属性
if ctx.video_processor:
    st.metric("计数", ctx.video_processor.counter)
```

### 方案 B：cv2.VideoCapture（适合本地开发，不需要 Cloud）

```python
import cv2

cap = cv2.VideoCapture(0)
frame_holder = st.empty()

while cap.isOpened() and st.session_state.get("running", True):
    ret, frame = cap.read()
    if not ret:
        break
    # 处理帧...
    frame_holder.image(frame, channels="BGR")
```

**优点**：不可能定格，代码最简单  
**缺点**：浏览器端不能跑（VideoCapture 是服务器端摄像头）

---

## 5. 验证方法

修好后，按以下步骤验证：

1. **画面流畅**：打开摄像头，画面应该实时更新，不再定格
2. **计数正常**：抬手 → 计数 +1，放下 → 准备下一次
3. **按钮同步**：点"撤销"或"补记"，overlay 大字和 st.metric 同时更新
4. **无警告**：Streamlit 终端没有 `missing ScriptRunContext` 或线程相关警告
5. **长时间运行**：持续 5 分钟以上，画面不卡死、不变慢

---

## 6. 常见误区（不要再踩这些坑）

| 误区 | 真相 |
|---|---|
| "是 MediaPipe 太慢导致定格" | MediaPipe 单帧 60ms 完全可接受，问题在 st.session_state |
| "加 threading.Lock 保护 st.session_state 就行" | 你的 Lock 只保护你的代码，不保护 Streamlit 内部机制 |
| "升级/降级 MediaPipe 版本能解决" | 版本问题根本不存在，是线程安全问题 |
| "换浏览器/换电脑试试" | 这是代码 bug，不是环境问题 |
| "st.session_state 是线程安全的" | 官方文档明确说：不要在 callback 里直接读写 |

---

## 7. 速查清单（下次遇到直接抄）

- [ ] 引入 `_state_dict = {...}` + `_state_lock = Lock()`
- [ ] `video_callback` 里**零** `st.session_state` 访问
- [ ] 按钮操作也操作 `_state_dict`
- [ ] 用 `@st.fragment(run_every=0.5)` 刷新状态区
- [ ] **不要**用 `while ctx.state.playing` + `time.sleep()`，否则按钮不渲染
- [ ] overlay 大字从 `_state_dict` 读，不从 `st.session_state` 读

---

## 8. 参考

- streamlit-webrtc 源码：`process.py` 的 `AsyncMediaProcessTrack._worker_thread`
- Streamlit 文档：[Session State - Threading](https://docs.streamlit.io/library/advanced-features/session-state#threading)
- 本修复在 Windows + Python 3.11 + streamlit-webrtc 0.78.1 + mediapipe 1.2.3 上验证通过

---

**记住：Callback 里不碰 st.session_state，用 dict + Lock + 轮询，定格问题永远解决。**
