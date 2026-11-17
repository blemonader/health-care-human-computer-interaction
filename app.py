import os

import streamlit as st

from constants import SAMPLE_DATA
from utils import load_models
from views.audit import render_audit_page
from views.camera_counter import render_camera_counter_page
from views.feedback import render_feedback_page
from views.guide import render_guide_page
from views.model_judgment import render_model_judgment_page
from views.prediction import render_prediction_page
from views.test import render_test_page

st.set_page_config(page_title="快餐饮食与消化健康预测系统", layout="wide")

# ================== 全局背景渐变（简约柔和，方案 A + 轻微渐变） ==================
st.markdown("""
<style>
/* 主背景：从浅草绿过渡到近白，斜向渐变。颜色差需足够大才看得出 */
.stApp, [data-testid="stAppViewContainer"] {
    background: linear-gradient(145deg, #e3efd6 0%, #f2f8ea 45%, #fdfefb 100%) !important;
    background-attachment: fixed !important;
}
/* 侧边栏：比主背景再深一档，形成层次 */
section[data-testid="stSidebar"] > div:first-child {
    background: linear-gradient(180deg, #dfeacf 0%, #eef4e5 100%) !important;
}
/* 卡片容器加淡淡阴影，让纯白不那么飘 */
div[data-testid="stVerticalBlockBorderWrapper"] {
    box-shadow: 0 1px 4px rgba(0,0,0,0.06) !important;
    background: rgba(255,255,255,0.72) !important;
    border-radius: 14px !important;
}
</style>
""", unsafe_allow_html=True)

model_clf, model_reg, scaler, model_error = load_models()


# ================== 身份选择引导页（美化版） ==================
if "identity" not in st.session_state:
    st.session_state["identity"] = None

if st.session_state["identity"] is None:
    # 只在引导页注入 CSS，不影响后续页面
    st.markdown("""
    <style>
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: linear-gradient(135deg, #e8f5e9 0%, #f1f8e9 100%);
        border: 2px solid #81c784 !important;
        border-radius: 18px;
        padding: 14px;
        box-shadow: 0 4px 10px rgba(76, 175, 80, 0.15);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    div[data-testid="stVerticalBlockBorderWrapper"]:hover {
        transform: translateY(-6px);
        box-shadow: 0 10px 20px rgba(76, 175, 80, 0.28);
    }
    div.stButton > button[kind="primary"] {
        background-color: #4caf50;
        color: white;
        border: none;
        font-weight: 600;
        border-radius: 10px;
        padding: 0.5rem 1rem;
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: #388e3c;
        color: white;
    }
    </style>
    """, unsafe_allow_html=True)

    # 【新增】：使用左右分栏将标题和“管理员入口”按钮分列，实现右上角小按钮
    col_title, col_admin = st.columns([8, 2])
    with col_title:
        st.title("欢迎使用！")
        st.write("这里是快餐饮食与消化健康预测系统。")
        st.write("请先选择您的身份，系统会根据身份调整提示和示例数据。")
        st.write("")
    with col_admin:
        st.write("")  # 占位，让按钮往下靠一点对齐标题
        st.write("")
        if st.button("🔑 管理员入口", use_container_width=True):
            st.session_state["identity"] = "管理员"
            st.rerun()

    # 每个身份的配置：图片路径、emoji 兜底、标题、描述、身份值、按钮 key
    IDENTITIES = [
        {
            "image": "assets/cards/old.jpg",
            "emoji": "👴",
            "title": "老年",
            "desc": "查看健康评分和消化状态，界面简洁，提示清晰。示例数据会预填符合老年人常见特征的数值。",
            "value": "老年",
            "key": "btn_old",
        },
        {
            "image": "assets/cards/middle.jpg",
            "emoji": "🧑",
            "title": "中年",
            "desc": "关注饮食、运动与健康的关联，查看详细指标。示例数据会预填符合中年人常见特征的数值。",
            "value": "中年",
            "key": "btn_middle",
        },
        {
            "image": "assets/cards/student.jpg",
            "emoji": "👩‍🎓",
            "title": "学生",
            "desc": "快速了解快餐和作息对消化健康的影响。示例数据会预填符合学生常见特征的数值。",
            "value": "学生",
            "key": "btn_student",
        },
    ]

    # 三张配图已预处理为统一 3:2（assets/cards/），在卡片里自然等高同宽
    cols = st.columns(3)
    for col, item in zip(cols, IDENTITIES):
        with col:
            with st.container(border=True):
                # 优先用图片，找不到就用大号 emoji 兜底
                if os.path.exists(item["image"]):
                    st.image(item["image"], use_container_width=True)
                else:
                    st.markdown(
                        f"<div style='text-align:center; font-size:72px; line-height:1.2; height:150px; display:flex; align-items:center; justify-content:center;'>{item['emoji']}</div>",
                        unsafe_allow_html=True,
                    )
                st.markdown(
                    f"<h3 style='text-align:center; color:#2e7d32;'>{item['title']}</h3>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f"<p style='text-align:center; color:#33691e; min-height:96px; line-height:1.55; font-size:15px;'>{item['desc']}</p>",
                    unsafe_allow_html=True,
                )
                if st.button(
                    f"选择{item['title']}身份",
                    use_container_width=True,
                    key=item["key"],
                    type="primary",
                ):
                    st.session_state["identity"] = item["value"]
                    st.rerun()

    st.stop()


user_type = st.session_state["identity"]


# ================== 侧边栏 ==================
# ================== 侧边栏导航（大按钮版） ==================
st.sidebar.title("导航与设置")
st.sidebar.write(f"当前身份：**{user_type}**")

if st.sidebar.button("切换身份", use_container_width=True):
    st.session_state["identity"] = None
    # 切换身份时，重置页面状态，防止管理员退出后普通用户看到管理员页面
    st.session_state["current_page"] = None
    st.rerun()

# 用 CSS 把侧边栏按钮撑大，提高点击容错
st.sidebar.markdown("""
<style>
/* 侧边栏按钮：加大高度、字体、圆角 */
div[data-testid="stSidebar"] button {
    height: 55px !important;
    font-size: 18px !important;
    font-weight: 600 !important;
    border-radius: 12px !important;
    margin-bottom: 8px !important;
    width: 100% !important;
    text-align: left !important;
    padding-left: 20px !important;
}
</style>
""", unsafe_allow_html=True)

# 根据身份动态设定导航选项和默认页面
if user_type == "管理员":
    nav_options = ["模型判断", "模型审核", "一起健身", "测试记录"]
    default_page = "模型判断"
elif user_type == "学生":
    # 一起健身面向青年群体（学生）开放
    nav_options = ["使用指南", "预测页面", "模型判断", "一起健身", "用户反馈"]
    default_page = "使用指南"
else:
    # 老年 / 中年 等非青年群体看不到一起健身入口
    nav_options = ["使用指南", "预测页面", "模型判断", "用户反馈"]
    default_page = "使用指南"

# 如果当前选中的页面不在权限范围内（例如管理员点开了预测，或普通用户点开了审核），重置为默认页面
if "current_page" not in st.session_state or st.session_state["current_page"] not in nav_options:
    st.session_state["current_page"] = default_page

for opt in nav_options:
    # 如果当前页就是这一项，加个标识或禁用
    if st.sidebar.button(
        opt,
        key=f"nav_{opt}",
        use_container_width=True,
        disabled=(st.session_state["current_page"] == opt)
    ):
        st.session_state["current_page"] = opt
        st.rerun()

page = st.session_state["current_page"]


# ================== 路由 ==================
if page == "使用指南":
    render_guide_page(user_type)
elif page == "预测页面":
    render_prediction_page(user_type, model_clf, model_reg, scaler, model_error)
elif page == "模型判断":
    render_model_judgment_page(user_type, model_clf, model_reg, scaler, model_error)
elif page == "模型审核":
    render_audit_page()
elif page == "一起健身":
    render_camera_counter_page(user_type)
elif page == "用户反馈":
    render_feedback_page()
else:
    render_test_page()