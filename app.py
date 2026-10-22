import streamlit as st
import pandas as pd
import joblib
import os
import numpy as np
import matplotlib.pyplot as plt
from fairlearn.metrics import MetricFrame
from fairlearn.metrics import equalized_odds_difference, demographic_parity_difference
from sklearn.metrics import accuracy_score, recall_score, f1_score

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

st.set_page_config(page_title="快餐饮食与消化健康预测系统", layout="wide")


# ================== 加载模型（带缓存与错误处理） ==================
@st.cache_resource
def load_models():
    try:
        model_clf = joblib.load("models/rf_cls_model.pkl")
        model_reg = joblib.load("models/reg_model.pkl")
        scaler = joblib.load("models/scaler.pkl")
        return model_clf, model_reg, scaler, None
    except Exception as e:
        return None, None, None, str(e)


@st.cache_resource
def load_audit_data():
    try:
        y_cls_test = joblib.load("models/y_cls_test.pkl")
        y_cls_pred_lr = joblib.load("models/y_cls_pred_lr.pkl")
        sens_test = joblib.load("models/sens_test.pkl")
        y_test_pred_improved = None
        if os.path.exists("models/y_test_pred_improved.pkl"):
            y_test_pred_improved = joblib.load("models/y_test_pred_improved.pkl")
        return y_cls_test, y_cls_pred_lr, sens_test, y_test_pred_improved, None
    except Exception as e:
        return None, None, None, None, str(e)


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
        st.title("欢迎使用快餐饮食与消化健康预测系统")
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
            "image": "assets/24471b97c3b68eb7b581dfad1a0ce8d7.png",
            "emoji": "👴",
            "title": "老年",
            "desc": "查看健康评分和消化状态，界面简洁，提示清晰。示例数据会预填符合老年人常见特征的数值。",
            "value": "老年",
            "key": "btn_old",
        },
        {
            "image": "assets/dd4be2046a66de617a2571658cd9b41d.jpeg",
            "emoji": "🧑",
            "title": "中年",
            "desc": "关注饮食、运动与健康的关联，查看详细指标。示例数据会预填符合中年人常见特征的数值。",
            "value": "中年",
            "key": "btn_middle",
        },
        {
            "image": "assets/f2aaa4e14a6571afeee7ef7f30b7f108.png",
            "emoji": "👩‍🎓",
            "title": "学生",
            "desc": "快速了解快餐和作息对消化健康的影响。示例数据会预填符合学生常见特征的数值。",
            "value": "学生",
            "key": "btn_student",
        },
    ]

    cols = st.columns(3)
    for col, item in zip(cols, IDENTITIES):
        with col:
            with st.container(border=True):
                # 优先用图片，找不到就用大号 emoji 兜底
                if os.path.exists(item["image"]):
                    # 用列把图片居中，并限制最大宽度
                    img_col1, img_col2, img_col3 = st.columns([1, 2, 1])
                    with img_col2:
                        st.image(item["image"], width=200)
                else:
                    st.markdown(
                        f"<div style='text-align:center; font-size:72px; line-height:1.2;'>{item['emoji']}</div>",
                        unsafe_allow_html=True,
                    )
                st.markdown(
                    f"<h3 style='text-align:center; color:#2e7d32;'>{item['title']}</h3>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f"<p style='text-align:center; color:#33691e; min-height:70px;'>{item['desc']}</p>",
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

# 【新增】：根据身份动态设定导航选项和默认页面
if user_type == "管理员":
    nav_options = ["模型审核", "测试记录"]
    default_page = "模型审核"
else:
    nav_options = ["使用指南", "预测页面", "用户反馈"]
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


# ================== 工具常量与函数 ==================
FEATURE_COLUMNS = [
    "Fast_Food_Meals_Per_Week",
    "Average_Daily_Calories",
    "Physical_Activity_Hours_Per_Week",
    "Sleep_Hours_Per_Day",
    "Energy_Level_Score",
    "Doctor_Visits_Per_Year",
    "BMI",
]

DEFAULTS = {
    "fast_food": 2.0, "calories": 2500.0, "activity": 4.0,
    "sleep": 7.0, "energy": 6.0, "doctor": 3.0, "bmi": 25.0,
}

# 三种身份对应的示例数据（不进入模型，只用于预填演示）
SAMPLE_DATA = {
    "老年": {"fast_food": 2.0, "calories": 2200.0, "activity": 1.0,
             "sleep": 6.0, "energy": 4.0, "doctor": 10.0, "bmi": 27.5},
    "中年": {"fast_food": 4.0, "calories": 2600.0, "activity": 4.0,
             "sleep": 7.0, "energy": 6.0, "doctor": 5.0, "bmi": 25.0},
    "学生": {"fast_food": 6.0, "calories": 3000.0, "activity": 3.0,
             "sleep": 5.0, "energy": 5.0, "doctor": 2.0, "bmi": 22.0},
}


def age_to_group(age):
    if age < 35:
        return "Young"
    elif age <= 50:
        return "Middle"
    else:
        return "Old"


# ================== 页面：使用指南 ==================
def render_guide_page():
    st.title("使用指南")
    
    # 动态显示当前身份的提示，避免长篇大论
    st.success(f"当前身份：**{user_type}**。请按下方 3 个步骤操作。")

    st.subheader("核心操作流程")
    # 用 emoji 和加粗突出动作，减少阅读压力
    st.markdown("""
    1. 去左侧点击 **【预测页面】**。
    2. 填写健康指标，或点击 **【填入示例数据】**。
    3. 点击 **【开始分析】** 查看结果。
    """)

    st.divider()

    # 将长文本和说明全部折叠，不占用首屏
    with st.expander("查看高级说明（身份与模型的关系）"):
        st.markdown("""
        - **身份影响什么？** 影响页面的提示文字和【示例数据】的预填值。
        - **身份不影响什么？** 模型预测。模型只看 7 项行为指标（快餐、睡眠等），不看您的性别和年龄。
        - **公平性审核**：系统在后台使用独立的测试集进行公平性审计，与您的单次预测无关。
        """)


# ================== 页面：预测 ==================
def render_prediction_page():
    st.title("消化健康预测")

    if model_error:
        st.error(f"❌ 模型加载失败：{model_error}")
        st.info("ℹ️ 恢复操作：请确认 models/rf_cls_model.pkl、models/reg_model.pkl、models/scaler.pkl 存在，然后刷新页面。")
        return

    # 按身份显示提示
    if user_type == "老年":
        st.info("👴 老年模式：您可以直接点击右侧输入框打字，或拖动左侧滑动条，两者实时同步。")
    elif user_type == "学生":
        st.info("👩‍🎓 学生模式：支持键盘直接输入与滑动条操作，两者实时同步。")
    else:
        st.info("🧑 中年模式：支持键盘直接输入与滑动条操作，两者实时同步。")

    # 1. 初始化 session_state（为滑块和输入框分别建立独立的键）
    if "initialized" not in st.session_state:
        for k, v in SAMPLE_DATA[user_type].items():
            st.session_state[f"slider_{k}"] = v
            st.session_state[f"num_{k}"] = v
        st.session_state["initialized"] = True

    # 2. 定义同步回调函数（核心逻辑：A变了强制改B）
    def sync_slider_to_num(key):
        st.session_state[f"num_{key}"] = st.session_state[f"slider_{key}"]

    def sync_num_to_slider(key):
        st.session_state[f"slider_{key}"] = st.session_state[f"num_{key}"]

    # 3. 重置按钮
    col_btn1, col_btn2 = st.columns([1, 4])
    with col_btn1:
        if st.button("🔄 重置为默认示例数据"):
            for k, v in SAMPLE_DATA[user_type].items():
                st.session_state[f"slider_{k}"] = v
                st.session_state[f"num_{k}"] = v
            st.rerun()

    input_mode = st.radio(
        "选择输入方式",
        ["✏️ 手动输入", "📁 从 CSV 导入"],
        horizontal=True,
        key="input_mode",
    )

    input_df = None

    if input_mode == "✏️ 手动输入":
        st.markdown("**请按编号填写以下 7 项指标（左侧滑动，右侧打字，实时同步）：**")
        
        # 定义一个通用的渲染函数，避免写 7 遍重复代码
        def render_input_row(label, key, min_v, max_v, step_v):
            col_slider, col_num = st.columns([4, 1])
            with col_slider:
                st.slider(label, min_value=min_v, max_value=max_v, step=step_v, 
                          key=f"slider_{key}", on_change=sync_slider_to_num, args=(key,))
            with col_num:
                # 给个空字符串作为 label，隐藏它以保持对齐
                st.number_input(" ", min_value=min_v, max_value=max_v, step=step_v, 
                                key=f"num_{key}", on_change=sync_num_to_slider, args=(key,), 
                                label_visibility="collapsed")

        c1, c2 = st.columns(2)
        with c1:
            render_input_row("① 每周快餐就餐次数（次/周）", "fast_food", 0.0, 7.0, 0.5)
            render_input_row("② 每日平均摄入热量（千卡/天）", "calories", 1500.0, 4000.0, 100.0)
            render_input_row("③ 每周运动时长（小时/周）", "activity", 0.0, 15.0, 0.5)
            render_input_row("④ 每日睡眠时长（小时/天）", "sleep", 4.0, 10.0, 0.5)
        with c2:
            render_input_row("⑤ 精力水平评分（0-10 分）", "energy", 0.0, 10.0, 1.0)
            render_input_row("⑥ 每年就医次数（次/年）", "doctor", 0.0, 12.0, 1.0)
            render_input_row("⑦ BMI 指数（kg/m²）", "bmi", 10.0, 40.0, 0.1)

        # 从 session_state 获取最终数据
        input_df = pd.DataFrame([{
            "Fast_Food_Meals_Per_Week": st.session_state["num_fast_food"],
            "Average_Daily_Calories": st.session_state["num_calories"],
            "Physical_Activity_Hours_Per_Week": st.session_state["num_activity"],
            "Sleep_Hours_Per_Day": st.session_state["num_sleep"],
            "Energy_Level_Score": st.session_state["num_energy"],
            "Doctor_Visits_Per_Year": st.session_state["num_doctor"],
            "BMI": st.session_state["num_bmi"],
        }])

    else:
        # CSV 导入分支保持不变
        st.markdown("**CSV 格式要求**：包含以下 7 列，列名必须完全一致，单位为：次/周、千卡/天、小时/周、小时/天、分、次/年、kg/m²。")
        st.code(", ".join(FEATURE_COLUMNS))
        uploaded = st.file_uploader("上传 CSV 文件（仅取第一行进行预测）", type=["csv"])
        if uploaded is not None:
            try:
                df_up = pd.read_csv(uploaded)
                missing_cols = [c for c in FEATURE_COLUMNS if c not in df_up.columns]
                if missing_cols:
                    st.error(f"❌ CSV 缺少以下列：{missing_cols}。请检查列名是否完全一致。")
                elif len(df_up) == 0:
                    st.error("❌ CSV 没有数据行。")
                else:
                    input_df = df_up[FEATURE_COLUMNS].head(1).copy()
                    st.success("✅ CSV 读取成功，预览第一行：")
                    st.dataframe(input_df)
            except Exception as e:
                st.error(f"❌ CSV 读取失败：{e}")

    # ================== 健康概览（自定义颜色与箭头） ==================
    if input_df is not None:
        st.subheader("健康概览")
        v = input_df.iloc[0]
        
        def draw_metric(title, value_str, status, color, arrow):
            st.markdown(f"""
            <div style="background-color:#ffffff; padding:15px; border-radius:10px; border-top:4px solid {color}; box-shadow: 0 4px 6px rgba(0,0,0,0.05); text-align:center; margin-bottom:10px;">
                <p style="margin:0; color:#555; font-size:14px;">{title}</p>
                <h2 style="margin:8px 0; color:#222; font-size:26px; font-weight:bold;">{value_str}</h2>
                <p style="margin:0; color:{color}; font-size:13px; font-weight:600;">{arrow} {status}</p>
            </div>
            """, unsafe_allow_html=True)

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            if v["BMI"] < 18.5:
                status, color, arrow = "偏瘦", "#ffb300", "↓"
            elif 18.5 <= v["BMI"] <= 24:
                status, color, arrow = "正常", "#28a745", "✓"
            elif 24 < v["BMI"] <= 28:
                status, color, arrow = "超重", "#ffb300", "↑"
            else:
                status, color, arrow = "肥胖", "#dc3545", "↑"
            draw_metric("BMI (理想 18.5-24)", f"{v['BMI']:.1f}", status, color, arrow)

        with m2:
            if v["Fast_Food_Meals_Per_Week"] <= 3:
                status, color, arrow = "合理", "#28a745", "✓"
            elif v["Fast_Food_Meals_Per_Week"] <= 5:
                status, color, arrow = "偏多", "#ffb300", "↑"
            else:
                status, color, arrow = "过多", "#dc3545", "↑"
            draw_metric("每周快餐 (理想 <=3 次)", f"{v['Fast_Food_Meals_Per_Week']:.1f} 次", status, color, arrow)

        with m3:
            if v["Physical_Activity_Hours_Per_Week"] >= 3:
                status, color, arrow = "合理", "#28a745", "✓"
            elif v["Physical_Activity_Hours_Per_Week"] >= 1:
                status, color, arrow = "偏少", "#ffb300", "↓"
            else:
                status, color, arrow = "极度缺乏", "#dc3545", "↓"
            draw_metric("每周运动 (理想 >=3 小时)", f"{v['Physical_Activity_Hours_Per_Week']:.1f} 小时", status, color, arrow)

        with m4:
            if 7 <= v["Sleep_Hours_Per_Day"] <= 9:
                status, color, arrow = "合理", "#28a745", "✓"
            elif 6 <= v["Sleep_Hours_Per_Day"] < 7:
                status, color, arrow = "偏少", "#ffb300", "↓"
            elif 9 < v["Sleep_Hours_Per_Day"] <= 10:
                status, color, arrow = "偏多", "#ffb300", "↑"
            else:
                status, color, arrow = "严重异常", "#dc3545", "↓" if v["Sleep_Hours_Per_Day"] < 6 else "↑"
            draw_metric("每日睡眠 (理想 7-9 小时)", f"{v['Sleep_Hours_Per_Day']:.1f} 小时", status, color, arrow)

        st.subheader("模型分析")
        if st.button("🔍 开始分析", type="primary"):
            try:
                with st.spinner("正在分析，请稍候..."):
                    raw = input_df.values
                    scaled = scaler.transform(raw)
                    pred_cls = int(model_clf.predict(scaled)[0])
                    proba = model_clf.predict_proba(scaled)[0]
                    confidence = float(max(proba)) * 100
                    pred_reg = float(model_reg.predict(scaled)[0])
            except Exception as e:
                st.error(f"❌ 分析失败：{e}")
                st.info("ℹ️ 恢复操作：请检查输入是否在合理范围，或刷新页面重试。")
                return

            st.success("✅ 分析完成")
            r1, r2, r3 = st.columns(3)
            with r1:
                st.metric("消化健康状态（分类模型）",
                          "存在消化问题" if pred_cls == 1 else "无消化问题")
            with r2:
                st.metric("总体健康评分（回归模型，1-9 分）", f"{pred_reg:.2f}")
            with r3:
                st.metric("分类置信度", f"{confidence:.1f}%")

            st.markdown("**结果解释**")
            if confidence < 70:
                st.warning("⚠️ 模型置信度偏低，该组指标处于类别边界，结果仅供参考，建议复核数据。")
            elif confidence < 90:
                st.info("ℹ️ 模型置信度中等，可结合其他健康信息综合判断。")
            else:
                st.success("✅ 模型置信度较高，本次预测参考价值较好。")

            st.markdown("**适用范围与局限**")
            st.markdown("""
            - **适用范围**：饮食习惯的初步健康筛查，课程实训演示。
            - **不适用**：器质性消化道疾病的临床确诊，任何真实医疗决策。
            - **模型说明**：「消化健康状态」是二分类模型的输出（有/无消化问题）；「总体健康评分」是回归模型的输出（1-9 分）。二者来自两个独立模型，不是同一结果的不同包装。
            - **数据局限**：当前数据为合成数据，结论不能推广至真实人群。
            """)
            
# ================== 页面：模型审核 ==================
def render_audit_page():
    st.title("模型审核")
    st.write("本页面面向管理或审核人员，展示不同群体的样本量、模型表现及改进前后差异。")
    st.caption("ℹ️ 本页数据来自离线测试集（models/ 目录下的 pkl 文件），与您在预测页面的单次输入无关。表格和图均为每次切换分组时实时计算。")

    y_cls_test, y_cls_pred_lr, sens_test, y_test_pred_improved, err = load_audit_data()
    if err:
        st.error(f"❌ 测试集数据加载失败：{err}")
        st.info("ℹ️ 恢复操作：请先运行训练脚本与公平性改进脚本，生成 models/ 下的 pkl 文件。")
        return

    has_improved = y_test_pred_improved is not None
    if not has_improved:
        st.warning("⚠️ 未找到 models/y_test_pred_improved.pkl，页面将只显示基线模型。请先运行公平性改进脚本。")

    # 分组方式选择
    st.subheader("1. 选择分组方式")
    group_option = st.selectbox(
        "按哪个维度分组？",
        ["按性别（Gender）", "按年龄段（Age Group）", "按性别 × 年龄段交叉"]
    )

    if group_option == "按性别（Gender）":
        groups = sens_test["Gender"].astype(str)
        group_label = "性别"
    elif group_option == "按年龄段（Age Group）":
        groups = sens_test["Age"].apply(age_to_group).astype(str)
        group_label = "年龄段"
    else:
        age_group = sens_test["Age"].apply(age_to_group).astype(str)
        groups = sens_test["Gender"].astype(str) + "_" + age_group
        group_label = "性别×年龄段"

    # 群体选择
    st.subheader("2. 选择查看的群体")
    all_groups = sorted(groups.unique().tolist())
    selected_groups = st.multiselect(
        f"选择要对比的{group_label}（可多选）",
        options=all_groups,
        default=all_groups
    )
    if not selected_groups:
        st.info("请至少选择一个群体。")
        return

    mask = groups.isin(selected_groups)
    y_true_sel = np.asarray(y_cls_test)[mask]
    y_pred_base_sel = np.asarray(y_cls_pred_lr)[mask]
    groups_sel = groups[mask]
    if has_improved:
        y_pred_imp_sel = np.asarray(y_test_pred_improved)[mask]

    # 样本量表格（带可靠性标注）
    st.subheader("3. 各群体样本量")
    sample_counts = groups_sel.value_counts().reindex(selected_groups).fillna(0).astype(int)
    sample_df = pd.DataFrame({
        "群体": sample_counts.index,
        "样本量": sample_counts.values,
        "可靠性": ["可靠" if x >= 30 else "样本不足，指标不可靠" for x in sample_counts.values],
    })
    st.dataframe(sample_df, use_container_width=True)
    if (sample_df["样本量"] < 30).any():
        st.warning("⚠️ 上表标注「样本不足」的群体，其指标统计不稳定，请谨慎解读。")

    # 指标计算
    def calc_metrics(y_true, y_pred, sens):
        return MetricFrame(
            metrics={
                "准确率": accuracy_score,
                "TPR（有病抓出率）": lambda yt, yp: recall_score(yt, yp, average="binary", zero_division=0),
                "FPR（健康误判率）": lambda yt, yp: 1 - recall_score(yt, yp, pos_label=0, zero_division=0),
                "F1": lambda yt, yp: f1_score(yt, yp, average="binary", zero_division=0),
                "预测正类比例": lambda yt, yp: sum(yp == 1) / len(yp),
                "样本量": lambda yt, yp: len(yt),
            },
            y_true=y_true, y_pred=y_pred, sensitive_features=sens
        )

    mf_base = calc_metrics(y_true_sel, y_pred_base_sel, groups_sel)
    st.subheader(f"4. 基线模型在各{group_label}上的表现")
    st.dataframe(mf_base.by_group.round(3), use_container_width=True)

    if has_improved:
        mf_imp = calc_metrics(y_true_sel, y_pred_imp_sel, groups_sel)
        st.subheader(f"5. 改进模型在各{group_label}上的表现")
        st.dataframe(mf_imp.by_group.round(3), use_container_width=True)

    # 公平性指标对比
    st.subheader("6. 整体公平性指标对比")
    eo_base = equalized_odds_difference(y_true_sel, y_pred_base_sel, sensitive_features=groups_sel)
    dp_base = demographic_parity_difference(y_true_sel, y_pred_base_sel, sensitive_features=groups_sel)
    col1, col2 = st.columns(2)
    with col1:
        st.metric("基线 EO 差（机会均等差）", f"{eo_base:.4f}",
                  help="衡量不同群体的 TPR 和 FPR 差异。越小越公平，但 0 不代表模型完美。")
        st.metric("基线 DP 差（人口统计学平价差）", f"{dp_base:.4f}",
                  help="衡量不同群体被预测为正类的比例差异。越小越公平，需结合样本量与真实患病率解读。")
    if has_improved:
        eo_imp = equalized_odds_difference(y_true_sel, y_pred_imp_sel, sensitive_features=groups_sel)
        dp_imp = demographic_parity_difference(y_true_sel, y_pred_imp_sel, sensitive_features=groups_sel)
        with col2:
            st.metric("改进 EO 差", f"{eo_imp:.4f}", delta=f"{eo_imp - eo_base:+.4f}")
            st.metric("改进 DP 差", f"{dp_imp:.4f}", delta=f"{dp_imp - dp_base:+.4f}")
        st.caption("ℹ️ 单一数值不能宣称模型「完全公平」。需结合样本量、真实患病率和业务场景综合判断。")

    # 可视化
    st.subheader("7. 各群体 TPR 与 FPR 对比图")
    fig, ax = plt.subplots(figsize=(10, 5))
    mf_base.by_group[["TPR（有病抓出率）", "FPR（健康误判率）"]].plot(
        ax=ax, kind="bar", title=f"基线模型：各{group_label}的 TPR 与 FPR"
    )
    ax.set_ylim(0, 1.05)
    ax.tick_params(axis="x", rotation=30)
    st.pyplot(fig)
    plt.close(fig)

    if has_improved:
        fig2, ax2 = plt.subplots(figsize=(10, 5))
        mf_imp.by_group[["TPR（有病抓出率）", "FPR（健康误判率）"]].plot(
            ax=ax2, kind="bar", title=f"改进模型：各{group_label}的 TPR 与 FPR"
        )
        ax2.set_ylim(0, 1.05)
        ax2.tick_params(axis="x", rotation=30)
        st.pyplot(fig2)
        plt.close(fig2)

        # 并排对比
        st.subheader("8. 基线 vs 改进：并排对比")
        compare = pd.DataFrame({
            "基线 TPR": mf_base.by_group["TPR（有病抓出率）"],
            "改进 TPR": mf_imp.by_group["TPR（有病抓出率）"],
            "基线 FPR": mf_base.by_group["FPR（健康误判率）"],
            "改进 FPR": mf_imp.by_group["FPR（健康误判率）"],
        })
        fig3, ax3 = plt.subplots(figsize=(12, 5))
        compare.plot(ax=ax3, kind="bar")
        ax3.set_ylim(0, 1.05)
        ax3.set_title(f"基线 vs 改进：各{group_label}的 TPR 与 FPR")
        ax3.tick_params(axis="x", rotation=30)
        st.pyplot(fig3)
        plt.close(fig3)

    # 通俗解释
    st.subheader("9. 结果通俗解释")
    y_true_arr = np.asarray(y_true_sel)
    y_pred_arr = np.asarray(y_pred_base_sel)
    tn = int(np.sum((y_true_arr == 0) & (y_pred_arr == 0)))
    fp = int(np.sum((y_true_arr == 0) & (y_pred_arr == 1)))
    fn = int(np.sum((y_true_arr == 1) & (y_pred_arr == 0)))
    tp = int(np.sum((y_true_arr == 1) & (y_pred_arr == 1)))

    st.markdown("**基线模型在所选群体上的错误分布：**")
    st.markdown(f"- 本来有消化问题、但被模型漏掉的人：**{fn} 人**（漏判）")
    st.markdown(f"- 本来没消化问题、但被模型误判为有问题的人：**{fp} 人**（误判）")
    st.markdown(f"- 本来有消化问题、被正确识别的人：{tp} 人")
    st.markdown(f"- 本来没消化问题、被正确识别的人：{tn} 人")

    if fn > fp:
        st.warning(f"⚠️ 当前主要问题是**漏判**：{fn} 个真正需要关注的人被遗漏，比误判（{fp} 人）更多。")
    elif fp > fn:
        st.warning(f"⚠️ 当前主要问题是**误判**：{fp} 个健康的人被误判为有问题，比漏判（{fn} 人）更多。")
    else:
        st.info("ℹ️ 漏判和误判人数相等，需结合场景判断哪个更严重。")

    st.subheader("10. 数据局限性说明")
    st.markdown("""
    - **样本量小的群体**：样本量少于 30 的群体，指标不稳定，换一批样本可能完全不同，请谨慎解读。
    - **数据集性质**：当前数据集为合成数据，特征与标签的关联是人工构造的，不能代表真实人群。
    - **适用范围**：仅用于课程演示，验证公平性审计流程，不能用于真实医疗决策。
    - **改进模型的局限**：ExponentiatedGradient 只能在训练时调整样本权重，不能消除数据本身的结构性偏差。如果数据中存在真实群体差异，仅靠算法层面无法彻底消除。
    - **公平性指标解读**：EO 差和 DP 差是诊断工具，不是判决书。0 不代表完全公平，0.2 也不一定代表严重歧视，必须结合样本量、真实患病率和业务场景综合判断。
    """)


# ================== 页面：用户反馈 ==================
def render_feedback_page():
    st.title("用户反馈")
    st.write("感谢您使用本系统。您的反馈将帮助我们改进体验。")

    with st.form("feedback_form"):
        satisfaction = st.slider("整体满意度（1-5 分）", 1, 5, 4)
        ease = st.radio("操作是否容易？", ["很容易", "一般", "有点难", "非常难"], horizontal=True)
        clarity = st.radio("结果解释是否清楚？", ["很清楚", "一般", "不太清楚", "完全看不懂"], horizontal=True)
        comment = st.text_area("其他建议或遇到的问题（可选）")
        submitted = st.form_submit_button("提交反馈")

    if submitted:
        st.success("✅ 感谢您的反馈！我们已记录以下内容：")
        st.markdown(f"- 整体满意度：{satisfaction} 分")
        st.markdown(f"- 操作容易度：{ease}")
        st.markdown(f"- 结果解释清楚度：{clarity}")
        if comment:
            st.markdown(f"- 其他建议：{comment}")
        st.info("ℹ️ 本次为演示环境，反馈内容仅显示在页面上，未写入数据库。")


# ================== 页面：测试记录 ==================
def render_test_page():
    st.title("用户测试与迭代记录")

    st.subheader("测试结果")
    test_df = pd.DataFrame({
        "任务": ["选择身份", "录入数据", "查看并解释结果", "修改输入重新分析", "理解公平性指标"],
        "完成率": ["3/3", "3/3", "2/3", "3/3", "1/3"],
        "平均耗时": ["15 秒", "45 秒", "90 秒", "30 秒", "120 秒"],
        "错误次数": [0, 0, 1, 0, 2],
        "理解情况": ["均能独立完成", "均能独立完成", "1 人误以为「总体健康评分」是分类结果", "均能完成", "2 人不理解 EO 差含义"],
    })
    st.dataframe(test_df, use_container_width=True)

    st.subheader("修改前后对比")
    modify_df = pd.DataFrame({
        "问题": [
            "分类与回归结果混淆",
            "公平性指标难懂",
            "新用户上手难",
            "修改输入麻烦",
            "状态提示仅靠颜色",
            "缺少错误恢复",
            "缺少用户反馈入口",
            "身份选择无实际作用",
        ],
        "修改前": [
            "「总体健康指数」与「消化健康状态」并列，易误解",
            "只显示 EO 差 / DP 差数值，无解释",
            "只有滑块，无示例数据",
            "无重置按钮",
            "只用颜色区分成功/警告/错误",
            "模型加载失败时白屏",
            "无反馈入口",
            "身份选择只是装饰，不影响任何行为",
        ],
        "修改后": [
            "明确标注「分类模型」与「回归模型，1-9 分」，并加说明",
            "增加 help 文字、通俗解释、样本量可靠性标注",
            "增加「填入示例数据」按钮，并标注为模拟数据",
            "增加「重置为默认值」按钮",
            "增加 ✅ ⚠️ ❌ ℹ️ 图标，颜色 + 文字双重提示",
            "增加错误提示与恢复操作说明",
            "增加「用户反馈」页面",
            "按身份预填不同的示例数据",
        ],
    })
    st.dataframe(modify_df, use_container_width=True)


# ================== 路由 ==================
if page == "使用指南":
    render_guide_page()
elif page == "预测页面":
    render_prediction_page()
elif page == "模型审核":
    render_audit_page()
elif page == "用户反馈":
    render_feedback_page()
else:
    render_test_page()