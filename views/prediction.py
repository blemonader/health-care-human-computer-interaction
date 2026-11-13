import pandas as pd
import streamlit as st
from streamlit_extras.scroll_to_element import scroll_to_element

from constants import FEATURE_COLUMNS, SAMPLE_DATA

import os
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")


# ================== 页面：预测 ==================
def render_prediction_page(user_type, model_clf, model_reg, scaler, model_error):
    st.title("消化健康预测")

    # ================== 老年人模式：字体放大 ==================
    if user_type == "老年":
        st.markdown("""
        <style>
        /* 全局放大基础字号 */
        html, body, [class*="css"] { font-size: 20px !important; }
        /* 让输入框和滑块看起来更大 */
        .stSlider, .stNumberInput { transform: scale(1.1); transform-origin: left; }
        </style>
        """, unsafe_allow_html=True)

    if model_error:
        st.error(f"❌ 模型加载失败：{model_error}")
        st.info("ℹ️ 恢复操作：请确认 models/rf_cls_model.pkl、models/reg_model.pkl、models/scaler.pkl 存在，然后刷新页面。")
        return

    # 按身份显示提示
    if user_type == "老年":
        st.info("👴 老年模式：您可以直接点击右侧输入框打字，或拖动左侧滑动条。字体已为您放大。")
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

        # ================== 老年人模式：单列布局；其他身份：双列布局 ==================
        if user_type == "老年":
            # 单列布局（一行一个指标）
            render_input_row("① 每周快餐就餐次数（次/周）", "fast_food", 0.0, 7.0, 0.5)
            render_input_row("② 每日平均摄入热量（千卡/天）", "calories", 1500.0, 4000.0, 100.0)
            render_input_row("③ 每周运动时长（小时/周）", "activity", 0.0, 15.0, 0.5)
            render_input_row("④ 每日睡眠时长（小时/天）", "sleep", 4.0, 10.0, 0.5)
            render_input_row("⑤ 精力水平评分（0-10 分）", "energy", 0.0, 10.0, 1.0)
            render_input_row("⑥ 每年就医次数（次/年）", "doctor", 0.0, 12.0, 1.0)
            render_input_row("⑦ BMI 指数（kg/m²）", "bmi", 10.0, 40.0, 0.1)
        else:
            # 双列布局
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

            # ================== 结果区域（加上 key，用于自动滚动） ==================
            with st.container(key="result_section"):
                st.success("✅ 分析完成")
                
                # ================== 老年人模式：极简大字结果 ==================
                if user_type == "老年":
                    # 用大号字体突出结论
                    st.markdown(f"<h2 style='color: {'#dc3545' if pred_cls == 1 else '#28a745'};'>消化状态：{'存在消化问题' if pred_cls == 1 else '无消化问题'}</h2>", unsafe_allow_html=True)
                    st.markdown(f"<h2 style='color: #0056b3;'>健康评分：{pred_reg:.1f} 分</h2>", unsafe_allow_html=True)
                    
                    if confidence < 70:
                        st.warning("⚠️ 结果仅供参考，建议复核。")
                    else:
                        st.success("✅ 结果可靠。")
                        
                    st.markdown("---")
                    st.markdown("**如有疑问，请咨询专业医生。**")
                    
                    # 把长篇大论收起来
                    with st.expander("查看模型说明与局限（不建议老年人阅读）"):
                        st.markdown("""
                        - **适用范围**：饮食习惯的初步健康筛查，课程实训演示。
                        - **不适用**：器质性消化道疾病的临床确诊，任何真实医疗决策。
                        - **模型说明**：来自两个独立模型。
                        - **数据局限**：合成数据，结论不能推广。
                        """)
                
                # ================== 其他模式（学生、中年）：保持原有详细展示 ==================
                else:
                    r1, r2, r3 = st.columns(3)
                    with r1:
                        st.metric("消化健康状态（分类模型）",
                                  "存在消化问题" if pred_cls == 1 else "无消化问题")
                    with r2:
                        st.metric("总体健康评分（回归模型，1-9 分）", f"{pred_reg:.2f}")
                    with r3:
                        st.metric("分类置信度", f"{confidence:.1f}%")

                    # ================== 学生模式：专属健康行动建议 ==================
                    if user_type == "学生":
                        st.markdown("**💡 专属行动建议**")
                        if pred_cls == 1 or pred_reg < 5:
                            st.warning("⚠️ **注意饮食，多运动！** 你的消化状态或健康评分偏低。建议减少快餐频率，每天保证充足睡眠，并增加每周的运动量。")
                            img_path = os.path.join(ASSETS_DIR, "659a20116e9a3802ab3717a576aeeec2.jpeg")
                            st.image(img_path)
                        elif pred_reg < 7:
                            st.info("💡 **状态尚可，需保持。** 建议适当调整作息，均衡饮食。")
                        else:
                            st.success("🎉 **状态不错！** 继续保持良好的饮食和运动习惯。")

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

            # ================== 核心：自动滚动到结果区域 ==================
            # 放在结果渲染完成之后，触发页面下滑
            scroll_to_element("result_section", alignment="start")