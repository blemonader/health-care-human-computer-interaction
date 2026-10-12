import streamlit as st
import pandas as pd
import joblib
from streamlit_webrtc import webrtc_streamer
import os
import numpy as np
import matplotlib.pyplot as plt
from fairlearn.metrics import MetricFrame
from fairlearn.metrics import equalized_odds_difference, demographic_parity_difference
from sklearn.metrics import accuracy_score, recall_score, f1_score

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

page = st.sidebar.radio("页面导航", ["预测页面", "模型审核"])

# 加载模型，随机森林分类模型rf_cls_model.pkl，scaler沿用训练保存的scaler.pkl
model_clf = joblib.load("rf_cls_model.pkl")
model_reg = joblib.load("reg_model.pkl")

scaler = joblib.load ("scaler.pkl")
st.set_page_config(page_title="快餐饮食与消化健康预测系统", layout="wide")



def render_prediction_page():
    # 左右分栏，left_panel和main_area是左右区域自定义名
    left_panel, main_area = st.columns([1,1], border=True)
    with left_panel:
        st.header("输入用户饮食与健康数据")
        
        st.divider()
        with st.expander("使用说明与操作提示", expanded=True):
            st.write("1. 在左侧滑动条填写饮食、运动、睡眠相关参数")
            st.write("2. 点击【预测消化健康状态】获得结果")
            st.write("3. 若录入有误，直接修改左侧滑块，再次点击预测即可重新计算")
            st.write("4. 置信度较低时，代表当前指标处于类别交界，需要仔细核对输入数据")
        
        # 快餐数据集特征，和train.py训练时X_raw字段保持完全一致
        Fast_Food_Meals_Per_Week = st.slider("每周快餐就餐次数", min_value=0.0, max_value=7.0, value=2.0)
        Average_Daily_Calories = st.slider("每日平均摄入热量", min_value=1500.0, max_value=4000.0, value=2500.0)
        Physical_Activity_Hours_Per_Week = st.slider("每周运动时长(小时)", min_value=0.0, max_value=15.0, value=4.0)
        Sleep_Hours_Per_Day = st.slider("每日睡眠时长(小时)", min_value=4.0, max_value=10.0, value=7.0)
        Energy_Level_Score = st.slider("精力水平评分", min_value=0.0, max_value=10.0, value=6.0)
        Doctor_Visits_Per_Year = st.slider("每年就医次数", min_value=0.0, max_value=12.0, value=3.0)
        BMI = st.slider("BMI指数", min_value=10.0, max_value=40.0, value=25.0)

    # 把用户输入，组装成DataFrame（和训练模型的输入格式保持一致！）
    input_data = pd.DataFrame({
        "Fast_Food_Meals_Per_Week": [Fast_Food_Meals_Per_Week],
        "Average_Daily_Calories": [Average_Daily_Calories],
        "Physical_Activity_Hours_Per_Week": [Physical_Activity_Hours_Per_Week],
        "Sleep_Hours_Per_Day": [Sleep_Hours_Per_Day],
        "Energy_Level_Score": [Energy_Level_Score],
        "Doctor_Visits_Per_Year": [Doctor_Visits_Per_Year],
        "BMI": [BMI],
    })
    with main_area:
        # 网页标题
        st.write("输入饮食与健康指标，预测用户消化健康状态")
        
        # 预测按钮
        if st.button("预测消化健康状态"):
            raw_input = input_data.values
            input_scaled = scaler.transform(raw_input)
            
            pred_issues = model_clf.predict(input_scaled)
            
            pred_score = model_reg.predict(input_scaled)
            overall_score = round(pred_score[0],2)
            
            pred_proba = model_clf.predict_proba(input_scaled)
            raw_confidence = max(pred_proba[0])*100
            confidence = round(raw_confidence,2)
            
            st.subheader("预测结果")
            
            if pred_issues[0]==0:
                result_text = "无消化问题"
            else:
                result_text = "存在消化问题"
                
            st.write(f"预测消化健康状态: {result_text}")
            st.write(f"置信度: {confidence}%")
            st.write(f"总体健康指数: {overall_score}")
            
            st.write("【结果解释】")
            if confidence < 70:
                st.warning("提示：模型置信度偏低，该组指标处于类别边界，结果仅供参考，建议复核数据。")
            elif 70 <= confidence < 90:
                st.info("模型置信度中等，可结合其他健康信息综合判断。")
            else:
                st.success("模型置信度较高，本次预测参考价值较好。")
            st.write("【适用范围说明】")
            st.write("本模型仅为课程实训演示工具，基于快餐饮食习惯与基础健康指标预测消化问题，不能替代专业医生诊断。")
            st.write("适用：饮食习惯健康初步筛查；不适用：器质性消化道疾病的临床确诊。")
    pass


def render_audit_page():
    st.title("模型审核")
    st.write("本页面用于查看模型在不同群体上的表现差异，并对比公平性改进前后的效果。")

    # 加载数据
    try:
        y_cls_test = joblib.load("y_cls_test.pkl")
        y_cls_pred_lr = joblib.load("y_cls_pred_lr.pkl")
        sens_test = joblib.load("sens_test.pkl")
    except FileNotFoundError:
        st.error("缺少必要的测试集文件（y_cls_test.pkl / y_cls_pred_lr.pkl / sens_test.pkl），请先运行训练脚本。")
        return

    has_improved = os.path.exists("y_test_pred_improved.pkl")
    if has_improved:
        y_test_pred_improved = joblib.load("y_test_pred_improved.pkl")
    else:
        st.warning("未找到改进模型预测结果 y_test_pred_improved.pkl，页面将只显示基线模型。请先运行公平性改进脚本。")

    # 分组方式选择
    st.subheader("1. 选择分组方式")
    group_option = st.selectbox(
        "按哪个维度分组？",
        ["按性别（Gender）", "按年龄段（Age Group）", "按性别 × 年龄段交叉"]
    )

    # 构造分组 Series
    def age_to_group(age):
        if age < 35:
            return "Young"
        elif age <= 50:
            return "Middle"
        else:
            return "Old"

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

    # 指标计算函数
    def calc_metrics(y_true, y_pred, sens):
        mf = MetricFrame(
            metrics={
                "准确率": accuracy_score,
                "TPR（有病抓出率）": lambda yt, yp: recall_score(yt, yp, average="binary", zero_division=0),
                "FPR（健康误判率）": lambda yt, yp: 1 - recall_score(yt, yp, pos_label=0, zero_division=0),
                "F1": lambda yt, yp: f1_score(yt, yp, average="binary", zero_division=0),
                "预测正类比例": lambda yt, yp: sum(yp == 1) / len(yp),
                "样本量": lambda yt, yp: len(yt),
            },
            y_true=y_true,
            y_pred=y_pred,
            sensitive_features=sens
        )
        return mf

    # 基线模型指标
    mf_base = calc_metrics(y_true_sel, y_pred_base_sel, groups_sel)

    st.subheader(f"3. 基线模型在各{group_label}上的表现")
    st.dataframe(mf_base.by_group.round(3))

    # 改进模型指标
    if has_improved:
        mf_imp = calc_metrics(y_true_sel, y_pred_imp_sel, groups_sel)
        st.subheader(f"4. 改进模型在各{group_label}上的表现")
        st.dataframe(mf_imp.by_group.round(3))

    # 整体公平性指标对比
    st.subheader("5. 整体公平性指标对比")
    eo_base = equalized_odds_difference(y_true_sel, y_pred_base_sel, sensitive_features=groups_sel)
    dp_base = demographic_parity_difference(y_true_sel, y_pred_base_sel, sensitive_features=groups_sel)
    col1, col2 = st.columns(2)
    with col1:
        st.metric("基线 EO 差（机会均等差）", f"{eo_base:.4f}", help="越小越公平。0 表示所有群体的 TPR 和 FPR 完全一致。")
        st.metric("基线 DP 差（人口统计学平价差）", f"{dp_base:.4f}", help="越小越公平。0 表示所有群体被预测为正类的比例相同。")
    if has_improved:
        eo_imp = equalized_odds_difference(y_true_sel, y_pred_imp_sel, sensitive_features=groups_sel)
        dp_imp = demographic_parity_difference(y_true_sel, y_pred_imp_sel, sensitive_features=groups_sel)
        with col2:
            st.metric("改进 EO 差", f"{eo_imp:.4f}", delta=f"{eo_imp - eo_base:+.4f}")
            st.metric("改进 DP 差", f"{dp_imp:.4f}", delta=f"{dp_imp - dp_base:+.4f}")

    # 可视化：各群体 TPR/FPR 对比
    st.subheader("6. 各群体 TPR 与 FPR 对比图")
    fig, ax = plt.subplots(figsize=(10, 5))
    mf_base.by_group[["TPR（有病抓出率）", "FPR（健康误判率）"]].plot(
        ax=ax, kind="bar", title=f"基线模型：各{group_label}的TPR与FPR"
    )
    ax.set_ylim(0, 1.05)
    ax.tick_params(axis="x", rotation=30)
    st.pyplot(fig)
    plt.close(fig)

    if has_improved:
        fig2, ax2 = plt.subplots(figsize=(10, 5))
        mf_imp.by_group[["TPR（有病抓出率）", "FPR（健康误判率）"]].plot(
            ax=ax2, kind="bar", title=f"改进模型：各{group_label}的TPR与FPR"
        )
        ax2.set_ylim(0, 1.05)
        ax2.tick_params(axis="x", rotation=30)
        st.pyplot(fig2)
        plt.close(fig2)

    # 通俗解释
    st.subheader("7. 结果通俗解释")

    # 计算漏判和误判
    y_true_arr = np.asarray(y_true_sel)
    y_pred_arr = np.asarray(y_pred_base_sel)
    tn = np.sum((y_true_arr == 0) & (y_pred_arr == 0))
    fp = np.sum((y_true_arr == 0) & (y_pred_arr == 1))
    fn = np.sum((y_true_arr == 1) & (y_pred_arr == 0))
    tp = np.sum((y_true_arr == 1) & (y_pred_arr == 1))

    st.markdown("**基线模型在所选群体上的错误分布：**")
    st.markdown(f"- 本来有消化问题、但被模型漏掉的人：**{fn} 人**（漏判）")
    st.markdown(f"- 本来没消化问题、但被模型误判为有问题的人：**{fp} 人**（误判）")
    st.markdown(f"- 本来有消化问题、被模型正确识别的人：{tp} 人")
    st.markdown(f"- 本来没消化问题、被模型正确识别的人：{tn} 人")

    if fn > fp:
        st.warning(f"当前模型的主要问题是**漏判**：有 {fn} 个真正需要关注的人被遗漏了，比误判的人数（{fp}）更多。")
    elif fp > fn:
        st.warning(f"当前模型的主要问题是**误判**：有 {fp} 个健康的人被误判为有问题，比漏判的人数（{fn}）更多。")
    else:
        st.info("当前模型的漏判和误判人数相等，需要结合具体场景判断哪个更严重。")

    # 数据局限性说明
    st.subheader("8. 数据局限性说明")
    st.markdown("""
    - **样本量小的群体**：如果某个群体的样本量少于 30，它的各项指标会非常不稳定，可能换一批样本就完全不同。请谨慎解读。
    - **数据集本身的性质**：当前数据集为合成数据，特征与标签的关联是人工构造的，不能代表真实世界的人群分布。
    - **模型的适用范围**：本模型仅用于课程演示，验证公平性审计的流程和方法，不能用于任何真实医疗决策。
    - **改进模型的局限**：公平性改进算法（ExponentiatedGradient）只能在训练时调整样本权重，不能消除数据本身的结构性偏差。如果数据中存在真实的群体差异，仅靠算法层面无法彻底消除。
    """)


# ================== 根据导航选择渲染哪个页面 ==================
if page == "预测页面":
    render_prediction_page()
else:
    render_audit_page()


