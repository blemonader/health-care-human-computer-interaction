import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from fairlearn.metrics import MetricFrame
from fairlearn.metrics import equalized_odds_difference, demographic_parity_difference
from sklearn.metrics import accuracy_score, recall_score, f1_score

from utils import age_to_group, load_audit_data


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
        f"选择要对比的{group_label}（可多选，为了对比公平性，建议至少选 2 个）",
        options=all_groups,
        default=all_groups
    )
    if len(selected_groups) == 0:
        st.info("ℹ️ 请至少选择一个群体。")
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

    # ================== 公平性指标对比（加入防呆判断） ==================
    if len(selected_groups) < 2:
        st.warning("⚠️ 公平性对比指标（EO差、DP差）需要至少 2 个群体才能计算。当前仅选择 1 个群体，因此跳过差异计算。")
    else:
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

        # 可视化（仅在 >= 2 个群体时画图）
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

    # ================== 通俗解释（无论选几个都能看） ==================
    st.subheader("9. 结果通俗解释")
    y_true_arr = np.asarray(y_true_sel)
    y_pred_arr = np.asarray(y_pred_base_sel)
    tn = int(np.sum((y_true_arr == 0) & (y_pred_arr == 0)))
    fp = int(np.sum((y_true_arr == 0) & (y_pred_arr == 1)))
    fn = int(np.sum((y_true_arr == 1) & (y_pred_arr == 0)))
    tp = int(np.sum((y_true_arr == 1) & (y_pred_arr == 1)))

    st.markdown(f"**基线模型在所选群体（共 {len(y_true_arr)} 人）上的错误分布：**")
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
    - **适用范围**：仅用于《人机交互技术》课程演示，验证公平性审计流程，不能用于真实医疗决策。
    - **改进模型的局限**：ExponentiatedGradient 只能在训练时调整样本权重，不能消除数据本身的结构性偏差。如果数据中存在真实群体差异，仅靠算法层面无法彻底消除。
    - **公平性指标解读**：EO 差和 DP 差是诊断工具，不是判决书。0 不代表完全公平，0.2 也不一定代表严重歧视，必须结合样本量、真实患病率和业务场景综合判断。
    """)
