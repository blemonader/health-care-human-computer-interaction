# -*- coding: utf-8 -*-
"""
页面：模型判断
===============
回答两个问题：
  1. 模型实际使用了哪些输入数据？
  2. 哪些输入对模型的预测表现影响较大？

数据来源：
  models/permutation_importance.pkl  由 permutation_importance.py 计算生成
  fast_food_health_cleaned.csv 原始数据集（用于展示特征分布）
"""

import os
import random

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from matplotlib.patches import Patch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# 7 项特征的元信息（与 constants.py 中 FEATURE_COLUMNS 顺序严格一致）
FEATURE_META = [
    {"col": "Fast_Food_Meals_Per_Week",
     "label": "每周快餐就餐次数", "unit": "次/周",
     "desc": "一周内吃快餐（汉堡、炸鸡、外卖等）的总次数。",
     "range": "0 ~ 7", "norm": "<= 3 次/周 较为健康"},
    {"col": "Average_Daily_Calories",
     "label": "每日平均摄入热量", "unit": "千卡/天",
     "desc": "每天从所有食物中摄取的总能量。成年人一般在 1800-2500 之间。",
     "range": "1500 ~ 4000", "norm": "1800 ~ 2500 kcal/天 较为合理"},
    {"col": "Physical_Activity_Hours_Per_Week",
     "label": "每周运动时长", "unit": "小时/周",
     "desc": "有意识的运动（跑步、游泳、球类等），不含日常通勤步行。",
     "range": "0 ~ 15", "norm": ">= 3 小时/周（WHO 建议）"},
    {"col": "Sleep_Hours_Per_Day",
     "label": "每日睡眠时长", "unit": "小时/天",
     "desc": "包括夜间睡眠和白天午休的总时长。",
     "range": "4 ~ 10", "norm": "7 ~ 9 小时/天"},
    {"col": "Energy_Level_Score",
     "label": "精力水平评分", "unit": "分 (0-10)",
     "desc": "自我感知的精力充沛程度，0=疲惫，10=精神。",
     "range": "0 ~ 10", "norm": ">= 6 分"},
    {"col": "Doctor_Visits_Per_Year",
     "label": "每年就医次数", "unit": "次/年",
     "desc": "一年内因任何原因去医院的次数。",
     "range": "0 ~ 12", "norm": "<= 5 次/年"},
    {"col": "BMI",
     "label": "BMI 指数", "unit": "kg/m²",
     "desc": "体重指数 = 体重(kg) ÷ 身高(m)²。衡量肥胖程度的通用指标。",
     "range": "10 ~ 40", "norm": "18.5 ~ 24 为正常（中国标准）"},
]

COL_TO_META = {m["col"]: m for m in FEATURE_META}


@st.cache_resource
def load_perm_importance():
    pkl_path = os.path.join(MODELS_DIR, "permutation_importance.pkl")
    if not os.path.exists(pkl_path):
        return None, "缺少 permutation_importance.pkl。请先运行 `python permutation_importance.py`。"
    return joblib.load(pkl_path), None


@st.cache_resource
def load_raw_data():
    candidates = [
        os.path.join(BASE_DIR, "dataset/fast_food_health_cleaned.csv"),
        os.path.join(BASE_DIR, "dataset/fast_food_consumption_health_impact_dataset.csv"),
    ]
    for path in candidates:
        if os.path.exists(path):
            df = pd.read_csv(path)
            if "Digestive_Issues" in df.columns:
                df["Digestive_Issues"] = (
                    df["Digestive_Issues"]
                    .map({"Yes": 1, "No": 0, 1: 1, 0: 0})
                    .fillna(0).astype(int)
                )
            return df, None
    return None, "未找到原始数据集 CSV 文件。"


# 极简 CSS：统一标题和小标签的间距/颜色，不引入 emoji
CSS_COMPACT = """
<style>
h2 { margin-top: 1.2rem !important; }
h3 { margin-top: 0.8rem !important; }
.small-tag {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 12px;
    font-weight: 600;
    margin-right: 6px;
}
.tag-blue   { background: #e3f2fd; color: #1565C0; }
.tag-orange { background: #fff3e0; color: #e65100; }
.tag-red    { background: #ffebee; color: #c62828; }
</style>
"""


def render_model_judgment_page(user_type, model_clf, model_reg, scaler, model_error):
    st.markdown(CSS_COMPACT, unsafe_allow_html=True)

    st.title("模型用了哪些数据？哪些影响最大？")

    # ---------- 欢迎介绍（用人话讲，不用术语） ----------
    st.markdown(
        "您好！感谢您使用本系统。\n\n"
        "我们的模型根据您输入的 7 项指标来判断消化健康状态。"
        "但模型到底看了什么、怎么看的——多数用户并不清楚。"
        "本页面就用简单直白的方式回答两个问题："
    )
    st.markdown(
        "**① 模型实际用了哪些数据？**"
        "（我们会把用到的 7 项指标一项一项列出来，告诉您每项代表什么）"
    )
    st.markdown(
        "**② 您输入的这些指标里，哪些对预测很重要？哪些不那么重要？**"
        "（我们用一张条形图直观展示：打乱哪项数据让模型掉链子最多，"
        "那项就最关键）"
    )
    with st.expander("技术背景（可选阅读）", expanded=False):
        st.caption(
            "方法叫「置换重要性」：在验证集上先记录模型的平衡准确率，"
            "再单独打乱某一项特征的取值，重新评估。重复 20 次，"
            "用平均下降值衡量模型对该特征的依赖程度。"
        )

    st.divider()

    perm_data, perm_err = load_perm_importance()
    raw_df, raw_err = load_raw_data()

    if perm_err:
        st.error(perm_err)
        st.info("恢复操作：在项目根目录运行 `python permutation_importance.py`，然后刷新页面。")
        return
    if raw_err:
        st.warning(f"{raw_err} 特征分布部分将不可用，但重要性分析照常展示。")

    # ---------- 模型概览（简洁，别堆太多技术指标） ----------
    c1, c2 = st.columns(2)
    c1.metric("模型类型", "随机森林（二分类）",
              help="RandomForestClassifier，scikit-learn 默认超参数")
    c2.metric(f"基线平衡准确率（验证集 {len(perm_data['val_samples'])} 条）",
              f"{perm_data['base_balanced_acc']:.4f}",
              help="平衡准确率对正负样本不均衡更公平")

    st.divider()

    # ============================================================
    # 第一部分：模型实际使用的输入
    # ============================================================
    sorted_feats = perm_data["sorted_features"]
    DISPLAY_NAMES = perm_data["feature_display_names"]

    st.subheader("模型实际使用的输入特征")

    # 5 张重点特征卡片（按重要性排序 + 补 BMI）
    focus_features = list(dict.fromkeys(
        sorted_feats[:3] + ["BMI", "Physical_Activity_Hours_Per_Week"]
    ))[:5]

    feature_cards = st.columns(len(focus_features))
    for col, feat_col in zip(feature_cards, focus_features):
        meta = COL_TO_META[feat_col]
        with col:
            with st.container(border=True):
                st.markdown(f"**{meta['label']}**")
                st.caption(f"单位：{meta['unit']} · 范围：{meta['range']}")
                if raw_df is not None and feat_col in raw_df.columns:
                    vals = raw_df[feat_col].dropna()
                    st.metric("样本量", f"{len(vals)}")
                    st.metric("均值 ± 标准差", f"{vals.mean():.1f} ± {vals.std():.1f}")
                st.markdown(f"<small style='color:#666'>{meta['desc']}</small>",
                            unsafe_allow_html=True)

    # 分布图
    if raw_df is not None:
        fig_dist, axes = plt.subplots(1, 3, figsize=(13, 4))
        dist_feats = [m["col"] for m in FEATURE_META[:3]]
        for ax, feat_col in zip(axes, dist_feats):
            meta = COL_TO_META[feat_col]
            vals = raw_df[feat_col].dropna()
            ax.hist(vals, bins=20, color="#546e7a", edgecolor="white", alpha=0.85)
            ax.set_title(meta["label"], fontsize=12)
            ax.set_xlabel(meta["unit"])
            ax.set_ylabel("频数")
        plt.suptitle("原始数据集中 3 项关键特征的分布", fontsize=13)
        plt.tight_layout()
        st.pyplot(fig_dist)
        plt.close(fig_dist)

        if "Gender" in raw_df.columns or "Age" in raw_df.columns:
            c1, c2 = st.columns(2)
            if "Gender" in raw_df.columns:
                c1.markdown("**性别分布**")
                c1.bar_chart(raw_df["Gender"].value_counts(), height=180)
            if "Age" in raw_df.columns:
                age_bins = pd.cut(
                    raw_df["Age"], bins=[0, 35, 50, 100],
                    labels=["青年 (<35)", "中年 (35-50)", "老年 (>50)"]
                )
                c2.markdown("**年龄段分布**")
                c2.bar_chart(age_bins.value_counts().sort_index(), height=180)

    st.divider()

    # ============================================================
    # 第二部分：置换重要性分析（条形图 + 交互详情）
    # ============================================================
    st.subheader("置换重要性分析")

    means_arr = np.array([perm_data["means"][c] for c in sorted_feats])
    stds_arr = np.array([perm_data["stds"][c] for c in sorted_feats])
    display_names_arr = [DISPLAY_NAMES[c] for c in sorted_feats]

    # ---------- 条形图 ----------
    fig_bar, ax_bar = plt.subplots(figsize=(11, 5.5))
    y_pos = np.arange(len(sorted_feats))
    colors = ["#1565C0" if m > 0.02 else "#FF9800" if m > 0 else "#C62828" for m in means_arr]

    bars = ax_bar.barh(y_pos, means_arr, xerr=stds_arr, color=colors,
                       align="center", capsize=6, edgecolor="white", linewidth=0.5)
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(display_names_arr, fontsize=12)
    ax_bar.axvline(x=0, color="#333", linewidth=1.6, linestyle="--",
                   label="零值参考线（向左=模型变好，向右=模型变差）")
    ax_bar.set_xlabel("平衡准确率下降值（基线 − 打乱后）", fontsize=12)
    ax_bar.set_title(
        f"打乱哪项数据，让模型掉链子最多？（重复 {perm_data['n_repeats']} 次）",
        fontsize=13, pad=10
    )
    ax_bar.invert_yaxis()
    ax_bar.grid(axis="x", alpha=0.2)

    legend_elements = [
        Patch(facecolor="#1565C0", label="高度依赖（下降 > 0.02）"),
        Patch(facecolor="#FF9800", label="轻度依赖（下降 0 ~ 0.02）"),
        Patch(facecolor="#C62828", label="噪声/干扰（下降 ≤ 0）"),
    ]
    ax_bar.legend(handles=legend_elements, loc="lower right", fontsize=10)

    for bar, m in zip(bars, means_arr):
        x_off = 0.002 if m >= 0 else -0.002
        ha = "left" if m >= 0 else "right"
        ax_bar.text(m + x_off, bar.get_y() + bar.get_height() / 2,
                    f"{m:+.4f}", va="center", ha=ha, fontsize=10)

    plt.tight_layout()
    st.pyplot(fig_bar)
    plt.close(fig_bar)

    # ---------- P2: 直接在图下方告诉用户"这是整体规律" ----------
    st.info(
        "💡 **提示**：这张图回答的是「对所有人来说」的整体规律，"
        "不是在说「你某个人被判断为有消化问题，就一定是因为快餐次数多」。"
        "如果你好奇单条案例怎么回事，请往下滑到「查看某个特征的细节与具体案例」。"
    )

    st.markdown("**怎么读这张图？**")
    st.markdown(
        f"- <span class='small-tag tag-blue'>蓝色、条形很长</span> → 模型高度依赖。"
        f"本模型中 **{display_names_arr[0]}** 最关键，单独打乱就让平衡准确率下降 {means_arr[0]:.4f}。"
        "\n"
        "- <span class='small-tag tag-orange'>橙色、条形很短</span> → 轻度依赖，有帮助但非决定性。"
        "\n"
        f"- <span class='small-tag tag-red'>红色、在零值左侧（负值）</span> → 噪声/干扰。"
        f"打乱反而让模型更准。本模型中有 {sum(1 for m in means_arr if m <= 0)} 项特征属于这种情况。"
        "\n"
        "- 误差棒是每次打乱的波动范围，越长说明影响越不稳定。"
        "\n"
        "- 零值虚线左边：打乱后模型反而变好；右边：打乱后模型变差。",
        unsafe_allow_html=True,
    )

    # 折叠：关于"全局 ≠ 单条"和负值的进一步解释
    with st.expander("进一步了解：这张图不能回答什么？负值怎么理解？", expanded=False):
        st.markdown("""
**这张图能告诉您的：**
- 对整批验证样本，模型最离不开哪几项数据

**这张图不能告诉您的：**
- 某个具体人被判断为"有消化问题"，到底是被哪几个数据"推"成这样的
- 要回答后者，需要用 SHAP 值或 LIME 等更细的方法（置换重要性是"看整体"的方法）

**关于负值（红色条在零值左侧）的两种可能：**
1. 这些特征本身就是噪声 —— 合成数据集里这些列和标签没有真的因果关系
2. 多重共线性 —— 某些特征之间高度相关（比如运动时长和精力水平），打乱一个反而让模型更专注

**一个简单启示：不是所有收集到的特征都值得送进模型。**
""")

    # 精确数值表（也折叠）
    with st.expander("所有特征的精确数值（含 20 次重复的原始数据）", expanded=False):
        rows = []
        for col_name in sorted_feats:
            drops = np.array(perm_data["all_drops"][col_name])
            rows.append({
                "特征": DISPLAY_NAMES[col_name],
                "原始列名": col_name,
                "平均下降值": round(float(perm_data["means"][col_name]), 4),
                "标准误": round(float(perm_data["stds"][col_name]), 4),
                "波动范围 (min/max)": f"{drops.min():.4f} / {drops.max():.4f}",
                "重复次数": len(drops),
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.divider()

    # ---------- 交互：点击特征看详情 ----------
    st.subheader("查看某个特征的细节与具体案例")
    st.caption(
        "从下拉框选一个特征，展示它的含义、取值分布，"
        "并并列给出 1 条预测正确和 1 条预测错误的完整记录。"
    )

    feat_options = sorted_feats
    feat_labels = [
        f"{DISPLAY_NAMES[c]}  |  平均下降 {perm_data['means'][c]:+.4f}"
        for c in feat_options
    ]

    sel_label = st.selectbox("选择特征", feat_labels, key="sel_feat")
    sel_idx = feat_labels.index(sel_label)
    sel_col = feat_options[sel_idx]
    sel_meta = COL_TO_META[sel_col]

    # 依赖程度标签颜色
    sel_mean = perm_data["means"][sel_col]
    if sel_mean > 0.02:
        dep_tag = "<span class='small-tag tag-blue'>高度依赖</span>"
    elif sel_mean > 0:
        dep_tag = "<span class='small-tag tag-orange'>轻度依赖</span>"
    else:
        dep_tag = "<span class='small-tag tag-red'>噪声 / 干扰</span>"

    st.markdown(
        f"**{DISPLAY_NAMES[sel_col]}** &nbsp; {dep_tag} &nbsp; "
        f"（平均下降 {sel_mean:+.4f}）",
        unsafe_allow_html=True,
    )
    st.caption(f"{sel_meta['desc']}  ·  正常范围参考：{sel_meta['norm']}")

    val_df = perm_data["val_samples"]

    # 分布对比（原始 vs 验证集）
    if raw_df is not None and sel_col in raw_df.columns:
        col_d1, col_d2 = st.columns(2)
        with col_d1:
            fig_h1, ax = plt.subplots(figsize=(5, 3.2))
            ax.hist(raw_df[sel_col].dropna(), bins=20, color="#546e7a", edgecolor="white")
            ax.set_title("原始数据集分布")
            ax.set_xlabel(sel_meta["unit"]); ax.set_ylabel("频数")
            st.pyplot(fig_h1); plt.close(fig_h1)
        with col_d2:
            fig_h2, ax2 = plt.subplots(figsize=(5, 3.2))
            ax2.hist(val_df[sel_col], bins=20, color="#ff7043", edgecolor="white")
            ax2.set_title("验证集分布（实际评估用）")
            ax2.set_xlabel(sel_meta["unit"]); ax2.set_ylabel("频数")
            st.pyplot(fig_h2); plt.close(fig_h2)

    # 具体案例：一条正确 + 一条错误
    correct_idx = perm_data["show_correct_idx"]
    wrong_idx = perm_data["show_wrong_idx"]

    st.markdown("#### 具体案例：一条预测正确 & 一条预测错误")
    st.caption(
        "单条案例不能说明全局规律，全局规律请回到上方的置换重要性条形图。"
        f"验证集共 {len(val_df)} 条，其中正确 {int(val_df['correct'].sum())} 条、"
        f"错误 {int((~val_df['correct']).sum())} 条。刷新页面可随机换一批。"
    )

    if correct_idx and wrong_idx:
        c_idx = random.choice(correct_idx)
        w_idx = random.choice(wrong_idx)

        col_c, col_w = st.columns(2)
        for col, idx, label, is_correct in [
            (col_c, c_idx, "案例 A：模型预测正确", True),
            (col_w, w_idx, "案例 B：模型预测错误", False),
        ]:
            sample = val_df.loc[idx]
            with col:
                tag = ("<span class='small-tag tag-blue'>正确</span>" if is_correct
                       else "<span class='small-tag tag-red'>错误</span>")
                st.markdown(f"**{label}** &nbsp; {tag}", unsafe_allow_html=True)
                y_true_cn = "有消化问题" if int(sample['y_true']) == 1 else "无消化问题"
                y_pred_cn = "有消化问题" if int(sample['y_pred']) == 1 else "无消化问题"
                st.markdown(
                    f"- 该特征值：**{sample[sel_col]:.2f}** {sel_meta['unit']}\n"
                    f"- 真实情况：**{y_true_cn}** <small>（编码 {int(sample['y_true'])}）</small>\n"
                    f"- 模型判断：**{y_pred_cn}** <small>（编码 {int(sample['y_pred'])}）</small>",
                    unsafe_allow_html=True,
                )
                sample_all = (
                    sample[[m["col"] for m in FEATURE_META]]
                    .rename({m["col"]: m["label"] for m in FEATURE_META})
                )
                st.dataframe(
                    pd.DataFrame([sample_all]).T,
                    column_config={"value": "取值"},
                    use_container_width=True,
                )
