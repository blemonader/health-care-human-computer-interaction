# -*- coding: utf-8 -*-
"""
置换重要性计算脚本
==================
核心思路："一个特征有多重要？把它的取值全打乱，看看模型表现掉多少。"
平衡准确率（balanced_accuracy_score）比普通准确率更适合二分类，因为它
对正负样本不均衡不敏感 —— 我们的 Digestive_Issues 标签就是有/无消化问题。

步骤：
  1. 在验证集（X_val_scaled, y_cls_val）上跑基线预测，算平衡准确率
  2. 对每个特征（共 7 个）：
       - 用 np.random.permutation 单独打乱这一列
       - 用打乱后的数据跑同一模型，算平衡准确率
       - 记录"基线 - 当前"的下降值（下降越多说明该特征越重要）
       - 对每个特征重复 N_REPEATS 次（避免一次打乱的偶然性）
  3. 汇总每个特征的 mean + std（标准误）
  4. 额外存下验证集上的预测正确 / 错误样本，方便页面交互时展示具体案例

输出文件：
  models/permutation_importance.pkl   核心结果：dict 形式

运行方法：
  python permutation_importance.py
"""

import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import balanced_accuracy_score
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# ---------- 配置 ----------
N_REPEATS = 20          # 每个特征重复打乱 20 次（均值越稳定）
RANDOM_SEED = 42        # 固定种子保证可复现
np.random.seed(RANDOM_SEED)

# ---------- 加载训练时保存的文件 ----------
model = joblib.load("models/rf_cls_model.pkl")
X_val_scaled = joblib.load("models/X_val_scaled.pkl")   # numpy array (已经 StandardScaler transform 过)
y_cls_val = joblib.load("models/y_cls_val.pkl")          # Series 或 array
sens_val = joblib.load("models/sens_val.pkl")             # DataFrame，有 Gender / Age

# 确保类型统一（有些 pkl 是 numpy，有些是 pandas）
X_val = np.asarray(X_val_scaled)
y_val = np.asarray(y_cls_val)

# 特征列名（和训练时 X_raw 的列顺序严格一致）
FEATURE_COLS = [
    "Fast_Food_Meals_Per_Week",
    "Average_Daily_Calories",
    "Physical_Activity_Hours_Per_Week",
    "Sleep_Hours_Per_Day",
    "Energy_Level_Score",
    "Doctor_Visits_Per_Year",
    "BMI",
]

# ---------- 基线平衡准确率 ----------
y_pred_base = model.predict(X_val)
base_score = balanced_accuracy_score(y_val, y_pred_base)
print(f"基线平衡准确率：{base_score:.4f}（验证集 {len(y_val)} 条样本）")

# ---------- 置换重要性主循环 ----------
# perm_results: 每个特征的 N_REPEATS 次"下降值"
perm_results = {name: [] for name in FEATURE_COLS}

for col_idx, col_name in enumerate(FEATURE_COLS):
    for _ in range(N_REPEATS):
        # 复制一份 X_val，单独打乱第 col_idx 列
        X_shuffled = X_val.copy()
        X_shuffled[:, col_idx] = np.random.permutation(X_shuffled[:, col_idx])

        # 用打乱后的数据预测
        y_pred_shuff = model.predict(X_shuffled)
        shuff_score = balanced_accuracy_score(y_val, y_pred_shuff)

        # 下降值（越小说明该特征越重要；负值说明打乱后反而更好 —— 说明该特征有噪声）
        drop = base_score - shuff_score
        perm_results[col_name].append(drop)

# ---------- 汇总：mean + std ----------
feature_means = {}
feature_stds = {}
for col_name in FEATURE_COLS:
    drops = np.array(perm_results[col_name])
    feature_means[col_name] = float(np.mean(drops))
    # 标准误（不是标准差，因为我们关心的是均值估计的不确定性）
    feature_stds[col_name] = float(np.std(drops, ddof=1) / np.sqrt(N_REPEATS))

print("\n========== 置换重要性汇总 ==========")
print(f"{'特征':<35} {'平均下降':>10} {'标准误':>10} {'依赖程度'}")
print("-" * 70)
# 按下降均值从大到小排序
sorted_features = sorted(FEATURE_COLS, key=lambda c: feature_means[c], reverse=True)
for col_name in sorted_features:
    mean = feature_means[col_name]
    std = feature_stds[col_name]
    if mean > 0.02:
        level = "高度依赖"
    elif mean > 0.005:
        level = "轻度依赖"
    elif mean > -0.005:
        level = "几乎不依赖"
    else:
        level = "含噪/干扰"
    print(f"{col_name:<35} {mean:>10.4f} {std:>10.4f} {level}")

# ---------- 可视化：条形图 + 误差棒 ----------
fig, ax = plt.subplots(figsize=(11, 6))

y_pos = np.arange(len(sorted_features))
means_plot = [feature_means[c] for c in sorted_features]
stds_plot = [feature_stds[c] for c in sorted_features]

# 正数（重要）蓝色，负数（干扰）红色
colors = ["#2196F3" if m >= 0 else "#F44336" for m in means_plot]

bars = ax.barh(y_pos, means_plot, xerr=stds_plot, color=colors,
               align="center", capsize=6, edgecolor="black", linewidth=0.5)

ax.set_yticks(y_pos)
# 用更短、更易读的中文名替代英文列名显示
DISPLAY_NAMES = {
    "Fast_Food_Meals_Per_Week":   "每周快餐次数",
    "Average_Daily_Calories":     "每日平均热量",
    "Physical_Activity_Hours_Per_Week": "每周运动时长",
    "Sleep_Hours_Per_Day":        "每日睡眠时长",
    "Energy_Level_Score":         "精力水平评分",
    "Doctor_Visits_Per_Year":     "每年就医次数",
    "BMI":                        "BMI 指数",
}
ax.set_yticklabels([DISPLAY_NAMES[c] for c in sorted_features], fontsize=12)
ax.set_xlabel("平衡准确率下降值（基线 − 打乱后）", fontsize=12)
ax.set_ylabel("特征", fontsize=12)
ax.set_title(f"置换重要性（重复 {N_REPEATS} 次，基线平衡准确率 = {base_score:.4f}）", fontsize=13)

# 在零值处画一条垂直参考线
ax.axvline(x=0, color="#333", linewidth=1.5, linestyle="--", label="零值参考线")
ax.legend(loc="lower right")
ax.invert_yaxis()  # 让最重要的特征在顶部
ax.grid(axis="x", alpha=0.3)

plt.tight_layout()
plt.savefig("models/permutation_importance.png", dpi=150)
print("\n置换重要性条形图已保存 models/permutation_importance.png")

# ---------- 额外：验证集上的预测正确 / 错误样本 ----------
# 为页面交互时展示"具体案例"做准备
df_val_samples = pd.DataFrame(X_val, columns=FEATURE_COLS)
df_val_samples["y_true"] = y_val
df_val_samples["y_pred"] = y_pred_base
df_val_samples["correct"] = (y_val == y_pred_base)

# 如果 sens_val 能对齐，也附上（用于后续展示性别/年龄分布）
# sens_val 原本是 DataFrame，index 可能和 X_val 的行号一致（train_test_split 后保持了顺序）
# 但保险起见只保留前 N 行，取交集
if hasattr(sens_val, "index"):
    try:
        df_val_samples["Gender"] = sens_val["Gender"].values[:len(df_val_samples)]
        df_val_samples["Age"] = sens_val["Age"].values[:len(df_val_samples)]
    except Exception:
        pass

# 随机抽 3 条正确 + 3 条错误（给页面交互时展示具体案例）
np.random.seed(RANDOM_SEED)
correct_idx = df_val_samples[df_val_samples["correct"]].index.tolist()
wrong_idx = df_val_samples[~df_val_samples["correct"]].index.tolist()
show_correct = list(np.random.choice(correct_idx, min(3, len(correct_idx)), replace=False))
show_wrong = list(np.random.choice(wrong_idx, min(3, len(wrong_idx)), replace=False))

# ---------- 打包保存 ----------
output = {
    # 核心置换重要性结果
    "feature_names": FEATURE_COLS,
    "feature_display_names": DISPLAY_NAMES,
    "base_balanced_acc": float(base_score),
    "n_repeats": N_REPEATS,
    "means": feature_means,   # dict: col_name -> mean_drop
    "stds": feature_stds,     # dict: col_name -> std_error
    # 每条特征的全部 N_REPEATS 次原始下降值（给页面展示波动分布用）
    "all_drops": perm_results,
    # 排序后的特征列表（按 mean 降序）
    "sorted_features": sorted_features,
    # 验证集样本（用于页面交互时展示具体案例）
    "val_samples": df_val_samples,
    "show_correct_idx": show_correct,
    "show_wrong_idx": show_wrong,
}

joblib.dump(output, "models/permutation_importance.pkl")
print("✅ 置换重要性结果已保存 models/permutation_importance.pkl")
