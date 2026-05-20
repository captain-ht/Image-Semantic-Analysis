"""
Task 1: 标称属性天气问题的朴素贝叶斯分类器 (Nominal Naive Bayes)
===================================================================
数据集: weatherNominal.mat — 所有属性均为标称/类别型
实现: 从头构建多项式朴素贝叶斯（含 Laplace 平滑）
对比: 程序计算结果 vs 手动计算结果

数据集 (weatherNominal.mat 中提取):
--------------------------------------------------------------
#   Outlook   Temperature   Humidity   Windy   Play
--------------------------------------------------------------
1   Sunny     Hot           High       FALSE   No
2   Sunny     Hot           High       TRUE    No
3   Overcast  Hot           High       FALSE   Yes
4   Rainy     Mild          High       FALSE   Yes
5   Rainy     Cool          Normal     FALSE   Yes
6   Rainy     Cool          Normal     TRUE    No
7   Overcast  Cool          Normal     TRUE    Yes
8   Sunny     Mild          High       FALSE   No
9   Sunny     Cool          Normal     FALSE   Yes
10  Rainy     Mild          Normal     FALSE   Yes
11  Sunny     Mild          Normal     TRUE    Yes
12  Overcast  Mild          High       TRUE    Yes
13  Overcast  Hot           Normal     FALSE   Yes
14  Rainy     Mild          High       TRUE    No
--------------------------------------------------------------
"""

import numpy as np
from collections import defaultdict
import math

# ============================================================
# 1. 数据集
# ============================================================

# 数据来自 weatherNominal.mat (MATLAB table -> 手动解析提取)
# 标称属性值用字符串表示

data = [
    # Outlook, Temperature, Humidity, Windy, Play
    ["Sunny",    "Hot",   "High",   "FALSE", "No"],
    ["Sunny",    "Hot",   "High",   "TRUE",  "No"],
    ["Overcast", "Hot",   "High",   "FALSE", "Yes"],
    ["Rainy",    "Mild",  "High",   "FALSE", "Yes"],
    ["Rainy",    "Cool",  "Normal", "FALSE", "Yes"],
    ["Rainy",    "Cool",  "Normal", "TRUE",  "No"],
    ["Overcast", "Cool",  "Normal", "TRUE",  "Yes"],
    ["Sunny",    "Mild",  "High",   "FALSE", "No"],
    ["Sunny",    "Cool",  "Normal", "FALSE", "Yes"],
    ["Rainy",    "Mild",  "Normal", "FALSE", "Yes"],
    ["Sunny",    "Mild",  "Normal", "TRUE",  "Yes"],
    ["Overcast", "Mild",  "High",   "TRUE",  "Yes"],
    ["Overcast", "Hot",   "Normal", "FALSE", "Yes"],
    ["Rainy",    "Mild",  "High",   "TRUE",  "No"],
]

columns = ["Outlook", "Temperature", "Humidity", "Windy", "Play"]
target_idx = 4  # Play 的列索引


# ============================================================
# 2. 朴素贝叶斯分类器实现 (标称属性 + Laplace 平滑)
# ============================================================

class NominalNaiveBayes:
    """
    标称属性朴素贝叶斯分类器

    P(C_k | x) ∝ P(C_k) × Π_i P(x_i | C_k)

    其中:
      - P(C_k): 类先验概率 (prior)
      - P(x_i | C_k): 条件概率 (likelihood), 使用 Laplace 平滑
    """

    def __init__(self, laplace_smoothing=1):
        self.alpha = laplace_smoothing  # Laplace 平滑参数
        self.priors = {}                # P(C_k)
        self.likelihoods = {}           # P(attr_val | class)
        self.classes = []               # 所有类别
        self.attr_names = []            # 属性名列表 (不含 target)
        self.attr_values = {}           # 每个属性的可能取值

    def fit(self, X, y, attr_names):
        """
        训练分类器

        Parameters:
        - X: list of list, 特征矩阵 (每行为一条记录)
        - y: list, 类别标签
        - attr_names: list, 属性名列表
        """
        self.attr_names = attr_names
        self.classes = list(set(y))
        n = len(y)  # 总样本数

        # 统计每个属性的所有可能取值
        n_attrs = len(X[0])
        self.attr_values = {}
        for j in range(n_attrs):
            self.attr_values[j] = list(set(row[j] for row in X))

        # --- 计算先验概率 P(C_k) ---
        for c in self.classes:
            self.priors[c] = sum(1 for label in y if label == c) / n

        # --- 计算条件概率 P(attr_val | class), 使用 Laplace 平滑 ---
        self.likelihoods = {}
        for j in range(n_attrs):
            attr_vals = self.attr_values[j]
            for c in self.classes:
                # 筛选出类别为 c 的样本
                class_samples = [X[i] for i in range(n) if y[i] == c]
                n_c = len(class_samples)  # 类别 c 的样本数
                n_v = len(attr_vals)      # 该属性的取值数

                for val in attr_vals:
                    count = sum(1 for s in class_samples if s[j] == val)
                    # Laplace 平滑: (count + alpha) / (n_c + alpha * n_v)
                    self.likelihoods[(j, val, c)] = (count + self.alpha) / (n_c + self.alpha * n_v)

    def predict_single(self, x):
        """
        对单条样本预测，返回所有类别的后验概率和预测结果
        """
        posteriors = {}
        for c in self.classes:
            # log 空间计算避免下溢
            log_prob = math.log(self.priors[c])
            for j, val in enumerate(x):
                key = (j, val, c)
                if key in self.likelihoods:
                    log_prob += math.log(self.likelihoods[key])
                else:
                    # 未见过的值: 使用 Laplace 平滑的默认值
                    log_prob += math.log(1.0 / 1000)  # 极小概率
            posteriors[c] = math.exp(log_prob)

        # 归一化
        total = sum(posteriors.values())
        for c in self.classes:
            posteriors[c] /= total

        # 返回最大后验概率的类别
        pred = max(posteriors, key=posteriors.get)
        return pred, posteriors

    def print_model(self):
        """打印模型参数"""
        print("=" * 70)
        print("模型参数 (Model Parameters)")
        print("=" * 70)

        print(f"\nLaplace 平滑参数 α = {self.alpha}\n")

        print("先验概率 P(Play):")
        for c in self.classes:
            print(f"  P(Play={c}) = {self.priors[c]:.6f}")

        print(f"\n条件概率 P(属性值 | Play), 使用 Laplace 平滑:")
        for j in range(len(self.attr_names)):
            print(f"\n  属性: {self.attr_names[j]}")
            print(f"  {'取值':<12} " + " ".join(f"{'P(|'+c+')':<20}" for c in self.classes))
            for val in self.attr_values[j]:
                row_str = f"  {val:<12}"
                for c in self.classes:
                    p = self.likelihoods.get((j, val, c), 0)
                    row_str += f" {p:<20.6f}"
                print(row_str)


# ============================================================
# 3. 手动计算 (Manual Calculation)
# ============================================================

def manual_calculation():
    """
    手动逐步计算朴素贝叶斯，用于与程序结果对比。

    以测试样本: x = [Sunny, Cool, High, TRUE] 为例
    """
    print("=" * 70)
    print("手动计算 (Manual Calculation)")
    print("=" * 70)

    # 测试样本
    x_test = ["Sunny", "Cool", "High", "TRUE"]
    print(f"\n测试样本: Outlook=Sunny, Temperature=Cool, Humidity=High, Windy=TRUE\n")

    # 统计信息 (直接从数据集中手工统计)
    # 类别分布
    n_total = 14
    n_yes = 9   # Play=Yes 的数量
    n_no = 5    # Play=No 的数量

    print(f"步骤 1: 先验概率 P(Play)")
    print(f"  总样本数 N = {n_total}")
    print(f"  Play=Yes: {n_yes} 条, Play=No: {n_no} 条")
    print(f"  P(Play=Yes) = {n_yes}/{n_total} = {n_yes/n_total:.6f}")
    print(f"  P(Play=No)  = {n_no}/{n_total} = {n_no/n_total:.6f}")

    # 条件概率 - 手工统计
    # Play=Yes: 9条 (索引 2,3,4,6,8,9,10,11,12)
    # Play=No:  5条 (索引 0,1,5,7,13)

    manual_stats = {
        "Outlook": {
            "Yes": {"Sunny": 2, "Overcast": 4, "Rainy": 3},
            "No":  {"Sunny": 3, "Overcast": 0, "Rainy": 2},
        },
        "Temperature": {
            "Yes": {"Hot": 2, "Mild": 4, "Cool": 3},
            "No":  {"Hot": 2, "Mild": 2, "Cool": 1},
        },
        "Humidity": {
            "Yes": {"High": 3, "Normal": 6},
            "No":  {"High": 4, "Normal": 1},
        },
        "Windy": {
            "Yes": {"FALSE": 6, "TRUE": 3},
            "No":  {"FALSE": 2, "TRUE": 3},
        },
    }

    alpha = 1  # Laplace 平滑

    for attr_name, stats in manual_stats.items():
        print(f"\n  属性: {attr_name}")
        for cls in ["Yes", "No"]:
            n_c = n_yes if cls == "Yes" else n_no
            n_v = len(stats[cls])  # 该属性取值数
            for val, count in stats[cls].items():
                p = (count + alpha) / (n_c + alpha * n_v)
                print(f"    P({attr_name}={val} | Play={cls}) = ({count} + {alpha}) / ({n_c} + {alpha} × {n_v}) = {p:.6f}")

    # 测试样本计算后验概率
    print(f"\n步骤 2: 计算后验概率 P(Play | x_test)")
    print(f"  测试样本: {x_test}")

    print(f"\n  P(Play=Yes | x) ∝ P(Yes) × P(Sunny|Yes) × P(Cool|Yes) × P(High|Yes) × P(TRUE|Yes)")
    # 计算每个因子
    p_sunny_yes = (2 + 1) / (9 + 1 * 3)
    p_cool_yes  = (3 + 1) / (9 + 1 * 3)
    p_high_yes  = (3 + 1) / (9 + 1 * 2)
    p_true_yes  = (3 + 1) / (9 + 1 * 2)
    posterior_yes = (9/14) * p_sunny_yes * p_cool_yes * p_high_yes * p_true_yes
    print(f"    = {9/14:.6f} × {p_sunny_yes:.6f} × {p_cool_yes:.6f} × {p_high_yes:.6f} × {p_true_yes:.6f}")
    print(f"    = {posterior_yes:.10f}")

    print(f"\n  P(Play=No | x) ∝ P(No) × P(Sunny|No) × P(Cool|No) × P(High|No) × P(TRUE|No)")
    p_sunny_no = (3 + 1) / (5 + 1 * 3)
    p_cool_no  = (1 + 1) / (5 + 1 * 3)
    p_high_no  = (4 + 1) / (5 + 1 * 2)
    p_true_no  = (3 + 1) / (5 + 1 * 2)
    posterior_no = (5/14) * p_sunny_no * p_cool_no * p_high_no * p_true_no
    print(f"    = {5/14:.6f} × {p_sunny_no:.6f} × {p_cool_no:.6f} × {p_high_no:.6f} × {p_true_no:.6f}")
    print(f"    = {posterior_no:.10f}")

    # 归一化
    total = posterior_yes + posterior_no
    post_yes_norm = posterior_yes / total
    post_no_norm = posterior_no / total

    print(f"\n步骤 3: 归一化")
    print(f"  归一化因子 = {posterior_yes:.10f} + {posterior_no:.10f} = {total:.10f}")
    print(f"  P(Play=Yes | x) = {posterior_yes:.10f} / {total:.10f} = {post_yes_norm:.6f}")
    print(f"  P(Play=No  | x) = {posterior_no:.10f} / {total:.10f} = {post_no_norm:.6f}")

    print(f"\n  预测结果: Play = {'Yes' if post_yes_norm > post_no_norm else 'No'}")
    print(f"  置信度: {max(post_yes_norm, post_no_norm):.6f}")

    return {
        "posterior_yes": post_yes_norm,
        "posterior_no": post_no_norm,
        "prediction": "Yes" if post_yes_norm > post_no_norm else "No"
    }


# ============================================================
# 4. 程序计算与对比
# ============================================================

def program_calculation():
    """使用实现的分类器进行训练和预测"""
    print("\n" + "=" * 70)
    print("程序计算 (Program Calculation)")
    print("=" * 70)

    # 准备数据
    X = [row[:4] for row in data]  # 特征 (前4列)
    y = [row[4] for row in data]    # 标签 (Play)

    # 训练
    nb = NominalNaiveBayes(laplace_smoothing=1)
    nb.fit(X, y, columns[:4])
    nb.print_model()

    return nb


def compare_and_test(nb, manual_result):
    """对比程序和手动计算结果"""
    print("\n" + "=" * 70)
    print("结果对比 (Comparison: Program vs Manual)")
    print("=" * 70)

    x_test = ["Sunny", "Cool", "High", "TRUE"]

    # 程序预测
    pred_prog, post_prog = nb.predict_single(x_test)

    print(f"\n测试样本: {dict(zip(columns[:4], x_test))}")
    print(f"\n{'方法':<20} {'P(Play=Yes)':<20} {'P(Play=No)':<20} {'预测':<10}")
    print("-" * 70)
    print(f"{'手动计算':<20} {manual_result['posterior_yes']:<20.10f} {manual_result['posterior_no']:<20.10f} {manual_result['prediction']:<10}")
    print(f"{'程序计算':<20} {post_prog['Yes']:<20.10f} {post_prog['No']:<20.10f} {pred_prog:<10}")

    # 检查是否一致
    eps = 1e-10
    yes_match = abs(manual_result['posterior_yes'] - post_prog['Yes']) < eps
    no_match = abs(manual_result['posterior_no'] - post_prog['No']) < eps
    pred_match = manual_result['prediction'] == pred_prog

    print(f"\n{'─' * 70}")
    if yes_match and no_match and pred_match:
        print("✓ 结论: 程序计算结果与手动计算结果完全一致！")
    else:
        print("✗ 结论: 存在差异")
        if not yes_match:
            print(f"  P(Yes) 差异: |{manual_result['posterior_yes']:.10f} - {post_prog['Yes']:.10f}| = {abs(manual_result['posterior_yes'] - post_prog['Yes']):.2e}")
        if not no_match:
            print(f"  P(No)  差异: |{manual_result['posterior_no']:.10f} - {post_prog['No']:.10f}| = {abs(manual_result['posterior_no'] - post_prog['No']):.2e}")
    print(f"{'─' * 70}")

    return yes_match and no_match and pred_match


# ============================================================
# 5. 测试所有样本
# ============================================================

def test_all_samples(nb):
    """在所有训练样本上测试分类器"""
    print("\n" + "=" * 70)
    print("全样本预测 (Prediction on All Training Samples)")
    print("=" * 70)

    X = [row[:4] for row in data]
    y_true = [row[4] for row in data]

    correct = 0
    print(f"\n{'#':<4} {'Outlook':<10} {'Temp':<6} {'Humidity':<10} {'Windy':<8} {'实际':<6} {'预测':<6} {'正确?':<8}")
    print("-" * 75)
    for i, (x, true_label) in enumerate(zip(X, y_true)):
        pred, post = nb.predict_single(x)
        is_correct = "✓" if pred == true_label else "✗"
        if pred == true_label:
            correct += 1
        print(f"{i+1:<4} {x[0]:<10} {x[1]:<6} {x[2]:<10} {x[3]:<8} {true_label:<6} {pred:<6} {is_correct:<8}")

    acc = correct / len(y_true)
    print(f"\n准确率: {correct}/{len(y_true)} = {acc:.4f} ({acc*100:.2f}%)")


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    print("\n" + "█" * 70)
    print("任务 1: 标称属性天气问题的朴素贝叶斯分类器")
    print("Task 1: Nominal Naive Bayes for Weather Dataset")
    print("█" * 70)

    # 1. 手动计算
    manual_result = manual_calculation()

    # 2. 程序计算
    nb = program_calculation()

    # 3. 对比
    match = compare_and_test(nb, manual_result)

    # 4. 全样本测试
    test_all_samples(nb)

    print("\n" + "=" * 70)
    print("Task 1 完成")
    print("=" * 70)
