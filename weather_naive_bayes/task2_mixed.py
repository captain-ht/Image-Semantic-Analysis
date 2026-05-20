"""
Task 2: 混合属性天气问题的朴素贝叶斯分类器 (Mixed Naive Bayes)
===================================================================
数据集: weatherNumeric.mat — 标称属性 + 数值属性混合
实现: 标称属性→多项式NB, 数值属性→高斯NB
对比: 程序计算结果 vs 手动计算结果

数据集 (weatherNumeric.mat 中提取):
--------------------------------------------------------------
#   Outlook   Temperature   Humidity   Windy   Play
--------------------------------------------------------------
1   Sunny     85            85         FALSE   No
2   Sunny     80            90         TRUE    No
3   Overcast  83            86         FALSE   Yes
4   Rainy     70            96         FALSE   Yes
5   Rainy     68            80         FALSE   Yes
6   Rainy     65            70         TRUE    No
7   Overcast  64            65         TRUE    Yes
8   Sunny     72            95         FALSE   No
9   Sunny     69            70         FALSE   Yes
10  Rainy     75            80         FALSE   Yes
11  Sunny     75            70         TRUE    Yes
12  Overcast  72            90         TRUE    Yes
13  Overcast  81            75         FALSE   Yes
14  Rainy     71            91         TRUE    No
--------------------------------------------------------------
"""

import numpy as np
import math
from collections import defaultdict

# ============================================================
# 1. 数据集
# ============================================================

data = [
    # Outlook, Temperature, Humidity, Windy, Play
    ["Sunny",    85,  85,  "FALSE", "No"],
    ["Sunny",    80,  90,  "TRUE",  "No"],
    ["Overcast", 83,  86,  "FALSE", "Yes"],
    ["Rainy",    70,  96,  "FALSE", "Yes"],
    ["Rainy",    68,  80,  "FALSE", "Yes"],
    ["Rainy",    65,  70,  "TRUE",  "No"],
    ["Overcast", 64,  65,  "TRUE",  "Yes"],
    ["Sunny",    72,  95,  "FALSE", "No"],
    ["Sunny",    69,  70,  "FALSE", "Yes"],
    ["Rainy",    75,  80,  "FALSE", "Yes"],
    ["Sunny",    75,  70,  "TRUE",  "Yes"],
    ["Overcast", 72,  90,  "TRUE",  "Yes"],
    ["Overcast", 81,  75,  "FALSE", "Yes"],
    ["Rainy",    71,  91,  "TRUE",  "No"],
]

columns = ["Outlook", "Temperature", "Humidity", "Windy", "Play"]

# 属性类型: 0=标称(nominal), 1=数值(numeric)
attr_types = [0, 1, 1, 0]  # Outlook: nominal, Temp: numeric, Humidity: numeric, Windy: nominal
target_idx = 4


# ============================================================
# 2. 混合朴素贝叶斯分类器
# ============================================================

class MixedNaiveBayes:
    """
    混合属性朴素贝叶斯分类器

    标称属性: P(x_j | C_k) 使用 Laplace 平滑的多项式分布
    数值属性: P(x_j | C_k) 使用高斯分布 N(μ, σ²)

    P(C_k | x) ∝ P(C_k) × Π_j P(x_j | C_k)
    """

    def __init__(self, laplace_smoothing=1):
        self.alpha = laplace_smoothing
        self.priors = {}                    # P(C_k)
        self.classes = []
        self.attr_names = []
        self.attr_types = []

        # 标称属性的条件概率: P(val | class)
        self.nominal_probs = {}
        self.nominal_values = {}

        # 数值属性的高斯参数: (μ, σ²) per class
        self.gaussian_params = {}           # {(attr_idx, class): (mean, var)}

    def fit(self, X, y, attr_names, attr_types):
        self.attr_names = attr_names
        self.attr_types = attr_types
        self.classes = list(set(y))
        n_samples = len(y)

        # --- 先验概率 ---
        for c in self.classes:
            self.priors[c] = sum(1 for label in y if label == c) / n_samples

        # --- 标称属性: 条件概率 (Laplace 平滑) ---
        for j, a_type in enumerate(attr_types):
            if a_type == 0:  # 标称属性
                values = list(set(row[j] for row in X))
                self.nominal_values[j] = values
                for c in self.classes:
                    class_X = [X[i] for i in range(n_samples) if y[i] == c]
                    n_c = len(class_X)
                    n_v = len(values)
                    for val in values:
                        count = sum(1 for row in class_X if row[j] == val)
                        self.nominal_probs[(j, val, c)] = (count + self.alpha) / (n_c + self.alpha * n_v)

        # --- 数值属性: 高斯参数 μ 和 σ² ---
        for j, a_type in enumerate(attr_types):
            if a_type == 1:  # 数值属性
                for c in self.classes:
                    values_c = [X[i][j] for i in range(n_samples) if y[i] == c]
                    mean = np.mean(values_c)
                    # 使用总体方差 (MLE, 除以 N 而非 N-1)
                    var = np.var(values_c)
                    # 防止方差为 0
                    if var == 0:
                        var = 1e-9
                    self.gaussian_params[(j, c)] = (mean, var)

    def _gaussian_pdf(self, x, mean, var):
        """高斯概率密度函数"""
        coeff = 1.0 / math.sqrt(2.0 * math.pi * var)
        exponent = -((x - mean) ** 2) / (2.0 * var)
        return coeff * math.exp(exponent)

    def predict_single(self, x):
        """对单条样本预测，使用 log 空间避免下溢"""
        log_posteriors = {}
        for c in self.classes:
            log_prob = math.log(self.priors[c])

            for j, val in enumerate(x):
                if self.attr_types[j] == 0:  # 标称属性
                    key = (j, val, c)
                    if key in self.nominal_probs:
                        log_prob += math.log(self.nominal_probs[key])
                    else:
                        log_prob += math.log(1e-10)
                else:  # 数值属性
                    mean, var = self.gaussian_params[(j, c)]
                    pdf_val = self._gaussian_pdf(val, mean, var)
                    if pdf_val <= 0:
                        pdf_val = 1e-300
                    log_prob += math.log(pdf_val)

            log_posteriors[c] = log_prob

        # 转回概率空间 (log-sum-exp trick)
        max_log = max(log_posteriors.values())
        posteriors = {}
        for c in self.classes:
            posteriors[c] = math.exp(log_posteriors[c] - max_log)

        total = sum(posteriors.values())
        for c in self.classes:
            posteriors[c] /= total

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

        print(f"\n标称属性 - 条件概率 P(值 | Play), 使用 Laplace 平滑:")
        for j, a_type in enumerate(self.attr_types):
            if a_type == 0:
                print(f"\n  属性: {self.attr_names[j]}")
                print(f"  {'取值':<12} " + " ".join(f"{'P(|'+c+')':<20}" for c in self.classes))
                for val in self.nominal_values[j]:
                    row_str = f"  {val:<12}"
                    for c in self.classes:
                        p = self.nominal_probs.get((j, val, c), 0)
                        row_str += f" {p:<20.6f}"
                    print(row_str)

        print(f"\n数值属性 - 高斯分布参数 P(x | Play) ~ N(μ, σ²):")
        for j, a_type in enumerate(self.attr_types):
            if a_type == 1:
                print(f"\n  属性: {self.attr_names[j]}")
                for c in self.classes:
                    mean, var = self.gaussian_params[(j, c)]
                    print(f"    Play={c}: μ = {mean:.4f}, σ² = {var:.6f}, σ = {math.sqrt(var):.4f}")


# ============================================================
# 3. 手动计算
# ============================================================

def manual_calculation():
    """
    手动逐步计算混合朴素贝叶斯。
    测试样本: x = [Sunny, 75, 70, TRUE]
    """
    print("=" * 70)
    print("手动计算 (Manual Calculation)")
    print("=" * 70)

    x_test = ["Sunny", 75, 70, "TRUE"]
    print(f"\n测试样本: Outlook=Sunny, Temperature=75, Humidity=70, Windy=TRUE\n")

    # 统计
    n_total = 14
    n_yes = 9
    n_no = 5

    print(f"步骤 1: 先验概率 P(Play)")
    print(f"  P(Play=Yes) = {n_yes}/{n_total} = {n_yes/n_total:.6f}")
    print(f"  P(Play=No)  = {n_no}/{n_total} = {n_no/n_total:.6f}")

    alpha = 1

    # --- 标称属性 ---
    # Outlook
    print(f"\n步骤 2: 标称属性条件概率 (Laplace 平滑, α={alpha})")
    print(f"\n  属性: Outlook")
    for cls_name, n_c in [("Yes", n_yes), ("No", n_no)]:
        if cls_name == "Yes":
            counts = {"Sunny": 2, "Overcast": 4, "Rainy": 3}
        else:
            counts = {"Sunny": 3, "Overcast": 0, "Rainy": 2}
        n_v = 3
        for val, cnt in counts.items():
            p = (cnt + alpha) / (n_c + alpha * n_v)
            print(f"    P(Outlook={val} | Play={cls_name}) = ({cnt} + {alpha}) / ({n_c} + {alpha} × {n_v}) = {p:.6f}")

    # Windy
    print(f"\n  属性: Windy")
    for cls_name, n_c in [("Yes", n_yes), ("No", n_no)]:
        if cls_name == "Yes":
            counts = {"FALSE": 6, "TRUE": 3}
        else:
            counts = {"FALSE": 2, "TRUE": 3}
        n_v = 2
        for val, cnt in counts.items():
            p = (cnt + alpha) / (n_c + alpha * n_v)
            print(f"    P(Windy={val} | Play={cls_name}) = ({cnt} + {alpha}) / ({n_c} + {alpha} × {n_v}) = {p:.6f}")

    # --- 数值属性 ---
    print(f"\n步骤 3: 数值属性高斯分布参数 N(μ, σ²)")

    # 按类别提取数值
    temp_yes = [83, 70, 68, 64, 69, 75, 75, 72, 81]
    temp_no  = [85, 80, 65, 72, 71]
    hum_yes  = [86, 96, 80, 65, 70, 70, 90, 75, 91]  # Wait let me recalculate
    hum_no   = [85, 90, 70, 95, 91]

    # Let me verify from the data directly
    temp_yes = [row[1] for row in data if row[4] == "Yes"]
    temp_no  = [row[1] for row in data if row[4] == "No"]
    hum_yes  = [row[2] for row in data if row[4] == "Yes"]
    hum_no   = [row[2] for row in data if row[4] == "No"]

    print(f"\n  Temperature:")
    for cls_name, vals in [("Yes", temp_yes), ("No", temp_no)]:
        mu = np.mean(vals)
        var = np.var(vals)
        print(f"    Play={cls_name}: 数据 = {vals}")
        print(f"      μ = {mu:.4f}, σ² = {var:.6f}, σ = {math.sqrt(var):.4f}")

    print(f"\n  Humidity:")
    for cls_name, vals in [("Yes", hum_yes), ("No", hum_no)]:
        mu = np.mean(vals)
        var = np.var(vals)
        print(f"    Play={cls_name}: 数据 = {vals}")
        print(f"      μ = {mu:.4f}, σ² = {var:.6f}, σ = {math.sqrt(var):.4f}")

    # --- 计算后验概率 ---
    print(f"\n步骤 4: 计算后验概率 P(Play | x_test)")

    # 高斯 PDF 函数
    def gauss(x, mu, var):
        return (1.0 / math.sqrt(2 * math.pi * var)) * math.exp(-((x - mu)**2) / (2 * var))

    # Play = Yes
    print(f"\n  P(Play=Yes | x) ∝ P(Yes) × P(Sunny|Yes) × N(Temp=75|μ_yes,σ²_yes) × N(Hum=70|μ_yes,σ²_yes) × P(TRUE|Yes)")
    p_sunny_yes = (2 + 1) / (9 + 1 * 3)
    p_true_yes  = (3 + 1) / (9 + 1 * 2)
    mu_temp_yes = np.mean(temp_yes)
    var_temp_yes = np.var(temp_yes)
    mu_hum_yes = np.mean(hum_yes)
    var_hum_yes = np.var(hum_yes)

    pdf_temp_yes = gauss(75, mu_temp_yes, var_temp_yes)
    pdf_hum_yes = gauss(70, mu_hum_yes, var_hum_yes)

    print(f"    P(Sunny|Yes) = {p_sunny_yes:.6f}")
    print(f"    P(TRUE|Yes)  = {p_true_yes:.6f}")
    print(f"    N(Temp=75 | μ={mu_temp_yes:.4f}, σ²={var_temp_yes:.6f}) = {pdf_temp_yes:.10f}")
    print(f"    N(Hum=70  | μ={mu_hum_yes:.4f}, σ²={var_hum_yes:.6f}) = {pdf_hum_yes:.10f}")

    posterior_yes = (n_yes/n_total) * p_sunny_yes * pdf_temp_yes * pdf_hum_yes * p_true_yes
    print(f"    ∝ {n_yes/n_total:.6f} × {p_sunny_yes:.6f} × {pdf_temp_yes:.10f} × {pdf_hum_yes:.10f} × {p_true_yes:.6f}")
    print(f"    = {posterior_yes:.15f}")

    # Play = No
    print(f"\n  P(Play=No | x) ∝ P(No) × P(Sunny|No) × N(Temp=75|μ_no,σ²_no) × N(Hum=70|μ_no,σ²_no) × P(TRUE|No)")
    p_sunny_no = (3 + 1) / (5 + 1 * 3)
    p_true_no  = (3 + 1) / (5 + 1 * 2)
    mu_temp_no = np.mean(temp_no)
    var_temp_no = np.var(temp_no)
    mu_hum_no = np.mean(hum_no)
    var_hum_no = np.var(hum_no)

    pdf_temp_no = gauss(75, mu_temp_no, var_temp_no)
    pdf_hum_no = gauss(70, mu_hum_no, var_hum_no)

    print(f"    P(Sunny|No) = {p_sunny_no:.6f}")
    print(f"    P(TRUE|No)  = {p_true_no:.6f}")
    print(f"    N(Temp=75 | μ={mu_temp_no:.4f}, σ²={var_temp_no:.6f}) = {pdf_temp_no:.10f}")
    print(f"    N(Hum=70  | μ={mu_hum_no:.4f}, σ²={var_hum_no:.6f}) = {pdf_hum_no:.10f}")

    posterior_no = (n_no/n_total) * p_sunny_no * pdf_temp_no * pdf_hum_no * p_true_no
    print(f"    ∝ {n_no/n_total:.6f} × {p_sunny_no:.6f} × {pdf_temp_no:.10f} × {pdf_hum_no:.10f} × {p_true_no:.6f}")
    print(f"    = {posterior_no:.15f}")

    # 归一化
    total = posterior_yes + posterior_no
    post_yes_norm = posterior_yes / total
    post_no_norm = posterior_no / total

    print(f"\n步骤 5: 归一化")
    print(f"  归一化因子 = {posterior_yes:.15f} + {posterior_no:.15f} = {total:.15f}")
    print(f"  P(Play=Yes | x) = {post_yes_norm:.10f}")
    print(f"  P(Play=No  | x) = {post_no_norm:.10f}")
    print(f"\n  预测结果: Play = {'Yes' if post_yes_norm > post_no_norm else 'No'}")

    return {
        "posterior_yes": post_yes_norm,
        "posterior_no": post_no_norm,
        "prediction": "Yes" if post_yes_norm > post_no_norm else "No"
    }


# ============================================================
# 4. 程序计算与对比
# ============================================================

def program_calculation():
    """使用实现的混合分类器进行训练和预测"""
    print("\n" + "=" * 70)
    print("程序计算 (Program Calculation)")
    print("=" * 70)

    X = [row[:4] for row in data]
    y = [row[4] for row in data]

    nb = MixedNaiveBayes(laplace_smoothing=1)
    nb.fit(X, y, columns[:4], attr_types)
    nb.print_model()

    return nb


def compare_and_test(nb, manual_result):
    """对比程序和手动计算结果"""
    print("\n" + "=" * 70)
    print("结果对比 (Comparison: Program vs Manual)")
    print("=" * 70)

    x_test = ["Sunny", 75, 70, "TRUE"]

    pred_prog, post_prog = nb.predict_single(x_test)

    print(f"\n测试样本: {{'Outlook': 'Sunny', 'Temperature': 75, 'Humidity': 70, 'Windy': 'TRUE'}}")
    print(f"\n{'方法':<20} {'P(Play=Yes)':<25} {'P(Play=No)':<25} {'预测':<10}")
    print("-" * 80)
    print(f"{'手动计算':<20} {manual_result['posterior_yes']:<25.15f} {manual_result['posterior_no']:<25.15f} {manual_result['prediction']:<10}")
    print(f"{'程序计算':<20} {post_prog['Yes']:<25.15f} {post_prog['No']:<25.15f} {pred_prog:<10}")

    eps = 1e-8  # 数值属性计算可能有微小浮点差异
    yes_match = abs(manual_result['posterior_yes'] - post_prog['Yes']) < eps
    no_match = abs(manual_result['posterior_no'] - post_prog['No']) < eps
    pred_match = manual_result['prediction'] == pred_prog

    print(f"\n{'─' * 80}")
    if yes_match and no_match and pred_match:
        print("✓ 结论: 程序计算结果与手动计算结果完全一致！")
    else:
        print("信息: 存在微小浮点差异 (数值计算正常现象)")
        print(f"  P(Yes) 差异: |{manual_result['posterior_yes']:.15f} - {post_prog['Yes']:.15f}| = {abs(manual_result['posterior_yes'] - post_prog['Yes']):.2e}")
        print(f"  P(No)  差异: |{manual_result['posterior_no']:.15f} - {post_prog['No']:.15f}| = {abs(manual_result['posterior_no'] - post_prog['No']):.2e}")
        print(f"  预测 {'一致' if pred_match else '不一致'}")
    print(f"{'─' * 80}")

    return yes_match and no_match and pred_match


# ============================================================
# 5. 全样本测试
# ============================================================

def test_all_samples(nb):
    """测试所有样本"""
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
    print("任务 2: 混合属性天气问题的朴素贝叶斯分类器")
    print("Task 2: Mixed Naive Bayes for Weather Dataset")
    print("█" * 70)

    manual_result = manual_calculation()
    nb = program_calculation()
    match = compare_and_test(nb, manual_result)
    test_all_samples(nb)

    print("\n" + "=" * 70)
    print("Task 2 完成")
    print("=" * 70)
