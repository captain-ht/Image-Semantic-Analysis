"""
Task 2: C4.5 算法 — 混合天气数据集决策树
===============================================
数据集: weatherNumeric (混合属性)
算法: C4.5
      使用增益率 (Gain Ratio) 选择最优划分属性
      对数值属性进行离散化 (二分法寻找最优分割点)

C4.5 算法步骤:
  1. 若所有样本属于同一类别，返回单节点树
  2. 若属性集为空，返回多数类
  3. 对每个属性:
     - 标称属性: 按取值直接划分，计算信息增益
     - 数值属性: 排序后每两个相邻值中点作为候选分割点，
       计算每个分割点的信息增益，选最优分割点
  4. 计算每个属性的增益率 = Gain(D, A) / SplitInfo(D, A)
     SplitInfo(D, A) = -Σ (|Dᵥ|/|D|) × log₂(|Dᵥ|/|D|)
  5. 选择增益率最大的属性作为当前节点
  6. 递归构建子树
"""

import numpy as np
import math
from collections import Counter
import graphviz
import os

# ============================================================
# 1. 数据集 (weatherNumeric.mat)
# ============================================================

# Outlook (标称), Temperature (数值), Humidity (数值), Windy (标称), Play
data = [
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

attrs = ["Outlook", "Temperature", "Humidity", "Windy"]
# 属性类型: 0=标称, 1=数值
attr_types = [0, 1, 1, 0]
target_idx = 4


# ============================================================
# 2. C4.5 算法实现
# ============================================================

def entropy(y):
    """计算熵"""
    counter = Counter(y)
    total = len(y)
    ent = 0.0
    for count in counter.values():
        p = count / total
        if p > 0:
            ent -= p * math.log2(p)
    return ent


def split_info(X, y, attr_idx, split_value=None):
    """
    计算分裂信息 SplitInfo(D, A)

    对于标称属性: 按取值划分
    对于数值属性: 按 split_value 二分
    """
    total = len(y)

    if split_value is None:
        # 标称属性: 按取值分组
        groups = {}
        for row in X:
            val = row[attr_idx]
            groups[val] = groups.get(val, 0) + 1
    else:
        # 数值属性: 二分组
        groups = {"≤" + str(split_value): 0, ">" + str(split_value): 0}
        for row in X:
            if row[attr_idx] <= split_value:
                groups["≤" + str(split_value)] += 1
            else:
                groups[">" + str(split_value)] += 1

    si = 0.0
    for count in groups.values():
        if count > 0:
            p = count / total
            si -= p * math.log2(p)
    return si


def information_gain_nominal(X, y, attr_idx):
    """标称属性的信息增益"""
    total_ent = entropy(y)
    total = len(y)

    partitions = {}
    for i, row in enumerate(X):
        val = row[attr_idx]
        if val not in partitions:
            partitions[val] = []
        partitions[val].append(y[i])

    conditional_ent = 0.0
    for val, subset_y in partitions.items():
        weight = len(subset_y) / total
        conditional_ent += weight * entropy(subset_y)

    return total_ent - conditional_ent


def information_gain_numeric(X, y, attr_idx):
    """
    数值属性的信息增益 (二分法)
    返回: (最优信息增益, 最优分割点)
    """
    total_ent = entropy(y)
    total = len(y)

    # 提取该属性所有值并排序
    values = sorted(set(row[attr_idx] for row in X))
    if len(values) <= 1:
        return 0, values[0] if values else 0

    # 候选分割点: 相邻值的中点
    best_gain = -1
    best_split = None

    for i in range(len(values) - 1):
        split = (values[i] + values[i+1]) / 2.0

        left_y = []
        right_y = []
        for j, row in enumerate(X):
            if row[attr_idx] <= split:
                left_y.append(y[j])
            else:
                right_y.append(y[j])

        if len(left_y) == 0 or len(right_y) == 0:
            continue

        conditional_ent = (len(left_y)/total) * entropy(left_y) + \
                         (len(right_y)/total) * entropy(right_y)
        gain = total_ent - conditional_ent

        if gain > best_gain:
            best_gain = gain
            best_split = split

    return best_gain, best_split


def majority_class(y):
    return Counter(y).most_common(1)[0][0]


def c45(X, y, attr_indices, attr_names, attr_types):
    """C4.5 递归构建决策树"""
    # 终止条件 1: 同类别
    if len(set(y)) == 1:
        return {"class": y[0]}

    # 终止条件 2: 无属性
    if len(attr_indices) == 0:
        return {"class": majority_class(y)}

    # 计算每个属性的增益率
    best_gain_ratio = -1
    best_attr = None
    best_split_info = {}

    for idx in attr_indices:
        if attr_types[idx] == 0:
            # 标称属性
            gain = information_gain_nominal(X, y, idx)
            si = split_info(X, y, idx)
        else:
            # 数值属性
            gain, split_pt = information_gain_numeric(X, y, idx)
            si = split_info(X, y, idx, split_pt)
            best_split_info[idx] = split_pt

        # 增益率 = 信息增益 / 分裂信息
        if si > 0:
            gain_ratio = gain / si
        else:
            gain_ratio = gain  # SplitInfo ≈ 0 的情况

        print(f"    {attr_names[idx]}: Gain = {gain:.4f}, SplitInfo = {si:.4f}, GainRatio = {gain_ratio:.4f}")

        if gain_ratio > best_gain_ratio:
            best_gain_ratio = gain_ratio
            best_attr = idx

    best_name = attr_names[best_attr]
    print(f"  → 选择属性: {best_name} (增益率 = {best_gain_ratio:.4f})")

    # 构建节点
    if attr_types[best_attr] == 1:
        split_pt = best_split_info[best_attr]
        node = {"attr": best_name, "attr_idx": best_attr,
                "split": split_pt, "is_numeric": True, "children": {}}

        print(f"    数值分割点: {split_pt:.1f}")

        # 二分
        left_X, left_y = [], []
        right_X, right_y = [], []
        for i, row in enumerate(X):
            if row[best_attr] <= split_pt:
                left_X.append(row)
                left_y.append(y[i])
            else:
                right_X.append(row)
                right_y.append(y[i])

        remaining = [i for i in attr_indices if i != best_attr]
        node["children"]["≤" + str(round(split_pt, 1))] = c45(left_X, left_y, remaining, attr_names, attr_types)
        node["children"][">" + str(round(split_pt, 1))] = c45(right_X, right_y, remaining, attr_names, attr_types)
    else:
        node = {"attr": best_name, "attr_idx": best_attr,
                "is_numeric": False, "children": {}}

        values = set(row[best_attr] for row in X)
        remaining = [i for i in attr_indices if i != best_attr]
        for val in values:
            subset_X, subset_y = [], []
            for i, row in enumerate(X):
                if row[best_attr] == val:
                    subset_X.append(row)
                    subset_y.append(y[i])

            if len(subset_y) == 0:
                node["children"][val] = {"class": majority_class(y)}
            else:
                node["children"][val] = c45(subset_X, subset_y, remaining, attr_names, attr_types)

    return node


# ============================================================
# 3. 可视化
# ============================================================

def visualize_tree(node, attr_names, filename="task2_c45_tree"):
    """使用 graphviz 可视化 C4.5 决策树"""
    dot = graphviz.Digraph(comment="C4.5 Decision Tree", format="png")
    dot.attr(rankdir="TB")
    dot.attr("node", fontname="Arial")
    dot.attr("edge", fontname="Arial")

    def add_node(node, parent_id=None, edge_label=""):
        node_id = str(id(node))

        if "class" in node:
            cls = node["class"]
            color = "#2ca02c" if cls == "Yes" else "#d62728"
            dot.node(node_id, f"Play = {cls}", shape="box",
                     style="filled", fillcolor=color, fontcolor="white", fontsize="14")
        else:
            label = node["attr"]
            if node.get("is_numeric"):
                label += f"\n(split ≤{node['split']:.1f})"
            dot.node(node_id, label, shape="ellipse",
                     style="filled", fillcolor="#e8f0fe", fontsize="13")
            for val, child in node["children"].items():
                add_node(child, node_id, val)

        if parent_id is not None:
            dot.edge(parent_id, node_id, label=edge_label, fontsize="11")

    add_node(node)

    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(out_dir, filename)
    dot.render(out_path, cleanup=True)
    print(f"\n决策树图已保存至: {filename}.png")
    return dot


# ============================================================
# 4. 预测与评估
# ============================================================

def predict_one(node, sample):
    """用 C4.5 决策树预测"""
    if "class" in node:
        return node["class"]

    attr_idx = node["attr_idx"]

    if node.get("is_numeric"):
        val = sample[attr_idx]
        if val <= node["split"]:
            key = "≤" + str(round(node["split"], 1))
        else:
            key = ">" + str(round(node["split"], 1))
    else:
        key = sample[attr_idx]

    if key in node["children"]:
        return predict_one(node["children"][key], sample)
    else:
        child_classes = [c["class"] for c in node["children"].values() if "class" in c]
        return Counter(child_classes).most_common(1)[0][0] if child_classes else "Yes"


def evaluate(tree, X, y):
    """评估"""
    correct = 0
    print("\n" + "=" * 60)
    print("分类结果")
    print("=" * 60)
    print(f"{'#':<4} {'Outlook':<10} {'Temp':<6} {'Humidity':<10} {'Windy':<8} {'实际':<6} {'预测':<6} {'正确?':<8}")
    print("-" * 60)
    for i, (row, true_label) in enumerate(zip(X, y)):
        pred = predict_one(tree, row)
        is_correct = "✓" if pred == true_label else "✗"
        if pred == true_label:
            correct += 1
        print(f"{i+1:<4} {row[0]:<10} {row[1]:<6} {row[2]:<10} {row[3]:<8} {true_label:<6} {pred:<6} {is_correct:<8}")

    acc = correct / len(y)
    print(f"\n准确率: {correct}/{len(y)} = {acc:.4f} ({acc*100:.2f}%)")
    return acc


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    print("█" * 60)
    print("Task 2: C4.5 决策树 — 混合天气数据集")
    print("█" * 60)

    X = [row[:4] for row in data]
    y = [row[4] for row in data]

    print("\n" + "=" * 60)
    print("C4.5 构建过程")
    print("=" * 60)
    print(f"初始熵 Ent(D) = {entropy(y):.4f}")
    print(f"样本分布: Yes={y.count('Yes')}, No={y.count('No')}\n")

    tree = c45(X, y, list(range(len(attrs))), attrs, attr_types)

    print("\n" + "=" * 60)
    print("决策树结构")
    print("=" * 60)

    def print_tree(node, indent=0):
        if "class" in node:
            print(" " * indent + f"└── Play = {node['class']}")
        else:
            label = node["attr"]
            if node.get("is_numeric"):
                label += f" (split at {node['split']:.1f})"
            print(" " * indent + f"[{label}]")
            for val, child in node["children"].items():
                print(" " * indent + f"  ├── {val} ->")
                print_tree(child, indent + 4)

    print_tree(tree)

    # 可视化
    dot = visualize_tree(tree, attrs, "task2_c45_tree")

    # 评估
    evaluate(tree, X, y)

    print("\n" + "=" * 60)
    print("Task 2 完成")
    print("=" * 60)
