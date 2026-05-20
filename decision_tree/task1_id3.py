"""
Task 1: ID3 算法 — 天气数据集决策树
=============================================
数据集: weatherNominal (标称属性)
算法: ID3 (Iterative Dichotomiser 3)
      使用信息增益 (Information Gain) 选择最优划分属性

ID3 算法步骤:
  1. 若所有样本属于同一类别，返回单节点树（叶子节点）
  2. 若属性集为空，返回多数类
  3. 计算每个属性的信息增益
     信息增益 = 划分前熵 - 划分后加权条件熵
     Gain(D, A) = Ent(D) - Σ (|Dᵥ|/|D|) × Ent(Dᵥ)
     其中 Ent(D) = -Σ p_k × log₂(p_k)
  4. 选择信息增益最大的属性作为当前节点
  5. 对每个属性值，递归构建子树
"""

import numpy as np
import math
from collections import Counter
import graphviz
import os

# ============================================================
# 1. 数据集 (weatherNominal.mat)
# ============================================================

# 数据结构: Outlook, Temperature, Humidity, Windy, Play
data = [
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

attrs = ["Outlook", "Temperature", "Humidity", "Windy"]
target_idx = 4


# ============================================================
# 2. ID3 算法实现
# ============================================================

def entropy(y):
    """计算熵 Ent(D) = -Σ p_k log₂(p_k)"""
    counter = Counter(y)
    total = len(y)
    ent = 0.0
    for count in counter.values():
        p = count / total
        if p > 0:
            ent -= p * math.log2(p)
    return ent


def information_gain(X, y, attr_idx):
    """计算属性 A 的信息增益 Gain(D, A)"""
    total_ent = entropy(y)
    total = len(y)

    # 按属性值分组
    partitions = {}
    for i, row in enumerate(X):
        val = row[attr_idx]
        if val not in partitions:
            partitions[val] = []
        partitions[val].append(y[i])

    # 条件熵 = Σ (|Dᵥ|/|D|) × Ent(Dᵥ)
    conditional_ent = 0.0
    for val, subset_y in partitions.items():
        weight = len(subset_y) / total
        conditional_ent += weight * entropy(subset_y)

    return total_ent - conditional_ent


def majority_class(y):
    """返回多数类别"""
    return Counter(y).most_common(1)[0][0]


def id3(X, y, attr_indices, attr_names):
    """
    ID3 递归构建决策树

    返回: dict 树节点
      - 叶子节点: {"class": "Yes"}
      - 内部节点: {"attr": "Outlook", "children": {"Sunny": subtree, ...}}
    """
    # 终止条件 1: 所有样本属于同一类
    if len(set(y)) == 1:
        return {"class": y[0]}

    # 终止条件 2: 属性集为空，返回多数类
    if len(attr_indices) == 0:
        return {"class": majority_class(y)}

    # 计算每个属性的信息增益，选择最大的
    gains = {}
    for idx in attr_indices:
        gains[idx] = information_gain(X, y, idx)

    best_idx = max(gains, key=gains.get)
    best_name = attr_names[best_idx]

    print(f"  选择属性: {best_name} (信息增益 = {gains[best_idx]:.4f})")
    for idx in attr_indices:
        print(f"    {attr_names[idx]}: Gain = {gains[idx]:.4f}")

    # 构建节点
    node = {"attr": best_name, "attr_idx": best_idx, "children": {}}

    # 获取该属性的所有取值
    values = set(row[best_idx] for row in X)

    # 递归构建子树
    remaining_attrs = [i for i in attr_indices if i != best_idx]
    for val in values:
        # 筛选出该属性值为 val 的样本
        subset_X = []
        subset_y = []
        for i, row in enumerate(X):
            if row[best_idx] == val:
                subset_X.append(row)
                subset_y.append(y[i])

        if len(subset_y) == 0:
            # 无样本，返回父节点多数类
            node["children"][val] = {"class": majority_class(y)}
        else:
            node["children"][val] = id3(subset_X, subset_y, remaining_attrs, attr_names)

    return node


# ============================================================
# 3. 可视化决策树
# ============================================================

def visualize_tree(node, attr_names, class_names, filename="task1_id3_tree"):
    """使用 graphviz 可视化决策树"""
    dot = graphviz.Digraph(comment="ID3 Decision Tree", format="png")
    dot.attr(rankdir="TB")
    dot.attr("node", fontname="Arial")
    dot.attr("edge", fontname="Arial")

    def add_node(node, parent_id=None, edge_label=""):
        node_id = str(id(node))

        if "class" in node:
            # 叶子节点
            cls = node["class"]
            color = "#2ca02c" if cls == "Yes" else "#d62728"
            dot.node(node_id, f"Play = {cls}", shape="box",
                     style="filled", fillcolor=color, fontcolor="white",
                     fontsize="14")
        else:
            # 内部节点
            dot.node(node_id, node["attr"], shape="ellipse",
                     style="filled", fillcolor="#e8f0fe",
                     fontsize="14")
            for val, child in node["children"].items():
                add_node(child, node_id, val)

        if parent_id is not None:
            dot.edge(parent_id, node_id, label=edge_label, fontsize="12")

    add_node(node)

    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(out_dir, filename)
    dot.render(out_path, cleanup=True)
    print(f"\n决策树图已保存至: {filename}.png")
    return dot


# ============================================================
# 4. 预测与评估
# ============================================================

def predict_one(node, sample, attr_names):
    """用决策树预测单条样本"""
    if "class" in node:
        return node["class"]

    attr_idx = node["attr_idx"]
    val = sample[attr_idx]

    if val in node["children"]:
        return predict_one(node["children"][val], sample, attr_names)
    else:
        # 未见过的属性值，返回当前节点多数子节点的类别
        child_classes = []
        for child in node["children"].values():
            if "class" in child:
                child_classes.append(child["class"])
        return Counter(child_classes).most_common(1)[0][0] if child_classes else "Yes"


def evaluate(tree, X, y, attr_names):
    """评估决策树"""
    correct = 0
    print("\n" + "=" * 60)
    print("分类结果")
    print("=" * 60)
    print(f"{'#':<4} {'Outlook':<10} {'Temp':<6} {'Humidity':<10} {'Windy':<8} {'实际':<6} {'预测':<6} {'正确?':<8}")
    print("-" * 60)
    for i, (row, true_label) in enumerate(zip(X, y)):
        pred = predict_one(tree, row, attr_names)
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
    print("Task 1: ID3 决策树 — 天气数据集")
    print("█" * 60)

    X = [row[:4] for row in data]
    y = [row[4] for row in data]

    print("\n" + "=" * 60)
    print("ID3 构建过程")
    print("=" * 60)

    # 初始熵
    print(f"\n初始熵 Ent(D) = {entropy(y):.4f}")
    print(f"样本分布: Yes={y.count('Yes')}, No={y.count('No')}\n")

    # 构建决策树
    tree = id3(X, y, list(range(len(attrs))), attrs)

    print("\n" + "=" * 60)
    print("决策树结构")
    print("=" * 60)

    def print_tree(node, indent=0):
        if "class" in node:
            print(" " * indent + f"└── Play = {node['class']}")
        else:
            print(" " * indent + f"[{node['attr']}]")
            for val, child in node["children"].items():
                print(" " * indent + f"  ├── {val} ->")
                print_tree(child, indent + 4)

    print_tree(tree)

    # 可视化
    dot = visualize_tree(tree, attrs, ["Yes", "No"], "task1_id3_tree")

    # 评估
    evaluate(tree, X, y, attrs)

    print("\n" + "=" * 60)
    print("Task 1 完成")
    print("=" * 60)
