"""
Task 3: CART 算法 — 鸢尾花数据集决策树
===========================================
数据集: fisheriris.mat (鸢尾花)
算法: CART (Classification and Regression Tree)
      使用基尼指数 (Gini Index) 选择最优划分属性
      生成二叉树

CART 算法步骤:
  1. 若所有样本属于同一类别或样本数少于阈值，返回叶子节点
  2. 对每个属性的每个可能分割点:
     - 标称属性: 取某个值与否 (one-vs-rest)
     - 数值属性: 相邻值中点二分
     计算 Gini = Σ (|Dᵥ|/|D|) × Gini(Dᵥ)
     Gini(D) = 1 - Σ p_k²
  3. 选择 Gini 指数最小的 (属性, 分割点) 组合
  4. 二分数据集，递归构建左右子树
"""

import numpy as np
import math
from collections import Counter
import graphviz
import os
import scipy.io as sio

# ============================================================
# 1. 加载鸢尾花数据集
# ============================================================

def load_iris():
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(base, "data", "data", "fisheriris.mat")
    mat = sio.loadmat(path)
    meas = mat['meas']          # (150, 4)
    species_raw = mat['species']
    species = np.array([s[0] for s in species_raw.flat])

    # 使用全部 4 个属性
    X = meas  # sepal_len, sepal_wid, petal_len, petal_wid
    y = species
    return X, y

attr_names = ["Sepal Length", "Sepal Width", "Petal Length", "Petal Width"]
# 所有属性都是数值型
attr_types = [1, 1, 1, 1]


# ============================================================
# 2. CART 算法实现
# ============================================================

def gini(y):
    """计算基尼指数 Gini(D) = 1 - Σ p_k²"""
    counter = Counter(y)
    total = len(y)
    g = 1.0
    for count in counter.values():
        p = count / total
        g -= p * p
    return g


def best_split_cart(X, y):
    """
    寻找最优分割点。
    对每个数值属性，尝试所有可能的中点分割，选择 Gini 最小的。
    返回: (attr_idx, split_value, gini_value)
    """
    total = len(y)
    best_gini = float('inf')
    best_attr = None
    best_split = None

    for attr_idx in range(X.shape[1]):
        values = sorted(set(X[:, attr_idx]))
        if len(values) <= 1:
            continue

        for i in range(len(values) - 1):
            split = (values[i] + values[i+1]) / 2.0

            # 划分
            left_mask = X[:, attr_idx] <= split
            left_y = y[left_mask]
            right_y = y[~left_mask]

            if len(left_y) == 0 or len(right_y) == 0:
                continue

            # 加权 Gini
            gini_val = (len(left_y)/total) * gini(left_y) + \
                       (len(right_y)/total) * gini(right_y)

            if gini_val < best_gini:
                best_gini = gini_val
                best_attr = attr_idx
                best_split = split

    return best_attr, best_split, best_gini


def majority_class(y):
    return Counter(y).most_common(1)[0][0]


def cart(X, y, attr_names, depth=0, max_depth=10, min_samples=1):
    """
    CART 递归构建决策树

    参数:
      max_depth: 最大深度限制
      min_samples: 节点最小样本数
    """
    # 终止条件
    if len(set(y)) == 1:
        return {"class": y[0], "count": len(y)}
    if depth >= max_depth:
        return {"class": majority_class(y), "count": len(y)}
    if len(y) < min_samples:
        return {"class": majority_class(y), "count": len(y)}

    # 寻找最优分割
    attr_idx, split_val, gini_val = best_split_cart(X, y)

    if attr_idx is None:
        return {"class": majority_class(y), "count": len(y)}

    print(f"  Depth {depth}: [{attr_names[attr_idx]} ≤ {split_val:.2f}], Gini = {gini_val:.4f}, samples = {len(y)}")

    # 构建节点
    node = {
        "attr": attr_names[attr_idx],
        "attr_idx": attr_idx,
        "split": split_val,
        "gini": gini_val,
        "count": len(y),
        "depth": depth,
    }

    # 划分数据
    left_mask = X[:, attr_idx] <= split_val
    node["left"] = cart(X[left_mask], y[left_mask], attr_names, depth + 1, max_depth, min_samples)
    node["right"] = cart(X[~left_mask], y[~left_mask], attr_names, depth + 1, max_depth, min_samples)

    return node


# ============================================================
# 3. 可视化
# ============================================================

def visualize_tree(node, filename="task3_cart_tree"):
    """使用 graphviz 可视化 CART 决策树"""
    dot = graphviz.Digraph(comment="CART Decision Tree", format="png")
    dot.attr(rankdir="TB")
    dot.attr("node", fontname="Arial")
    dot.attr("edge", fontname="Arial")

    # 颜色映射
    class_colors = {"setosa": "#2ca02c", "versicolor": "#ff7f0e", "virginica": "#1f77b4"}

    def add_node(node, parent_id=None, edge_label=""):
        node_id = str(id(node))

        if "class" in node:
            cls = node["class"]
            color = class_colors.get(cls, "#cccccc")
            dot.node(node_id, f"{cls}\n(n={node.get('count','?')})",
                     shape="box", style="filled", fillcolor=color,
                     fontcolor="white", fontsize="13")
        else:
            label = f"{node['attr']} ≤ {node['split']:.2f}\nGini = {node['gini']:.4f}\nn = {node['count']}"
            dot.node(node_id, label, shape="ellipse",
                     style="filled", fillcolor="#e8f0fe", fontsize="11")

            add_node(node["left"], node_id, "True (≤)")
            add_node(node["right"], node_id, "False (>)")

        if parent_id is not None:
            dot.edge(parent_id, node_id, label=edge_label, fontsize="10")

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
    """用 CART 决策树预测"""
    if "class" in node:
        return node["class"]

    if sample[node["attr_idx"]] <= node["split"]:
        return predict_one(node["left"], sample)
    else:
        return predict_one(node["right"], sample)


def evaluate(tree, X, y):
    """评估分类结果"""
    correct = 0
    print("\n" + "=" * 60)
    print("分类结果 (部分展示)")
    print("=" * 60)

    # 显示前 10 条和最后 5 条
    print(f"{'#':<5} {'SepalL':<8} {'SepalW':<8} {'PetalL':<8} {'PetalW':<8} {'实际':<14} {'预测':<14} {'正确?':<6}")
    print("-" * 72)
    for i in list(range(10)) + list(range(len(y)-5, len(y))):
        row = X[i]
        true_label = y[i]
        pred = predict_one(tree, row)
        is_correct = "✓" if pred == true_label else "✗"
        if pred == true_label:
            correct += 1
        print(f"{i+1:<5} {row[0]:<8.1f} {row[1]:<8.1f} {row[2]:<8.1f} {row[3]:<8.1f} {true_label:<14} {pred:<14} {is_correct:<6}")

    # 全部统计
    all_correct = 0
    for i in range(len(y)):
        if predict_one(tree, X[i]) == y[i]:
            all_correct += 1

    acc = all_correct / len(y)
    print(f"\n整体准确率: {all_correct}/{len(y)} = {acc:.4f} ({acc*100:.2f}%)")

    # 混淆矩阵
    classes = sorted(set(y))
    print(f"\n混淆矩阵:")
    print(f"{'':<16}", end="")
    for cls in classes:
        print(f"{cls:<14}", end="")
    print()
    print("-" * (16 + 14 * len(classes)))
    for true_cls in classes:
        print(f"{'实际 ' + true_cls:<16}", end="")
        for pred_cls in classes:
            count = sum(1 for i in range(len(y)) if y[i] == true_cls and predict_one(tree, X[i]) == pred_cls)
            print(f"{count:<14}", end="")
        print()

    return acc


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    print("█" * 60)
    print("Task 3: CART 决策树 — 鸢尾花数据集")
    print("█" * 60)

    # 加载数据
    X, y = load_iris()
    print(f"\n数据: {X.shape[0]} 条样本, {X.shape[1]} 个属性")
    print(f"类别: {sorted(set(y))}")
    print(f"各类别样本数: {dict(Counter(y))}")

    print("\n" + "=" * 60)
    print("CART 构建过程")
    print("=" * 60)

    # 构建决策树
    tree = cart(X, y, attr_names, max_depth=10, min_samples=1)

    print("\n" + "=" * 60)
    print("决策树结构")
    print("=" * 60)

    def print_tree(node, indent=0):
        if "class" in node:
            print(" " * indent + f"└── [{node['class']}] (n={node.get('count','?')})")
        else:
            print(" " * indent + f"[{node['attr']} ≤ {node['split']:.2f}] (Gini={node['gini']:.4f}, n={node['count']})")
            print(" " * indent + "  ├── True  ->")
            print_tree(node["left"], indent + 8)
            print(" " * indent + "  ├── False ->")
            print_tree(node["right"], indent + 8)

    print_tree(tree)

    # 可视化
    dot = visualize_tree(tree, "task3_cart_tree")

    # 评估
    evaluate(tree, X, y)

    print("\n" + "=" * 60)
    print("Task 3 完成")
    print("=" * 60)
