"""
Task 2: 多分类逻辑回归 — 三种鸢尾花分类 (One-vs-Rest)
===========================================================
数据集: fisheriris.mat (鸢尾花数据集)
特征: 花萼长 (sepal length) 和 花瓣宽 (petal width)
类别: setosa (山鸢尾), versicolor (变色鸢尾), virginica (维吉尼亚鸢尾)

实现: One-vs-Rest (OvR) 策略 + 逻辑回归
      绘制三种鸢尾花样本散点图和决策边界
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import scipy.io as sio
import os
import matplotlib.patches as mpatches

# 设置中文字体
_chinese_font_path = '/System/Library/Fonts/STHeiti Medium.ttc'
if os.path.exists(_chinese_font_path):
    fm.fontManager.addfont(_chinese_font_path)
    plt.rcParams['font.family'] = 'Heiti TC'

# ============================================================
# 1. 数据加载
# ============================================================

def load_data():
    """加载完整鸢尾花数据集"""
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(base, "data", "data", "fisheriris.mat")
    mat = sio.loadmat(path)

    meas = mat['meas']
    species_raw = mat['species']
    species = np.array([s[0] for s in species_raw.flat])

    # 花萼长 (col 0) 和 花瓣宽 (col 3)
    X = meas[:, [0, 3]]
    y = species

    # 标准化
    self_mean = X.mean(axis=0)
    self_std = X.std(axis=0)
    X_norm = (X - self_mean) / self_std

    print("=" * 60)
    print("数据加载 (Data Loading)")
    print("=" * 60)
    print(f"总样本数: {len(y)} (setosa: 50, versicolor: 50, virginica: 50)")
    print(f"特征: 花萼长 (sepal length), 花瓣宽 (petal width)")

    return X, X_norm, y, self_mean, self_std


# ============================================================
# 2. 逻辑回归 (复用 Task 1 的实现)
# ============================================================

class LogisticRegression:
    """与 Task 1 相同的逻辑回归实现"""

    def __init__(self, learning_rate=0.3, max_iter=5000, tol=1e-7):
        self.lr = learning_rate
        self.max_iter = max_iter
        self.tol = tol
        self.theta = None
        self.loss_history = []

    def _sigmoid(self, z):
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))

    def _add_bias(self, X):
        return np.column_stack([np.ones(X.shape[0]), X])

    def _compute_loss(self, X_b, y):
        m = len(y)
        h = self._sigmoid(X_b @ self.theta)
        eps = 1e-15
        return -(1/m) * (y @ np.log(h + eps) + (1 - y) @ np.log(1 - h + eps))

    def fit(self, X, y, verbose=True):
        m, n = X.shape
        X_b = self._add_bias(X)
        self.theta = np.zeros(n + 1)

        for iteration in range(self.max_iter):
            h = self._sigmoid(X_b @ self.theta)
            gradient = (1/m) * (X_b.T @ (h - y))
            self.theta -= self.lr * gradient
            loss = self._compute_loss(X_b, y)
            self.loss_history.append(loss)

            if iteration > 0 and abs(self.loss_history[-1] - self.loss_history[-2]) < self.tol:
                break

        if verbose:
            print(f"    迭代 {len(self.loss_history):5d}: 损失 = {self.loss_history[-1]:.10f}")
        return self

    def predict_proba(self, X):
        X_b = self._add_bias(X)
        return self._sigmoid(X_b @ self.theta)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)


# ============================================================
# 3. One-vs-Rest 多分类器
# ============================================================

class OneVsRestClassifier:
    """
    One-vs-Rest (OvR) 多分类策略

    对 K 个类别训练 K 个二分类器:
      分类器 k: 将类别 k 作为正类, 其他所有类别作为负类

    预测时, 选择输出概率最大的分类器对应的类别。
    """

    def __init__(self, base_classifier_class, **kwargs):
        self.base_classifier_class = base_classifier_class
        self.kwargs = kwargs
        self.classifiers = {}   # {class_label: classifier}
        self.classes = []       # 类别列表

    def fit(self, X, y):
        self.classes = np.unique(y)
        print(f"\n{'='*60}")
        print(f"One-vs-Rest 训练 ({len(self.classes)} 个二分类器)")
        print(f"{'='*60}")

        for i, cls in enumerate(self.classes):
            print(f"\n--- 分类器 {i+1}: {cls} vs Rest ---")
            # 二值化标签: cls=1, others=0
            y_binary = np.where(y == cls, 1, 0).astype(np.float64)

            clf = self.base_classifier_class(**self.kwargs)
            clf.fit(X, y_binary)
            self.classifiers[cls] = clf

        return self

    def predict(self, X):
        """预测: 选择概率最大的类别"""
        probas = np.column_stack([
            self.classifiers[cls].predict_proba(X) for cls in self.classes
        ])
        # 注意: OvR 中每个分类器的输出并不直接构成概率分布
        # 但我们仍取 argmax 作为预测
        best_idx = np.argmax(probas, axis=1)
        return np.array([self.classes[i] for i in best_idx])

    def predict_proba_all(self, X):
        """返回所有分类器的概率矩阵 (N_samples × N_classes)"""
        probas = np.column_stack([
            clf.predict_proba(X) for cls, clf in zip(self.classes, self.classifiers.values())
        ])
        # Softmax 归一化
        probas = np.exp(probas - probas.max(axis=1, keepdims=True))
        probas /= probas.sum(axis=1, keepdims=True)
        return probas


# ============================================================
# 4. 模型评估
# ============================================================

def evaluate(ovr, X_norm, y, class_names, X_orig=None):
    """评估多分类模型"""
    if X_orig is None:
        X_orig = X_norm
    print(f"\n{'='*60}")
    print(f"模型评估 (Model Evaluation)")
    print(f"{'='*60}")

    y_pred = ovr.predict(X_norm)
    accuracy = np.mean(y_pred == y)

    print(f"\n准确率 (Accuracy): {accuracy:.4f} ({accuracy*100:.2f}%)")

    # 混淆矩阵
    print(f"\n混淆矩阵 (Confusion Matrix):")
    header = f"{'':<16}" + "".join(f"{name:<12}" for name in class_names)
    print(header)
    print("-" * (16 + 12 * len(class_names)))
    for i, true_cls in enumerate(class_names):
        row = f"{'实际 ' + true_cls:<16}"
        for j, pred_cls in enumerate(class_names):
            count = np.sum((y == true_cls) & (y_pred == pred_cls))
            row += f"{count:<12}"
        print(row)

    # 每类准确率
    print(f"\n各类别准确率:")
    for cls in class_names:
        mask = y == cls
        cls_acc = np.mean(y_pred[mask] == cls)
        print(f"  {cls:<16}: {cls_acc:.4f} ({cls_acc*100:.1f}%)")

    # 展示前10条预测
    print(f"\n前10条预测结果:")
    print(f"{'花萼长':<10} {'花瓣宽':<10} {'实际类别':<16} {'预测类别':<16} {'正确?':<6}")
    print("-" * 58)
    for i in range(min(10, len(y))):
        sl = X_orig[i, 0]
        pw = X_orig[i, 1]
        true_cls = y[i]
        pred_cls = y_pred[i]
        correct = "✓" if true_cls == pred_cls else "✗"
        print(f"{sl:<10.1f} {pw:<10.1f} {true_cls:<16} {pred_cls:<16} {correct}")

    return accuracy


# ============================================================
# 5. 可视化
# ============================================================

def visualize(ovr, X_norm, X_orig, y, mean, std):
    """绘制三种鸢尾花样本和决策边界"""
    # 颜色映射
    colors = {'setosa': '#2ca02c', 'versicolor': '#ff7f0e', 'virginica': '#1f77b4'}
    markers = {'setosa': 'o', 'versicolor': 's', 'virginica': 'D'}
    class_names = ['setosa', 'versicolor', 'virginica']

    fig = plt.figure(figsize=(18, 11))

    # --- 子图 1: 三种鸢尾花原始数据分布 ---
    ax1 = fig.add_subplot(2, 3, (1, 2))
    for cls in class_names:
        mask = y == cls
        ax1.scatter(X_orig[mask, 0], X_orig[mask, 1],
                    c=colors[cls], marker=markers[cls], s=50,
                    edgecolors='k', linewidth=0.5, label=cls, zorder=5)

    ax1.set_xlabel('Sepal Length / 花萼长 (cm)', fontsize=11)
    ax1.set_ylabel('Petal Width / 花瓣宽 (cm)', fontsize=11)
    ax1.set_title('Iris Dataset: Three Species\n(花萼长 vs 花瓣宽)', fontsize=12, fontweight='bold')
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    # --- 子图 2: 决策边界 (3个OvR分类器叠加) ---
    ax2 = fig.add_subplot(2, 3, 3)

    x1_min, x1_max = X_norm[:, 0].min() - 0.5, X_norm[:, 0].max() + 0.5
    x2_min, x2_max = X_norm[:, 1].min() - 0.5, X_norm[:, 1].max() + 0.5
    xx1, xx2 = np.meshgrid(np.linspace(x1_min, x1_max, 200),
                            np.linspace(x2_min, x2_max, 200))
    grid = np.c_[xx1.ravel(), xx2.ravel()]

    # 预测网格上每个点的类别
    y_grid = ovr.predict(grid)
    # 用数字表示类别
    cls_to_int = {cls: i for i, cls in enumerate(class_names)}
    Z = np.array([cls_to_int[c] for c in y_grid]).reshape(xx1.shape)

    # 绘制决策区域
    ax2.contourf(xx1, xx2, Z, levels=[-0.5, 0.5, 1.5, 2.5],
                 colors=['#c8e6c9', '#ffe0b2', '#bbdefb'], alpha=0.5)

    # 绘制数据点
    for cls in class_names:
        mask = y == cls
        ax2.scatter(X_norm[mask, 0], X_norm[mask, 1],
                    c=colors[cls], marker=markers[cls], s=40,
                    edgecolors='k', linewidth=0.5, label=cls, zorder=5)

    ax2.set_xlabel('Sepal Length (standardized)', fontsize=10)
    ax2.set_ylabel('Petal Width (standardized)', fontsize=10)
    ax2.set_title('One-vs-Rest Decision Regions\n(3 Binary Classifiers)', fontsize=11, fontweight='bold')
    ax2.legend(fontsize=8)

    # --- 子图 3-5: 每个 OvR 分类器的决策边界 ---
    subplot_labels = [
        ('setosa vs Rest', 0, 'RdYlGn'),
        ('versicolor vs Rest', 1, 'RdYlBu'),
        ('virginica vs Rest', 2, 'YlOrRd'),
    ]

    for title, cls_idx, cmap_name in subplot_labels:
        ax = fig.add_subplot(2, 3, cls_idx + 4)
        cls = class_names[cls_idx]
        clf = ovr.classifiers[cls]

        # 决策区域
        Z_prob = clf.predict_proba(grid).reshape(xx1.shape)
        ax.contourf(xx1, xx2, Z_prob, levels=20, cmap=cmap_name, alpha=0.5)
        ax.contour(xx1, xx2, Z_prob, levels=[0.5], colors='black',
                    linewidths=2, linestyles='--')

        # 数据点
        for c in class_names:
            mask = y == c
            is_target = (c == cls)
            ax.scatter(X_norm[mask, 0], X_norm[mask, 1],
                       c=colors[c] if is_target else 'gray',
                       marker=markers[c], s=35,
                       edgecolors='k', linewidth=0.3,
                       alpha=0.9 if is_target else 0.3,
                       label=c if is_target else '_nolegend_', zorder=5)

        # 标注决策边界
        theta = clf.theta
        ax.set_title(f'{title}\nθ=[{theta[0]:.2f}, {theta[1]:.2f}, {theta[2]:.2f}]',
                     fontsize=10, fontweight='bold')
        ax.set_xlabel('Sepal Length (std)', fontsize=9)
        ax.set_ylabel('Petal Width (std)', fontsize=9)

        # 图例
        legend_patch = mpatches.Patch(color=colors[cls], label=cls)
        ax.legend(handles=[legend_patch], fontsize=8)

    plt.tight_layout(pad=3.0)
    output_dir = os.path.dirname(os.path.abspath(__file__))
    plt.savefig(os.path.join(output_dir, 'task2_result.png'), dpi=150, bbox_inches='tight')
    plt.show()
    print(f"\n图表已保存至 task2_result.png")


# ============================================================
# 6. 与 sklearn 对比验证
# ============================================================

def sklearn_benchmark(X, y, class_names):
    """使用 sklearn 的 OvR 逻辑回归进行基准对比"""
    try:
        from sklearn.linear_model import LogisticRegression as SklearnLR
        from sklearn.multiclass import OneVsRestClassifier as SklearnOvR

        print(f"\n{'='*60}")
        print(f"Sklearn 基准对比 (Benchmark)")
        print(f"{'='*60}")

        sk_clf = SklearnOvR(SklearnLR(max_iter=5000, C=1e10, solver='lbfgs'))
        sk_clf.fit(X, y)
        y_pred = sk_clf.predict(X)
        acc = np.mean(y_pred == y)
        print(f"sklearn OvR 准确率: {acc:.4f} ({acc*100:.2f}%)")

        return acc
    except ImportError:
        print("sklearn 未安装，跳过基准对比")
        return None


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.unicode_minus'] = False

    print("\n" + "█" * 60)
    print("任务 2: One-vs-Rest 逻辑回归 — 三种鸢尾花分类")
    print("Task 2: OvR Logistic Regression — 3-Class Iris")
    print("█" * 60)

    # 1. 加载数据
    X_orig, X_norm, y, mean, std = load_data()
    class_names = ['setosa', 'versicolor', 'virginica']

    # 2. 训练 OvR 分类器
    ovr = OneVsRestClassifier(LogisticRegression, learning_rate=0.3, max_iter=5000, tol=1e-7)
    ovr.fit(X_norm, y)

    # 3. 评估
    accuracy = evaluate(ovr, X_norm, y, class_names, X_orig)

    # 4. 可视化
    visualize(ovr, X_norm, X_orig, y, mean, std)

    # 5. 对比 sklearn
    sklearn_benchmark(X_norm, y, class_names)

    print(f"\n{'='*60}")
    print("Task 2 完成")
    print(f"{'='*60}")
