"""
Task 1: 二元逻辑回归 — 山鸢尾 vs 变色鸢尾 分类
=======================================================
数据集: fisheriris.mat (鸢尾花数据集)
特征: 花萼长 (sepal length) 和 花瓣宽 (petal width)
类别: setosa (山鸢尾) vs versicolor (变色鸢尾)

实现: 从头实现逻辑回归 (梯度下降 + Sigmoid)
      包含损失函数收敛曲线和决策边界可视化
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import scipy.io as sio
import os

# 设置中文字体
_chinese_font_path = '/System/Library/Fonts/STHeiti Medium.ttc'
if os.path.exists(_chinese_font_path):
    fm.fontManager.addfont(_chinese_font_path)
    plt.rcParams['font.family'] = 'Heiti TC'

# ============================================================
# 1. 数据加载与预处理
# ============================================================

def load_data():
    """从 fisheriris.mat 加载数据，提取 setosa 和 versicolor"""
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(base, "data", "data", "fisheriris.mat")
    mat = sio.loadmat(path)

    meas = mat['meas']          # (150, 4): sepal_len, sepal_wid, petal_len, petal_wid
    species_raw = mat['species']  # (150, 1): 每个元素是单元素 array

    # 展平 species
    species = np.array([s[0] for s in species_raw.flat])

    # 选择特征: 花萼长 (col 0) 和 花瓣宽 (col 3)
    X_full = meas[:, [0, 3]]  # sepal length, petal width
    y_full = species

    # 提取 setosa (0:50) 和 versicolor (50:100)
    mask = (y_full == 'setosa') | (y_full == 'versicolor')
    X = X_full[mask]
    y = y_full[mask]

    # 标签二值化: setosa=0, versicolor=1
    y_binary = np.where(y == 'setosa', 0, 1).astype(np.float64)

    # 特征标准化 (Z-score)
    self_mean = X.mean(axis=0)
    self_std = X.std(axis=0)
    X_norm = (X - self_mean) / self_std

    print("=" * 60)
    print("数据加载 (Data Loading)")
    print("=" * 60)
    print(f"总样本数: {len(y_binary)} (setosa: 50, versicolor: 50)")
    print(f"特征: 花萼长 (sepal length), 花瓣宽 (petal width)")
    print(f"原始数据范围:")
    print(f"  花萼长: [{X[:, 0].min():.1f}, {X[:, 0].max():.1f}] cm")
    print(f"  花瓣宽: [{X[:, 1].min():.1f}, {X[:, 1].max():.1f}] cm")
    print(f"标准化后均值: {X_norm.mean(axis=0)}")
    print(f"标准化后标准差: {X_norm.std(axis=0)}")

    return X, X_norm, y_binary, self_mean, self_std


# ============================================================
# 2. 逻辑回归实现 (从零开始)
# ============================================================

class LogisticRegression:
    """
    二元逻辑回归, 使用梯度下降优化

    h_θ(x) = σ(θᵀx) = 1 / (1 + e^{-θᵀx})

    损失函数 (交叉熵):
    J(θ) = -(1/m) Σ [y⁽ⁱ⁾ log(h_θ(x⁽ⁱ⁾)) + (1-y⁽ⁱ⁾) log(1-h_θ(x⁽ⁱ⁾))]

    梯度:
    ∂J/∂θ = (1/m) Xᵀ (h_θ(X) - y)
    """

    def __init__(self, learning_rate=0.1, max_iter=5000, tol=1e-6):
        self.lr = learning_rate
        self.max_iter = max_iter
        self.tol = tol
        self.theta = None
        self.loss_history = []

    def _sigmoid(self, z):
        """Sigmoid 激活函数 σ(z) = 1/(1+e^{-z})"""
        # 数值稳定版本
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))

    def _add_bias(self, X):
        """添加偏置项 x₀ = 1"""
        return np.column_stack([np.ones(X.shape[0]), X])

    def _compute_loss(self, X_b, y):
        """计算交叉熵损失"""
        m = len(y)
        h = self._sigmoid(X_b @ self.theta)
        # 添加小量避免 log(0)
        eps = 1e-15
        loss = -(1/m) * (y @ np.log(h + eps) + (1 - y) @ np.log(1 - h + eps))
        return loss

    def fit(self, X, y):
        """梯度下降训练"""
        m, n = X.shape
        X_b = self._add_bias(X)
        self.theta = np.zeros(n + 1)

        print(f"\n{'='*60}")
        print(f"逻辑回归训练 (Gradient Descent)")
        print(f"{'='*60}")
        print(f"学习率 η = {self.lr}")
        print(f"最大迭代次数: {self.max_iter}")
        print(f"收敛阈值: {self.tol}")
        print(f"初始 θ: {self.theta}")

        for iteration in range(self.max_iter):
            # 前向传播
            h = self._sigmoid(X_b @ self.theta)

            # 计算梯度
            gradient = (1/m) * (X_b.T @ (h - y))

            # 更新参数
            self.theta -= self.lr * gradient

            # 计算损失
            loss = self._compute_loss(X_b, y)
            self.loss_history.append(loss)

            # 检查收敛
            if iteration > 0 and abs(self.loss_history[-1] - self.loss_history[-2]) < self.tol:
                print(f"收敛于迭代 {iteration}, 最终损失: {loss:.10f}")
                break

            # 每 500 次打印
            if iteration % 500 == 0:
                print(f"  迭代 {iteration:5d}: 损失 = {loss:.10f}")

        if len(self.loss_history) == self.max_iter:
            print(f"达到最大迭代次数 {self.max_iter}, 最终损失: {self.loss_history[-1]:.10f}")

        print(f"\n最终参数 θ:")
        print(f"  θ₀ (偏置)  = {self.theta[0]:.6f}")
        print(f"  θ₁ (花萼长) = {self.theta[1]:.6f}")
        print(f"  θ₂ (花瓣宽) = {self.theta[2]:.6f}")

        return self

    def predict_proba(self, X):
        """预测概率 P(y=1|x)"""
        X_b = self._add_bias(X)
        return self._sigmoid(X_b @ self.theta)

    def predict(self, X, threshold=0.5):
        """预测类别"""
        proba = self.predict_proba(X)
        return (proba >= threshold).astype(int)


# ============================================================
# 3. 模型评估
# ============================================================

def evaluate(model, X, y, X_orig, class_names):
    """评估模型并输出详细结果"""
    print(f"\n{'='*60}")
    print(f"模型评估 (Model Evaluation)")
    print(f"{'='*60}")

    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)
    accuracy = np.mean(y_pred == y)

    # 混淆矩阵
    tp = np.sum((y_pred == 1) & (y == 1))
    tn = np.sum((y_pred == 0) & (y == 0))
    fp = np.sum((y_pred == 1) & (y == 0))
    fn = np.sum((y_pred == 0) & (y == 1))

    print(f"\n混淆矩阵:")
    print(f"                    预测")
    print(f"                  {class_names[0]:<10} {class_names[1]:<10}")
    print(f"  实际 {class_names[0]:<10} {tn:<10} {fp:<10}")
    print(f"        {class_names[1]:<10} {fn:<10} {tp:<10}")

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    print(f"\n准确率 (Accuracy):  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"精确率 (Precision): {precision:.4f}")
    print(f"召回率 (Recall):    {recall:.4f}")
    print(f"F1 分数:            {f1:.4f}")

    # 展示部分预测结果
    print(f"\n前10条样本预测:")
    print(f"{'花萼长':<10} {'花瓣宽':<10} {'实际类别':<12} {'预测概率':<12} {'预测类别':<12}")
    print("-" * 56)
    for i in range(min(10, len(y))):
        sl = X_orig[i, 0]
        pw = X_orig[i, 1]
        true_cls = class_names[int(y[i])]
        pred_prob = y_proba[i]
        pred_cls = class_names[int(y_pred[i])]
        correct = "✓" if y[i] == y_pred[i] else "✗"
        print(f"{sl:<10.1f} {pw:<10.1f} {true_cls:<12} {pred_prob:<12.6f} {pred_cls:<12} {correct}")

    return accuracy


# ============================================================
# 4. 可视化
# ============================================================

def visualize(model, X_norm, X_orig, y, mean, std):
    """绘制数据分布、决策边界和损失曲线"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # --- 子图 1: 原始数据分布 ---
    ax = axes[0]
    setosa_mask = y == 0
    versi_mask = y == 1

    ax.scatter(X_orig[setosa_mask, 0], X_orig[setosa_mask, 1],
               c='#2ca02c', marker='o', s=50, edgecolors='k', linewidth=0.5,
               label='setosa (山鸢尾)', zorder=5)
    ax.scatter(X_orig[versi_mask, 0], X_orig[versi_mask, 1],
               c='#ff7f0e', marker='s', s=50, edgecolors='k', linewidth=0.5,
               label='versicolor (变色鸢尾)', zorder=5)

    ax.set_xlabel('Sepal Length / 花萼长 (cm)', fontsize=11)
    ax.set_ylabel('Petal Width / 花瓣宽 (cm)', fontsize=11)
    ax.set_title('Iris Data: Setosa vs Versicolor', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # --- 子图 2: 决策边界 (标准化空间) ---
    ax = axes[1]

    # 创建网格
    x1_min, x1_max = X_norm[:, 0].min() - 0.5, X_norm[:, 0].max() + 0.5
    x2_min, x2_max = X_norm[:, 1].min() - 0.5, X_norm[:, 1].max() + 0.5
    xx1, xx2 = np.meshgrid(np.linspace(x1_min, x1_max, 200),
                            np.linspace(x2_min, x2_max, 200))
    grid = np.c_[xx1.ravel(), xx2.ravel()]
    Z = model.predict_proba(grid).reshape(xx1.shape)

    # 绘制决策区域
    ax.contourf(xx1, xx2, Z, levels=20, cmap='RdYlGn', alpha=0.4)
    # 绘制决策边界 (P=0.5)
    ax.contour(xx1, xx2, Z, levels=[0.5], colors='black', linewidths=2, linestyles='--')

    ax.scatter(X_norm[setosa_mask, 0], X_norm[setosa_mask, 1],
               c='#2ca02c', marker='o', s=50, edgecolors='k', linewidth=0.5,
               label='setosa', zorder=5)
    ax.scatter(X_norm[versi_mask, 0], X_norm[versi_mask, 1],
               c='#ff7f0e', marker='s', s=50, edgecolors='k', linewidth=0.5,
               label='versicolor', zorder=5)

    # 标注决策边界公式
    theta = model.theta
    ax.set_xlabel('Sepal Length (standardized)', fontsize=11)
    ax.set_ylabel('Petal Width (standardized)', fontsize=11)
    ax.set_title(f'Decision Boundary\nθ₀={theta[0]:.3f} + θ₁·x₁={theta[1]:.3f}·x₁ + θ₂·x₂={theta[2]:.3f}·x₂ = 0',
                 fontsize=11, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # --- 子图 3: 损失函数收敛曲线 ---
    ax = axes[2]
    ax.plot(model.loss_history, color='#1f77b4', linewidth=1.5)
    ax.set_xlabel('Iteration', fontsize=11)
    ax.set_ylabel('Cross-Entropy Loss', fontsize=11)
    ax.set_title(f'Loss Convergence (final loss = {model.loss_history[-1]:.6f})',
                 fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    # 添加对数坐标以更好地展示早期收敛
    if len(model.loss_history) > 100:
        ax.set_xscale('log')
        ax.set_xlabel('Iteration (log scale)', fontsize=11)

    plt.tight_layout()
    output_dir = os.path.dirname(os.path.abspath(__file__))
    plt.savefig(os.path.join(output_dir, 'task1_result.png'), dpi=150, bbox_inches='tight')
    plt.show()
    print(f"\n图表已保存至 task1_result.png")


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    print("\n" + "█" * 60)
    print("任务 1: 逻辑回归 — 山鸢尾 vs 变色鸢尾")
    print("Task 1: Logistic Regression — Setosa vs Versicolor")
    print("█" * 60)

    # 1. 加载数据
    X_orig, X_norm, y, mean, std = load_data()
    class_names = ['setosa', 'versicolor']

    # 2. 训练模型
    model = LogisticRegression(learning_rate=0.3, max_iter=5000, tol=1e-7)
    model.fit(X_norm, y)

    # 3. 评估
    accuracy = evaluate(model, X_norm, y, X_orig, class_names)

    # 4. 可视化
    visualize(model, X_norm, X_orig, y, mean, std)

    print(f"\n{'='*60}")
    print("Task 1 完成")
    print(f"{'='*60}")
