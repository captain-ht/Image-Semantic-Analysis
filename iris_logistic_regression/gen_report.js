const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  HeadingLevel, AlignmentType, BorderStyle, WidthType, ShadingType,
  Header, Footer, PageNumber, PageBreak, TableOfContents,
  LevelFormat
} = require("docx");

// ============================================================
// 辅助函数
// ============================================================
const border = { style: BorderStyle.SINGLE, size: 1, color: "999999" };
const borders = { top: border, bottom: border, left: border, right: border };
const cellMargins = { top: 60, bottom: 60, left: 100, right: 100 };

function headerCell(text, width) {
  return new TableCell({
    borders,
    width: { size: width, type: WidthType.DXA },
    shading: { fill: "2E75B6", type: ShadingType.CLEAR },
    margins: cellMargins,
    verticalAlign: "center",
    children: [new Paragraph({
      alignment: AlignmentType.CENTER,
      children: [new TextRun({ text, bold: true, font: "Arial", size: 20, color: "FFFFFF" })]
    })]
  });
}

function dataCell(text, width, opts = {}) {
  return new TableCell({
    borders,
    width: { size: width, type: WidthType.DXA },
    shading: opts.shading ? { fill: opts.shading, type: ShadingType.CLEAR } : undefined,
    margins: cellMargins,
    children: [new Paragraph({
      alignment: opts.center ? AlignmentType.CENTER : AlignmentType.LEFT,
      children: [new TextRun({ text: String(text), font: "Arial", size: 20, bold: opts.bold || false })]
    })]
  });
}

function heading1(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_1,
    children: [new TextRun({ text, font: "Arial" })]
  });
}

function heading2(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_2,
    children: [new TextRun({ text, font: "Arial" })]
  });
}

function heading3(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_3,
    children: [new TextRun({ text, font: "Arial" })]
  });
}

function para(text, opts = {}) {
  return new Paragraph({
    spacing: { after: 120, line: 360 },
    children: [new TextRun({ text, font: "Arial", size: 22, ...opts })]
  });
}

function bullet(text) {
  return new Paragraph({
    numbering: { reference: "bullets", level: 0 },
    spacing: { after: 80 },
    children: [new TextRun({ text, font: "Arial", size: 22 })]
  });
}

function formula(text) {
  return new Paragraph({
    spacing: { after: 80, before: 80 },
    alignment: AlignmentType.CENTER,
    children: [new TextRun({ text, font: "Courier New", size: 20, bold: true })]
  });
}

function screenshotPlaceholder(description, filename) {
  return [
    new Paragraph({
      spacing: { before: 200, after: 80 },
      alignment: AlignmentType.CENTER,
      shading: { fill: "FFF3CD", type: ShadingType.CLEAR },
      children: [
        new TextRun({ text: `── 【截图位置】──`, bold: true, font: "Arial", size: 22, color: "856404" }),
      ]
    }),
    new Paragraph({
      spacing: { after: 80 },
      alignment: AlignmentType.CENTER,
      shading: { fill: "FFF3CD", type: ShadingType.CLEAR },
      children: [
        new TextRun({ text: description, bold: true, font: "Arial", size: 22, color: "856404" }),
      ]
    }),
    new Paragraph({
      spacing: { after: 80 },
      alignment: AlignmentType.CENTER,
      shading: { fill: "FFF3CD", type: ShadingType.CLEAR },
      children: [
        new TextRun({ text: `运行程序: python3 ${filename}`, font: "Arial", size: 20, color: "856404" }),
      ]
    }),
    new Paragraph({
      spacing: { after: 200 },
      alignment: AlignmentType.CENTER,
      shading: { fill: "FFF3CD", type: ShadingType.CLEAR },
      children: [
        new TextRun({ text: "截图来源: 运行后自动保存的图片文件", font: "Arial", size: 20, color: "856404" }),
      ]
    }),
  ];
}

// ============================================================
// 文档结构
// ============================================================

const doc = new Document({
  styles: {
    default: { document: { run: { font: "Arial", size: 22 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 32, bold: true, font: "Arial", color: "1F4E79" },
        paragraph: { spacing: { before: 360, after: 200 }, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 28, bold: true, font: "Arial", color: "2E75B6" },
        paragraph: { spacing: { before: 280, after: 160 }, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 24, bold: true, font: "Arial", color: "404040" },
        paragraph: { spacing: { before: 200, after: 120 }, outlineLevel: 2 } },
    ]
  },
  numbering: {
    config: [
      { reference: "bullets",
        levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 720, hanging: 360 } } } }] },
    ]
  },
  sections: [
    // ====== 封面 ======
    {
      properties: {
        page: {
          size: { width: 11906, height: 16838 },
          margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 }
        }
      },
      children: [
        new Paragraph({ spacing: { before: 3600 } }),
        new Paragraph({
          alignment: AlignmentType.CENTER,
          spacing: { after: 400 },
          children: [new TextRun({ text: "逻辑回归分类实验报告", bold: true, font: "Arial", size: 52, color: "1F4E79" })]
        }),
        new Paragraph({
          alignment: AlignmentType.CENTER,
          spacing: { after: 200 },
          children: [new TextRun({ text: "Logistic Regression Classification on Iris Dataset", font: "Arial", size: 28, color: "666666" })]
        }),
        new Paragraph({ spacing: { before: 1200 } }),
        new Paragraph({
          alignment: AlignmentType.CENTER,
          spacing: { after: 100 },
          children: [new TextRun({ text: "实验课程: 机器学习与模式识别", font: "Arial", size: 24, color: "404040" })]
        }),
        new Paragraph({
          alignment: AlignmentType.CENTER,
          spacing: { after: 100 },
          children: [new TextRun({ text: "实验日期: 2026年5月19日", font: "Arial", size: 24, color: "404040" })]
        }),
        new Paragraph({
          alignment: AlignmentType.CENTER,
          children: [new TextRun({ text: "运行环境: conda (Image-Semantic-Analysis)", font: "Arial", size: 24, color: "404040" })]
        }),
      ]
    },

    // ====== 目录 + 正文 ======
    {
      properties: {
        page: {
          size: { width: 11906, height: 16838 },
          margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 }
        }
      },
      headers: {
        default: new Header({
          children: [new Paragraph({
            alignment: AlignmentType.RIGHT,
            children: [new TextRun({ text: "逻辑回归分类实验报告", font: "Arial", size: 18, color: "999999" })]
          })]
        })
      },
      footers: {
        default: new Footer({
          children: [new Paragraph({
            alignment: AlignmentType.CENTER,
            children: [new TextRun({ text: "第 ", font: "Arial", size: 18, color: "999999" }),
                       new TextRun({ children: [PageNumber.CURRENT], font: "Arial", size: 18, color: "999999" }),
                       new TextRun({ text: " 页", font: "Arial", size: 18, color: "999999" })]
          })]
        })
      },
      children: [

        // ====== 目录 ======
        new TableOfContents("目录", { hyperlink: true, headingStyleRange: "1-3" }),
        new Paragraph({ children: [new PageBreak()] }),

        // ====== 第一章: 实验原理 ======
        heading1("一、实验原理"),
        heading2("1.1 逻辑回归模型"),
        para("逻辑回归（Logistic Regression）是一种用于二分类的线性分类模型。它通过 Sigmoid 函数将线性回归的输出映射到 (0, 1) 区间，表示样本属于正类的概率："),
        formula("h_θ(x) = σ(θᵀx) = 1 / (1 + e^{-θᵀx})"),
        para("其中 θ 是模型参数向量，x 是特征向量（含偏置项 x₀ = 1）。"),

        heading2("1.2 损失函数与梯度下降"),
        para("逻辑回归使用交叉熵（Cross-Entropy）作为损失函数："),
        formula("J(θ) = -(1/m) Σ [y⁽ⁱ⁾ log(h_θ(x⁽ⁱ⁾)) + (1-y⁽ⁱ⁾) log(1 - h_θ(x⁽ⁱ⁾))]"),
        para("使用梯度下降法更新参数："),
        formula("θ := θ - η · (1/m) Xᵀ (h_θ(X) - y)"),
        para("其中 η 为学习率（本实验取 η=0.3），m 为样本数。"),

        heading2("1.3 决策边界"),
        para("逻辑回归的决策边界是线性的：θ₀ + θ₁x₁ + θ₂x₂ = 0。这个超平面将特征空间分为两个区域，分别对应两个类别。"),

        heading2("1.4 One-vs-Rest 多分类策略（Task 2）"),
        para("对于 K 类分类问题，One-vs-Rest (OvR) 策略训练 K 个二分类器："),
        para(""),
        bullet("分类器 k: 将类别 k 视为正类 (+1)，其余 K-1 类视为负类 (-1)"),
        bullet("预测时: 选择输出概率最大的分类器对应的类别"),
        para(""),
        para("对于鸢尾花的 3 分类问题，需要训练 3 个逻辑回归二分类器："),
        bullet("分类器 1: setosa vs (versicolor + virginica)"),
        bullet("分类器 2: versicolor vs (setosa + virginica)"),
        bullet("分类器 3: virginica vs (setosa + versicolor)"),

        heading2("1.5 特征标准化"),
        para("在训练前对特征进行 Z-score 标准化，使每个特征的均值为 0，标准差为 1。这有助于梯度下降的收敛。"),

        // ====== 第二章: 实验环境 ======
        new Paragraph({ children: [new PageBreak()] }),
        heading1("二、实验环境"),

        heading2("2.1 硬件环境"),
        para("实验在 MacBook (Apple Silicon, ARM64) 上进行。"),

        heading2("2.2 软件环境"),
        new Table({
          width: { size: 9026, type: WidthType.DXA },
          columnWidths: [2500, 6526],
          rows: [
            new TableRow({ children: [headerCell("项目", 2500), headerCell("配置", 6526)] }),
            new TableRow({ children: [dataCell("操作系统", 2500, { shading: "F2F7FB" }), dataCell("macOS 26 (Darwin 25.3.0)", 6526, { shading: "F2F7FB" })] }),
            new TableRow({ children: [dataCell("Conda 环境", 2500), dataCell("Image-Semantic-Analysis", 6526)] }),
            new TableRow({ children: [dataCell("Python 版本", 2500, { shading: "F2F7FB" }), dataCell("3.11", 6526, { shading: "F2F7FB" })] }),
            new TableRow({ children: [dataCell("核心库", 2500), dataCell("numpy, scipy, matplotlib, scikit-learn", 6526)] }),
            new TableRow({ children: [dataCell("数据文件", 2500, { shading: "F2F7FB" }), dataCell("fisheriris.mat (鸢尾花数据集)", 6526, { shading: "F2F7FB" })] }),
          ]
        }),

        // ====== 第三章: 实验过程 ======
        new Paragraph({ children: [new PageBreak()] }),
        heading1("三、实验过程"),

        heading2("3.1 数据准备"),
        para("实验数据来自 fisheriris.mat，是经典的鸢尾花数据集（Iris Dataset），包含 150 条样本："),
        bullet("setosa（山鸢尾）: 50 条"),
        bullet("versicolor（变色鸢尾）: 50 条"),
        bullet("virginica（维吉尼亚鸢尾）: 50 条"),
        para(""),
        para("每条样本有 4 个属性: 花萼长 (sepal length)、花萼宽 (sepal width)、花瓣长 (petal length)、花瓣宽 (petal width)。"),
        para("本实验选择花萼长（Sepal Length）和花瓣宽（Petal Width）作为分类依据。"),

        heading2("3.2 Task 1: 二元逻辑回归 — setosa vs versicolor"),
        heading3("3.2.1 实验步骤"),
        bullet("步骤 1: 从 fisheriris.mat 加载数据，提取 setosa (0-49行) 和 versicolor (50-99行)，共 100 条样本"),
        bullet("步骤 2: 选择花萼长 (col 0) 和花瓣宽 (col 3) 作为特征"),
        bullet("步骤 3: Z-score 标准化特征"),
        bullet("步骤 4: 初始化逻辑回归模型 (学习率 η=0.3, max_iter=5000, tol=1e-7)"),
        bullet("步骤 5: 梯度下降训练，记录每次迭代的损失值"),
        bullet("步骤 6: 评估模型（混淆矩阵、准确率、精确率、召回率、F1）"),
        bullet("步骤 7: 绘制决策边界和损失收敛曲线"),

        heading3("3.2.2 训练过程"),
        para("初始参数 θ = [0, 0, 0]ᵀ，经过 5000 次迭代后，损失从 0.5914 下降至 0.0027。"),
        para("最终模型参数："),
        para("  θ₀ (偏置)  = 1.0067"),
        para("  θ₁ (花萼长) = 1.0906"),
        para("  θ₂ (花瓣宽) = 8.7240"),

        heading2("3.3 Task 2: One-vs-Rest 多分类 — 三种鸢尾花"),
        heading3("3.3.1 实验步骤"),
        bullet("步骤 1: 从 fisheriris.mat 加载全部 150 条样本"),
        bullet("步骤 2: 标准化特征"),
        bullet("步骤 3: 训练 3 个 OvR 逻辑回归分类器"),
        bullet("  ─ 分类器 1: setosa vs Rest (损失: 0.0052)"),
        bullet("  ─ 分类器 2: versicolor vs Rest (损失: 0.6291, 254次迭代收敛)"),
        bullet("  ─ 分类器 3: virginica vs Rest (损失: 0.1113)"),
        bullet("步骤 4: 综合 3 个分类器，取最大概率类别作为预测"),
        bullet("步骤 5: 评估并绘制决策区域"),

        heading3("3.3.2 注意事项"),
        para("versicolor vs Rest 分类器的损失较高（0.629），原因是仅使用花萼长和花瓣宽两个特征无法将 versicolor 从 setosa + virginica 的并集中线性分开。这导致部分 versicolor 样本被误分类。"),

        ...screenshotPlaceholder("图1: Task 1 决策边界与损失收敛曲线", "task1_binary_logistic.py"),
        para("说明: 运行 task1_binary_logistic.py 后自动生成 task1_result.png，包含 3 个子图："),
        bullet("左图: 原始数据散点分布"),
        bullet("中图: 标准化空间中的决策边界（含 θ 参数标注）"),
        bullet("右图: 交叉熵损失函数收敛曲线"),

        ...screenshotPlaceholder("图2: Task 2 三种鸢尾花 OvR 分类结果", "task2_multiclass_ovr.py"),
        para("说明: 运行 task2_multiclass_ovr.py 后自动生成 task2_result.png，包含 5 个子图："),
        bullet("左上: 三种鸢尾花原始数据分布"),
        bullet("右上: One-vs-Rest 决策区域叠加"),
        bullet("左下: setosa vs Rest 分类器决策边界"),
        bullet("中下: versicolor vs Rest 分类器决策边界"),
        bullet("右下: virginica vs Rest 分类器决策边界"),

        // ====== 第四章: 实验结果 ======
        new Paragraph({ children: [new PageBreak()] }),
        heading1("四、实验结果"),

        heading2("4.1 Task 1: setosa vs versicolor 二元分类"),
        heading3("4.1.1 分类结果"),
        para("模型在 100 条测试样本上取得了 100% 的准确率："),

        new Table({
          width: { size: 9026, type: WidthType.DXA },
          columnWidths: [2750, 3138, 3138],
          rows: [
            new TableRow({ children: [
              headerCell("", 2750), headerCell("预测 setosa", 3138), headerCell("预测 versicolor", 3138)
            ]}),
            new TableRow({ children: [
              dataCell("实际 setosa", 2750, { shading: "F2F7FB" }),
              dataCell("50", 3138, { center: true, shading: "F2F7FB" }),
              dataCell("0", 3138, { center: true, shading: "F2F7FB" })
            ]}),
            new TableRow({ children: [
              dataCell("实际 versicolor", 2750),
              dataCell("0", 3138, { center: true }),
              dataCell("50", 3138, { center: true })
            ]}),
          ]
        }),

        para(""),
        new Table({
          width: { size: 9026, type: WidthType.DXA },
          columnWidths: [3000, 3013, 3013],
          rows: [
            new TableRow({ children: [headerCell("指标", 3000), headerCell("数值", 3013), headerCell("说明", 3013)] }),
            ...[
              ["准确率 (Accuracy)", "1.0000 (100%)", "所有样本均正确分类"],
              ["精确率 (Precision)", "1.0000", "无假阳性"],
              ["召回率 (Recall)", "1.0000", "无假阴性"],
              ["F1 分数", "1.0000", "完美分类"],
              ["训练迭代次数", "5000", "达到最大迭代上限"],
              ["最终损失", "0.002718", "损失极低，模型充分收敛"],
            ].map((row, i) => new TableRow({ children: row.map((val, j) =>
              dataCell(val, [3000, 3013, 3013][j], { shading: i % 2 === 0 ? "F2F7FB" : undefined, center: j === 1 })
            )}))
          ]
        }),

        heading3("4.1.2 模型分析"),
        para("setosa 和 versicolor 在两个特征（花萼长和花瓣宽）上完全线性可分。梯度下降需要较多迭代次数（5000 次）才能收敛，这是因为学习率 η=0.3 设置较保守。"),
        para("从决策边界参数可以看出，花瓣宽（θ₂=8.72）对分类的贡献远大于花萼长（θ₁=1.09），说明花瓣宽是区分两类更重要的特征。"),

        heading2("4.2 Task 2: 三种鸢尾花多分类"),
        heading3("4.2.1 分类结果"),
        para("One-vs-Rest 策略在 150 条样本上取得 94.67% 的准确率（142/150），与 sklearn 的 OvR 实现完全一致："),

        new Table({
          width: { size: 9026, type: WidthType.DXA },
          columnWidths: [2750, 2813, 2813, 650],
          rows: [
            new TableRow({ children: [
              headerCell("", 2750), headerCell("预测 setosa", 2813), headerCell("预测 versicolor", 2813), headerCell("预测 virginica", 650)
            ]}),
            new TableRow({ children: [
              dataCell("实际 setosa", 2750, { shading: "F2F7FB" }),
              dataCell("50", 2813, { center: true, shading: "F2F7FB" }),
              dataCell("0", 2813, { center: true, shading: "F2F7FB" }),
              dataCell("0", 650, { center: true, shading: "F2F7FB" })
            ]}),
            new TableRow({ children: [
              dataCell("实际 versicolor", 2750),
              dataCell("0", 2813, { center: true }),
              dataCell("45", 2813, { center: true }),
              dataCell("5", 650, { center: true })
            ]}),
            new TableRow({ children: [
              dataCell("实际 virginica", 2750, { shading: "F2F7FB" }),
              dataCell("0", 2813, { center: true, shading: "F2F7FB" }),
              dataCell("3", 2813, { center: true, shading: "F2F7FB" }),
              dataCell("47", 650, { center: true, shading: "F2F7FB" })
            ]}),
          ]
        }),
        para(""),
        para("各类别准确率："),
        bullet("setosa: 100.0%（50/50 正确）"),
        bullet("versicolor: 90.0%（45/50 正确，5 条误判为 virginica）"),
        bullet("virginica: 94.0%（47/50 正确，3 条误判为 versicolor）"),

        heading3("4.2.2 误差分析"),
        para("8 条分类错误全部发生在 versicolor 和 virginica 之间。这是因为 versicolor 和 virginica 在花萼长和花瓣宽两个维度上存在部分重叠区域。仅使用两个特征的 OvR 逻辑回归无法完全分离它们。"),
        para("setosa 类别与其余两类完全线性可分，因此分类器 1（setosa vs Rest）100% 正确。"),

        heading2("4.3 与 sklearn 基准对比"),
        new Table({
          width: { size: 9026, type: WidthType.DXA },
          columnWidths: [3500, 2763, 2763],
          rows: [
            new TableRow({ children: [headerCell("模型", 3500), headerCell("Task 1 准确率", 2763), headerCell("Task 2 准确率", 2763)] }),
            new TableRow({ children: [
              dataCell("手写实现 (梯度下降)", 3500, { shading: "F2F7FB" }),
              dataCell("100.00%", 2763, { center: true, shading: "F2F7FB" }),
              dataCell("94.67%", 2763, { center: true, shading: "F2F7FB" })
            ]}),
            new TableRow({ children: [
              dataCell("sklearn OvR + LogisticRegression", 3500),
              dataCell("—", 2763, { center: true }),
              dataCell("94.67%", 2763, { center: true })
            ]}),
          ]
        }),
        para(""),
        para("手写实现与 sklearn 的结果完全一致（94.67%），验证了算法实现和 OvR 策略的正确性。"),

        heading2("4.4 实验结论"),
        bullet("逻辑回归在手写梯度下降实现下，对 setosa vs versicolor 二分类达到了 100% 的准确率（两类完全线性可分）。"),
        bullet("One-vs-Rest 策略成功将二分类逻辑回归扩展为三分类器，整体准确率 94.67%。"),
        bullet("仅使用两个特征（花萼长和花瓣宽）时，versicolor 和 virginica 之间存在线性不可分的重叠区域，导致约 8% 的误分类率。"),
        bullet("花瓣宽（Petal Width）对分类的判别能力显著强于花萼长（Sepal Length），这从决策边界参数 θ₂ >> θ₁ 可以看出。"),
        bullet("手写实现与 sklearn 标准库结果完全一致，证明了算法实现的正确性。"),

        new Paragraph({ spacing: { before: 400 } }),
        para("── 实验报告结束 ──", { alignment: AlignmentType.CENTER, bold: true, color: "999999" }),
      ]
    }
  ]
});

// ============================================================
// 生成文件
// ============================================================

Packer.toBuffer(doc).then(buffer => {
  const outPath = "/Users/captain-h/Downloads/Image Semantic Analysis/iris_logistic_regression_report.docx";
  fs.writeFileSync(outPath, buffer);
  console.log("Report 2 generated: " + outPath);
});
