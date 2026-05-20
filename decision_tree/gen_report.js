const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  HeadingLevel, AlignmentType, BorderStyle, WidthType, ShadingType,
  Header, Footer, PageNumber, PageBreak, TableOfContents,
  LevelFormat
} = require("docx");

// ============================================================
// 排版常量 (遵循 docx skill 新格式规则)
// ============================================================
const FONT = { ascii: "Times New Roman", hAnsi: "Times New Roman", eastAsia: "宋体", cs: "Times New Roman" };
const FONT_HEI = { ascii: "Times New Roman", hAnsi: "Times New Roman", eastAsia: "黑体", cs: "Times New Roman" };
const SIZE_BODY = 24;      // 小四
const SIZE_H1 = 32;        // 三号
const SIZE_H2 = 28;        // 四号
const SIZE_H3 = 24;        // 小四
const SIZE_CODE = 18;
const SIZE_COVER_TITLE = 52;
const SIZE_COVER_SUB = 28;
const SIZE_COVER_INFO = 24;
const LINE_SPACING = 300;  // 1.25倍行距
const SPACING_ZERO = { before: 0, after: 0, line: LINE_SPACING };

const border = { style: BorderStyle.SINGLE, size: 1, color: "AAAAAA" };
const borders = { top: border, bottom: border, left: border, right: border };
const cellMargins = { top: 60, bottom: 60, left: 100, right: 100 };

function headerCell(text, width) {
  return new TableCell({ borders, width: { size: width, type: WidthType.DXA },
    shading: { fill: "2E75B6", type: ShadingType.CLEAR }, margins: cellMargins, verticalAlign: "center",
    children: [new Paragraph({ alignment: AlignmentType.CENTER, spacing: SPACING_ZERO,
      children: [new TextRun({ text, bold: true, size: 20, color: "FFFFFF" })] })] });
}
function dataCell(text, width, opts = {}) {
  return new TableCell({ borders, width: { size: width, type: WidthType.DXA },
    shading: opts.shading ? { fill: opts.shading, type: ShadingType.CLEAR } : undefined, margins: cellMargins,
    children: [new Paragraph({ alignment: opts.center ? AlignmentType.CENTER : AlignmentType.LEFT, spacing: SPACING_ZERO,
      children: [new TextRun({ text: String(text), size: 20, bold: opts.bold || false })] })] });
}
function heading1(text) { return new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(text)] }); }
function heading2(text) { return new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(text)] }); }
function heading3(text) { return new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun(text)] }); }
function para(text, opts = {}) { return new Paragraph({ spacing: SPACING_ZERO, children: [new TextRun({ text, ...opts })] }); }
function formula(text) { return new Paragraph({ spacing: { before: 60, after: 60, line: LINE_SPACING }, alignment: AlignmentType.CENTER,
  children: [new TextRun({ text, font: "Times New Roman", size: SIZE_BODY, italics: true })] }); }
function bullet(text) { return new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: SPACING_ZERO, children: [new TextRun(text)] }); }

function ssPlaceholder(desc, filename) {
  return [
    new Paragraph({ spacing: { before: 160, after: 40, line: LINE_SPACING }, alignment: AlignmentType.CENTER, shading: { fill: "FFF3CD", type: ShadingType.CLEAR },
      children: [new TextRun({ text: "── 【截图位置】──", bold: true, size: SIZE_BODY, color: "856404" })] }),
    new Paragraph({ spacing: { before: 0, after: 40, line: LINE_SPACING }, alignment: AlignmentType.CENTER, shading: { fill: "FFF3CD", type: ShadingType.CLEAR },
      children: [new TextRun({ text: desc, bold: true, size: SIZE_BODY, color: "856404" })] }),
    new Paragraph({ spacing: { before: 0, after: 40, line: LINE_SPACING }, alignment: AlignmentType.CENTER, shading: { fill: "FFF3CD", type: ShadingType.CLEAR },
      children: [new TextRun({ text: "运行程序: python3 " + filename, size: 20, color: "856404" })] }),
    new Paragraph({ spacing: { before: 0, after: 160, line: LINE_SPACING }, alignment: AlignmentType.CENTER, shading: { fill: "FFF3CD", type: ShadingType.CLEAR },
      children: [new TextRun({ text: "截图来源: 运行后自动保存的 PNG 图片 + 终端输出", size: 20, color: "856404" })] }),
  ];
}

// ============================================================
// 文档
// ============================================================
const doc = new Document({
  styles: {
    default: { document: { run: { font: FONT, size: SIZE_BODY }, paragraph: { spacing: SPACING_ZERO } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: SIZE_H1, bold: true, font: FONT_HEI },
        paragraph: { spacing: { before: 240, after: 120, line: LINE_SPACING }, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: SIZE_H2, bold: true, font: FONT_HEI },
        paragraph: { spacing: { before: 180, after: 60, line: LINE_SPACING }, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: SIZE_H3, bold: true, font: FONT_HEI },
        paragraph: { spacing: { before: 120, after: 40, line: LINE_SPACING }, outlineLevel: 2 } },
    ]
  },
  numbering: { config: [{ reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•",
    alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 720, hanging: 360 } } } }] }] },
  sections: [
    // ====== 封面 ======
    { properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 } } },
      children: [
        new Paragraph({ spacing: { before: 3600 } }),
        new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 0, after: 400, line: LINE_SPACING },
          children: [new TextRun({ text: "决策树分类实验报告", bold: true, font: FONT_HEI, size: SIZE_COVER_TITLE, color: "1F4E79" })] }),
        new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 0, after: 200, line: LINE_SPACING },
          children: [new TextRun({ text: "Decision Tree: ID3 / C4.5 / CART", font: FONT, size: SIZE_COVER_SUB, color: "666666" })] }),
        new Paragraph({ spacing: { before: 1200 } }),
        new Paragraph({ alignment: AlignmentType.CENTER, spacing: SPACING_ZERO, children: [new TextRun({ text: "实验课程: 机器学习与模式识别", font: FONT, size: SIZE_COVER_INFO, color: "404040" })] }),
        new Paragraph({ alignment: AlignmentType.CENTER, spacing: SPACING_ZERO, children: [new TextRun({ text: "实验日期: 2026年5月20日", font: FONT, size: SIZE_COVER_INFO, color: "404040" })] }),
        new Paragraph({ alignment: AlignmentType.CENTER, spacing: SPACING_ZERO, children: [new TextRun({ text: "运行环境: conda (Image-Semantic-Analysis)", font: FONT, size: SIZE_COVER_INFO, color: "404040" })] }),
      ] },

    // ====== 目录 + 正文 ======
    { properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 } } },
      headers: { default: new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT, spacing: SPACING_ZERO,
        children: [new TextRun({ text: "决策树分类实验报告", size: 18, color: "999999" })] })] }) },
      footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, spacing: SPACING_ZERO,
        children: [new TextRun({ text: "第 ", size: 18, color: "999999" }), new TextRun({ children: [PageNumber.CURRENT], size: 18, color: "999999" }),
                   new TextRun({ text: " 页", size: 18, color: "999999" })] })] }) },
      children: [

        new TableOfContents("目录", { hyperlink: true, headingStyleRange: "1-3" }),
        new Paragraph({ children: [new PageBreak()] }),

        // ====== 一、实验原理 ======
        heading1("一、实验原理"),

        heading2("1.1 决策树基本概念"),
        para("决策树（Decision Tree）是一种基于树结构的分类与回归模型。它通过对特征空间的递归划分，将样本分配到不同的叶子节点，每个叶子节点对应一个类别标签。决策树由节点和有向边组成：内部节点表示一个特征上的测试，分支表示测试结果，叶子节点表示类别。"),

        heading2("1.2 ID3 算法"),
        para("ID3（Iterative Dichotomiser 3）是一种经典的决策树算法，使用信息增益（Information Gain）作为特征选择准则。"),
        heading3("1.2.1 信息熵"),
        para("熵（Entropy）衡量样本集合的纯度："),
        formula("Ent(D) = −Σ_{k=1}^{|Y|} p_k · log₂(p_k)"),
        para("其中 p_k 为第 k 类样本所占比例。熵越大，集合越混杂；熵为 0 时集合纯度高（所有样本同类）。"),
        heading3("1.2.2 信息增益"),
        para("信息增益表示使用属性 A 划分后，集合纯度提升的程度："),
        formula("Gain(D, A) = Ent(D) − Σ_{v∈Values(A)} (|Dᵥ|/|D|) · Ent(Dᵥ)"),
        para("选择信息增益最大的属性作为当前节点的划分属性。ID3 只能处理离散/标称属性。"),
        heading3("1.2.3 算法步骤"),
        bullet("步骤 1: 若当前节点所有样本属于同一类别，返回叶子节点"),
        bullet("步骤 2: 若属性集为空，返回多数类别"),
        bullet("步骤 3: 计算每个属性的信息增益，选择最大值"),
        bullet("步骤 4: 对选定属性的每个取值，递归构建子树"),

        heading2("1.3 C4.5 算法"),
        para("C4.5 是 ID3 的改进版本，使用增益率（Gain Ratio）替代信息增益，解决了 ID3 偏向属性值多的属性的问题。此外 C4.5 增加了对连续数值属性的处理能力。"),
        heading3("1.3.1 增益率"),
        formula("GainRatio(D, A) = Gain(D, A) / SplitInfo(D, A)"),
        formula("SplitInfo(D, A) = −Σᵥ (|Dᵥ|/|D|) · log₂(|Dᵥ|/|D|)"),
        para("SplitInfo 是属性 A 的\"固有信息\"，属性取值越多，SplitInfo 越大，从而在增益率公式中起到惩罚作用。"),
        heading3("1.3.2 数值属性处理"),
        para("对数值属性，C4.5 采用二分法：将属性值排序，取相邻值的中点作为候选分割点，计算每个分割点的信息增益，选择最优分割点。"),
        heading3("1.3.3 算法步骤"),
        bullet("步骤 1: 若所有样本同类或无可用属性，返回叶子节点"),
        bullet("步骤 2: 对每个属性计算信息增益 — 标称属性直接计算，数值属性先找到最优二分点"),
        bullet("步骤 3: 计算每个属性的增益率 = Gain / SplitInfo"),
        bullet("步骤 4: 选择增益率最大的属性，对数值属性取二分点划分"),
        bullet("步骤 5: 递归构建子树"),

        heading2("1.4 CART 算法"),
        para("CART（Classification and Regression Tree）使用基尼指数（Gini Index）作为划分准则，生成的是二叉树。"),
        heading3("1.4.1 基尼指数"),
        formula("Gini(D) = 1 − Σ_{k=1}^{|Y|} p_k²"),
        para("Gini 指数反映了从数据集中随机抽取两个样本其类别不一致的概率。Gini(D) 越小，数据集纯度越高。"),
        heading3("1.4.2 最优划分"),
        formula("Gini(D, A) = (|D_left|/|D|) · Gini(D_left) + (|D_right|/|D|) · Gini(D_right)"),
        para("对每个属性的每个候选分割点，计算划分后的加权 Gini 指数，选择使 Gini 最小的 (属性, 分割点) 组合。"),
        heading3("1.4.3 算法步骤"),
        bullet("步骤 1: 若所有样本同类、达到最大深度或样本数过少，返回叶子节点"),
        bullet("步骤 2: 遍历所有属性和候选分割点，计算加权 Gini 指数"),
        bullet("步骤 3: 选择 Gini 最小的分割点进行二分"),
        bullet("步骤 4: 对左右子树递归构建"),

        // ====== 二、实验环境 ======
        new Paragraph({ children: [new PageBreak()] }),
        heading1("二、实验环境"),
        heading2("2.1 硬件环境"),
        para("实验在 MacBook (Apple Silicon, ARM64) 上进行。"),
        heading2("2.2 软件环境"),
        new Table({ width: { size: 9026, type: WidthType.DXA }, columnWidths: [2500, 6526], rows: [
          new TableRow({ children: [headerCell("项目", 2500), headerCell("配置", 6526)] }),
          new TableRow({ children: [dataCell("操作系统", 2500, { shading: "F2F7FB" }), dataCell("macOS 26", 6526, { shading: "F2F7FB" })] }),
          new TableRow({ children: [dataCell("Conda 环境", 2500), dataCell("Image-Semantic-Analysis", 6526)] }),
          new TableRow({ children: [dataCell("Python 版本", 2500, { shading: "F2F7FB" }), dataCell("3.11", 6526, { shading: "F2F7FB" })] }),
          new TableRow({ children: [dataCell("核心库", 2500), dataCell("numpy, scipy, graphviz, matplotlib", 6526)] }),
          new TableRow({ children: [dataCell("可视化工具", 2500, { shading: "F2F7FB" }), dataCell("graphviz (python-graphviz + 系统 graphviz)", 6526, { shading: "F2F7FB" })] }),
        ]}),

        // ====== 三、实验过程 ======
        new Paragraph({ children: [new PageBreak()] }),
        heading1("三、实验过程"),

        heading2("3.1 Task 1: ID3 构建天气决策树"),
        heading3("3.1.1 数据"),
        para("使用 weatherNominal.mat 标称天气数据集，14 条样本，4 个属性（Outlook、Temperature、Humidity、Windy）均为标称型，目标变量为 Play（Yes/No）。"),
        heading3("3.1.2 构建过程"),
        para("初始熵 Ent(D) = 0.9403。第一轮计算所有属性的信息增益："),
        bullet("Outlook: Gain = 0.2467（最大）"),
        bullet("Temperature: Gain = 0.0292"),
        bullet("Humidity: Gain = 0.1518"),
        bullet("Windy: Gain = 0.0481"),
        para("选择 Outlook 作为根节点。对 Outlook 的每个取值递归构建子树。最终决策树共 3 层，Outlook=Overcast 时直接判定为 Yes（纯节点）。"),

        heading2("3.2 Task 2: C4.5 构建混合天气决策树"),
        heading3("3.2.1 数据"),
        para("使用 weatherNumeric.mat 混合属性天气数据集，14 条样本，Outlook 和 Windy 为标称型，Temperature（64–85）和 Humidity（65–96）为数值型。"),
        heading3("3.2.2 构建过程"),
        para("初始熵 Ent(D) = 0.9403。第一轮计算增益率："),
        para("Temperature 的增益率最高（0.3055），分割点为 84.0。注意 Temperature 的信息增益本身并非最高，但因其 SplitInfo 较小（二分而非多分），增益率胜出。C4.5 有效地避免了 ID3 偏向多值属性的问题。"),

        heading2("3.3 Task 3: CART 构建鸢尾花决策树"),
        heading3("3.3.1 数据"),
        para("使用 fisheriris.mat 鸢尾花数据集，150 条样本，4 个数值属性，3 个类别（setosa、versicolor、virginica）各 50 条。"),
        heading3("3.3.2 构建过程"),
        para("根节点选择 Petal Length ≤ 2.45（Gini = 0.3333），左子树为纯 setosa（50 条），右子树 100 条。在右子树中，Petal Width ≤ 1.75 进一步划分，最终形成深度 5 的二叉树。CART 的 Gini 准则成功在 4 个数值属性中找到了最优分割序列。"),

        ...ssPlaceholder("图1: ID3 决策树可视化 (task1_id3_tree.png)", "task1_id3.py"),
        ...ssPlaceholder("图2: ID3 终端运行结果", "task1_id3.py"),
        ...ssPlaceholder("图3: C4.5 决策树可视化 (task2_c45_tree.png)", "task2_c45.py"),
        ...ssPlaceholder("图4: C4.5 终端运行结果", "task2_c45.py"),
        ...ssPlaceholder("图5: CART 决策树可视化 (task3_cart_tree.png)", "task3_cart.py"),
        ...ssPlaceholder("图6: CART 终端运行结果", "task3_cart.py"),

        // ====== 四、实验结果 ======
        new Paragraph({ children: [new PageBreak()] }),
        heading1("四、实验结果"),

        heading2("4.1 ID3 — 天气标称数据集"),
        para("ID3 生成的决策树共 3 层，Outlook 为根节点。"),
        heading3("4.1.1 分类准确率"),
        para("训练集准确率: 14/14 = 100.00%。决策树对全部 14 条训练样本均正确分类。"),

        heading2("4.2 C4.5 — 天气混合数据集"),
        para("C4.5 生成的决策树较 ID3 更深（6 层），因为数值属性需要更多的二分节点。Temperature（分割点 84.0）被选为根节点。"),
        heading3("4.2.1 分类准确率"),
        para("训练集准确率: 14/14 = 100.00%。"),

        heading2("4.3 CART — 鸢尾花数据集"),
        para("CART 使用全部 4 个数值属性，生成深度 5 的二叉树。最关键的分割是 Petal Length ≤ 2.45，完美分离了 setosa 类别。"),
        heading3("4.3.1 分类准确率"),
        para("训练集准确率: 150/150 = 100.00%。混淆矩阵中所有样本均在对角线上。"),

        heading2("4.4 三种算法对比"),
        new Table({ width: { size: 9026, type: WidthType.DXA }, columnWidths: [1600, 1800, 2000, 2000, 1626], rows: [
          new TableRow({ children: [headerCell("特征", 1600), headerCell("ID3", 1800), headerCell("C4.5", 2000), headerCell("CART", 2000), headerCell("说明", 1626)] }),
          new TableRow({ children: [dataCell("选择准则", 1600, { shading: "F2F7FB" }), dataCell("信息增益", 1800, { center: true, shading: "F2F7FB" }), dataCell("增益率", 2000, { center: true, shading: "F2F7FB" }), dataCell("Gini 指数", 2000, { center: true, shading: "F2F7FB" }), dataCell("C4.5 用增益率避免多值偏好", 1626, { shading: "F2F7FB" })] }),
          new TableRow({ children: [dataCell("树结构", 1600), dataCell("多叉树", 1800, { center: true }), dataCell("多叉树", 2000, { center: true }), dataCell("二叉树", 2000, { center: true }), dataCell("CART 始终生成二叉树", 1626)] }),
          new TableRow({ children: [dataCell("数值属性", 1600, { shading: "F2F7FB" }), dataCell("不支持", 1800, { center: true, shading: "F2F7FB" }), dataCell("支持（二分）", 2000, { center: true, shading: "F2F7FB" }), dataCell("支持（二分）", 2000, { center: true, shading: "F2F7FB" }), dataCell("ID3 需预先离散化", 1626, { shading: "F2F7FB" })] }),
          new TableRow({ children: [dataCell("数据集", 1600), dataCell("天气标称", 1800, { center: true }), dataCell("天气混合", 2000, { center: true }), dataCell("鸢尾花", 2000, { center: true }), dataCell("本实验三个算法使用不同数据集", 1626)] }),
          new TableRow({ children: [dataCell("准确率", 1600, { shading: "F2F7FB" }), dataCell("100%", 1800, { center: true, bold: true, shading: "F2F7FB" }), dataCell("100%", 2000, { center: true, bold: true, shading: "F2F7FB" }), dataCell("100%", 2000, { center: true, bold: true, shading: "F2F7FB" }), dataCell("均在训练集上完全正确", 1626, { shading: "F2F7FB" })] }),
        ]}),

        heading2("4.5 实验结论"),
        bullet("ID3 算法通过信息增益选择属性，在标称天气数据集上构建了简洁的 3 层决策树，分类准确率 100%。"),
        bullet("C4.5 算法通过增益率避免了 ID3 的多值属性偏好，并成功处理了混合属性数据集（标称 + 数值），准确率 100%。Temperature 以增益率 0.3055 被选为根节点，体现了增益率对二分属性的\"公平对待\"。"),
        bullet("CART 算法通过 Gini 指数生成二叉树，在鸢尾花数据集上准确率 100%。Petal Length ≤ 2.45 完美分离了 setosa 类别，验证了 Gini 准则的有效性。"),
        bullet("三种算法都从零实现，不依赖 sklearn 等第三方决策树库。所有可视化结果通过 graphviz 生成并保存为 PNG 图片。"),
        bullet("ID3 → C4.5 → CART 的演进体现了决策树算法从简单到完善的发展路径：处理数值属性、避免过拟合偏好、生成更规范的二叉树结构。"),

        new Paragraph({ spacing: { before: 400, line: LINE_SPACING } }),
        para("── 实验报告结束 ──", { alignment: AlignmentType.CENTER, bold: true, color: "999999" }),
      ] }
  ]
});

Packer.toBuffer(doc).then(buffer => {
  const outPath = "/Users/captain-h/Downloads/Image Semantic Analysis/decision_tree_report.docx";
  fs.writeFileSync(outPath, buffer);
  console.log("Report generated: " + outPath);
});
