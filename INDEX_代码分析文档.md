# 📚 FedDWA 代码分析文档索引

> **一站式导航**: 快速找到您需要的文档

---

## 🎯 根据您的需求选择文档

### 我想快速上手 → **[QUICK_REFERENCE.md](./QUICK_REFERENCE.md)**
- ⏱️ 15-20 分钟阅读
- 📝 6,000+ 字
- 💡 命令示例、参数速查、问题排查

### 我想理解原理 → **[ARCHITECTURE_DIAGRAMS.md](./ARCHITECTURE_DIAGRAMS.md)**
- ⏱️ 30-45 分钟阅读
- 📝 8,000+ 字
- 🎨 50+ 可视化图表、流程图、架构图

### 我想深入研究 → **[CODE_ANALYSIS_MODEL_ARCHITECTURE.md](./CODE_ANALYSIS_MODEL_ARCHITECTURE.md)**
- ⏱️ 60-90 分钟阅读
- 📝 23,000+ 字
- 🔬 完整架构分析、算法推导、代码详解

### 我想了解全貌 → **[CODE_ANALYSIS_README.md](./CODE_ANALYSIS_README.md)**
- ⏱️ 10-15 分钟阅读
- 📝 4,000+ 字
- 🗺️ 文档导航、学习路径、使用指南

### 我想查看总结 → **[ANALYSIS_SUMMARY.md](./ANALYSIS_SUMMARY.md)**
- ⏱️ 10-15 分钟阅读
- 📝 6,000+ 字
- 📊 关键发现、性能分析、技术亮点

---

## 📂 文档列表

| # | 文档名称 | 大小 | 字数 | 主要内容 |
|---|---------|------|------|---------|
| 1 | **CODE_ANALYSIS_MODEL_ARCHITECTURE.md** | 32 KB | 23,000+ | ⭐ 核心文档：完整架构与算法分析 |
| 2 | **ARCHITECTURE_DIAGRAMS.md** | 39 KB | 8,000+ | 🎨 可视化：流程图与架构图 |
| 3 | **QUICK_REFERENCE.md** | 14 KB | 6,000+ | 📖 参考：命令、参数、接口 |
| 4 | **CODE_ANALYSIS_README.md** | 11 KB | 4,000+ | 🗺️ 导航：文档使用指南 |
| 5 | **ANALYSIS_SUMMARY.md** | 11 KB | 6,000+ | 📊 总结：关键发现与洞察 |

**总计**: 107 KB | 47,000+ 字 | 100+ 代码示例 | 50+ 可视化图表

---

## 🎓 学习路径推荐

### 路径 A: 初学者快速入门 (2 小时)
```
1️⃣ QUICK_REFERENCE.md (前半部分) → 30min
    ├─ 模型选择
    ├─ 数据集配置
    └─ 常用命令

2️⃣ 运行第一个实验 → 30min
    python main.py --dataset cifar10tpds --model cnn --Tg 10

3️⃣ ARCHITECTURE_DIAGRAMS.md (前 4 章) → 45min
    ├─ 系统总体架构
    ├─ FedDWA 算法流程图
    └─ 模型架构层次图

4️⃣ CODE_ANALYSIS_README.md → 15min
    └─ 了解完整文档体系
```

### 路径 B: 研究者深度学习 (1 天)
```
上午 (4 小时):
1️⃣ CODE_ANALYSIS_MODEL_ARCHITECTURE.md (完整阅读)
    ├─ 系统总览
    ├─ 模型架构详解 (15+ 模型)
    ├─ FedDWA 算法架构
    └─ 数据流与训练流程

下午 (4 小时):
2️⃣ ARCHITECTURE_DIAGRAMS.md (完整阅读)
    └─ 对照图表理解算法细节

3️⃣ 对照源码深入研究
    ├─ servers/serverFedDWA.py
    ├─ clients/clientFedDWA.py
    └─ model/MLModel.py

4️⃣ 运行完整实验 + 分析结果
```

### 路径 C: 工程师快速集成 (半天)
```
1️⃣ QUICK_REFERENCE.md (完整阅读) → 30min
2️⃣ ARCHITECTURE_DIAGRAMS.md (数据流部分) → 30min
3️⃣ 运行标准实验 → 1 hour
4️⃣ 修改代码适配场景 → 2 hours
5️⃣ 调优与部署 → 1 hour
```

---

## 🔍 按主题查找

### 📋 模型相关

| 主题 | 文档 | 章节 |
|------|------|------|
| 模型列表与对比 | QUICK_REFERENCE.md | 模型选择 |
| CNN 架构详解 | CODE_ANALYSIS | 模型架构详解 → CNN系列 |
| ResNet 架构详解 | CODE_ANALYSIS | 模型架构详解 → ResNet系列 |
| MobileViT 详解 | CODE_ANALYSIS | 模型架构详解 → 现代轻量级 |
| FedCLIP 详解 | CODE_ANALYSIS | 模型架构详解 → 前沿模型 |
| 模型架构可视化 | ARCHITECTURE_DIAGRAMS | 模型架构层次图 |
| 自定义模型接口 | QUICK_REFERENCE | 接口参考 |

### 🤖 算法相关

| 主题 | 文档 | 章节 |
|------|------|------|
| FedDWA 原理 | CODE_ANALYSIS | 联邦学习算法架构 |
| FedDWA 流程图 | ARCHITECTURE_DIAGRAMS | FedDWA 算法流程图 |
| 权重矩阵计算 | ARCHITECTURE_DIAGRAMS | 权重矩阵与聚合机制 |
| FedVLS 详解 | CODE_ANALYSIS | 客户端增强实现 |
| FedDecorr 详解 | CODE_ANALYSIS | 客户端增强实现 |
| 算法参数配置 | QUICK_REFERENCE | FedDWA 专属参数 |

### 📊 数据相关

| 主题 | 文档 | 章节 |
|------|------|------|
| 数据集列表 | QUICK_REFERENCE | 数据集配置 |
| Non-IID 原理 | CODE_ANALYSIS | Non-IID 数据划分策略 |
| Non-IID 可视化 | ARCHITECTURE_DIAGRAMS | Non-IID 数据划分流程 |
| Non-IID 参数 | QUICK_REFERENCE | Non-IID 设置 |
| 数据流架构 | ARCHITECTURE_DIAGRAMS | 数据流架构 |

### 🛠️ 实践相关

| 主题 | 文档 | 章节 |
|------|------|------|
| 快速开始 | QUICK_REFERENCE | 常用命令 |
| 批量实验 | QUICK_REFERENCE | 批量实验 |
| 参数调优 | QUICK_REFERENCE | 训练参数 |
| 问题排查 | QUICK_REFERENCE | 常见问题排查 |
| 性能基准 | ANALYSIS_SUMMARY | 技术深度分析 |
| 完整示例 | ARCHITECTURE_DIAGRAMS | 端到端示例 |

---

## 💡 快速问答

### Q1: 我该从哪个文档开始？
**A**: 
- 如果是**第一次接触**联邦学习 → **QUICK_REFERENCE.md**
- 如果想**理解算法**原理 → **ARCHITECTURE_DIAGRAMS.md**
- 如果要**深入研究**或写论文 → **CODE_ANALYSIS_MODEL_ARCHITECTURE.md**

### Q2: 如何快速运行实验？
**A**: 参考 **QUICK_REFERENCE.md** 的「常用命令」章节，最小配置：
```bash
python main.py --dataset cifar10tpds --model cnn --Tg 10 --E 1
```

### Q3: 支持哪些模型？
**A**: 15+ 种模型，包括：
- **CNN**: CIFAR10Model, CIFAR100Model
- **ResNet**: ResNet8/18/56 (多种实现)
- **现代模型**: MobileViT, EfficientNet-B0
- **前沿**: FedCLIP (CLIP + Adapter)

详见 **QUICK_REFERENCE.md** → 模型选择

### Q4: Non-IID 数据怎么配置？
**A**: 三种类型：
- **Type 8**: `--non_iidtype 8` (病理性，极端异构)
- **Type 9**: `--non_iidtype 9 --alpha_dir 0.1` (Dirichlet，推荐)
- **Type 10**: `--non_iidtype 10` (实用型，中度异构)

详见 **QUICK_REFERENCE.md** → Non-IID 设置

### Q5: FedVLS 和 FedDecorr 是什么？
**A**: 
- **FedVLS**: 空缺类别知识蒸馏，防止遗忘未见过的类别
- **FedDecorr**: 特征去相关，提升特征多样性

详细原理见 **CODE_ANALYSIS_MODEL_ARCHITECTURE.md** → 客户端增强实现

### Q6: 如何添加自定义模型？
**A**: 
1. 参考 **QUICK_REFERENCE.md** → 模型接口
2. 实现 4 个方法: `get_head_val()`, `set_head_val()`, `get_body_val()`, `set_body_val()`
3. 在 `model/MLModel.py` 添加模型类
4. 在 `main.py` 添加选择分支

### Q7: 预期准确率是多少？
**A**: CIFAR-10 (Type 9, α=0.1) 参考：
- **CNN**: 60-65% (全局), 75-80% (客户端平均)
- **ResNet18**: 70-75% (全局), 85-90% (客户端平均)

详见 **ANALYSIS_SUMMARY.md** → 准确率性能分析

### Q8: GPU 内存不够怎么办？
**A**: 
```bash
# 减小 batch size
--B 16

# 使用更小的模型
--model cnn

# 减少客户端数量
--client_num 10
```

详见 **QUICK_REFERENCE.md** → 常见问题排查

---

## 📞 获取帮助

### 文档内查找
1. 使用 Ctrl+F 在浏览器中搜索关键词
2. 参考本索引文件的「按主题查找」表格
3. 查看 **CODE_ANALYSIS_README.md** 的导航地图

### 代码问题
1. 查看 **QUICK_REFERENCE.md** → 常见问题排查
2. 参考 **ARCHITECTURE_DIAGRAMS.md** 的流程图理解数据流
3. 对照 **CODE_ANALYSIS_MODEL_ARCHITECTURE.md** 的代码详解

### 算法原理
1. 阅读 **ARCHITECTURE_DIAGRAMS.md** 的算法流程图
2. 深入学习 **CODE_ANALYSIS_MODEL_ARCHITECTURE.md** 的算法章节
3. 参考原始论文（文档中有引用）

---

## 🎯 核心文档直达链接

### 1. [CODE_ANALYSIS_MODEL_ARCHITECTURE.md](./CODE_ANALYSIS_MODEL_ARCHITECTURE.md)
📘 **完整架构分析** | 23,000+ 字 | 60-90 分钟
- 系统总览
- 15+ 模型详解
- FedDWA 算法
- 增强技术
- 数据流分析

### 2. [ARCHITECTURE_DIAGRAMS.md](./ARCHITECTURE_DIAGRAMS.md)
🎨 **可视化图解** | 8,000+ 字 | 30-45 分钟
- 系统架构图
- 算法流程图
- 模型结构图
- 数据流图
- 完整示例

### 3. [QUICK_REFERENCE.md](./QUICK_REFERENCE.md)
📖 **快速参考** | 6,000+ 字 | 15-20 分钟
- 模型选择
- 命令示例
- 参数速查
- 接口文档
- 问题排查

### 4. [CODE_ANALYSIS_README.md](./CODE_ANALYSIS_README.md)
🗺️ **使用指南** | 4,000+ 字 | 10-15 分钟
- 文档导航
- 学习路径
- 使用场景
- 资源链接

### 5. [ANALYSIS_SUMMARY.md](./ANALYSIS_SUMMARY.md)
📊 **分析总结** | 6,000+ 字 | 10-15 分钟
- 关键发现
- 性能分析
- 技术亮点
- 后续展望

---

## 📈 文档统计

```
总字数: 47,000+
总文件大小: 107 KB
代码示例: 100+
可视化图表: 50+
模型分析: 15+
算法流程: 10+
创建时间: 2024年12月
维护状态: ✅ 活跃
```

---

## 🌟 推荐阅读顺序

### 🎯 最优路径 (适合大多数人)
```
START
  │
  ├─→ [1] CODE_ANALYSIS_README.md (10min)
  │        了解文档体系
  │
  ├─→ [2] QUICK_REFERENCE.md (20min)
  │        快速上手命令
  │
  ├─→ [3] 运行第一个实验 (30min)
  │        python main.py --dataset cifar10tpds --model cnn --Tg 10
  │
  ├─→ [4] ARCHITECTURE_DIAGRAMS.md (45min)
  │        理解系统架构
  │
  ├─→ [5] CODE_ANALYSIS_MODEL_ARCHITECTURE.md (90min)
  │        深入算法原理
  │
  └─→ [6] ANALYSIS_SUMMARY.md (15min)
           总结关键要点
END
```

---

## 🔗 相关资源

### 项目文件
- **源代码**: `/home/engine/project/`
- **实验日志**: `./logs_feddwa/`
- **数据集**: `./data/`

### 外部资源
- **PyTorch 文档**: https://pytorch.org/docs/
- **timm 模型库**: https://github.com/rwightman/pytorch-image-models
- **OpenAI CLIP**: https://github.com/openai/CLIP

---

<div align="center">

## ⭐ 开始探索 FedDWA ⭐

**选择一个文档，开始您的学习之旅！**

[![Complete Analysis](https://img.shields.io/badge/📘_Complete_Analysis-23k_words-blue.svg)](./CODE_ANALYSIS_MODEL_ARCHITECTURE.md)
[![Visual Diagrams](https://img.shields.io/badge/🎨_Visual_Diagrams-8k_words-green.svg)](./ARCHITECTURE_DIAGRAMS.md)
[![Quick Reference](https://img.shields.io/badge/📖_Quick_Reference-6k_words-orange.svg)](./QUICK_REFERENCE.md)

---

**创建日期**: 2024年12月  
**最后更新**: 2024年12月  
**版本**: v1.0  

</div>
