# FedDWA 快速参考手册

## 目录
- [模型选择](#模型选择)
- [数据集配置](#数据集配置)
- [Non-IID 设置](#non-iid-设置)
- [训练参数](#训练参数)
- [常用命令](#常用命令)
- [文件结构](#文件结构)
- [接口参考](#接口参考)

---

## 模型选择

### 可用模型

| 模型名称 | --model 参数 | 参数量 | 适用场景 | 推荐输入尺寸 |
|---------|-------------|--------|---------|------------|
| **基础CNN** | `cnn` | 0.3M | 快速实验/基线 | 32×32 |
| **ResNet8** | `Resnet8` | 0.1M | 轻量级实验 | 32×32 |
| **ResNet18 (自定义)** | `Resnet18` | 11.2M | 标准基准 | 224×224 |
| **ResNet18 (timm)** | `resnet18_timm` | 11.2M | 标准化实现 | 224×224 |
| **MobileViT-S** | `mobilevit_s` | 5.6M | 移动端/边缘设备 | 224×224 |
| **EfficientNet-B0** | `efficientnet_b0` | 5.3M | 高效训练 | 224×224 |
| **FedCLIP** | `fedclip` | 151M (1M可训练) | 零样本迁移/低资源 | 224×224 |

### 模型选择建议

```bash
# 快速调试 (< 1分钟/轮)
--model cnn --dataset cifar10tpds

# 标准实验 (3-5分钟/轮)
--model Resnet18 --dataset cifar10tpds

# 轻量级模型 (2-3分钟/轮)
--model mobilevit_s --dataset gpr_custom

# 前沿探索 (10-15分钟/轮, 需要 GPU)
--model fedclip --dataset cifar10tpds

# 大规模实验
--model resnet18_timm --dataset tiny_ImageNet
```

---

## 数据集配置

### 支持的数据集

| 数据集名称 | --dataset 参数 | 尺寸 | 类别数 | 说明 |
|-----------|---------------|------|--------|------|
| **CIFAR-10** | `cifar10tpds` | 32×32×3 | 10 | 飞机、汽车等常见物体 |
| **CIFAR-100** | `cifar100tpds` | 32×32×3 | 100 | 细粒度分类 |
| **CINIC-10** | `cinic-10` | 32×32×3 | 10 | CIFAR-10 + ImageNet混合 |
| **Tiny-ImageNet** | `tiny_ImageNet` | 64×64×3 | 200 | ImageNet子集 |
| **GPR Custom** | `gpr_custom` | 可变 | 8 | 自定义数据集（探地雷达） |

### 数据集路径配置

```bash
# 默认路径: ./data
--data_dir ./data

# 自定义路径
--data_dir /path/to/your/datasets

# GPR Custom 数据集结构
data/
└── gpr_custom/
    ├── train/
    │   ├── class_0/
    │   ├── class_1/
    │   └── ...
    └── test/
        ├── class_0/
        └── ...
```

### 数据采样

```bash
# 使用全部数据
--sample_rate 1.0

# 使用 10% 数据 (快速实验)
--sample_rate 0.1

# 使用 50% 数据
--sample_rate 0.5
```

---

## Non-IID 设置

### Type 8: Pathological (病理性异构)

**原理**: 每个客户端只有 1-2 个类别的数据

```bash
--non_iidtype 8 \
--client_num 20
```

**场景**: 极端 Non-IID，模拟医疗场景（每家医院只有特定疾病）

**数据分布示例**:
```
Client 0: [0, 1] (2 classes)
Client 1: [2, 7] (2 classes)
Client 2: [3, 5] (2 classes)
```

---

### Type 9: Dirichlet (狄利克雷分布)

**原理**: 按 Dirichlet 分布控制类别比例

```bash
--non_iidtype 9 \
--alpha_dir 0.1 \    # 越小越不均匀
--client_num 20
```

**α 值选择指南**:
| α 值 | 异构度 | 场景描述 |
|------|--------|---------|
| 0.01 | 极高 | 每个客户端主导 1-2 个类别 |
| 0.1  | 高 | 类别分布严重不均 (推荐) |
| 0.5  | 中 | 有主导类别，但也有其他类别 |
| 1.0  | 低 | 接近均匀分布 |
| 100  | 极低 | 近似 IID |

**示例**:
```bash
# 高度异构 (研究常用)
--non_iidtype 9 --alpha_dir 0.1

# 中度异构
--non_iidtype 9 --alpha_dir 0.5

# 接近 IID (对比实验)
--non_iidtype 9 --alpha_dir 100
```

---

### Type 10: Practical (实用异构)

**原理**: 80% 主导类别 + 20% 随机类别

```bash
--non_iidtype 10 \
--num_types_noniid10 4 \   # 主导类别的种类数
--ratio_noniid10 0.8 \     # 主导数据比例
--client_num 20
```

**配置建议**:
| num_types | ratio | 场景描述 |
|-----------|-------|---------|
| 2 | 0.9 | 每个客户端几乎只有特定类别 |
| 4 | 0.8 | 默认配置，实用场景 |
| 6 | 0.7 | 类别更分散 |

**数据分布示例** (num_types=4, ratio=0.8):
```
Client 0: [0,1](80%) + [2,3,4,5,6,7](20%)
Client 1: [2,3](80%) + [0,1,4,5,6,7](20%)
Client 2: [4,5](80%) + [0,1,2,3,6,7](20%)
```

---

## 训练参数

### 基础参数

```bash
# 全局通信轮数
--Tg 100              # 总轮数，常用: 50-200

# 客户端本地训练 epoch
--E 5                 # 常用: 1-10

# Batch size
--B 20                # 常用: 10-64

# 学习率
--lr 0.01             # CNN: 0.01-0.1, ResNet: 0.001-0.01, FedCLIP: 0.0001-0.001

# 客户端总数
--client_num 20       # 常用: 10-100

# 每轮参与比例
--client_frac 0.5     # 每轮随机选择 50% 客户端
```

### FedDWA 专属参数

```bash
# Top-K 稀疏化
--feddwa_topk 5       # 每个客户端聚合时只考虑最相似的 K 个邻居
                      # 常用: 3-10

# 前瞻训练步数
--next_round 1        # 前瞻训练的轮数，常用: 1-2
```

### 增强功能参数

```bash
# FedVLS (空缺类蒸馏)
--use_fedvls          # 启用
--fedvls_alpha 1.0    # 蒸馏损失权重，常用: 0.5-2.0

# FedDecorr (特征去相关)
--use_feddecorr       # 启用
--feddecorr_beta 0.1  # 去相关损失权重，常用: 0.01-0.5
```

### GPU 设置

```bash
# 单 GPU
--device gpu --gpu 0

# 多 GPU (实验性)
--device gpu --gpu 0 1 2

# CPU (调试用)
--device cpu
```

### 随机种子

```bash
--seed 12345          # 保证可重复性
```

---

## 常用命令

### 基础实验

```bash
# 最小化配置 (快速测试)
python main.py \
  --dataset cifar10tpds \
  --model cnn \
  --non_iidtype 8 \
  --client_num 10 \
  --Tg 10 \
  --E 1 \
  --B 20 \
  --lr 0.01

# 标准配置
python main.py \
  --dataset cifar10tpds \
  --model Resnet18 \
  --non_iidtype 9 \
  --alpha_dir 0.1 \
  --client_num 20 \
  --client_frac 0.5 \
  --Tg 100 \
  --E 5 \
  --B 20 \
  --lr 0.01 \
  --feddwa_topk 5 \
  --seed 12345

# 完整配置 (含增强功能)
python main.py \
  --dataset gpr_custom \
  --model mobilevit_s \
  --non_iidtype 10 \
  --num_types_noniid10 4 \
  --ratio_noniid10 0.8 \
  --client_num 20 \
  --Tg 50 \
  --E 5 \
  --B 32 \
  --lr 0.001 \
  --feddwa_topk 5 \
  --use_fedvls \
  --fedvls_alpha 1.0 \
  --use_feddecorr \
  --feddecorr_beta 0.1 \
  --device gpu \
  --gpu 0 \
  --seed 12345
```

### 批量实验

```bash
# 对比不同 Non-IID 类型
for noniid in 8 9 10; do
  python main.py \
    --dataset cifar10tpds \
    --model cnn \
    --non_iidtype $noniid \
    --Tg 50 \
    --seed 12345
done

# 对比不同模型
for model in cnn Resnet18 mobilevit_s; do
  python main.py \
    --dataset cifar10tpds \
    --model $model \
    --non_iidtype 9 \
    --alpha_dir 0.1 \
    --Tg 100 \
    --seed 12345
done

# 对比不同 α 值 (Dirichlet)
for alpha in 0.01 0.1 0.5 1.0; do
  python main.py \
    --dataset cifar10tpds \
    --model Resnet18 \
    --non_iidtype 9 \
    --alpha_dir $alpha \
    --Tg 100 \
    --seed 12345
done
```

### FedCLIP 实验

```bash
# 基础 FedCLIP
python main.py \
  --dataset cifar10tpds \
  --model fedclip \
  --non_iidtype 9 \
  --alpha_dir 0.5 \
  --client_num 10 \
  --Tg 30 \
  --E 3 \
  --B 32 \
  --lr 0.001 \
  --feddwa_topk 3 \
  --device gpu \
  --gpu 0

# 注意事项:
# 1. FedCLIP 需要安装 OpenAI CLIP: pip install git+https://github.com/openai/CLIP.git
# 2. 学习率通常更小 (0.0001-0.001)
# 3. 需要 GPU 且显存 >= 8GB
```

---

## 文件结构

### 输入文件

```
项目根目录/
├── main.py                    # 主程序
├── requirements.txt           # 依赖列表
├── script.sh                  # 批量实验脚本
├── data/                      # 数据集目录
│   ├── cifar-10-batches-py/
│   ├── cifar-100-python/
│   └── gpr_custom/
└── [项目代码...]
```

### 输出文件

```
logs_feddwa/
├── {实验配置}_model_structure.json         # 模型结构
├── {实验配置}.json                         # 训练日志 (完整)
├── {实验配置}_results.csv                  # 结果 (表格)
├── confusion_matrix_global.png             # 全局混淆矩阵
└── client_confusion_matrices/              # 客户端混淆矩阵
    ├── confusion_matrix_client_0.png
    ├── confusion_matrix_client_1.png
    └── ...
```

### 日志文件命名规则

```
格式: {dataset}_{alg}_model={model}_C={frac}_osa={topk}_next={next}_ratio={ratio}_Tg={Tg}_N={N}_lr={lr}_E={E}_noniid={type}_alpha={alpha}_{seed}

示例:
cifar10tpds_feddwa_model=Resnet18_C=0.5_osa=5_next=1_ratio=0.8_Tg=100_N=20_lr=0.01_E=5_noniid=9_alpha=0.1_12345.json
```

---

## 接口参考

### 模型接口 (自定义模型必须实现)

```python
class YourModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        # 定义层
        self.conv_layers = ...
        self.fc_layer = ...
        
        # 必须定义 head 和 body
        self.head = [self.fc_layer]
        self.body = [self.conv_layers]
    
    def forward(self, x):
        # 前向传播
        return output
    
    # 必须实现以下接口
    def get_head_val(self) -> List[torch.Tensor]:
        vals = []
        with torch.no_grad():
            for layer in self.head:
                vals.append(copy.deepcopy(layer.weight))
                vals.append(copy.deepcopy(layer.bias))
        return vals
    
    def set_head_val(self, vals: List[torch.Tensor]):
        i = 0
        with torch.no_grad():
            for layer in self.head:
                layer.weight.copy_(vals[i])
                layer.bias.copy_(vals[i+1])
                i += 2
    
    def get_body_val(self) -> List[torch.Tensor]:
        # 同上，针对 body
        pass
    
    def set_body_val(self, vals: List[torch.Tensor]):
        # 同上，针对 body
        pass
```

### 客户端接口

```python
from clients.clientBase import ClientBase

class YourClient(ClientBase):
    def __init__(self, args, id, modelObj, train_set, test_set):
        super().__init__(args, id, modelObj, train_set, test_set)
        # 自定义初始化
    
    def train(self) -> float:
        """
        本地训练
        Returns:
            loss: 平均损失
        """
        # 实现训练逻辑
        pass
    
    def test_accuracy(self) -> float:
        """
        测试准确率
        Returns:
            acc: 准确率 [0, 1]
        """
        # 实现测试逻辑
        pass
```

### 服务器接口

```python
from servers.serverBase import ServerBase

class YourServer(ServerBase):
    def __init__(self, args, modelObj, run_times, logger):
        super().__init__(args, modelObj, run_times, logger)
        # 自定义初始化
    
    def aggregated(self):
        """聚合客户端模型"""
        # 实现聚合逻辑
        pass
    
    def train(self):
        """完整训练流程"""
        for round in range(self.global_rounds):
            # 1. 选择客户端
            # 2. 发送模型
            # 3. 客户端训练
            # 4. 接收模型
            # 5. 聚合
            # 6. 评估与日志
            pass
```

---

## 常见问题排查

### GPU 内存不足

```bash
# 减小 batch size
--B 16  # 或更小

# 使用更小的模型
--model cnn  # 而不是 Resnet18

# 减少客户端数量
--client_num 10
```

### 训练速度慢

```bash
# 减少全局轮数
--Tg 50

# 减少本地 epoch
--E 1

# 增大 batch size (如果 GPU 允许)
--B 64

# 使用更少客户端
--client_num 10

# 减小数据量
--sample_rate 0.1
```

### 准确率低

```bash
# 增大学习率
--lr 0.1  # 对于 CNN

# 增加本地训练 epoch
--E 10

# 增加全局轮数
--Tg 200

# 使用更强的模型
--model Resnet18

# 启用增强功能
--use_fedvls --use_feddecorr

# 减小 Non-IID 程度
--alpha_dir 0.5  # 对于 type 9
```

### CLIP 安装失败

```bash
# 方法 1: 直接从 GitHub 安装
pip install git+https://github.com/openai/CLIP.git

# 方法 2: 如果网络问题，先克隆再安装
git clone https://github.com/openai/CLIP.git
cd CLIP
pip install .

# 方法 3: 使用镜像
pip install git+https://ghproxy.com/https://github.com/openai/CLIP.git
```

### 数据集下载失败

```bash
# CIFAR-10/100 会自动下载，如果失败:
# 1. 手动下载: https://www.cs.toronto.edu/~kriz/cifar.html
# 2. 解压到 ./data/ 目录

# Tiny-ImageNet:
# 1. 下载: http://cs231n.stanford.edu/tiny-imagenet-200.zip
# 2. 解压到 ./data/tiny-imagenet-200/
```

---

## 性能基准

### 硬件配置参考

| 配置 | 模型 | 客户端数 | Batch Size | 单轮时间 | 推荐场景 |
|------|------|---------|-----------|---------|---------|
| CPU (8核) | CNN | 10 | 20 | ~2min | 调试 |
| GTX 1660 (6GB) | ResNet18 | 20 | 32 | ~5min | 标准实验 |
| RTX 3090 (24GB) | MobileViT | 50 | 64 | ~8min | 大规模实验 |
| A100 (40GB) | FedCLIP | 20 | 32 | ~15min | 前沿研究 |

### 预期准确率 (CIFAR-10, Type 9, α=0.1)

| 模型 | 全局准确率 | 客户端平均准确率 | 训练轮数 |
|------|-----------|---------------|---------|
| CNN | 60-65% | 75-80% | 100 |
| ResNet18 | 70-75% | 85-90% | 100 |
| MobileViT-S | 72-77% | 87-92% | 100 |

---

## 引用与参考

如果使用本代码库，请引用:

```bibtex
@inproceedings{feddwa,
  title={FedDWA: Personalized Federated Learning with Dynamic Weight Aggregation},
  author={Your Authors},
  booktitle={Conference},
  year={2024}
}
```

相关论文:
- **FedAvg**: McMahan et al., "Communication-Efficient Learning of Deep Networks from Decentralized Data", AISTATS 2017
- **FedProx**: Li et al., "Federated Optimization in Heterogeneous Networks", MLSys 2020
- **FedVLS**: Wang et al., "FedVLS: Federated Averaging with Vacant-class Distillation", 2023
- **FedDecorr**: Shi et al., "FedDecorr: Improving Federated Learning via Feature Decorrelation", 2023
- **CLIP**: Radford et al., "Learning Transferable Visual Models From Natural Language Supervision", ICML 2021

---

**最后更新**: 2024年12月  
**版本**: v1.0  
**维护者**: FedDWA Team

