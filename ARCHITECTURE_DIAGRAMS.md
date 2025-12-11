# FedDWA 架构图解

本文档提供了 FedDWA 系统的可视化架构图，帮助快速理解系统各组件之间的关系。

---

## 1. 系统总体架构

```
┌─────────────────────────────────────────────────────────────────────────┐
│                              主程序入口 (main.py)                         │
│  ┌────────────────────────────────────────────────────────────────────┐ │
│  │  命令行参数解析 → 随机种子设置 → 日志初始化 → 模型实例化            │ │
│  └────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────┬───────────────────────────────────────────┘
                              │
                ┌─────────────┴──────────────┐
                │                            │
                ▼                            ▼
┌───────────────────────────┐    ┌───────────────────────────┐
│   模型库 (model/)         │    │   服务器层 (servers/)      │
│                           │    │                           │
│  ┌─────────────────────┐ │    │  ┌─────────────────────┐ │
│  │   MLModel.py        │ │    │  │   ServerBase        │ │
│  │   ┌──────────────┐  │ │    │  │   ┌──────────────┐  │ │
│  │   │ CNN Models   │  │ │    │  │   │ 数据集管理   │  │ │
│  │   │ ResNet系列   │  │ │◄───┼──┤   │ 客户端管理   │  │ │
│  │   │ MobileViT    │  │ │    │  │   │ 模型聚合     │  │ │
│  │   │ FedCLIP      │  │ │    │  │   │ 评估与日志   │  │ │
│  │   └──────────────┘  │ │    │  │   └──────────────┘  │ │
│  │                     │ │    │  │          │           │ │
│  │   myresnet.py       │ │    │  │   ServerFedDWA      │ │
│  │   ┌──────────────┐  │ │    │  │   ┌──────────────┐  │ │
│  │   │ ResNet8/20/56│  │ │    │  │   │ 权重矩阵计算 │  │ │
│  │   │ BasicBlock   │  │ │    │  │   │ 个性化聚合   │  │ │
│  │   └──────────────┘  │ │    │  │   │ FedDWA训练   │  │ │
│  └─────────────────────┘ │    │  │   └──────────────┘  │ │
└───────────────────────────┘    └───────────┬─────────────┘
                                             │
                              ┌──────────────┴──────────────┐
                              │                             │
                              ▼                             ▼
                ┌───────────────────────────┐   ┌───────────────────────────┐
                │   客户端层 (clients/)      │   │   工具层 (utils/)          │
                │                           │   │                           │
                │  ┌─────────────────────┐ │   │  ┌─────────────────────┐ │
                │  │   ClientBase        │ │   │  │   data_utils.py     │ │
                │  │   ┌──────────────┐  │ │   │  │   ┌──────────────┐  │ │
                │  │   │ 模型接收     │  │ │   │  │   │ noniid_type8 │  │ │
                │  │   │ 本地训练     │  │ │   │  │   │ noniid_type9 │  │ │
                │  │   │ 准确率测试   │  │ │   │  │   │ noniid_type10│  │ │
                │  │   └──────────────┘  │ │   │  │   └──────────────┘  │ │
                │  │          │           │ │   │  │                     │ │
                │  │   ClientFedDWA      │ │   │  │   dataset.py        │ │
                │  │   ┌──────────────┐  │ │   │  │   ┌──────────────┐  │ │
                │  │   │ 前瞻训练     │  │ │   │  │   │ CIFAR10/100  │  │ │
                │  │   │ FedVLS蒸馏   │  │ │   │  │   │ Tiny-ImageNet│  │ │
                │  │   │ FedDecorr    │  │ │   │  │   │ GPR Custom   │  │ │
                │  │   └──────────────┘  │ │   │  │   └──────────────┘  │ │
                │  └─────────────────────┘ │   │  │                     │ │
                └───────────────────────────┘   │  │   logger.py         │ │
                                                │  │   plot_utils.py     │ │
                                                │  └─────────────────────┘ │
                                                └───────────────────────────┘
```

---

## 2. FedDWA 算法流程图

```
全局轮次 t=1,2,...,T
┌────────────────────────────────────────────────────────────────┐
│                                                                │
│  ┌──────────────────┐                                         │
│  │  服务器 (Server) │                                         │
│  └────────┬─────────┘                                         │
│           │                                                    │
│  [1] 选择客户端                                                │
│      selected_clients = random.choice(N, int(N*C))            │
│           │                                                    │
│           ├─────────────────────────────────────┐             │
│           │                                     │             │
│           ▼                                     ▼             │
│  ┌─────────────────┐                  ┌─────────────────┐    │
│  │  客户端 1       │    ...           │  客户端 M       │    │
│  └────────┬────────┘                  └────────┬────────┘    │
│           │                                     │             │
│  [2] 接收个性化模型 W₁(t)                       │             │
│      receive_models(W₁(t))              receive_models(Wₘ(t))│
│           │                                     │             │
│  [3] 本地训练 (E epochs)                        │             │
│      for epoch in range(E):                     │             │
│          for batch in train_loader:             │             │
│              loss = CE_loss(model(x), y)        │             │
│              + α*FedVLS_loss                    │             │
│              + β*FedDecorr_loss                 │             │
│              backward() + step()                │             │
│           │                                     │             │
│           ├─ 保存 W₁_trained(t)                 │             │
│           │                                     │             │
│  [4] 前瞻训练 (next_round 步)                   │             │
│      副本 = copy(model)                         │             │
│      for _ in range(next_round):                │             │
│          train_one_step(副本)                   │             │
│           │                                     │             │
│           ├─ 保存 W₁_lookahead(t+1)             │             │
│           │                                     │             │
│           ├─────────────────────────────────────┤             │
│           │                                     │             │
│           ▼                                     ▼             │
│  ┌────────────────────────────────────────────────────┐      │
│  │         上传到服务器                                │      │
│  │  {W₁_trained, W₁_lookahead}  ...  {Wₘ_trained, Wₘ_lookahead}│
│  └────────────────────┬───────────────────────────────┘      │
│                       │                                       │
│                       ▼                                       │
│            ┌──────────────────────┐                          │
│            │   服务器聚合中心      │                          │
│            └──────────┬───────────┘                          │
│                       │                                       │
│  [5] 计算权重矩阵 (M×M)                                       │
│      α[i,j] = 1 / ||Wᵢ_lookahead - Wⱼ_trained||²            │
│      α = column_normalize(α)                                 │
│      α = top_k_sparsify(α, K=feddwa_topk)                   │
│      α = column_normalize(α)                                 │
│                       │                                       │
│                       ▼                                       │
│  [6] 个性化聚合                                               │
│      for i in range(M):                                      │
│          W_send[i](t+1) = Σⱼ α[j,i] * Wⱼ_trained(t)         │
│                       │                                       │
│      W_global(t+1) = FedAvg(W_trained)  # 用于全局评估      │
│                       │                                       │
│                       ▼                                       │
│  [7] 评估与日志                                               │
│      global_acc = evaluate(W_global, test_set)               │
│      client_accs = [evaluate(client.model, client.test_set)] │
│      save_to_json_csv()                                      │
│                       │                                       │
└───────────────────────┼───────────────────────────────────────┘
                        │
                        └─── 循环到下一轮 (t=t+1)
```

---

## 3. 模型架构层次图

### 3.1 CNN 系列架构

#### CIFAR10Model (标准CNN)
```
输入: (Batch, 3, 32, 32)
│
├─ Conv0: Conv2d(3→32, kernel=3, stride=1, padding=1)
│  └─ BatchNorm2d(32)
│  └─ ReLU()
│  └─ MaxPool2d(2×2)
│     输出: (Batch, 32, 16, 16)
│
├─ Conv1: Conv2d(32→64, kernel=3, stride=1, padding=1)
│  └─ BatchNorm2d(64)
│  └─ ReLU()
│  └─ MaxPool2d(2×2)
│     输出: (Batch, 64, 8, 8) → Flatten → (Batch, 2304)
│
├─ FC0: Linear(2304→512)
│  └─ ReLU()
│  └─ Dropout(p=0.5)
│     输出: (Batch, 512)
│
└─ Out (Head): Linear(512→num_classes)
   输出: (Batch, num_classes)

Body 参数: [Conv0, Conv1, BN0, BN1, FC0]
Head 参数: [Out]
```

### 3.2 ResNet 系列架构

#### ResNet BasicBlock
```
输入 x: (Batch, in_channels, H, W)
│
├─ Main Path:
│  ├─ Conv1: Conv2d(in→out, k=3, stride=s, pad=1)
│  │  └─ BatchNorm2d(out)
│  │  └─ ReLU()
│  ├─ Conv2: Conv2d(out→out, k=3, stride=1, pad=1)
│  │  └─ BatchNorm2d(out)
│  └─ 输出: main_out
│
├─ Shortcut Path:
│  └─ [如果 stride≠1 或 in_channels≠out_channels]
│     └─ Conv2d(in→out, k=1, stride=s) + BatchNorm2d(out)
│     输出: shortcut_out
│
└─ 合并: main_out + shortcut_out
   └─ ReLU()
   输出: (Batch, out_channels, H/s, W/s)
```

#### Resnetwithoutcon_ (ResNet8/20/56)
```
输入: (Batch, 3, 32, 32)
│
├─ [可选 with_con=True]
│  └─ Conv1: Conv2d(3→16, k=3, stride=1, pad=1)
│     └─ BatchNorm2d(16)
│     └─ ReLU()
│     └─ MaxPool2d(3×3, stride=2, pad=1)
│        输出: (Batch, 16, 16, 16)
│
├─ Layer1: n × BasicBlock(16→16, stride=1)
│  输出: (Batch, 16, 16, 16)
│
├─ Layer2: n × BasicBlock(16→32, stride=2)
│  输出: (Batch, 32, 8, 8)
│
├─ Layer3: n × BasicBlock(32→64, stride=2)
│  输出: (Batch, 64, 4, 4)
│
├─ AvgPool2d(kernel=output_size)
│  输出: (Batch, 64, 1, 1) → Flatten → (Batch, 64)
│
└─ Linear (Head): Linear(64→num_classes)
   输出: (Batch, num_classes)

Body 参数: [Conv1, BN1, Layer1, Layer2, Layer3]
Head 参数: [Linear]

配置示例:
  ResNet8:  [1, 1, 1] BasicBlocks → 3×2+2 = 8 layers
  ResNet20: [3, 3, 3] BasicBlocks → 3×6+2 = 20 layers
  ResNet56: [6, 6, 6] BasicBlocks → 3×18+2 = 56 layers
```

### 3.3 现代轻量级架构

#### MobileViT (timm 实现)
```
输入: (Batch, 3, 224, 224)
│
├─ Stem: Conv2d(3→16, k=3, stride=2)
│  └─ BatchNorm + Swish
│  输出: (Batch, 16, 112, 112)
│
├─ Stage 1: MV2Block(16→32, n=1)
│  输出: (Batch, 32, 56, 56)
│
├─ Stage 2: MV2Block(32→64, n=3) + MobileViTBlock
│  │  MobileViTBlock:
│  │  ├─ Local Representation (Conv)
│  │  ├─ Global Representation (Transformer)
│  │  │  ├─ Unfold → Transformer Encoder (L=2)
│  │  │  └─ Fold back
│  │  └─ Fusion (Conv)
│  输出: (Batch, 64, 28, 28)
│
├─ Stage 3: MV2Block + MobileViTBlock
│  输出: (Batch, 80, 14, 14)
│
├─ Stage 4: MV2Block + MobileViTBlock
│  输出: (Batch, 96, 7, 7)
│
├─ Stage 5: Conv2d(96→320, k=1)
│  输出: (Batch, 320, 7, 7)
│
├─ Global AvgPool
│  输出: (Batch, 320)
│
└─ Head: Linear(320→num_classes)
   输出: (Batch, num_classes)

Body 参数: [Stage 1-5 的所有卷积/Transformer层]
Head 参数: [最后的 Linear 层]

参数量: ~5.6M
FLOPs (224×224): ~1.8G
```

### 3.4 前沿模型：FedCLIP

#### FedCLIP 架构图
```
输入图像: (Batch, 3, 224, 224)
│
├─ [冻结] CLIP Visual Encoder (ViT-B/32)
│  ├─ Patch Embedding (16×16 patches)
│  ├─ Position Embedding
│  ├─ Transformer Encoder (12 layers, 768 hidden, 12 heads)
│  └─ [CLS] Token Projection
│     输出: image_features (Batch, 512)
│
├─ [可训练] Feature Attention Adapter
│  ├─ MaskedMLP(512→512)
│  │  └─ Linear.weight * learnable_mask
│  ├─ BatchNorm1d(512)
│  ├─ ReLU()
│  ├─ MaskedMLP(512→512)
│  └─ Softmax(dim=1)
│     输出: attention_weights (Batch, 512)
│
├─ Weighted Features
│  └─ image_features_adapted = attention_weights ⊙ image_features
│     └─ L2 Normalize
│        输出: (Batch, 512), ||v||₂=1
│
├─ [冻结] Text Features (预计算)
│  ├─ 类别提示词: ["a picture of a {class}"]
│  ├─ CLIP Text Encoder
│  │  ├─ Token Embedding
│  │  ├─ Transformer Encoder (12 layers)
│  │  └─ [EOS] Token Projection
│  └─ L2 Normalize
│     输出: text_features (num_classes, 512), ||v||₂=1
│
└─ Classification
   ├─ Cosine Similarity: sim = image_features_adapted @ text_features.T
   │  输出: (Batch, num_classes)
   ├─ Logit Scale (CLIP 可学习参数)
   │  └─ logits = exp(logit_scale) * sim
   └─ 输出: (Batch, num_classes)

冻结参数: ~150M (CLIP ViT + Text Encoder)
可训练参数: ~1M (Attention Adapter)
总参数: ~151M
```

#### MaskedMLP 详解
```python
# 标准 MLP
Linear(in, out): y = Wx + b

# MaskedMLP (可学习特征选择)
MaskedMLP(in, out): y = (M ⊙ W)x + b

其中:
  W: 固定权重 (out × in)
  M: 可学习掩码 (out × in), 初始化为全1
  ⊙: 逐元素乘法

训练过程:
  梯度会更新 M 的值，自动学习哪些特征重要
  M → 0 的连接会被抑制
  M → 大值 的连接会被增强

效果:
  相当于 Attention 机制在参数空间
  适合低资源场景 (参数量小，表达能力强)
```

---

## 4. 数据流架构

### 4.1 Non-IID 数据划分流程

#### Type 8: Pathological (病理性异构)
```
原始数据集 (N 个样本, C 个类别)
│
├─ [1] 按标签排序
│     samples = sort_by_label(dataset)
│     → 所有类别 0 的样本在前, 类别 1 的在后, ...
│
├─ [2] 切分为 2N 个 shard (N = 客户端数量)
│     shards = split(samples, 2*N)
│     → Shard 0: [0,0,0,...], Shard 1: [0,0,0,...]
│     → Shard N: [5,5,5,...], Shard N+1: [5,5,5,...]
│
└─ [3] 随机分配 (每个客户端 2 个 shard)
      assignment = random_permutation([0,1,...,2N-1]).reshape(N, 2)
      → Client 0: Shard 3 + Shard 7 → 可能是 [1, 3] 类
      → Client 1: Shard 0 + Shard 15 → 可能是 [0, 7] 类

结果: 每个客户端只有 1-2 个主要类别的数据
异构度: 极高 (接近病理性)
```

#### Type 9: Dirichlet (狄利克雷分布)
```
原始数据集 (N 个样本, C 个类别)
│
├─ [1] 对每个类别 k ∈ [0, C-1]:
│     │
│     ├─ 采样比例向量: p = Dirichlet(α, α, ..., α)  # N 个 α
│     │   α = 0.1: p ≈ [0.01, 0.89, 0.03, ...]  # 集中
│     │   α = 1.0: p ≈ [0.12, 0.08, 0.15, ...]  # 中等
│     │   α = 100: p ≈ [0.10, 0.10, 0.10, ...]  # 均匀
│     │
│     ├─ 获取类别 k 的所有样本: idx_k = where(labels == k)
│     │
│     └─ 按比例分配给 N 个客户端:
│           split_points = cumsum(p) * len(idx_k)
│           for i in range(N):
│               client_data[i] += idx_k[split_points[i-1]:split_points[i]]
│
└─ [2] 训练/测试划分
      for i in range(N):
          X_train, X_test = train_test_split(client_data[i], ratio=0.8)

结果: 类别分布不均, 但每个客户端可能有多个类别
异构度: 可调 (通过 α 控制)

数学性质:
  E[pᵢ] = 1/N  (期望均匀)
  Var[pᵢ] ∝ 1/α  (方差与 α 成反比)
```

#### Type 10: Practical (实用异构)
```
原始数据集 (N 个样本)
│
├─ [1] 随机打乱
│     shuffled = random_permutation(dataset)
│
├─ [2] 分为两部分
│     dominant = shuffled[:int(ratio*N)]  # 80%
│     random = shuffled[int(ratio*N):]    # 20%
│
├─ [3] Dominant 部分 (按类别排序并切分)
│     sorted_dominant = sort_by_label(dominant)
│     shards = split(sorted_dominant, num_types)
│     
│     → 如果 num_types=4, N_clients=3:
│        Shard 0 → Client 0
│        Shard 1 → Client 1
│        Shard 2 → Client 2
│        Shard 3 → Client 0 (轮询)
│
└─ [4] Random 部分 (均匀分配)
      random_splits = split(random, N_clients)
      for i in range(N_clients):
          client_data[i] = shards[i % num_types] + random_splits[i]

结果: 
  - 每个客户端有主导类别 (来自 dominant)
  - 同时有少量其他类别 (来自 random)
异构度: 中等 (实际场景中常见)

示例分布 (num_types=4, ratio=0.8):
  Client 0: [0,1](80%) + [2,3,4,5,6,7](20%)
  Client 1: [2,3](80%) + [0,1,4,5,6,7](20%)
  Client 2: [4,5](80%) + [0,1,2,3,6,7](20%)
```

### 4.2 训练数据流

```
[数据加载]
Dataset (CIFAR-10/100, Tiny-ImageNet, GPR)
  │
  ├─ Transforms Pipeline
  │  ├─ Resize(input_size)  # 32/224/256
  │  ├─ RandomCrop / RandomFlip (训练时)
  │  ├─ [GPR专用] Albumentations 增强
  │  │  ├─ HorizontalFlip, Rotate
  │  │  ├─ RandomBrightnessContrast
  │  │  └─ GaussNoise
  │  ├─ ToTensor()
  │  └─ Normalize(mean, std)
  │
  └─ 输出: (Batch, C, H, W), labels

[Non-IID 划分]
全局数据集 → noniid_function() → N 个客户端数据集
  │
  ├─ type8: 病理性 (每客户端 1-2 类)
  ├─ type9: Dirichlet (按 α 控制异构度)
  └─ type10: 实用型 (主导+随机)

[客户端数据加载器]
CustomDataset(client_data[i])
  │
  └─ DataLoader(batch_size=B, shuffle=True)
       │
       └─ 每个 epoch 遍历一次本地数据

[训练循环]
for epoch in range(E):
    for batch in train_loader:
        inputs, labels = batch[0].to(device), batch[1].to(device)
        │
        ├─ Forward: outputs = model(inputs)
        ├─ Loss: loss = CE_loss(outputs, labels)
        ├─ [可选] + FedVLS_loss (空缺类蒸馏)
        ├─ [可选] + FedDecorr_loss (特征去相关)
        ├─ Backward: loss.backward()
        └─ Step: optimizer.step()
```

---

## 5. 客户端训练增强机制

### 5.1 FedVLS (Vacant-Class Distillation)

```
┌─────────────────────────────────────────────────────────────┐
│                  FedVLS 工作流程                             │
└─────────────────────────────────────────────────────────────┘

[准备阶段]
本地数据集: {(x₁,y₁), (x₂,y₂), ..., (xₙ,yₙ)}
  │
  ├─ 统计存在的类别
  │    present_classes = unique(y)
  │    → 如: {0, 2, 5}
  │
  └─ 计算空缺类别
       vacant_classes = all_classes - present_classes
       → 如: {1, 3, 4, 6, 7, 8, 9}

[教师模型]
teacher = copy(model)  # 上一轮的模型
teacher.eval()
for param in teacher.parameters():
    param.requires_grad = False

[训练阶段] 每个 batch:
输入: x (Batch, C, H, W)
  │
  ├─ 学生模型: student_logits = model(x)  # (Batch, num_classes)
  │
  ├─ 教师模型: with torch.no_grad():
  │                teacher_logits = teacher(x)
  │
  ├─ 标准损失 (present classes)
  │    loss_CE = CrossEntropy(student_logits, labels)
  │
  ├─ 蒸馏损失 (vacant classes only)
  │    │
  │    ├─ 提取空缺类别的 logits
  │    │    student_vacant = student_logits[:, vacant_classes]
  │    │    teacher_vacant = teacher_logits[:, vacant_classes]
  │    │
  │    ├─ 计算概率分布
  │    │    student_probs = softmax(student_vacant)
  │    │    teacher_probs = softmax(teacher_vacant)
  │    │
  │    └─ KL 散度
  │         loss_distill = - Σ (teacher_probs * log(student_probs))
  │                        / batch_size
  │
  └─ 总损失
       loss = loss_CE + α * loss_distill
       
       α (fedvls_alpha) 通常取 0.5 ~ 2.0

[效果示意]
Client 有 {0, 2} 类的数据
  ┌────────────────┬─────────────┬─────────────┐
  │   类别        │   无 FedVLS │   有 FedVLS │
  ├────────────────┼─────────────┼─────────────┤
  │ 0 (present)   │    95.0%    │    95.2%    │
  │ 2 (present)   │    93.5%    │    93.8%    │
  │ 1 (vacant)    │    10.0%    │    75.3%    │ ← 显著提升
  │ 3 (vacant)    │    12.0%    │    72.1%    │ ← 显著提升
  │ ...           │    ...      │    ...      │
  ├────────────────┼─────────────┼─────────────┤
  │ 平均准确率     │    65.2%    │    78.4%    │ ← 整体提升
  └────────────────┴─────────────┴─────────────┘
```

### 5.2 FedDecorr (Feature Decorrelation)

```
┌─────────────────────────────────────────────────────────────┐
│                 FedDecorr 工作流程                           │
└─────────────────────────────────────────────────────────────┘

[特征提取]
输入: x (Batch, C, H, W)
  │
  ├─ 前向传播到倒数第二层
  │    features = model.forward_head(
  │                  model.forward_features(x), 
  │                  pre_logits=True
  │              )
  │    → features: (Batch, feature_dim)  如 (32, 320)
  │
  └─ [如果模型不支持 pre_logits, 跳过此损失]

[相关矩阵计算]
  ├─ 中心化
  │    features_centered = features - mean(features, dim=0)
  │
  ├─ 标准化
  │    std = sqrt(var(features, dim=0) + ε)
  │    features_norm = features_centered / std
  │    → 每个特征维度的均值=0, 方差=1
  │
  ├─ 计算相关矩阵
  │    corr_matrix = features_norm.T @ features_norm / Batch
  │    → corr_matrix: (feature_dim, feature_dim)
  │
  │    示例 (feature_dim=4):
  │    ┌                     ┐
  │    │  1.0  0.8  0.1  0.3 │  ← 对角线=1 (自相关)
  │    │  0.8  1.0  0.2  0.4 │  ← 非对角线=特征相关性
  │    │  0.1  0.2  1.0  0.9 │  ← 0.9 表示高度相关
  │    │  0.3  0.4  0.9  1.0 │
  │    └                     ┘
  │
  └─ 提取非对角元素
       off_diag = [0.8, 0.1, 0.3, 0.2, 0.4, 0.9]
       
       # 使用技巧: flatten 后按步长提取
       def off_diagonal(mat):
           n = mat.shape[0]
           return mat.flatten()[:-1].view(n-1, n+1)[:, 1:].flatten()

[去相关损失]
  loss_decorr = mean(off_diag²) / Batch
              = (0.8² + 0.1² + ... + 0.9²) / 6 / 32

  理想情况: 所有非对角元素 → 0
           (特征之间完全不相关)

[总损失]
  loss = loss_CE + β * loss_decorr
  
  β (feddecorr_beta) 通常取 0.01 ~ 0.5

[效果示意]
  训练前相关矩阵:
  ┌                     ┐
  │  1.0  0.9  0.8  0.7 │  ← 高度相关 (冗余)
  │  0.9  1.0  0.85 0.75│
  │  0.8  0.85 1.0  0.8 │
  │  0.7  0.75 0.8  1.0 │
  └                     ┘
  
  训练后相关矩阵:
  ┌                     ┐
  │  1.0  0.2  0.1  0.15│  ← 低相关 (多样性)
  │  0.2  1.0  0.12 0.08│
  │  0.1  0.12 1.0  0.2 │
  │  0.15 0.08 0.2  1.0 │
  └                     ┘
  
  → 特征更独立 → 表达能力更强 → 泛化性能提升
```

---

## 6. 权重矩阵与聚合机制

### 6.1 权重矩阵计算详解

```
┌─────────────────────────────────────────────────────────────┐
│            FedDWA 权重矩阵计算流程                           │
└─────────────────────────────────────────────────────────────┘

[输入]
参与客户端: M 个 (如 10 个)
每个客户端上传:
  - W_current[i]: 当前轮训练后的模型
  - W_lookahead[i]: 前瞻训练后的模型

[Step 1: 计算原始相似度矩阵]
创建 M×M 零矩阵: α_raw = zeros(M, M)

for col in range(M):  # 目标客户端 (要发送的模型)
    W_target = W_lookahead[col]
    
    for row in range(M):  # 候选客户端 (聚合来源)
        W_candidate = W_current[row]
        
        # 计算欧氏距离
        distance = 0
        for param_name in W_target.keys():
            distance += ||W_target[param_name] - W_candidate[param_name]||²
        
        # 相似度 = 距离的倒数平方
        α_raw[row, col] = 1 / distance

示例结果 (M=5):
     Client →  0      1      2      3      4
           ┌                                 ┐
     0     │ 100.0  0.5    0.2    0.8    0.3 │
     1     │ 0.4    120.0  0.3    0.6    0.4 │
     2     │ 0.1    0.2    95.0   0.2    0.1 │
     3     │ 0.7    0.4    0.3    110.0  0.5 │
     4     │ 0.2    0.3    0.1    0.4    105.0│
           └                                 ┘
           ↑ 对角线通常最大 (自己最相似)

[Step 2: 列归一化]
对每列归一化: α_norm[row, col] = α_raw[row, col] / sum(α_raw[:, col])

     Client →  0      1      2      3      4
           ┌                                 ┐
     0     │ 0.98  0.26   0.18   0.40   0.29│
     1     │ 0.004 0.63   0.27   0.30   0.38│
     2     │ 0.001 0.10   0.86   0.10   0.09│
     3     │ 0.007 0.21   0.27   0.55   0.48│
     4     │ 0.002 0.16   0.09   0.20   0.10│
           └                                 ┘
           ↑ 每列和 = 1.0

[Step 3: Top-K 稀疏化]
对每列, 只保留最大的 K 个元素 (K=feddwa_topk, 如 3)

for col in range(M):
    weights = α_norm[:, col]
    
    # 找到第 K 大的值的索引
    top_k_indices = argsort(weights)[-K:]
    
    # 其他位置置零
    mask = zeros(M)
    mask[top_k_indices] = 1
    weights = weights * mask

     Client →  0      1      2      3      4
           ┌                                 ┐
     0     │ 0.98  0.26   0.0    0.40   0.29│ ← 保留 Top-3
     1     │ 0.004 0.63   0.27   0.30   0.38│
     2     │ 0.0   0.0    0.86   0.0    0.0 │ ← 其他置零
     3     │ 0.007 0.21   0.27   0.55   0.48│
     4     │ 0.0   0.0    0.0    0.0    0.0 │
           └                                 ┘

[Step 4: 再次归一化]
α_final[row, col] = α_sparse[row, col] / sum(α_sparse[:, col])

     Client →  0      1      2      3      4
           ┌                                 ┐
     0     │ 0.99  0.24   0.0    0.32   0.25│
     1     │ 0.004 0.57   0.19   0.24   0.33│
     2     │ 0.0   0.0    0.61   0.0    0.0 │
     3     │ 0.007 0.19   0.19   0.44   0.42│
     4     │ 0.0   0.0    0.0    0.0    0.0 │
           └                                 ┘
           ↑ 每列和 = 1.0, 且最多 K 个非零元素

[输出]
α_final: M×M 稀疏左随机矩阵
  - 每列和 = 1.0 (概率分布)
  - 每列最多 K 个非零元素 (稀疏性)
  - 第 i 列 表示 Client i 的聚合权重

解读:
  α_final[:, 0] = [0.99, 0.004, 0.0, 0.007, 0.0]
  → Client 0 的模型 = 0.99*W_current[0] + 0.004*W_current[1] + 0.007*W_current[3]
  → 主要来自自己 (0.99), 少量来自邻居 (0.004+0.007)
```

### 6.2 个性化聚合流程

```
┌─────────────────────────────────────────────────────────────┐
│                 个性化模型聚合                               │
└─────────────────────────────────────────────────────────────┘

[输入]
- α_final: M×M 权重矩阵
- W_current[0...M-1]: 当前轮客户端模型
- W_lookahead[0...M-1]: 前瞻模型 (仅作为容器)

[聚合过程]
for i in range(M):
    # 第 i 个客户端的权重
    weights = α_final[:, i]  # [w₀, w₁, ..., wₘ₋₁]
    
    # 初始化为前瞻模型的结构
    W_send[i] = copy(W_lookahead[i])
    
    # 对每个参数
    for param_name in W_send[i].keys():
        # 加权求和
        W_send[i][param_name] = Σⱼ weights[j] * W_current[j][param_name]

[示例]
Client 0 的权重: [0.99, 0.004, 0.0, 0.007, 0.0]

W_send[0]['conv1.weight'] = 
    0.99  * W_current[0]['conv1.weight']    # 99% 来自自己
  + 0.004 * W_current[1]['conv1.weight']    # 0.4% 来自 Client 1
  + 0.007 * W_current[3]['conv1.weight']    # 0.7% 来自 Client 3

→ Client 0 下一轮使用的模型主要是自己的, 微调来自相似邻居

[全局模型] (用于评估)
W_global = FedAvg(W_current)
         = Σᵢ (n_i / N) * W_current[i]

其中 n_i = Client i 的数据量

[对比]
传统 FedAvg:
  所有客户端获得相同的全局模型
  W_send[i] = W_global (for all i)

FedDWA:
  每个客户端获得个性化模型
  W_send[i] ≠ W_send[j] (personalized)
  
  优势:
    - 适应本地数据分布
    - 保留个性化知识
    - 同时利用全局协作
```

---

## 7. 端到端示例

### 7.1 单轮训练完整示例

```
┌─────────────────────────────────────────────────────────────┐
│          FedDWA 单轮训练完整示例 (M=3 clients)               │
└─────────────────────────────────────────────────────────────┘

[初始状态]
Server: W_global(0) = random_init()
Client 0: local_data = {(x₁,0), (x₂,0), ...}  # 只有 class 0
Client 1: local_data = {(x₁,1), (x₂,2), ...}  # 只有 class 1,2
Client 2: local_data = {(x₁,2), (x₂,3), ...}  # 只有 class 2,3

────────────────────────────────────────────────────────────────

[Round t=1]

Step 1: Server 分发初始模型
  Client 0 ← W_global(0)
  Client 1 ← W_global(0)
  Client 2 ← W_global(0)

Step 2: Client 0 本地训练
  for epoch in range(5):  # E=5
      for batch in train_loader:
          x, y = batch  # y 全部是 0
          outputs = model(x)
          loss = CE_loss(outputs, y)
          
          # FedVLS: 空缺类别 {1,2,3,4,5,6,7,8,9}
          teacher_outputs = teacher_model(x)
          loss_distill = KL(teacher[:, 1:], student[:, 1:])
          loss += α * loss_distill
          
          loss.backward()
          optimizer.step()
  
  W_current[0] = model.state_dict()
  
  # 前瞻训练
  copy_model = copy(model)
  for _ in range(next_round):  # next_round=1
      train_one_step(copy_model)
  
  W_lookahead[0] = copy_model.state_dict()
  
  上传: {W_current[0], W_lookahead[0]}

Step 3: Client 1, 2 同样训练并上传

Step 4: Server 接收模型
  W_current = [W_current[0], W_current[1], W_current[2]]
  W_lookahead = [W_lookahead[0], W_lookahead[1], W_lookahead[2]]

Step 5: 计算权重矩阵
  α_raw:
       0      1      2
    ┌                  ┐
  0 │ 100.0  1.2   0.8 │
  1 │ 1.0    95.0  2.5 │
  2 │ 0.9    2.3   98.0│
    └                  ┘
  
  归一化 + Top-K(K=2) + 再归一化:
       0      1      2
    ┌                  ┐
  0 │ 0.99  0.0   0.0 │
  1 │ 0.01  0.97  0.28│
  2 │ 0.0   0.03  0.72│
    └                  ┘

Step 6: 个性化聚合
  W_send[0] = 0.99*W_current[0] + 0.01*W_current[1]
  W_send[1] = 0.97*W_current[1] + 0.03*W_current[2]
  W_send[2] = 0.28*W_current[1] + 0.72*W_current[2]

  W_global(1) = (n₀*W_current[0] + n₁*W_current[1] + n₂*W_current[2]) / (n₀+n₁+n₂)

Step 7: 评估
  Global Acc = evaluate(W_global(1), global_test_set) = 68.3%
  
  Client 0 Acc = evaluate(W_send[0], client_0_test_set) = 95.2%
  Client 1 Acc = evaluate(W_send[1], client_1_test_set) = 92.8%
  Client 2 Acc = evaluate(W_send[2], client_2_test_set) = 89.7%
  
  Mean Acc = (n₀*95.2 + n₁*92.8 + n₂*89.7) / (n₀+n₁+n₂) = 92.1%

Step 8: 日志记录
  logger.info(f"Round 1: global_acc=68.3%, mean_acc=92.1%")
  save_to_json({
      "round": 1,
      "global_acc": 0.683,
      "client_accs": [0.952, 0.928, 0.897],
      "mean_acc": 0.921
  })

────────────────────────────────────────────────────────────────

[Round t=2]

Step 1: Server 分发个性化模型
  Client 0 ← W_send[0]  # 主要是自己上一轮的模型
  Client 1 ← W_send[1]
  Client 2 ← W_send[2]

Step 2-8: 重复上述流程...

────────────────────────────────────────────────────────────────

[Round t=100] 结束
  save_results()
  plot_training_curves()
  save_confusion_matrices()
```

---

## 总结

本文档通过可视化图解的方式, 系统地展示了 FedDWA 联邦学习框架的各个层面:

1. **系统架构**: 模块化设计, 清晰的 Server-Client 分层
2. **算法流程**: FedDWA 动态权重聚合的完整过程
3. **模型架构**: 从简单 CNN 到前沿 FedCLIP 的详细结构
4. **数据处理**: 三种 Non-IID 划分策略的可视化流程
5. **增强技术**: FedVLS 和 FedDecorr 的工作原理
6. **聚合机制**: 权重矩阵计算和个性化聚合的详细步骤
7. **端到端示例**: 单轮训练的完整数据流

配合 `CODE_ANALYSIS_MODEL_ARCHITECTURE.md` 中的文字描述, 本文档提供了完整的视觉辅助, 帮助快速理解和复现 FedDWA 系统。

---

**创建日期**: 2024年12月  
**版本**: v1.0  
**适用代码**: FedDWA-main
