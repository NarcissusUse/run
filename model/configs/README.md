# TIGER 配置文件说明

## 📁 配置文件结构

所有实验配置都放在 `configs/` 目录下，使用 YAML 格式。

### 基本使用

```bash
# 使用配置文件运行
python main.py --config configs/beauty_rkmeans.yaml

# 覆盖配置文件中的部分参数
python main.py --config configs/beauty_rkmeans.yaml --beam_size 50 --device cuda:0

# 只做评估（不训练）
python main.py --config configs/beauty_rkmeans_beam50.yaml
```

## 📋 配置文件模板

### 完整配置示例

```yaml
# 实验基本信息
experiment:
  name: "experiment_name"      # 实验名称
  seed: 2025                    # 随机种子
  device: "cuda:0"              # GPU设备

# 数据配置
data:
  dataset_path: "../data/Beauty"           # 数据集目录
  train_file: "train_3.parquet"            # 训练文件名
  valid_file: "valid_3.parquet"            # 验证文件名
  test_file: "test_3.parquet"              # 测试文件名
  code_path: "../data/Beauty/Beauty_rkmeans.npy"  # 编码文件
  max_len: 20                              # 历史序列最大长度
  target_len: 3                            # 预测未来多少个物品

# 模型配置
model:
  num_layers: 4                # Encoder层数
  num_decoder_layers: 4        # Decoder层数
  d_model: 128                 # 模型维度
  d_ff: 1024                   # FFN维度
  num_heads: 6                 # 注意力头数
  d_kv: 64                     # Key/Value维度
  dropout_rate: 0.1            # Dropout率
  vocab_size: 1025             # 词表大小
  pad_token_id: 0              # Padding token ID
  eos_token_id: 0              # EOS token ID
  feed_forward_proj: "relu"    # FFN激活函数

# 训练配置
training:
  num_epochs: 500              # 训练轮数
  batch_size: 256              # 训练batch size
  lr: 0.0001                   # 学习率
  early_stop: 20               # 早停patience
  test_interval: 3             # 每N次验证测试一次
  warm_up_epochs: 50           # 前N个epoch只训练不评估（加速训练）

# 推理配置
inference:
  infer_size: 128              # 推理batch size
  beam_size: 20                # Beam search大小
  topk_list: [5, 10, 20]       # 评估的Top-K
  use_filter: true             # 是否过滤无法映射的语义ID序列

# 输出配置
output:
  log_path: "./logs/experiment.log"        # 日志文件路径
  save_path: "./ckpt/experiment.pth"       # 模型保存路径
```

## 🎯 现有配置文件说明

### beauty_rkmeans.yaml
- 数据集: Beauty
- 编码: RKMeans (256-256-256)
- Target length: 3
- 用途: 标准训练

### beauty_rkmeans_beam50.yaml
- 基于 beauty_rkmeans.yaml
- Beam size: 50 (更大)
- Infer size: 64 (更小，因为beam更大)
- Top-K: [5, 10, 20, 50]
- Mode: evaluation (只评估)
- 用途: 测试大beam size的效果

### ml1m_rkmeans.yaml
- 数据集: ML-1M
- Target length: 5 (预测更长序列)
- 用途: 标准训练

## 💡 使用技巧

### 1. 创建新实验

复制现有配置文件并修改：

```bash
cp configs/beauty_rkmeans.yaml configs/my_experiment.yaml
# 编辑 my_experiment.yaml
python main.py --config configs/my_experiment.yaml
```

### 2. 快速调参

不需要修改yaml文件，直接在命令行覆盖：

```bash
# 测试不同的beam size
python main.py --config configs/beauty_rkmeans.yaml --beam_size 30
python main.py --config configs/beauty_rkmeans.yaml --beam_size 40
python main.py --config configs/beauty_rkmeans.yaml --beam_size 50

# 测试不同的学习率
python main.py --config configs/beauty_rkmeans.yaml --lr 0.0005

# 使用不同GPU
python main.py --config configs/beauty_rkmeans.yaml --device cuda:1
```

### 3. 只做评估

```bash
# 方法1: 使用mode参数
python main.py --config configs/beauty_rkmeans.yaml --mode evaluation

# 方法2: 创建专门的评估配置文件（推荐）
# 在yaml中设置: mode: "evaluation"
```

### 4. 管理多个数据集

为每个数据集创建独立的配置文件：

```
configs/
  ├── beauty_rkmeans.yaml
  ├── beauty_pq.yaml
  ├── ml1m_rkmeans.yaml
  ├── ml1m_pq.yaml
  └── sports_rkmeans.yaml
```

### 5. 实验版本管理

在实验名称中包含关键参数：

```yaml
experiment:
  name: "beauty_rkmeans_beam50_lr1e3"
```

这样日志和模型文件会自动以实验名称命名。

## 📊 参数说明

### Target Length (target_len)

- `target_len=3`: 预测未来3个物品，文件名 `train_3.parquet`
- `target_len=5`: 预测未来5个物品，文件名 `train_5.parquet`

确保yaml中的 `target_len` 和文件名后缀一致！

### Use Filter (use_filter)

**新增参数** - 是否过滤无法映射回原始物品ID的语义ID序列

- `use_filter: true` (推荐，默认值)
  - 过滤掉不在 `code_to_item` 映射表中的生成序列
  - 只计算有效推荐的指标
  - 更准确地反映实际应用效果
  
- `use_filter: false`
  - 不过滤，计算所有生成序列
  - 用于对比分析或调试

**使用场景**:
```bash
# 标准评估（推荐）
python main.py --config configs/beauty_rkmeans.yaml

# 关闭过滤（对比测试）
python main.py --config configs/beauty_rkmeans.yaml --use_filter false

# 在yaml中配置
inference:
  use_filter: true  # 或 false
```

### Beam Size vs Batch Size

- Beam size越大，推理越慢，内存占用越大
- 建议关系: `infer_size * beam_size <= 2000`

示例：
- beam_size=20, infer_size=128 ✓
- beam_size=50, infer_size=64 ✓
- beam_size=100, infer_size=32 ✓

## 🔧 故障排查

### CUDA Out of Memory

降低：
- `batch_size` (训练)
- `infer_size` (推理)
- `beam_size` (推理)

### 找不到文件

检查：
1. `dataset_path` 是否正确
2. `train_file`/`valid_file`/`test_file` 是否存在
3. `code_path` 是否正确

### 配置冲突

命令行参数优先级 > YAML配置

如果不确定，查看日志开头的 "Configuration:" 部分。

