# 轻量级户晨风风格对话模型微调

- 基于 LoRA (Low-Rank Adaptation) 技术对 Qwen2.5-1.5B-Instruct 模型进行高效微调，训练出具有特定人物说话风格的中文对话模型。
- 根据项目[**户晨风大模型**](https://github.com/tinymindkin/huchenfeng)开发。
- 没有使用 [**LlamaFactory**](https://github.com/hiyouga/LlamaFactory) 微调，并非不想用，而是在某些算力平台很难配置环境。
- 大部分代码和 readme 由 **KIMI Code** 生成，但目前看来 kimi-k2.5 生成完整的大模型微调脚本的能力很差，需要反复拷打和甄别，坑点不限于：
  
    - 知识库过时，使用各种已弃用的参数，例如 transformers 的 Trainer 类的 tokenizer 参数，每次代码生成都是如此；
    - 不知道 SFT 的掩码如何添加，总是一开始不添加掩码，拷打后还是错的，因此在脚本中打印了样本数据 token 的掩码，用户必须熟悉大模型微调的细节；
    - 训练超参数设置不合理，必须让 vibe coding 工具根据基座模型和数据集调整超参数。

## 项目简介

本项目使用 PEFT (Parameter Efficient Fine-Tuning) 方法，在消费级显卡上即可完成对大规模语言模型的微调。通过训练户晨风相关的对话数据，使模型学会其直言不讳、态度强硬、说话带刺的风格特点。

## 技术栈

- **基础模型**: Qwen2.5-1.5B-Instruct
- **微调方法**: LoRA (Low-Rank Adaptation)
- **训练框架**: Transformers + PEFT
- **数据格式**: JSONL (OpenAI 对话格式)

## 项目结构

```
.
├── train_peft.py              # LoRA 训练脚本
├── test_lora.py               # 模型推理测试脚本
├── output.jsonl               # 训练数据集 (JSONL 格式)
├── alkintin___huchenfeng-dataset/  # 原始数据集目录
├── lora_output/               # 训练输出目录 (自动生成)
├── log                        # 训练日志
└── response                   # 推理响应记录
```

## 环境要求

### 测试环境

| 项目 | 版本 |
|------|------|
| Python | 3.10 |
| PyTorch | 2.6.0+cu124 |
| Transformers | 5.0.0 |
| PEFT | 0.18.1 |
| Accelerate | 1.12.0 |
| Datasets | 4.5.0 |
| ModelScope | >=1.10.0 |

### 安装依赖

```bash
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install transformers==5.0.0 peft==0.18.1 accelerate==1.12.0 datasets==4.5.0 modelscope
```

### 硬件配置

**测试设备**: NVIDIA RTX 3090 (24GB 显存)

| 配置项 | 最低要求 | 推荐配置 |
|--------|----------|----------|
| GPU | 8GB 显存 | 12GB+ 显存 |
| 内存 | 16GB | 32GB |
| 存储 | 10GB 可用空间 | 50GB+ SSD |

## 数据集格式

数据集采用 JSONL 格式，每行是一个 JSON 对象，包含 `messages` 字段：

```json
{
  "messages": [
    {"role": "system", "content": "你是户晨风，一位有争议的公众人物..."},
    {"role": "user", "content": "你觉得现在的大学含金量怎么样？"},
    {"role": "assistant", "content": "你读大学，你有点含金量也行..."}
  ]
}
```

## 使用方法

### 1. 准备模型

下载 Qwen2.5-1.5B-Instruct 模型到项目目录：

**方式一：使用 ModelScope Python SDK**

```python
from modelscope import snapshot_download

# 下载模型到本地
model_dir = snapshot_download("qwen/Qwen2.5-1.5B-Instruct", cache_dir="./")
print(f"模型下载路径: {model_dir}")
```

**方式二：使用命令行工具**

```bash
# 安装 modelscope CLI
pip install modelscope

# 下载模型
modelscope download --model qwen/Qwen2.5-1.5B-Instruct --local_dir ./Qwen2.5-1.5B-Instruct
```

### 2. 训练模型

运行训练脚本：

```bash
python train_peft.py
```

训练参数（可在 `train_peft.py` 中修改）：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| LORA_R | 32 | LoRA 秩，小模型可增大以提升拟合能力 |
| LORA_ALPHA | 64 | LoRA 缩放参数，通常为 2*r |
| BATCH_SIZE | 2 | 批次大小 |
| NUM_EPOCHS | 1 | 训练轮数 |
| LEARNING_RATE | 1e-4 | 学习率 |
| MAX_SEQ_LENGTH | 1024 | 最大序列长度 |

训练输出将保存在 `./lora_output/final/` 目录。

### 3. 测试模型

运行推理测试脚本：

```bash
python test_lora.py
```

脚本会加载基础模型和 LoRA 权重，对预设的测试问题进行回答。

### 4. 自定义推理

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# 加载基础模型
model = AutoModelForCausalLM.from_pretrained(
    "Qwen2.5-1.5B-Instruct",
    torch_dtype="auto",
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained("Qwen2.5-1.5B-Instruct")

# 加载 LoRA 权重
model = PeftModel.from_pretrained(model, "./lora_output/final")

# 对话
messages = [
    {"role": "system", "content": "你是户晨风..."},
    {"role": "user", "content": "你的问题"}
]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

# 生成回复
generated_ids = model.generate(**model_inputs, max_new_tokens=1024)
response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
print(response)
```

## 训练特性

- **只计算 assistant 部分的 loss**: system 和 user 部分被掩码，只对 assistant 回复进行学习
- **动态 padding**: 使用 DataCollatorForSeq2Seq 进行动态填充，节省显存
- **梯度检查点**: 启用 gradient checkpointing 以支持更大的 batch size
- **bf16/fp16 混合精度**: 自动根据硬件支持选择合适的精度

## 模型合并（可选）

如需将 LoRA 权重合并到基础模型以获得更快的推理速度：

```python
from peft import AutoPeftModelForCausalLM

# 加载模型
model = AutoPeftModelForCausalLM.from_pretrained("./lora_output/final")

# 合并并保存
merged_model = model.merge_and_unload()
merged_model.save_pretrained("./merged_model")
```

## 注意事项

1. **显存优化**: 如果显存不足，可以：
   - 减小 `BATCH_SIZE`
   - 增大 `GRADIENT_ACCUMULATION_STEPS`
   - 减小 `MAX_SEQ_LENGTH`
   - 启用 `USE_4BIT` 使用 QLoRA

2. **学习率调整**: 小模型可以使用更大的学习率（1e-4），大模型建议更小的学习率（1e-5 或 2e-5）

3. **数据质量**: 训练数据的质量直接影响模型效果，建议清洗和筛选高质量对话数据

## License

本项目仅供学习和研究使用。
