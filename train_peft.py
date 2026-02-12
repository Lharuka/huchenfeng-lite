"""
PEFT (LoRA) 训练脚本 for SFT
使用 transformers + peft 进行高效微调
只计算 assistant 部分的 loss
"""

import os
import json
import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from functools import partial


# ==================== 配置参数 ====================
# 模型路径
MODEL_PATH = "./Qwen2.5-1.5B-Instruct"

# 数据路径
DATA_PATH = "./output.jsonl"
OUTPUT_DIR = "./lora_output"

# LoRA 配置 (针对 1.5B 小模型优化)
LORA_R = 32               # 小模型增大 rank，提升拟合能力
LORA_ALPHA = 64           # alpha = 2 * r
LORA_DROPOUT = 0.05        # 数据量大，保持较小 dropout
TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]

# 训练参数 (针对 1.5B 模型 + 8万条数据优化)
BATCH_SIZE = 2                    # 减小 batch size 避免 OOM
GRADIENT_ACCUMULATION_STEPS = 8   # 有效 batch = 2*8 = 16
NUM_EPOCHS = 1                    # 数据量大(8万条)，1轮足够
LEARNING_RATE = 1e-4              # 小模型可以用更大学习率
MAX_SEQ_LENGTH = 1024
WARMUP_STEPS = 200                # 直接设置 warmup steps
SAVE_STEPS = 500                  # 更频繁保存 checkpoint
LOGGING_STEPS = 10
USE_4BIT = False


# ==================== 数据加载函数 ====================
def load_data(file_path):
    """加载 JSONL 格式的对话数据"""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line.strip())
            data.append(item)
    return data


def preprocess_function(examples, tokenizer):
    """
    预处理函数：计算 assistant 回复（content + <|im_end|>）的 loss
    system/user 部分以及前缀特殊 token 全部掩码
    """
    messages = examples["messages"]
    
    input_ids = []
    labels = []
    
    # 添加起始标记 (BOS)
    if tokenizer.bos_token_id is not None:
        input_ids.append(tokenizer.bos_token_id)
        labels.append(-100)
    
    for idx, msg in enumerate(messages):
        role = msg["role"]
        content = msg["content"]
        is_last = (idx == len(messages) - 1)
        
        if role == "system":
            prefix = "<|im_start|>system\n"
            suffix = "<|im_end|>\n"
        elif role == "user":
            prefix = "<|im_start|>user\n"
            suffix = "<|im_end|>\n"
        elif role == "assistant":
            prefix = "<|im_start|>assistant\n"
            # 最后一条 assistant 消息后不添加换行符，与 chat_template 保持一致
            suffix = "<|im_end|>" if is_last else "<|im_end|>\n"
        else:
            continue
        
        # 编码前缀（特殊标记，不计算 loss）
        prefix_tokens = tokenizer.encode(prefix, add_special_tokens=False)
        input_ids.extend(prefix_tokens)
        labels.extend([-100] * len(prefix_tokens))
        
        # 编码内容
        content_tokens = tokenizer.encode(content, add_special_tokens=False)
        input_ids.extend(content_tokens)
        
        # 只有 assistant 的 content 计算 loss
        if role == "assistant":
            labels.extend(content_tokens)
        else:
            labels.extend([-100] * len(content_tokens))
        
        # 编码后缀
        suffix_tokens = tokenizer.encode(suffix, add_special_tokens=False)
        input_ids.extend(suffix_tokens)
        
        # assistant 的 <|im_end|> 需要计算 loss（让模型学习何时停止生成）
        # system/user 的后缀全部掩码
        if role == "assistant":
            labels.extend(suffix_tokens)
        else:
            labels.extend([-100] * len(suffix_tokens))
    
    # 截断到最大长度
    if len(input_ids) > MAX_SEQ_LENGTH:
        input_ids = input_ids[:MAX_SEQ_LENGTH]
        labels = labels[:MAX_SEQ_LENGTH]
    
    # 创建 attention_mask
    attention_mask = [1] * len(input_ids)
    
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def prepare_dataset(raw_data, tokenizer):
    """准备数据集"""
    dataset = Dataset.from_list(raw_data)
    
    # 应用预处理
    dataset = dataset.map(
        lambda x: preprocess_function(x, tokenizer),
        batched=False,
        remove_columns=dataset.column_names,
        desc="Preprocessing dataset",
    )
    
    return dataset


def print_sample(dataset, tokenizer, raw_data, idx=0):
    """打印样本，检查掩码是否正确"""
    print("\n" + "="*80)
    print(f"样本 {idx} 检查")
    print("="*80)
    
    # 原始数据
    messages = raw_data[idx]["messages"]
    print("\n【原始对话】")
    for msg in messages:
        print(f"  [{msg['role']}]: {msg['content'][:100]}{'...' if len(msg['content']) > 100 else ''}")
    
    # 处理后的数据
    sample = dataset[idx]
    input_ids = sample["input_ids"]
    labels = sample["labels"]
    
    print(f"\n【Token 统计】")
    print(f"  总长度: {len(input_ids)}")
    print(f"  参与 loss 计算的 token 数: {sum(1 for l in labels if l != -100)}")
    print(f"  被掩码的 token 数: {sum(1 for l in labels if l == -100)}")
    
    # 解码整个序列
    full_text = tokenizer.decode(input_ids, skip_special_tokens=False)
    print(f"\n【完整文本】(将 <|im_end|> 替换为 <eot> 便于阅读)")
    print(full_text.replace("<|im_end|>", "<eot>")[:500])
    
    # 解码参与 loss 计算的部分（assistant 回复）
    assistant_tokens = [tid for tid, lab in zip(input_ids, labels) if lab != -100]
    if assistant_tokens:
        assistant_text = tokenizer.decode(assistant_tokens, skip_special_tokens=False)
        print(f"\n【参与 loss 的部分】(assistant 回复)")
        print(assistant_text.replace("<|im_end|>", "<eot>")[:500])
    
    # 检查所有 tokens
    print(f"\n【所有 token 详情】(共 {len(input_ids)} 个)")
    for i in range(len(input_ids)):
        token = tokenizer.decode([input_ids[i]], skip_special_tokens=False)
        label = labels[i]
        marker = "✓计算" if label != -100 else "✗掩码"
        # 对特殊 token 进行显示优化
        token_display = token.replace("\n", "\\n").replace("\t", "\\t")
        if len(token_display) > 30:
            token_display = token_display[:27] + "..."
        print(f"  {i:4d}: {token_display:30s} | label={label:10d} | {marker}")
    
    print("="*80 + "\n")


# ==================== 主训练函数 ====================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 加载 tokenizer
    print(f"Loading tokenizer from {MODEL_PATH}...")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        padding_side="right"
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 加载模型
    print(f"Loading model from {MODEL_PATH}...")
    
    load_kwargs = {
        "trust_remote_code": True,
        "dtype": torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    }
    
    if USE_4BIT and torch.cuda.is_available():
        print("Using 4-bit quantization (QLoRA)...")
        from transformers import BitsAndBytesConfig
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        load_kwargs["quantization_config"] = bnb_config
        load_kwargs["device_map"] = "auto"
    
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        **load_kwargs
    )
    
    if USE_4BIT and torch.cuda.is_available():
        model = prepare_model_for_kbit_training(model)
    
    # 启用梯度检查点以节省显存 (在 get_peft_model 之前)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    
    # 配置 LoRA
    print("Configuring LoRA...")
    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=TARGET_MODULES,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    # 准备数据集
    print(f"Loading dataset from {DATA_PATH}...")
    raw_data = load_data(DATA_PATH)
    dataset = prepare_dataset(raw_data, tokenizer)
    print(f"Dataset size: {len(dataset)}")
    
    # 打印样本检查掩码
    print_sample(dataset, tokenizer, raw_data, idx=0)
    
    # 全部数据用于训练（不划分验证集）
    train_dataset = dataset
    eval_dataset = None
    
    # 数据整理器 - 使用动态 padding 节省显存
    # 注意：max_length 在 padding=True 时被忽略，但我们已在预处理阶段截断
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,  # 动态 padding，只 pad 到 batch 内的最大长度
        label_pad_token_id=-100,
    )
    
    # 训练参数
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        learning_rate=LEARNING_RATE,
        warmup_steps=WARMUP_STEPS,
        logging_steps=LOGGING_STEPS,
        save_steps=SAVE_STEPS,
        eval_strategy="no",
        save_total_limit=3,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
        optim="adamw_torch",
        lr_scheduler_type="cosine",
        report_to="none",
        remove_unused_columns=False,
        # gradient_checkpointing 已在前面启用，避免重复设置
        # 注意：PEFT + gradient_checkpointing 需要在前面手动启用
        dataloader_num_workers=0,
    )
    
    # 使用标准 Trainer
    print("Starting training...")
    trainer = Trainer(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        args=training_args,
        data_collator=data_collator,
    )
    
    trainer.train()
    
    # 保存最终模型
    print(f"Saving model to {OUTPUT_DIR}/final...")
    trainer.save_model(os.path.join(OUTPUT_DIR, "final"))
    tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "final"))
    
    print("Training completed!")


if __name__ == "__main__":
    main()
