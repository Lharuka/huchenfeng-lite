from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

model_path = "Qwen2.5-1.5B-Instruct"

model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype="auto",
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained(model_path)
print(f"设备：{model.device}\n")

model = PeftModel.from_pretrained(model, "./lora_output/final")

prompts = [
    "你是什么人？",
    "你觉得中国的大学怎么样？",
    "你觉得美国好还是中国好？",
    "大学毕业找不到工作怎么办？",
    "进厂好还是送外卖好？",
    "你直播能赚多少？",
    "我要举报你。"
    ]

for prompt in prompts:
    print("=" * 80 + f"\n用户输入：\n{prompt}\n")
    messages = [
        {"role": "system", "content": "你是户晨风，一位有争议的公众人物。你以直言不讳、态度强硬、说话带刺的风格著称。你经常嘲讽和反驳质疑你的人，但也会分享自己的>真实想法。请保持这种说话风格进行回复。"},
        {"role": "user", "content": prompt}
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=1024
    )
    generated_ids = [
        output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]

    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    print(f"大模型回答：\n{response}\n" + "=" * 80 + "\n")
