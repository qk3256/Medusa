import torch
import time
from medusa.model.medusa_model import MedusaModel

# 1. 加载模型和分词器 (不变)
model_path = "FasterDecoding/medusa-vicuna-7b-v1.3"
print(f"Loading Medusa model: {model_path}...")
model = MedusaModel.from_pretrained(
    model_path,
    torch_dtype=torch.float16,
    device_map="auto"
)
tokenizer = model.get_tokenizer()
print("Medusa model loaded.")

# 2. 准备 Prompt (不变)
prompt = "Explain the theory of relativity as if you were explaining it to a five-year-old. Start by saying, 'Imagine you have a super fast spaceship...'"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
input_len = inputs.input_ids.shape[1]
max_new_tokens = 256
print(f"\nUsing prompt: '{prompt}'")

# 3. 运行 Medusa 生成并计时 (关键修改)
print("\nRunning Medusa generation...")
start_time = time.time()

# 我们先完整地运行生成器，只保留最后的结果
final_output_text = ""
for output in model.medusa_generate(input_ids=inputs.input_ids, max_steps=max_new_tokens):
    # 这个循环会流式地进行，我们只需要在循环结束后，使用最终的输出
    final_output_text = output["text"]

end_time = time.time() # 在循环完全结束后记录时间
print("Medusa generation finished.")
print("\n--- Final Generated Text ---")
print(final_output_text) # 打印一次最终的、干净的文本

# 4. 在循环结束后，进行一次性的精确计算
duration = end_time - start_time
# 对最终的、没有重复的文本进行编码和计数
num_generated_tokens = len(tokenizer.encode(final_output_text))
tokens_per_sec = num_generated_tokens / duration

print("\n--- Medusa Test Results (Corrected) ---")
print(f"Generated {num_generated_tokens} new tokens in {duration:.2f} seconds.")
print(f"Speed: {tokens_per_sec:.2f} tokens/second")
