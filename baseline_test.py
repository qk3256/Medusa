import torch
import time
from transformers import AutoTokenizer, AutoModelForCausalLM

# ---- 1. Load model and tokenizer ----
model_path = "lmsys/vicuna-7b-v1.3"
print(f"Loading baseline model: {model_path}...")
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.float16,
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained(model_path)
print("Baseline model loaded.")

# Set pad token if it's not set
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
    print("Set tokenizer.pad_token to tokenizer.eos_token")

# ---- 2. Prepare the prompt using the CORRECT chat template ----
# This is the key to making the model understand its role.
chat = [
    {"role": "user", "content": "Explain the theory of relativity as if you were explaining it to a five-year-old. Start by saying, 'Imagine you have a super fast spaceship...'"},
]
# The apply_chat_template function handles all the special tokens like USER: and ASSISTANT:
inputs = tokenizer.apply_chat_template(chat, return_tensors="pt").to(model.device)
input_len = inputs.shape[1] # Note: input_ids is now just inputs

print(f"\nUsing formatted prompt. Input length: {input_len} tokens")

# ---- 3. Run standard .generate() ----
print("\nRunning standard baseline generation...")
start_time = time.time()

max_new_tokens = 256

output_ids = model.generate(
    input_ids=inputs, # Use the formatted inputs
    max_new_tokens=max_new_tokens,
    do_sample=False,
)

end_time = time.time()
print("Generation finished.")

# ---- 4. Calculate and print results ----
num_generated_tokens = output_ids.shape[1] - input_len
duration = end_time - start_time

if duration > 0:
    tokens_per_sec = num_generated_tokens / duration
else:
    tokens_per_sec = float('inf')

# Decode and print the new text
decoded_new_text = tokenizer.decode(output_ids[0, input_len:], skip_special_tokens=True)

print("\n--- Baseline Test Results (Final) ---")
print(f"Generated {num_generated_tokens} new tokens in {duration:.2f} seconds.")
print(f"Speed: {tokens_per_sec:.2f} tokens/second")
print("\n--- Generated Text ---")
print(decoded_new_text)
