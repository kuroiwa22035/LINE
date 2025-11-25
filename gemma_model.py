import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_PATH = "google/gemma-2-2b-it"

HF_TOKEN = os.environ["HF_TOKEN"]

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    token=HF_TOKEN,
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    token=HF_TOKEN,
    torch_dtype=torch.float16,
    device_map="auto",
)

def generate_reply(user_message: str) -> str:
    inputs = tokenizer(
        user_message, return_tensors="pt"
    ).to(model.device)

    output = model.generate(
        **inputs,
        max_new_tokens=200,
        do_sample=True,
        temperature=0.7,
    )

    reply = tokenizer.decode(output[0], skip_special_tokens=True)
    return reply
