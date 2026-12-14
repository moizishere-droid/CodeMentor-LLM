"""
Configuration for CodeMentor-LLM
Contains quantization, LoRA, training and inference configs.
"""

import torch
from transformers import BitsAndBytesConfig
from peft import LoraConfig, TaskType


# Model Config
MODEL_ID = "meta-llama/Llama-3.2-3B-Instruct"

# Quantization Config (QLoRA 4-bit NF4)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16,
    bnb_4bit_use_double_quant=True,
)

# LoRA Config (filled in Phase 10)
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
    ],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
)

# SFT configuration is defined in train_sft.py.

# DPO configuration is defined in train_dpo.py.

from src.settings import INFERENCE_CONFIG, SYSTEM_PROMPT
