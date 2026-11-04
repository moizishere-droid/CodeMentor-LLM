"""
Data Formatter for CodeMentor-LLM
Converts CodeAlpaca dataset samples to Llama-3 chat template format.
"""


def extract_instruction(text: str) -> str:
    """Extract instruction from formatted text."""
    if "<|start_header_id|>user<|end_header_id|>" in text:
        instruction = text.split("<|start_header_id|>user<|end_header_id|>")[-1]
        instruction = instruction.split("<|eot_id|>")[0].strip()
        return instruction
    return ""


# System prompt for coding assistant
SYSTEM_PROMPT = (
    "You are a helpful coding assistant. "
    "Answer coding questions clearly and concisely with working code examples."
)

def load_tokenizer(model_id: str = "meta-llama/Llama-3.2-3B-Instruct"):
    """Load Llama-3 tokenizer."""
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    return tokenizer

def format_prompt(sample: dict, tokenizer) -> dict:
    
    """
    Converts a CodeAlpaca sample to Llama-3 chat template format.
    Args:
        sample: dict with keys instruction, input, output
        tokenizer: Llama-3 tokenizer
    Returns:
        dict with key text containing formatted prompt
    """
    
    # Combine instruction and input if input exists
    if sample["input"] and sample["input"].strip():
        user_message = f"{sample['instruction']}\n\nInput:\n{sample['input']}"
    else:
        user_message = sample["instruction"]

    # Build messages
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
        {"role": "assistant", "content": sample["output"]}
    ]

    # Apply Llama-3 chat template
    formatted = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False
    )

    return {"text": formatted}

def format_dataset(dataset, tokenizer):
    
    """
    Apply format_prompt to entire dataset.
    Args:
        dataset: HuggingFace dataset
        tokenizer: Llama-3 tokenizer
    Returns:
        Formatted dataset with single text column
    """
    
    formatted = dataset.map(
        lambda sample: format_prompt(sample, tokenizer),
        remove_columns=dataset.column_names
    )
    return formatted

def format_preference_pair(prompt: str, chosen: str, rejected: str) -> dict:
    """
    Format a preference pair for DPO training.
    Args:
        prompt: instruction text
        chosen: preferred response (SFT model)
        rejected: non-preferred response (base model)
    Returns:
        dict with prompt, chosen, rejected keys
    """
    return {
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected
    }

def build_preference_dataset(train_dataset, sft_model, tokenizer, n_samples: int = 200, reviewer=None) -> list:
    """Generate candidate answers and retain only explicitly reviewed preferences.

    reviewer(prompt, sft_text, base_text) returns (chosen, rejected) or None.
    A model's identity alone is not evidence that its answer is better.
    """
    from src.inference import generate_response
    if reviewer is None:
        raise ValueError("A reviewer is required to label preference pairs")
    if n_samples < 1:
        raise ValueError("n_samples must be positive")
    preference_pairs = []
    for sample in train_dataset.select(range(min(n_samples, len(train_dataset)))):
        instruction = extract_instruction(sample["text"])
        if not instruction:
            continue
        sft_model.enable_adapter_layers()
        sft_result = generate_response(sft_model, tokenizer, instruction)
        # The context restores the active adapter even when generation fails.
        with sft_model.disable_adapter():
            base_result = generate_response(sft_model, tokenizer, instruction)
        if not sft_result["success"] or not base_result["success"]:
            continue
        sft_text, base_text = sft_result["response"].strip(), base_result["response"].strip()
        if not sft_text or not base_text or sft_text == base_text:
            continue
        ranking = reviewer(instruction, sft_text, base_text)
        if ranking is None:
            continue
        chosen, rejected = ranking
        if (chosen, rejected) not in ((sft_text, base_text), (base_text, sft_text)):
            raise ValueError("Reviewer must rank the two candidate answers")
        preference_pairs.append(format_preference_pair(instruction, chosen, rejected))
    return preference_pairs


def to_chat_preference_pair(sample: dict) -> dict:
    """Give DPO the same system/user/assistant roles used during SFT."""
    values = [sample.get(key) for key in ("prompt", "chosen", "rejected")]
    if any(not isinstance(value, str) or not value.strip() for value in values):
        raise ValueError("Preference prompt and answers must be nonempty text")
    prompt, chosen, rejected = values
    if chosen.strip() == rejected.strip():
        raise ValueError("Preference answers must differ")
    return {
        "prompt": [{"role": "system", "content": SYSTEM_PROMPT},
                   {"role": "user", "content": prompt}],
        "chosen": [{"role": "assistant", "content": chosen}],
        "rejected": [{"role": "assistant", "content": rejected}],
    }
