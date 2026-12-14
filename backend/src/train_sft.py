"""Supervised fine-tuning with assistant-only loss and GPU memory preflight."""
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import modal

# Modal imports uploaded source as /root/<module>.py; only local entrypoints need the repository root.
_MODULE_PATH = Path(__file__).resolve()
ROOT = _MODULE_PATH.parents[2] if len(_MODULE_PATH.parents) > 2 else _MODULE_PATH.parent
BASE = "meta-llama/Llama-3.2-3B-Instruct"
SYSTEM = "You are a helpful coding assistant. Answer coding questions clearly and concisely with working code examples."
MAX_LENGTH = 2048
VOLUME_PATH = "/experiments"
app = modal.App("codementor-sft-training")
volume = modal.Volume.from_name("codementor-sft-experiments", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch==2.6.0", "transformers==4.49.0", "peft==0.14.0",
    "bitsandbytes==0.45.3", "accelerate==1.5.1", "datasets==3.3.2",
    "huggingface-hub==0.29.3", "safetensors==0.5.3").env({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
PATTERN = re.compile(r"<\|start_header_id\|>user<\|end_header_id\|>\s*(.*?)<\|eot_id\|><\|start_header_id\|>assistant<\|end_header_id\|>\s*(.*?)<\|eot_id\|>\s*$", re.S)


def read_split(split):
    rows = []
    for line in (ROOT / f"data/processed/{split}.jsonl").read_text(encoding="utf-8").splitlines():
        match = PATTERN.search(json.loads(line)["text"])
        if not match or not all(value.strip() for value in match.groups()):
            raise ValueError(f"Invalid formatted row in {split}")
        rows.append(dict(prompt=match.group(1).strip(), answer=match.group(2).strip()))
    return rows


def normalized_prompt(row):
    return re.sub(r"\s+", " ", row["prompt"]).strip().casefold()


def audit_splits(splits):
    identities = {name: {normalized_prompt(row) for row in rows} for name, rows in splits.items()}
    for name, rows in splits.items():
        if len(identities[name]) != len(rows):
            raise ValueError(f"Duplicate normalized prompts in {name}")
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if identities[left] & identities[right]:
            raise ValueError(f"Prompt overlap between {left} and {right}")
    return {name: len(rows) for name, rows in splits.items()}


def encode_row(row, tokenizer):
    prompt_messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": row["prompt"]}]
    prefix = tokenizer.apply_chat_template(prompt_messages, tokenize=True, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(prompt_messages + [{"role": "assistant", "content": row["answer"]}],
                                         tokenize=True, add_generation_prompt=False)
    if full[:len(prefix)] != prefix or not full or full[-1] != tokenizer.convert_tokens_to_ids("<|eot_id|>"):
        raise ValueError("Chat template prefix or genuine assistant EOT mismatch")
    if len(full) > MAX_LENGTH:
        return None
    if len(full) <= len(prefix) + 1:
        raise ValueError("No answer tokens before EOT")
    return dict(input_ids=full, attention_mask=[1] * len(full),
                labels=[-100] * len(prefix) + full[len(prefix):])


def collate_rows(rows, pad_id, fixed_length=None):
    import torch
    width = fixed_length or max(len(row["input_ids"]) for row in rows)
    values = {"input_ids": [], "attention_mask": [], "labels": []}
    for row in rows:
        remaining = width - len(row["input_ids"])
        if remaining < 0:
            raise ValueError("Sequence exceeds collator width")
        values["input_ids"].append(row["input_ids"] + [pad_id] * remaining)
        values["attention_mask"].append(row["attention_mask"] + [0] * remaining)
        values["labels"].append(row["labels"] + [-100] * remaining)
    return {key: torch.tensor(value, dtype=torch.long) for key, value in values.items()}


@app.function(image=image, gpu="A10G", timeout=86400, memory=16384,
              secrets=[modal.Secret.from_name("huggingface-secret")], volumes={VOLUME_PATH: volume})
def train_experiment(train_rows, validation_rows, revision, dataset_hash, preflight, epochs, batch_size, resume):
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments, TrainerCallback

    accumulation = 16 // batch_size

    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=revision)
    tokenizer.padding_side = "right"
    tokenizer.pad_token = tokenizer.eos_token
    eot = tokenizer.convert_tokens_to_ids("<|eot_id|>")

    def encode(rows):
        encoded = [encode_row(row, tokenizer) for row in rows]
        return [row for row in encoded if row is not None]

    train_data = encode(train_rows)
    validation_data = encode(validation_rows)
    if not train_data or not validation_data:
        raise ValueError("No usable sequences after encoding")
    dataset_audit = dict(train_input=len(train_rows), train_eligible=len(train_data),
                         validation_input=len(validation_rows), validation_eligible=len(validation_data),
                         longest_train=max(len(row["input_ids"]) for row in train_data),
                         longest_validation=max(len(row["input_ids"]) for row in validation_data),
                         supervised_eot=sum(row["labels"][-1] == eot for row in train_data),
                         eot_id=eot, pad_id=tokenizer.pad_token_id, dataset_sha256=dataset_hash)
    print("Dataset audit:", dataset_audit, flush=True)
    probe = collate_rows([train_data[0], min(train_data, key=lambda row: len(row["input_ids"]))], tokenizer.pad_token_id, MAX_LENGTH)
    assert torch.all(probe["labels"][probe["attention_mask"] == 0] == -100)
    assert ((probe["labels"] == eot) & probe["attention_mask"].bool()).sum().item() == 2
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(BASE, revision=revision, quantization_config=quant,
                                               device_map={"": 0}, torch_dtype=torch.bfloat16)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                                           target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type=TaskType.CAUSAL_LM))
    model.print_trainable_parameters()
    experiment = Path(VOLUME_PATH) / f"sft-v2-{dataset_hash[:12]}-batch{batch_size}"
    experiment.mkdir(parents=True, exist_ok=True)
    destination = experiment / ("preflight" if preflight else "train")
    if not preflight and not (experiment / "preflight.json").exists():
        raise ValueError("Complete the matching GPU preflight first")
    if not preflight:
        proof = json.loads((experiment / "preflight.json").read_text())
        if proof["base_revision"] != revision or not proof["fits"]:
            raise ValueError("Preflight did not verify this model revision and memory configuration")
    if not preflight and destination.exists() and any(destination.glob("checkpoint-*")) and not resume:
        raise ValueError("Existing training checkpoints found; use --resume")

    class PersistCheckpoint(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            volume.commit()

    if preflight:
        # Exercise actual longest rows padded to the worst-case supported sequence length.
        train_data = sorted(train_data, key=lambda row: len(row["input_ids"]), reverse=True)[:batch_size * accumulation * 2]
        validation_data = sorted(validation_data, key=lambda row: len(row["input_ids"]), reverse=True)[:batch_size]
    args = TrainingArguments(output_dir=str(destination), num_train_epochs=epochs,
                             max_steps=2 if preflight else -1,
                             per_device_train_batch_size=batch_size, per_device_eval_batch_size=batch_size,
                             gradient_accumulation_steps=accumulation, gradient_checkpointing=True,
                             bf16=True, fp16=False, learning_rate=2e-4, warmup_ratio=0.05,
                             optim="paged_adamw_32bit", lr_scheduler_type="cosine",
                             logging_steps=10 if not preflight else 1, eval_strategy="no" if preflight else "epoch",
                             save_strategy="no" if preflight else "epoch", seed=42,
                             report_to="none", remove_unused_columns=False, push_to_hub=False)
    trainer = Trainer(model=model, args=args, train_dataset=Dataset.from_list(train_data),
                      eval_dataset=Dataset.from_list(validation_data), processing_class=tokenizer,
                      data_collator=lambda rows: collate_rows(rows, tokenizer.pad_token_id, MAX_LENGTH if preflight else None),
                      callbacks=[PersistCheckpoint()])
    torch.cuda.reset_peak_memory_stats()
    trained = trainer.train(resume_from_checkpoint=True if resume and not preflight else None)
    evaluation = trainer.evaluate() if preflight else {}
    torch.cuda.synchronize()
    total = torch.cuda.get_device_properties(0).total_memory
    reserved = torch.cuda.max_memory_reserved()
    if not preflight:
        trainer.save_model(str(destination / "final-adapter"))
        tokenizer.save_pretrained(str(destination / "final-adapter"))
    report = dict(preflight=preflight, base_revision=revision, dataset_audit=dataset_audit,
                  gpu=torch.cuda.get_device_name(), batch_size=batch_size, accumulation=accumulation,
                  max_length=MAX_LENGTH, epochs=epochs, gpu_total_gib=total / 2**30,
                  peak_reserved_gib=reserved / 2**30, peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                  fits=reserved < total, train_metrics=trained.metrics, evaluation=evaluation,
                  log_history=trainer.state.log_history, remote_path=str(destination))
    (experiment / ("preflight.json" if preflight else "training.json")).write_text(json.dumps(report, indent=2))
    volume.commit()
    return report


@app.local_entrypoint()
def main(epochs: int = 3, batch_size: int = 2, preflight: bool = True, resume: bool = False):
    if epochs < 1 or batch_size not in (1, 2, 4, 8, 16):
        raise ValueError("Epochs must be positive and batch size must divide the effective batch of 16")
    original = json.loads((ROOT / "data/results/baseline_results.json").read_text(encoding="utf-8"))
    splits = {name: read_split(name) for name in ("train", "validation", "test")}
    print("Local dataset audit:", audit_splits(splits), flush=True)
    digest = hashlib.sha256(json.dumps(splits, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    report = train_experiment.remote(splits["train"], splits["validation"], original["model_revisions"][BASE],
                                     digest, preflight, epochs, batch_size, resume)
    output = ROOT / "data/results" / ("sft_preflight.json" if preflight else "sft_training_results.json")
    report["completed_at"] = datetime.now(timezone.utc).isoformat()
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "log_history"}, indent=2))
