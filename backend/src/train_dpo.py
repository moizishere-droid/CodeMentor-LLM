"""DPO on verified preference pairs, with an A10G preflight and frozen SFT reference."""
import hashlib
import json
import random
from pathlib import Path
from datetime import datetime, timezone
import modal

_MODULE_PATH = Path(__file__).resolve()
ROOT = _MODULE_PATH.parents[2] if len(_MODULE_PATH.parents) > 2 else _MODULE_PATH.parent
BASE = "meta-llama/Llama-3.2-3B-Instruct"
SYSTEM = "You are a helpful coding assistant. Answer coding questions clearly and concisely with working code examples."
app = modal.App("codementor-dpo-training")
volume = modal.Volume.from_name("codementor-sft-experiments")
image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch==2.6.0", "transformers==4.49.0", "peft==0.14.0", "trl==0.15.2",
    "bitsandbytes==0.45.3", "accelerate==1.5.1", "datasets==3.3.2",
    "huggingface-hub==0.29.3", "safetensors==0.5.3"
).env({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})

def load_sft_model(model_id: str, sft_adapter_id: str, revision=None):
    """Load base model with SFT adapter for DPO training."""
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        **({"revision": revision} if revision else {}),
    )
    base_model = prepare_model_for_kbit_training(base_model)
    base_model.config.use_cache = False
    model = PeftModel.from_pretrained(
        base_model,
        sft_adapter_id,
        is_trainable=True,
        adapter_name="default",
    )
    model.load_adapter(sft_adapter_id, adapter_name="reference", is_trainable=False)
    model.set_adapter("default")
    print(f"Model loaded — {model.get_memory_footprint() / 1024**3:.2f} GB")
    return model



def split_verified_pairs(audit, pairs):
    if not audit.get("completed_at"):
        raise ValueError("Preference construction is incomplete")
    expected = [{k: p[k] for k in ("prompt", "chosen", "rejected")} for p in audit["pairs"]]
    if pairs != expected or len(pairs) < 20:
        raise ValueError("Pair file does not match completed preference audit")
    if len({p["prompt"] for p in pairs}) != len(pairs):
        raise ValueError("Duplicate preference prompts")
    if any(not all(p[k].strip() for k in ("prompt","chosen","rejected")) or p["chosen"] == p["rejected"] for p in pairs):
        raise ValueError("Invalid preference pair")
    indices = list(range(len(pairs)))
    random.Random(42).shuffle(indices)
    n = max(1, round(len(pairs) * .2))
    return [pairs[i] for i in indices[n:]], [pairs[i] for i in indices[:n]]


@app.function(image=image, gpu="A10G", timeout=7200, secrets=[modal.Secret.from_name("huggingface-secret")],
              volumes={"/experiments": volume})
def train_remote(train_rows, val_rows, revision, adapter_path, digest, preflight):
    import torch
    from datasets import Dataset
    from transformers import AutoTokenizer, BitsAndBytesConfig
    from trl import DPOTrainer, DPOConfig
    # The helper is tested separately against recording doubles.
    global AutoModelForCausalLM, PeftModel, prepare_model_for_kbit_training, bnb_config
    from transformers import AutoModelForCausalLM
    from peft import PeftModel, prepare_model_for_kbit_training
    volume.reload()
    if not Path(adapter_path, "adapter_config.json").is_file():
        raise FileNotFoundError(adapter_path)
    bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=revision)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = load_sft_model(BASE, adapter_path, revision)
    if any(p.requires_grad for n,p in model.named_parameters() if ".reference." in n):
        raise ValueError("Reference adapter must be frozen")
    def chat(row):
        return dict(prompt=[dict(role="system",content=SYSTEM),dict(role="user",content=row["prompt"])],
                    chosen=[dict(role="assistant",content=row["chosen"])],
                    rejected=[dict(role="assistant",content=row["rejected"])])
    def lengths(row):
        c=chat(row)
        prompt=len(tokenizer.apply_chat_template(c["prompt"], tokenize=True, add_generation_prompt=True))
        full=max(len(tokenizer.apply_chat_template(c["prompt"]+c[k],tokenize=True)) for k in ("chosen","rejected"))
        if prompt>1024 or full>2048:
            raise ValueError("Preference length exceeds configured budget; no silent truncation")
        return full
    train_lengths=[lengths(r) for r in train_rows]
    val_lengths=[lengths(r) for r in val_rows]
    if preflight:
        training=sorted(train_rows,key=lengths,reverse=True)[:8]
        validation=sorted(val_rows,key=lengths,reverse=True)[:4]
    else:
        training,validation=train_rows,val_rows
    dest=Path("/experiments")/f"dpo-{digest[:12]}"
    target=dest/("preflight" if preflight else "train")
    if not preflight and (target/"final-adapter"/"adapter_config.json").exists():
        raise ValueError("DPO final adapter already exists; do not overwrite")
    args=DPOConfig(output_dir=str(target), num_train_epochs=1,
                   max_steps=1 if preflight else -1,
                   per_device_train_batch_size=1,per_device_eval_batch_size=1,
                   gradient_accumulation_steps=8,bf16=True,fp16=False,
                   gradient_checkpointing=True,learning_rate=5e-5,beta=0.1,
                   max_length=2048,max_prompt_length=1024,
                   model_adapter_name="default",ref_adapter_name="reference",
                   optim="paged_adamw_32bit",lr_scheduler_type="cosine",
                   warmup_ratio=.05,save_strategy="no" if preflight else "epoch",
                   eval_strategy="no" if preflight else "epoch",
                   logging_steps=1,seed=42,report_to="none",push_to_hub=False)
    trainer=DPOTrainer(model=model,args=args,train_dataset=Dataset.from_list([chat(r) for r in training]),
                       eval_dataset=Dataset.from_list([chat(r) for r in validation]),processing_class=tokenizer)
    torch.cuda.reset_peak_memory_stats()
    trained=trainer.train()
    evaluation=trainer.evaluate()
    torch.cuda.synchronize()
    total=torch.cuda.get_device_properties(0).total_memory
    reserved=torch.cuda.max_memory_reserved()
    if not preflight:
        model.set_adapter("default")
        model.save_pretrained(str(target/"final-adapter"),selected_adapters=["default"])
        tokenizer.save_pretrained(str(target/"final-adapter"))
    result=dict(preflight=preflight,base_revision=revision,sft_adapter=adapter_path,
                dataset_sha256=digest,train_pairs=len(train_rows),validation_pairs=len(val_rows),
                longest_train=max(train_lengths),longest_validation=max(val_lengths),
                gpu=torch.cuda.get_device_name(),gpu_total_gib=total/2**30,
                peak_reserved_gib=reserved/2**30,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                fits=reserved<total,train_metrics=trained.metrics,evaluation=evaluation,
                log_history=trainer.state.log_history,remote_path=str(target))
    target.mkdir(parents=True,exist_ok=True)
    (target/"training.json").write_text(json.dumps(result,indent=2))
    volume.commit()
    return result


@app.local_entrypoint()
def main(preflight: bool = True):
    audit=json.loads((ROOT/"data/results/preference_dataset_results.json").read_text(encoding="utf-8"))
    raw=(ROOT/"data/processed/preference_pairs.jsonl").read_bytes()
    pairs=[json.loads(line) for line in raw.decode("utf-8").splitlines()]
    train,val=split_verified_pairs(audit,pairs)
    digest=hashlib.sha256(raw).hexdigest()
    revision, adapter=audit["base_revision"],audit["adapter_path"]
    if not preflight:
        previous=json.loads((ROOT/"data/results/dpo_preflight.json").read_text(encoding="utf-8"))
        if not previous["fits"] or previous["dataset_sha256"]!=digest or previous["sft_adapter"]!=adapter or previous["base_revision"]!=revision:
            raise ValueError("Matching successful DPO preflight required")
    result=train_remote.remote(train,val,revision,adapter,digest,preflight)
    result["completed_at"]=datetime.now(timezone.utc).isoformat()
    path=ROOT/"data/results"/("dpo_preflight.json" if preflight else "dpo_training_results.json")
    path.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="log_history"},indent=2))
