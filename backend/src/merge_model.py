"""Merge evaluated DPO adapter into pinned BF16 base weights; verify before publishing."""
import json
from pathlib import Path
from datetime import datetime, timezone
import modal

_MODULE_PATH=Path(__file__).resolve()
ROOT=_MODULE_PATH.parents[2] if len(_MODULE_PATH.parents)>2 else _MODULE_PATH.parent
BASE="meta-llama/Llama-3.2-3B-Instruct"
app=modal.App("codementor-model-export")
volume=modal.Volume.from_name("codementor-sft-experiments")
image=modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch==2.6.0","transformers==4.49.0","peft==0.14.0","accelerate==1.5.1",
    "huggingface-hub==0.29.3","safetensors==0.5.3")

def load_model_with_adapter(model_id: str, adapter_id: str, revision=None):
    """
    Load base model with LoRA adapter.
    Args:
        model_id: HuggingFace base model ID
        adapter_id: HuggingFace adapter ID
    Returns:
        tuple of model and tokenizer
    """
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_id, **({"revision":revision} if revision else {}))
    tokenizer.pad_token = tokenizer.eos_token

    # Load base model
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        **({"revision":revision} if revision else {}),
    )

    # Load adapter
    model = PeftModel.from_pretrained(base_model, adapter_id)
    print(f"Model loaded — {model.get_memory_footprint() / 1024**3:.2f} GB")

    return model, tokenizer


def merge_adapter(model):
    """
    Merge LoRA adapter into base model weights.
    Args:
        model: PeftModel with LoRA adapter
    Returns:
        Merged LlamaForCausalLM model
    """
    print("Merging adapter into base model...")
    merged_model = model.merge_and_unload(safe_merge=True)
    print(f"Merged model type: {type(merged_model)}")
    print(f"Memory footprint: {merged_model.get_memory_footprint() / 1024**3:.2f} GB")
    return merged_model



@app.function(image=image,gpu="A10G",timeout=3600,secrets=[modal.Secret.from_name("huggingface-secret")],
              volumes={"/experiments":volume})
def merge_remote(revision,adapter,path):
    global torch, AutoModelForCausalLM, AutoTokenizer, PeftModel
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    volume.reload()
    if not Path(adapter,"adapter_config.json").is_file():
        raise FileNotFoundError(adapter)
    target=Path(path)
    if (target/"merge_manifest.json").exists():
        return json.loads((target/"merge_manifest.json").read_text())
    model,tokenizer=load_model_with_adapter(BASE,adapter,revision)
    model.eval()
    prompts=["Write a Python function that returns the sum of a list.",
             "Explain why a mutable default argument is risky in Python.",
             "Write a Python function to count vowels in a string."]
    def probe(m):
        rows=[]
        with torch.inference_mode():
            for prompt in prompts:
                messages=[{"role":"system","content":"You are a helpful coding assistant. Answer coding questions clearly and concisely with working code examples."},{"role":"user","content":prompt}]
                ids=tokenizer.apply_chat_template(messages,return_tensors="pt",add_generation_prompt=True).to("cuda")
                logits=m(input_ids=ids,attention_mask=torch.ones_like(ids)).logits[0,-1].float().cpu()
                rows.append(logits)
        return rows
    torch.cuda.reset_peak_memory_stats()
    before=probe(model)
    merged=merge_adapter(model); merged.eval()
    after=probe(merged)
    checks=[]
    for prompt,a,b in zip(prompts,before,after):
        checks.append(dict(prompt=prompt,finite=bool(torch.isfinite(a).all() and torch.isfinite(b).all()),
                           max_abs_logit_difference=float((a-b).abs().max()),
                           top1_match=bool(a.argmax()==b.argmax()),
                           cosine=float(torch.nn.functional.cosine_similarity(a[None],b[None]).item())))
    if not all(c["finite"] and c["cosine"]>.99 for c in checks):
        raise ValueError(f"Merge parity check failed: {checks}")
    target.mkdir(parents=True,exist_ok=True)
    merged.save_pretrained(str(target),safe_serialization=True,max_shard_size="2GB")
    tokenizer.save_pretrained(str(target))
    files={f.name:f.stat().st_size for f in target.iterdir() if f.is_file()}
    if not any(name.endswith(".safetensors") for name in files): raise ValueError("No saved weights")
    result=dict(base_revision=revision,adapter=adapter,remote_path=path,precision="BF16",
                parity_checks=checks,files=files,total_bytes=sum(files.values()),
                peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                completed_at=datetime.now(timezone.utc).isoformat(),published=False)
    (target/"merge_manifest.json").write_text(json.dumps(result,indent=2))
    volume.commit()
    return result


@app.local_entrypoint()
def main():
    evaluation=json.loads((ROOT/"data/results/dpo_evaluation_results.json").read_text(encoding="utf-8"))
    training=json.loads((ROOT/"data/results/dpo_training_results.json").read_text(encoding="utf-8"))
    if not evaluation.get("completed_at") or training["preflight"]:
        raise ValueError("Completed evaluated DPO required")
    adapter=training["remote_path"]+"/final-adapter"
    if evaluation["configuration"]["dpo_adapter"]!=adapter or evaluation["configuration"]["base_revision"]!=training["base_revision"]:
        raise ValueError("Evaluated adapter mismatch")
    result=merge_remote.remote(training["base_revision"],adapter,training["remote_path"]+"/merged")
    (ROOT/"data/results/model_merge_results.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))

@app.function(image=image,timeout=7200,secrets=[modal.Secret.from_name("huggingface-secret")],
              volumes={"/experiments":volume})
def publish_remote(merge,training,summary):
    """Replace active files in existing repos, retaining Git history for rollback."""
    import re
    from huggingface_hub import HfApi, CommitOperationAdd, CommitOperationDelete
    volume.reload()
    api=HfApi()
    path=Path(merge["remote_path"])
    receipt=path.parent/"publication.json"
    result=json.loads(receipt.read_text()) if receipt.exists() else {"adapter":merge["adapter"],"base_revision":merge["base_revision"],"repositories":{}}
    if result["adapter"]!=merge["adapter"] or result["base_revision"]!=merge["base_revision"]:
        raise ValueError("Publication receipt mismatch")
    targets=[("sft",Path(training["sft_adapter"]),"Abdulmoiz123/codementor-llm-sft"),
             ("dpo",Path(merge["adapter"]),"Abdulmoiz123/codementor-llm-dpo"),
             ("merged",path,"Abdulmoiz123/codementor-llm-merged")]
    for kind,source,repo in targets:
        if kind in result["repositories"]:
            if api.model_info(repo,revision="main").sha!=result["repositories"][kind]["revision"]:
                raise ValueError(f"Previously published repository changed: {repo}")
            continue
        if kind=="merged":
            names=set(merge["files"])
        else:
            names={"adapter_config.json","adapter_model.safetensors"}
            # Include tokenizer metadata when checkpoint saved it; never include optimizer state.
            names.update(f.name for f in source.iterdir() if f.is_file() and f.name in
                         {"tokenizer.json","tokenizer_config.json","special_tokens_map.json","chat_template.jinja","added_tokens.json"})
        if any(not (source/n).is_file() for n in names):
            raise FileNotFoundError(f"Missing expected files in {source}")
        previous=api.model_info(repo,revision="main").sha
        remote=set(api.list_repo_files(repo,repo_type="model",revision=previous))
        # Only remove obsolete model/tokenizer artifacts, retaining license files and Git metadata.
        stale={n for n in remote-names if re.fullmatch(
            r"(?:.*\.safetensors(?:\.index\.json)?|pytorch_model.*\.bin(?:\.index\.json)?|adapter_config\.json|config\.json|generation_config\.json|tokenizer.*|special_tokens_map\.json|added_tokens\.json|chat_template\.jinja|optimizer\.pt|scheduler\.pt|trainer_state\.json|training_args\.bin)",n)}
        card=(f"---\nbase_model: {BASE}\ntags:\n- code\n- {('sft' if kind=='sft' else 'dpo')}\n---\n"
              f"# CodeMentor-LLM {kind.upper()}\n\n"
              f"Fine-tuning portfolio model based on {BASE}. Pinned base revision: {merge['base_revision']}. "
              "SFT uses assistant-only loss; DPO uses functionally verified preference pairs. "
              "The fine-tuned model does not outperform the prompt-only baseline on the recorded HumanEval comparison. "
              "See the CodeMentor-LLM project phase reports for details. Use is subject to the original Llama model license.\n")
        if kind=="merged":
            card+="\nMerged BF16 weights; serving uses NF4 quantization. Quantized serving verification: "+json.dumps(summary)+"\n"
        ops=[CommitOperationDelete(path_in_repo=n) for n in sorted(stale)]
        ops += [CommitOperationAdd(path_in_repo=n,path_or_fileobj=str(source/n)) for n in sorted(names)]
        ops.append(CommitOperationAdd(path_in_repo="README.md",path_or_fileobj=card.encode("utf-8")))
        commit=api.create_commit(repo_id=repo,repo_type="model",revision="main",parent_commit=previous,
                         operations=ops,commit_message="Publish verified CodeMentor model")
        head=api.model_info(repo,revision="main").sha
        if head!=commit.oid or not names.issubset(set(api.list_repo_files(repo,revision=head))):
            raise ValueError(f"Published revision verification failed for {repo}")
        result["repositories"][kind]=dict(repo_id=repo,previous_revision=previous,revision=head,files=sorted(names),removed=sorted(stale))
        receipt.write_text(json.dumps(result,indent=2))
        volume.commit()
        print(f"{repo}: {head}",flush=True)
    result["completed_at"]=datetime.now(timezone.utc).isoformat()
    receipt.write_text(json.dumps(result,indent=2));volume.commit()
    return result


@app.local_entrypoint()
def publish():
    merge=json.loads((ROOT/"data/results/model_merge_results.json").read_text(encoding="utf-8"))
    training=json.loads((ROOT/"data/results/dpo_training_results.json").read_text(encoding="utf-8"))
    verified=json.loads((ROOT/"data/results/merged_evaluation_results.json").read_text(encoding="utf-8"))
    if not verified.get("completed_at") or verified["configuration"]["path"]!=merge["remote_path"]:
        raise ValueError("Complete matching quantized serving evaluation before publishing")
    selected=verified.get("generalized_prompt",{})
    if not selected.get("completed_at") or selected["summary"]["debug"]["passed"]<8:
        raise ValueError("Merged serving model did not meet the 8/10 debug target; review before publishing")
    result=publish_remote.remote(merge,training,{"standard":verified["summary"],"optimized":verified.get("optimized_prompt",{}).get("summary"),"generalized":selected["summary"]})
    (ROOT/"data/results/model_publication_results.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))
