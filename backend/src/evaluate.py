"""Functional model evaluation on Modal."""
import ast
import hashlib
import json
import random
import re
import secrets
from datetime import datetime, timezone
from pathlib import Path

import modal

BASE = "meta-llama/Llama-3.2-3B-Instruct"
SFT = "Abdulmoiz123/codementor-llm-sft"
DPO = "Abdulmoiz123/codementor-llm-dpo"
ARMS = ("base", "prompt_only", "sft", "dpo")
STANDARD = "You are a helpful coding assistant. Answer coding questions clearly and concisely with working code examples."
OPTIMIZED = (
    "You are a careful Python engineer. Read the exact function signature and requirements. "
    "Consider empty inputs, boundary cases and duplicates when relevant. Preserve the required API. "
    "Choose a simple correct algorithm and check it mentally before answering. "
    "Return one complete executable Python solution, without prose outside the code. "
    "For example, if asked to define is_positive(n), return:\n"
    "def is_positive(n):\n    return n > 0"
)
MAX_TOKENS = 512
# Modal imports uploaded source as /root/<module>.py; only local entrypoints need the repository root.
_MODULE_PATH = Path(__file__).resolve()
ROOT = _MODULE_PATH.parents[2] if len(_MODULE_PATH.parents) > 2 else _MODULE_PATH.parent
RESULT = ROOT / "data/results/baseline_results.json"

app = modal.App("codementor-evaluation")
image = (modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch==2.6.0", "transformers==4.49.0", "peft==0.14.0",
    "bitsandbytes==0.45.3", "accelerate==1.5.1", "datasets==3.3.2",
    "huggingface-hub==0.29.3", "safetensors==0.5.3"))


@app.function(image=image, gpu="A10G", timeout=7200,
              secrets=[modal.Secret.from_name("huggingface-secret")])
def generate_candidates(sample_count, debug, arm, previous=None):
    import torch
    from datasets import load_dataset
    from huggingface_hub import HfApi
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel

    hub = HfApi()
    revisions = previous["model_revisions"] if previous else {repo: hub.model_info(repo).sha for repo in (BASE, SFT, DPO)}
    dataset_id = "openai/openai_humaneval"
    dataset_revision = previous["dataset_revision"] if previous else hub.dataset_info(dataset_id).sha
    dataset = load_dataset(dataset_id, revision=dataset_revision, split="test")
    indices = sorted(random.Random(42).sample(range(len(dataset)), min(sample_count, len(dataset))))
    tasks = []
    for index in indices:
        row = dataset[index]
        tasks.append(dict(id=row["task_id"], category="humaneval",
                          prompt="Complete this Python function. Return the complete function including its signature.\n" + row["prompt"],
                          tests=row["test"] + "\ncheck(" + row["entry_point"] + ")"))
    tasks.extend(debug)
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=revisions[BASE])
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    base = AutoModelForCausalLM.from_pretrained(BASE, revision=revisions[BASE],
                                              quantization_config=quant, device_map="auto")
    model = PeftModel.from_pretrained(base, SFT, revision=revisions[SFT], adapter_name="sft")
    model.load_adapter(DPO, revision=revisions[DPO], adapter_name="dpo")
    model.eval()

    def generate(task, system):
        messages = [{"role": "system", "content": system}, {"role": "user", "content": task["prompt"]}]
        inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            output = model.generate(inputs, attention_mask=torch.ones_like(inputs), max_new_tokens=MAX_TOKENS, do_sample=False,
                                    use_cache=True, pad_token_id=tokenizer.eos_token_id)
        tokens = output[0][inputs.shape[-1]:]
        return dict(response=tokenizer.decode(tokens, skip_special_tokens=True), output_tokens=len(tokens))

    candidates = []
    if arm in ("base", "prompt_only"):
        model.disable_adapter_layers()
    else:
        model.enable_adapter_layers()
        model.set_adapter(arm)
    for index, task in enumerate(tasks, 1):
        result = generate(task, OPTIMIZED if arm == "prompt_only" else STANDARD)
        candidates.append(dict(arm=arm, task_id=task["id"], **result))
        if index % 10 == 0 or index == len(tasks):
            print(f"{arm}: {index}/{len(tasks)} responses", flush=True)
    return dict(tasks=tasks, candidates=candidates, model_revisions=revisions,
                dataset=dataset_id, dataset_revision=dataset_revision,
                task_sha256=hashlib.sha256(json.dumps(tasks, sort_keys=True).encode()).hexdigest(),
                configuration=dict(seed=42, max_new_tokens=MAX_TOKENS, do_sample=False,
                                   quantization="NF4 double quant BF16 compute", gpu=torch.cuda.get_device_name(),
                                   standard_prompt=STANDARD, optimized_prompt=OPTIMIZED))


def extract_code(response):
    """Use the first Python or unlabelled fenced block, otherwise parse the whole response."""
    matches = re.findall(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", response, re.DOTALL | re.IGNORECASE)
    source = matches[0].strip() if matches else response.strip()
    ast.parse(source)
    return source


def grade_in_sandbox(response, tests):
    try:
        source = extract_code(response)
    except SyntaxError:
        return "syntax_error"
    if not source:
        return "empty"
    marker = secrets.token_hex(16)
    # Fresh isolated CPU sandbox per candidate. No credentials, mounts or outbound network.
    runner = "import os,sys,contextlib\nwith open(os.devnull,'w') as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):\n    scope = {}\n    exec(compile(sys.argv[1], '<candidate>', 'exec'), scope)\n    exec(compile(sys.argv[2], '<tests>', 'exec'), scope)\nprint(sys.argv[3])"
    sandbox = modal.Sandbox.create("python", "-I", "-B", "-c", runner, source, tests, marker,
                                   app=app, image=modal.Image.debian_slim(python_version="3.11"),
                                   block_network=True, timeout=20, cpu=0.5, memory=256)
    try:
        sandbox.wait()
        return "pass" if sandbox.returncode == 0 and sandbox.stdout.read().strip() == marker else "failed_tests_or_runtime"
    except modal.exception.SandboxTimeoutError:
        return "timeout"
    finally:
        sandbox.terminate()


def summarize(tasks, candidates):
    categories = {task["id"]: task["category"] for task in tasks}
    result = {}
    for arm in ARMS:
        result[arm] = {}
        for category in ("humaneval", "debug"):
            expected = sum(value == category for value in categories.values())
            relevant = [c for c in candidates if c["arm"] == arm and categories[c["task_id"]] == category]
            passed = sum(c.get("status") == "pass" for c in relevant)
            graded = sum("status" in c for c in relevant)
            result[arm][category] = dict(expected=expected, graded=graded, passed=passed,
                                         pass_at_1=passed / expected if expected and graded == expected else None)
    return result


def save_result(path, result):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2), encoding="utf-8")
    temporary.replace(path)


@app.function(image=modal.Image.debian_slim(python_version="3.11").pip_install("transformers==4.49.0"),
              secrets=[modal.Secret.from_name("huggingface-secret")], timeout=120)
def count_visible_tokens(responses):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("Abdulmoiz123/codementor-llm-merged")
    return [len(tokenizer.encode(response, add_special_tokens=False)) for response in responses]


def grade_hosted_results(debug_tasks):
    path = ROOT / "data/results/latency_results.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    rows = result["warm_sequence"]
    if not rows:
        raise ValueError("Run the hosted latency benchmark successfully first")
    tests = {task["id"]: task["tests"] for task in debug_tasks}
    counts = count_visible_tokens.remote([row["response"] for row in rows])
    for row, count in zip(rows, counts):
        row["visible_output_tokens_retokenized"] = count
        row["visible_tokens_per_wall_second"] = count / row["total_s"] if row["total_s"] > 0 else None
        if "debug_status" not in row:
            row["debug_status"] = grade_in_sandbox(row["response"], tests[row["task_id"]]) if row["success"] else "request_failed"
        save_result(path, result)
    passed = sum(row["debug_status"] == "pass" for row in rows)
    result["debug_summary"] = dict(expected=len(debug_tasks), graded=len(rows), passed=passed,
                                   meets_8_of_10=passed >= 8 if len(rows) == len(debug_tasks) else None)
    save_result(path, result)
    print(json.dumps(result["debug_summary"], indent=2))


@app.local_entrypoint()
def main(samples: int = 50, resume: bool = False, hosted_only: bool = False):
    from evaluation_tasks import debugging_tasks
    if hosted_only:
        grade_hosted_results(debugging_tasks())
        return
    if not 1 <= samples <= 164:
        raise ValueError("samples must be between 1 and 164")
    result = json.loads(RESULT.read_text(encoding="utf-8")) if resume else None
    if result:
        saved_samples = sum(task["category"] == "humaneval" for task in result["tasks"])
        if saved_samples != samples:
            raise ValueError(f"Resume requires --samples {saved_samples}")
    for arm in ARMS:
        if result and sum(candidate["arm"] == arm for candidate in result["candidates"]) == len(result["tasks"]):
            continue
        previous = {key: result[key] for key in ("model_revisions", "dataset_revision")} if result else None
        batch = generate_candidates.remote(samples, debugging_tasks(), arm, previous)
        if result is None:
            result = batch
            result["started_at"] = datetime.now(timezone.utc).isoformat()
        else:
            if batch["task_sha256"] != result["task_sha256"] or batch["configuration"] != result["configuration"]:
                raise ValueError("Benchmark inputs or configuration changed during resume")
            result["candidates"] = [c for c in result["candidates"] if c["arm"] != arm] + batch["candidates"]
        result["summary"] = summarize(result["tasks"], result["candidates"])
        save_result(RESULT, result)
        print(f"Saved {arm} checkpoint at {RESULT}", flush=True)
    tests = {task["id"]: task["tests"] for task in result["tasks"]}
    for candidate in result["candidates"]:
        if "status" not in candidate:
            candidate["status"] = grade_in_sandbox(candidate["response"], tests[candidate["task_id"]])
            result["summary"] = summarize(result["tasks"], result["candidates"])
            save_result(RESULT, result)
    result["summary"] = summarize(result["tasks"], result["candidates"])
    result["completed_at"] = datetime.now(timezone.utc).isoformat()
    save_result(RESULT, result)
    print(json.dumps(result["summary"], indent=2))


import statistics

DIAGNOSTIC_RESULT = ROOT / "data/results/generation_diagnostics.json"
VARIANTS = {
    "native_512": (STANDARD, 512, 1.0, False),
    "explicit_stop_512": (STANDARD, 512, 1.0, True),
    "optimized_512": (OPTIMIZED, 512, 1.0, True),
    "optimized_1024": (OPTIMIZED, 1024, 1.0, True),
    "optimized_2048": (OPTIMIZED, 2048, 1.0, True),
    "optimized_penalty_512": (OPTIMIZED, 512, 1.1, True),
    "optimized_penalty_1024": (OPTIMIZED, 1024, 1.1, True),
}


@app.function(image=image, timeout=180, secrets=[modal.Secret.from_name("huggingface-secret")])
def prepare_diagnostics(original, count, training_examples):
    from datasets import load_dataset
    from transformers import AutoTokenizer, DataCollatorForLanguageModeling
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=original["model_revisions"][BASE])
    eos = tokenizer.eos_token_id
    eot = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    tokenizer.pad_token = tokenizer.eos_token
    features = [tokenizer(text, add_special_tokens=False) for text in training_examples]
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    batch = collator(features)
    genuine_eot = (batch["input_ids"] == eot) & batch["attention_mask"].bool()
    audit = dict(eos_id=eos, eot_id=eot, pad_id=tokenizer.pad_token_id,
                 examples=len(features), genuine_eot=int(genuine_eot.sum()),
                 masked_genuine_eot=int((genuine_eot & (batch["labels"] == -100)).sum()))
    dataset = load_dataset(original["dataset"], revision=original["dataset_revision"], split="test")
    used = {task["id"] for task in original["tasks"]}
    eligible = [row for row in dataset if row["task_id"] not in used]
    chosen = random.Random(73).sample(eligible, count)
    tasks = [dict(id=row["task_id"], category="humaneval",
                  prompt="Complete this Python function. Return the complete function including its signature.\n" + row["prompt"],
                  tests=row["test"] + "\ncheck(" + row["entry_point"] + ")") for row in chosen]
    return dict(audit=audit, tasks=tasks)


@app.function(image=image, gpu="A10G", timeout=7200,
              secrets=[modal.Secret.from_name("huggingface-secret")])
def generate_variant(arm, variant, tasks, revisions):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    prompt, budget, penalty, explicit = VARIANTS[variant]
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=revisions[BASE])
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(BASE, revision=revisions[BASE],
                                               quantization_config=quant, device_map="auto")
    if arm != "base":
        repo = SFT if arm == "sft" else DPO
        model = PeftModel.from_pretrained(model, repo, revision=revisions[repo])
    model.eval()
    native = model.generation_config.eos_token_id
    native = native if isinstance(native, list) else [native] if native is not None else []
    eos = sorted(set(native + [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|eot_id|>")])) if explicit else native
    results = []
    for offset in range(0, len(tasks), 3):
        group = tasks[offset:offset + 3]
        messages = [[{"role": "system", "content": prompt}, {"role": "user", "content": t["prompt"]}] for t in group]
        texts = [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in messages]
        inputs = tokenizer(texts, add_special_tokens=False, padding=True, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=budget, do_sample=False,
                                    repetition_penalty=penalty, eos_token_id=eos,
                                    pad_token_id=tokenizer.pad_token_id, use_cache=True)
        for task, sequence in zip(group, output):
            suffix = sequence[inputs["input_ids"].shape[-1]:].tolist()
            stop = next((index for index, token in enumerate(suffix) if token in eos), None)
            tokens = suffix[:stop + 1] if stop is not None else suffix
            results.append(dict(task_id=task["id"], arm=arm, variant=variant,
                                response=tokenizer.decode(tokens, skip_special_tokens=True),
                                output_tokens=len(tokens), hit_cap=stop is None and len(tokens) == budget,
                                stop_token=tokens[-1] if stop is not None else None))
        print(f"{arm}/{variant}: {len(results)}/{len(tasks)}", flush=True)
    return dict(rows=results, native_eos_ids=native, effective_eos_ids=eos,
                gpu=torch.cuda.get_device_name())


def metrics(rows):
    graded = sum("status" in row for row in rows)
    passed = sum(row.get("status") == "pass" for row in rows)
    return dict(total=len(rows), graded=graded, passed=passed,
                pass_at_1=passed / len(rows) if rows and graded == len(rows) else None,
                cap_count=sum(row["hit_cap"] for row in rows),
                median_tokens=statistics.median(row["output_tokens"] for row in rows) if rows else None)


def run_configuration(report, destination, arm, variant, tasks, revisions):
    key = f"{arm}/{variant}"
    batches = report[destination]
    if key not in batches:
        batches[key] = generate_variant.remote(arm, variant, tasks, revisions)
        save_result(DIAGNOSTIC_RESULT, report)
    batch = batches[key]
    tests = {task["id"]: task["tests"] for task in tasks}
    for row in batch["rows"]:
        if "status" not in row:
            row["status"] = grade_in_sandbox(row["response"], tests[row["task_id"]])
            save_result(DIAGNOSTIC_RESULT, report)
    batch["summary"] = metrics(batch["rows"])
    if destination == "confirmation":
        for category in ("humaneval", "debug"):
            ids = {task["id"] for task in tasks if task["category"] == category}
            batch[category] = metrics([row for row in batch["rows"] if row["task_id"] in ids])
    save_result(DIAGNOSTIC_RESULT, report)
    print(key, batch["summary"], flush=True)


@app.local_entrypoint()
def diagnose(samples: int = 10, resume: bool = False, diagnostic_only: bool = False):
    original = json.loads(RESULT.read_text(encoding="utf-8"))
    if not original.get("completed_at"):
        raise ValueError("Original comparison must be complete")
    if not 1 <= samples <= 100:
        raise ValueError("samples must be between 1 and 100")
    revisions = original["model_revisions"]
    if resume:
        report = json.loads(DIAGNOSTIC_RESULT.read_text(encoding="utf-8"))
        if report["original_task_sha256"] != original["task_sha256"] or report["model_revisions"] != revisions or len(report["tasks"]) != samples:
            raise ValueError("Resume requires original tasks, model revisions and diagnostic sample count to match")
    else:
        if DIAGNOSTIC_RESULT.exists():
            raise ValueError("Diagnostic result exists; use --resume")
        examples = [json.loads(line)["text"] for line in (ROOT / "data/processed/train.jsonl").read_text(encoding="utf-8").splitlines()[:8]]
        report = prepare_diagnostics.remote(original, samples, examples)
        report.update(original_task_sha256=original["task_sha256"], model_revisions=revisions,
                      started_at=datetime.now(timezone.utc).isoformat(), development={}, confirmation={})
        save_result(DIAGNOSTIC_RESULT, report)
        print("Token audit:", report["audit"], flush=True)
    run_configuration(report, "development", "base", "optimized_512", report["tasks"], revisions)
    for arm in ("sft", "dpo"):
        for variant in VARIANTS:
            run_configuration(report, "development", arm, variant, report["tasks"], revisions)
    selected = {}
    for arm in ("sft", "dpo"):
        def rank(variant):
            summary = report["development"][f"{arm}/{variant}"]["summary"]
            return summary["passed"], -summary["cap_count"], -summary["median_tokens"]
        selected[arm] = max(VARIANTS, key=rank)
    report["selected"] = selected
    save_result(DIAGNOSTIC_RESULT, report)
    print("Selected configurations:", selected, flush=True)
    if not diagnostic_only:
        for arm, variant in selected.items():
            run_configuration(report, "confirmation", arm, variant, original["tasks"], revisions)
        report["completed_at"] = datetime.now(timezone.utc).isoformat()
        save_result(DIAGNOSTIC_RESULT, report)

# Evaluate the completed SFT checkpoints directly from the training volume.
SFT_RESULT = ROOT / "data/results/sft_evaluation_results.json"
training_volume = modal.Volume.from_name("codementor-sft-experiments")


@app.function(image=image, gpu="A10G", timeout=7200,
              secrets=[modal.Secret.from_name("huggingface-secret")],
              volumes={"/experiments": training_volume})
def generate_checkpoint(tasks, revision, adapter_path, system_prompt=OPTIMIZED, disable_adapter=False, merged=False):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    training_volume.reload()
    if not Path(adapter_path, "config.json" if merged else "adapter_config.json").is_file():
        raise FileNotFoundError(adapter_path)
    tokenizer = AutoTokenizer.from_pretrained(adapter_path if merged else BASE, **({} if merged else {"revision": revision}))
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    base = AutoModelForCausalLM.from_pretrained(adapter_path if merged else BASE, **({} if merged else {"revision": revision}),
                                              quantization_config=quant, device_map="auto")
    model = base if merged else PeftModel.from_pretrained(base, adapter_path)
    if disable_adapter:
        model.disable_adapter_layers()
    model.eval()
    eos = model.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else [eos] if eos is not None else []
    eos = sorted(set(eos + [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|eot_id|>")]))
    rows = []
    for offset in range(0, len(tasks), 3):
        group = tasks[offset:offset + 3]
        texts = [tokenizer.apply_chat_template([{"role": "system", "content": system_prompt},
                  {"role": "user", "content": task["prompt"]}],
                  tokenize=False, add_generation_prompt=True) for task in group]
        inputs = tokenizer(texts, add_special_tokens=False, padding=True, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=MAX_TOKENS, do_sample=False,
                                    eos_token_id=eos, pad_token_id=tokenizer.pad_token_id, use_cache=True)
        for task, sequence in zip(group, output):
            suffix = sequence[inputs["input_ids"].shape[-1]:].tolist()
            stop = next((i for i, token in enumerate(suffix) if token in eos), None)
            tokens = suffix[:stop + 1] if stop is not None else suffix
            rows.append(dict(task_id=task["id"], response=tokenizer.decode(tokens, skip_special_tokens=True),
                             output_tokens=len(tokens), hit_cap=stop is None and len(tokens) == MAX_TOKENS))
        if len(rows) % 15 == 0 or len(rows) == len(tasks):
            print(f"{adapter_path}: {len(rows)}/{len(tasks)}", flush=True)
    return rows


@app.local_entrypoint()
def sft_checkpoints(resume: bool = False):
    baseline = json.loads(RESULT.read_text(encoding="utf-8"))
    training = json.loads((ROOT / "data/results/sft_training_results.json").read_text(encoding="utf-8"))
    if not baseline.get("completed_at") or training["preflight"] or not training["fits"]:
        raise ValueError("Completed benchmark and full SFT training required")
    if baseline["model_revisions"][BASE] != training["base_revision"]:
        raise ValueError("Base revision mismatch")
    if baseline["configuration"]["optimized_prompt"] != OPTIMIZED:
        raise ValueError("Prompt mismatch")
    history = [r for r in training["log_history"] if "eval_loss" in r]
    best = min(history, key=lambda r: r["eval_loss"])
    last = history[-1]
    paths = {f"checkpoint-{r['step']}": training["remote_path"] + f"/checkpoint-{r['step']}"
             for r in (best, last)}
    tasks = baseline["tasks"]
    report = dict(task_sha256=baseline["task_sha256"], revision=training["base_revision"],
                  dataset_sha256=training["dataset_audit"]["dataset_sha256"], checkpoint_paths=paths,
                  validation_history=history, configuration=baseline["configuration"],
                  comparison_baseline=baseline["summary"]["prompt_only"], batches={})
    if SFT_RESULT.exists():
        if not resume:
            raise ValueError("Result exists; use --resume")
        saved = json.loads(SFT_RESULT.read_text(encoding="utf-8"))
        if any(saved.get(key) != report[key] for key in ("task_sha256", "revision", "dataset_sha256", "checkpoint_paths", "configuration")):
            raise ValueError("Resume inputs differ")
        report = saved
    else:
        report["started_at"] = datetime.now(timezone.utc).isoformat()
        save_result(SFT_RESULT, report)
    by_id = {task["id"]: task for task in tasks}
    for key, path in paths.items():
        if key not in report["batches"]:
            report["batches"][key] = dict(rows=generate_checkpoint.remote(tasks, training["base_revision"], path))
            save_result(SFT_RESULT, report)
        batch = report["batches"][key]
        for row in batch["rows"]:
            if "status" not in row:
                row["status"] = grade_in_sandbox(row["response"], by_id[row["task_id"]]["tests"])
                save_result(SFT_RESULT, report)
        batch["summary"] = {category: metrics([row for row in batch["rows"]
                            if by_id[row["task_id"]]["category"] == category])
                            for category in ("humaneval", "debug")}
        print(key, json.dumps(batch["summary"], indent=2), flush=True)
        save_result(SFT_RESULT, report)
    report["completed_at"] = datetime.now(timezone.utc).isoformat()
    save_result(SFT_RESULT, report)

PREFERENCE_RESULT = ROOT / "data/results/preference_dataset_results.json"
PREFERENCE_PAIRS = ROOT / "data/processed/preference_pairs.jsonl"


def choose_preference(task, candidates):
    """Use test outcomes, not model identity; never prefer an ungraded answer."""
    passing = [r for r in candidates if r["status"] == "pass" and not r["hit_cap"]]
    failing = [r for r in candidates if r["status"] in ("syntax_error", "failed_tests_or_runtime", "timeout")
               and r["response"].strip()]
    if not passing or not failing:
        return None
    chosen, rejected = passing[0], failing[0]
    if chosen["response"].strip() == rejected["response"].strip():
        return None
    return dict(prompt=task["prompt"], chosen=chosen["response"], rejected=rejected["response"],
                task_id=task["id"], chosen_source=chosen["source"], rejected_source=rejected["source"])


@app.local_entrypoint()
def preferences(samples: int = 100, resume: bool = False):
    from data_formatter import preference_tasks
    evaluation = json.loads(SFT_RESULT.read_text(encoding="utf-8"))
    if not evaluation.get("completed_at"):
        raise ValueError("Complete SFT checkpoint comparison first")
    selected = max(evaluation["batches"], key=lambda k: (
        evaluation["batches"][k]["summary"]["humaneval"]["passed"],
        evaluation["batches"][k]["summary"]["debug"]["passed"]))
    adapter = evaluation["checkpoint_paths"][selected]
    tasks = preference_tasks(samples)
    digest = hashlib.sha256(json.dumps(tasks, sort_keys=True).encode()).hexdigest()
    report = dict(task_sha256=digest, selected_checkpoint=selected, adapter_path=adapter,
                  base_revision=evaluation["revision"], samples=samples, seed=42,
                  task_source="authored synthetic training-only tasks; deterministic oracle tests",
                  tasks=tasks, configuration=dict(sft_prompt=STANDARD, base_prompt=OPTIMIZED,
                  max_new_tokens=MAX_TOKENS, do_sample=False), batches={}, pairs=[])
    if PREFERENCE_RESULT.exists():
        if not resume:
            raise ValueError("Preference report exists; use --resume")
        previous=json.loads(PREFERENCE_RESULT.read_text(encoding="utf-8"))
        if any(previous.get(k)!=report[k] for k in ("adapter_path","base_revision","configuration")):
            raise ValueError("Preference resume inputs changed")
        if previous["task_sha256"] != digest:
            old_count = previous["samples"]
            if (not previous.get("completed_at") or samples <= old_count or old_count % 25
                    or tasks[:old_count] != previous["tasks"]):
                raise ValueError("Expansion requires a completed, identical task prefix in multiples of 25")
            previous.update(tasks=tasks, samples=samples, task_sha256=digest)
            previous.pop("completed_at", None)
            previous.pop("summary", None)
            save_result(PREFERENCE_RESULT, previous)
        report=previous
    else:
        report["started_at"]=datetime.now(timezone.utc).isoformat()
        save_result(PREFERENCE_RESULT,report)
    by_id={t["id"]:t for t in tasks}
    # Generate chunks and persist after each call so a failure does not lose the full run.
    for source, prompt, disabled in (("sft",STANDARD,False),("prompt_only",OPTIMIZED,True)):
        for offset in range(0,len(tasks),25):
            key=f"{source}/{offset}"
            if key not in report["batches"]:
                rows=generate_checkpoint.remote(tasks[offset:offset+25],evaluation["revision"],adapter,prompt,disabled)
                for row in rows: row["source"]=source
                report["batches"][key]=rows
                save_result(PREFERENCE_RESULT,report)
            for row in report["batches"][key]:
                if "status" not in row:
                    row["status"]=grade_in_sandbox(row["response"],by_id[row["task_id"]]["tests"])
                    save_result(PREFERENCE_RESULT,report)
    grouped={t["id"]:[] for t in tasks}
    for rows in report["batches"].values():
        for row in rows: grouped[row["task_id"]].append(row)
    # If both model candidates fail, an authored reference is eligible only after
    # it passes the same isolated assertions; otherwise discard the task.
    report.setdefault("verified_references",{})
    pairs=[]
    for task in tasks:
        rows=grouped[task["id"]]
        if not any(r["status"]=="pass" and not r["hit_cap"] for r in rows):
            key=task["id"]
            if key not in report["verified_references"]:
                report["verified_references"][key]=grade_in_sandbox(task["reference"],task["tests"])
                save_result(PREFERENCE_RESULT,report)
            rows=rows+[dict(source="authored_reference", response=task["reference"],
                  status=report["verified_references"][key],hit_cap=False)]
        pair=choose_preference(task,rows)
        if pair: pairs.append(pair)
    report["pairs"]=pairs
    report["summary"]=dict(tasks=len(tasks),accepted_pairs=len(pairs),discarded=len(tasks)-len(pairs),
                          chosen_sources={source:sum(p["chosen_source"]==source for p in pairs)
                          for source in ("sft","prompt_only","authored_reference")})
    report["completed_at"]=datetime.now(timezone.utc).isoformat()
    temp=PREFERENCE_PAIRS.with_suffix(".tmp")
    temp.write_text("".join(json.dumps({k:p[k] for k in ("prompt","chosen","rejected")})+"\n"
                            for p in pairs),encoding="utf-8")
    temp.replace(PREFERENCE_PAIRS)
    save_result(PREFERENCE_RESULT,report)
    print(json.dumps(report["summary"],indent=2))

DPO_RESULT = ROOT / "data/results/dpo_evaluation_results.json"


@app.function(image=image, timeout=180, secrets=[modal.Secret.from_name("huggingface-secret")])
def fresh_humaneval(dataset_id, revision, excluded, count):
    from datasets import load_dataset
    dataset = load_dataset(dataset_id, revision=revision, split="test")
    eligible = [row for row in dataset if row["task_id"] not in excluded]
    chosen = random.Random(2026).sample(eligible, count)
    return [dict(id=row["task_id"], category="humaneval",
                 prompt="Complete this Python function. Return the complete function including its signature.\n"+row["prompt"],
                 tests=row["test"]+"\ncheck("+row["entry_point"]+")") for row in chosen]


@app.local_entrypoint()
def dpo_evaluation(fresh_samples: int = 30, resume: bool = False):
    baseline=json.loads(RESULT.read_text(encoding="utf-8"))
    sft=json.loads(SFT_RESULT.read_text(encoding="utf-8"))
    training=json.loads((ROOT/"data/results/dpo_training_results.json").read_text(encoding="utf-8"))
    if training["preflight"] or not training["fits"] or not sft.get("completed_at"):
        raise ValueError("Completed DPO training and SFT evaluation required")
    if not 1 <= fresh_samples <= 104:
        raise ValueError("fresh_samples must be 1..104")
    revision=training["base_revision"]
    if revision != baseline["model_revisions"][BASE] or revision != sft["revision"]:
        raise ValueError("Base revision mismatch")
    adapter=training["remote_path"]+"/final-adapter"
    sft_adapter=training["sft_adapter"]
    configuration=dict(base_revision=revision, dpo_adapter=adapter,sft_adapter=sft_adapter,
                        repeated_task_sha256=baseline["task_sha256"],fresh_samples=fresh_samples,
                        dataset_revision=baseline["dataset_revision"],max_new_tokens=MAX_TOKENS,
                        fresh_seed=2026,standard_prompt=STANDARD,optimized_prompt=OPTIMIZED)
    if DPO_RESULT.exists():
        if not resume: raise ValueError("Result exists; use --resume")
        report=json.loads(DPO_RESULT.read_text(encoding="utf-8"))
        if report["configuration"]!=configuration: raise ValueError("Resume inputs changed")
    else:
        diag=json.loads(DIAGNOSTIC_RESULT.read_text(encoding="utf-8"))
        excluded={t["id"] for t in baseline["tasks"]+diag["tasks"]}
        fresh=fresh_humaneval.remote(baseline["dataset"],baseline["dataset_revision"],sorted(excluded),fresh_samples)
        assert not ({t["id"] for t in fresh}&excluded)
        report=dict(configuration=configuration, fresh_tasks=fresh,
                    repeated_tasks=baseline["tasks"], batches={}, started_at=datetime.now(timezone.utc).isoformat(),
                    reused_baseline=baseline["summary"],reused_sft=sft["batches"]["checkpoint-1904"]["summary"])
        save_result(DPO_RESULT,report)
    configs=[("repeated/dpo",report["repeated_tasks"],adapter,OPTIMIZED,False)]
    for arm,path,prompt,disabled in (("base",sft_adapter,STANDARD,True),("prompt_only",sft_adapter,OPTIMIZED,True),
                                    ("sft",sft_adapter,OPTIMIZED,False),("dpo",adapter,OPTIMIZED,False)):
        configs.append(("fresh/"+arm,report["fresh_tasks"],path,prompt,disabled))
    for key,tasks,path,prompt,disabled in configs:
        if key not in report["batches"]:
            report["batches"][key]=dict(rows=generate_checkpoint.remote(tasks,revision,path,prompt,disabled))
            save_result(DPO_RESULT,report)
        by_id={t["id"]:t for t in tasks}
        batch=report["batches"][key]
        for row in batch["rows"]:
            if "status" not in row:
                row["status"]=grade_in_sandbox(row["response"],by_id[row["task_id"]]["tests"])
                save_result(DPO_RESULT,report)
        batch["summary"]={category:metrics([r for r in batch["rows"] if by_id[r["task_id"]]["category"]==category])
                          for category in sorted({t["category"] for t in tasks})}
        print(key,json.dumps(batch["summary"],indent=2),flush=True)
        save_result(DPO_RESULT,report)
    report["completed_at"]=datetime.now(timezone.utc).isoformat()
    save_result(DPO_RESULT,report)

MERGED_RESULT = ROOT / "data/results/merged_evaluation_results.json"


@app.local_entrypoint()
def merged_evaluation(resume: bool = False):
    merge=json.loads((ROOT/"data/results/model_merge_results.json").read_text(encoding="utf-8"))
    dpo=json.loads(DPO_RESULT.read_text(encoding="utf-8"))
    if not merge.get("completed_at") or not dpo.get("completed_at"):
        raise ValueError("Completed merge and DPO comparison required")
    if merge["adapter"]!=dpo["configuration"]["dpo_adapter"]:
        raise ValueError("Merged adapter mismatch")
    tasks=dpo["fresh_tasks"]+[t for t in dpo["repeated_tasks"] if t["category"]=="debug"]
    settings=dict(path=merge["remote_path"],revision=merge["base_revision"],system_prompt=STANDARD,
                  max_new_tokens=MAX_TOKENS,task_sha256=hashlib.sha256(json.dumps(tasks,sort_keys=True).encode()).hexdigest())
    if MERGED_RESULT.exists():
        if not resume: raise ValueError("Result exists; use --resume")
        report=json.loads(MERGED_RESULT.read_text(encoding="utf-8"))
        if report["configuration"]!=settings: raise ValueError("Resume inputs changed")
    else:
        report=dict(configuration=settings,tasks=tasks,started_at=datetime.now(timezone.utc).isoformat())
        save_result(MERGED_RESULT,report)
    if "rows" not in report:
        report["rows"]=generate_checkpoint.remote(tasks,merge["base_revision"],merge["remote_path"],STANDARD,False,True)
        save_result(MERGED_RESULT,report)
    by_id={t["id"]:t for t in tasks}
    for row in report["rows"]:
        if "status" not in row:
            row["status"]=grade_in_sandbox(row["response"],by_id[row["task_id"]]["tests"])
            save_result(MERGED_RESULT,report)
    report["summary"]={category:metrics([r for r in report["rows"] if by_id[r["task_id"]]["category"]==category])
                       for category in ("humaneval","debug")}
    report["completed_at"]=datetime.now(timezone.utc).isoformat()
    save_result(MERGED_RESULT,report)
    print(json.dumps(report["summary"],indent=2))

@app.local_entrypoint()
def merged_prompt_comparison(resume: bool = False):
    """Change only the merged model prompt; preserve standard-prompt evidence."""
    report=json.loads(MERGED_RESULT.read_text(encoding="utf-8"))
    dpo=json.loads(DPO_RESULT.read_text(encoding="utf-8"))
    merge=json.loads((ROOT/"data/results/model_merge_results.json").read_text(encoding="utf-8"))
    if not report.get("completed_at") or not dpo.get("completed_at"):
        raise ValueError("Complete both original comparisons first")
    settings=report["configuration"]
    tasks=report["tasks"]
    if settings["path"]!=merge["remote_path"] or settings["system_prompt"]!=STANDARD:
        raise ValueError("Standard-prompt evaluation mismatch")
    if settings["task_sha256"]!=hashlib.sha256(json.dumps(tasks,sort_keys=True).encode()).hexdigest():
        raise ValueError("Task fingerprint mismatch")
    expected=dpo["fresh_tasks"]+[t for t in dpo["repeated_tasks"] if t["category"]=="debug"]
    if tasks!=expected or dpo["configuration"]["optimized_prompt"]!=OPTIMIZED:
        raise ValueError("Not the same benchmark inputs or optimized prompt")
    config=dict(settings,system_prompt=OPTIMIZED)
    if "optimized_prompt" in report:
        if not resume: raise ValueError("Comparison already exists; use --resume")
        batch=report["optimized_prompt"]
        if batch["configuration"]!=config:raise ValueError("Resume inputs changed")
    else:
        batch=dict(configuration=config,started_at=datetime.now(timezone.utc).isoformat())
        report["optimized_prompt"]=batch
        save_result(MERGED_RESULT,report)
    if "rows" not in batch:
        batch["rows"]=generate_checkpoint.remote(tasks,settings["revision"],settings["path"],OPTIMIZED,False,True)
        save_result(MERGED_RESULT,report)
    by_id={t["id"]:t for t in tasks}
    for row in batch["rows"]:
        if "status" not in row:
            row["status"]=grade_in_sandbox(row["response"],by_id[row["task_id"]]["tests"])
            save_result(MERGED_RESULT,report)
    batch["summary"]={category:metrics([r for r in batch["rows"] if by_id[r["task_id"]]["category"]==category])
                      for category in ("humaneval","debug")}
    batch["completed_at"]=datetime.now(timezone.utc).isoformat()
    save_result(MERGED_RESULT,report)
    print(json.dumps({"merged_standard":report["summary"],"merged_optimized":batch["summary"],
                      "unmerged_optimized":{"humaneval":dpo["batches"]["fresh/dpo"]["summary"]["humaneval"],
                      "debug":dpo["batches"]["repeated/dpo"]["summary"]["debug"]}},indent=2))

GENERALIZED = (
    "You are a careful software engineer and coding assistant. Identify the requested programming language "
    "and preserve exact signatures, APIs, requirements, and behavior. Consider empty inputs, boundary cases, "
    "duplicates and errors where relevant. Choose a simple correct algorithm and check it mentally. "
    "When asked for code, provide one complete executable solution in the requested language. "
    "When translating code, preserve functionality in the requested target language. "
    "Return only code when requested; otherwise give concise explanations and relevant examples. "
    "If no target language is specified, infer it from the request or ask for clarification when necessary."
)


def grade_javascript(response,tests):
    matches=re.findall(r"```(?:javascript|js)?[ \t]*\r?\n(.*?)```",response,re.DOTALL|re.IGNORECASE)
    source=matches[0].strip() if matches else response.strip()
    if not source:return "empty"
    marker=secrets.token_hex(16)
    runner="const vm=require('vm');const assert=require('assert');const c=vm.createContext({assert});vm.runInContext(process.argv[1],c,{timeout:3000});vm.runInContext(process.argv[2],c,{timeout:3000});console.log(process.argv[3]);"
    sandbox=modal.Sandbox.create("node","-e",runner,source,tests,marker,
                app=app,image=modal.Image.debian_slim(python_version="3.11").apt_install("nodejs"),
                block_network=True,timeout=20,cpu=0.5,memory=256)
    try:
        sandbox.wait()
        return "pass" if sandbox.returncode==0 and sandbox.stdout.read().strip()==marker else "failed_tests_or_runtime"
    except modal.exception.SandboxTimeoutError:
        return "timeout"
    finally:
        sandbox.terminate()


@app.local_entrypoint()
def multilingual_evaluation(resume: bool=False):
    from evaluation_tasks import multilingual_tasks
    report=json.loads(MERGED_RESULT.read_text(encoding="utf-8"))
    if not report.get("optimized_prompt",{}).get("completed_at"):
        raise ValueError("Complete prompt comparison first")
    settings=report["configuration"]
    tasks=report["tasks"]+multilingual_tasks()
    configuration=dict(settings,system_prompt=GENERALIZED,
                       task_sha256=hashlib.sha256(json.dumps(tasks,sort_keys=True).encode()).hexdigest())
    if "generalized_prompt" in report:
        if not resume:raise ValueError("Result exists; use --resume")
        batch=report["generalized_prompt"]
        if batch["configuration"]!=configuration:raise ValueError("Resume inputs differ")
    else:
        batch=dict(configuration=configuration,tasks=tasks,started_at=datetime.now(timezone.utc).isoformat())
        report["generalized_prompt"]=batch
        save_result(MERGED_RESULT,report)
    if "rows" not in batch:
        batch["rows"]=generate_checkpoint.remote(tasks,settings["revision"],settings["path"],GENERALIZED,False,True)
        save_result(MERGED_RESULT,report)
    by_id={t["id"]:t for t in tasks}
    for row in batch["rows"]:
        if "status" not in row:
            task=by_id[row["task_id"]]
            grader=grade_javascript if task.get("language")=="javascript" else grade_in_sandbox
            row["status"]=grader(row["response"],task["tests"])
            save_result(MERGED_RESULT,report)
    batch["summary"]={category:metrics([r for r in batch["rows"] if by_id[r["task_id"]]["category"]==category])
                      for category in sorted({t["category"] for t in tasks})}
    batch["completed_at"]=datetime.now(timezone.utc).isoformat()
    save_result(MERGED_RESULT,report)
    print(json.dumps(batch["summary"],indent=2))

STRUCTURED = (
    "You are a helpful expert software engineer and coding mentor. Follow the requested language, "
    "SQL dialect, exact signature, behavior and constraints. Provide a complete correct solution; "
    "check boundary cases and errors. Use clear Markdown with meaningful short headings, bullet points "
    "and properly fenced code blocks labeled with the programming language. Never omit indentation. "
    "For ordinary code requests, briefly explain the approach, show complete runnable code, and include "
    "a usage example or expected output when useful. For debugging, explain the cause and show the corrected code. "
    "For conceptual questions, explain what it is, why it matters and provide a concrete example. "
    "For translation, preserve behavior in the requested target language and mention relevant differences. "
    "Honor requested explanation and dialect; use portable SQL unless a dialect is requested. "
    "If the user explicitly asks for code only, return only the complete fenced code block. "
    "Avoid filler and repetition, but do not omit useful details, examples or important steps."
)


@app.local_entrypoint()
def structured_evaluation(resume: bool=False):
    """Evaluate richer presentation without altering live model or prior evidence."""
    report=json.loads(MERGED_RESULT.read_text(encoding="utf-8"))
    general=report.get("generalized_prompt",{})
    if not general.get("completed_at"):
        raise ValueError("Complete generalized prompt evaluation first")
    settings=report["configuration"]
    tasks=general["tasks"]
    qualitative=[
        ("linked_list","Write me a Python code to make a linked list. Include append, to_list and a usage example."),
        ("concept","Explain the difference between a Python list and tuple in simple words. Include one example of when to use each."),
        ("debug","Fix this Python function so it returns 0 for an empty list and otherwise returns the arithmetic mean: def mean(xs): return sum(xs)/len(xs). Explain the bug briefly."),
        ("sql","Write an SQL query to return the second-highest distinct salary from an employees table with a salary column. Use standard SQL and explain how it handles duplicates."),
        ("java","Write a Java method to reverse a string. Explain how it works and show an example."),
    ]
    tasks=tasks+[dict(id="presentation/"+key,category="presentation",prompt=prompt) for key,prompt in qualitative]
    config=dict(settings,system_prompt=STRUCTURED,task_sha256=hashlib.sha256(json.dumps(tasks,sort_keys=True).encode()).hexdigest())
    if "structured_prompt" in report:
        if not resume:raise ValueError("Result exists; use --resume")
        batch=report["structured_prompt"]
        if batch["configuration"]!=config:raise ValueError("Resume inputs differ")
    else:
        batch=dict(configuration=config,tasks=tasks,started_at=datetime.now(timezone.utc).isoformat())
        report["structured_prompt"]=batch
        save_result(MERGED_RESULT,report)
    if "rows" not in batch:
        batch["rows"]=generate_checkpoint.remote(tasks,settings["revision"],settings["path"],STRUCTURED,False,True)
        save_result(MERGED_RESULT,report)
    by_id={t["id"]:t for t in tasks}
    for row in batch["rows"]:
        if "status" not in row:
            task=by_id[row["task_id"]]
            if task["category"]=="presentation":
                row["status"]="manual_review_required"
            else:
                grader=grade_javascript if task.get("language")=="javascript" else grade_in_sandbox
                row["status"]=grader(row["response"],task["tests"])
            save_result(MERGED_RESULT,report)
    batch["summary"]={category:metrics([r for r in batch["rows"] if by_id[r["task_id"]]["category"]==category])
                      for category in sorted({t["category"] for t in tasks}) if category!="presentation"}
    batch["presentation"]=[dict(task_id=r["task_id"],output_tokens=r["output_tokens"],hit_cap=r["hit_cap"],
                                 fenced_code="```" in r["response"],response=r["response"])
                           for r in batch["rows"] if by_id[r["task_id"]]["category"]=="presentation"]
    batch["completed_at"]=datetime.now(timezone.utc).isoformat()
    save_result(MERGED_RESULT,report)
    print(json.dumps({"summary":batch["summary"],"presentation":batch["presentation"]},indent=2))

EXPLANATION_PROMPT = (
    "You are a programming teacher. Explain the given solution in plain language. "
    "Describe what it does, how it works step by step, and one relevant input/output example "
    "or edge case. If you find a mistake or dialect limitation, identify it honestly. "
    "Do not generate or rewrite the code; provide a useful concise explanation."
)


@app.local_entrypoint()
def explanation_evaluation(resume: bool=False):
    """Check whether a separate explanation request improves code-only answers."""
    report=json.loads(MERGED_RESULT.read_text(encoding="utf-8"))
    structured=report.get("structured_prompt",{})
    if not structured.get("completed_at"):raise ValueError("Run structured evaluation first")
    settings=report["configuration"]
    requested={t["id"]:t["prompt"] for t in structured["tasks"]}
    tasks=[dict(id=r["task_id"],category="explanation",
                prompt=f"Explain the following answer to this question: {requested[r['task_id']]}\n\nCode:\n{r['response']}\n\nExplain the approach, what each important part does, and one example or limitation. Do not repeat the code.")
           for r in structured["presentation"] if r["task_id"]!="presentation/concept"]
    config=dict(settings,system_prompt=EXPLANATION_PROMPT,task_sha256=hashlib.sha256(json.dumps(tasks,sort_keys=True).encode()).hexdigest())
    if "explanation_probe" in report:
        if not resume:raise ValueError("Result exists; use --resume")
        batch=report["explanation_probe"]
        if batch["configuration"]!=config:raise ValueError("Resume inputs changed")
    else:
        batch=dict(configuration=config,tasks=tasks)
        report["explanation_probe"]=batch;save_result(MERGED_RESULT,report)
    if "rows" not in batch:
        batch["rows"]=generate_checkpoint.remote(tasks,settings["revision"],settings["path"],EXPLANATION_PROMPT,False,True)
    batch["completed_at"]=datetime.now(timezone.utc).isoformat()
    save_result(MERGED_RESULT,report)
    for row in batch["rows"]:print(row["task_id"],row["output_tokens"],row["response"],sep="\n")
