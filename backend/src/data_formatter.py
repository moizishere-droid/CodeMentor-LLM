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
        chosen: independently preferred response
        rejected: independently rejected response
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

def preference_tasks(count=100, seed=42):
    """Create training-only synthetic coding tasks with deterministic oracles.

    No HumanEval or project debug task is used. Test assertions are withheld
    from the models. Each family has different parameters and edge cases.
    """
    import random
    if not 1 <= count <= 500:
        raise ValueError("count must be between 1 and 500")
    rng = random.Random(seed)
    tasks = []
    seen = set()
    while len(tasks) < min(count, 100):
        family = len(tasks) % 10
        k = rng.randint(2, 30)
        m = rng.randint(2, 12)
        name = f"solve_preference_{len(tasks):04d}"
        if family == 0:
            spec = f"Return a new list of integers divisible by {k} but not {k*m}; preserve order and duplicates. Do not modify xs."
            reference = f"def {name}(xs):\n    return [x for x in xs if x % {k} == 0 and x % {k*m} != 0]"
            cases = [[], [0,k,-k,k*m,-k*m,1,k,k*2], [k*m,k*(m+1),-1]]
        elif family == 1:
            spec = f"Return the number of overlapping occurrences of the exact substring {('ab'*m)!r} in the string xs. Matching is case-sensitive."
            needle = 'ab'*m
            reference=f"def {name}(xs):\n    return sum(xs.startswith({needle!r}, i) for i in range(len(xs)))"
            cases=["",needle,needle+"ab",needle.upper(),"x"+needle+needle]
        elif family == 2:
            spec=f"Return a new list containing the first occurrence of each integer in xs whose absolute value is at least {k}; preserve order, not sorted order."
            reference=f"def {name}(xs):\n    return list(dict.fromkeys(x for x in xs if abs(x) >= {k}))"
            cases=[[],[k,-k,k,0,k-1,-k-1],[-k,-k,k+1,k+1]]
        elif family == 3:
            spec=f"Split xs into consecutive chunks of size {m}. Return a list of sums of the chunks, including an incomplete final chunk."
            reference=f"def {name}(xs):\n    return [sum(xs[i:i+{m}]) for i in range(0,len(xs),{m})]"
            cases=[[],[1],list(range(m+2)),[-k]*m+[k]]
        elif family == 4:
            spec=f"Return a dictionary mapping every integer remainder modulo {m} that occurs in xs to a list of its original values in input order. Omit empty groups."
            reference=f"def {name}(xs):\n    result = {{}}\n    for x in xs:\n        result.setdefault(x % {m}, []).append(x)\n    return result"
            cases=[[],[0,m,-m,m+1,-1,1],[k,k,-k]]
        elif family == 5:
            spec=f"Return the length of the longest consecutive run in xs of integers strictly greater than {k}. Empty input returns zero."
            reference=f"def {name}(xs):\n    best = run = 0\n    for x in xs:\n        run = run + 1 if x > {k} else 0\n        best = max(best, run)\n    return best"
            cases=[[],[k],[k+1,k+2,k,k+1],[k+1]*m,[k-1,k+1,k+1,k-1,k+1]]
        elif family == 6:
            spec=f"Return a list of all window sums of exactly {m} consecutive elements in xs. A list shorter than the window returns an empty list."
            reference=f"def {name}(xs):\n    return [sum(xs[i:i+{m}]) for i in range(max(0,len(xs)-{m}+1))]"
            cases=[[],[k],list(range(m)),list(range(-m,m+2))]
        elif family == 7:
            spec=f"Return a string formed by deleting every run of exactly {m} or more identical consecutive characters from xs. Shorter runs remain unchanged; do not repeatedly remove newly adjacent runs."
            reference=f"def {name}(xs):\n    from itertools import groupby\n    groups = [''.join(g) for _,g in groupby(xs)]\n    return ''.join(g for g in groups if len(g) < {m})"
            cases=["","a"*(m-1),"a"*m,"a"*(m-1)+"b"*m+"a"*(m-1),"a"*(m+1)+"z"]
        elif family == 8:
            spec=f"Return sorted unique integer values from xs that occur at least {m} times. Include negative values. Do not modify xs."
            reference=f"def {name}(xs):\n    from collections import Counter\n    return sorted(x for x,c in Counter(xs).items() if c >= {m})"
            cases=[[],[k]*m+[-k]*m+[0]*(m-1),[1]*(m-1),[3]*m+[2]*m+[3]]
        else:
            spec=f"Return a new list of pairwise sums of successive non-overlapping pairs in xs, but add {k} to each sum. If the length is odd, omit the last unpaired element."
            reference=f"def {name}(xs):\n    return [xs[i]+xs[i+1]+{k} for i in range(0,len(xs)-1,2)]"
            cases=[[],[1],[1,2],[1,-2,3,4,9],[-k,k,0,0]]
        signature = (family, spec)
        if signature in seen:
            # Increase variation through a different constant while retaining family order.
            if len(seen) >= 600:
                break
            continue
        seen.add(signature)
        # Execute only authored, fixed-template reference functions, never model output here.
        ns = {}
        exec(compile(reference, '<authored-oracle>', 'exec'), ns)
        tests = []
        for case in cases:
            expected = ns[name](case.copy() if isinstance(case,list) else case)
            tests.append(f"assert {name}({case!r}) == {expected!r}")
            if family in (0, 8):
                tests.extend([f"original = {case!r}", f"{name}(original)", f"assert original == {case!r}"])
        tasks.append(dict(id=f"preference/{len(tasks):04d}", family=family,
                          prompt=f"Write a complete Python function with signature `def {name}(xs):`. {spec} Return only the code.",
                          reference=reference, tests="\n".join(tests)))

    # These additional families combine distinct constraints and use separate
    # fixture generation. The first 100 pilot tasks remain byte-for-byte stable.
    extra_seen = set()
    while len(tasks) < count:
        family = 10 + (len(tasks) - 100) % 10
        k, m = rng.randint(2, 50), rng.randint(2, 15)
        name = f"solve_preference_{len(tasks):04d}"
        if family == 10:
            spec=f"Return the sum of values in xs that are at least {k} and occur exactly {m} times, counting each qualifying distinct value once."
            body=f"    from collections import Counter\n    return sum(x for x,c in Counter(xs).items() if x >= {k} and c == {m})"
            cases=[[], [k]*m+[k+1]*(m+1), [k-1]*m+[k+5]*m, [k]*m+[k+1]*m]
        elif family == 11:
            spec=f"Partition xs into complete non-overlapping groups of {m} values. Return the number of groups whose sum is strictly greater than {k}; ignore incomplete groups."
            body=f"    return sum(sum(xs[i:i+{m}]) > {k} for i in range(0,len(xs)-{m}+1,{m}))"
            cases=[[], [k+1], [k]+[0]*(m-1), [k+1]+[0]*(m-1)+[k]*m+[k+9]]
        elif family == 12:
            spec=f"Return the first index of an integer in xs whose absolute value exceeds {k} and is divisible by {m}; return -1 if none."
            body=f"    return next((i for i,x in enumerate(xs) if abs(x) > {k} and x % {m} == 0), -1)"
            cases=[[],[k,0,-k],[k,0,-k*m,k*m],[k*m,0]]
        elif family == 13:
            spec=f"Return a dictionary containing each integer remainder modulo {m} for which at least {k} values occur, mapped to its occurrence count."
            body=f"    from collections import Counter\n    return {{r:c for r,c in Counter(x % {m} for x in xs).items() if c >= {k}}}"
            cases=[[],[0]*(k-1),[m]*k+[1]*(k+1),[-1]*k+[0]*k]
        elif family == 14:
            spec=f"Return all consecutive windows of length {m} as lists, retaining only windows whose maximum minus minimum is at most {k}; preserve order."
            body=f"    return [xs[i:i+{m}] for i in range(max(0,len(xs)-{m}+1)) if max(xs[i:i+{m}])-min(xs[i:i+{m}]) <= {k}]"
            cases=[[],[0]*m,[0]*(m-1)+[k],[0]*(m-1)+[k+1],[k]*(m+2)]
        elif family == 15:
            spec=f"Return a list of sums of consecutive runs of integer values satisfying x % {m} == 0 and abs(x) >= {k}. Nonqualifying elements end runs; include final run."
            body=f"    from itertools import groupby\n    return [sum(g) for ok,g in groupby(xs,lambda x:x % {m} == 0 and abs(x) >= {k}) if ok]"
            cases=[[],[0],[k*m,-k*m,1,k*m],[1,k*m,0,-k*m]]
        elif family == 16:
            spec=f"Return the count of contiguous windows of length {m} containing exactly {k} distinct integers, with no mutation of xs."
            body=f"    return sum(len(set(xs[i:i+{m}])) == {k} for i in range(max(0,len(xs)-{m}+1)))"
            # Ensure the specified count is feasible.
            k=1+k%m
            spec=f"Return the count of contiguous windows of length {m} containing exactly {k} distinct integers, with no mutation of xs."
            body=f"    return sum(len(set(xs[i:i+{m}])) == {k} for i in range(max(0,len(xs)-{m}+1)))"
            cases=[[],[0]*m,list(range(m+3)),list(range(k))+[0]*(m-k)]
        elif family == 17:
            spec=f"Return a list of values in xs that are greater than {k}, ordered by descending remainder modulo {m}; equal remainders retain their input order."
            body=f"    return sorted((x for x in xs if x > {k}), key=lambda x:-(x % {m}))"
            cases=[[],[k,k+1,k+m,k+2,k+1+m],[k+m*2,k+m,k],[-1,k+1,k+2]]
        elif family == 18:
            spec=f"Return a list of indices i (zero based) for which the prefix sum xs[0:i+1] is at least {k} and divisible by {m}; include all matching indices."
            body=f"    total=0\n    out=[]\n    for i,x in enumerate(xs):\n        total+=x\n        if total >= {k} and total % {m} == 0: out.append(i)\n    return out"
            cases=[[],[m*k,0,-m*k,m*k],[k-1,1,m,0],[m*k,-1,1]]
        else:
            spec=f"Return a new list in which each value x is replaced by x//{m} if x is divisible by {m} and abs(x) >= {k}; otherwise retain x. Preserve order and length."
            body=f"    return [x//{m} if x % {m} == 0 and abs(x) >= {k} else x for x in xs]"
            cases=[[],[0,k*m,-k*m,k*m+1,-1],[k-1,k,k+1],[m,-m,m*k]]
        if (family,spec) in extra_seen:
            continue
        extra_seen.add((family,spec))
        reference=f"def {name}(xs):\n{body}"
        ns={}
        exec(compile(reference,'<authored-oracle>','exec'),ns)
        tests=[]
        for case in cases:
            expected=ns[name](case.copy())
            tests.extend([f"original = {case!r}",f"assert {name}(original) == {expected!r}",f"assert original == {case!r}"])
        tasks.append(dict(id=f"preference/{len(tasks):04d}",family=family,
                          prompt=f"Write a complete Python function with signature `def {name}(xs):`. {spec} Return only the code.",
                          reference=reference,tests="\n".join(tests)))
    return tasks
