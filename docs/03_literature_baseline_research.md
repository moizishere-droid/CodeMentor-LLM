# Phase 03 · Literature & Baseline Research

**Project** CodeMentor-LLM · **Author** Abdul Moiz

**Phase status:** Prompt-only and functional benchmark completed.

## 1. Objective and tools

Measure base and prompt-only alternatives before candidate adoption.

## 2. Model Tested
- Model: [Llama 3.2 3B Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct)
- Base revision: `0cb88a4f764b7a12671c53f0838cd831a0843b95`
- GPU: Modal A10G; NF4 4-bit, double quantization, BF16 compute.
- Rationale: instruction-tuned starting point plus parameter-efficient adaptation fits available resources. The experiment does not establish superiority over larger models.

## 3. Literature and alternative approaches
- [LoRA](https://arxiv.org/abs/2106.09685): low-rank updates instead of full-weight training.
- [QLoRA](https://arxiv.org/abs/2305.14314): backpropagation through frozen quantized base weights into adapters.
- [DPO](https://arxiv.org/abs/2305.18290): optimize pairwise preferences against a reference policy.
- [HumanEval](https://github.com/openai/human-eval): measure executable code correctness.
- Prompt engineering changes guidance at inference without changing weights, so it is tested before choosing training.

## 4. Baseline Test
13 December 2026: 50 HumanEval tasks (seed 42), ten project debugging tasks, one greedy generation per task, same base, quantization and 512-token budget. The diagnostic checkpoints used standard prompts; prompt-only used the optimized prompt without loading active adapter weights. 240 responses were generated and functionally graded in isolated bounded CPU sandboxes without credentials or external network.

### Standard system prompt
> You are a helpful coding assistant. Answer coding questions clearly and concisely with working code examples.

### Optimized system prompt
```text
You are a careful Python engineer. Read the exact function signature and requirements. Consider empty inputs, boundary cases and duplicates when relevant. Preserve the required API. Choose a simple correct algorithm and check it mentally before answering. Return one complete executable Python solution, without prose outside the code. For example, if asked to define is_positive(n), return:
def is_positive(n):
    return n > 0
```

The optimized instructions enforce the required signature, edge-case reasoning, a concise executable answer and a format example. This tests the combined prompt strategy, not the independent effect of each element.

## 5. Results

| Approach | HumanEval Pass@1 | Debugging pass | Reached 512-token cap |
|---|---:|---:|---:|
| Base | 27/50 (54%) | 10/10 | 1/60 |
| Prompt-only | 29/50 (58%) | 9/10 | 1/60 |
| SFT diagnostic checkpoint | 16/50 (32%) | 10/10 | 60/60 |
| DPO diagnostic checkpoint | 8/50 (16%) | 7/10 | 60/60 |

Pass@1 = number of tasks passing all tests / number evaluated, with one generated answer per task. Prompt-only beat the standard base by 4 percentage points (two tasks), but base solved one more debugging task. The sample is limited and the result does not establish statistical superiority.

## 6. Strengths and weaknesses
- Prompt-only is the strongest measured HumanEval baseline; requires neither training nor checkpoint management.
- Standard base is competitive and tied with diagnostic SFT on debugging (10/10).
- Diagnostic adapters frequently repeated or truncated output; all reached the 512-token cap.
- Higher similarity to reference text does not establish executable correctness.

## 7. Why consider fine-tuning?
The evidence does not yet justify adopting an adapted model. The objective is to see whether task-aligned training can improve coding correctness and output completion, not assume it will. Phase 13's generation diagnosis reproduced loss masking of 24/24 genuine EOT labels and showed decoding changes alone did not recover adapted performance. Phase 11 uses assistant-only labels that preserve genuine EOT and phase 13 will evaluate the resulting candidate versus prompt-only. Retain prompt-only if adaptation cannot add measurable value.

## 8. Reproducibility and Model Decision
- Dataset revision: `7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544`
- Task hash: `615529cf2575b7cd4ecdc013d490f6530818b96fc89a4684935858e50963d700`
- Full task IDs, prompts, predictions, grades, configuration and checkpoint revisions: `data/results/baseline_results.json`.
- Evaluation implementation: `backend/src/evaluate.py`; debugger cases: `backend/src/evaluation_tasks.py`.
- Reproduction command: `python -m modal run backend/src/evaluate.py::main --samples 50 --resume`.
- Decision: use Llama 3.2 3B Instruct for a fair common base; select the final approach only after functional evaluation of the SFT and, if justified, DPO candidates.

## 9. Key values and verification

| Setting / measure | Verified value or planned target |
| --- | --- |
| HumanEval tasks | 50 |
| Debug tasks | 10 |
| Generations | 240 |
| Seed | 42 |
| Output cap | 512 tokens |
| Prompt-only Pass@1 | 29/50 (58%) |

## 10. Decision rationale

| Decision | Implementation reason and evidence |
| --- | --- |
| Same task IDs and token budget | Controls task selection and generation limits across 240 responses. |
| Prompt-only first | 58% vs base 54%; no training cost or weight change. |
| Keep adaptation hypothesis testable | Diagnostic SFT 32% and DPO 16%; no evidence of final superiority. |

## 11. Saved outputs

`backend/src/evaluate.py`, `data/results/baseline_results.json`.
