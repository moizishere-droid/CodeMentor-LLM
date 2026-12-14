# Phase 01 · Problem Framing & Project Scoping

**Project** CodeMentor-LLM · **Author** Abdul Moiz

**Phase status:** Scope retained; functional benchmarking and live latency measured.

## 1. Objective and tools

Define coding assistant scope and measurable success criteria.

## 2. Project Name
CodeMentor-LLM

## 3. Base Model
meta-llama/Llama-3.2-3B-Instruct. A small pretrained instruction-tuned model suitable for testing parameter-efficient adaptation within available GPU resources.

## 4. Task
General coding Q&A: explain concepts/code, debug errors, write working functions and snippets, primarily Python and JavaScript.

## 5. Problem Statement
Developers need clear explanations, debugging assistance and working code quickly. A fluent answer is not necessarily executable or correct. The project measures whether adaptation improves functional correctness and response quality beyond an already capable base model.

## 6. Alternatives and training plan
1. **Base:** standard coding system prompt, no parameter updates.
2. **Prompt-only:** optimized instructions and a short example without changing model weights. Cheap, reversible and a mandatory comparison.
3. **SFT:** QLoRA on CodeAlpaca to teach desired instruction-response behavior.
4. **DPO:** preference optimization from the selected SFT policy to improve quality where independently verified chosen/rejected responses are available.

Fine-tuning is a hypothesis, not a guaranteed improvement. Phase 03 measured 54% HumanEval Pass@1 for base and 58% for prompt-only; the diagnostic adapters scored 32% and 16%. These results motivate improving the training objective and comparing again, not claiming that fine-tuning has already won.

## 7. Success Metrics

| Criterion | Target or assessment |
|---|---|
| Functional coding correctness | Beat prompt-only on equal tasks and inference budget; verify on fresh held-out tasks. |
| Debugging | At least 8/10 project debugging prompts pass. |
| ROUGE-L/BERTScore F1 | Secondary reference similarity metrics; not a substitute for executing tests. |
| Termination | Complete responses, correct stopping, report frequency of token-cap saturation. |
| Warm latency | Target full response below 4 seconds; original API target below 10 seconds. Report first-text and full-response separately. |
| Reproducibility | Pinned model/dataset, recorded configuration, reproducible app setup and tests. |
| Application | Authenticated streaming, private history, failure handling and deployment verification. |

## 8. Datasets
- Primary: sahil2801/CodeAlpaca-20k (CC BY 4.0 as listed on its dataset card); good for basic/intermediate instructions, limited real-world debugging and complex production code coverage.
- Backup: iamtarun/python_code_instructions_18k_alpaca; licensing must be verified before use.
- Preferences: training-only prompts, independently evaluated candidates; reject ties and uncertain labels.
- HumanEval: separate functional coding benchmark; never use its evaluation prompts to construct preference pairs.

## 9. Scope
**In scope:** Python, JavaScript, general coding support, REST API, Streamlit, Docker, authenticated private history and multi-turn conversations with bounded model context. Functional benchmark currently tests Python; no measured JavaScript benchmark claim.

**Out of scope:** real-time execution of user-generated code in the app, unbounded model context, proprietary training code and production-level correctness guarantees.

## 10. Evidence
`data/results/baseline_results.json`, `docs/03_literature_baseline_research.md`, `docs/13_sft_evaluation.md`, `docs/22_testing.md`.

## 11. Key values and verification

| Setting / measure | Verified value or planned target |
| --- | --- |
| Base model | Llama 3.2 3B Instruct |
| HumanEval target | Exceed prompt-only 58% on common tasks; verify held-out |
| Debug target | ≥8/10 |
| Warm response target | <4 seconds; not verified |

## 12. Decision rationale

| Decision | Implementation reason and evidence |
| --- | --- |
| Functional Pass@1 over similarity alone | Code may overlap references yet fail execution; debug target 8/10. |
| Warm and cold latency separately | First request can include model startup; warm target <4 s is not yet verified. |

## 13. Saved outputs

`data/results/baseline_results.json`.
