# Phase 00 · Project Workflow & Architecture

**Project** CodeMentor-LLM · **Author** Abdul Moiz

**Phase status:** Workflow documented with the prompt-only decision gate.

## 1. Objective and tools

Document complete project flow, comparison gates and deployment architecture.

## 2. End-to-end workflow

```mermaid
flowchart TD
    A["01 Problem framing: coding assistant and success criteria"] --> B["02 Environment setup: local CPU + Modal A10G"]
    B --> C["03 Research: base vs prompt-only functional baseline"]
    C --> D["04–08 Dataset collection, formatting, cleaning, EDA, split"]
    D --> E["09–10 NF4 quantization, LoRA, memory preflight"]
    E --> F["11–12 SFT training and checkpoint tracking"]
    F --> G["13 Evaluate SFT against prompt-only"]
    G --> H{"Does adaptation provide sufficient value?"}
    H -->|Yes| I["14–15 Preference dataset and DPO"]
    H -->|No| J["Investigate failures or retain prompt-only"]
    I --> K["16 Compare DPO, SFT and baseline"]
    J --> K
    K --> L["17 Select and merge verified model, if applicable"]
    L --> M["18–19 Inference and Modal deployment"]
    M --> N["20–21 FastAPI and Streamlit"]
    N --> O["22–24 Testing, CI/CD and release"]
```

## 3. Architecture

Training pipeline: CodeAlpaca -> role-aware chat formatting -> 80/10/10 split -> frozen 4-bit Llama base + LoRA -> candidate validation -> preference optimization only if justified.

Serving pipeline: browser -> Streamlit -> authenticated FastAPI -> Modal GPU inference -> selected model. SQLite maintains private user accounts, sessions and grouped conversation history. FastAPI supplies recent successful turns to Modal for follow-up context. The test sandbox is separate from the user app and runs generated code only during evaluation.

## 4. Phase status and evidence

| Phase | Outcome |
|---|---|
| 01–03 | Scope, environment, baseline evaluated; prompt-only wins HumanEval at 29/50 (58%). |
| 04–08 | 19,024 structurally audited records, fixed seed-42 splits. |
| 09–10 | A10G preflight passed, effective batch 16. |
| 11–13 | SFT training and checkpoint evaluation complete. Epoch 2: 46% HumanEval, 10/10 debug; prompt-only remains stronger at 58%. |
| 14–16 | 166 preference pairs; DPO trained and selected for portfolio deployment. |
| 17–24 | Merged DPO published and live Modal endpoint verified; Space startup and GitHub publication pending. |

Every phase uses the original report and notebook order. Design decisions are supported by the saved JSON evidence; measured baseline outcomes are not final training results.

## 5. Key values and verification

| Setting / measure | Verified value or planned target |
| --- | --- |
| Workflow | 24 numbered implementation phases plus phase 00 |
| Prompt-only gate | 29/50 HumanEval; compare before model adoption |
| Training | 15,219 training examples; 3 SFT epochs planned |
| Release | Model published; Modal live verification passed |

## 6. Decision rationale

| Decision | Implementation reason and evidence |
| --- | --- |
| Prompt-only comparison before adoption | Provides a non-training alternative and measurable baseline; 29/50 passed. |
| Separate training and serving | No production weights replaced until checkpoint verified. |

## 7. Saved outputs

`README.md`, `phase reports`, `data/results/baseline_results.json`.
