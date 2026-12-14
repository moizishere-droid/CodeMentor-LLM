# Phase 02 · Environment Setup

**Project** CodeMentor-LLM · **Author** Abdul Moiz

**Phase status:** GPU execution moved to Modal A10G; dependencies and preflight recorded.

## 1. Objective and tools

Separate local app and GPU environments for reproducible execution.

## 2. Local software environment
- Python 3.11.9, pinned by `.python-version`.
- Local IDE: VS Code; PowerShell commands run from repository root.
- Separate lightweight API/UI dependencies; no CUDA or model weights required for application tests.
- Streamlit 1.45.1, FastAPI, pytest and httpx. Environment values belong in `.env`, based on `.env.example`; do not commit secrets.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m pytest backend/tests frontend/tests/test_workspace.py -q
```

## 3. GPU training and evaluation environment
Use Modal A10G rather than the limited Colab T4 allocation. The actual A10G capacity measured 22.08 GiB usable. GPU training and evaluation are separate from the local app environment.

| Dependency | Pinned version in Modal image |
|---|---|
| Python | 3.11 |
| torch | 2.6.0 |
| transformers | 4.49.0 |
| peft | 0.14.0 |
| bitsandbytes | 0.45.3 |
| accelerate | 1.5.1 |
| datasets | 3.3.2 |
| huggingface-hub | 0.29.3 |
| safetensors | 0.5.3 |

NF4 double quantization + BF16 compute reduce base-weight memory. Local shared config chooses BF16 only on supported GPU hardware; otherwise FP16.

## 4. Modal setup
Authenticate with `modal setup` if not already connected. Configure the project's existing `huggingface-secret` securely. No credentials are printed or stored in reports. Model/preference experiments and production serving use separate entrypoints; checkpoints persist in a Modal Volume.

## 5. Feasibility evidence
Microbatch four exceeded GPU memory in backward; microbatch two and accumulation eight maintain effective batch 16. Preflight passed at 12.16 GiB reserved, 10.97 GiB allocated, with two optimizer updates and validation. The full dataset's encoded training examples and validation examples were eligible. See phase 09 for the detailed measured capacity and phase 11 for training.

## 6. Verification
Local tests: 85 passed, one third-party deprecation warning. The local environment's outbound network restriction blocked a direct hosted latency measurement; this is not evidence of an endpoint defect.

Evidence: `backend/src/train_sft.py`, `backend/src/evaluate.py`, `backend/src/settings.py`, `data/results/sft_preflight.json`, `data/results/latency_results.json`.

## 7. Key values and verification

| Setting / measure | Verified value or planned target |
| --- | --- |
| Local Python | 3.11.9 |
| GPU | A10G, 22.08 GiB measured capacity |
| Peak reserved | 12.16 GiB |
| Application tests | 85 passed |

## 8. Decision rationale

| Decision | Implementation reason and evidence |
| --- | --- |
| Modal A10G for GPU work | 22.08 GiB measured; preflight passed at 12.16 GiB reserved. |
| Lightweight local app environment | 85 tests run without downloading model weights. |
| Pinned versions and secrets | Repeatable environments and safe credential handling. |

## 9. Saved outputs

`requirements-dev.txt`, `backend/src/train_sft.py`, `data/results/sft_preflight.json`.

## Dependency layout

- `requirements.txt`: CPU application runtime shared by local Docker builds.
- `requirements-dev.txt`: runtime plus testing and Modal CLI.
- `requirements-ml.txt`: optional local GPU/notebook stack. Modal images retain pinned remote dependencies.
- `hf-combined/requirements.txt`: self-contained Space runtime, identical to root runtime.
