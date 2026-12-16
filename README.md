# CodeMentor LLM

A coding-assistant demonstration using Llama 3.2 3B Instruct, QLoRA SFT, preference optimization and an authenticated streamed web application.

## Project workflow

CodeAlpaca data -> verified splits -> assistant-only QLoRA SFT -> checkpoint selection -> executable-test-based preference construction -> DPO -> BF16 merge -> NF4 GPU inference -> authenticated web application.

| Stage | Result |
| --- | --- |
| Source / splits | 20,022 raw; 19,024 cleaned; 15,219 train / 1,902 validation / 1,903 test |
| SFT | Three epochs on Modal A10G; epoch 2 selected, validation loss 0.5491 |
| DPO | 166 verified preference pairs; 133 train / 33 validation; one configured epoch |
| DPO validation | 0.2327 loss, 32/33 preference accuracy (not coding accuracy) |
| BF16 merge | 6.44 GB, 3/3 top-token agreement on limited probes |
| Production | NF4 merged model, generalized language-independent prompt |

### Functional comparison

| Approach | Original HumanEval (50) | Fresh HumanEval (30) | Original debugging (10) |
| --- | ---: | ---: | ---: |
| Base | 54% | 50% | 10/10 |
| Prompt-only | 58% | 50% | 9/10 |
| SFT epoch 2 | 46% | 43.3% | 10/10 |
| DPO | 48% | 43.3% | 10/10 |

The merged NF4 model with the generalized prompt achieved 11/30 HumanEval, 10/10 debugging, 6/6 source-language-to-Python translations and 4/4 JavaScript smoke tests. It does not beat prompt-only on HumanEval. The aim is a transparent portfolio demonstration of training, evaluation and deployment, not universal language support or state-of-the-art performance.

### Live Modal verification

| Metric | Measured |
| --- | ---: |
| Successful sequential warm requests | 10/10 |
| Functional debugging | 10/10 |
| Mean full response | 2.94 s |
| Median full response | 2.72 s |
| Mean first streamed text | 1.80 s |
| Under 4 s | 9/10 |
| Initial request | 51.56 s |

The initial request may include startup; container identity was not measured. See numbered reports in `docs/` and actual JSON results in `data/results/`.

## Architecture

Browser -> Streamlit -> authenticated FastAPI -> Modal A10G -> merged NF4 weights from Hugging Face. SQLite stores accounts, expiring sessions and private conversation history. The workspace supports sequential follow-ups, grouped request logs, and resuming earlier chats. Recent model context is capped at four successful pairs and 6,000 characters. `backend/api` and `frontend` are canonical app source; `hf-combined` is the synchronized Space package.

- App: https://huggingface.co/spaces/Abdulmoiz123/codementor-llm-combined
- SFT: https://huggingface.co/Abdulmoiz123/codementor-llm-sft
- DPO: https://huggingface.co/Abdulmoiz123/codementor-llm-dpo
- Merged: https://huggingface.co/Abdulmoiz123/codementor-llm-merged
- Base: https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct

The production serving code pins the verified merged model revision. Live frontend code-block formatting, contextual follow-ups, grouped history and chat resumption were verified after the Space update; 96 local regression tests passed. Training, evaluation and publication commands are documented phase by phase.

## Dependency setup

- `requirements.txt`: shared CPU application runtime (FastAPI and Streamlit).
- `requirements-dev.txt`: runtime, tests, static checks and Modal CLI.
- `requirements-ml.txt`: optional local ML and notebook dependencies.
- `hf-combined/requirements.txt`: independent Space runtime, synchronized with the root manifest.

## Local application setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
Copy-Item .env.example .env
python -m pytest backend/tests frontend/tests/test_workspace.py -q
```

From backend run `python -m uvicorn api.main:app --port 8000`; from frontend run `python -m streamlit run app.py --server.port 8501`. Docker Compose also supports the local app. Use durable SQLite-compatible storage for hosted persistence. Never commit credentials or account databases.

Dataset: [sahil2801/CodeAlpaca-20k](https://huggingface.co/datasets/sahil2801/CodeAlpaca-20k), CC BY 4.0 as listed on the card. The Llama model has its own terms.
