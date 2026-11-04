# CodeMentor LLM

A coding-assistant demonstration built around Llama-3.2-3B-Instruct, QLoRA supervised fine-tuning (SFT), and a small Direct Preference Optimization (DPO) experiment. The app provides accounts, streamed answers and private searchable history.

## Current architecture

Browser -> Streamlit and FastAPI in the combined Hugging Face Space -> Modal A10G inference -> merged model on Hugging Face Hub. SQLite stores accounts, expiring sessions and per-user response history. `backend/api` and `frontend` are the canonical app source; `hf-combined` is the synchronized deployment package and a Git submodule.

- App: https://huggingface.co/spaces/Abdulmoiz123/codementor-llm-combined
- Model: https://huggingface.co/Abdulmoiz123/codementor-llm-merged
- Base model: meta-llama/Llama-3.2-3B-Instruct

## What was actually trained

The primary dataset has 20,022 records; cleaning retained 19,024. Saved splits contain 15,219 training, 1,902 validation and 1,903 test records. SFT used 5,000 training examples for three epochs because of Colab T4 memory and runtime limits. DPO used 200 preference pairs for one epoch. The current SFT source samples 500 validation examples. These are practical resource choices, not proven optimal settings.

The existing 50-example three-way comparison records ROUGE-L of 0.1807 / 0.2004 / 0.2077 and BERTScore F1 of 0.8385 / 0.8504 / 0.8491 for base / SFT / DPO. These are historical similarity scores, not code correctness percentages or fresh evaluation of this review. The original preference labels were assigned by model identity and need independent review before strong quality claims.

## Workflow

Experiment and check changes in notebooks, export the verified implementation to source, then document it. `notebooks/25_project_improvements.ipynb` records the CPU verification and source export. Phase notebooks contain the current implementations. GPU training was not rerun during the code review. The deployed weights remain unchanged.

## Local setup in PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r backend/requirements-dev.txt -r frontend/requirements.txt
Copy-Item .env.example .env
python -m pytest backend/tests frontend/tests/test_workspace.py -q
```

From a terminal in `backend`, run `python -m uvicorn api.main:app --port 8000`. From another terminal in `frontend`, run `python -m streamlit run app.py --server.port 8501`. Both app directories read the root `.env`. Use `docker compose up --build` for the container setup.

For GPU experiments, install `backend/requirements.txt` in the GPU environment. From `backend`, use `python -m src.train_sft`, `python -m src.train_dpo`, `python -m src.evaluate` and `python -m src.merge_model`. Training and merging can publish artifacts. They are not needed for an app-only update.

## Configuration and deployment

`backend/src/config.py` is the training configuration; `backend/src/settings.py` holds lightweight inference defaults. `.env.example` lists app settings. The API uses Modal; the incomplete local-model API implementation has been removed. The combined Space exposes Streamlit on port 7860 and keeps FastAPI on internal port 8000.

Use `docs/24_deployment.md` for publication commands and `docs/25_review.md` for changes, verification and remaining limitations. Durable SQLite-compatible storage is necessary to retain Space accounts and history across rebuilds. Never publish `.env` or an account database.

## Data attribution and model terms

The primary dataset is [sahil2801/CodeAlpaca-20k](https://huggingface.co/datasets/sahil2801/CodeAlpaca-20k), whose card lists CC BY 4.0. Its data and the Llama model have their own terms; they are not relicensed by this repository. The Python instructions dataset was downloaded as a backup and was not part of the recorded SFT training data. No standalone project code license file is supplied.
