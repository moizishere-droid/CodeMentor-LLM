# Environment setup

Use Python 3.11.9. The root `.python-version` contains only that version. Local app checks need `backend/requirements-dev.txt` plus `frontend/requirements.txt`; they do not require model weights, CUDA, torch or bitsandbytes. The Streamlit version is 1.45.1.

GPU experiments additionally use the pinned training dependencies in `backend/requirements.txt`. The original training ran on Colab T4, where 5,000 examples and three SFT epochs were practical resource limits. The quantized compute type now selects BF16 only when the GPU reports support; otherwise it uses FP16.

`backend/src/config.py` is the current training configuration. `backend/src/settings.py` supplies inference defaults without importing the GPU stack. The obsolete YAML configuration has been removed.
