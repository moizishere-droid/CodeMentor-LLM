# Streamlit frontend

The current frontend uses Streamlit 1.45.1. It has login and signup screens, a coding workspace, private request history, search, date and starred filters, response selection, and appearance/navigation controls. It requests 512 output tokens without a token slider and renders streamed responses incrementally.

The server sends the authenticated bearer token to FastAPI. Empty questions are rejected locally; failed, empty and interrupted streams are shown as errors. History belongs to the current account. Browser drafts survive navigation, and logout revokes the server session. Password recovery is not configured and the UI says so.

`frontend/app.py` and `frontend/ui` are the canonical source. `python scripts/sync_space.py` updates the equivalent deployment files; `--check` reports differences. The package copy is required by the Space Docker build, and tests check that it matches. The full old pre-account UI implementation was removed from its notebook.

For local use, start the API on port 8000 and run `streamlit run app.py --server.port 8501` from frontend. Docker Compose maps host port 8501 to frontend container port 7861. The combined Space exposes Streamlit on 7860 and uses FastAPI on internal port 8000.
