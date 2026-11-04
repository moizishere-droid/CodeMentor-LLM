# Inference pipeline

The live route is Streamlit -> authenticated FastAPI -> Modal -> merged model. The local `src.inference` helper is for offline model experiments, not an alternative API backend. The incomplete local API loader was removed.

The app accepts 1 to 2,048 prompt characters, rejects whitespace-only prompts, and defaults to 512 output tokens with a maximum of 1,024. Modal uses greedy generation. These limits constrain request size and cost; they do not ensure that a long program will fit. Character limits and token limits measure different things.

The backend now requires a completion marker and nonempty generated text before recording a successful streamed answer. It closes the upstream connection even on HTTP failure. Interrupted streams produce a failure instead of a false success. The health endpoint checks the web process; it does not run a GPU inference or prove model readiness.
