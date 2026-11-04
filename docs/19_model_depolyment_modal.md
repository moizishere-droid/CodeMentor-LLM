# Modal deployment

`backend/src/modal_app.py` defines the codementor-llm app, an A10G GPU class, model initialization, synchronous generation and streamed generation. The endpoint validates the prompt before invoking the GPU. Generation uses the existing merged Hub model in 4-bit NF4, double quantization and BF16 computation on A10G, with greedy decoding.

The model loads once per container startup. A cold request may include startup and download time; the web health endpoint does not measure this. Modal's huggingface-secret must provide any token needed to access model assets. Deploying the code does not retrain or replace the Hub weights.

Use `modal deploy backend/src/modal_app.py` from the project root after signing into the intended Modal account. See the ordered publishing commands in 24_deployment.md. This review did not deploy or send a billable inference request.
