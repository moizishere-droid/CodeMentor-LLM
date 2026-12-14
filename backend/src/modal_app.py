"""
Modal deployment for CodeMentor-LLM
Serves fine-tuned Llama-3.2-3B-Instruct on serverless GPU.
"""

import modal
import traceback

app = modal.App("codementor-llm")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "transformers==4.49.0",
        "peft==0.14.0",
        "bitsandbytes==0.45.3",
        "accelerate==1.5.1",
        "torch==2.6.0",
        "huggingface-hub",
        "safetensors",
        "fastapi[standard]",
    )
)

MERGED_MODEL_ID = "Abdulmoiz123/codementor-llm-merged"
MERGED_MODEL_REVISION = "3f98b19141b7a5492fd70e3efeb617d822160cb6"

SYSTEM_PROMPT = 'You are a careful software engineer and coding assistant. Identify the requested programming language and preserve exact signatures, APIs, requirements, and behavior. Consider empty inputs, boundary cases, duplicates and errors where relevant. Choose a simple correct algorithm and check it mentally. When asked for code, provide one complete executable solution in the requested language. When translating code, preserve functionality in the requested target language. Return only code when requested; otherwise give concise explanations and relevant examples. If no target language is specified, infer it from the request or ask for clarification when necessary.'


@app.cls(
    image=image,
    gpu="A10G",
    timeout=120,
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
class CodeMentorModel:

    @modal.enter()
    def load_model(self):
        """Load the model once when the container starts."""
        import torch
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
        )

        print(f"Loading model {MERGED_MODEL_ID} at revision {MERGED_MODEL_REVISION}...")

        try:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            self.tokenizer = AutoTokenizer.from_pretrained(MERGED_MODEL_ID, revision=MERGED_MODEL_REVISION)
            self.tokenizer.pad_token = self.tokenizer.eos_token

            self.model = AutoModelForCausalLM.from_pretrained(
                MERGED_MODEL_ID,
                revision=MERGED_MODEL_REVISION,
                quantization_config=quantization_config,
                device_map="auto",
                torch_dtype=torch.bfloat16,
            )
            self.model.eval()
            native_eos = self.model.generation_config.eos_token_id
            native_eos = native_eos if isinstance(native_eos, list) else [native_eos] if native_eos is not None else []
            self.eos_ids = sorted(set(native_eos + [self.tokenizer.eos_token_id,
                self.tokenizer.convert_tokens_to_ids("<|eot_id|>")]))

            print("Model loaded successfully")
        except Exception:
            print("Model startup failed:")
            traceback.print_exc()
            raise

    @modal.method()
    def generate(self, prompt: str, max_new_tokens: int = 512, history=None) -> dict:
        """Generate a response for a coding prompt."""
        import time
        import torch

        if not prompt or not prompt.strip():
            return {
                "response": "Input cannot be empty",
                "latency_ms": 0,
                "success": False,
            }

        try:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                *(history or []),
                {"role": "user", "content": prompt},
            ]

            inputs = self.tokenizer.apply_chat_template(
                messages,
                return_tensors="pt",
                add_generation_prompt=True,
            ).to("cuda")

            start_time = time.time()

            with torch.inference_mode():
                outputs = self.model.generate(
                    inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.eos_ids,
                )

            latency_ms = (time.time() - start_time) * 1000

            response = self.tokenizer.decode(
                outputs[0][inputs.shape[-1]:],
                skip_special_tokens=True,
            ).strip()

            return {
                "response": response,
                "latency_ms": round(latency_ms, 2),
                "success": True,
            }

        except Exception as e:
            print("Generation failed:")
            traceback.print_exc()
            return {
                "response": f"Error: {str(e)}",
                "latency_ms": 0,
                "success": False,
            }

    @modal.method()
    def generate_stream(self, prompt: str, max_new_tokens: int = 512, history=None):
        """Yield generated text as it becomes available."""
        import threading
        import torch
        from transformers import TextIteratorStreamer

        if not prompt or not prompt.strip():
            raise ValueError("Input cannot be empty")

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            *(history or []),
            {"role": "user", "content": prompt},
        ]
        inputs = self.tokenizer.apply_chat_template(
            messages,
            return_tensors="pt",
            add_generation_prompt=True,
        ).to("cuda")
        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )
        errors = []

        def run_generation():
            try:
                with torch.inference_mode():
                    self.model.generate(
                        inputs,
                        streamer=streamer,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        use_cache=True,
                        pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.eos_ids,
                    )
            except Exception as exc:
                errors.append(exc)
                streamer.end()

        worker = threading.Thread(target=run_generation, daemon=True)
        worker.start()
        for text_chunk in streamer:
            if text_chunk:
                yield text_chunk
        worker.join()
        if errors:
            raise errors[0]


model = CodeMentorModel()


@app.function(image=image)
@modal.fastapi_endpoint(method="POST")
def generate_endpoint(item: dict) -> dict:
    from fastapi import HTTPException
    prompt = item.get("prompt", "")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 2048:
        raise HTTPException(status_code=422, detail="Prompt must contain 1 to 2048 characters and cannot be blank")
    history=item.get("history", [])
    if not isinstance(history,list) or len(history)>8 or len(history)%2 or any(
        not isinstance(x,dict) or x.get("role")!=("user" if i%2==0 else "assistant")
        or not isinstance(x.get("content"),str) for i,x in enumerate(history)
    ) or sum(len(x["content"]) for x in history)>6000:
        raise HTTPException(status_code=422,detail="Invalid conversation history")
    # Match the existing FastAPI schema's 1024-token maximum for longer answers.
    try:
        requested_tokens = int(item.get("max_new_tokens", 512))
    except (TypeError, ValueError):
        requested_tokens = 512

    max_new_tokens = max(1, min(requested_tokens, 1024))

    if item.get("stream"):
        import json
        from fastapi.responses import StreamingResponse

        def event_stream():
            try:
                for text_chunk in model.generate_stream.remote_gen(
                    item.get("prompt", ""), max_new_tokens, *([history] if history else [])
                ):
                    yield f"data: {json.dumps({'token': text_chunk})}\n\n"
            except Exception as exc:
                yield f"data: {json.dumps({'error': str(exc)})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return model.generate.remote(
        item.get("prompt", ""),
        max_new_tokens,
        *([history] if history else []),
    )
