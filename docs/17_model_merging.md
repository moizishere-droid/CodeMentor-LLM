# Model merging and export

Load the unquantized Llama-3.2-3B-Instruct base, load the selected trained policy adapter, and use `merge_and_unload(safe_merge=True)`. Export the resulting model and tokenizer together. Quantization is applied later when Modal loads the merged model for inference. This avoids merging directly into 4-bit base weights.

An unquantized merge needs more memory than the original quantized workflow. If the available environment cannot hold it, use an adequate CPU/GPU machine for this step rather than publishing an incomplete artifact. No merge or weight upload was performed during the code review. The existing deployed merged repository remains the recorded experiment model.
