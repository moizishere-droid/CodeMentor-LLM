# Phase 18 · Inference pipeline

**Project** CodeMentor-LLM · **Author** Abdul Moiz

**Phase status:** Merged NF4 serving verification completed; debugging target passed.

## 1. Objective and tools

Serve validated streamed responses and distinguish cold, warm and first-text latency.

The live route is Streamlit -> authenticated FastAPI -> Modal -> merged model. The local `src.inference` helper is for offline model experiments, not an alternative API backend. The incomplete local API loader was removed.

The app accepts 1 to 2,048 prompt characters, rejects whitespace-only prompts, and defaults to 512 output tokens with a maximum of 1,024. Modal uses greedy generation. These limits constrain request size and cost; they do not ensure that a long program will fit. Character limits and token limits measure different things.

The backend now requires a completion marker and nonempty generated text before recording a successful streamed answer. It closes the upstream connection even on HTTP failure. Interrupted streams produce a failure instead of a false success. The health endpoint checks the web process; it does not run a GPU inference or prove model readiness.

## 2. Performance benchmark
Measure full first request, full warm-request latency and time to first streamed text on ten debugging prompts. Target full warm response below 4 seconds, and below the original 10-second API target. The current direct network attempt has no successful measurements. Use backend/src/evaluate_latency.py. Functional grading of the returned code uses backend/src/evaluate.py::main --hosted-only.

## 3. Key values and verification

| Setting / measure | Verified value or planned target |
| --- | --- |
| Prompt limit | 1–2,048 characters |
| Default/max generation | 512 / 1,024 tokens |
| Warm test | 10 requests planned |
| Warm full-response target | <4 s |
| Successful measured warm requests | 0; network access blocked |
| Latency claim | Not verified |

## 4. Decision rationale

| Decision | Implementation reason and evidence |
| --- | --- |
| Measure first text and full completion | Streaming feel is not equal to total latency. |
| Sequential warm requests | 10 planned; direct endpoint attempt failed due to network permission, so no latency claim. |

## 5. Merged serving verification

Load the merged artifact in NF4 double quantization with BF16 compute and the production standard coding prompt. Evaluate 30 previously unused-in-training HumanEval tasks from phase 16 and ten debugging tasks, with 512 output tokens, greedy decoding and isolated tests. This compares the actual serving configuration, which differs in prompt and quantization from the optimized adapter benchmark. It is not an isolated measure of merge degradation.

```powershell
.\.venv\Scripts\python.exe -m modal run backend/src/evaluate.py::merged_evaluation
```

## 6. Actual merged serving results

| Measure | Result |
| --- | ---: |
| HumanEval | 11/30 (36.7%) |
| Debugging | 9/10 (90%) |
| Token cap | 0/40 |
| Median HumanEval output tokens | 159.5 |
| Median debug output tokens | 29 |

The merged NF4 model with the standard production prompt passes the 8/10 debugging target. Its HumanEval score is below the DPO adapter's 13/30 with optimized prompt. Since both the prompt and quantization/merging configuration differ, this is not an isolated measurement of merge degradation. Proceed with transparent portfolio deployment; production latency subsequently verified.

## 7. Saved outputs

`backend/src/inference.py`, `backend/src/evaluate_latency.py`, `data/results/latency_results.json`, `data/results/merged_evaluation_results.json` (complete).


## 8. Controlled prompt follow-up

Evaluate the same merged NF4 weights, exact task IDs, greedy decoding and 512-token cap with the optimized prompt used in phase 16. Compare against the preserved standard-prompt results and the unmerged optimized results. Only the system prompt changes within the merged comparison; any remaining adapter-versus-merged difference is attributable to the merged/quantized configuration under these test conditions, not necessarily merge alone.

```powershell
.\.venv\Scripts\python.exe -m modal run backend/src/evaluate.py::merged_prompt_comparison
```

Results appended to the existing merged evaluation JSON; experiment completed.

| Configuration | HumanEval | Debug | Token caps | HumanEval median tokens |
| --- | ---: | ---: | ---: | ---: |
| Unmerged DPO, optimized | 13/30 (43.3%) | 10/10 | 0/40 | 136 |
| Merged NF4, standard | 11/30 (36.7%) | 9/10 | 0/40 | 159.5 |
| Merged NF4, optimized | 12/30 (40.0%) | 10/10 | 0/40 | 135 |

With the optimized prompt two previously failing questions passed and one previously passing question failed, a net gain of one. Debugging recovered to 10/10. The remaining one-question difference cannot establish statistical significance or isolate merging from post-merge quantization. The optimized prompt specifically requests Python executable code, so retain the standard general assistant prompt for broad Q&A and explanations rather than applying it indiscriminately. The standard configuration meets the deployment debugging criterion. Publish the verified model.


## 9. Language-independent prompt evaluation

The application must support explanations, debugging, code generation and translation across languages, rather than always returning Python. Evaluate a generalized system prompt on the same 40 Python benchmark tasks plus six source-language-to-Python translation tasks (Java, JavaScript, C++, C#, PHP and Go) and four JavaScript generation, debugging and translation tasks, graded in isolated Python or Node sandboxes. This is representative smoke-test coverage, not evidence of universal language support. Same merged NF4 model and 512-token budget; results pending.

```powershell
.\.venv\Scripts\python.exe -m modal run backend/src/evaluate.py::multilingual_evaluation
```


## 10. Generalized prompt results and final selection

| Benchmark | Result |
| --- | ---: |
| HumanEval | 11/30 (36.7%) |
| Debugging | 10/10 (100%) |
| JavaScript | 4/4 (100%) |
| Translation into Python | 6/6 (100%) |
| Token caps | 0/50 |

Use the exact evaluated generalized prompt in Modal and local inference settings. All six Java, JavaScript, C++, C#, PHP and Go source-translation smoke tests passed; this does not establish support for every target language. Python benchmark loses one pass compared to the Python-specific prompt, but broader scope matches product requirements. Explicit EOS/EOT stopping matches the evaluation. Local serving source updated; production redeployed and live verified.


## Live endpoint verification (14 December 2026)

10/10 warm requests succeeded and passed the debugging functional tests. Mean full response 2.9365 s, median 2.7243 s, min 2.3511 s, max 4.3531 s; 9/10 under 4 s, 10/10 under 10 s. Mean first text 1.7981 s, median 1.7495 s. Initial request 51.5640 s (startup state not independently established). Evidence: `data/results/latency_results.json`. Space source sync passed; Space README updated locally; remote Space publication and end-to-end UI verification remain pending.


## Structured prompt follow-up

The generalized prompt was observed to return concise code and occasionally omit requested explanations. A candidate mentor-style prompt asks for language-labeled fences, approach, complete code, examples, debugging cause, conceptual explanation, dialect adherence and explicit code-only handling. Evaluate the same 50 functional tasks and five representative open-ended presentation questions with the existing NF4 weights and fixed 512-token budget. Record actual answers, token counts and fenced-code presence; qualitatively inspect responses. Do not claim improved accuracy or publish the prompt until the remote evaluation completes. No retraining.


Structured prompt result: 11/30 HumanEval, 10/10 debug, 4/4 JavaScript, 6/6 translation. All five qualitative responses lacked fences. The linked-list raw answer was correctly indented and included constructors, append, to_list and example. Debugging and SQL answers omitted explanations; SQL used MySQL syntax. No evidence that the structured prompt improves general performance. Probe a separate explanation request on four code-only answers before deciding whether the extra inference is worthwhile. The original code is retained; any additional explanation must be marked as model-generated and may be inaccurate. Additional inference increases latency.


### Explanation probe decision

Four code-only responses received a separate explanation request. The linked-list explanation correctly described the classes and methods; the debugging explanation contradicted the requested empty-list behavior, the SQL explanation incorrectly described LIMIT and the one-row case, and the Java explanation introduced an irrelevant thread-safety limitation. These manual observations do not support automatically attaching a second model-generated explanation. Keep the verified generalized serving prompt and single generation pipeline. Structured display is a frontend concern; explicit explanations remain supported but imperfect.

## Conversation inference

The current question is preceded by up to four successful question/answer pairs from the authenticated account and conversation, capped at 6,000 characters. The tokenizer's chat template receives alternating user and assistant messages. The serving model and generation parameters are unchanged; earlier messages remain visible even when they fall outside this context window.
