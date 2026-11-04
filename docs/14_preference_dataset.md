# Preference dataset construction

The saved experiment contains 200 string-valued prompt/chosen/rejected pairs from the training split. Its original rule marked SFT responses as chosen and base responses as rejected. That is a model-identity heuristic, not an independent assessment of correctness, and may teach style preferences or reinforce errors.

The current builder generates two candidates, extracts response text from the inference result dictionary, skips failures/empty/identical answers and restores the adapter after base generation. It requires a reviewer callback to rank the candidates or abstain. The reviewer can prefer either model. Future preference data should use explicit criteria: correctness, passing task tests, completeness and explanation quality. Generated code must be checked in an isolated environment.

The existing 200 pairs were retained as experiment evidence, not silently relabelled. No new reviewed dataset or model weights were produced. Training from these original pairs remains an exploratory experiment with weak labels.

The current DPO loader converts validated string pairs into system/user/assistant conversations. TRL applies the tokenizer chat template, matching the SFT prompt structure. Invalid or identical pairs fail validation. All 200 saved local pairs pass this structural check; their preference quality still needs review.
