# DPO training

The completed experiment used 200 preference pairs, one epoch, beta 0.1, learning rate 5e-5, batch size 4 and accumulation 4. These choices limited the workload on Colab T4. They were not selected through a controlled hyperparameter search. The previously recorded loss 0.0056 does not by itself demonstrate better coding ability.

The corrected source prepares the quantized base for training, loads the SFT adapter as the trainable policy and loads a second frozen SFT copy named reference. DPOConfig explicitly selects those two adapters. This makes the reference the SFT model rather than the adapter-disabled base model. Only the policy adapter is exported.

This follows the multiple-adapter approach in the [TRL 0.15.2 DPO documentation](https://huggingface.co/docs/trl/v0.15.2/dpo_trainer). The new GPU setup has contract tests using recording doubles but has not been trained on a GPU in this review. Review the original identity-labelled preference data before a future training run.

The current DPO loader converts validated string pairs into system/user/assistant conversations. TRL applies the tokenizer chat template, matching the SFT prompt structure. Invalid or identical pairs fail validation. All 200 saved local pairs pass this structural check; their preference quality still needs review.
