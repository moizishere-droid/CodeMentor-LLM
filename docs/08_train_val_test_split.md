# Phase 08 — Train / Val / Test Split & Dataset Versioning

## Split Strategy
- Train : 80%
- Val   : 10%
- Test  : 10%
- Seed  : 42 (fixed for reproducibility)

## Split Results
- Train      : 15,219 samples (80%)
- Validation :  1,902 samples (10%)
- Test       :  1,903 samples (10%)
- Total      : 19,024 samples

## Split Method
- Step 1: Split full dataset into 80% train and 20% temp
- Step 2: Split 20% temp into 10% val and 10% test
- Used HuggingFace train_test_split() with seed=42

## Dataset Storage
- HuggingFace Hub: Abdulmoiz123/codementor-llm-splits
- Locally: data/processed/

## Key Decisions
- Fixed seed 42 for reproducibility
- Random splitting was used; having one text column does not rule out topic-aware splitting. The local review found no repeated prompts within or across the saved splits.
- All splits pushed to HuggingFace Hub for versioning
- Test split will be used for final evaluation only