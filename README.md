# Mini-PaDeLLM-NER
Reproducing the PaDeLLM-NER paper, implementing a lightweight version optimized for free cloud GPUs.


## Goal

Reproduce the core PaDeLLM-NER pipeline at a scale feasible using free GPU resources.

## Planned scope

- Task: English Named Entity Recognition
- Dataset: CoNLL2003 English subset
- Base model: TinyLlama-1.1B-Chat-v1.0
- Fine-tuning: LoRA (r = 8)
- Inference: Two-step parallel decoding
- Serving: FastAPI and Docker (not done yet)
- Metrics: Entity-level precision, recall, F1, latency, and speedup


## What is not being reproduced

- Exact paper F1 scores
- Full-scale training
- 7B-parameter model experiments
- Chinese-language experiments

## Results summary

All models are TinyLlama-1.1B-Chat-v1.0 with LoRA (r = 8), trained on the
full CoNLL-2003 training split for 2 epochs.

### Dev set (3,250 sentences)

| Method | Precision | Recall | F1 | Count match |
|---|---|---|---|---|
| AutoReg-Struct | 94.46 | 92.46 | **93.45** | 95.1% |
| PaDeLLM | 93.55 | 90.49 | **91.99** | 92.4% |
| PaDeLLM (joint, paper format) | 94.47 | 93.35 | **93.91** | 94.2% |
| PaDeLLM (joint, loss on `<mention n>` masked) | 94.39 | 92.93 | **93.66** | 93.7% |
| OneStep | 95.12 | 94.75 | **94.93** | 93.4% |

### Latency (first 200 dev sentences, Colab T4, mean of 3 runs, all in one session)

| Method | F1 | Latency (ms / sentence) | Speedup vs AutoReg |
|---|---|---|---|
| AutoReg-Struct | 96.56 | 1288.5 ± 6.5 | 1.00× |
| PaDeLLM-Batch | 93.25 | 354.4 ± 2.6 | **3.64×** |
| PaDeLLM-Multi | 93.25 | 251.6 ± 5.1 | **5.12×** |
| OneStep-Batch | 95.79 | 360.0 ± 1.5 | **3.58×** |
| OneStep-Multi | 95.79 | 279.9 ± 5.2 | **4.60×** |
| PaDeLLM-Joint-Batch | 97.83 | 353.1 ± 4.6 | **3.65×** |
| PaDeLLM-Joint-Multi | 97.83 | 240.0 ± 0.5 | **5.37×** |

All 7 latency runs in this table come from one Colab session (26 Dec). My first latency numbers (in the sections below) came from three different sessions (10, 12 and 16 Dec), and the same run can be up to 20% faster or slower in another session (see "Analyses" at the end). So only numbers from one session should be compared with each other.

Every training and inference run used a Colab T4 GPU. The F1 on these 200 sentences is only a small sample (393 mentions), so I use the full dev set to compare accuracy and these 200 sentences to compare latency.

In short:

- PaDeLLM is about 3.6× faster than AutoReg-Struct on one GPU (Batch), and
  about 5.1× faster when every sequence runs in parallel (Multi).
- The cost is about 1.5 F1 points on the full dev set. Precision stays close,
  but recall is lower, because the counter sometimes predicts too few
  mentions and those mentions are never generated.
- PaDeLLM built in the paper's own format (one model for counting and
  mentions) gets 93.91 F1 on dev, 1.9 points above my two-adapter PaDeLLM and
  about the same as AutoReg-Struct (+0.45, within noise in a paired
  bootstrap). It is also the fastest method in
  the Multi setting (240.0 ms, 5.37× faster than AutoReg-Struct).
- OneStep (one sequence per label, labels in parallel) is as fast as PaDeLLM
  on one GPU and has the best F1 on dev (94.93). PaDeLLM is only faster in
  the ideal Multi setting, by about 10% (251.6 vs 279.9 ms), and the joint
  PaDeLLM by about 14% (240.0 ms).
- The speedup depends on the sentence. On sentences with no entities the
  joint PaDeLLM is 14× faster than AutoReg-Struct, on sentences with 4 or
  more it is about 5× faster (Analysis A).
- PaDeLLM is clearly faster than OneStep only when one label has many
  mentions: with 3 or more mentions under one label it is 2.3× faster
  (Multi), with at most 1 per label OneStep is faster (Analysis A).
- Removing a mention predicted under two labels (de-duplication) helps a
  little, +0.2 F1, and a paired bootstrap shows this small gain is real
  (Analysis C, Paired Bootstrap). About 12 to 22% of the errors I checked are
  problems in the gold annotation, not in the model (Analysis B).
- A paired bootstrap on dev says OneStep's lead over the joint PaDeLLM
  (+1.03 F1) is real for these sentences, but the joint PaDeLLM's lead over
  AutoReg-Struct and the loss-masking difference are within noise.

Full details are in "PaDeLLM Evaluation on Dev", "Latency Harness",
"OneStep Full Training and Evaluation" and "Analyses" below.
Every run is also recorded in `results/results.csv`.

### Result files

Every number in the tables above comes from one of these files:

| Run | Metrics (F1, counts, latency) | Predictions |
|---|---|---|
| AutoReg-Struct, full dev | `results/metrics_inferenced_autoreg_struct.json` | `results/inference_autoreg_struct.jsonl` |
| AutoReg-Struct, 200 sentences (10 Dec) | `results/padellm_eval/autoreg_200_metrics.json`, `results/padellm_eval/autoreg_200_latency.json` | – |
| PaDeLLM (two adapters), full dev | `results/padellm_eval/padellm_dev_full_metrics.json` | `results/padellm_eval/padellm_dev_full.json` |
| PaDeLLM (two adapters), 200 sentences (10 Dec) | `results/padellm_eval/padellm_200_batch_metrics.json`, `padellm_200_batch_rerun_metrics.json`, `padellm_200_multi_metrics.json` | – |
| OneStep, full dev | `results/onestep_dev_full_metrics.json` | `results/onestep_dev_full.jsonl` |
| OneStep, 200 sentences (12 Dec) | `results/onestep_200_batch_metrics.json`, `results/onestep_200_multi_metrics.json` | `results/onestep_200_batch.jsonl`, `results/onestep_200_multi.jsonl` |
| PaDeLLM (joint, paper format), full dev | `results/padellm_together_dev_full_metrics.json` | `results/padellm_together_dev_full.json` |
| PaDeLLM (joint, paper format), 200 sentences (16 Dec) | `results/padellm_together_200_batch_metrics.json`, `results/padellm_together_200_multi_metrics.json` | `results/padellm_together_200_batch.json`, `results/padellm_together_200_multi.json` |
| All 7 latency runs, 200 sentences, one session (26 Dec, the summary table) | `results/analysis/*_200_*metrics.json`, `results/analysis/autoreg_200_latency.json` | `results/analysis/*_200_*` and one `_sentences.jsonl` per run |
| PaDeLLM full dev reruns with per-sentence records (two adapters, joint, joint masked) | `results/analysis/*_dev_full_metrics.json` | `results/analysis/*_dev_full.json`, `*_dev_full_sentences.jsonl` |
| Analyses A, B, C | `results/analysis/analysis_a_latency_vs_mentions.json`, `analysis_b_errors.json`, `analysis_c_deduplication.json` | figure `results/analysis/latency_vs_mentions.png` |
| Paired bootstrap (dev) | `results/analysis/bootstrap_dev.json` | – |

Trained LoRA adapters: `results/training_autoreg_struct`, `results/training_padellm_counter`, `results/training_padellm_data_builder/tinyllama_padellm_v1`, `results/training_onestep` and `results/training_padellm_together`.

## Repository structure

```text
src/          Source code
configs/      Configuration files
data/         Raw and processed datasets
notebooks/    Exploration and experiments
results/      Evaluation results
tests/        Tests
```

## Evaluation

I use entity-level micro-averaged precision, recall, and F1 to evaluate the NER system.

A predicted mention is correct only when both the entity label and the exact mention text match a gold mention.

For example, if the gold mention is `("PER", "John Smith")`, then `("PER", "John Smith")` is correct, but `("ORG", "John Smith")` and `("PER", "John")` are wrong.

Each gold mention and predicted mention can be matched only once. If the same correct prediction appears more than once, the extra copies are counted as false positives.

I calculate the metrics using true positives (TP), false positives (FP), and false negatives (FN).

Precision = TP / (TP + FP)

Recall = TP / (TP + FN)

F1 = (2 * Precision * Recall) / (Precision + Recall)

If the denominator is zero, I return 0.0 for that metric. If there are no gold mentions and no predicted mentions, I return 1.0 for precision, recall, and F1.

For dataset-level evaluation, I first add TP, FP, and FN across all examples. Then I calculate precision, recall, and F1 from these total values. I do not calculate the average of each sentence’s F1 score.

I use this function for dataset-level evaluation:

```python
evaluate_dataset(examples, predicted_mentions_per_example)
```

I tested the evaluation system before developing the model. My tests check perfect predictions, extra predictions, missing predictions, wrong labels, duplicate predictions, empty predictions, case-sensitive text, multi-token entities, and dataset-level micro-averaging.

I run the tests with:

```bash
python -m pytest tests/test_entity_metrics.py -v
python -m pytest tests/test_data_evaluation.py -v
```

## Training

I fine-tune the model using LoRA. It trains only a small number of adapter
parameters instead of updating the whole model.

I use the PaDeLLM data format for this overfit test. Each training example asks
the model to find one specific mention:


Apple hired John Smith in Dublin .
Find the 1st ORG mention.

The target output is:
Apple


### Loss masking

I calculate loss only on the output tokens.

The prompt contains the sentence and the task, for example:


Apple hired John Smith in Dublin .
Find the 1st ORG mention.

I set the labels for these prompt tokens to `-100`, so they do not contribute
to the loss. Only the target mention and the EOS token contribute to the loss.

For the example above, the supervised output is:

Apple</s>


### Overfit test

Before training on the full dataset, I tested the training script on CPU using
the first 20 sentences from the dataset.

I built 20 PaDeLLM training examples and trained the model to memorise them.

The purpose of this test is to check that:

- the LoRA model loads correctly;
- the loss is calculated only on output tokens;
- the loss decreases during training;
- checkpoints are saved;
- training can resume from a checkpoint;
- the trained model can generate the expected target outputs.

### Commands

Train on 20 examples:

```bash
python -m src.training.train_lora --num_epochs 20
```

Resume from a checkpoint:

```bash
python -m src.training.train_lora --num_epochs 20 --resume_from_checkpoint results/overfit_test/checkpoint-400
```

### Generation check

After training, I check 20 generated examples against their expected outputs.

For each example, I print:

- the task;
- the expected output;
- the generated output;
- whether they match exactly.

The overfit test is successful when the training loss becomes close to zero and
the model reproduces the target outputs for the training examples.

### Result

After training on the first 20 CoNLL sentences, the overfit test achieved:

Overfit test: 20/20 exact matches

This confirms that the training pipeline, loss masking, LoRA setup,
checkpointing, and generation evaluation all work correctly.


## Compute budget

I measured the compute budget for AutoReg-Struct by training on 1% of the
AutoReg-Struct training data.

I used 140 examples, which is approximately 1% of the CoNLL-2003 training
sentences. Since my AutoReg-Struct builder creates one training example per
sentence, 140 examples is also 140 training steps for one epoch.

I trained the model for one epoch on a Google Colab T4 GPU.

Setting : Value

Base model : TinyLlama-1.1B-Chat-v1.0  
Fine-tuning method : LoRA  
LoRA rank : 8  
LoRA alpha : 16  
Target modules : q_proj, v_proj  
Sequence cap : 256 tokens  
Batch size : 1  
Gradient accumulation : 1  
Budget-test examples : 140  
Epochs in budget test : 1  
Training steps : 140  
Training time : 21.4 seconds  
Speed : 6.65 steps per second  
Seconds per step : 0.153  
Peak GPU memory : 4.62 GB  
GPU used : Google Colab T4, 15 GB GPU RAM  

The full CoNLL-2003 training set contains approximately 14,000 sentences.
Because AutoReg-Struct creates one example per sentence, a full training epoch
would contain approximately 14,000 training steps.

Using the measured speed, one full epoch should take approximately:

14,000 × 0.153 = 2,142 seconds

This is about 36 minutes per epoch.

Because one epoch is expected to take less than one hour, I can train for two
epochs and still keep the full run within a few GPU-hours. Two epochs would
take approximately 72 minutes.

The peak GPU memory was only 4.62 GB, which is well below the 15 GB available
on the Colab T4 GPU. This means the chosen model size, sequence cap, and batch
size are suitable for the available hardware.

Full-run setting : Chosen value

Training examples : Full AutoReg-Struct training set, approximately 14,000  
Epochs : 2  
Sequence cap : 256 tokens  
Batch size : 1  
Gradient accumulation : 1  
Estimated training time : About 1.2 hours  
Fits available GPU quota? : Yes  



## PaDeLLM Count Prediction

PaDeLLM counter predicts the number of mentions for each entity label
before generating the actual mentions.

For every CoNLL-2003 sentence, the model receives four separate prompts:

- Count the number of ORG mentions
- Count the number of PER mentions
- Count the number of MISC mentions
- Count the number of LOC mentions

Each prompt has a single integer target, such as `0`, `1`, or `2`.
This is separate from the AutoRegStruct baseline and from PaDeLLM Step 2
mention generation.

### Data

The count-prediction examples are created from CoNLL-2003 BIO tags.

For one sentence, the data builder creates four examples: one for each
entity label. The number of mentions is calculated from BIO tags, where
`B-LABEL` starts a mention and following `I-LABEL` tokens continue the
same mention.

For the overfit test, I used 8 sentences from the CoNLL-2003 training
split. Since each sentence produces four count-prediction examples, this
gives 32 training examples.

### Training

I fine-tuned TinyLlama/TinyLlama-1.1B-Chat-v1.0 using LoRA.

- LoRA rank: 8
- LoRA alpha: 16
- LoRA dropout: 0.05
- Target modules: `q_proj` and `v_proj`
- Bias: none
- Task type: causal language modeling
- Batch size: 1
- Gradient accumulation: 1
- Learning rate: 1e-4
- Maximum steps: 600
- Number of overfit sentences: 8
- Number of training examples: 32

Prompt tokens were masked with `-100`, so the model was trained only to
predict the integer count and EOS token.

### Evaluation

After training, I evaluated the model on the same 8 overfit sentences.
The evaluation creates four prompts per sentence, batches them, and
compares each generated output with the gold count from the BIO tags.

An output is counted as correct only if it is exactly an integer and
matches the gold count. Outputs with extra text, empty strings, or
non-integer responses are marked as malformed.

### Commands

overfit 8 sentences
```bash
python -m src.training.padellm_counter_overfit --max_steps 600 --num_sentences 8
```

Evaluation
```bash
python -m src.inference.evaluate_padellm_counter_overfit --adapter_dir results/padellm_counter_overfit --num_sentences 8 --batch_size 4
```

### Result

The PaDeLLM count-prediction model achieved:

- Correct predictions: 32/32
- Exact-match accuracy: 100.00%
- Malformed outputs: 0
- Empty outputs: 0
This confirms that PaDeLLM can predict per-label mention counts
in a batched setting.

## PaDeLLM End-to-End Inference

PaDeLLM uses two steps.

In Step 1, the count prediction model predicts how many mentions
there are for each entity label in a sentence.

In Step 2, the mention generation model generates each mention
using a separate prompt for each predicted mention.

For example, if the count model predicts:
ORG : 1  
PER : 0  
MISC : 2  
LOC : 0  

then the mention model receives prompts for:

ORG mention 1  
MISC mention 1  
MISC mention 2  

The outputs from Step 2 are collected as the final predicted
mentions for the sentence.

I built an end-to-end inference script that combines both steps.

The script:

1. Loads TinyLlama.
2. Loads the count-prediction LoRA adapter.
3. Loads the mention-generation LoRA adapter.
4. Loads validation sentences.
5. Creates four count-prediction prompts for each sentence.
6. Runs the count model.
7. Uses the predicted counts to create mention prompts.
8. Runs the mention model.
9. Saves the predicted mentions to a JSON file.

I ran the end-to-end pipeline on 20 validation sentences.

I used the following settings:

Model : TinyLlama-1.1B-Chat-v1.0  
Count adapter : results/padellm_counter_overfit  
Mention adapter : results/padellm_data_builder_overfit  
Number of validation sentences : 20  
Batch size : 4  
Maximum new tokens : 15  
Output file : results/padellm_end_to_end_overfit_predictions.json  

The pipeline saved 41 mention predictions.

The number of predictions is larger than the number of sentences
because each sentence can produce multiple mention-generation
prompts. 

The end-to-end pipeline works correctly. It connects count prediction,
mention prompt construction, mention generation, and JSON output.

This was the first version of the pipeline, run with the overfit adapters.
The final version, with the fully trained adapters and evaluation on the
whole dev set, is described in "PaDeLLM Evaluation on Dev" below.

## PaDeLLM NER Counting Pipeline
Today, the project was separated into individual training and inference
scripts for two LoRA adapted TinyLlama components:

1. PaDeLLM Data Builder
2. PaDeLLM Entity Counter

The overall pipeline is:

CoNLL sentence
-> Counter adapter
-> Predicted count for each label (ORG, PER, MISC, LOC)
-> Data-builder adapter, one prompt for each predicted mention
-> Entity mentions
-> Deduplication
-> Comparison with gold mentions and gold counts

## Scripts Prepared

### Data Builder

Training script:

src/training/train_padellm_data_builder.py

Inference script:

src/inference/pred_padellm_data_builder.py

Training output directory:

results/padellm_data_builder

Inference output file:

results/padellm_data_builder/predictions.jsonl

### Counter

Training script:

src/training/train_padellm_counter.py

Inference script:

src/inference/pred_padellm_counter.py

Training output directory:

results/padellm_counter

Inference output file:

results/adellm_counter/predictions.jsonl

## Data Split Policy

Training uses the CoNLL-2003 training split:

load_dataset("lhoestq/conll2003", split="train")

Inference and evaluation use the validation split:

load_dataset("lhoestq/conll2003", split="validation")

The validation split is not used during training.

## Deduplication
Deduplication is applied after Step 2 in the end-to-end pipeline,
separately for each sentence.

If the same mention text is predicted under different labels, for
example "German" as MISC and as ORG, I keep only the label whose
prediction has the highest probability.

If the same mention text is predicted more than once under the same
label, I keep all of them, because a sentence can contain the same
entity twice. For example, "Germany beat Germany" has two LOC mentions.

The probability of a prediction is the average token probability, up
to and including the first EOS token.

## Model and LoRA Configuration

Base model:

TinyLlama/TinyLlama-1.1B-Chat-v1.0

LoRA configuration:

r = 8
lora_alpha = 16
lora_dropout = 0.05
target_modules = ["q_proj", "v_proj"]
bias = "none"
task_type = "CAUSAL_LM"

Only LoRA adapter parameters are trained; the base TinyLlama weights remain frozen.

## Training Settings

Both training scripts use:

num_train_epochs = 2
learning_rate = 1e-4
per_device_train_batch_size = 1
gradient_accumulation_steps = 1
max_steps = -1

Because max_steps is -1, training is controlled by num_train_epochs.

## Inference Settings

Data-builder inference:

max_new_tokens = 128

Counter inference:

max_new_tokens = 16

The counter needs only a small number of generated tokens because its
expected output is a count.

End-to-end pipeline (`src/inference/infer_padellm_end_to_end.py`):

max_new_tokens = 32 (both steps)
batch_size = 32

Generation stops at the EOS token, so a larger limit does not slow
down short outputs. I use 32 because some mentions are long. The
longest training mention has 10 words, and rare names are split into
several tokens each.

## Important Design Decision

The data-builder adapter and counter adapter are tested separately before
being connected in an end-to-end pipeline.

This makes it easier to identify whether errors come from:

- Entity-mention extraction
- Counter prediction
- Prompt formatting
- Output parsing
- Adapter loading


## OneStep Training and Inference

I implemented and validated the OneStep NER pipeline using a causal language model fine-tuned with LoRA.

In OneStep NER, I converted each sentence into four separate examples, one for each entity label:

- `ORG`
- `PER`
- `MISC`
- `LOC`

For each label, I asked the model to extract only the mentions belonging to that label.

### Example

```text
Input: Apple hired John Smith in Dublin
Task:  Find all PER mentions.
Output: John Smith
```

If a label has multiple mentions:

```text
Input: Find all MISC mentions.
Output: German <sep> British
```

If a label has no mentions:

```text
Output: <none>
```

## OneStep Data Builder

I created logic to convert CoNLL-style BIO-tagged sentences into OneStep examples.

For every sentence, I created four examples:

- Find all `ORG` mentions.
- Find all `PER` mentions.
- Find all `MISC` mentions.
- Find all `LOC` mentions.

Each example contains:

- `input`
- `task`
- `output`
- `format`
- `sentence_id`

Example:

```json
{
  "input": "Apple hired John Smith in Dublin",
  "task": "Find all PER mentions.",
  "output": "John Smith",
  "format": "onestep",
  "sentence_id": 0
}
```

### Overfit Training Script
- Loads TinyLlama.
- Applies LoRA fine-tuning.
- Creates OneStep training examples.
- Masks prompt tokens using `-100`.
- Trains only on the target output and EOS token.
- Saves the trained LoRA adapter.
- Tests whether the model can reproduce the exact training targets.

### 3. Overfit Test Result

The overfit test was successful.

```text
Overfit test: 20/20 exact matches
```

The model correctly reproduced:

- Single mentions
- Multiple mentions separated by `<sep>`
- `<none>` outputs
- `ORG`, `PER`, `MISC`, and `LOC` entity types

## Saved Overfit Model

I saved the overfit LoRA adapter to:

```text
results/onestep_overfit
```

## What the Overfit Test Proves

The successful 20/20 overfit result confirms that:

- The OneStep data format is correct.
- The prompt format is consistent.
- Tokenization works correctly.
- Loss masking works correctly.
- LoRA fine-tuning works.
- Model generation works.
- The model can produce the expected output format.
- The model understands `<none>` and `<sep>`.


### 1. Run Full OneStep Training

```bash
python -m src.training.train_onestep
```

The adapter is saved to `results/training_onestep` (the default `--output_dir`).

### 2. Run OneStep Inference on the Validation Set

```bash
python -m src.inference.pred_onestep \
  --adapter_dir results/training_onestep \
  --mode batch \
  --output_file results/onestep_dev_full.jsonl
```

### 3. OneStep Evaluation

Evaluation is done inside `pred_onestep.py`, after inference, so one command gives both F1 and latency:

- Group predictions by `sentence_id`.
- Use `task` to determine the entity label.
- Parse generated mentions.
- Convert predictions into `(label, mention)` tuples.
- Compare predictions with gold mentions.
- Compute micro precision, recall, and F1.

The full results are in "OneStep Full Training and Evaluation" below.


### Setup
- Model: TinyLlama-1.1B-Chat-v1.0 + LoRA adapter 
- Data: CoNLL-2003 validation split (`split="validation"`)
- Decoding: greedy, `max_new_tokens=128` 


### How I scored it
- Micro P/R/F1 over (label, mention-string) pairs. I add up TP/FP/FN over all sentences and compute F1 once at the end (not an average of per-sentence F1).
- Gold pairs come from the BIO tags, using the same converter as in training.
- If the parser can't parse an output, I treat that sentence's prediction as **empty**, so all its gold mentions count as false negatives. This is strict on purpose.

### Results (dev)
| Metric | Value |
|---|---|
| Precision | 94.46 |
| Recall | 92.46 |
| **F1** | **93.45** |
| TP / FP / FN | 5494 / 322 / 448 |
| Gold mentions | 5942 |
| Parse failures | 6 / 3250 (0.18%) |
| Total mention count matches gold | 95.1% of sentences |

### Sanity checks I did
- Gold total = 5,942, which is the standard CoNLL-2003 dev count, so the BIO converter and split are right.
- Recomputed P and R by hand from TP/FP/FN, and they match.
- **Hand check:** I scored 24 sentences by hand (dev ids 1541–1562, plus 2184 and 2185) and ran the pipeline on the same records. Expected TP 44, FP 2, FN 24, with 1 parse failure, and the script gave exactly that. The 24 records are frozen in `tests/fixtures/test_hand_check_autoreg_evaluation.jsonl`.
  - **Rule:** after any change to the parser or metric,rerun the hand check script. It must still give 44 / 2 / 24.

### What I found
**1. All 6 parse failures are truncation.**
Failed ids: 2184, 2385, 2594, 2595, 2616, 2617. Four of them come in consecutive pairs, because they are crowded sentences The model hits the 128-token cap and gets cut off. 
- These 6 sentences alone give **98 FN = 21.9% of all FN**.
- If they had not been truncated (upper bound, assuming all 98 were correct): F1 would be about 94.3, and the P−R gap would drop from 2.0 to about 0.45 points.
- So most of the "recall < precision" gap comes from truncation on crowded sentences, not from the model being bad at finding entities.

**2. Comparing with the paper.**
The paper reports 91.87 F1 for AutoReg-Struct, but that is a 7B model on the **test** set. My 93.45 is on **dev**, which is usually easier on CoNLL. I expect my test score to be lower. This is not a like-for-like comparison yet.

### Deviations from the paper (so far)
- 1.1B model with LoRA, not a 7B full fine-tune
- `max_new_tokens=128` (paper allows 512)


## PaDeLLM Full Training

After the overfit tests passed, I trained both PaDeLLM adapters on the full CoNLL-2003 training split.

| Setting | Counter | Data builder (mention generation) |
|---|---|---|
| Training examples | 56,164 (14,041 sentences × 4 labels) | 23,499 (one per gold mention) |
| Epochs | 2 | 2 |
| Training steps | 112,328 | 46,998 |
| Average loss, first 1,000 steps | 0.494 | 0.535 |
| Average loss, last 2,000 steps | 0.049 | 0.069 |
| Adapter folder | `results/training_padellm_counter` | `results/training_padellm_data_builder/tinyllama_padellm_v1` |

Both use the same base model and LoRA settings as AutoReg-Struct (TinyLlama-1.1B-Chat-v1.0, r = 8, alpha = 16, `q_proj` and `v_proj`).

The data builder is only trained on mentions that exist. It never sees a "there is no 3rd ORG mention" example, so it depends on the counter to decide how many mentions to ask for.

I checked that the adapter in each top-level folder is identical to the final checkpoint (`checkpoint-112328` and `checkpoint-46998`), so the evaluation uses the end-of-training weights.


## PaDeLLM Evaluation on Dev

### Count accuracy

I measure count accuracy against gold counts from the BIO tags in three ways:

- **Label count accuracy:** for each (sentence, label) pair, is the predicted count exactly right? 4 per sentence.
- **Sentence count accuracy:** are all 4 label counts right for the sentence?
- **Final mention count match:** after generation and deduplication, does the number of final mentions equal the number of gold mentions? This is the same definition as "count match" for AutoReg-Struct, so the two can be compared directly.

A count output that is not an integer counts as wrong.

### Command

```bash
python -m src.inference.infer_padellm_end_to_end --mode batch --num_runs 1 --output_path results/padellm_dev_full.json
```

The adapter paths are the defaults in the script. Decoding is greedy, with `max_new_tokens = 32` and batch size 32.

### Results (dev, 3,250 sentences)

| Metric | AutoReg-Struct | PaDeLLM |
|---|---|---|
| Precision | 94.46 | 93.55 |
| Recall | 92.46 | 90.49 |
| **F1** | **93.45** | **91.99** |
| TP / FP / FN | 5494 / 322 / 448 | 5377 / 371 / 565 |
| Final mention count match | 95.1% | 92.4% |
| Label count accuracy | – | 96.5% (12,542 / 13,000) |
| Sentence count accuracy (all 4 labels) | – | 89.3% |

### Sanity checks

- TP + FN = 5,942, the standard number of gold mentions in CoNLL-2003 dev.
- 13,000 count prompts = 3,250 sentences × 4 labels.
- 5,748 saved predictions = TP + FP.

### What I found

**1. PaDeLLM is 1.5 F1 points below AutoReg-Struct on dev.** Precision is almost the same (93.55 vs 94.46). The gap is mostly recall (90.49 vs 92.46).

**2. The lost recall comes from the counter.** The counter gets 96.5% of individual label counts right, but only 89.3% of sentences have all four counts right. When the counter predicts too few mentions, those mentions are never asked for, so they can never be recovered later in the pipeline.


## Latency Harness

### Protocol

I followed the PaDeLLM paper's protocol:

- I time only the `model.generate(...)` call. Tokenization, decoding, parsing, deduplication and scoring are not timed.
- I call `torch.cuda.synchronize()` before starting the timer and after `generate` finishes. GPU calls return before the GPU has finished, so without this the timer would measure how long it took to queue the work, not to do it.
- I warm up on the first 5 sentences and throw away their timings, because the first GPU calls are slow.
- I run the same sentences 3 times and report the mean and standard deviation of the per-sentence latency. F1 is computed from the first run only, because greedy decoding gives the same outputs every time.
- All methods use the first 200 dev sentences, the same Colab T4 GPU, the same session and fp32.

### PaDeLLM: Batch vs Multi

Both modes run the same models with the same prompts, so they give the same predictions and the same F1. They only differ in how prompts are sent to the GPU and how latency is measured.

**Batch (real batching on one GPU).** All 4 count prompts go in one `generate` call. Then all mention prompts of the sentence go in a second call.

```text
latency = time(count call) + time(mention call)
```

**Multi (simulated: every sequence on its own GPU).** Every prompt runs alone with batch size 1 and is timed separately. Each label is its own chain: its count, then its mentions. All chains run in parallel, so the sentence is finished when the slowest chain finishes.

```text
latency = max over labels of ( count time + slowest mention time of that label )
```

A label with 0 predicted mentions contributes only its count time.

Batch shows the speed you would actually get on one GPU. Multi shows the upper bound on how fast PaDeLLM's parallel design can be.

### AutoReg-Struct

AutoReg-Struct generates all entities of a sentence in one sequence, so it uses one `generate` call per sentence with batch size 1. I added the same timing, warm-up and repeated runs to `src/inference/predict_autoreg_struct.py`.

### Commands

```bash
python -m src.inference.infer_padellm_end_to_end --num_sentences 200 --mode batch --num_runs 3 --output_path results/padellm_200_batch.json
python -m src.inference.infer_padellm_end_to_end --num_sentences 200 --mode multi --num_runs 3 --output_path results/padellm_200_multi.json
python -m src.inference.predict_autoreg_struct --adapter_dir results/training_autoreg_struct --num_sentences 200 --num_runs 3 --output_file results/autoreg_200.jsonl
python -m src.evaluation.evaluation_autoreg --input_file results/autoreg_200.jsonl --parsed_output_file results/autoreg_200_parsed.jsonl --metrics_output_file results/autoreg_200_metrics.json
```

Each PaDeLLM run saves its predictions, plus a `_metrics.json` file with F1, count accuracy and latency. The AutoReg run saves a `_latency.json` file.

### Results (first 200 dev sentences, Colab T4, 3 runs after warm-up)

| Method | Precision | Recall | F1 | Latency (ms / sentence) | Speedup vs AutoReg |
|---|---|---|---|---|---|
| AutoReg-Struct | 96.68 | 96.44 | **96.56** | 1278.6 ± 5.6 | 1.00× |
| PaDeLLM-Batch | 95.23 | 91.35 | **93.25** | 369.8 ± 22.7 | **3.46×** |
| PaDeLLM-Multi | 95.23 | 91.35 | **93.25** | 259.9 ± 1.2 | **4.92×** |

Speedup = AutoReg latency / PaDeLLM latency.

### Sanity checks

- All three methods have TP + FN = 393, so they were scored on the same 200 sentences.
- Batch and Multi give identical predictions (TP 359, FP 18, FN 34), as they should.
- AutoReg-Struct had no parse failures on these 200 sentences.

### What I found

**1. PaDeLLM is several times faster than AutoReg-Struct.** AutoReg-Struct has to write every entity one token after another in a single long output. PaDeLLM splits the work into short sequences that can run at the same time.

**2. Multi is faster than Batch.** In Batch, the mention call has to wait until all four counts are finished, and every batch waits for its slowest prompt. Multi removes that waiting, which is the ideal case.

**3. The speed costs some F1.** On these 200 sentences, PaDeLLM is 3.3 F1 points below AutoReg-Struct (93.25 vs 96.56). Almost all of the gap is recall (91.35 vs 96.44). Precision is close. This matches the full dev result: the counter undercounts some sentences, and those mentions are never generated.

**4. These 200 sentences are easier than the full dev set.** Both methods score higher here than on full dev. This is why I compare all methods on the same 200 sentences, and do not compare these numbers with the full dev results.

**5. Batch latency drifts upward across runs.** In both Batch measurements, the first run was the fastest and runs 2–3 were slower:

| Batch measurement | Run 1 | Run 2 | Run 3 | Mean ± std |
|---|---|---|---|---|
| First | 345.5 | 373.5 | 390.4 | 369.8 ± 22.7 |
| Rerun | 356.9 | 387.5 | 392.3 | 378.9 ± 19.2 |

Multi (± 1.2) and AutoReg-Struct (± 5.6) were stable in the same session, so this is not a bug in the timing code. My best guess is that Batch keeps the GPU busier, so the T4 heats up and slows itself down. I report the first measurement because it ran in the same sequence as Multi and AutoReg-Struct. The rerun agrees within 3% (3.37× instead of 3.46×), so the conclusion does not change: PaDeLLM-Batch is about 3.4× faster than AutoReg-Struct.

Update (26 Dec, one session): in a later session the Batch runs did not drift (356.6, 355.0, 351.5 ms, std 2.6). So the drift was probably something about that Colab session, not about Batch itself.


### Deviations from the paper (so far)

- 1.1B model with LoRA, not a 7B full fine-tune.
- Latency measured on a Colab T4 with fp32, not on the paper's hardware.
- Latency measured on the first 200 dev sentences, not the full test set.


## OneStep Full Training and Evaluation

### Training

I trained OneStep on the full CoNLL-2003 training split with the same settings as the other methods.

| Setting | Value |
|---|---|
| Training examples | 56,164 (14,041 sentences × 4 labels) |
| Epochs | 2 |
| Training steps | 112,328 |
| Base model and LoRA | TinyLlama-1.1B-Chat-v1.0, r = 8, alpha = 16, `q_proj` and `v_proj` |
| Learning rate / batch size | 1e-4 / 1 |
| Adapter folder | `results/training_onestep` |
| GPU | Colab T4 |

Each example asks for all mentions of one label, for example `Find all ORG mentions.` The target is the mentions in sentence order, separated by ` <sep> `, or `<none>` if the label has no mentions. If the same entity appears twice, it is written twice (`Germany <sep> Germany`).

### Inference: labels in parallel

OneStep is parallel across labels but not within a label. The 4 label sequences can run at the same time, but inside one sequence the model still writes the mentions of that label one after another.

```text
AutoReg-Struct: one sequence for all labels and all mentions
OneStep:        4 sequences (one per label), mentions of a label one after another
PaDeLLM:        4 count sequences, then one sequence per mention
```

`src/inference/pred_onestep.py` has the same two modes as PaDeLLM:

**Batch (real batching on one GPU).** All 4 label prompts go in one `generate` call, with left padding so every prompt ends where generation starts.

```text
latency = time(the one generate call)
```

**Multi (simulated: every label on its own GPU).** Each label prompt runs alone and is timed separately. There is no counting step, so each label is a single sequence, and the sentence is finished when the slowest label is finished.

```text
latency = max over labels of ( time of that label )
```

Timing, warm-up and repeated runs are the same as in the Latency Harness.

### Parsing

- `<none>` means no mentions for that label.
- Otherwise I split on `<sep>`, strip spaces, drop empty pieces and keep duplicates.
- The label comes from the task (`Find all ORG mentions.` → ORG).
- I also count outputs that were cut off at `max_new_tokens`, i.e. never produced EOS.

### Commands

```bash
python -m src.inference.pred_onestep --adapter_dir results/training_onestep --mode batch --num_runs 1 --output_file results/onestep_dev_full.jsonl
python -m src.inference.pred_onestep --adapter_dir results/training_onestep --num_sentences 200 --mode batch --num_runs 3 --output_file results/onestep_200_batch.jsonl
python -m src.inference.pred_onestep --adapter_dir results/training_onestep --num_sentences 200 --mode multi --num_runs 3 --output_file results/onestep_200_multi.jsonl
```

Each run saves its predictions and a `_metrics.json` file with F1 and latency.

### Results (dev, 3,250 sentences)

| Metric | AutoReg-Struct | PaDeLLM | OneStep |
|---|---|---|---|
| Precision | 94.46 | 93.55 | 95.12 |
| Recall | 92.46 | 90.49 | 94.75 |
| **F1** | **93.45** | **91.99** | **94.93** |
| TP / FP / FN | 5494 / 322 / 448 | 5377 / 371 / 565 | 5630 / 289 / 312 |
| Final mention count match | 95.1% | 92.4% | 93.4% |

Only 1 of the 13,000 OneStep outputs was cut off at `max_new_tokens = 128`.

### Results (first 200 dev sentences, Colab T4, 3 runs after warm-up)

| Method | Precision | Recall | F1 | Latency (ms / sentence) | Speedup vs AutoReg |
|---|---|---|---|---|---|
| AutoReg-Struct | 96.68 | 96.44 | **96.56** | 1278.6 ± 5.6 | 1.00× |
| PaDeLLM-Batch | 95.23 | 91.35 | **93.25** | 369.8 ± 22.7 | 3.46× |
| PaDeLLM-Multi | 95.23 | 91.35 | **93.25** | 259.9 ± 1.2 | **4.92×** |
| OneStep-Batch | 96.15 | 95.42 | **95.79** | 365.7 ± 4.8 | **3.50×** |
| OneStep-Multi | 96.15 | 95.42 | **95.79** | 276.4 ± 2.0 | 4.63× |

### Sanity checks

- TP + FN = 5,942 on full dev and 393 on the 200 sentences, the same as the other methods.
- 13,000 dev predictions = 3,250 sentences × 4 labels.
- Batch and Multi give identical predictions (TP 375, FP 15, FN 18), as they should.
- No empty outputs, and no outputs cut off on the 200 sentences.

### What I found

**1. OneStep has the best F1 on dev.** It is 3 F1 points above PaDeLLM (94.93 vs 91.99) and 1.5 points above AutoReg-Struct (93.45). The gain over PaDeLLM is mostly recall (94.75 vs 90.49).

**2. This points at PaDeLLM's counting step.** OneStep splits the work by label in the same way as PaDeLLM, but it has no counter. It writes the whole list for a label directly, so it cannot lose mentions by undercounting. Most of PaDeLLM's lost recall comes from the counter.

**3. On one GPU, OneStep is as fast as PaDeLLM.** In Batch mode both are about 3.5× faster than AutoReg-Struct (365.7 vs 369.8 ms). Most labels have 0 or 1 mentions, so PaDeLLM's extra counting step costs about as much time as generating each mention separately saves.

**4. PaDeLLM is only faster in the ideal Multi setting, and only by about 6%** (259.9 vs 276.4 ms). This is where generating every mention separately pays off: a label with several mentions finishes sooner when every mention runs at the same time.

Update (26 Dec, one session): with all methods measured in one Colab session, PaDeLLM-Multi is about 10% faster than OneStep-Multi (251.6 vs 279.9 ms). See "Analyses" at the end.

**5. The trade-off on this data:** PaDeLLM's per-mention parallelism buys about 6% speed in the ideal Multi setting and costs about 3 F1 points compared with OneStep.

### Notes

- All runs used a Colab T4 GPU.
- OneStep does not return token scores (`output_scores`), like AutoReg-Struct. PaDeLLM does, because deduplication needs them, which makes PaDeLLM slightly slower.


## Loss-Masking Variant: Why I Did Not Train It

Update: after building the joint PaDeLLM in the paper's own format, the `<mention n>` template is in the output like in the paper, so I did train the loss-masking variant on that model. The results are in "Loss-Masking Ablation on the Joint PaDeLLM" below. This section explains why it did not make sense for my first, two-adapter PaDeLLM.

My plan had a loss-masking variant: train the PaDeLLM mention model again with the loss masked on the mention-index template tokens, and compare it on dev. I decided not to train it, because in my design the template is already masked. This section explains why.

### What the paper does

The paper trains one model, with one training sequence per label-mention pair. The output of each sequence is the count of that label, then the `<mention n>` template, then the mention text. A label with 2 mentions gives 2 sequences:

```text
input:   <sentence>  entity type: PER  <num>
output:  2 <mention 1> John Smith        (sequence 1)
output:  2 <mention 2> Mary Byrne        (sequence 2)
```

A label with no mentions gives one sequence, where the model outputs the count and then EOS.

At inference, the model generates the count. Then the code itself adds the count and `<mention n>` for each n, and the model only generates the mention text, for all n in parallel. So the template tokens are never generated at inference, they are only seen.

The paper's main model uses standard cross-entropy over the whole output, so the template tokens are included in the loss. The paper notes that the loss on the template could be ignored, because it is a template, but keeps the standard procedure. Ignoring it is only an ablation ("+ Loss ignoring", Table 6):

| | CoNLL03 | ACE05 | GENIA | Mean |
|---|---|---|---|---|
| PaDeLLM (template loss counted) | – | – | – | 85.06 |
| + Loss ignoring (template masked) | 92.01 | 85.18 | 73.47 | 83.55 |

The paper calls the difference negligible. On CoNLL03 it is small, but the mean drops by 1.5 points, mostly from GENIA (about 4 points).

### What I do

I use two separate adapters, and the template is in the prompt, not in the output:

```text
counter:       <sentence>\nCount the number of PER mentions.   ->  2 </s>
data builder:  <sentence>\nFind the 2nd PER mention.           ->  Mary Byrne </s>
```

The whole prompt, including `Find the 2nd PER mention.`, gets label -100, so the loss is only on the answer and EOS:

```text
tokens:  EU rejects German call .  \n  Find the 1st ORG mention.  |  EU  </s>
labels:  -100 ... -100                 -100 ... -100              |  EU  </s>
```

So my current PaDeLLM already is the paper's "loss ignoring" version. Masking the template again would give exactly the same training, and the same model.

### Why I did not train the other arm either

The only new experiment possible in my design would be the opposite arm: count the loss on the template part of the prompt, and compare it with my current model. I decided this is not worth it:

1. **It does not match the paper's situation.** In the paper the template is inside the output, between the count and the mention. In my design it is in the prompt, before the answer. So the result would not tell me much about the paper's ablation.
2. **The expected effect is close to zero.** At inference the template is always given, never generated. Learning to predict it can only change the answer indirectly, through shared weights. With LoRA on a 1.1B model, I would expect a difference that is lost in the noise of a single run.
3. **The paper also found a small effect on CoNLL03.** Its loss-ignoring F1 on CoNLL03 is 92.01, and it calls the change negligible.

### How my training differs from the paper's

The template masking is the smallest difference between my PaDeLLM and the paper's:

| | Paper (standard) | Mine |
|---|---|---|
| Models | one model learns counting and mentions together | two adapters, each learns one job |
| Template tokens | in the output, loss counted | in the prompt, loss masked (= paper's "loss ignoring") |
| What one training sequence predicts | the count and one mention, together | either the count (counter) or one mention (data builder) |
| Label with no mentions | count, then EOS | counter outputs `0` |
| De-duplication score | product of the token probabilities of the mention | average token probability (up to EOS) |

The bigger difference is one joint model versus two separate adapters. In the paper, the count and a mention are learned by the same model in the same sequence, so the count is also trained once for every mention of that label. My counter learns to count without ever writing a mention. This could be part of why my counter undercounts, and why my PaDeLLM is less accurate than my OneStep.

### Comparison with the paper's OneStep

The paper also reports OneStep (Table 11): CoNLL03 F1 91.36, mean 82.87, below PaDeLLM's 85.06. Its mean latency is 390.93 ms, versus 267.39 ms for PaDeLLM-Multi. So in the paper, OneStep is both slower and less accurate than PaDeLLM.

My results are different. My OneStep has the best F1 on dev (94.93, versus 91.99 for my PaDeLLM), and it is only about 6% slower than PaDeLLM in the Multi setting. A likely reason is my separate counter adapter: OneStep has no counting step, so it cannot lose mentions by undercounting.

Update (26 Dec, one session): measured in one session the gap is about 10% (251.6 vs 279.9 ms), so OneStep is still slower than PaDeLLM in Multi, but by less than in the paper.

To test this, I also built PaDeLLM in the paper's own format, with one model for counting and mentions. It is described in "Joint PaDeLLM (Paper Format)" below.


## Joint PaDeLLM (Paper Format)

My first PaDeLLM uses two separate LoRA adapters: a counter and a data builder. The paper uses one model that does both. My OneStep beat my PaDeLLM by 3 F1 points on dev, which is the opposite of the paper, and most of my PaDeLLM's errors come from undercounting. So I built a second PaDeLLM that follows the paper's design as closely as possible, to check whether the difference comes from the method or from my two-adapter design.

### Where the format comes from

I took the exact format from the authors' official code (github.com/GeorgeLuImmortal/PaDeLLM_NER, `infer/padellm_multigpus_eng.py`), because the paper does not give the full prompt wording. Their training code is not published, so I rebuilt the training data from their inference code and the paper.

Their CoNLL03 data has the same sizes as mine (14,041 train sentences, 23,499 train mentions, 3,250 dev sentences, 5,942 dev mentions), so the data is the same.

Two things I noticed in their code:

- Their two English inference scripts do not use the same mention template. The multi-GPU script, which produced their CoNLL03 results, uses `<mention n>`. The single-GPU English script uses the Chinese template `<第n文段>`, which looks copied from their Chinese version. I follow the multi-GPU script.
- Their single-GPU script batches the mention prompts and sums the log-probabilities over all generated positions, including the padding after EOS. In their own result files, the same mention ("Japan") gets probability 2.4e-13 in the single-GPU results but 0.99999 in the multi-GPU results. Deduplication uses this probability, so this could affect which label is kept. The multi-GPU script decodes one prompt at a time and does not have this problem. I had the same problem in my first PaDeLLM and fixed it by stopping at the first EOS.

### Training format

Prompt:

```text
text:\n{sentence}\nentity type:\n{label}\n\n<num>
```

Output: the count of that label, then `\n<mention n>`, then the mention. A label with 2 mentions gives 2 training examples, and the count is in front of both:

```text
text:\nJapan beat Syria .\nentity type:\nLOC\n\n<num>  ->  2\n<mention 1>Japan
text:\nJapan beat Syria .\nentity type:\nLOC\n\n<num>  ->  2\n<mention 2>Syria
```

A label with no mentions gives one example where the model only writes the count:

```text
text:\nJapan beat Syria .\nentity type:\nORG\n\n<num>  ->  0
```

The label order is ORG, MISC, PER, LOC, like the paper's code.

This gives 62,878 training examples (23,499 mentions + 39,379 labels with zero mentions).

Data builder: `src/data/padellm_databuilder_and_counter_together.py`, with 7 tests in `tests/test_padellm_databuilder_and_counter_together.py`.

### How it differs from my first PaDeLLM

| | First PaDeLLM (two adapters) | Joint PaDeLLM (paper format) |
|---|---|---|
| Models | counter adapter + data builder adapter | one adapter |
| Prompt | `Count the number of LOC mentions.` / `Find the 1st LOC mention.` | `text:` ... `entity type:` ... `<num>` |
| Count training | each (sentence, label) once | once per mention of that label, because the count is in front of every mention |
| Does the mention step see the count? | no | yes: `...<num>2\n<mention 2>` |
| Index template | in the prompt, loss masked | in the output, loss counted (paper's standard version) |
| Dedup score | average token probability | product of token probabilities, EOS excluded (like the paper) |

Everything else is the same as my other models: TinyLlama-1.1B-Chat-v1.0, LoRA r = 8, alpha = 16, `q_proj` and `v_proj`, learning rate 1e-4, batch size 1, 2 epochs, the same data and the same evaluation. So any difference in F1 comes from the design.

### Training

`src/training/train_padellm_together.py`

The prompt and output are tokenized together, not separately. At inference step 2, the count and `<mention n>` are added to the prompt as text, e.g. `...<num>2\n<mention 1>`. If the output was tokenized on its own, the tokenizer would add an extra `▁` token before the count (`▁ 2` instead of `2`), so the model would be trained on tokens it never sees at inference.

All prompt tokens get label -100. The loss starts from the count, like the paper ("loss calculation begins from the number of mention tokens"), so the count, the `<mention n>` template and the mention are all in the loss:

```text
input_ids = <s> text : \n Japan ... LOC \n \n < num >   2 \n < mention ▁1 > J apan </s>
labels    = -100 -100 ...................... -100    2 \n < mention ▁1 > J apan </s>
```

I checked all 62,878 training examples: the first token in the loss is always the count digit, every example ends with EOS, and the longest example has 255 tokens, so nothing is cut off.

2 epochs = 125,756 steps.

### Inference and evaluation

`src/inference/infer_padellm_together.py`

It is a copy of my first PaDeLLM script with these changes:

- **One model** is loaded and used for both steps.
- **Step 1 (count):** the model writes the count after `<num>`. Generation stops at `\n` or EOS, like the paper's code. Without this, the model would continue and also write `\n<mention 1>...`, because it was trained on `2\n<mention 1>Japan`.
- **Step 2 (mentions):** for each predicted mention, the code adds the predicted count and `\n<mention n>` to the prompt, and the model writes only the mention. The count is predicted once in step 1 and copied into every mention prompt, so all mention prompts of a label use the same count.
- **Deduplication score:** product of the mention's token probabilities, without EOS and padding, like the paper.

Batch and Multi latency, warm-up, repeated runs, F1, count accuracy and the metrics JSON are the same as in my first PaDeLLM.

I tested it before training with a fake model that always gives the gold answer: F1 = 1.0 and count accuracy = 100% in both modes. I also checked that the count step really stops at `\n`, and that the product probability is computed correctly (0.9 × 0.8 = 0.72, without EOS and padding).

### Commands

```bash
python -m src.training.train_padellm_together
python -m src.inference.infer_padellm_together --mode batch --num_runs 1 --output_path results/padellm_together_dev_full.json
python -m src.inference.infer_padellm_together --num_sentences 200 --mode batch --num_runs 3 --output_path results/padellm_together_200_batch.json
python -m src.inference.infer_padellm_together --num_sentences 200 --mode multi --num_runs 3 --output_path results/padellm_together_200_multi.json
```

### Results (dev, 3,250 sentences)

| Method | Precision | Recall | F1 | Label count accuracy | All 4 counts right | Count match |
|---|---|---|---|---|---|---|
| AutoReg-Struct | 94.46 | 92.46 | 93.45 | – | – | 95.1% |
| PaDeLLM (two adapters) | 93.55 | 90.49 | 91.99 | 96.5% | 89.3% | 92.4% |
| **PaDeLLM (joint, paper format)** | **94.47** | **93.35** | **93.91** | **96.9%** | **91.1%** | **94.2%** |
| OneStep | 95.12 | 94.75 | 94.93 | – | – | 93.4% |

Joint PaDeLLM: TP 5547, FP 325, FN 395.

Sanity checks: TP + FN = 5,942, 13,000 count prompts (3,250 sentences × 4 labels), and 5,872 saved predictions = TP + FP.

### Latency (first 200 dev sentences, Colab T4, 3 runs after warm-up)

| Method | F1 (200) | Batch (ms) | Multi (ms) | Speedup vs AutoReg (Batch / Multi) |
|---|---|---|---|---|
| AutoReg-Struct | 96.56 | 1278.6 ± 5.6 | – | 1.00× |
| PaDeLLM (two adapters) | 93.25 | 369.8 ± 22.7 | 259.9 ± 1.2 | 3.46× / 4.92× |
| **PaDeLLM (joint, paper format)** | **97.83** | 383.1 ± 11.0 | **238.1 ± 3.2** | 3.34× / **5.37×** |
| OneStep | 95.79 | 365.7 ± 4.8 | 276.4 ± 2.0 | 3.50× / 4.63× |

Sanity checks: TP + FN = 393, the same as the other methods, and Batch and Multi give identical predictions (TP 384, FP 8, FN 9).

### What I found

**1. The paper's design is clearly better than my two-adapter design.** The joint model gets +1.9 F1 (93.91 vs 91.99). Most of the gain is recall (+2.9 points, false negatives down from 565 to 395), but precision also improves (+0.9).

**2. It closes about two thirds of the gap with OneStep.** The gap was 2.9 F1 points and is now 1.0.

**3. Built the paper's way, PaDeLLM beats AutoReg-Struct** (93.91 vs 93.45), which matches the direction of the paper. My two-adapter PaDeLLM did not.

Update (paired bootstrap on dev): +0.45 F1 is within noise (95% interval −0.23 to +1.08), so I can only say the joint PaDeLLM matches AutoReg-Struct, not that it beats it. See "Paired Bootstrap (Dev)" at the end.

**4. OneStep is still the most accurate** (94.93). So at my scale (1.1B with LoRA), OneStep beats PaDeLLM even when PaDeLLM is built the paper's way. This is different from the paper, where OneStep is below PaDeLLM.

**5. The gain is not only from better counting.** Label count accuracy only goes up by 0.5 points (96.9% vs 96.5%), but recall goes up by 2.9 points. My guess is that the mention step seeing the predicted count (`...<num>2\n<mention 2>`), and one model learning both jobs, also helps the mentions themselves. I have not proven this yet: it would need the false negatives split into mentions missed because of undercounting and mentions with the wrong text.

**6. The joint PaDeLLM is the fastest method in the Multi setting** (238.1 ms, 5.37× faster than AutoReg-Struct), about 8% faster than my two-adapter PaDeLLM (259.9 ms) and 14% faster than OneStep (276.4 ms). A likely reason is the shorter count step: the joint model writes `2` and stops at the newline (2 tokens), while my separate counter wrote `▁2</s>` (3 tokens). In Multi every chain starts with the count, so one token less per chain shows directly in the latency.

Update (26 Dec, one session): it is still the fastest in Multi (240.0 ms), about 5% faster than my two-adapter PaDeLLM (251.6 ms) and 14% faster than OneStep (279.9 ms). Analysis A (finding 7) supports the shorter count step: with 0 mentions, where the chain is only the count, the joint PaDeLLM is 34 ms faster.

**7. In Batch, all parallel methods are about the same** (366 to 383 ms, about 3.3× to 3.5× faster than AutoReg-Struct). The joint PaDeLLM is slightly slower here, probably because its prompts are longer (`text:` ... `entity type:` ..., and the mention prompts also contain the count). Its Batch runs drift upward (370.5, 389.7, 389.2 ms), like my first PaDeLLM's Batch runs.

Update (26 Dec, one session): the part about the joint PaDeLLM being slower was wrong, it came from comparing different sessions. In one session it is the same as my two-adapter PaDeLLM (353.1 vs 354.4 ms), and its runs drift much less (348.3, 353.7, 357.4 ms).

**8. On these 200 sentences the joint PaDeLLM has the highest F1** (97.83, above OneStep's 95.79), but on the full dev set OneStep is still ahead (94.93 vs 93.91). The full dev set has 5,942 mentions and these 200 sentences only 393, so I trust the full dev result for accuracy.

Each result comes from one training run. A difference of about 2 F1 points is very likely real, but the 1-point difference to OneStep is less certain. 

### What I wanted to find out

1. Does one joint model count better than a separate counter adapter? Slightly (96.9% vs 96.5% label count accuracy), but its recall is much better.
2. Does that close the F1 gap with OneStep? About two thirds of it (from 2.9 to 1.0 F1 points).
3. Does the joint PaDeLLM still lose to OneStep? Yes, by 1.0 F1 point. At my scale (1.1B with LoRA), OneStep beats PaDeLLM even when PaDeLLM is built the paper's way, which is different from the paper's result.


## Loss-Masking Ablation on the Joint PaDeLLM

My joint PaDeLLM uses the paper's format, so the `<mention n>` template is in the output, between the count and the mention. This makes the paper's "+ Loss ignoring" ablation (Table 6) possible: train the same model again, but without loss on the template tokens, and compare on dev.

### What is masked

Only the `<mention n>` tokens are masked. The code always adds them at inference, so the model never has to write them. The `\n` after the count is not masked, because at inference step 1 the model has to write it to finish the count.

```text
tokens:    ... <num>   2   \n   <  mention ▁1  >   J apan </s>
standard:  -100 ...    2   \n   <  mention ▁1  >   J apan </s>
masked:    -100 ...    2   \n  -100 -100  -100 -100 J apan </s>
```

Labels with zero mentions (`0 </s>`) have no template, so they are the same in both versions.

In 3 of the 23,499 mention examples the gold mention starts with punctuation (`, Inc.`, `.Giuseppe Citterio`, `.Robbie McEwen`). The tokenizer merges `>` with that character into one token (`>,` or `>.`), which is half template and half mention, so it is not masked. I checked all 62,878 training examples: in every mention example exactly the `<mention n>` tokens are masked, and the count, `\n`, the mention and EOS are still in the loss.

Everything else is the same as the standard joint model: same data, same LoRA settings, 2 epochs, same inference script. Command:

```bash
python -m src.training.train_padellm_together --mask_template --output_dir results/training_padellm_together_masked
python -m src.inference.infer_padellm_together --adapter_dir results/training_padellm_together_masked --mode batch --num_runs 1 --output_path results/padellm_together_masked_dev_full.json
```

### Results (dev, 3,250 sentences)

| Joint PaDeLLM | Precision | Recall | F1 | Label count accuracy | All 4 counts right | Count match |
|---|---|---|---|---|---|---|
| Standard (template loss counted, like the paper) | 94.47 | 93.35 | **93.91** | 96.94% | 91.05% | 94.2% |
| Loss on `<mention n>` masked | 94.39 | 92.93 | **93.66** | 96.97% | 90.68% | 93.7% |
| Difference | −0.08 | −0.42 | **−0.25** | +0.03 | −0.37 | −0.5 |

Masked model: TP 5522, FP 328, FN 420 (TP + FN = 5,942).

### What I found

**1. Masking the template makes almost no difference** (−0.25 F1). Counting is the same (96.97% vs 96.94% label count accuracy), and the small drop is in recall.

**2. This matches the paper,** which calls the effect of ignoring the template loss negligible.

**3. The difference is too small to call real.** Each model comes from one training run, and −0.25 F1 is within the difference I would expect between two runs of the same model. So my conclusion is that masking the template loss neither helps nor hurts at my scale.

Update (paired bootstrap on dev): the bootstrap agrees, +0.25 F1 is within noise (95% interval −0.24 to +0.71). It only covers which sentences are in dev, not a second training run, but I did not train another seed for this comparison because the gap is already within noise and the paper found the same.

## Analyses (Days 19 to 21)

For these analyses I changed my inference scripts to also save one record per sentence (`_sentences.jsonl`): the sentence, gold mentions, predicted counts, every raw mention with its probability, the final mentions after de-duplication and the latency of every run. Then I ran everything again:

- all 7 latency runs on the first 200 dev sentences, in **one** Colab session (26 Dec)
- my two-adapter PaDeLLM, the joint PaDeLLM and the masked joint PaDeLLM on the full dev set

The full dev reruns give exactly the same TP / FP / FN as before (5377/371/565, 5547/325/395 and 5522/328/420), so saving the records changed nothing.

All three analyses come from these files, no GPU needed:

```bash
python -m src.evaluation.run_analyses
```

### Why everything was rerun in one session

The same run on the same T4 type gives different latencies in different Colab sessions:

| Run (200 sentences) | 10 / 16 Dec | 23 Dec | 26 Dec |
|---|---|---|---|
| PaDeLLM (two adapters) Batch | 369.8 | 399.4 | 354.4 |
| PaDeLLM (two adapters) Multi | 259.9 | 268.5 | 251.6 |
| PaDeLLM (joint) Batch | 383.1 | 424.8 | 353.1 |
| AutoReg-Struct | 1278.6 | 1327.9 | 1288.5 |

That is up to 20% for the same model and the same sentences. With numbers from different sessions, my earlier finding 7 in "Joint PaDeLLM" (the joint PaDeLLM is a bit slower in Batch) was wrong: in one session it is the same as the two-adapter PaDeLLM (353.1 vs 354.4 ms). If I had mixed the 23 Dec and 26 Dec files, I would have said the joint PaDeLLM is 12% faster in Batch, which is also wrong.

### A. Latency vs number of gold mentions

I put the 200 sentences into groups by how many gold mentions they have (0, 1, 2, 3, 4 or more). For every sentence I take the mean of its 3 runs, then the mean over the group.

![Latency vs number of gold mentions](results/analysis/latency_vs_mentions.png)

| Gold mentions | Sentences | AutoReg-Struct | PaDeLLM Batch | PaDeLLM Multi | Joint Batch | Joint Multi | OneStep Batch | OneStep Multi |
|---|---|---|---|---|---|---|---|---|
| 0 | 40 | 1154.8 | 151.3 | 114.9 | 120.5 | **80.8** | 182.4 | 152.8 |
| 1 | 68 | 1154.5 | 298.7 | 246.5 | 296.9 | 240.6 | 224.2 | **173.3** |
| 2 | 33 | 1228.2 | 361.8 | 278.8 | 375.2 | 274.1 | 342.0 | **270.9** |
| 3 | 15 | 1293.5 | 457.4 | 310.3 | 476.3 | **302.5** | 441.4 | 326.2 |
| 4+ | 44 | 1660.6 | 584.3 | 343.2 | 593.0 | **337.0** | 716.9 | 551.1 |

All numbers in ms per sentence. The 4+ group has sentences with 4 to 9 mentions.

#### What I found

**1. AutoReg-Struct hardly changes until 3 mentions** (1155 to 1294 ms) and is 44% slower at 4+. This is because of my output format: AutoReg-Struct always writes all four labels (`ORG: <none> <sep> PER: <none> <sep> ...`), so it writes about 30 tokens even for a sentence with no entities. A mention just replaces a `<none>`.

**2. The parallel methods are the opposite: very cheap with no entities, and 3 to 5 times slower at 4+.** With no entities PaDeLLM only writes `0` for each label and never runs the mention step, and OneStep only writes `<none>`.

**3. So the speedup over AutoReg-Struct depends a lot on the sentence.** The joint PaDeLLM (Multi) is 14.3× faster on sentences without entities, but only 4.9× faster on sentences with 4 or more. For the two-adapter PaDeLLM (Multi) it goes from 10.1× to 4.8×. The average speedups in the summary table hide this.

**4. With many mentions PaDeLLM is clearly faster than OneStep, which is the paper's main idea.** From 1 to 4+ mentions the joint PaDeLLM (Multi) goes from 241 to 337 ms, but OneStep (Multi) goes from 173 to 551 ms. OneStep has to write all mentions of a label one after another, PaDeLLM writes every mention in its own sequence. At 4+ mentions the joint PaDeLLM is 39% faster than OneStep.

**5. With 1 or 2 mentions OneStep is faster** (173 vs 241 ms with 1 mention). PaDeLLM has two steps one after the other (count, then mention), and each step has its own prompt. OneStep does it in one sequence. So PaDeLLM only pays off from about 3 mentions in a sentence. Most of my 200 sentences have 0 to 2 mentions (141 of 200), which is why OneStep is close to PaDeLLM on average.

**6. In Batch this advantage is gone.** All three Batch methods get slower with more mentions, because one `generate` call is only as fast as its longest sequence and has more sequences to run. At 4+ OneStep Batch is the slowest (717 ms).

**7. The joint PaDeLLM's shorter count step shows with 0 mentions.** There the whole chain is only the count, and the joint PaDeLLM is 34 ms faster than the two-adapter one (80.8 vs 114.9 ms). This fits my guess in "Joint PaDeLLM" (finding 6): the joint model writes `0` and stops, my separate counter wrote `▁0</s>`, one token more. With 1 or more mentions the difference is only about 6 ms.

**8. What really matters is how many mentions one label has, not how many the sentence has in total.** I grouped the same 200 sentences again, this time by the most gold mentions under one label:

| Most mentions under one label | Sentences | Joint PaDeLLM (Multi) | OneStep (Multi) | OneStep ÷ PaDeLLM |
|---|---|---|---|---|
| 0 | 40 | **80.8** | 152.8 | 1.89 |
| 1 | 87 | 252.5 | **179.0** | 0.71 |
| 2 | 59 | **297.4** | 380.6 | 1.28 |
| 3+ | 14 | **375.5** | 845.4 | **2.25** |

The clearest test is to take only the sentences with 4 or more mentions in total and split them:

| 4+ mentions in total, and | Sentences | Joint PaDeLLM (Multi) | OneStep (Multi) | OneStep ÷ PaDeLLM |
|---|---|---|---|---|
| at most 2 under any label | 32 | 320.9 | 424.5 | 1.32 |
| 3 or more under one label | 12 | 379.8 | 888.5 | **2.34** |

Same number of entities, but the gap almost doubles when they are in one label. This is because OneStep already runs the four labels in parallel, so it only gets slow when one label has a long list, which it has to write one mention after another (like the 8 cyclists in Analysis B, example 1). With at most 1 mention per label, OneStep is faster, even if the sentence has 4 entities. So PaDeLLM pays off on text that lists many entities of the same type (score tables, lists of players or companies). On CoNLL-2003 most sentences do not, which is why OneStep is so close on average. The groups with 3+ are small (14 and 12 sentences), so these numbers are rough.

One thing to keep in mind: sentences with more mentions are also longer (about 7 words with 0 or 1 mention, about 23 words with 3 or more), so part of the growth comes from the longer prompt, not only from the mentions. And the group with 3 mentions has only 15 sentences.

### B. Error analysis of PaDeLLM

One error is one (sentence, label) pair where the final mentions of that label are not the gold mentions. I put every error into one of the paper's types:

- **count mismatch:** the predicted count for that label is not the gold count
- **index inaccuracy:** the count is right, but a mention has the wrong text (wrong span or not a mention of that label)
- **ground-truth issue:** the gold annotation is the problem
- **removed by de-dup:** count and mentions are right, but de-duplication removed a right mention (my own extra type)

The first, second and fourth type are found automatically. For the ground-truth issues I took 50 random errors from each PaDeLLM (seed 42) and read all 100 myself. I only counted an error as a ground-truth issue when the gold annotation is clearly wrong or missing, or the sentence is split in the middle of a name so the model cannot see the whole name. Boundary conventions I may not like (for example `1993 BellSouth Classic` with the year, `Al Unser` without `Jr`) stay model errors.

#### All errors (automatic types, full dev)

| PaDeLLM | Errors | Count mismatch | Index inaccuracy | Removed by de-dup | Labels counted too low | Labels counted too high |
|---|---|---|---|---|---|---|
| Two adapters | 587 | 431 (73%) | 140 (24%) | 16 (3%) | 258 | 200 |
| Joint (paper format) | 462 | 369 (80%) | 86 (19%) | 7 (2%) | 198 | 200 |

#### 50 random errors each, checked by hand

| PaDeLLM | Count mismatch | Index inaccuracy | Ground-truth issue | Removed by de-dup |
|---|---|---|---|---|
| Two adapters | 31 | 11 | 6 | 2 |
| Joint (paper format) | 30 | 9 | 11 | 0 |

The ground-truth issues I found:

- **sentence split in the middle of a name:** `Leading results at the Berlin` / `Grand Prix ...`, `... asset-St .` / `Louis based thrift .`, `Result of the Tattersalls Breeders` / `Stakes , a race ...`
- **sports teams labelled LOC:** `gave Texas a 2-0 lead`, `one Montreal hit` (the model says ORG), and `SAN FRANCISCO AT NEW YORK`, where one team is ORG and the other LOC
- **nationality adjectives labelled LOC:** `Philippine president`, `Bahraini village` (CoNLL uses MISC for these, and the model says MISC)
- **missing or wrong gold:** `said Cotti` has no PER, `NYMEX` has no ORG, `Burj al-Laqlaq Society` is LOC, the dateline `BIRMINGHAM , England` has BIRMINGHAM as ORG

#### Five worked examples

**1. Count mismatch, too low** (both PaDeLLMs, sentence 1783):
`France ( Cyril Bos , Philippe Ermenault , Jean-Michel Monin , Francis Moreau ) 4:05.104 beat Germany ( Guido Fulst , Danilo Hondo , Thorsten Rund , Heiko Szonn )`
Gold has 8 PER, both models count 5. The 5 mentions they write are all right, but 3 people are never generated. This is the error type that only exists in PaDeLLM: once the count is too low, the mention step cannot fix it.

**2. Count mismatch, too high and repeated** (both PaDeLLMs, sentence 3218):
`... Michael Collins , the Irish Republican Army 's Director of Intelligence who fought for Irish independence ...`
Gold has one MISC (`Irish`, the second one), because the first `Irish` is part of the ORG. Both models count 2 MISC, and `<mention 2>` just repeats `Irish`. So one FP. In the full dev set 27 to 32 of the 200 labels counted too high are like this: the extra mention is a repeat.

**3. Index inaccuracy** (two-adapter PaDeLLM, sentence 1072):
`" It appears that August is showing an economy again reversing course ... , " said economist Lynn Reaser of Barnett Banks Inc. ...`
The counter correctly says 1 PER, but the mention step writes `August` instead of `Lynn Reaser`. The joint PaDeLLM gets it right (`Lynn Reaser`, probability 1.0).

**4. Ground-truth issue** (both PaDeLLMs, sentence 2517):
`Mike Oquist allowed one Montreal hit in the ninth .`
Here `Montreal` is the baseball team, so ORG, and that is what both models predict. Gold says LOC, so this counts as one FP and one FN, but the model is right.

**5. Removed by de-dup** (two-adapter PaDeLLM, sentence 1428):
`FTSE close $ 21.25 $ 1000.0`
The model predicts `FTSE` as ORG and as MISC, both with probability 1.0 (rounded). De-duplication keeps the label with the highest probability, here ORG, so the right MISC mention is removed. The joint PaDeLLM only predicts MISC.

#### What I found

**1. Counting is the main problem.** 73% (two adapters) and 80% (joint) of all errors have a wrong count. In the hand-checked samples it is 31 and 30 of 50.

**2. This answers the open question from "Joint PaDeLLM" (finding 5).** The joint PaDeLLM has 60 fewer labels counted too low (198 vs 258), and 54 fewer index inaccuracies (86 vs 140). Labels counted too high stay the same (200). So the joint model's higher recall comes from both: it misses fewer mentions by undercounting, and it writes the right mention text more often.

**3. Some "errors" are problems in CoNLL-2003.** 6 of 50 (12%) for the two-adapter PaDeLLM and 11 of 50 (22%) for the joint one. As the model gets better, more of what is left are annotation problems. With 50 examples each these percentages are rough.

**4. When a count is too high, the model often repeats a mention** (example 2). This could be fixed after generation by removing exact repeats when the text appears only once in the sentence. I did not do this, because it is not in the paper.

**5. De-duplication removes a right mention only rarely** (16 and 7 times in the full dev set, 2 and 0 in the samples). Analysis C looks at this in detail.

### C. Mentions predicted under more than one label, with and without de-duplication

PaDeLLM predicts every label separately, so the same text can come out under two labels (`Washington` as PER and LOC). The paper's de-duplication keeps only the label with the highest probability. Here I count how often this happens and compare F1 with and without de-duplication. Nothing is retrained: "without" uses all raw mentions, "with" uses the final mentions. I checked that running `de_deplication` on the raw mentions gives exactly the saved final mentions in all 3,250 sentences.

| Model (full dev) | Mentions under 2 labels | De-dup kept the right label | Kept a wrong label | No label right | F1 without de-dup | F1 with de-dup | Difference |
|---|---|---|---|---|---|---|---|
| PaDeLLM (two adapters) | 65 | 44 | 20 | 1 | 91.82 | 91.99 | +0.18 |
| PaDeLLM (joint) | 64 | 42 | 15 | 7 | 93.65 | 93.91 | +0.25 |
| PaDeLLM (joint, masked) | 56 | 36 | 17 | 3 | 93.49 | 93.66 | +0.16 |

Without de-dup, precision / recall: two adapters 92.83 / 90.83, joint 93.70 / 93.60, joint masked 93.77 / 93.22.

The most common pairs are LOC+ORG (cities that are also sports teams), LOC+MISC (`Bahraini`, `European`) and MISC+ORG. For none of these mentions does gold have the same text under two labels, so keeping only one label never loses a gold mention by itself.

OneStep has the same problem (69 mentions under two labels on full dev, 66 of them with one right label), but it has no probabilities, so the paper's de-duplication cannot be used and every one of them costs at least one FP.

#### What I found

**1. It happens, but not often:** about 60 mentions per model, about 1% of all predicted mentions.

**2. De-duplication picks the right label about 2 out of 3 times** (44 of 65, 42 of 64, 36 of 56). When it is right, it removes a FP. When it is wrong, it turns a TP into a FN, like `FTSE` in example 5 of Analysis B.

**3. So de-duplication helps a little, in all three models:** +0.16 to +0.25 F1. It raises precision by about 0.6 to 0.8 points and costs about 0.3 points of recall.

**4. The probability is not a very good judge.** Both labels often have a probability close to 1.0 (`FTSE`: both 1.0), because each label is generated separately and the model is sure in both. A judge that looks at both labels together would need another model call, which is against the idea of PaDeLLM.

## Paired Bootstrap (Dev)

My F1 differences come from one dev set. A paired bootstrap checks whether a difference would still be there with other sentences of the same kind, or whether it could just be luck.

How it works:

1. For every model and every sentence I keep TP, FP and FN.
2. I pick 3,250 sentences at random **with replacement** (a sentence can come twice or not at all) and compute the F1 of both models on these sentences. **Both models get the same sentences**, that is what makes it paired.
3. I do this 1,000 times (seed 42) and keep the difference in F1 every time.
4. The 95% interval is the 2.5th to the 97.5th percentile of the 1,000 differences. If it does not include 0, the difference is real for this kind of data. If it does, it is within noise.

Before the bootstrap the script checks that every model has the same 3,250 sentences and 5,942 gold mentions, and that the F1 on all sentences is exactly the one I reported before (93.45, 94.93, 91.99, 93.91, 93.66, and the de-dup-off versions 91.82, 93.65, 93.49).

```bash
python -m src.evaluation.paired_bootstrap
```

### Results

| Comparison (A vs B) | F1 A − B | 95% interval | B at least as good | Verdict |
|---|---|---|---|---|
| PaDeLLM joint vs PaDeLLM two adapters | +1.91 | +1.35 to +2.48 | 0.0% | real |
| OneStep vs PaDeLLM joint | +1.03 | +0.35 to +1.75 | 0.1% | real |
| OneStep vs AutoReg-Struct | +1.48 | +0.69 to +2.36 | 0.0% | real |
| PaDeLLM joint vs AutoReg-Struct | +0.45 | −0.23 to +1.08 | 11.7% | within noise |
| PaDeLLM joint vs joint masked | +0.25 | −0.24 to +0.71 | 16.2% | within noise |
| De-dup on vs off (two adapters) | +0.18 | +0.05 to +0.31 | 0.5% | real |
| De-dup on vs off (joint) | +0.25 | +0.14 to +0.38 | 0.0% | real |
| De-dup on vs off (joint masked) | +0.16 | +0.04 to +0.28 | 0.6% | real |

"B at least as good" is how often B had the same or a higher F1 in the 1,000 samples.

### What I found

**1. The paper's format really is better than my two-adapter design** (+1.91, interval far from 0).

**2. OneStep really is better than the joint PaDeLLM on dev** (+1.03, interval +0.35 to +1.75). This is my main result that is different from the paper.

**3. "PaDeLLM beats AutoReg-Struct" is not supported.** +0.45 is within noise, so the joint PaDeLLM only matches AutoReg-Struct.

**4. The smallest gap is real, and a bigger one is not.** De-dup on vs off is only +0.16 to +0.25, but it is real in all three models. Joint vs joint masked is +0.25 and within noise. The reason is pairing: with and without de-dup the predictions are the same in about 3,190 of 3,250 sentences, so in every sample these sentences cancel out and only the ~60 changed sentences can move the difference. The masked model is a different trained model with different predictions in many sentences, which adds a lot of noise.

**5. What the bootstrap does not cover.** It only covers which sentences are in the dev set, not training: another training run (seed) of the same model could give a different F1. And I used dev to develop everything (fixes, error analysis), so these are not my final numbers. The final bootstrap will be on the test set, and for the closest real difference (OneStep vs joint PaDeLLM) I train a second seed of both models.
