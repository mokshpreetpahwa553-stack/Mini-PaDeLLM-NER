# Mini-PaDeLLM-NER
Reproducing the PaDeLLM-NER paper, implementing a lightweight version optimized for free cloud GPUs.


## Goal

Reproduce the core PaDeLLM-NER pipeline at a scale feasible using free GPU resources.

## Planned scope

- Task: English Named Entity Recognition
- Dataset: CoNLL2003 English subset
- Base model: To be decided
- Fine-tuning: QLoRA
- Inference: Two-step parallel decoding
- Serving: FastAPI and Docker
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

### Latency (first 200 dev sentences, Colab T4, mean of 3 runs)

| Method | F1 | Latency (ms / sentence) | Speedup vs AutoReg |
|---|---|---|---|
| AutoReg-Struct | 96.56 | 1278.6 | 1.00× |
| PaDeLLM-Batch | 93.25 | 369.8 | **3.46×** |
| PaDeLLM-Multi | 93.25 | 259.9 | **4.92×** |

In short:

- PaDeLLM is about 3.5× faster than AutoReg-Struct on one GPU (Batch), and
  about 4.9× faster when every sequence runs in parallel (Multi).
- The cost is about 1.5 F1 points on the full dev set. Precision stays close,
  but recall is lower, because the counter sometimes predicts too few
  mentions and those mentions are never generated.

Full details are in "PaDeLLM Evaluation on Dev" and "Latency Harness" below.
Every run is also recorded in `results/results.csv`.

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

## Data

The count-prediction examples are created from CoNLL-2003 BIO tags.

For one sentence, the data builder creates four examples: one for each
entity label. The number of mentions is calculated from BIO tags, where
`B-LABEL` starts a mention and following `I-LABEL` tokens continue the
same mention.

For the overfit test, I used 8 sentences from the CoNLL-2003 training
split. Since each sentence produces four count-prediction examples, this
gives 32 training examples.

## Training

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

## Evaluation

After training, I evaluated the model on the same 8 overfit sentences.
The evaluation creates four prompts per sentence, batches them, and
compares each generated output with the gold count from the BIO tags.

An output is counted as correct only if it is exactly an integer and
matches the gold count. Outputs with extra text, empty strings, or
non-integer responses are marked as malformed.

## Commands

overfit 8 sentences
```bash
python -m src.training.padellm_counter_overfit --max_steps 600 --num_sentences 8
```

Evaluation
```bash
python -m src.inference.evaluate_padellm_counter_overfit --adapter_dir results/padellm_counter_overfit --num_sentences 8 --batch_size 4
```

## Result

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


## Onestep Training and Infernece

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
python -m src.training.train_onestep \
  --num_epochs 2 \
  --output_dir models/onestep_model
```

### 2. Run OneStep Inference on the Validation Set

```bash
python -m src.inference.pred_onestep \
  --model_name TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --adapter_dir results/training_onestep \
  --output_file results/inference_onestep.jsonl \
  --max_new_tokens 50
```

### 3.OneStep Evaluation Script

- Load inference results.
- Group predictions by `sentence_id`.
- Use `task` to determine the entity label.
- Parse generated mentions.
- Convert predictions into `(label, mention)` tuples.
- Compare predictions with gold mentions.
- Compute micro precision, recall, and F1.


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

### Notes on fairness

- PaDeLLM's `generate` also returns token scores (`output_scores=True`), because deduplication needs the probabilities. AutoReg-Struct does not. This extra work makes PaDeLLM slightly slower, so the reported speedup is, if anything, a little too low.
- AutoReg-Struct uses `max_new_tokens = 128`, the same as my full dev AutoReg-Struct result. A longer limit would only make AutoReg-Struct slower on crowded sentences.
- Multi is a simulation. I run every sequence one at a time on one GPU and take the slowest chain. A real Multi setup needs one GPU per sequence.

### Deviations from the paper (so far)

- 1.1B model with LoRA, not a 7B full fine-tune.
- Latency measured on a Colab T4 with fp32, not on the paper's hardware.
- Latency measured on the first 200 dev sentences, not the full test set.
