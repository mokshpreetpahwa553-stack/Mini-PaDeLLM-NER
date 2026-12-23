"""
This script combines step 1(counting), and step 2(mention prompts) to generate full end to end pipeline.
It load weights for adapter_model.safetensors for lora overfitting of counter and data builder
"""

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import argparse
from datasets import load_dataset
import re
import json
from src.data.padellm_data_builder import get_ordinal
import math
import statistics
import torch
import torch.nn.functional as F
from src.data.padellm_deduplication import de_deplication
from src.data.bio_to_mentions_converter import bio_to_mention_conv
from src.evaluation.entity_metrics import compute_micro_entity_metrics
import time

LABELS=["ORG","PER","MISC","LOC"]
def load_model_and_tokenizer(model_name, adapter_dir):
    tokenizer=AutoTokenizer.from_pretrained(model_name)

    if tokenizer.pad_token is None:
        tokenizer.pad_token=tokenizer.eos_token

    tokenizer.padding_side="left"

    model=AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.float32,
    ).to("cuda")

    model=PeftModel.from_pretrained(model, adapter_dir)
    model.eval()

    return model,tokenizer

def padellm_model(model_name,count_adapter_dir,mention_adapter_dir):
    count_model,count_tokenizer=load_model_and_tokenizer(model_name,count_adapter_dir)
    mention_model,mention_tokenizer=load_model_and_tokenizer(model_name,mention_adapter_dir)

    return {
    "count_model": count_model,
    "count_tokenizer": count_tokenizer,
    "mention_model": mention_model,
    "mention_tokenizer": mention_tokenizer,
    }

def load_dataset_sentences(limit):
    dataset = load_dataset("lhoestq/conll2003",split="validation")
    ner_tag_names = ["O","B-PER","I-PER","B-ORG","I-ORG","B-LOC","I-LOC","B-MISC","I-MISC"]
    output=[]
    for sentence in dataset:
        ner_tags=[]
        dic={}

        #as in dataset ner_tags are in numebr, we made a list at top of file with indexes corresponding to numbers in dataset for ner tags
        #using for loop we convert number to names tag
        for tag_id in sentence["ner_tags"]:
            tag= ner_tag_names[tag_id]
            ner_tags.append(tag)
        
        tokens = sentence["tokens"]
        dic["tokens"]=tokens
        dic["bio_tags"]=ner_tags
        output.append(dic)
        
        if len(output)==limit:
            break

    return output


def build_prompt_for_count(sentence, label):
    return f"{sentence}\nCount the number of {label} mentions."

def build_prompt_for_mention(sentence, mention_index, label):
    return f"{sentence}\nFind the {get_ordinal(mention_index)} {label} mention."  


def generate_batch(model,tokenizer,prompts,batch_size,max_new_tokens):
    outputs = []
    total_time_ms=0.0   
    for start in range(0, len(prompts), batch_size):
        batch_prompts = prompts[start:start + batch_size]

        inputs = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(model.device)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start_time=time.perf_counter()

        with torch.no_grad():
            generated = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                output_scores=True,
                return_dict_in_generate=True,
                pad_token_id=tokenizer.pad_token_id
            )

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        batch_time_ms=(time.perf_counter()-start_time)*1000
        total_time_ms+=batch_time_ms

        prompt_len=inputs["input_ids"].shape[1]
        new_tokens_ids = generated.sequences[:, prompt_len:]

        for example_idx in range(len(batch_prompts)):
            generated_text=tokenizer.decode(new_tokens_ids[example_idx],
                                            skip_special_tokens=True).strip()

            probability =compute_probability_of_predictions(generated.scores,new_tokens_ids[example_idx],example_idx,tokenizer.eos_token_id)
    

            outputs.append({
                "probability":probability,
                "prediction": generated_text,  
                "time_ms":batch_time_ms
            })

    return outputs,total_time_ms


def run_count_model(c_model,c_tokenizer,count_examples,args):
    prompts=[example["prompt"] for example in count_examples]

    raw_outputs,total_time_ms=generate_batch(
        c_model,
        c_tokenizer,
        prompts,
        batch_size=1 if args.mode=="multi" else args.batch_size,
        max_new_tokens=args.max_new_tokens
    )

    predicted_counts = {}

    for example, raw_output in zip(count_examples, raw_outputs):
        label = example["label"]
        prediction=raw_output["prediction"]
        count, status = parse_count_prediction(prediction)

        predicted_counts[label]= {
            "count": count,
            "raw_output": prediction,
            "probability":raw_output["probability"],
            "status": status,
            "time_ms":raw_output["time_ms"]
        }

    return predicted_counts,total_time_ms

def run_mention_model(m_model,m_tokenizer,mention_examples,args):
    if len(mention_examples)==0:
        return [],0.0

    prompts=[example["prompt"] for example in mention_examples]
    raw_outputs,total_time_ms = generate_batch(
        m_model,
        m_tokenizer,
        prompts,
        batch_size=1 if args.mode=="multi" else args.batch_size,
        max_new_tokens=args.max_new_tokens,
    )

    mention_predictions = []

    for example, raw_output in zip(mention_examples, raw_outputs):
        probability = raw_output["probability"]
        predicted_text=raw_output["prediction"]
        mention, status = parse_mention_prediction(predicted_text)

        mention_predictions.append({
            "sentence_id": example["sentence_id"],
            "label": example["label"],
            "mention_index": example["mention_index"],
            "mention": mention,
            "prediction": predicted_text,
            "status": status,
            "probability":probability,
            "time_ms":raw_output["time_ms"]
        })

    return mention_predictions,total_time_ms

'''it is sequential probability, so like scores contain prob in sequence of each token in token_ids, example_idx 
index of example for whose output we are computing prob for '''
def compute_probability_of_predictions(scores,token_ids,example_idx,eos_token_id):
    log_probs=[]
    for step,token_id in enumerate(token_ids):
        prob=scores[step][example_idx]
        log_prob=F.log_softmax(prob,dim=-1)[token_id].item()
        log_probs.append(log_prob)
        if token_id  == eos_token_id: #stop at padding like for prob we take 1st eos in account that was generated by model to mark finishing of predictions but other eos after that are just padding
            break

    if len(log_probs)==0:
        return 0.0

    avg_log_prob = statistics.mean(log_probs)

    return math.exp(avg_log_prob)


def parse_count_prediction(text):
    text=text.strip()

    if re.fullmatch(r"\d+", text):
        return int(text), "valid"

    return None, "malformed"


def parse_mention_prediction(text):
    text = text.strip()

    if text == "":
        return None, "empty"

    if re.fullmatch(r"\d+", text):
        return None, "malformed"

    return text, "valid"

def run_one_sentence(sentence_id,sentence_data,models,args):
    #Runs the full PaDeLLM pipeline on ONE sentence and measures its latency.
    count_examples=[]
    tokens=sentence_data["tokens"]
    sentence=" ".join(tokens)

    for label in LABELS:
        count_examples.append({
            "sentence_id":sentence_id,
            "label":label,
            "prompt": build_prompt_for_count(sentence,label)
        })
    predicted_counts,count_time_ms=run_count_model(models["count_model"],models["count_tokenizer"],count_examples,args)

    mention_examples=[]
    for label in LABELS:
        count=predicted_counts[label]["count"]
        if count is None:
            continue
        for mention_index in range(1,count+1):
            mention_examples.append({
                "sentence_id":sentence_id,
                "label":label,
                "mention_index":mention_index,
                "prompt":build_prompt_for_mention(sentence,mention_index,label)
            })

    raw_mentions,mention_time_ms=run_mention_model(models["mention_model"],models["mention_tokenizer"],mention_examples,args)

    if args.mode=="batch":
        #real batching: one generate call for counts + one for mentions, run one after the other
        latency_ms=count_time_ms+mention_time_ms
    else:
        #multi: every sequence runs in parallel, so latency = slowest chain
        #chain of a label = its count sequence+slowest of its mention sequences
        chain_times=[]
        for label in LABELS:
            label_mention_times=[m["time_ms"] for m in raw_mentions if m["label"]==label]
            slowest_mention=max(label_mention_times) if label_mention_times else 0.0
            chain_times.append(predicted_counts[label]["time_ms"]+slowest_mention)
        latency_ms=max(chain_times)

    predicted_mentions=de_deplication(raw_mentions)

    return predicted_counts,predicted_mentions,latency_ms,raw_mentions


def main():
    parser=argparse.ArgumentParser()

    parser.add_argument(
    "--model_name",
    type=str,
    default="TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    )
    
    parser.add_argument(
    "--count_adapter_dir",
    type=str,
    default="results/training_padellm_counter"
    )

    parser.add_argument(
        "--mention_adapter_dir",
        type=str,
        default="results/training_padellm_data_builder/tinyllama_padellm_v1"
    )

    parser.add_argument(
    "--num_sentences",
    type=int,
    default=None
)

    parser.add_argument(
        "--batch_size",
        type=int,
        default=32
    )

    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=32
    )

    parser.add_argument(
        "--output_path",
        type=str,
        default="results/padellm_dev_predictions.json"
    )

    parser.add_argument("--mode", type=str, default="batch", choices=["batch","multi"])
    parser.add_argument("--num_runs", type=int, default=1)
    parser.add_argument("--num_warmup", type=int, default=5)

    args=parser.parse_args()
    models=padellm_model(model_name=args.model_name,count_adapter_dir=args.count_adapter_dir,mention_adapter_dir=args.mention_adapter_dir)

    examples=load_dataset_sentences(args.num_sentences)
    

    for sentence_id,sentence_data in enumerate(examples[:args.num_warmup]):
        run_one_sentence(sentence_id,sentence_data,models,args)

    all_predictions=[]
    correct_count,total_count,sentence_count_correct=0,0,0 #sentence_count_correct keeps track of sentnece for which all 4 labels were right
    total_true_positive,total_false_positive,total_false_negative=0,0,0
    final_count_match=0  #sentences where number of final mentions quals to number of gold mentions
    run_latencies=[]
    sentence_records=[]
    for run in range(args.num_runs):
        sentence_latencies=[]
        for sentence_id,sentence_data in enumerate(examples):
            predicted_counts,predicted_mentions,latency_ms,raw_mentions=run_one_sentence(sentence_id,sentence_data,models,args)
            sentence_latencies.append(latency_ms)
            if run>0:
                sentence_records[sentence_id]["latency_ms_per_run"].append(latency_ms)
                continue
            tokens=sentence_data["tokens"]

            gold_mentions=bio_to_mention_conv(tokens,sentence_data["bio_tags"])
            gold_counts={label:0 for label in LABELS}
            for label,mention in gold_mentions: #taking gold counts
                gold_counts[label]+=1


            #comparing predicted counts with gold ccounts
            all_labels_right=True
            for label in LABELS:
                total_count+=1
                if predicted_counts[label]["count"]==gold_counts[label]:
                    correct_count+=1
                else:
                    all_labels_right=False
            if all_labels_right:
                sentence_count_correct+=1        

            predicted_pairs = []#(label,mention) pair smae as gold_mentions
            for prediction in predicted_mentions:
                predicted_pairs.append((prediction["label"],prediction["mention"]))

            metrics =compute_micro_entity_metrics(gold_mentions,predicted_pairs)
            total_true_positive+=metrics["true_positives"]
            total_false_positive+=metrics["false_positives"]
            total_false_negative+=metrics["false_negatives"]

            if len(predicted_pairs)==len(gold_mentions):
                final_count_match+=1
            all_predictions.extend(predicted_mentions)
            sentence_records.append({
                "sentence_id":sentence_id,
                "sentence":" ".join(tokens),
                "gold_mentions":gold_mentions,
                "gold_counts":gold_counts,
                "predicted_counts":{label:predicted_counts[label]["count"] for label in LABELS},
                "count_raw_outputs":{label:predicted_counts[label]["raw_output"] for label in LABELS},
                "raw_mentions":[{"label":m["label"],"mention_index":m["mention_index"],"mention":m["mention"],
                                 "prediction":m["prediction"],"probability":m["probability"],"status":m["status"]} for m in raw_mentions],
                "final_mentions":predicted_pairs,
                "latency_ms_per_run":[latency_ms],
            })
        run_latencies.append(statistics.mean(sentence_latencies))
        print(f"Run {run+1}/{args.num_runs}: avg latency {run_latencies[-1]:.1f} ms/sentence")


    #metrics
    precision=total_true_positive/(total_true_positive+total_false_positive) if (total_true_positive+total_false_positive) > 0 else 0.0
    recall=total_true_positive/(total_true_positive+total_false_negative) if (total_true_positive+total_false_negative)>0 else 0.0
    f1=2*precision*recall/(precision+recall) if (precision+recall)>0 else 0.0

    print(f"Precision: {precision:.4f}  Recall: {recall:.4f}  F1: {f1:.4f}")
    print(f"TP: {total_true_positive}  FP: {total_false_positive}  FN: {total_false_negative}")
    print(f"Final mention count match: {final_count_match/len(examples):.2%}")
    print(f"Label count accuracy: {correct_count/total_count:.2%} ({correct_count}/{total_count})")
    print(f"Sentence count accuracy (all 4 right): {sentence_count_correct/len(examples):.2%}")

    avg_latency=statistics.mean(run_latencies)
    std_latency=statistics.stdev(run_latencies) if len(run_latencies)>1 else 0.0
    print(f"Latency ({args.mode}): {avg_latency:.1f} +- {std_latency:.1f} ms/sentence over {args.num_runs} runs")

    metrics_output={
        "mode":args.mode,
        "num_sentences":len(examples),
        "num_runs":args.num_runs,
        "num_warmup":args.num_warmup,
        "batch_size":args.batch_size,
        "precision":precision,
        "recall":recall,
        "f1":f1,
        "true_positives":total_true_positive,
        "false_positives":total_false_positive,
        "false_negatives":total_false_negative,
        "final_mention_count_match":final_count_match/len(examples),
        "label_count_accuracy":correct_count/total_count,
        "sentence_count_accuracy":sentence_count_correct/len(examples),
        "avg_latency_ms":avg_latency,
        "std_latency_ms":std_latency,
        "latency_per_run_ms":run_latencies,
    }
    metrics_path=args.output_path.replace(".json","_metrics.json")
    
    with open(metrics_path,"w",encoding="utf-8") as f:
        json.dump(metrics_output,f,indent=2)
    print(f"Saved metrics to {metrics_path}")
    with open(args.output_path, "w", encoding="utf-8") as f:
        json.dump(all_predictions, f, indent=2, ensure_ascii=False)

    print(f"Saved {len(all_predictions)} predictions to {args.output_path}")

    records_path=args.output_path.replace(".json","_sentences.jsonl")
    with open(records_path,"w",encoding="utf-8") as f:
        for record in sentence_records:
            f.write(json.dumps(record,ensure_ascii=False)+"\n")
    print(f"Saved {len(sentence_records)} sentence records to {records_path}")


if __name__ == "__main__":
    main()