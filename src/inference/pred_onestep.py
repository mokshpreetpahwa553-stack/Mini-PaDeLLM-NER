'''
this modeule will used for inference of ONESTEP - getting predictions from trained model
'''

import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import  PeftModel
from src.data.onestep_data_builder import build_onestep_examples
from datasets import load_dataset
import json
from pathlib import Path
import time
import statistics
from src.data.bio_to_mentions_converter import bio_to_mention_conv
from src.evaluation.entity_metrics import compute_micro_entity_metrics

LABELS=["ORG","PER","MISC","LOC"]

def load_model_and_tokenizer(model_name,adapter_dir): 
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    #if tokenize have no pad tokens
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side="left"

    #CausalLM means LM that can only look backwards to predict enxt token
    model = AutoModelForCausalLM.from_pretrained(model_name,dtype=torch.float32,device_map="cuda")
    model.config.pad_token_id = tokenizer.pad_token_id
    model = PeftModel.from_pretrained(model, adapter_dir)

    model.eval()

    print("Model and trained LoRA checkpoint loaded successfully.")

    return model,tokenizer



def loadDataset(limit):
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

def generate_batch(model, tokenizer, prompts, max_new_tokens):
    """runs all prompts in one generate call, returns generated texts and time of the call in ms"""
    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=256,
    ).to(model.device)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start_time=time.perf_counter()

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    time_ms=(time.perf_counter()-start_time)*1000

    # Keep only the newly generated tokens, not the prompt.
    prompt_length = inputs["input_ids"].shape[1]
    generations=[]
    hit_max_tokens=[]   #True if generation never produced EOS, i.e. it was cut off at max_new_tokens
    for row in range(len(prompts)):
        generated_ids = outputs[row][prompt_length:]
        generated_pred = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        generations.append(generated_pred)
        hit_max_tokens.append(tokenizer.eos_token_id not in generated_ids.tolist())

    return generations, time_ms, hit_max_tokens


def generate_predictions(model, tokenizer, raw_examples,max_new_tokens,mode):

    model.eval()
    predictions=[]
    latencies=[]
    for sentence_id, raw_example in enumerate(raw_examples):


        built_examples = build_onestep_examples(
            tokens=raw_example["tokens"],
            bio_tags=raw_example["bio_tags"],
            sentence_id=sentence_id,
        )

        prompts=[]
        for built_example in built_examples:         
            # Rebuild the exact same prompt format used during training.
            prompt_text = f"{built_example['input']}\n{built_example['task']}"
            prompts.append(prompt_text)

        if mode=="batch":
            generations,sentence_time_ms,hit_max_tokens=generate_batch(model,tokenizer,prompts,max_new_tokens)
        else:
            #multi: each label alone, as if each had its own gpu -> sentence is done when slowest label is done
            generations=[]
            label_times=[]
            hit_max_tokens=[]

            for prompt in prompts:
                generation,time_ms,hit_max=generate_batch(model,tokenizer,[prompt],max_new_tokens)
                generations.append(generation[0])
                hit_max_tokens.append(hit_max[0])
                label_times.append(time_ms)
            sentence_time_ms=max(label_times)

        latencies.append(sentence_time_ms)

        for built_example,prompt,generated_pred,hit_max in zip(built_examples,prompts,generations,hit_max_tokens):
            result={}
            result["sentence_id"]=sentence_id
            result["prompt"]=prompt
            result["tokens"]=raw_example["tokens"]
            result["bio_tags"]=raw_example["bio_tags"]
            result["generation"]=generated_pred
            result["task"]=built_example["task"]
            result["label"]=built_example["task"].split()[2]   #"Find all ORG mentions." -> ORG
            result["hit_max_tokens"]=hit_max
            predictions.append(result)

    return predictions,latencies


def parse_onestep_prediction(text):
    """
    "<none>"                      -> [], "none"
    "John Smith <sep> Mary Byrne" -> ["John Smith", "Mary Byrne"], "valid"
    ""                            -> [], "empty"
    same mention twice is kept, because a sentence can contain the same entity twice
    """
    text=text.strip()
    if text=="":
        return [], "empty"
    if text=="<none>":
        return [], "none"

    mentions=[]
    for mention in text.split("<sep>"):
        mention=mention.strip()
        if mention!="" and mention!="<none>":
            mentions.append(mention)
    return mentions, "valid"


def save_predictions(predictions, output_file):
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        for prediction in predictions:
            f.write(json.dumps(prediction, ensure_ascii=False) + "\n")

    print(f"Saved {len(predictions)} predictions to: {output_path}")

def main():
    parser=argparse.ArgumentParser()

    parser.add_argument(
        "--model_name",
        type=str,
        default="TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    )
    parser.add_argument(
        "--adapter_dir",
        type=str,
        required=True,
        help="Path to a trained LoRA checkpoint"
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default="results/inference_onestep.jsonl",
    )


    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--num_sentences",
        type=int,
        default=None
    )

    parser.add_argument("--mode", 
        type=str, 
        default="batch", 
        choices=["batch","multi"]
    )

    parser.add_argument("--num_runs", 
        type=int, 
        default=1
    )

    parser.add_argument("--num_warmup", 
        type=int, 
        default=5
    )

    args=parser.parse_args()
    model, tokenizer = load_model_and_tokenizer(model_name=args.model_name,adapter_dir=args.adapter_dir)

    
    raw_examples =loadDataset(args.num_sentences) 

   
    print(f"Running inference on {len(raw_examples)} validation sentences.")
   
    generate_predictions(model,tokenizer,raw_examples[:args.num_warmup],args.max_new_tokens,args.mode)

    run_latencies=[]
    latencies_per_run=[]
    for run in range(args.num_runs):
        run_predictions,latencies=generate_predictions(model,tokenizer,raw_examples,args.max_new_tokens,args.mode)
        latencies_per_run.append(latencies)
        if run==0:
            predictions=run_predictions   
        run_latencies.append(statistics.mean(latencies))
        print(f"Run {run+1}/{args.num_runs}: avg latency {run_latencies[-1]:.1f} ms/sentence")

    avg_latency=statistics.mean(run_latencies)
    std_latency=statistics.stdev(run_latencies) if len(run_latencies)>1 else 0.0
    print(f"Latency ({args.mode}): {avg_latency:.1f} +- {std_latency:.1f} ms/sentence over {args.num_runs} runs")

    #evaluation against gold
    predictions_by_sentence={}
    for prediction in predictions:
        predictions_by_sentence.setdefault(prediction["sentence_id"],[]).append(prediction)

    total_true_positive,total_false_positive,total_false_negative=0,0,0
    final_count_match=0  #sentences where number of predicted mentions equals number of gold mentions
    empty_outputs=0
    hit_max_tokens_count=0
    sentence_records=[]

    for sentence_id,sentence_data in enumerate(raw_examples):
        gold_mentions=bio_to_mention_conv(sentence_data["tokens"],sentence_data["bio_tags"])

        predicted_pairs=[]  #(label,mention) pair same as gold_mentions
        for prediction in predictions_by_sentence.get(sentence_id,[]):
            mentions,status=parse_onestep_prediction(prediction["generation"])
            prediction["mentions"]=mentions
            prediction["status"]=status
            if status=="empty":
                empty_outputs+=1
            if prediction["hit_max_tokens"]:
                hit_max_tokens_count+=1
            for mention in mentions:
                predicted_pairs.append((prediction["label"],mention))

        metrics=compute_micro_entity_metrics(gold_mentions,predicted_pairs)
        total_true_positive+=metrics["true_positives"]
        total_false_positive+=metrics["false_positives"]
        total_false_negative+=metrics["false_negatives"]

        if len(predicted_pairs)==len(gold_mentions):
            final_count_match+=1

        sentence_records.append({
            "sentence_id":sentence_id,
            "sentence":" ".join(sentence_data["tokens"]),
            "gold_mentions":gold_mentions,
            "final_mentions":predicted_pairs,
            "latency_ms_per_run":[latencies[sentence_id] for latencies in latencies_per_run],
        })

    precision=total_true_positive/(total_true_positive+total_false_positive) if (total_true_positive+total_false_positive)>0 else 0.0
    recall=total_true_positive/(total_true_positive+total_false_negative) if (total_true_positive+total_false_negative)>0 else 0.0
    f1=2*precision*recall/(precision+recall) if (precision+recall)>0 else 0.0

    print(f"Precision: {precision:.4f}  Recall: {recall:.4f}  F1: {f1:.4f}")
    print(f"TP: {total_true_positive}  FP: {total_false_positive}  FN: {total_false_negative}")
    print(f"Final mention count match: {final_count_match/len(raw_examples):.2%}")
    print(f"Empty outputs: {empty_outputs}  Outputs cut off at max_new_tokens: {hit_max_tokens_count}")

    metrics_output={
        "mode":args.mode,
        "num_sentences":len(raw_examples),
        "num_runs":args.num_runs,
        "num_warmup":args.num_warmup,
        "max_new_tokens":args.max_new_tokens,
        "precision":precision,
        "recall":recall,
        "f1":f1,
        "true_positives":total_true_positive,
        "false_positives":total_false_positive,
        "false_negatives":total_false_negative,
        "final_mention_count_match":final_count_match/len(raw_examples),
        "empty_outputs":empty_outputs,
        "hit_max_tokens":hit_max_tokens_count,
        "avg_latency_ms":avg_latency,
        "std_latency_ms":std_latency,
        "latency_per_run_ms":run_latencies,
    }
    metrics_path=args.output_file.replace(".jsonl","_metrics.json")
    Path(metrics_path).parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path,"w",encoding="utf-8") as f:
        json.dump(metrics_output,f,indent=2)
    print(f"Saved metrics to {metrics_path}")

    save_predictions(predictions=predictions,output_file=args.output_file)

    records_path=args.output_file.replace(".jsonl","_sentences.jsonl")
    with open(records_path,"w",encoding="utf-8") as f:
        for record in sentence_records:
            f.write(json.dumps(record,ensure_ascii=False)+"\n")
    print(f"Saved {len(sentence_records)} sentence records to {records_path}")
    
   

if __name__=="__main__":
    main()