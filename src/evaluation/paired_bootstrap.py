import json
from src.evaluation.entity_metrics import compute_micro_entity_metrics
from src.data.bio_to_mentions_converter import bio_to_mention_conv
import random


def load_autoreg():
    path = "results/parsed_inferenced_autoreg_struct.jsonl"

    records = {}
    with open(path, "r", encoding="utf-8") as file:

        for line in file:
            if not line.strip():
                continue

            whole_line=json.loads(line)
            metrics=whole_line["sentence_metrics"]

            records[whole_line["sentence_id"]] = {
                "true_positives": metrics["true_positives"],
                "false_positives": metrics["false_positives"],
                "false_negatives": metrics["false_negatives"]
            } 


    return records

def load_padellm(file_name, use_dedup=True):
    path = f"results/{file_name}"

    records = {}
    with open(path, "r", encoding="utf-8") as file:

        for line in file:
            if not line.strip():
                continue

            whole_line=json.loads(line)

            gold=[]
            for mention in whole_line["gold_mentions"]:
                gold.append(tuple(mention))

            if use_dedup:
                predicted=[]
                for mention in whole_line["final_mentions"]:
                    predicted.append(tuple(mention))
            else:
                #every raw mention before deduplication, empty mentions are skipped
                predicted=[]
                for mention in whole_line["raw_mentions"]:
                    if mention:
                        predicted.append((mention["label"],mention["mention"]))


            metrics=compute_micro_entity_metrics(gold_mentions=gold,predicted_mentions=predicted)

            records[whole_line["sentence_id"]] = {
                "true_positives": metrics["true_positives"],
                "false_positives": metrics["false_positives"],
                "false_negatives": metrics["false_negatives"]
            }

    return records

def load_onestep():
    path="results/onestep_dev_full.jsonl"
    sentence_id__maps_to_its_gold_and_prediction={}

    with open(path, "r", encoding="utf-8") as file:
        #lop 1 it connects each sentence to its gold and predicitons, as for each each sentence in onestep we have 4 lines
        for line in file:

            whole_line=json.loads(line)
            sentence_id=whole_line["sentence_id"]

            if sentence_id not in sentence_id__maps_to_its_gold_and_prediction:
                gold_mentions=bio_to_mention_conv(tokens=whole_line["tokens"], tags=whole_line["bio_tags"])
                gold_mntions = []
                for mention in gold_mentions:
                    gold_mntions.append(tuple(mention))
                sentence_id__maps_to_its_gold_and_prediction[sentence_id]={
                    "gold":gold_mntions,
                    "predictions":[]
                }


            label=whole_line["label"]
            for mention in whole_line["mentions"]:
                sentence_id__maps_to_its_gold_and_prediction[sentence_id]["predictions"].append((label,mention))


    #loop2, its for going over mapping dic, and calculationg metrics
    records={}
    for sentence_id,gold_and_predictions in sentence_id__maps_to_its_gold_and_prediction.items():
        metrics = compute_micro_entity_metrics(gold_mentions=gold_and_predictions["gold"],predicted_mentions=gold_and_predictions["predictions"])

        records[sentence_id]={
            "true_positives": metrics["true_positives"],
            "false_positives": metrics["false_positives"],
            "false_negatives": metrics["false_negatives"]
        }   

    return records


"""counts here is dic from load functions, it contains number of TP,FP and FN"""
def f1_from_counts(counts):
    total_true_positives,total_false_positives,total_false_negatives=0,0,0

    for count in counts.values():
        total_true_positives+=count["true_positives"]
        total_false_positives+=count["false_positives"]
        total_false_negatives+=count["false_negatives"]

    precision = total_true_positives / (total_true_positives + total_false_positives) if (total_true_positives + total_false_positives) >0 else 0
    recall = total_true_positives / (total_true_positives + total_false_negatives) if (total_true_positives + total_false_negatives) >0 else 0

    F1 = (2*precision*recall) / (precision+recall) if (precision+recall) > 0 else 0

    return {
        "total_true_positives":total_true_positives,
        "total_false_positives":total_false_positives,
        "total_false_negatives":total_false_negatives,
        "precision":precision,
        "recall":recall,
        "F1":F1
    }

"""sampled_ids can have the same id more than once (sampling with replacement),
so we sum over the list directly, a dict would keep every id only once"""
def f1_on_sample(counts, sampled_ids):
    total_true_positives,total_false_positives,total_false_negatives=0,0,0

    for sentence_id in sampled_ids:
        total_true_positives+=counts[sentence_id]["true_positives"]
        total_false_positives+=counts[sentence_id]["false_positives"]
        total_false_negatives+=counts[sentence_id]["false_negatives"]

    precision = total_true_positives / (total_true_positives + total_false_positives) if (total_true_positives + total_false_positives) >0 else 0
    recall = total_true_positives / (total_true_positives + total_false_negatives) if (total_true_positives + total_false_negatives) >0 else 0

    return (2*precision*recall) / (precision+recall) if (precision+recall) > 0 else 0


"""counts_a and counts_b are 2 diff dict from  load functions
both models are scored on the SAME sampled sentences every time, thats what makes it paired"""
def paired_bootstrap(counts_a, counts_b, num_samples=1000, seed=42):
    random.seed(seed)
    if counts_a.keys()!=counts_b.keys():
        raise ValueError("Sentence IDs dont match")

    ids=sorted(counts_a.keys())
    observed_difference=f1_from_counts(counts_a)["F1"]-f1_from_counts(counts_b)["F1"]

    differences=[]
    for _ in range(num_samples):
        sampled_ids=random.choices(ids, k=len(ids))
        differences.append(f1_on_sample(counts_a,sampled_ids)-f1_on_sample(counts_b,sampled_ids))

    differences.sort()
    lower=differences[int(0.025*num_samples)]
    upper=differences[int(0.975*num_samples)-1]

    #how often B was at least as good as A on a resampled dev set
    fraction_b_at_least_as_good=sum(1 for d in differences if d<=0)/num_samples

    return {
        "observed_difference":observed_difference,
        "ci_95_lower":lower,
        "ci_95_upper":upper,
        "fraction_b_at_least_as_good":fraction_b_at_least_as_good,
        "within_noise":lower<=0<=upper,
        "num_samples":num_samples,
        "seed":seed
    }


if __name__ == "__main__":
    """counts_dic=load_autoreg()

    print(f"total_sentences: {len(counts_dic)}")
    print(f"autoreg: {f1_from_counts(counts_dic)}")

    for file_name in ["analysis/padellm_dev_full_sentences.jsonl","analysis/padellm_together_dev_full_sentences.jsonl","analysis/padellm_together_masked_dev_full_sentences.jsonl"]:
        for use_dedup in [True,False]:
            counts_dic=load_padellm(file_name,use_dedup=use_dedup)
            print(f"{file_name} dedup={use_dedup} sentences: {len(counts_dic)} {f1_from_counts(counts_dic)}")

    counts_dic=load_onestep()
    print(f"total_sentences: {len(counts_dic)}")
    print(f"onestep: {f1_from_counts(counts_dic)}")"""

    models={
        "AutoReg-Struct":load_autoreg(),
        "OneStep":load_onestep(),
        "PaDeLLM two-adapter":load_padellm("analysis/padellm_dev_full_sentences.jsonl"),
        "PaDeLLM two-adapter (no de-dup)":load_padellm("analysis/padellm_dev_full_sentences.jsonl",use_dedup=False),
        "PaDeLLM joint":load_padellm("analysis/padellm_together_dev_full_sentences.jsonl"),
        "PaDeLLM joint (no de-dup)":load_padellm("analysis/padellm_together_dev_full_sentences.jsonl",use_dedup=False),
        "PaDeLLM joint masked":load_padellm("analysis/padellm_together_masked_dev_full_sentences.jsonl"),
        "PaDeLLM joint masked (no de-dup)":load_padellm("analysis/padellm_together_masked_dev_full_sentences.jsonl",use_dedup=False),
    }

    #sanity check: same sentences and same gold everywhere
    for name,counts in models.items():
        gold_total=sum(c["true_positives"]+c["false_negatives"] for c in counts.values())
        print(f"{name}: sentences {len(counts)}, gold {gold_total}, F1 {f1_from_counts(counts)['F1']:.4f}")
        assert len(counts)==3250 and gold_total==5942, name

    #(A, B): difference is F1 of A - F1 of B
    comparisons=[
        ("PaDeLLM joint","PaDeLLM two-adapter"),
        ("OneStep","PaDeLLM joint"),
        ("PaDeLLM joint","AutoReg-Struct"),
        ("PaDeLLM joint","PaDeLLM joint masked"),
        ("OneStep","AutoReg-Struct"),
        ("PaDeLLM two-adapter","PaDeLLM two-adapter (no de-dup)"),
        ("PaDeLLM joint","PaDeLLM joint (no de-dup)"),
        ("PaDeLLM joint masked","PaDeLLM joint masked (no de-dup)"),
    ]

    results=[]
    print()
    for a,b in comparisons:
        result=paired_bootstrap(models[a],models[b])
        result["model_a"]=a
        result["model_b"]=b
        results.append(result)
        verdict="within noise" if result["within_noise"] else "real"
        print(f"{a} vs {b}: {100*result['observed_difference']:+.2f} F1, 95% CI [{100*result['ci_95_lower']:+.2f}, {100*result['ci_95_upper']:+.2f}], B at least as good in {100*result['fraction_b_at_least_as_good']:.1f}% -> {verdict}")

    with open("results/analysis/bootstrap_dev.json","w",encoding="utf-8") as f:
        json.dump(results,f,indent=1)
    print("\nSaved results/analysis/bootstrap_dev.json")
