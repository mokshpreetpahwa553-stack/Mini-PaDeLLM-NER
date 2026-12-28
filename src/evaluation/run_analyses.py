'''
this script runs the three analyses (Days 19-21) on the per-sentence record files in results/analysis

A: latency vs number of gold mentions in the sentence (0, 1, 2, 3, 4+), for all 7 latency runs
B: 50 random errors for each PaDeLLM, put into the paper's error types
   (count mismatch / index inaccuracy / ground-truth issue) + "removed by de-dup"
C: mentions predicted under more than one label, and F1 with vs without de-duplication
   (only inference, nothing is retrained)

no GPU needed, everything comes from the _sentences.jsonl files

output:
results/analysis/latency_vs_mentions.png
results/analysis/analysis_a_latency_vs_mentions.json
results/analysis/analysis_b_errors.json
results/analysis/analysis_c_deduplication.json
'''

import json
import random
import statistics
from collections import Counter, defaultdict

from src.data.padellm_deduplication import de_deplication
from src.data.bio_to_mentions_converter import bio_to_mention_conv
from src.evaluation.entity_metrics import compute_micro_entity_metrics

ANALYSIS_DIR="results/analysis/"
LABELS=["ORG","MISC","PER","LOC"]
BUCKETS=["0","1","2","3","4+"]

LATENCY_RUNS=[
    ("AutoReg-Struct","autoreg_200"),
    ("PaDeLLM two-adapter batch","padellm_200_batch"),
    ("PaDeLLM two-adapter multi","padellm_200_multi"),
    ("PaDeLLM joint batch","padellm_together_200_batch"),
    ("PaDeLLM joint multi","padellm_together_200_multi"),
    ("OneStep batch","onestep_200_batch"),
    ("OneStep multi","onestep_200_multi"),
]

PADELLM_DEV_RUNS=["padellm_dev_full","padellm_together_dev_full","padellm_together_masked_dev_full"]


def load_records(name):
    with open(ANALYSIS_DIR+name+"_sentences.jsonl",encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def as_tuples(mentions):
    return [tuple(m) for m in mentions]


def bucket(number_of_mentions):
    return "4+" if number_of_mentions>=4 else str(number_of_mentions)


def micro_f1(records,predictions_of):
    #predictions_of(record) gives the list of (label, mention) predicted for that sentence
    tp,fp,fn=0,0,0
    for record in records:
        metrics=compute_micro_entity_metrics(gold_mentions=as_tuples(record["gold_mentions"]),predicted_mentions=predictions_of(record))
        tp+=metrics["true_positives"]
        fp+=metrics["false_positives"]
        fn+=metrics["false_negatives"]
    precision=tp/(tp+fp) if (tp+fp)>0 else 0.0
    recall=tp/(tp+fn) if (tp+fn)>0 else 0.0
    f1=(2*precision*recall)/(precision+recall) if (precision+recall)>0 else 0.0
    return {"precision":precision,"recall":recall,"f1":f1,"true_positives":tp,"false_positives":fp,"false_negatives":fn}


# ---------------- Analysis A ----------------

def analysis_a():
    output={}
    for method,file_name in LATENCY_RUNS:
        records=load_records(file_name)
        row={}
        for b in BUCKETS:
            #latency of one sentence = mean of its 3 runs
            latencies=[statistics.mean(r["latency_ms_per_run"]) for r in records if bucket(len(r["gold_mentions"]))==b]
            row[b]={"n":len(latencies),"mean_ms":statistics.mean(latencies),"std_ms":statistics.stdev(latencies),"median_ms":statistics.median(latencies)}
        row["overall_ms"]=statistics.mean(statistics.mean(r["latency_ms_per_run"]) for r in records)
        row["ratio_4plus_to_0"]=row["4+"]["mean_ms"]/row["0"]["mean_ms"]
        output[method]=row

    for method in output:
        output[method]["speedup_vs_autoreg"]={b:output["AutoReg-Struct"][b]["mean_ms"]/output[method][b]["mean_ms"] for b in BUCKETS}

    output["by_most_mentions_under_one_label"]=analysis_a_one_label()

    with open(ANALYSIS_DIR+"analysis_a_latency_vs_mentions.json","w",encoding="utf-8") as f:
        json.dump(output,f,indent=1)
    plot_a(output)

    print("Analysis A: mean latency (ms) by number of gold mentions")
    print("method".ljust(28),*[b.rjust(8) for b in BUCKETS])
    for method,_ in LATENCY_RUNS:
        print(method.ljust(28),*[f"{output[method][b]['mean_ms']:8.1f}" for b in BUCKETS])
    return output


def most_mentions_under_one_label(record):
    counts=Counter(label for label,_ in record["gold_mentions"])
    return max(counts.values()) if counts else 0


def analysis_a_one_label():
    #same as above, but groups by the most gold mentions under ONE label (0, 1, 2, 3+)
    #OneStep writes all mentions of a label one after another, PaDeLLM writes every mention in its own sequence,
    #so long same-label lists should be where PaDeLLM wins
    one_label_buckets=["0","1","2","3+"]
    one_label_bucket=lambda n:"3+" if n>=3 else str(n)
    output={"groups":{}}
    for method,file_name in LATENCY_RUNS:
        records=load_records(file_name)
        output["groups"][method]={}
        for b in one_label_buckets:
            latencies=[statistics.mean(r["latency_ms_per_run"]) for r in records if one_label_bucket(most_mentions_under_one_label(r))==b]
            output["groups"][method][b]={"n":len(latencies),"mean_ms":statistics.mean(latencies)}

    #sentences with 4+ mentions in total, split by whether one label has 3 or more of them
    joint={r["sentence_id"]:r for r in load_records("padellm_together_200_multi")}
    onestep={r["sentence_id"]:r for r in load_records("onestep_200_multi")}
    output["four_plus_total_split"]={}
    for name,condition in [("at most 2 under any label",lambda n:n<=2),("3 or more under one label",lambda n:n>=3)]:
        ids=[i for i,r in joint.items() if len(r["gold_mentions"])>=4 and condition(most_mentions_under_one_label(r))]
        joint_ms=statistics.mean(statistics.mean(joint[i]["latency_ms_per_run"]) for i in ids)
        onestep_ms=statistics.mean(statistics.mean(onestep[i]["latency_ms_per_run"]) for i in ids)
        output["four_plus_total_split"][name]={"n":len(ids),"joint_multi_ms":joint_ms,"onestep_multi_ms":onestep_ms,"onestep_over_joint":onestep_ms/joint_ms}

    print("\nAnalysis A, grouped by the most mentions under one label (joint multi vs OneStep multi, ms)")
    for b in one_label_buckets:
        j=output["groups"]["PaDeLLM joint multi"][b]
        o=output["groups"]["OneStep multi"][b]
        print(f"{b:>3} n={j['n']:3}  joint {j['mean_ms']:7.1f}  OneStep {o['mean_ms']:7.1f}  ratio {o['mean_ms']/j['mean_ms']:.2f}")
    for name,o in output["four_plus_total_split"].items():
        print(f"4+ total, {name}: n={o['n']}  joint {o['joint_multi_ms']:.1f}  OneStep {o['onestep_multi_ms']:.1f}  ratio {o['onestep_over_joint']:.2f}")
    return output


def plot_a(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x=range(len(BUCKETS))
    n=[output["AutoReg-Struct"][b]["n"] for b in BUCKETS]
    colours={"PaDeLLM two-adapter":"#257de0","PaDeLLM joint":"#f47230","OneStep":"#00b894"}
    text,text2,grid="#191919","#666666","#e6e6e6"
    plt.rcParams.update({"font.size":10,"axes.edgecolor":text2,"axes.labelcolor":text,"xtick.color":text2,"ytick.color":text2})
    fig,(ax1,ax2)=plt.subplots(1,2,figsize=(12,5.4),dpi=150)
    x_labels=[f"{b}\n(n={c})" for b,c in zip(BUCKETS,n)]

    def style(ax,y_label,title):
        ax.set_xticks(list(x))
        ax.set_xticklabels(x_labels)
        ax.set_xlabel("Gold mentions in the sentence")
        ax.set_ylabel(y_label)
        ax.set_title(title,loc="left",color=text,fontsize=11,fontweight="bold")
        ax.grid(axis="y",color=grid,lw=0.8)
        ax.set_axisbelow(True)
        for side in ["top","right"]:
            ax.spines[side].set_visible(False)

    ax1.plot(x,[output["AutoReg-Struct"][b]["mean_ms"] for b in BUCKETS],color="#4d4d4d",lw=2,marker="o",ms=6,label="AutoReg-Struct")
    for family,colour in colours.items():
        for mode,line,marker in [("multi","-","o"),("batch","--","s")]:
            name=f"{family} {mode}"
            ax1.plot(x,[output[name][b]["mean_ms"] for b in BUCKETS],color=colour,lw=2,ls=line,marker=marker,ms=6,label=name)
            ax2.plot(x,[output[name]["speedup_vs_autoreg"][b] for b in BUCKETS],color=colour,lw=2,ls=line,marker=marker,ms=6,label=name)
    ax2.axhline(1,color="#4d4d4d",lw=1.2)
    ax2.text(4.05,1.15,"AutoReg = 1×",color=text2,fontsize=9,ha="right")

    style(ax1,"Mean latency per sentence (ms)","A. Latency by number of gold mentions")
    style(ax2,"Speedup over AutoReg-Struct (×)","B. Speedup shrinks as sentences get more mentions")
    ax1.set_ylim(0,1800)
    ax2.set_ylim(0,15.5)
    handles,labels=ax1.get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",ncol=4,frameon=False,fontsize=9,bbox_to_anchor=(0.5,0.045))
    fig.text(0.01,0.005,"200 CoNLL-2003 dev sentences, T4, one Colab session (26 Dec). Each point = mean over sentences of the 3-run mean. Solid = multi, dashed = batch.",fontsize=8,color=text2)
    fig.tight_layout(rect=(0,0.16,1,1))
    fig.savefig(ANALYSIS_DIR+"latency_vs_mentions.png",facecolor="white")


# ---------------- Analysis B ----------------

#I read all 100 sampled errors myself. These are the ones where the gold annotation is the problem
#(gold clearly wrong or missing, or the sentence is split in the middle of a name so the model cannot see the full name).
#Debatable boundary conventions (e.g. "1993 BellSouth Classic" with the year) are NOT counted here, they stay model errors.
GROUND_TRUTH_ISSUES={
    "padellm_dev_full":{
        (393,"LOC"):'sentence split in the middle of "Berlin Grand Prix"; gold MISC Berlin, model can only see "Berlin"',
        (1493,"PER"):"gold misses PER Cotti (a person, the Swiss foreign minister); the prediction is right",
        (1646,"ORG"):'"Burj al-Laqlaq Society" is gold LOC; it is an organisation, the model says ORG',
        (1728,"ORG"):'dateline "BIRMINGHAM , England" has BIRMINGHAM as gold ORG; datelines are LOC everywhere else',
        (2662,"MISC"):'headline "TATTERSALLS BREEDERS STAKES" has gold "TATTERSALLS BREEDERS" without STAKES',
        (2665,"MISC"):'sentence starts with "Stakes", the end of a name split over two lines; gold MISC Stakes',
    },
    "padellm_together_dev_full":{
        (260,"ORG"):'"SAN FRANCISCO AT NEW YORK": both are baseball teams, gold has ORG for one and LOC for the other',
        (694,"ORG"):"gold has no entities; NYMEX is an exchange (ORG), like LIFFE in other sentences",
        (1149,"MISC"):'"St. Louis-based" split over two sentences; gold MISC "asset-St ."',
        (1150,"MISC"):'second half of the same split; gold MISC "Louis"',
        (1828,"LOC"):'"gave Texas a 2-0 lead": Texas is the baseball team, gold LOC',
        (1834,"LOC"):'"Texas manager ... from Cleveland": gold Texas LOC but Cleveland ORG in the same sentence',
        (2517,"LOC"):'"one Montreal hit": Montreal is the team, gold LOC; model says ORG',
        (2517,"ORG"):"same sentence, the other half of the Montreal label swap",
        (2943,"LOC"):'"Philippine president": nationality adjective is gold LOC; CoNLL uses MISC for these',
        (3068,"MISC"):'"Bahraini village": nationality adjective gold LOC; model says MISC',
        (3070,"MISC"):'"Bahraini" gold LOC again and "Turkish-operated" not annotated (like "Ontario-based", it should be MISC)',
    },
}


def label_errors(records):
    #one error = one (sentence, label) where the final mentions of that label are not the gold mentions
    errors=[]
    for r in records:
        for label in LABELS:
            gold=sorted(m for l,m in r["gold_mentions"] if l==label)
            predicted=sorted(m for l,m in r["final_mentions"] if l==label)
            if gold==predicted:
                continue
            raw=sorted(m["mention"] for m in r["raw_mentions"] if m["label"]==label and m["mention"])
            if r["predicted_counts"][label]!=r["gold_counts"][label]:
                category="count mismatch"
            elif raw!=gold:
                category="index inaccuracy"
            else:
                category="removed by de-dup"
            errors.append({"sentence_id":r["sentence_id"],"label":label,"sentence":r["sentence"],
                           "gold":gold,"predicted":predicted,"raw_before_dedup":raw,
                           "gold_count":r["gold_counts"][label],"predicted_count":r["predicted_counts"][label],
                           "auto_category":category})
    return errors


def analysis_b(sample_size=50,seed=42):
    output={}
    for name in ["padellm_dev_full","padellm_together_dev_full"]:
        records=load_records(name)
        errors=label_errors(records)
        random.seed(seed)
        sample=sorted(random.sample(errors,sample_size),key=lambda e:(e["sentence_id"],e["label"]))

        for e in sample:
            key=(e["sentence_id"],e["label"])
            e["category"]="ground-truth issue" if key in GROUND_TRUTH_ISSUES[name] else e["auto_category"]
            e["ground_truth_reason"]=GROUND_TRUTH_ISSUES[name].get(key,"")
            e["count_direction"]=""
            if e["auto_category"]=="count mismatch":
                e["count_direction"]="under-count" if e["predicted_count"]<e["gold_count"] else "over-count"

        #over the whole population: too few vs too many, and over-counts that just repeat a mention
        under,over,repeat=0,0,0
        for r in records:
            for label in LABELS:
                gold_count,predicted_count=r["gold_counts"][label],r["predicted_counts"][label]
                if predicted_count<gold_count:
                    under+=1
                elif predicted_count>gold_count:
                    over+=1
                    raw=[m["mention"] for m in r["raw_mentions"] if m["label"]==label and m["mention"]]
                    gold=[m for l,m in r["gold_mentions"] if l==label]
                    if len(set(raw))<len(raw) and len(set(gold))==len(gold):
                        repeat+=1

        output[name]={"errors_total":len(errors),
                      "errors_total_by_auto_category":dict(Counter(e["auto_category"] for e in errors)),
                      "sample_size":sample_size,"seed":seed,
                      "sample_by_category":dict(Counter(e["category"] for e in sample)),
                      "sample_count_mismatch_direction":dict(Counter(e["count_direction"] for e in sample if e["category"]=="count mismatch")),
                      "label_count_errors":{"under_count":under,"over_count":over,"over_count_repeating_a_mention":repeat},
                      "sample":sample}

    with open(ANALYSIS_DIR+"analysis_b_errors.json","w",encoding="utf-8") as f:
        json.dump(output,f,indent=1,ensure_ascii=False)

    print("\nAnalysis B")
    for name,o in output.items():
        print(name,"errors:",o["errors_total"],"sample:",o["sample_by_category"],"count errors:",o["label_count_errors"])
    return output


# ---------------- Analysis C ----------------

def multi_label_groups(record):
    #mention text -> raw predictions of it, only when it was predicted under more than one label
    by_text=defaultdict(list)
    for m in record["raw_mentions"]:
        if m["mention"]:
            by_text[m["mention"]].append(m)
    return {text:ms for text,ms in by_text.items() if len(set(m["label"] for m in ms))>1}


def analysis_c():
    output={}
    for name in PADELLM_DEV_RUNS:
        records=load_records(name)

        #sanity check: running de_deplication on the raw predictions gives exactly the final mentions
        for r in records:
            predictions=[dict(m,sentence_id=r["sentence_id"]) for m in r["raw_mentions"]]
            deduplicated=sorted((p["label"],p["mention"]) for p in de_deplication(predictions))
            assert deduplicated==sorted(as_tuples(r["final_mentions"])),r["sentence_id"]

        without_dedup=micro_f1(records,lambda r:[(m["label"],m["mention"]) for m in r["raw_mentions"] if m["mention"]])
        with_dedup=micro_f1(records,lambda r:as_tuples(r["final_mentions"]))

        groups,predictions_involved,sentences=0,0,set()
        pairs,outcomes=Counter(),Counter()
        examples=[]
        for r in records:
            gold=set(as_tuples(r["gold_mentions"]))
            for text,ms in multi_label_groups(r).items():
                labels=sorted(set(m["label"] for m in ms))
                groups+=1
                predictions_involved+=len(ms)
                sentences.add(r["sentence_id"])
                pairs["+".join(labels)]+=1
                kept=max(ms,key=lambda m:m["probability"])["label"]
                correct=[l for l in labels if (l,text) in gold]
                if not correct:
                    outcome="no predicted label is correct"
                elif kept in correct:
                    outcome="de-dup kept the correct label"
                else:
                    outcome="de-dup kept a wrong label"
                outcomes[outcome]+=1
                if len(examples)<10:
                    examples.append({"sentence_id":r["sentence_id"],"sentence":r["sentence"],"mention":text,
                                     "probability_per_label":{m["label"]:m["probability"] for m in ms},
                                     "gold_labels":sorted(l for l,t in gold if t==text),"kept":kept})

        output[name]={"multi_label_mentions":groups,"predictions_involved":predictions_involved,
                      "sentences_affected":len(sentences),"label_pairs":dict(pairs.most_common()),
                      "outcomes":dict(outcomes),"without_dedup":without_dedup,"with_dedup":with_dedup,
                      "f1_gain_from_dedup":with_dedup["f1"]-without_dedup["f1"],"examples":examples}

    #OneStep has no probabilities, so the paper's de-dup cannot be used; only count multi-label mentions
    by_text,gold={},{}
    with open("results/onestep_dev_full.jsonl",encoding="utf-8") as f:
        for line in f:
            row=json.loads(line)
            gold[row["sentence_id"]]=set(bio_to_mention_conv(tokens=row["tokens"],tags=row["bio_tags"]))
            for m in row["mentions"]:
                by_text.setdefault((row["sentence_id"],m),[]).append(row["label"])
    onestep_groups,onestep_outcomes,onestep_pairs=0,Counter(),Counter()
    for (sentence_id,text),labels in by_text.items():
        labels=sorted(set(labels))
        if len(labels)<2:
            continue
        onestep_groups+=1
        onestep_pairs["+".join(labels)]+=1
        onestep_outcomes["one label is correct" if any((l,text) in gold[sentence_id] for l in labels) else "no predicted label is correct"]+=1
    output["onestep_dev_full"]={"multi_label_mentions":onestep_groups,"label_pairs":dict(onestep_pairs.most_common()),
                                "outcomes":dict(onestep_outcomes),
                                "note":"no probabilities, so no de-dup; every multi-label mention gives at least one FP"}

    with open(ANALYSIS_DIR+"analysis_c_deduplication.json","w",encoding="utf-8") as f:
        json.dump(output,f,indent=1,ensure_ascii=False)

    print("\nAnalysis C")
    for name in PADELLM_DEV_RUNS:
        o=output[name]
        print(f"{name}: multi-label {o['multi_label_mentions']}, F1 without dedup {o['without_dedup']['f1']:.4f}, with {o['with_dedup']['f1']:.4f}, outcomes {o['outcomes']}")
    print("onestep_dev_full: multi-label",onestep_groups,dict(onestep_outcomes))
    return output


if __name__=="__main__":
    analysis_a()
    analysis_b()
    analysis_c()
