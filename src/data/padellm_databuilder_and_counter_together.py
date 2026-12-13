from src.data.bio_to_mentions_converter import bio_to_mention_conv
"""this module converts the dataset into the format of the original PaDeLLM-NER paper,
where ONE model learns both the count and the mention (counter and data builder together)"""

"""
Format taken from the official PaDeLLM-NER code (infer/padellm_multigpus_eng.py):

prompt:  text:\n{sentence}\nentity type:\n{label}\n\n<num>
output:  {count}\n<mention {n}>{mention}

For each gold mention, we create one example. The count of that label is put in front
of every mention, so the count is learned once per mention:

Japan beat Syria .

Gold mentions:
("LOC", "Japan")
("LOC", "Syria")

Input:  text:\nJapan beat Syria .
Task:   entity type:\nLOC\n\n<num>
Output: 2\n<mention 1>Japan

Input:  text:\nJapan beat Syria .
Task:   entity type:\nLOC\n\n<num>
Output: 2\n<mention 2>Syria

For each label with zero mentions, we create one example where the model only predicts the count:

Input:  text:\nJapan beat Syria .
Task:   entity type:\nORG\n\n<num>
Output: 0

number of examples = number of gold mentions + number of labels with zero mentions
"""

def build_padellm_together_examples(tokens, bio_tags, sentence_id):
    output = []
    gold_mentions = bio_to_mention_conv(tokens,bio_tags)
    sentence = " ".join(tokens)

    ner_labels_and_mentions={"ORG": [],"MISC": [], "PER": [], "LOC": []}   #same label order as the paper's code
    for label,entity_text in gold_mentions:
        ner_labels_and_mentions[label].append(entity_text)

    for label,mentions in ner_labels_and_mentions.items():
        count=len(mentions)

        if count==0:
            dic={}
            dic["input"]=f"text:\n{sentence}"
            dic["task"]=f"entity type:\n{label}\n\n<num>"
            dic["output"]="0"
            dic["format"]="padellm_together"
            dic["sentence_id"]=sentence_id
            dic["label"]=label
            dic["mention_index"]=0
            output.append(dic)
            continue

        for mention_index,mention in enumerate(mentions,start=1):
            dic={}
            dic["input"]=f"text:\n{sentence}"
            dic["task"]=f"entity type:\n{label}\n\n<num>"
            dic["output"]=f"{count}\n<mention {mention_index}>{mention}"
            dic["format"]="padellm_together"
            dic["sentence_id"]=sentence_id
            dic["label"]=label
            dic["mention_index"]=mention_index
            output.append(dic)

    return output