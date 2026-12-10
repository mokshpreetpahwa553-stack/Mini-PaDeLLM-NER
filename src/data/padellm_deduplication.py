'''
this script contains code that removes duplicate mentions for a same sentence

PaDeLLM de-duplication: when the SAME mention text in a sentence is predicted
under DIFFERENT labels (e.g. "German" as ORG and as MISC), keep only the label
whose prediction has the highest probability.

Fix (dev eval): predictions of the same text under the SAME label are kept,
because a sentence can genuinely contain the same entity twice
(e.g. "Germany beat Italy ... Germany ..." -> two LOC "Germany" gold mentions).
The old version collapsed these into one and turned the second into a false negative.
'''

def de_deplication(predictions_dic):
    grouped_sentences_according_to_sentenceid_and_mention={}

    for prediction in predictions_dic:
        sentence_id=prediction["sentence_id"]
        mention=prediction["mention"]
        if mention=="" or mention is None:
            continue
        lst=grouped_sentences_according_to_sentenceid_and_mention.get((sentence_id,mention) , [])

        lst.append({
            "sentence_id":sentence_id,
            "label": prediction["label"],
            "mention":mention,
            "probability":prediction["probability"],
            "mention_index": prediction["mention_index"],
            "prediction":prediction["prediction"],
            "status": prediction["status"],
            })
        grouped_sentences_according_to_sentenceid_and_mention[(sentence_id, mention)]=lst

    deduplicated_predictions=[]

    for predictions in grouped_sentences_according_to_sentenceid_and_mention.values():
        # winning label = label of the most probable prediction (ties -> first one)
        best_prediction = max(predictions,key=lambda prediction:prediction["probability"])
        winning_label = best_prediction["label"]

        # keep every prediction of the winning label (same-label repeats are real mentions)
        for prediction in predictions:
            if prediction["label"]==winning_label:
                deduplicated_predictions.append(prediction)

    return deduplicated_predictions
