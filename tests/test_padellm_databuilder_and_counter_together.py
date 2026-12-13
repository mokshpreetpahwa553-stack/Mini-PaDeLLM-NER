from src.data.padellm_databuilder_and_counter_together import build_padellm_together_examples

def test_padellm_together_apple_sentence():
    tokens =["Apple", "hired", "John", "Smith", "in", "Dublin", "."]
    bio_tags =["B-ORG", "O", "B-PER", "I-PER", "O", "B-LOC", "O"]

    examples =build_padellm_together_examples(tokens, bio_tags, sentence_id=0)

    assert len(examples)==4

    assert examples[0]["label"]=="ORG"
    assert examples[0]["output"]=="1\n<mention 1>Apple"

    assert examples[1]["label"]=="MISC"
    assert examples[1]["output"]=="0"

    assert examples[2]["label"]=="PER"
    assert examples[2]["output"]=="1\n<mention 1>John Smith"

    assert examples[3]["label"]=="LOC"
    assert examples[3]["output"]=="1\n<mention 1>Dublin"


def test_padellm_together_prompt_matches_paper():
    tokens =["Apple", "hired", "John", "Smith", "in", "Dublin", "."]
    bio_tags =["B-ORG", "O", "B-PER", "I-PER", "O", "B-LOC", "O"]

    examples =build_padellm_together_examples(tokens, bio_tags, sentence_id=0)

    prompt =f"{examples[0]['input']}\n{examples[0]['task']}"
    assert prompt=="text:\nApple hired John Smith in Dublin .\nentity type:\nORG\n\n<num>"

    assert examples[0]["input"]=="text:\nApple hired John Smith in Dublin ."
    assert examples[0]["task"]=="entity type:\nORG\n\n<num>"


def test_padellm_together_two_mentions_same_label():
    tokens =["Alice", "met", "Bob", "in", "Paris", "."]
    bio_tags =["B-PER", "O", "B-PER", "O", "B-LOC", "O"]

    examples =build_padellm_together_examples(tokens, bio_tags, sentence_id=1)

    #ORG 0 + MISC 0 + PER 2 + LOC 1
    assert len(examples)==5

    per_examples=[example for example in examples if example["label"]=="PER"]
    assert len(per_examples)==2

    
    assert per_examples[0]["output"]=="2\n<mention 1>Alice"
    assert per_examples[0]["mention_index"]==1

    assert per_examples[1]["output"]=="2\n<mention 2>Bob"
    assert per_examples[1]["mention_index"]==2

    
    assert per_examples[0]["task"]==per_examples[1]["task"]=="entity type:\nPER\n\n<num>"


def test_padellm_together_repeated_mention_is_kept():
    tokens =["Germany", "beat", "Germany", "."]
    bio_tags =["B-LOC", "O", "B-LOC", "O"]

    examples =build_padellm_together_examples(tokens, bio_tags, sentence_id=2)

    loc_examples=[example for example in examples if example["label"]=="LOC"]

    
    assert len(loc_examples)==2
    assert loc_examples[0]["output"]=="2\n<mention 1>Germany"
    assert loc_examples[1]["output"]=="2\n<mention 2>Germany"


def test_padellm_together_no_entities():
    tokens =["The", "weather", "was", "nice", "."]
    bio_tags =["O", "O", "O", "O", "O"]

    examples =build_padellm_together_examples(tokens, bio_tags, sentence_id=3)

    #one count-only example per label
    assert len(examples)==4
    assert [example["label"] for example in examples]==["ORG", "MISC", "PER", "LOC"]

    for example in examples:
        assert example["output"]=="0"
        assert example["mention_index"]==0
        assert example["input"]=="text:\nThe weather was nice ."


def test_padellm_together_metadata():
    tokens =["Peter", "Blackburn"]
    bio_tags =["B-PER", "I-PER"]

    examples =build_padellm_together_examples(tokens, bio_tags, sentence_id=7)

    for example in examples:
        assert example["format"]=="padellm_together"
        assert example["sentence_id"]==7

    per_example=[example for example in examples if example["label"]=="PER"][0]
    assert per_example["output"]=="1\n<mention 1>Peter Blackburn"


def test_padellm_together_number_of_examples():
    #number of examples =number of gold mentions + number of labels with zero mentions
    tokens =["EU", "rejects", "German", "call", "to", "boycott", "British", "lamb", "."]
    bio_tags =["B-ORG", "O", "B-MISC", "O", "O", "O", "B-MISC", "O", "O"]

    examples =build_padellm_together_examples(tokens, bio_tags, sentence_id=0)

    

    misc_examples=[example for example in examples if example["label"]=="MISC"]
    assert misc_examples[0]["output"]=="2\n<mention 1>German"
    assert misc_examples[1]["output"]=="2\n<mention 2>British"
