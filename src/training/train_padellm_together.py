#it trains the joint PaDeLLM (counter + data builder in one model, paper format)
"""

- argparse allows the user to choose a model from the command line using
  --model_name. If no model is given, TinyLlama is used by default.

- transformers loads:
  * AutoTokenizer: converts text into token IDs the model can process.
  * AutoModelForCausalLM: loads a causal language model, which predicts
    the next token using only the tokens before it.

- peft adds LoRA (Low-Rank Adaptation). Instead of training every weight
  in the large base model, LoRA freezes the original weights and trains
  only small adapter matrices.

- The tokenizer may need a padding token when processing batches of
  different-length sequences. If it does not have one, the end-of-sequence
  token is reused as padding.

- The LoRA configuration uses:
  * r=8: the rank of the low-rank update; higher values give more capacity
    but use more memory.
  * lora_alpha=16: scales the strength of the LoRA update.
  * lora_dropout=0.05: randomly disables 5% of LoRA connections during
    training to reduce overfitting.
  * target_modules=["q_proj", "v_proj"]: adds LoRA adapters only to the
    query and value projection layers in attention.
  * bias="none": bias parameters are not trained.
  * task_type="CAUSAL_LM": the model is used for next-token prediction
    and text generation.

- get_peft_model wraps the base model with LoRA so that only the adapter
  parameters are trainable.

"""
from src.data.padellm_databuilder_and_counter_together import build_padellm_together_examples

import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer,Trainer,TrainingArguments,DataCollatorForSeq2Seq,set_seed
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset
from datasets import load_dataset

def load_model_and_tokenizer(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    #if tokenize have no pad tokens
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    #CausalLM means LM that can only look backwards to predict enxt token
    model = AutoModelForCausalLM.from_pretrained(model_name,dtype=torch.float32,device_map="cuda")
    model.config.pad_token_id = tokenizer.pad_token_id
    lora_config = LoraConfig(
        r=8,   # r means LoRA rank, higher r means more trainable parameters and more capacity
        lora_alpha=16,   #LoRA scaling factor, controls how strongly the LoRA update affects the frozen base weights
        lora_dropout=0.05,# Dropout applied to LoRA layers during training; helps reduce overfitting
        target_modules=["q_proj","v_proj"],# Model layers that receive LoRA adapters: attention query and value projections
        bias="none",#not train bias parameters; only LoRA adapter matrices are trainable
        task_type="CAUSAL_LM", # Task type: causal language modeling (next-token prediction / text generation)
    )

    model = get_peft_model(model,lora_config)
    model.print_trainable_parameters()
    return model,tokenizer

def build_training_examples(tokenizer,input_text,task_text,output_text,max_length=256,mask_template=False):
    prompt_text = f"{input_text}\n{task_text}"

    prompt_tokenization = tokenizer(prompt_text,
                           truncation=True, #if input text(input+tasks) exceed max_length then cut off extra tokens rather than causing errors
                           max_length=max_length,
                           add_special_tokens=True #add model specefic tokens, like beginning of seq etc
                           )
    prompt_ids = prompt_tokenization["input_ids"] #Extract only token ID list from the tokenizer’s output. This is the numerical version of the prompt.

    #prompt and output are tokenized TOGETHER, not separately. At inference step 2 the count and <mention n> are added to the prompt as text,
    #e.g. "...<num>2\n<mention 1>". If output was tokenized alone, tokenizer adds an extra "▁" before the count ("▁ 2" instead of "2"),
    #so the model would be trained on tokens it never sees at inference
    full_prompt_tokenization = tokenizer(prompt_text+output_text,
                           truncation=True, #if input text(input+tasks+output) exceed max_length then cut off extra tokens rather than causing errors
                           max_length=max_length,
                           add_special_tokens=True #add <s> here too, so full_ids starts exactly like prompt_ids and masking len(prompt_ids) tokens cuts at the right place
                           )
    full_ids = full_prompt_tokenization["input_ids"] #token IDs of prompt + output, e.g. [<s>, text, :, ..., <num>, 2, \n, <mention 1>, Japan]
    input_ids=full_ids + [tokenizer.eos_token_id] #append end of sequence token. EOS teaches the model to stop after the mention (or after the count when count is 0)

    '''Create an attention mask with a 1 for every token.
    1 means this is a real token and the model should attend to it.
    This is valid here because the example has no padding'''
    attention_mask = [1]*len(input_ids)

    ''' Create labels for the loss:
    Every prompt token gets -100, so the loss ignores it, as tokens with id -100 are ignored while calculating loss.
    Every output/target token keeps its real token ID,so the model is trained to predict it.
    input_ids already ends with EOS, so the model also learns when to stop.
    This implements loss only on the output tokens.
    Loss starts from the count, like the paper ("loss calculation begins from the number of mention tokens"),
    so the count, the <mention n> template and the mention are all in the loss (paper's standard version, template is NOT masked).
    '''

    '''
    input_ids = [prompt tokens] + [count] + [\n <mention n>] + [mention tokens] + [EOS]
    labels    = [-100, -100, ..., -100] + [count] + [\n <mention n>] + [mention tokens] + [EOS]

    e.g. text:\nJapan beat Syria .\nentity type:\nLOC\n\n<num>  ->  2\n<mention 1>Japan
    input_ids = <s> text : \n Japan ... LOC \n \n < num >   2 \n < mention ▁1 > J apan </s>
    labels    = -100 -100 ...................... -100    2 \n < mention ▁1 > J apan </s>

    for a label with 0 mentions only "0 </s>" is in the loss
    '''
    labels= ([-100] * len(prompt_ids)) + input_ids[len(prompt_ids):]

    #loss-masking variant (paper's "loss ignoring" ablation): the <mention n> template is always added by the code
    #at inference, the model never has to write it, so its loss can be ignored.
    #"\n" after the count is NOT masked, because at inference step 1 the model has to write it to finish the count
    if mask_template and "\n<mention " in output_text:
        count_text,rest=output_text.split("\n",1)          #"2", "<mention 1>Japan"
        template=rest[:rest.index(">")+1]                   #"<mention 1>"
        before_template_ids=tokenizer(prompt_text+count_text+"\n",truncation=True,max_length=max_length,add_special_tokens=True)["input_ids"]
        after_template_ids=tokenizer(prompt_text+count_text+"\n"+template,truncation=True,max_length=max_length,add_special_tokens=True)["input_ids"]

        #count + "\n" must be the start of full_ids, otherwise the positions would be wrong
        assert full_ids[:len(before_template_ids)]==before_template_ids, "count tokenization changed when joined with mention"

        #normally "<mention 1>" is the start of full_ids too. In 3 of 23,499 training examples the mention starts with
        #punctuation (", Inc." or ".Giuseppe Citterio") and the tokenizer merges ">" with it into one token (">," or ">.").
        #That token is half template, half mention, so it is NOT masked: we only mask the template tokens that are the same in both
        template_end=len(before_template_ids)
        while template_end<len(after_template_ids) and template_end<len(full_ids) and full_ids[template_end]==after_template_ids[template_end]:
            template_end+=1

        for position in range(len(before_template_ids),template_end):
            labels[position]=-100

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }




class TokenizedCausalLMDataset(Dataset):
    def __init__(self,examples):
        self.examples=examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self,index):
        return self.examples[index]


def create_data_for_training(raw_examples,tokenizer,mask_template=False):
    counter_examples=[]    #all training examples (count + mention together), name kept from the counter trainer
  

    for sentence_id,raw_example in enumerate(raw_examples):
        built_examples=build_padellm_together_examples(tokens=raw_example["tokens"],bio_tags=raw_example["bio_tags"],sentence_id=sentence_id)
        
        
        for built_example in built_examples:
            training_example = build_training_examples(tokenizer=tokenizer, input_text = built_example["input"],task_text=built_example["task"],output_text=built_example["output"],mask_template=mask_template)
            counter_examples.append(training_example)

       


    return counter_examples

def loadDataset():
    dataset = load_dataset("lhoestq/conll2003",split="train")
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
      
    return output


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument(
        "--model_name",
        type=str,
        default="TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/training_padellm_together",
    )
    
    parser.add_argument(
                "--num_epochs",
                type=int,
                default=2,  )
  
    parser.add_argument("--max_steps", type=int, default=-1)

    #seed for LoRA init and data order, default 42 = Hugging Face default (my first runs used it for the data order)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--mask_template", 
        action="store_true",
        help="mask the loss on the <mention n> template tokens (paper's 'loss ignoring' ablation)")


    args=parser.parse_args()
    #set before loading the model, so the LoRA weights also start from this seed
    set_seed(args.seed)
    model, tokenizer = load_model_and_tokenizer(args.model_name)


    print("Model and tokenizer loaded successfully.")


    
    raw_examples =loadDataset() 
    print(f"Loss on <mention n> template tokens: {'MASKED (loss ignoring variant)' if args.mask_template else 'counted (standard, like the paper)'}")
    training_examples = create_data_for_training(raw_examples,tokenizer,mask_template=args.mask_template)
    dataset = TokenizedCausalLMDataset(training_examples)

    #for padding
    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer,model=model,padding=True,label_pad_token_id=-100,return_tensors="pt")
   
    training_args = TrainingArguments(
    output_dir=args.output_dir,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=1,
    learning_rate=1e-4,
    logging_steps=1,
    save_steps=5000,    
    save_total_limit=3,
    save_strategy="steps",
    report_to=[],
    remove_unused_columns=False,
    dataloader_num_workers=0,
    max_steps=args.max_steps,
    seed=args.seed,
    num_train_epochs=args.num_epochs
)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=data_collator
    )

    trainer.train(
            resume_from_checkpoint=args.resume_from_checkpoint
        )
   
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

if __name__=="__main__":
    
    main()