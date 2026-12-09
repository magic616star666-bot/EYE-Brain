import json, os, random
from pathlib import Path
import torch
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

MODEL=os.environ.get("EYE_BASE_MODEL","HuggingFaceTB/SmolLM2-135M-Instruct")
SRC=Path("data/eye_specialization_v1.jsonl")
OUT=Path("eye_specialized_model")
MAXLEN=512
TRAINING_METHOD="assistant_only_v5_language_stability"
# Same held-out rule as baseline: every fifth source row is never used for training.
rows=[json.loads(x) for x in SRC.read_text(encoding="utf-8").splitlines() if x.strip()]
train_rows=[r for i,r in enumerate(rows,1) if (i>100 or i%5!=0)]
# Deterministic language balancing: prevent the largest language bucket from
# dominating tiny multilingual specialization data. Oversample minority
# language buckets only from training rows; held-out rows remain untouched.
rng=random.Random(616)
buckets={}
for r in train_rows:
    buckets.setdefault(r.get("language","unknown"),[]).append(r)
# Do not force every language to the largest bucket: that duplicated the small
# Hindi/Hinglish sets too aggressively and hurt unseen fluency. Cap modest
# deterministic oversampling instead, preserving all original training rows.
counts={k:len(v) for k,v in buckets.items()}
target=min(max(counts.values()), max(48, int(sum(counts.values())/len(counts))))
balanced=[]
for lang,items in sorted(buckets.items()):
    pool=list(items)
    balanced.extend(pool)
    need=max(0,target-len(pool))
    if need:
        balanced.extend(rng.choices(pool,k=need))
rng.shuffle(balanced)
train_rows=balanced
eval_ids=[r["id"] for i,r in enumerate(rows,1) if (i<=100 and i%5==0)]
assert not ({r["id"] for r in train_rows}&set(eval_ids))
assert len(eval_ids)==20, f"benchmark holdout changed: {len(eval_ids)}"
tok=AutoTokenizer.from_pretrained(MODEL)
if tok.pad_token is None: tok.pad_token=tok.eos_token
class EyeDS(Dataset):
    def __init__(self,rows):
        self.items=[]
        for r in rows:
            prompt=tok.apply_chat_template(r["messages"][:2],tokenize=False,add_generation_prompt=True)
            full=tok.apply_chat_template(r["messages"],tokenize=False,add_generation_prompt=False)
            p=tok(prompt,add_special_tokens=False)["input_ids"]
            f=tok(full,add_special_tokens=False,truncation=True,max_length=MAXLEN)["input_ids"]
            cut=min(len(p),len(f))
            labels=[-100]*cut+f[cut:]
            if len(labels)<len(f): labels += f[len(labels):]
            self.items.append((f,labels[:len(f)]))
    def __len__(self): return len(self.items)
    def __getitem__(self,i): return {"input_ids":self.items[i][0],"labels":self.items[i][1]}
def collate(batch):
    m=max(len(x["input_ids"]) for x in batch)
    ids=[]; labels=[]; masks=[]
    for x in batch:
        n=m-len(x["input_ids"])
        ids.append(x["input_ids"]+[tok.pad_token_id]*n)
        labels.append(x["labels"]+[-100]*n)
        masks.append([1]*len(x["input_ids"])+[0]*n)
    return {k:torch.tensor(v) for k,v in {"input_ids":ids,"labels":labels,"attention_mask":masks}.items()}
model=AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.float32,low_cpu_mem_usage=True)
model.config.use_cache=False
args=TrainingArguments(output_dir="eye_train_tmp",num_train_epochs=1.5,per_device_train_batch_size=1,
 gradient_accumulation_steps=8,learning_rate=1e-5,warmup_ratio=0.08,weight_decay=0.01,
 logging_steps=2,save_strategy="no",report_to=[],use_cpu=True,seed=616,data_seed=616,
 remove_unused_columns=False)
print("EYE SPECIALIZATION TRAINING")
print("base:",MODEL,"train:",len(train_rows),"held_out:",len(eval_ids))
print("language_counts:", {k:sum(1 for r in train_rows if r.get("language","unknown")==k) for k in sorted({r.get("language","unknown") for r in train_rows})})
trainer=Trainer(model=model,args=args,train_dataset=EyeDS(train_rows),data_collator=collate)
result=trainer.train()
OUT.mkdir(exist_ok=True)
model.save_pretrained(OUT,safe_serialization=True)
tok.save_pretrained(OUT)
meta={"base_model":MODEL,"train_examples":len(train_rows),"held_out_ids":eval_ids,"epochs":1.5,
      "train_loss":result.training_loss,"seed":616,"training_method":TRAINING_METHOD}
(OUT/"eye_training_meta.json").write_text(json.dumps(meta,indent=2)+"\n")
print(json.dumps(meta,indent=2))
print("EYE SPECIALIZATION TRAINING: PASS")
