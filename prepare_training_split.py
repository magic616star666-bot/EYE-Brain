import json, random, sys
from collections import Counter, defaultdict
from pathlib import Path

SRC=Path(sys.argv[1] if len(sys.argv)>1 else "data/eye_specialization_v1.jsonl")
OUT=Path(sys.argv[2] if len(sys.argv)>2 else "data/splits")
SEED=616
rows=[json.loads(x) for x in SRC.read_text(encoding="utf-8").splitlines() if x.strip()]
by_skill=defaultdict(list)
for r in rows: by_skill[r["skill"]].append(r)
rng=random.Random(SEED)
train=[]; eval_rows=[]
for skill, items in sorted(by_skill.items()):
    items=items[:]
    rng.shuffle(items)
    # Reserve about 20%, but keep at least one evaluation case per represented skill.
    n_eval=max(1, round(len(items)*0.20))
    n_eval=min(n_eval, max(1,len(items)-1)) if len(items)>1 else 1
    eval_rows.extend(items[:n_eval])
    train.extend(items[n_eval:])
rng.shuffle(train); rng.shuffle(eval_rows)
OUT.mkdir(parents=True,exist_ok=True)
def write(name, data):
    (OUT/name).write_text("\n".join(json.dumps(x,ensure_ascii=False) for x in data)+"\n",encoding="utf-8")
write("train_v1.jsonl",train); write("eval_v1.jsonl",eval_rows)
def counts(data,key): return dict(sorted(Counter(x[key] for x in data).items()))
report={
 "seed":SEED,"source_examples":len(rows),"train_examples":len(train),"eval_examples":len(eval_rows),
 "train_skills":counts(train,"skill"),"eval_skills":counts(eval_rows,"skill"),
 "train_languages":counts(train,"language"),"eval_languages":counts(eval_rows,"language"),
 "leakage_ids":sorted(set(x["id"] for x in train)&set(x["id"] for x in eval_rows))
}
(OUT/"split_report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
print(json.dumps(report,indent=2,ensure_ascii=False))
if report["leakage_ids"]: raise SystemExit("FAIL: train/eval leakage")
if len(train)+len(eval_rows)!=len(rows): raise SystemExit("FAIL: split count mismatch")
print("EYE TRAIN/EVAL SPLIT: PASS")
