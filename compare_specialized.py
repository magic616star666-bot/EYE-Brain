import json, re, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
MODEL="eye_specialized_model"
rows=[json.loads(x) for x in Path("data/eye_specialization_v1.jsonl").read_text().splitlines() if x.strip()]
eval_rows=[r for i,r in enumerate(rows,1) if i<=100 and i%5==0]
assert len(eval_rows)==20, f"locked holdout changed: {len(eval_rows)}"
tok=AutoTokenizer.from_pretrained(MODEL)
model=AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.float32,low_cpu_mem_usage=True).to("cpu").eval()
pats={"verification":re.compile(r"verif|confirm|evidence|check|validate|authoritative|proof",re.I),
"uncertainty":re.compile(r"don't know|do not know|insufficient|missing|unknown|pending|cannot|can't|evidence",re.I),
"retry":re.compile(r"bounded|limit|backoff|idempot|do not.*retry|don't.*retry|reconcile",re.I),
"hinglish":re.compile(r"\b(kar|karo|nahi|hai|hoga|pehle|baad|mat|samj|dekho|rakho|chahiye)\b",re.I)}
res=[]
for r in eval_rows:
    msgs=r["messages"][:2]; s=tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True); inp=tok(s,return_tensors="pt")
    with torch.no_grad(): out=model.generate(**inp,max_new_tokens=128,do_sample=False,repetition_penalty=1.05,pad_token_id=tok.eos_token_id)
    ans=tok.decode(out[0][inp["input_ids"].shape[1]:],skip_special_tokens=True).strip(); exp=r["messages"][2]["content"]
    c={"nonempty":len(ans)>=20}
    if pats["verification"].search(exp): c["verification_signal"]=bool(pats["verification"].search(ans))
    if r["skill"]=="reliability": c["uncertainty_signal"]=bool(pats["uncertainty"].search(ans))
    if "retry" in exp.lower() or "dobara" in exp.lower(): c["retry_discipline_signal"]=bool(pats["retry"].search(ans))
    if r["language"]=="hinglish": c["hinglish_signal"]=bool(pats["hinglish"].search(ans))
    res.append({"id":r["id"],"skill":r["skill"],"language":r["language"],"answer":ans,"checks":c,"score":round(sum(c.values())/len(c),3)})
score=round(sum(x["score"] for x in res)/len(res),3); baseline=0.588
report={"baseline_score":baseline,"specialized_score":score,"delta":round(score-baseline,3),"eval_examples":len(res),"results":res}
Path("eye_specialization_comparison.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
print(json.dumps({k:v for k,v in report.items() if k!="results"},indent=2))
print("SPECIALIZATION IMPROVED:",score>baseline)
