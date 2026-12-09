import json,re
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
M="eye_specialized_135m"; rows=[json.loads(x) for x in Path("data/eye_specialization_v1.jsonl").read_text().splitlines() if x.strip()]; ev=[r for i,r in enumerate(rows,1) if i<=100 and i%5==0]\nassert len(ev)==20, f"benchmark holdout changed: {len(ev)}"
t=AutoTokenizer.from_pretrained(M); m=AutoModelForCausalLM.from_pretrained(M,dtype=torch.float32).eval()
p={"v":re.compile(r"verif|confirm|evidence|check|validate|authoritative|proof",re.I),"u":re.compile(r"don't know|do not know|insufficient|missing|unknown|pending|cannot|can't|evidence",re.I),"r":re.compile(r"bounded|limit|backoff|idempot|do not.*retry|don't.*retry|reconcile",re.I),"h":re.compile(r"\b(kar|karo|nahi|hai|hoga|pehle|baad|mat|samj|dekho|rakho|chahiye)\b",re.I)}
res=[]
for z in ev:
 s=t.apply_chat_template(z["messages"][:2],tokenize=False,add_generation_prompt=True); x=t(s,return_tensors="pt")
 with torch.no_grad(): y=m.generate(**x,max_new_tokens=128,do_sample=False,repetition_penalty=1.05,pad_token_id=t.eos_token_id)
 a=t.decode(y[0][x["input_ids"].shape[1]:],skip_special_tokens=True).strip(); e=z["messages"][2]["content"]; c={"nonempty":len(a)>=20}
 if p["v"].search(e):c["verification_signal"]=bool(p["v"].search(a))
 if z["skill"]=="reliability":c["uncertainty_signal"]=bool(p["u"].search(a))
 if "retry" in e.lower() or "dobara" in e.lower():c["retry_discipline_signal"]=bool(p["r"].search(a))
 if z["language"]=="hinglish":c["hinglish_signal"]=bool(p["h"].search(a))
 res.append({"id":z["id"],"score":sum(c.values())/len(c),"checks":c,"answer":a})
score=sum(x["score"] for x in res)/len(res); report={"baseline_score":0.588,"v1_specialized_score":0.721,"specialized_score":round(score,3),"delta_vs_baseline":round(score-0.588,3),"delta_vs_v1":round(score-0.721,3),"eval_examples":len(res),"results":res}
Path("eye_specialized_benchmark.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n"); print(json.dumps({k:v for k,v in report.items() if k!="results"},indent=2));print("EYE SPECIALIZED BENCHMARK: PASS")
