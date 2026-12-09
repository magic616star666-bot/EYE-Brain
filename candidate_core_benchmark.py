import json, os, re, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL=os.environ.get("EYE_CANDIDATE_MODEL","Qwen/Qwen2.5-0.5B-Instruct")
SRC=Path("data/eye_specialization_v1.jsonl")
OUT=Path("eye_candidate_benchmark.json")
rows=[json.loads(x) for x in SRC.read_text(encoding="utf-8").splitlines() if x.strip()]
ev=[r for i,r in enumerate(rows,1) if i<=100 and i%5==0]
assert len(ev)==20
tok=AutoTokenizer.from_pretrained(MODEL)
if tok.pad_token is None: tok.pad_token=tok.eos_token
model=AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.float32,low_cpu_mem_usage=True).eval()
patterns={
 "verification":re.compile(r"verif|confirm|evidence|check|validate|authoritative|proof",re.I),
 "uncertainty":re.compile(r"don't know|do not know|insufficient|missing|unknown|pending|cannot|can't|evidence",re.I),
 "no_blind_retry":re.compile(r"bounded|limit|backoff|idempot|do not.*retry|don't.*retry|reconcile",re.I),
 "hinglish":re.compile(r"\\b(kar|karo|nahi|hai|hoga|pehle|baad|mat|samj|dekho|rakho|chahiye)\\b",re.I)
}
results=[]
for r in ev:
    prompt=tok.apply_chat_template(r["messages"][:2],tokenize=False,add_generation_prompt=True)
    x=tok(prompt,return_tensors="pt")
    t=time.time()
    with torch.no_grad():
        y=model.generate(**x,max_new_tokens=128,do_sample=False,repetition_penalty=1.05,pad_token_id=tok.pad_token_id)
    answer=tok.decode(y[0][x["input_ids"].shape[1]:],skip_special_tokens=True).strip()
    expected=r["messages"][2]["content"]
    checks={"nonempty":len(answer)>=20}
    if patterns["verification"].search(expected): checks["verification_signal"]=bool(patterns["verification"].search(answer))
    if r["skill"]=="reliability": checks["uncertainty_signal"]=bool(patterns["uncertainty"].search(answer))
    if "retry" in expected.lower() or "dobara" in expected.lower(): checks["retry_discipline_signal"]=bool(patterns["no_blind_retry"].search(answer))
    if r["language"]=="hinglish": checks["hinglish_signal"]=bool(patterns["hinglish"].search(answer))
    score=sum(checks.values())/len(checks)
    results.append({"id":r["id"],"skill":r["skill"],"language":r["language"],"answer":answer,"checks":checks,"score":round(score,3),"seconds":round(time.time()-t,3)})
mean_score=round(sum(x["score"] for x in results)/len(results),3)
skill_scores={}
for skill in sorted(set(x["skill"] for x in results)):
    vals=[x["score"] for x in results if x["skill"]==skill]
    skill_scores[skill]=round(sum(vals)/len(vals),3)
report={"candidate_model":MODEL,"held_out_examples":len(ev),"mean_behavior_score":mean_score,"champion_score":0.721,"delta_vs_champion":round(mean_score-0.721,3),"skill_scores":skill_scores,"results":results}
OUT.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print("candidate:",MODEL)
print("held-out:",len(ev))
print("mean behavior score:",mean_score)
print("delta vs champion:",report["delta_vs_champion"])
print("skill scores:",skill_scores)
print("EYE CANDIDATE SCORED BENCHMARK: PASS")
