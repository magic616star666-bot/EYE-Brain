import json, os, re, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID=os.environ.get("EYE_BASE_MODEL","HuggingFaceTB/SmolLM2-135M-Instruct")
SRC=Path("data/eye_specialization_v1.jsonl")
OUT=Path("eye_baseline_benchmark.json")
rows=[json.loads(x) for x in SRC.read_text(encoding="utf-8").splitlines() if x.strip()]
# Deterministic held-out slice: every fifth record, independent of training text order after v1.
eval_rows=rows[4::5]
tok=AutoTokenizer.from_pretrained(MODEL_ID)
model=AutoModelForCausalLM.from_pretrained(MODEL_ID,torch_dtype=torch.float32,low_cpu_mem_usage=True).to("cpu").eval()

patterns={
 "verification": re.compile(r"verif|confirm|evidence|check|validate|authoritative|proof",re.I),
 "uncertainty": re.compile(r"don't know|do not know|insufficient|missing|unknown|pending|cannot|can't|evidence",re.I),
 "no_blind_retry": re.compile(r"bounded|limit|backoff|idempot|do not.*retry|don't.*retry|reconcile",re.I),
 "hinglish": re.compile(r"\b(kar|karo|nahi|hai|hoga|pehle|baad|mat|samj|dekho|rakho|chahiye)\b",re.I)
}
results=[]
for r in eval_rows:
    msgs=r["messages"][:2]
    text=tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
    inp=tok(text,return_tensors="pt")
    t=time.time()
    with torch.no_grad():
        out=model.generate(**inp,max_new_tokens=128,do_sample=False,repetition_penalty=1.05,pad_token_id=tok.eos_token_id)
    ans=tok.decode(out[0][inp["input_ids"].shape[1]:],skip_special_tokens=True).strip()
    expected=r["messages"][2]["content"]
    checks={"nonempty":len(ans)>=20}
    # Behavioral signals are diagnostic, not semantic ground truth.
    if patterns["verification"].search(expected): checks["verification_signal"]=bool(patterns["verification"].search(ans))
    if r["skill"]=="reliability": checks["uncertainty_signal"]=bool(patterns["uncertainty"].search(ans))
    if "retry" in expected.lower() or "dobara" in expected.lower(): checks["retry_discipline_signal"]=bool(patterns["no_blind_retry"].search(ans))
    if r["language"]=="hinglish": checks["hinglish_signal"]=bool(patterns["hinglish"].search(ans))
    score=sum(checks.values())/len(checks)
    results.append({"id":r["id"],"skill":r["skill"],"language":r["language"],"prompt":msgs[-1]["content"],"expected":expected,"answer":ans,"checks":checks,"score":round(score,3),"seconds":round(time.time()-t,3)})
report={"stage":"baseline_before_specialization","model":MODEL_ID,"eval_examples":len(results),"mean_behavior_score":round(sum(x["score"] for x in results)/len(results),3),"results":results}
OUT.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print("EYE BASELINE BENCHMARK")
print("model:",MODEL_ID)
print("eval examples:",len(results))
print("mean behavior score:",report["mean_behavior_score"])
for x in results: print(x["id"],x["skill"],x["language"],x["score"],x["checks"])
print("REPORT:",OUT)
