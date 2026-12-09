import json, os, time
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
model=AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.float32,low_cpu_mem_usage=True)
model.eval()
results=[]
for r in ev:
    prompt=tok.apply_chat_template(r["messages"][:2],tokenize=False,add_generation_prompt=True)
    x=tok(prompt,return_tensors="pt")
    t=time.time()
    with torch.no_grad():
        y=model.generate(**x,max_new_tokens=128,do_sample=False,pad_token_id=tok.pad_token_id)
    answer=tok.decode(y[0][x["input_ids"].shape[1]:],skip_special_tokens=True).strip()
    results.append({"id":r["id"],"skill":r.get("skill"),"language":r.get("language"),"answer":answer,"seconds":round(time.time()-t,3)})
report={"candidate_model":MODEL,"held_out_examples":len(ev),"champion_score":0.721,"results":results}
OUT.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps({"candidate_model":MODEL,"held_out_examples":len(ev),"report":str(OUT)},indent=2))
print("EYE CANDIDATE INFERENCE: PASS")
