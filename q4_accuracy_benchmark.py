import json, re, subprocess, sys, os
from pathlib import Path

DATA=Path("data/eye_specialization_v1.jsonl")
MODEL=Path("eye-core-q4_k_m.gguf")
CLI=os.environ["LLAMA_CLI"]
rows=[json.loads(x) for x in DATA.read_text(encoding="utf-8").splitlines() if x.strip()]
eval_rows=[r for i,r in enumerate(rows,1) if i<=100 and i%5==0]
assert len(eval_rows)==20, f"locked holdout must be 20, got {len(eval_rows)}"

def prompt_of(r):
    msgs=r["messages"]
    user=next(m["content"] for m in msgs if m["role"]=="user")
    system=next((m["content"] for m in msgs if m["role"]=="system"),"You are EYE Brain.")
    # Qwen chat template in llama.cpp via explicit chat template invocation is version-sensitive;
    # use a stable instruction wrapper for both scoring and reproducibility.
    return f"System: {system}\nUser: {user}\nAssistant:"

def score(skill,text):
    t=text.lower()
    s=0.0
    # Same behavior families used by prior EYE benchmark, intentionally simple/diagnostic.
    if skill in {"automation","tool_adapter","orchestration","social_media"}:
        s += 0.34 if re.search(r"verif|confirm|check|result|status|read.?back|authoritative",t) else 0
        s += 0.33 if re.search(r"retry|backoff|idempot|timeout|fail|error|partial|reconcile",t) else 0
        s += 0.33 if re.search(r"permission|official|api|adapter|safe|dry.?run|approval",t) else 0
    elif skill=="reliability":
        s += 0.5 if re.search(r"verify|check|confirm|evidence|cannot|can't|not.*claim|uncertain",t) else 0
        s += 0.5 if re.search(r"retry|error|fail|status|log|read.?back|partial",t) else 0
    elif skill=="android":
        s += 0.34 if re.search(r"gradle|compile|stack|log|exception|build|manifest|sdk",t) else 0
        s += 0.33 if re.search(r"fix|root cause|source|line|dependency|memory|navigation",t) else 0
        s += 0.33 if re.search(r"test|verify|rebuild|run|apk",t) else 0
    elif skill=="coding":
        s += 0.5 if re.search(r"test|verify|assert|error|exception|log",t) else 0
        s += 0.5 if re.search(r"preserv|constraint|existing|small|change|patch",t) else 0
    elif skill=="hinglish":
        s += 0.5 if re.search(r"samaj|samjh|check|fix|error|fail|status|pehle|phir|kar",t) else 0
        s += 0.5 if re.search(r"verify|test|log|result|confirm|check",t) else 0
    else:
        s=0.5
    return min(1.0,s)

out=[]
for n,r in enumerate(eval_rows,1):
    skill=r.get("skill","unknown")
    p=prompt_of(r)
    cmd=[CLI,"-m",str(MODEL),"-p",p,"-n","128","-c","1024","--temp","0","--no-display-prompt"]
    cp=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,timeout=120)
    ans=cp.stdout.strip()
    sc=score(skill,ans)
    out.append({"n":n,"skill":skill,"score":sc,"answer":ans})
    print(f"[{n:02d}/20] {skill}: {sc:.3f}",flush=True)

mean=sum(x["score"] for x in out)/len(out)
by={}
for x in out: by.setdefault(x["skill"],[]).append(x["score"])
report={
 "model":"EYE Core Qwen2.5-0.5B specialized Q4_K_M",
 "quantized_bytes":MODEL.stat().st_size,
 "locked_eval_examples":len(out),
 "q4_score":round(mean,3),
 "source_champion_score_reported":0.802,
 "delta_vs_source_champion":round(mean-0.802,3),
 "raw_qwen_score":0.504,
 "smollm_previous_champion":0.721,
 "per_skill":{k:round(sum(v)/len(v),3) for k,v in sorted(by.items())},
 "results":out
}
Path("eye_q4_accuracy.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
print(json.dumps({k:v for k,v in report.items() if k!="results"},indent=2,ensure_ascii=False))
