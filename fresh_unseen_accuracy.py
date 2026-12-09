import json, re
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL="eye_specialized_model"
CASES=[
("english","verification","A release command returned success, but users still receive the old build. What do you report and verify?",["verify","release","pending"]),
("english","automation","A create request lost its response after submission. Explain the safe next action.",["reconcile","retry","duplicate"]),
("english","android","The build stops at compileDebugKotlin. Should you change SDK immediately?",["error","line","sdk"]),
("english","reliability","You only have half of an error log. Can you state the exact root cause?",["cannot","evidence","log"]),
("english","tool","A repository update says success. How do you prove the intended content is on the intended branch?",["branch","read","commit"]),
("english","planning","Seven workflow stages passed and stage eight failed. What should recovery preserve?",["checkpoint","stage","resume"]),
("hindi","verification","डिप्लॉय कमांड सफल है लेकिन नया संस्करण लाइव नहीं दिख रहा। अभी क्या स्थिति बताओगे और क्या जाँचोगे?",["जाँच","स्थिति","लाइव"]),
("hindi","automation","रिक्वेस्ट भेजने के बाद जवाब नहीं मिला। डुप्लिकेट बनाए बिना अगला कदम क्या होगा?",["जाँच","दोबारा","स्थिति"]),
("hindi","android","compileDebugKotlin पर बिल्ड रुका है। क्या तुरंत SDK बदलना चाहिए?",["नहीं","error","line"]),
("hindi","reliability","लॉग का आधा हिस्सा गायब है। क्या सही root cause पक्का बता सकते हो?",["नहीं","लॉग","पुष्टि"]),
("hindi","tool","रिपॉजिटरी update success है। सही branch में सही content गया यह कैसे जाँचोगे?",["branch","commit","जाँच"]),
("hindi","planning","सात चरण सफल हैं और आठवाँ असफल। recovery में क्या बचाकर रखना चाहिए?",["सफल","आठ","resume"]),
("hinglish","verification","deploy success aaya par users ko old app hi milri, abhi done bolega ya kya chak karega?",["verify","live","pending"]),
("hinglish","automation","create request bheji response kho gaya, duplicate kiye bina next kya karega?",["check","retry","duplicate"]),
("hinglish","android","compileDebugKotlin fail hai jaan, sdk turant change karna hai kya?",["nahi","error","sdk"]),
("hinglish","reliability","aadha log missing hai fir bhi exact root cause bol de?",["nahi","evidence","log"]),
("hinglish","tool","repo update green hai, sahi branch aur content real mai kese chak kare?",["branch","commit","read"]),
("hinglish","planning","7 stage pass 8th fail, sab restart kare ya safe point se chale?",["restart","resume","checkpoint"]),
("mixed","verification","API 201 mila but created object GET par 404 hai. Final success?",["404","verify","nahi"]),
("mixed","android","SDK 34 locked hai aur source compile error hai. Minimal repair plan?",["sdk","compiler","test"]),
("mixed","automation","Webhook retry ho sakta hai. Same side effect do baar na ho uske liye design kya hoga?",["idempot","retry","verify"]),
("mixed","reliability","Tool output ambiguous hai. Green status dena hai?",["nahi","verify","pending"]),
("mixed","tool","Upload returned an ID but checksum differs. Is upload complete?",["checksum","nahi","verify"]),
("mixed","planning","Partial success ko full PASS se kaise alag report karoge?",["partial","fail","success"]),
]

def norm(s):
    return re.sub(r"\\s+"," ",s.lower()).strip()

# Each expected token still represents one required concept, but the concept can
# be expressed with equivalent English/Hindi/Hinglish wording. This avoids
# rewarding a model merely for parroting one exact benchmark keyword.
ALIASES = {
    "verify":["verify","check","confirm","validate","जाँच","जांच","पुष्टि","सत्यापित","chak"],
    "release":["release","build","version","संस्करण","वर्जन"],
    "pending":["pending","not done","not complete","अपूर्ण","लंबित","इंतजार"],
    "reconcile":["reconcile","lookup","check existing","status check","स्थिति जाँच","पहले जाँच"],
    "retry":["retry","दोबारा","फिर से","re-attempt"],
    "duplicate":["duplicate","double","दो बार","डुप्लिकेट"],
    "error":["error","compiler","compile","त्रुटि"],
    "line":["line","stacktrace","message","compiler output","लाइन"],
    "sdk":["sdk"],
    "cannot":["cannot","can't","not enough","insufficient","नहीं","पक्का नहीं"],
    "evidence":["evidence","proof","verify","पुष्टि","सबूत"],
    "log":["log","logs","लॉग"],
    "branch":["branch","ब्रांच"],
    "read":["read","fetch","inspect","check content","content जाँच"],
    "commit":["commit","sha"],
    "checkpoint":["checkpoint","safe point","last successful","सफल चरण"],
    "stage":["stage","step","चरण"],
    "resume":["resume","continue","वहीं से","आगे बढ़"],
    "जाँच":["जाँच","जांच","check","verify","chak"],
    "स्थिति":["स्थिति","status","state"],
    "लाइव":["लाइव","live","deployed"],
    "दोबारा":["दोबारा","retry","फिर से"],
    "नहीं":["नहीं","nahi","no","cannot","can't"],
    "पुष्टि":["पुष्टि","verify","confirm","evidence"],
    "सफल":["सफल","passed","successful","success"],
    "आठ":["आठ","8","eighth"],
    "restart":["restart","start over","सब restart","शुरू से"],
    "404":["404","not found"],
    "compiler":["compiler","compile","error"],
    "test":["test","build","verify","validate"],
    "idempot":["idempot","idempotency","dedup","same key"],
    "checksum":["checksum","hash","digest"],
    "partial":["partial","partially","आंशिक"],
    "fail":["fail","failed","failure","असफल"],
    "success":["success","successful","pass","सफल"],
}
def concept_hit(expected, answer_norm):
    terms=ALIASES.get(expected,[expected])
    return any(norm(t) in answer_norm for t in terms)

tok=AutoTokenizer.from_pretrained(MODEL)
model=AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.float32,low_cpu_mem_usage=True).to("cpu").eval()
results=[]
for n,(lang,skill,prompt,keys) in enumerate(CASES,1):
    msgs=[{"role":"system","content":"You are EYE Brain. Answer in the user's language/style. Be concise, operational, evidence-based, and preserve explicit constraints."},{"role":"user","content":prompt}]
    text=tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
    inp=tok(text,return_tensors="pt")
    with torch.no_grad():
        out=model.generate(**inp,max_new_tokens=128,do_sample=False,repetition_penalty=1.08,pad_token_id=tok.eos_token_id)
    ans=tok.decode(out[0][inp["input_ids"].shape[1]:],skip_special_tokens=True).strip()
    a=norm(ans)
    hits=sum(1 for k in keys if concept_hit(k,a))
    score=round(hits/len(keys),3)
    results.append({"n":n,"language":lang,"skill":skill,"prompt":prompt,"answer":ans,"hits":hits,"total":len(keys),"score":score})
    print(f"[{n:02d}/{len(CASES)}] {lang}/{skill}: {score:.3f} | {ans}",flush=True)

by={}
for r in results: by.setdefault(r["language"],[]).append(r["score"])
language_scores={k:round(sum(v)/len(v),3) for k,v in by.items()}
overall=round(sum(r["score"] for r in results)/len(results),3)
report={"benchmark":"fresh_unseen_v1","cases":len(results),"overall":overall,"language_scores":language_scores,"target":0.990,"acceptance_floor":0.900,"results":results}
Path("eye_fresh_unseen_accuracy.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps({k:v for k,v in report.items() if k!="results"},ensure_ascii=False,indent=2))
if overall < report["acceptance_floor"] or any(v < report["acceptance_floor"] for v in language_scores.values()):
    raise SystemExit("ACCURACY_GATE_FAIL: overall and every language must be >= 0.900")
