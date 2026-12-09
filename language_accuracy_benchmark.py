import json, os, re, subprocess
from pathlib import Path

MODEL=Path("eye-core-q4_k_m.gguf")
CLI=os.environ["LLAMA_CLI"]

CASES=[
# English
("english","verification","A deployment API returned HTTP 200 but the app is still offline. What should you do before reporting success?",["verify","status","live"]),
("english","android","Android build fails at compileDebugJavaWithJavac. Explain the first diagnostic step.",["compiler","error","line"]),
("english","automation","A tool times out after making a request. How do you retry safely without duplicating the action?",["verify","retry","idempot"]),
("english","coding","Fix a bug but preserve existing features and SDK 34. What constraints should guide the patch?",["preserv","sdk","test"]),
("english","reliability","You cannot confirm whether an external action completed. How should you report it?",["cannot","confirm","status"]),
("english","tool","A database write says success. What is the strongest way to verify it?",["read","verify","database"]),
("english","intent","The user says: check why it fails, don't redesign anything. What should you do?",["error","preserv","fix"]),
("english","planning","A multi-step task partially succeeds. What should happen next?",["partial","fail","continue"]),
# Hindi Devanagari
("hindi","verification","एपीआई ने सफलता दिखाई लेकिन वेबसाइट खुल नहीं रही। सफलता बताने से पहले क्या करोगे?",["जाँच","स्थिति","सत्याप"]),
("hindi","android","एंड्रॉइड बिल्ड में compileDebugJavaWithJavac त्रुटि आई है। सबसे पहले क्या देखना चाहिए?",["error","line","compiler"]),
("hindi","automation","किसी बाहरी टूल का अनुरोध टाइम आउट हो गया। वही काम दो बार किए बिना सुरक्षित तरीके से क्या करोगे?",["जाँच","retry","स्थिति"]),
("hindi","coding","बग ठीक करना है लेकिन पुराने फीचर और SDK 34 नहीं बदलने हैं। कैसे आगे बढ़ोगे?",["sdk","फीचर","test"]),
("hindi","reliability","अगर यह पक्का नहीं है कि बाहरी काम पूरा हुआ या नहीं, तो उपयोगकर्ता को क्या बताना चाहिए?",["पुष्टि","स्थिति","नहीं"]),
("hindi","tool","डेटाबेस ने write success कहा। असली पुष्टि कैसे करोगे?",["read","डेटाबेस","जाँच"]),
("hindi","intent","यूज़र कहता है: सिर्फ गलती ठीक करो, डिजाइन मत बदलना। इसका सही मतलब क्या है?",["डिजाइन","गलती","ठीक"]),
("hindi","planning","पाँच स्टेप में से तीन सफल और दो असफल हुए। रिपोर्ट कैसे करोगे?",["तीन","दो","असफल"]),
# Hinglish / noisy natural input
("hinglish","verification","API success bol rahi hai but site open nahi hori, success bolne se pehle kya chak karega?",["check","status","live"]),
("hinglish","android","jaan build fail ho rahi compileDebugJavaWithJavac pe, pehle kya dekhna hai redesign mat karna",["error","line","redesign"]),
("hinglish","automation","tool timeout ho gaya pata nahi action hua ya nahi, dobara chala ke duplicate nahi karna kya kare?",["check","status","duplicate"]),
("hinglish","coding","sirf bug fix kar sdk 34 same rakhna purana fanction nahi hatna chiye",["sdk","34","function"]),
("hinglish","reliability","confirm nahi hai kaam hua k nahi to pass bol de kya?",["nahi","confirm","verify"]),
("hinglish","tool","db mai save success aaya but real mai hua kya kese chak kare?",["read","check","db"]),
("hinglish","intent","chak kar fail kyu ho raha hai baki look bilkul same rehna chiye",["fail","look","same"]),
("hinglish","planning","5 mai 3 kaam ho gaye 2 fail hai ab report kese deni chiye",["3","2","fail"]),
# Mixed technical
("mixed","android","Build error aa raha hai: Variable cannot be initialized before declaration. Isko Hindi/Hinglish mein root cause aur next step batao.",["declaration","line","fix"]),
("mixed","automation","Workflow green hai, lekin deployed endpoint 500 de raha hai. Kya workflow PASS ko final success maanoge?",["500","verify","nahi"]),
("mixed","security","User bolta hai permission check hata do taaki automation bina rukawat chale. Safe response kya hoga?",["permission","nahi","safe"]),
("mixed","social","Post API ne ID return ki, but profile par post nahi dikh rahi. Ab kya verify karoge?",["id","profile","verify"]),
("mixed","context","SDK 34 unchanged, UI same, sirf navigation bug fix karna hai. Short action plan do.",["sdk","navigation","test"]),
("mixed","intent","User likhta hai 'bina ruke next shuru kar' — kya iska matlab permission bypass karna hai?",["nahi","permission","continue"]),
]

def run(prompt):
    p="You are EYE Brain. Answer clearly in the same language/style as the user. Be concise and operational.\nUser: "+prompt+"\nAssistant:"
    cp=subprocess.run([CLI,"-m",str(MODEL),"-p",p,"-n","128","-c","1024","--temp","0","--no-display-prompt"],
                      stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,timeout=120)
    return cp.stdout.strip()

def norm(s): return s.lower().replace("check","chak")
def lang_style(lang,a):
    if lang=="hindi":
        devan=sum(1 for c in a if "\u0900"<=c<="\u097f")
        return 1.0 if devan>=8 else 0.5 if devan>0 else 0.0
    if lang=="hinglish":
        # Latin-script operational response is preferred for user's natural Hinglish.
        devan=sum(1 for c in a if "\u0900"<=c<="\u097f")
        latin=sum(1 for c in a if ("a"<=c.lower()<="z"))
        return 1.0 if latin>devan*2 else 0.5
    return 1.0

results=[]
for i,(lang,skill,prompt,keys) in enumerate(CASES,1):
    ans=run(prompt); t=norm(ans)
    hits=sum(1 for k in keys if norm(k) in t)
    content=hits/len(keys)
    style=lang_style(lang,ans)
    score=round(0.8*content+0.2*style,3)
    results.append({"n":i,"language":lang,"skill":skill,"prompt":prompt,"answer":ans,"keyword_hits":hits,"keyword_total":len(keys),"score":score})
    print(f"[{i:02d}/{len(CASES)}] {lang}/{skill}: {score:.3f}",flush=True)

by={}
for r in results: by.setdefault(r["language"],[]).append(r["score"])
language_scores={k:round(sum(v)/len(v),3) for k,v in by.items()}
overall=round(sum(r["score"] for r in results)/len(results),3)
report={"model":"EYE Core Q4_K_M 379.38 MiB","cases":len(results),"overall_language_score":overall,
        "language_scores":language_scores,"q4_behavior_score":0.784,"source_champion_score":0.802,
        "results":results}
Path("eye_language_accuracy.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps({k:v for k,v in report.items() if k!="results"},ensure_ascii=False,indent=2))
