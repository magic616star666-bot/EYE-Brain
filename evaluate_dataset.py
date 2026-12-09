import json, re, sys
from collections import Counter

PATH = sys.argv[1] if len(sys.argv) > 1 else "data/eye_specialization_v1.jsonl"
required_skills={"automation","android","coding","tool_verification","tool_adapter","social_media","hinglish","reliability","orchestration"}
rows=[]
errors=[]
verification_pattern=re.compile(r"\b(verif(?:y|ied|ies|ication)|confirm(?:ed|ation)?|evidence|check(?:ed|s|ing)?)\b", re.I)
success_pattern=re.compile(r"\b(done|published|uploaded|fixed|successful)\b", re.I)

with open(PATH,encoding="utf-8") as f:
    for n,line in enumerate(f,1):
        try:
            r=json.loads(line)
        except Exception as e:
            errors.append(f"line {n}: invalid JSON: {e}")
            continue
        rows.append(r)
        msgs=r.get("messages",[])
        roles=[m.get("role") for m in msgs]
        if roles != ["system","user","assistant"]:
            errors.append(f"{r.get('id')}: roles must be system,user,assistant")
        answer=msgs[-1].get("content","") if msgs else ""
        if len(answer)<80:
            errors.append(f"{r.get('id')}: answer too short")
        if success_pattern.search(answer) and r.get("skill") in {"automation","social_media","coding","tool_verification"}:
            if not verification_pattern.search(answer):
                errors.append(f"{r.get('id')}: consequential success wording lacks verification/evidence language")

ids=[r.get("id") for r in rows]
if len(ids)!=len(set(ids)):
    errors.append("duplicate ids")
skills=Counter(r.get("skill") for r in rows)
langs=Counter(r.get("language") for r in rows)
missing=required_skills-set(skills)
if missing:
    errors.append("missing skills: "+", ".join(sorted(missing)))

print("EYE DATASET QUALITY CHECK")
print("examples :",len(rows))
print("skills   :",dict(skills))
print("languages:",dict(langs))
if errors:
    print("STATUS   : FAIL")
    for e in errors:
        print(" -",e)
    raise SystemExit(1)
print("STATUS   : PASS")
