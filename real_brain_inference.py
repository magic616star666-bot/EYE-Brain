import json
import os
import platform
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = os.environ.get("EYE_BASE_MODEL", "HuggingFaceTB/SmolLM2-135M-Instruct")
OUT = "eye_brain_real_inference.json"

tests = [
    ("automation", "Create a safe 5-step automation plan to build an Android project, detect a compile error, retry after a fix, and verify the APK."),
    ("android", "An Android Gradle build fails at compileDebugJavaWithJavac. Give a concise diagnostic sequence."),
    ("social", "Create a concise cross-platform workflow for preparing one product update for Instagram, X, YouTube Community, and LinkedIn. Do not claim actions were published."),
    ("hinglish", "Hinglish mein samjhao: automation agent ko tool call ke baad result verify kyu karna chahiye?"),
]

print("=" * 72)
print("EYE BRAIN — REAL PRETRAINED MODEL INFERENCE")
print("=" * 72)
print("Model   :", MODEL_ID)
print("Python  :", sys.version.split()[0])
print("Torch   :", torch.__version__)
print("Machine :", platform.machine())
print("Device  : CPU")
print("=" * 72)

start = time.time()
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float32,
    low_cpu_mem_usage=True,
)
model.eval()
print(f"LOAD PASS: {time.time()-start:.2f}s")

results = []
for skill, prompt in tests:
    messages = [
        {"role": "system", "content": "You are the EYE Brain baseline evaluator. Be concise, practical, safe, and never pretend an external action succeeded unless verified."},
        {"role": "user", "content": prompt},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt")
    t0 = time.time()
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=96,
            do_sample=False,
            repetition_penalty=1.05,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated = out[0][inputs["input_ids"].shape[1]:]
    answer = tokenizer.decode(generated, skip_special_tokens=True).strip()
    secs = time.time() - t0
    print(f"\n[{skill.upper()}] PASS ({secs:.2f}s)")
    print("PROMPT:", prompt)
    print("ANSWER:", answer)
    results.append({"skill": skill, "prompt": prompt, "answer": answer, "seconds": round(secs, 3)})

report = {
    "status": "PASS",
    "stage": "real_pretrained_inference_baseline",
    "model": MODEL_ID,
    "device": "cpu",
    "skills_target": ["automation", "coding_android", "tool_adapter_operation", "social_media_operations"],
    "languages_target": ["Hindi", "Hinglish", "English"],
    "format_target": ".eyeb",
    "size_target_mb": 500,
    "results": results,
}
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)

print("\n" + "=" * 72)
print("REAL MODEL INFERENCE: PASS")
print("Report:", OUT)
print("NOTE: This is the baseline model, not yet the specialized EYE Brain.")
print("=" * 72)
