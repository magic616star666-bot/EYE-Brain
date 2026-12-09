"""EYE Brain v0.1 container round-trip experiment."""
import os, sys, tempfile
from eyeb import write_eyeb, read_eyeb

manifest={
    "format":"EYEB",
    "profile":"EYE-Core",
    "target_mb":500,
    "languages":["hi","hinglish","en"],
    "architecture":"research-placeholder",
    "quantization":{"strategy":"mixed-precision-research"},
    "capabilities":["local-inference-research","tool-routing-research"],
}
payload=("EYE-BRAIN-PAYLOAD-"*4096).encode()

with tempfile.TemporaryDirectory() as td:
    path=os.path.join(td,"eye_core_test.eyeb")
    write_eyeb(path,manifest,payload)
    got_meta,got_payload=read_eyeb(path)
    assert got_meta==manifest
    assert got_payload==payload
    print("="*48)
    print("EYE BRAIN EYEB v0.1")
    print("Container round-trip : PASS")
    print("Integrity SHA-256    : PASS")
    print("Languages            : Hindi / Hinglish / English")
    print("Target profile       : EYE Core ~500 MB")
    print("Test file bytes      :",os.path.getsize(path))
    print("Python               :",sys.version.split()[0])
    print("="*48)
