"""Import a real Safetensors model into EYEB v0.2 without third-party packages.
Research model: peft-internal-testing/tiny-random-GPT2LMHeadModel/model.safetensors
This validates real tensor ingestion; the random tiny model is NOT a useful brain.
"""
import json, struct, urllib.request, os, tempfile
from eyeb_tensor import pack_tensors, open_tensors

MODEL_URL="https://huggingface.co/peft-internal-testing/tiny-random-GPT2LMHeadModel/resolve/main/model.safetensors"

DTYPE_MAP={"F32":("f32",4),"F16":("f16",2),"I8":("i8",1),"U8":("u8",1)}

def parse_safetensors(path):
    raw=open(path,"rb").read()
    if len(raw)<8: raise ValueError("truncated safetensors")
    hlen=struct.unpack("<Q",raw[:8])[0]
    header=json.loads(raw[8:8+hlen].decode("utf-8"))
    data_start=8+hlen
    tensors=[]
    for name,info in header.items():
        if name=="__metadata__": continue
        dtype=info["dtype"]
        if dtype not in DTYPE_MAP:
            raise ValueError(f"unsupported dtype {dtype} in {name}")
        eyeb_dtype,itemsize=DTYPE_MAP[dtype]
        shape=info["shape"]; a,b=info["data_offsets"]
        blob=raw[data_start+a:data_start+b]
        n=1
        for d in shape: n*=d
        if len(blob)!=n*itemsize: raise ValueError(f"size mismatch {name}")
        tensors.append({"name":name,"dtype":eyeb_dtype,"shape":shape,"data":blob})
    return tensors,header.get("__metadata__",{})

with tempfile.TemporaryDirectory() as td:
    src=os.path.join(td,"model.safetensors")
    dst=os.path.join(td,"tiny_gpt2.eyeb")
    print("Downloading real Safetensors model...")
    urllib.request.urlretrieve(MODEL_URL,src)
    print("Source bytes          :",os.path.getsize(src))
    tensors,metadata=parse_safetensors(src)
    print("Real tensors parsed   :",len(tensors))
    pack_tensors(dst,tensors,profile="EYE-Import-Test")
    manifest,loaded=open_tensors(dst)
    assert len(loaded)==len(tensors)
    for t in tensors:
        x=loaded[t["name"]]
        assert x["shape"]==t["shape"] and x["dtype"]==t["dtype"] and x["data"]==t["data"]
    print("="*56)
    print("EYE BRAIN - REAL SAFETENSORS -> EYEB IMPORT")
    print("Remote model download : PASS")
    print("Safetensors parsing   : PASS")
    print("Real tensor import    : PASS")
    print("EYEB roundtrip        : PASS")
    print("Integrity validation  : PASS")
    print("Tensor count          :",len(tensors))
    print("EYEB bytes            :",os.path.getsize(dst))
    print("="*56)
