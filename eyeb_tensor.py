"""EYEB v0.2 tensor pack/unpack reference implementation.
Standard-library only so it runs in Python EYE without NumPy.
"""
from __future__ import annotations
import hashlib, json, struct
from pathlib import Path

MAGIC=b"EYEB"
VERSION=(0,2)
FIXED=struct.Struct("<4sHHIQ32s")
DTYPE_SIZE={"u8":1,"i8":1,"f16":2,"f32":4,"i32":4}

def _canon(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode("utf-8")

def _numel(shape):
    n=1
    for d in shape:
        if not isinstance(d,int) or d<0:
            raise ValueError("invalid tensor shape")
        n*=d
    return n

def pack_tensors(path,tensors,profile="EYE-Core"):
    payload=bytearray()
    entries=[]
    names=set()
    for t in tensors:
        name=t["name"]; dtype=t["dtype"]; shape=list(t["shape"]); data=bytes(t["data"])
        if name in names: raise ValueError("duplicate tensor name")
        names.add(name)
        if dtype not in DTYPE_SIZE: raise ValueError("unsupported dtype")
        expected=_numel(shape)*DTYPE_SIZE[dtype]
        if len(data)!=expected:
            raise ValueError(f"{name}: expected {expected} bytes, got {len(data)}")
        offset=len(payload)
        payload.extend(data)
        entries.append({"name":name,"dtype":dtype,"shape":shape,"offset":offset,"nbytes":len(data),
                        "sha256":hashlib.sha256(data).hexdigest()})
    manifest={"format":"EYEB","version":"0.2","profile":profile,"tensor_count":len(entries),"tensors":entries}
    meta=_canon(manifest); body=bytes(payload); digest=hashlib.sha256(body).digest()
    Path(path).write_bytes(FIXED.pack(MAGIC,*VERSION,len(meta),len(body),digest)+meta+body)

def open_tensors(path):
    raw=Path(path).read_bytes()
    if len(raw)<FIXED.size: raise ValueError("truncated header")
    magic,major,minor,mlen,plen,digest=FIXED.unpack_from(raw)
    if magic!=MAGIC or (major,minor)!=VERSION: raise ValueError("unsupported EYEB file")
    if len(raw)!=FIXED.size+mlen+plen: raise ValueError("file length mismatch")
    meta=json.loads(raw[FIXED.size:FIXED.size+mlen].decode("utf-8"))
    payload=raw[FIXED.size+mlen:]
    if hashlib.sha256(payload).digest()!=digest: raise ValueError("payload checksum mismatch")
    out={}
    for e in meta["tensors"]:
        start=e["offset"]; end=start+e["nbytes"]
        if start<0 or end>len(payload): raise ValueError("tensor out of bounds")
        data=payload[start:end]
        if hashlib.sha256(data).hexdigest()!=e["sha256"]: raise ValueError("tensor checksum mismatch")
        if e["nbytes"]!=_numel(e["shape"])*DTYPE_SIZE[e["dtype"]]: raise ValueError("tensor size mismatch")
        out[e["name"]]={"dtype":e["dtype"],"shape":e["shape"],"data":data}
    if len(out)!=meta["tensor_count"]: raise ValueError("tensor count mismatch")
    return meta,out
