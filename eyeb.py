"""Minimal EYEB v0.1 reference writer/reader. Standard-library only."""
from __future__ import annotations
import hashlib, json, struct
from pathlib import Path

MAGIC=b"EYEB"
VERSION=(0,1)
FIXED=struct.Struct("<4sHHIQ32s")

def _manifest_bytes(manifest: dict) -> bytes:
    return json.dumps(manifest, sort_keys=True, separators=(",",":"), ensure_ascii=False).encode("utf-8")

def write_eyeb(path, manifest: dict, payload: bytes) -> None:
    meta=_manifest_bytes(manifest)
    digest=hashlib.sha256(payload).digest()
    header=FIXED.pack(MAGIC, VERSION[0], VERSION[1], len(meta), len(payload), digest)
    Path(path).write_bytes(header+meta+payload)

def read_eyeb(path):
    raw=Path(path).read_bytes()
    if len(raw)<FIXED.size:
        raise ValueError("truncated EYEB header")
    magic,major,minor,mlen,plen,digest=FIXED.unpack_from(raw)
    if magic!=MAGIC:
        raise ValueError("bad EYEB magic")
    if (major,minor)!=VERSION:
        raise ValueError(f"unsupported EYEB version {major}.{minor}")
    expected=FIXED.size+mlen+plen
    if len(raw)!=expected:
        raise ValueError(f"length mismatch: expected {expected}, got {len(raw)}")
    meta_raw=raw[FIXED.size:FIXED.size+mlen]
    payload=raw[FIXED.size+mlen:]
    if hashlib.sha256(payload).digest()!=digest:
        raise ValueError("payload checksum mismatch")
    return json.loads(meta_raw.decode("utf-8")), payload
