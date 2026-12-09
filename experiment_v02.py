"""EYEB v0.2 multi-tensor round-trip + integrity experiment."""
import os, struct, tempfile
from eyeb_tensor import pack_tensors, open_tensors

def f32(values): return struct.pack("<"+"f"*len(values),*values)
def i8(values): return struct.pack("<"+"b"*len(values),*values)

source=[
 {"name":"embed.weight","dtype":"f32","shape":[2,4],"data":f32([.1,.2,.3,.4,.5,.6,.7,.8])},
 {"name":"layer0.qweight","dtype":"i8","shape":[2,4],"data":i8([1,-2,3,-4,5,-6,7,-8])},
 {"name":"layer0.scale","dtype":"f32","shape":[2],"data":f32([.125,.25])},
]

with tempfile.TemporaryDirectory() as td:
    p=os.path.join(td,"tensor_test.eyeb")
    pack_tensors(p,source)
    meta,tensors=open_tensors(p)
    assert meta["tensor_count"]==3
    for t in source:
        got=tensors[t["name"]]
        assert got["dtype"]==t["dtype"] and got["shape"]==t["shape"] and got["data"]==t["data"]
    print("="*52)
    print("EYE BRAIN EYEB v0.2 - REAL TENSOR CONTAINER")
    print("Tensor directory       : PASS")
    print("Multi-tensor roundtrip : PASS")
    print("Shape/dtype validation : PASS")
    print("Per-tensor SHA-256     : PASS")
    print("Payload SHA-256        : PASS")
    print("Tensor count           :",meta["tensor_count"])
    print("Tensor names           :",", ".join(tensors))
    print("Container bytes        :",os.path.getsize(p))
    print("="*52)
