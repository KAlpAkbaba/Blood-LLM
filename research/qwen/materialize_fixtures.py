#!/usr/bin/env python3
"""Materialize small token fixtures and local safetensors headers from user-supplied verified weights.
No downloads, model weights are never copied. Generated header files stay local.
"""
import argparse, hashlib, json, pathlib, struct
P=pathlib.Path
ROOT=P(__file__).resolve().parent
MODELS={
 "qwen25-15b":["a961db72e75d52b18e6b0c9d379e51a26973b233385e0e127fdda7d648aec796"],
 "qwen25-3b":["f9558df91d3b89b4826e4db37439edb52f1d62a4fd602685013e7ca6b9f60f8f","51410930d5cf19a998fdb17ef0c46e4d9ace72c97a975a3331395a8a500f5edb"],
 "qwen3-06b":["f104facf9e7d3005262284629d617664633a149a7706ecd360c09949c7048032"],
}
def sha(p):
 with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def main():
 a=argparse.ArgumentParser(description=__doc__)
 a.add_argument("--scope",required=True,choices=MODELS)
 a.add_argument("--model",required=True,action="append",type=P,help="Pinned safetensors file; repeat for the 3B shards in order")
 a.add_argument("--output-root",type=P,default=ROOT)
 args=a.parse_args();expected=MODELS[args.scope]
 if len(args.model)!=len(expected):raise ValueError("wrong number of model files")
 raw_headers=[]
 for p,digest in zip(args.model,expected):
  if sha(p)!=digest:raise ValueError("original model SHA-256 mismatch")
  with p.open("rb") as f:
   prefix=f.read(8);n=struct.unpack("<Q",prefix)[0]
   if not 1<=n<=131064:raise ValueError("unexpected safetensors header length")
   h=f.read(n)
   if len(h)!=n:raise ValueError("truncated header")
  raw_headers.append(prefix+h)
 expected_headers=json.loads((ROOT/"local-header-checks.json").read_text(encoding="utf8"))
 tokens=json.loads((ROOT/"token-fixtures.json").read_text(encoding="utf8"))
 outputs={}
 for name,rec in tokens.items():
  if name.startswith(args.scope+"/"):
   ids=rec["ids"];assert len(ids)<=1024 and all(isinstance(i,int) and 0<=i<151936 for i in ids)
   b=struct.pack("<"+"I"*len(ids),*ids)
   if hashlib.sha256(b).hexdigest()!=rec["sha256"]:raise ValueError("token fixture hash mismatch")
   outputs[name]=b
 for name,rec in expected_headers.items():
  if name.startswith(args.scope+"/"):
   i=1 if name.endswith("header-1.bin") else 0
   b=raw_headers[i]
   if len(b)!=rec["bytes"] or hashlib.sha256(b).hexdigest()!=rec["sha256"]:raise ValueError("local header hash mismatch")
   outputs[name]=b
 out=args.output_root.resolve()
 for n,b in outputs.items():
  p=out/n
  if not p.resolve().is_relative_to(out):raise ValueError("fixture path escape")
  if p.exists() and (not p.is_file() or p.read_bytes()!=b):raise FileExistsError("existing fixture mismatch: "+n)
 for n,b in outputs.items():
  p=out/n;p.parent.mkdir(parents=True,exist_ok=True)
  if not p.exists():
   with p.open("xb") as f:f.write(b)
 print("Materialized or verified",len(outputs),"local fixtures; all SHA-256 matched; no weight data copied.")
if __name__=="__main__":main()
