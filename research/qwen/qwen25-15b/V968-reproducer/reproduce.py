#!/usr/bin/env python3
"""Offline benchmark reproducer for the fixed Qwen2.5-1.5B BF16 workload.
Requires an existing audited Linux Blood binary, pinned container image, and PyTorch tree.
No download, install, or alteration of input artifacts.
"""
import argparse, hashlib, json, pathlib, statistics, subprocess, sys, time, math
P=pathlib.Path
ROOT=P(__file__).resolve().parent
IMAGE="sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76"
MODEL_SHA="a961db72e75d52b18e6b0c9d379e51a26973b233385e0e127fdda7d648aec796"
BIN_SHA="f820f7e38dc01991ebc7152f9683297138fb86bb750b6892e86025542f6354c6"
LABELS=("en-code","en-math","tr-dialogue","tr-explanation","fr-explanation","es-analysis","ja-description","structured-rare")
def sha(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def required(p, expected):
    if sha(p)!=expected: raise ValueError(f"unexpected SHA256: {p.name}")
def mount(p,target):
    return ["--mount",f"type=bind,source={p.resolve()},target={target},readonly"]
def check_gpu():
    def ticks():
        if sys.platform=="win32":
            import ctypes
            a,b,c=ctypes.c_uint64(),ctypes.c_uint64(),ctypes.c_uint64()
            if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(a),ctypes.byref(b),ctypes.byref(c)): raise RuntimeError("CPU status unavailable")
            return a.value,b.value+c.value
        line=P("/proc/stat").read_text().splitlines()[0].split()[1:9]
        x=list(map(int,line));return x[3]+x[4],sum(x)
    a,b=ticks(); time.sleep(.85); c,d=ticks()
    if 100*(1-(c-a)/max(1,d-b))>=15: raise RuntimeError("host CPU busy; stop")
    row=subprocess.check_output(["nvidia-smi","--query-gpu=utilization.gpu,memory.free","--format=csv,noheader,nounits"],text=True).splitlines()
    if len(row)!=1: raise RuntimeError("this fixture specifies exactly one visible GPU")
    util,free=map(int,row[0].split(","))
    if util>25 or free<12288: raise RuntimeError("GPU busy or less than 12 GiB free; stop")
    if sys.platform=="win32":
        import ctypes
        class M(ctypes.Structure):
            _fields_=[("length",ctypes.c_uint32),("load",ctypes.c_uint32),("total",ctypes.c_uint64),("free",ctypes.c_uint64),("other",ctypes.c_uint64*5)]
        m=M(ctypes.sizeof(M))
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)) or m.free<12*1024**3: raise RuntimeError("host RAM guard")
        import shutil
        if shutil.disk_usage("C:/").free<15*1024**3: raise RuntimeError("system disk reserve")
    else:
        mi=P("/proc/meminfo").read_text()
        avail=int(next(line.split()[1] for line in mi.splitlines() if line.startswith("MemAvailable:")))
        if avail<12*1024**2: raise RuntimeError("host RAM guard")
        import shutil
        if shutil.disk_usage("/").free<15*1024**3: raise RuntimeError("system disk reserve")
def parse(log):
    lines=log.splitlines()
    x=[l.split(",") for l in lines if l.startswith("BENCH791,1,")]
    lat=[float(l.split(",")[2]) for l in lines if l.startswith("LAT791,")]
    ids=[int(l.split(",")[2]) for l in lines if l.startswith("PRED791,")]
    if len(x)!=1 or len(lat)!=128 or len(ids)!=129 or int(x[0][2])!=128: raise ValueError("incomplete result")
    lat.sort(); a=x[0]
    return dict(PP_ms=float(a[3]),TTFT_ms=float(a[4]),TG_tok_s=128000/float(a[5]),P95_ms=lat[math.ceil(.95*128)-1],P99_ms=lat[math.ceil(.99*128)-1]),ids
def run(args, label, engine, round_nr):
    check_gpu()
    command=["docker","run","--rm","--pull=never","--network","none","--read-only","--cap-drop","ALL","--security-opt","no-new-privileges","--user","65534:65534","--memory","6g","--pids-limit","64","--cpus","2","--gpus","device=0","--tmpfs","/tmp:rw,exec,nosuid,nodev,size=2g,mode=1777","--env","HOME=/tmp"]
    command+=mount(args.model,"/model-bf16.safetensors")+mount(args.fixtures/label,"/inputs")+mount(args.fixtures/"header.bin","/header")
    if engine=="blood":
        command+=mount(args.binary,"/model-linux")
        script="set -eu; mkdir /tmp/work; cp /model-linux /tmp/work/model; chmod 700 /tmp/work/model; cp /header /tmp/work/header.bin; cp /inputs/prompt.bin /inputs/forced-128.bin /tmp/work/; cd /tmp/work; timeout 300 ./model 128 forced"
    else:
        command+=mount(args.torch,"/torch")+mount(ROOT/"reference.py","/reference")
        script="set -eu; mkdir /tmp/work; cp /reference /tmp/work/reference.py; cp /header /tmp/work/header.bin; cp /inputs/PROMPTS.json /inputs/forced-128.bin /tmp/work/; cd /tmp/work; export PYTHONPATH=/torch; export LD_LIBRARY_PATH=/torch/torch/lib:/torch/nvidia/cublas/lib:/torch/nvidia/cuda_runtime/lib:/torch/nvidia/cuda_nvrtc/lib:/torch/nvidia/cudnn/lib:/torch/nvidia/cufft/lib:/torch/nvidia/curand/lib:/torch/nvidia/cusolver/lib:/torch/nvidia/cusparse/lib:/torch/nvidia/nccl/lib:/torch/nvidia/nvjitlink/lib:/torch/nvidia/nvtx/lib:/usr/local/nvidia/lib64; timeout 300 python -B reference.py strict 128 forced"
    command+=["--entrypoint","/bin/sh",IMAGE,"-c",script]
    name=args.output/f"{label}-{engine}-r{round_nr}.log"
    with name.open("x",encoding="utf-8") as f:
        p=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,text=True,timeout=330)
    if p.returncode: raise RuntimeError(f"benchmark {label} {engine} ended with {p.returncode}; log retained")
    result,ids=parse(name.read_text(encoding="utf-8"))
    return result,ids
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model",type=P,required=True)
    ap.add_argument("--binary",type=P,required=True)
    ap.add_argument("--torch",type=P,required=True)
    ap.add_argument("--fixtures",type=P,default=ROOT/"fixtures")
    ap.add_argument("--output",type=P,required=True)
    ap.add_argument("--case",choices=LABELS,action="append")
    ap.add_argument("--validate-only",action="store_true")
    a=ap.parse_args()
    required(a.model,MODEL_SHA);required(a.binary,BIN_SHA)
    manifest=json.loads((ROOT/"fixture-sha256.json").read_text())
    for rel,digest in manifest.items():required(a.fixtures/rel,digest)
    if not (a.torch/"torch").is_dir():raise ValueError("missing PyTorch tree")
    if a.validate_only: print("validated model, binary and all fixtures");return
    a.output.mkdir(exist_ok=False)
    cohorts=a.case or LABELS; results=[]
    for label in cohorts:
        for i in (1,2):
            pair={}; pred={}
            for engine in (("blood","torch") if i==1 else ("torch","blood")):
                pair[engine],pred[engine]=run(a,label,engine,i)
            native_digest=hashlib.sha256(",".join(map(str,pred["blood"])).encode()).hexdigest()
            expected_native=json.loads((ROOT/"expected-native-sha256.json").read_text())[label]
            if native_digest!=expected_native: raise RuntimeError(f"native output IDs changed: {label}")
            same=sum(x==y for x,y in zip(pred["blood"],pred["torch"]))
            expected=json.loads((ROOT/"expected-rank.json").read_text())[label]
            if same!=expected: raise RuntimeError(f"rank count changed: {label} {same} != {expected}")
            results.append(dict(case=label,round=i,rank_match=same,**pair))
            print(label,i,"rank",same, pair,flush=True)
    metrics=tuple(results[0]["blood"])
    summary={k:dict(blood=statistics.median(r["blood"][k] for r in results),torch=statistics.median(r["torch"][k] for r in results),wins=sum((r["blood"][k]>r["torch"][k]) if k=="TG_tok_s" else (r["blood"][k]<r["torch"][k]) for r in results),pairs=len(results)) for k in metrics}
    (a.output/"results.json").write_text(json.dumps({"results":results,"summary":summary},indent=2))
    print(json.dumps(summary,indent=2))
if __name__=="__main__":main()

