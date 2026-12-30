# Independent PyTorch GPU reference for actual 98,688-weight v10 FP32 checkpoint. No external data.
import os,sys,math,struct,json
from pathlib import Path
import time
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8";os.environ["OMP_NUM_THREADS"]="1";os.environ["MKL_NUM_THREADS"]="1"
import torch
import torch.nn.functional as F
assert torch.cuda.is_available();device=torch.device("cuda:0");torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
STEPS=64
SETS=json.loads(Path(__file__).with_name("corpus.json").read_text(encoding="utf-8-sig"))
TRAIN=SETS["train"]
all_docs=sum(SETS.values(),[])
assert len(TRAIN)==64 and len(all_docs)==len(set(all_docs))==88 and all(len(doc.encode("utf-8"))+1<=64 for doc in all_docs)
symbol=list(range(256));lookup={b:b+3 for b in symbol}
V,D,H,L,HEADS,BATCH,CTX=259,64,128,2,4,2,64
shapes=[(V,D)]+[(D,D),(D,D),(D,D),(D,D),(D,H),(H,D)]*L+[(D,V)]
N=sum(r*c for r,c in shapes);assert N==98688
def encode(doc,eos=True):return [0]+[lookup.get(b,2) for b in doc.encode()]+([1] if eos else [])
def example(doc):
    ids=encode(doc);return ids[:-1],ids[1:]
def init():
    weights=[]
    for l,(r,c) in enumerate(shapes):
        vals=[(((i*37+l*53+(i//7)*17)%101)-50)*.004+(.3 if l==0 and (i//c)%c==i%c else 0.) for i in range(r*c)]
        weights.append(torch.tensor(vals,dtype=torch.float32).reshape(r,c))
    return weights
def rms(x):return x/torch.sqrt(torch.mean(x*x,dim=-1,keepdim=True)+1e-5)
def forward(seq,w):
    n=len(seq);assert 1<=n<=CTX
    pos=.002*torch.arange(1,n+1,dtype=torch.float32,device=device).reshape(n,1)*torch.arange(1,D+1,dtype=torch.float32,device=device).reshape(1,D)
    h=w[0][torch.tensor(seq,dtype=torch.long,device=device)]+pos
    mask=torch.triu(torch.ones((n,n),dtype=torch.bool,device=device),diagonal=1)
    for l in range(L):
        i=1+6*l;x=rms(h);q,k,v=x@w[i],x@w[i+1],x@w[i+2]
        ctx=[]
        for j in range(0,D,D//HEADS):
            dim=D//HEADS;scores=(q[:,j:j+dim]@k[:,j:j+dim].T)/math.sqrt(dim)
            att=torch.softmax(scores.masked_fill(mask,float("-inf")),dim=-1)
            ctx.append(att@v[:,j:j+dim])
        h1=h+torch.cat(ctx,dim=-1)@w[i+3]
        h=h1+torch.relu(rms(h1)@w[i+4])@w[i+5]
    return rms(h)@w[-1]
def crc32c(data):
    crc=0xffffffff
    for b in data:
        crc^=b
        for _ in range(8):crc=(crc>>1)^(0x82f63b78 if crc&1 else 0)
    return crc^0xffffffff
def load(name,step):
    raw=Path(name).read_bytes()
    assert len(raw)==1184792 and raw[:8]==b"BLDV10F\0"
    assert crc32c(raw[:-8])==struct.unpack_from("<Q",raw,len(raw)-8)[0]
    f=struct.unpack_from("<3Q",raw,8);assert f==(10,CTX,len(raw)-40)
    data=raw[32:-8]
    assert data[:8]==b"BLDV08F\0" and crc32c(data[:-8])==struct.unpack_from("<Q",data,len(data)-8)[0]
    hdr=struct.unpack_from("<14Q",data,8)
    assert hdr[:8]==(8,32,V,D,H,L,HEADS,BATCH) and hdr[9:11]==(step,step*BATCH) and hdr[-2:]==(len(symbol),N)
    assert data[120:120+len(symbol)]==bytes(symbol)
    offset=120+len(symbol);out=[]
    for r,c in shapes:
        triples=struct.unpack_from("<"+"f"*(3*r*c),data,offset)
        out.append(torch.tensor(triples[::3],dtype=torch.float32).reshape(r,c));offset+=12*r*c+8
    assert offset==len(data)-8
    return out
def greedy(w,prompt="Sabah"):
    ids=encode(prompt,False)
    for _ in range(12):
        next_id=forward(ids,w)[-1].argmax().item();ids.append(next_id)
        if next_id==1:break
    return ids
def metrics(w):
    out={}
    with torch.no_grad():
        for name,docs in SETS.items():
            total=correct=0;loss=0.
            for doc in docs:
                seq,y=example(doc);z=forward(seq,w);target=torch.tensor(y,dtype=torch.long)
                loss+=F.cross_entropy(z,target,reduction="sum").item();total+=len(y);correct+=(z.argmax(-1)==target).sum().item()
            out[name]=dict(loss=loss/total,ppl=math.exp(loss/total),correct=correct,total=total)
    return out

import ctypes
from ctypes import wintypes
class PMC(ctypes.Structure):
    _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(k,ctypes.c_size_t) for k in ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]

def host_memory():
    p=PMC();p.cb=ctypes.sizeof(p);k=ctypes.WinDLL('kernel32',use_last_error=True);k.GetCurrentProcess.restype=wintypes.HANDLE;k.K32GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(PMC),wintypes.DWORD];assert k.K32GetProcessMemoryInfo(k.GetCurrentProcess(),ctypes.byref(p),p.cb)
    return p.PeakWorkingSetSize,p.WorkingSetSize,p.PeakPagefileUsage

start=time.perf_counter_ns();w0=load("train-v10.blmd",64);loaded=time.perf_counter_ns();torch.cuda.init();torch.cuda.synchronize();context=time.perf_counter_ns();w=[x.to(device) for x in w0];torch.cuda.synchronize();uploaded=time.perf_counter_ns();print(f"META torch={torch.__version__} cuda={torch.version.cuda} device={torch.cuda.get_device_name(0)} checkpoint_ms={(loaded-start)/1e6} context_ms={(context-loaded)/1e6} weights_upload_ms={(uploaded-context)/1e6} raw_weight_bytes={sum(x.numel()*x.element_size() for x in w)}",flush=True)
torch.cuda.reset_peak_memory_stats()
with torch.inference_mode():
    for label,prompt in [("short","Sabah"),("long","The quiet morning light falls across the river.")]:
        seq=encode(prompt,False);base=list(seq);z=forward(seq,w).cpu();rows=[z]
        for _ in range(8):
            seq.append(int(z[-1].argmax()));z=forward(seq,w)[-1:].cpu();rows.append(z)
        out=torch.cat(rows).flatten();assert out.numel()==len(seq)*V
        Path(f"torchgpu-{label}-logits.bin").write_bytes(struct.pack(f"<{out.numel()}f",*out.tolist()))
        Path(f"torchgpu-{label}-ids.bin").write_bytes(struct.pack(f"<{len(seq)}Q",*seq))
        print(f"OUTPUT mode=torchgpu label={label} prompt={len(base)} rows={len(seq)} logits={out.numel()}",flush=True)
        if '--bench' not in sys.argv:continue
        for trial in range(6):
            s=0.;torch.cuda.synchronize();p0=time.perf_counter_ns()
            for _ in range(4):s+=float(forward(base,w).cpu()[-1,-1])
            torch.cuda.synchronize();p1=time.perf_counter_ns();prep=dec=0
            for _ in range(4):
                pr0=time.perf_counter_ns();forward(base,w).cpu();torch.cuda.synchronize();pr1=time.perf_counter_ns();prep+=pr1-pr0
                ids=list(base);d0=time.perf_counter_ns()
                for i in range(8):
                    ids.append(seq[len(base)+i]);s+=float(forward(ids,w)[-1:].cpu()[0,-1])
                torch.cuda.synchronize();dec+=time.perf_counter_ns()-d0
            print(f"BENCH,torchgpu,{label},trial={trial},prefill_ticks={(p1-p0)/100},decode_ticks={dec/100},decode_prep_ticks={prep/100},sum={s}",flush=True)
free,total=torch.cuda.mem_get_info();peak,cur,page=host_memory();print(f"MEMORY,torchgpu,peak_working_set_bytes={peak},current_working_set_bytes={cur},peak_pagefile_bytes={page},peak_torch_allocated_bytes={torch.cuda.max_memory_allocated()},peak_torch_reserved_bytes={torch.cuda.max_memory_reserved()},device_free_bytes={free},device_total_bytes={total}",flush=True)