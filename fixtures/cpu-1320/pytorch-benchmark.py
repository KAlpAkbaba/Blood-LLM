# Independent PyTorch CPU reference and exact-weight native benchmark verifier.
# This is not a Blood engine dependency; quant mode is a DENSE DEQUANTIZED oracle.
import sys, os, math, struct, json, hashlib, time
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"]=""
os.environ["OMP_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
# The Windows venv launcher can be a parent process. Read actual Python PID peak WS
# from inside the child, not launcher memory observed externally.
import atexit, ctypes
from ctypes import wintypes
class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_=[("cb",wintypes.DWORD),("PageFaultCount",wintypes.DWORD),
              ("PeakWorkingSetSize",ctypes.c_size_t),("WorkingSetSize",ctypes.c_size_t),
              ("QuotaPeakPagedPoolUsage",ctypes.c_size_t),("QuotaPagedPoolUsage",ctypes.c_size_t),
              ("QuotaPeakNonPagedPoolUsage",ctypes.c_size_t),("QuotaNonPagedPoolUsage",ctypes.c_size_t),
              ("PagefileUsage",ctypes.c_size_t),("PeakPagefileUsage",ctypes.c_size_t)]
def own_peak():
    try:
        kern=ctypes.WinDLL("kernel32",use_last_error=True)
        psapi=ctypes.WinDLL("psapi",use_last_error=True)
        kern.GetCurrentProcess.restype=wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(PROCESS_MEMORY_COUNTERS),wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype=wintypes.BOOL
        info=PROCESS_MEMORY_COUNTERS();info.cb=ctypes.sizeof(info)
        if not psapi.GetProcessMemoryInfo(kern.GetCurrentProcess(),ctypes.byref(info),info.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        print(f"MEMORY,{os.getpid()},{info.PeakWorkingSetSize},{info.WorkingSetSize}",flush=True)
    except Exception as ex:
        print(f"MEMORY_UNAVAILABLE,{ex}",flush=True)
atexit.register(own_peak)
import torch
import torch.nn.functional as F
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
mode,state=sys.argv[1:3]
assert state in ("cold","warm")
train=["red cat sits.","red dog runs.","red fox jumps.","blue cat sits.","blue dog runs.","green cat sits.","green fox jumps.","yellow dog runs."]
symbols=sorted(set(b for doc in train for b in doc.encode("utf-8")))
lookup={b:i+3 for i,b in enumerate(symbols)}
V,D,H,HEADS,BATCH=len(symbols)+3,10,20,2,2
shapes=[(V,D),(D,D),(D,D),(D,D),(D,D),(D,H),(H,D),(D,V)]
def encode(doc,eos=True):
    return [0]+[lookup.get(b,2) for b in doc.encode("utf-8")]+([1] if eos else [])
prompt=encode("blue fox",False)
suffix=[3,20,4,1,21,3,20,4]
docs=[encode(d) for d in train]
examples=[(d[:-1],d[1:]) for d in docs]
def init(dtype):
    out=[]
    for l,(rows,cols) in enumerate(shapes):
        p=[(((i*37+l*53+(i//7)*17)%101)-50)*.004+(.3 if l==0 and (i//cols)%cols==i%cols else 0.) for i in range(rows*cols)]
        out.append(torch.nn.Parameter(torch.tensor(p,device="cpu",dtype=dtype).reshape(rows,cols)))
    return out
def rms(x):
    return x/torch.sqrt(torch.mean(x*x,dim=-1,keepdim=True)+1e-5)
def forward(seq,w):
    n=len(seq)
    pos=.002*torch.arange(1,n+1,dtype=w[0].dtype).reshape(n,1)*torch.arange(1,D+1,dtype=w[0].dtype).reshape(1,D)
    h=w[0][torch.tensor(seq,dtype=torch.long)]+pos
    norm=rms(h);q,k,v=norm@w[1],norm@w[2],norm@w[3]
    mask=torch.triu(torch.ones((n,n),dtype=torch.bool),diagonal=1)
    contexts=[]
    for i in range(0,D,D//HEADS):
        d=D//HEADS
        att=torch.softmax(((q[:,i:i+d]@k[:,i:i+d].T)/math.sqrt(d)).masked_fill(mask,float("-inf")),dim=-1)
        contexts.append(att@v[:,i:i+d])
    h1=h+torch.cat(contexts,dim=-1)@w[4]
    h2=h1+torch.relu(rms(h1)@w[5])@w[6]
    return rms(h2)@w[7]
class KV:
    def __init__(self,w):
        self.w=w;self.k=torch.empty((24,D));self.v=torch.empty((24,D));self.n=0
    def decode(self,id):
        w=self.w;n=self.n;d=D//HEADS
        h=w[0][id:id+1]+.002*(n+1)*torch.arange(1,D+1,dtype=torch.float32).reshape(1,D)
        x=rms(h);q,k,v=x@w[1],x@w[2],x@w[3]
        self.k[n]=k[0];self.v[n]=v[0];self.n+=1
        contexts=[]
        for i in range(0,D,d):
            att=torch.softmax((q[:,i:i+d]@self.k[:self.n,i:i+d].T)/math.sqrt(d),dim=-1)
            contexts.append(att@self.v[:self.n,i:i+d])
        h1=h+torch.cat(contexts,-1)@w[4]
        h2=h1+torch.relu(rms(h1)@w[5])@w[6]
        return rms(h2)@w[7]
    def prefill(self,seq):
        return torch.cat([self.decode(id) for id in seq],0)
def crc32c(data):
    crc=0xffffffff
    for b in data:
        crc^=b
        for _ in range(8):
            crc=(crc>>1)^(0x82f63b78 if crc&1 else 0)
    return crc^0xffffffff
def read_weights(path="train32.blmd",step=8):
    data=Path(path).read_bytes()
    assert len(data)==16055 and data[:8]==b"BLDV04F\0"
    fields=struct.unpack_from("<14Q",data,8)
    assert fields[:7]==(4,32,V,D,H,HEADS,BATCH) and fields[9:11]==(step,step*2)
    assert crc32c(data[:-8])==struct.unpack_from("<Q",data,len(data)-8)[0]
    assert data[120:120+len(symbols)]==bytes(symbols)
    offset=120+len(symbols)
    out=[]
    for rows,cols in shapes:
        triples=struct.unpack_from("<"+"f"*(3*rows*cols),data,offset)
        out.append(torch.tensor(triples[0::3],dtype=torch.float32).reshape(rows,cols))
        offset+=12*rows*cols+8
    assert offset==len(data)-8
    return out
def read_weights64(path="train64.blmd",step=8):
    data=Path(path).read_bytes()
    assert len(data)==31975 and data[:8]==b"BLDV03\0\0"
    outer=struct.unpack_from("<7Q",data,8)
    assert outer[:4]==(3,HEADS,BATCH,step*2)
    assert crc32c(data[:-8])==struct.unpack_from("<Q",data,len(data)-8)[0]
    nested=data[64:-8];assert len(nested)==outer[-1] and nested[:8]==b"BLDTXT1\0"
    assert struct.unpack_from("<7Q",nested,8)==(1,V,D,H,step,len(symbols),1320)
    assert nested[64:64+len(symbols)]==bytes(symbols)
    assert crc32c(nested[:-8])==struct.unpack_from("<Q",nested,len(nested)-8)[0]
    offset=64+len(symbols);out=[]
    for rows,cols in shapes:
        triples=struct.unpack_from("<"+"d"*(3*rows*cols),nested,offset)
        out.append(torch.tensor(triples[0::3],dtype=torch.float64).reshape(rows,cols))
        offset+=24*rows*cols+16
    assert offset==len(nested)-8
    return out
def generated(w):
    ids=prompt[:]
    for _ in range(8):
        best=forward(ids,w)[-1].argmax().item()
        ids.append(best)
        if best==1:break
    return ids
def stored_ids(name):
    data=Path(name+"-ids.bin").read_bytes()
    return list(struct.unpack("<"+"Q"*(len(data)//8),data))
def train_exact(initial):
    w=[torch.nn.Parameter(p.detach().clone()) for p in initial]
    opt=torch.optim.Adam(w,lr=.02,betas=(.9,.999),eps=1e-8,foreach=False,fused=False)
    for step in range(8):
        opt.zero_grad(set_to_none=True);total=0;value=0.
        for offset in range(BATCH):
            seq,y=examples[(step*BATCH+offset)%len(train)];total+=len(y)
            value+=F.cross_entropy(forward(seq,w),torch.tensor(y,dtype=torch.long),reduction="sum")
        (value/total).backward();opt.step()
    return w
def eval_loss(w,docs):
    loss=0.;total=correct=0
    for doc in docs:
        ids=encode(doc);z=forward(ids[:-1],w)
        target=torch.tensor(ids[1:],dtype=torch.long)
        loss+=F.cross_entropy(z,target,reduction="sum").item();total+=len(target)
        correct+=(z.argmax(-1)==target).sum().item()
    return dict(loss=loss/total,correct=correct,total=total)
def read_packed(name):
    out=[]
    total=0
    for i,(rows,cols) in enumerate(shapes):
        data=Path(f"{name}-{i}.bin").read_bytes()
        r,c,bits,g=struct.unpack_from("<4Q",data)
        assert (r,c)==(rows,cols) and bits in (4,8) and 1<=g<=c
        ng=(c+g-1)//g
        scales=struct.unpack_from("<"+"f"*(r*ng),data,32)
        payload=data[32+4*r*ng:];qmax=127 if bits==8 else 7
        assert len(payload)==(r*c if bits==8 else (r*c+1)//2)
        assert all(math.isfinite(s) and s>0 for s in scales)
        codes=[]
        for j in range(r*c):
            code=payload[j] if bits==8 else ((payload[j//2]>>(4*(j%2)))&15)
            assert code<=2*qmax
            codes.append((code-qmax)*scales[(j//c)*ng+(j%c)//g])
        out.append(torch.tensor(codes,dtype=torch.float32).reshape(r,c));total+=len(data)
    assert total=={"q8row":2000,"q4row":1340,"q4g8":1884}[name]
    return out
def fixed(w,name):
    if name=="kv":
        kv=KV(w);results=[kv.prefill(prompt)]
        for id in suffix:results.append(kv.decode(id))
    else:
        seq=prompt[:];results=[forward(seq,w)]
        for id in suffix:
            seq.append(id);results.append(forward(seq,w)[-1:])
    return torch.cat(results,0)
if mode=="verify":
    report={}
    with torch.no_grad():
        for name in ("full","kv","q8row","q4row","q4g8"):
            w=read_weights() if name in ("full","kv") else read_packed(name)
            z=fixed(w,name)
            got=torch.tensor(struct.unpack("<442f",Path(name+"-logits.bin").read_bytes())).reshape(17,26)
            err=(got-z).abs().max().item()
            ids_ok=bool(torch.equal(got.argmax(-1),z.argmax(-1)))
            report[name]=dict(max_abs_error=err,all_17_argmax_equal=ids_ok,logits=got.numel())
            assert err<2e-5 and ids_ok,(name,report[name])
            native_ids=stored_ids(name); assert native_ids==generated(w);report[name]["greedy_ids"]=native_ids
    for name,dtype,initial,native,tolerance in (
        ("train32",torch.float32,read_weights("init32.blmd",0),read_weights(),1e-4),
        ("train64",torch.float64,read_weights64("init64.blmd",0),read_weights64(),1e-7)):
        assert all(torch.equal(a,b) for a,b in zip(initial,init(dtype))),name+" initial weights differ"
        independently_trained=train_exact(initial)
        with torch.no_grad():
            weight_error=max((a-b).abs().max().item() for a,b in zip(native,independently_trained))
            native_logits=forward(prompt,native);oracle_logits=forward(prompt,independently_trained)
            logit_error=(native_logits-oracle_logits).abs().max().item()
            native_gen=generated(native);oracle_gen=generated(independently_trained)
            native_ids=stored_ids("full" if name=="train32" else "train64")
            assert native_ids==native_gen
            validation=["blue fox jumps.","green dog runs."]
            heldout=["yellow cat sits.","yellow fox jumps."]
            result=dict(initial_identical=True,weight_max_abs_error=weight_error,prompt_logit_max_abs_error=logit_error,independent_ids_equal=native_gen==oracle_gen,native_validation=eval_loss(native,validation),oracle_validation=eval_loss(independently_trained,validation),native_heldout=eval_loss(native,heldout),oracle_heldout=eval_loss(independently_trained,heldout))
            report[name]=result
            assert weight_error<tolerance and logit_error<tolerance and native_gen==oracle_gen,(name,result)
    print(json.dumps(report,indent=2))
    sys.exit(0)
trials=range(1 if state=="cold" else 6)
def emit(i,setup,prefill,decode,training,repeats,digest):
    if state=="cold" or i>0:
        print(f"RESULT,{mode},{i},{str(state=='cold').lower()},{setup},{prefill},{decode},{training},{repeats},{digest}",flush=True)
def digest32(x):
    return hashlib.sha256(struct.pack("<"+"f"*x.numel(),*x.flatten().tolist())).hexdigest()
if mode.startswith("train"):
    dtype=torch.float32 if mode=="train32" else torch.float64
    for trial in trials:
        t=time.perf_counter_ns();w=init(dtype);opt=torch.optim.Adam(w,lr=.02,betas=(.9,.999),eps=1e-8,foreach=False,fused=False);a=time.perf_counter_ns()
        for step in range(8):
            opt.zero_grad(set_to_none=True);total=0;value=0.
            for offset in range(BATCH):
                seq,y=examples[(step*BATCH+offset)%len(train)];total+=len(y)
                value+=F.cross_entropy(forward(seq,w),torch.tensor(y,dtype=torch.long),reduction="sum")
            (value/total).backward();opt.step()
        b=time.perf_counter_ns()
        digest=hashlib.sha256(b"".join(struct.pack("<"+("f" if dtype==torch.float32 else "d")*p.numel(),*p.detach().flatten().tolist()) for p in w)).hexdigest()
        emit(trial,a-t,0,0,b-a,1,digest)
else:
    assert mode in ("full","kv","q8row","q4row","q4g8")
    t=time.perf_counter_ns();w=read_weights() if mode in ("full","kv") else read_packed(mode);print(f"LOAD,{mode},{time.perf_counter_ns()-t}",flush=True)
    with torch.no_grad():
        for trial in trials:
            setup=prefill=decode=0;digests=[]
            for _ in range(32):
                t=time.perf_counter_ns()
                if mode=="kv":
                    session=KV(w);a=time.perf_counter_ns();z=session.prefill(prompt)
                else:
                    seq=prompt[:];a=time.perf_counter_ns();z=forward(seq,w)
                b=time.perf_counter_ns();setup+=a-t;prefill+=b-a;results=[z]
                for id in suffix:
                    if mode=="kv":
                        x=time.perf_counter_ns();q=session.decode(id)
                    else:
                        seq.append(id);x=time.perf_counter_ns();q=forward(seq,w)[-1:]
                    y=time.perf_counter_ns();decode+=y-x;results.append(q)
                digests.append(digest32(torch.cat(results,0)))
            assert len(set(digests))==1
            emit(trial,setup,prefill,decode,0,32,digests[0])



