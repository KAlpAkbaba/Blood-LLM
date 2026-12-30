# Independent CPU PyTorch oracle for frozen v09 18k stack. No external data.
import os,sys,math,struct,json
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"]="";os.environ["OMP_NUM_THREADS"]="1";os.environ["MKL_NUM_THREADS"]="1"
import torch
import torch.nn.functional as F
import ctypes,atexit
from ctypes import wintypes
class PMC(ctypes.Structure):
    _fields_=[("cb",wintypes.DWORD),("faults",wintypes.DWORD)]+[(n,ctypes.c_size_t) for n in ("peak","current","qpp","pp","qnp","np","page","peakpage")]
@atexit.register
def memory():
    kernel=ctypes.WinDLL("kernel32");ps=ctypes.WinDLL("psapi");kernel.GetCurrentProcess.restype=wintypes.HANDLE
    ps.GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(PMC),wintypes.DWORD];ps.GetProcessMemoryInfo.restype=wintypes.BOOL
    info=PMC();info.cb=ctypes.sizeof(info)
    if ps.GetProcessMemoryInfo(kernel.GetCurrentProcess(),ctypes.byref(info),info.cb):print(f"MEMORY,{os.getpid()},{info.peak},{info.current}",flush=True)
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
STEPS=int(sys.argv[1]);assert STEPS==1
SETS=json.loads(Path(__file__).with_name("corpus.json").read_text(encoding="utf-8-sig"))
TRAIN=SETS["train"]
all_docs=sum(SETS.values(),[])
assert len(TRAIN)==64 and len(all_docs)==len(set(all_docs))==96 and all(len(doc.encode("utf-8"))+1<=64 for doc in all_docs)
symbol=list(range(256));lookup={b:b+3 for b in symbol}
V,D,H,L,HEADS,BATCH,CTX=259,640,1280,3,8,2,64
shapes=[(V,D)]+[(D,D),(D,D),(D,D),(D,D),(D,H),(H,D)]*L+[(D,V)]
N=sum(r*c for r,c in shapes);assert N==10161920
def encode(doc,eos=True):return [0]+[lookup.get(b,2) for b in doc.encode()]+([1] if eos else [])
def example(doc):
    ids=encode(doc);return ids[:-1],ids[1:]
def init():
    weights=[]
    for l,(r,c) in enumerate(shapes):
        i=torch.arange(r*c,dtype=torch.int64)
        base=(((i*37+l*53+(i//7)*17)%101).double()-50.)*.004
        if l==0:base=base+((i//c)%c==i%c).double()*.3
        weights.append(base.to(torch.float32).to(torch.float64).reshape(r,c))
    return weights
def rms(x):return x/torch.sqrt(torch.mean(x*x,dim=-1,keepdim=True)+1e-5)
from functools import lru_cache
@lru_cache(maxsize=64)
def positions(n):return .002*torch.arange(1,n+1,dtype=torch.float64).reshape(n,1)*torch.arange(1,D+1,dtype=torch.float64).reshape(1,D)
@lru_cache(maxsize=512)
def index(seq):return torch.tensor(seq,dtype=torch.long)
def forward(seq,w):
    n=len(seq);assert 1<=n<=CTX
    h=w[0][index(tuple(seq))]+positions(n)
    for l in range(L):
        i=1+6*l;x=rms(h);q,k,v=x@w[i],x@w[i+1],x@w[i+2]
        q=q.reshape(n,HEADS,D//HEADS).transpose(0,1).unsqueeze(0)
        k=k.reshape(n,HEADS,D//HEADS).transpose(0,1).unsqueeze(0)
        v=v.reshape(n,HEADS,D//HEADS).transpose(0,1).unsqueeze(0)
        z=F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0.0)
        h1=h+z.squeeze(0).transpose(0,1).reshape(n,D)@w[i+3];h=h1+torch.relu(rms(h1)@w[i+4])@w[i+5]
    return rms(h)@w[-1]
def crc32c(data):
    table=[]
    for i in range(256):
        x=i
        for _ in range(8):x=(x>>1)^(0x82f63b78 if x&1 else 0)
        table.append(x)
    c=0xffffffff
    for x in data:c=(c>>8)^table[(c^x)&255]
    return c^0xffffffff
def load(name,step):
    raw=Path(name).read_bytes()
    assert len(raw)==243886792 and raw[:8]==b"BLDV12D\0"
    assert crc32c(memoryview(raw)[:-8])==struct.unpack_from("<Q",raw,len(raw)-8)[0]
    hdr=struct.unpack_from("<15Q",raw,8)
    assert hdr[:8]==(12,64,V,D,H,L,HEADS,BATCH) and hdr[9:11]==(step,step*BATCH) and hdr[-3:]==(256,N,64)
    assert raw[128:384]==bytes(range(256))
    offset=384;out=[]
    for r,c in shapes:
        triples=torch.frombuffer(bytearray(raw[offset:offset+24*r*c]),dtype=torch.float64).reshape(-1,3)
        out.append(triples[:,0].clone().reshape(r,c));offset+=24*r*c+16
    assert offset==len(raw)-8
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
initial=load("init-fp64.blmd",0);native=load("train-fp64.blmd",STEPS)
if STEPS==32:assert Path("train-fp64.blmd").read_bytes()==Path("resume-fp64.blmd").read_bytes()
assert all(torch.equal(a,b) for a,b in zip(initial,init()))
w=[torch.nn.Parameter(p.clone()) for p in initial]
opt=torch.optim.Adam(w,lr=.005,betas=(.9,.999),eps=1e-8,foreach=True,fused=False)
gradfile=Path("initial-grad-fp64.bin").read_bytes();assert len(gradfile)==16+8*N
targets,loss_native=struct.unpack_from("<Qd",gradfile);native_grad=torch.frombuffer(bytearray(gradfile[16:]),dtype=torch.float64)
grad_report={}
import time
train_start=time.perf_counter_ns()
for step in range(STEPS):
    opt.zero_grad(set_to_none=True);total=0;value=0.
    for off in range(BATCH):
        seq,y=example(TRAIN[(step*BATCH+off)%len(TRAIN)])
        total+=len(y);value+=F.cross_entropy(forward(seq,w),torch.tensor(y,dtype=torch.long),reduction="sum")
    loss=value/total;loss.backward()
    if step==0:
        assert targets==total
        g=torch.cat([p.grad.detach().flatten() for p in w]);delta=(g-native_grad).abs()
        grad_report=dict(targets=total,loss_native=loss_native,loss_oracle=loss.item(),max_abs_error=delta.max().item(),mean_abs_error=delta.mean().item(),all_count=g.numel())
        assert delta.max().item()<1e-9 and abs(loss.item()-loss_native)<1e-9,grad_report
    opt.step()
print("TORCH_TRAIN_TIME_NS",time.perf_counter_ns()-train_start,flush=True)
with torch.no_grad():
    ids=encode("Sabah",False)
    source=Path("prompt-logits-fp64.bin").read_bytes()
    actual=torch.tensor(struct.unpack("<"+"d"*(len(ids)*V),source),dtype=torch.float64).reshape(len(ids),V)
    same=forward(ids,native);exact_weight_max=(same-actual).abs().max().item()
    assert exact_weight_max<1e-9
    native_ids=list(struct.unpack("<"+"Q"*(Path("generated-ids.bin").stat().st_size//8),Path("generated-ids.bin").read_bytes()))
    assert native_ids==greedy(native)
    enfile=Path("generated-en-ids.bin").read_bytes()
    en_ids=list(struct.unpack("<"+"Q"*(len(enfile)//8),enfile))
    assert en_ids==greedy(native,"The morning")
    def decode_bytes(ids):return bytes(63 if id==2 else id-3 for id in ids if id>=2)
    tr_bytes=decode_bytes(native_ids);en_bytes=decode_bytes(en_ids)
    assert tr_bytes==Path("generated-tr-bytes.bin").read_bytes() and en_bytes==Path("generated-en-bytes.bin").read_bytes()
    def describe(data):
        try:txt=data.decode("utf-8");valid=True
        except UnicodeDecodeError:txt=data.decode("utf-8",errors="replace");valid=False
        return dict(utf8_valid=valid,byte_hex=data.hex(),decoded=txt)
    result=dict(steps=STEPS,initial_identical=True,parameters=N,matrices=len(native),initial_gradient=grad_report,exact_native_weight_prompt_max_abs_error=exact_weight_max,trained_max_weight_delta=max((a-b).abs().max().item() for a,b in zip(native,w)),trained_max_prompt_delta=(same-forward(ids,w)).abs().max().item(),native_generated_ids=native_ids,oracle_generated_ids=greedy(w))
    result.update(native_en_ids=en_ids,oracle_en_ids=greedy(w,"The morning"),native_tr_bytes=describe(tr_bytes),native_en_bytes=describe(en_bytes))
    if STEPS==32:result.update(native_metrics=metrics(native),oracle_metrics=metrics(w),initial_metrics=metrics(initial))
    print(json.dumps(result,indent=2),flush=True)
    # A-Z native and independent optimizer implementations can round differently; strict identical-weight gate above.
    assert result["trained_max_weight_delta"]<1e-6 and result["trained_max_prompt_delta"]<1e-5 and native_ids==greedy(w) and en_ids==greedy(w,"The morning"),result
    if STEPS==32:
        for name in SETS:
            p=result["native_metrics"][name];q=result["oracle_metrics"][name]
            assert abs(p["loss"]-q["loss"])<1e-6 and p["correct"]==q["correct"],(name,p,q)



