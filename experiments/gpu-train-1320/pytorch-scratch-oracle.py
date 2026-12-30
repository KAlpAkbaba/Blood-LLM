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
# Compare actual GPU-trained tensors, not a retraining approximation.
assert mode in ("scratch8","scratch32","resume32","benchgpu")
steps=8 if mode=="scratch8" else (24 if mode=="resume32" else 32)
start_step=8 if mode=="resume32" else 0
start_path="scratch8-gpu-trained.blmd" if start_step else "init32.blmd"
def read_state(path,step):
    data=Path(path).read_bytes()
    assert len(data)==16055 and data[:8]==b"BLDV04F\0"
    fields=struct.unpack_from("<14Q",data,8)
    assert fields[:7]==(4,32,V,D,H,HEADS,BATCH) and fields[9:11]==(step,step*2)
    assert crc32c(data[:-8])==struct.unpack_from("<Q",data,len(data)-8)[0]
    assert data[120:120+len(symbols)]==bytes(symbols)
    pos=120+len(symbols); out=[]; mom=[]; var=[]; bias=[]
    for rows,cols in shapes:
        count=rows*cols
        triples=struct.unpack_from("<"+"f"*(3*count),data,pos)
        out.append(torch.tensor(triples[0::3],dtype=torch.float32).reshape(rows,cols))
        mom.append(torch.tensor(triples[1::3],dtype=torch.float32).reshape(rows,cols))
        var.append(torch.tensor(triples[2::3],dtype=torch.float32).reshape(rows,cols))
        pos+=12*count
        bias.append(torch.tensor(struct.unpack_from("<2f",data,pos),dtype=torch.float32))
        pos+=8
    assert pos==len(data)-8
    return out,mom,var,bias
initial,m0,v0,b0=read_state(start_path,start_step)
if not start_step:
    assert all(torch.equal(a,b.detach()) for a,b in zip(initial,init(torch.float32)))
    assert all(torch.count_nonzero(x).item()==0 for x in m0+v0) and all(torch.equal(x,torch.ones(2)) for x in b0)
p=[torch.nn.Parameter(x.clone()) for x in initial]
opt=torch.optim.Adam(p,lr=.02,betas=(.9,.999),eps=1e-8,foreach=False,fused=False)
for i,x in enumerate(p):
    opt.state[x]["step"]=torch.tensor(float(start_step))
    opt.state[x]["exp_avg"]=m0[i].clone()
    opt.state[x]["exp_avg_sq"]=v0[i].clone()
losses=[]
for s in range(steps):
    opt.zero_grad(set_to_none=True)
    batch=[examples[(start_step*2+2*s+j)%len(examples)] for j in range(2)]
    total=sum(len(y) for x,y in batch)
    loss=sum(F.cross_entropy(forward(x,p),torch.tensor(y,dtype=torch.long),reduction="sum") for x,y in batch)/total
    loss.backward()
    grads=torch.cat([x.grad.detach().flatten() for x in p])
    losses.append(loss.detach().item())
    opt.step()
w_after=torch.cat([x.detach().flatten() for x in p])
m_after=torch.cat([opt.state[x]["exp_avg"].flatten() for x in p])
v_after=torch.cat([opt.state[x]["exp_avg_sq"].flatten() for x in p])
def fread(label,n=1320):
    data=Path(mode+"-"+label+".bin").read_bytes()
    assert len(data)==n*4
    return torch.tensor(struct.unpack("<"+"f"*n,data),dtype=torch.float32)
gpu_g=fread("grads"); gpu_w=fread("weights"); gpu_m=fread("m"); gpu_v=fread("v")
gpu_losses=fread("losses",steps)
bias=fread("bias",2)
bp=b0[0].clone()
for _ in range(steps):bp*=torch.tensor([.9,.999],dtype=torch.float32)
cw,cm,cv,cb=read_state(mode+"-gpu-trained.blmd",start_step+steps)
assert torch.equal(torch.cat([x.flatten() for x in cw]),gpu_w)
assert torch.equal(torch.cat([x.flatten() for x in cm]),gpu_m)
assert torch.equal(torch.cat([x.flatten() for x in cv]),gpu_v)
assert all(torch.equal(x,bias) for x in cb)
def delta(x,y):
    assert torch.all(torch.isfinite(x)) and torch.all(torch.isfinite(y))
    return (x-y).abs().max().item()
with torch.no_grad():
    native_ids=list(struct.unpack("<"+"Q"*(Path(mode+"-gpu-ids.bin").stat().st_size//8),Path(mode+"-gpu-ids.bin").read_bytes()))
    checkpoint_ids=generated(cw); independent_ids=generated(p)
report=dict(mode=mode,steps=steps,checkpoint_start_sha256=hashlib.sha256(Path(start_path).read_bytes()).hexdigest(),gradient_values=1320,parameter_values=1320,moment_values_each=1320,gradient_max_abs=delta(gpu_g,grads),weight_max_abs=delta(gpu_w,w_after),m_max_abs=delta(gpu_m,m_after),v_max_abs=delta(gpu_v,v_after),bias_max_abs=delta(bias,bp),gpu_losses=gpu_losses.tolist(),oracle_losses=losses,loss_max_abs=delta(gpu_losses,torch.tensor(losses)),gpu_greedy=native_ids,checkpoint_greedy=checkpoint_ids,oracle_greedy=independent_ids,checkpoint_roundtrip_values_exact=True,initial_step=start_step,final_step=start_step+steps,initial_optimizer_zero=(start_step==0))
print(json.dumps(report,indent=2),flush=True)
# Fixed tolerance for FP32 including approximate GPU softmax and independent Adam arithmetic.
assert all(report[k]<(2e-5 if steps==8 else 1e-4) for k in ("gradient_max_abs","weight_max_abs","m_max_abs","v_max_abs","loss_max_abs")),report
assert report["bias_max_abs"]<1e-7 and native_ids==checkpoint_ids==independent_ids,report

with torch.no_grad():
    print(json.dumps(dict(initial_validation=eval_loss(initial,["blue fox jumps.","green dog runs."]),initial_heldout=eval_loss(initial,["yellow cat sits.","yellow fox jumps."]),trained_validation=eval_loss(cw,["blue fox jumps.","green dog runs."]),trained_heldout=eval_loss(cw,["yellow cat sits.","yellow fox jumps."])),indent=2))
