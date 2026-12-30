# Independent one-thread FP64 eager optimized full/KV inference on exact saved weights.
import os,sys,time,ctypes,atexit,struct,hashlib
from ctypes import wintypes
from pathlib import Path
outer_args=sys.argv[:];sys.argv=[sys.argv[0],"32"]
source=Path(__file__).with_name("pytorch-scale.py").read_text(encoding="utf-8-sig")
exec(source.split('initial=load(',1)[0],globals());sys.argv=outer_args
mode,phase=sys.argv[1:3];assert mode in ("full","kv","verify") and phase in ("cold","warm")
class PMC(ctypes.Structure):
    _fields_=[("cb",wintypes.DWORD),("faults",wintypes.DWORD)]+[(n,ctypes.c_size_t) for n in ("peak","current","qpp","pp","qnp","np","page","peakpage")]
@atexit.register
def memory():
    kernel=ctypes.WinDLL("kernel32");ps=ctypes.WinDLL("psapi");kernel.GetCurrentProcess.restype=wintypes.HANDLE
    ps.GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(PMC),wintypes.DWORD];ps.GetProcessMemoryInfo.restype=wintypes.BOOL
    info=PMC();info.cb=ctypes.sizeof(info)
    if ps.GetProcessMemoryInfo(kernel.GetCurrentProcess(),ctypes.byref(info),info.cb):print(f"MEMORY,{os.getpid()},{info.peak},{info.current}",flush=True)
class KV:
    def __init__(self,w):
        self.w=w;self.length=0
        self.keys=[torch.zeros((1,HEADS,CTX,D//HEADS),dtype=torch.float64) for _ in range(L)]
        self.vals=[torch.zeros_like(k) for k in self.keys]
    def run(self,seq,first):
        n=len(seq);begin=self.length;end=begin+n
        assert n>0 and end<=CTX and (first==(begin==0)) and (first or n==1)
        h=self.w[0][index(tuple(seq))]+positions(end)[begin:end]
        for l in range(L):
            i=1+6*l;x=rms(h);q,k,v=x@self.w[i],x@self.w[i+1],x@self.w[i+2]
            q=q.reshape(n,HEADS,D//HEADS).transpose(0,1).unsqueeze(0)
            k=k.reshape(n,HEADS,D//HEADS).transpose(0,1).unsqueeze(0)
            v=v.reshape(n,HEADS,D//HEADS).transpose(0,1).unsqueeze(0)
            self.keys[l][:,:,begin:end,:].copy_(k);self.vals[l][:,:,begin:end,:].copy_(v)
            z=F.scaled_dot_product_attention(q,self.keys[l][:,:,:end,:],self.vals[l][:,:,:end,:],is_causal=first,dropout_p=0.0)
            h1=h+z.squeeze(0).transpose(0,1).reshape(n,D)@self.w[i+3];h=h1+torch.relu(rms(h1)@self.w[i+4])@self.w[i+5]
        self.length=end
        return rms(h)@self.w[-1]
start=time.perf_counter_ns();w=load("train-fp64.blmd",32);print(f"LOAD,{time.perf_counter_ns()-start}",flush=True)
with torch.no_grad():
 for label,prompt,steps in (("short","Sabah",12),("long","The quiet morning light falls across the river.",8)):
    prefix=encode(prompt,False);raw=Path(f"{label}-ids.bin").read_bytes();expect=list(struct.unpack("<"+"Q"*(len(raw)//8),raw));assert len(expect)==len(prefix)+steps
    if mode=='verify':
        reference=torch.frombuffer(bytearray(Path(f'{label}-logits.bin').read_bytes()),dtype=torch.float64).reshape(-1,V)
        for alg in ('full','kv'):
            seq=prefix[:];session=KV(w);z=session.run(seq,True) if alg=='kv' else forward(seq,w);rows=[z]
            for _ in range(steps):
                token=int(z[-1].argmax());seq.append(token);z=session.run([token],False) if alg=='kv' else forward(seq,w)[-1:];rows.append(z)
            allz=torch.cat(rows);err=(allz-reference).abs().max().item();assert seq==expect and err<1e-9 and torch.equal(allz.argmax(-1),reference.argmax(-1));print(f'VERIFY,{alg},{label},{allz.numel()},{err}',flush=True)
        continue
    for i in range(1 if phase=="cold" else 6):
        t=time.perf_counter_ns();seq=prefix[:];session=KV(w) if mode=='kv' else None
        p0=time.perf_counter_ns();z=session.run(seq,True) if mode=='kv' else forward(seq,w);p1=time.perf_counter_ns();token=int(z[-1].argmax());seq.append(token);a=time.perf_counter_ns()
        for j in range(1,steps):
            z=session.run([token],False) if mode=='kv' else forward(seq,w);token=int(z[-1].argmax());seq.append(token)
        b=time.perf_counter_ns();assert seq==expect
        if phase=='cold' or i>0:print(f"ONLINE,torch-{mode},{label},{i},{str(phase=='cold').lower()},{a-t},{b-a},{steps-1},{len(seq)},{p1-p0}",flush=True)


