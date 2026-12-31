# Optimized independent PyTorch FP64 inference of the original Blood checkpoint. No alternate format.
import os,sys,time,struct,mmap,ctypes,json,math
from pathlib import Path
from ctypes import wintypes
os.environ['CUDA_VISIBLE_DEVICES']='0';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import numpy as np
import torch
import torch.nn.functional as F
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
V,D,H,L,HEADS,N=259,640,1280,3,8,10161920
shapes=[(V,D)]+[(D,D),(D,D),(D,D),(D,D),(D,H),(H,D)]*L+[(D,V)]
HEADER=(12,64,V,D,H,L,HEADS,2,4572414629676717179,32,64,1797744595,256,N,64)
class PMC(ctypes.Structure):_fields_=[('cb',wintypes.DWORD),('faults',wintypes.DWORD)]+[(x,ctypes.c_size_t) for x in ('peak_ws','ws','peak_pp','pp','peak_np','np','page','peak_page','private_usage')]
class IOC(ctypes.Structure):_fields_=[(x,ctypes.c_uint64) for x in ('reads','writes','other','read_bytes','write_bytes','other_bytes')]
k=ctypes.WinDLL('kernel32');k.GetCurrentProcess.restype=wintypes.HANDLE;ps=ctypes.WinDLL('psapi');ps.GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(PMC),wintypes.DWORD];ps.GetProcessMemoryInfo.restype=wintypes.BOOL;k.GetProcessIoCounters.argtypes=[wintypes.HANDLE,ctypes.POINTER(IOC)];k.GetProcessIoCounters.restype=wintypes.BOOL
helper=ctypes.CDLL(str(Path(__file__).with_name('crc32c_helper.dll')));helper.crc32c_available.restype=ctypes.c_int;assert helper.crc32c_available()==1;helper.crc32c_file_bytes.argtypes=[ctypes.c_void_p,ctypes.c_size_t];helper.crc32c_file_bytes.restype=ctypes.c_uint32
known=ctypes.create_string_buffer(b'123456789');assert helper.crc32c_file_bytes(known,9)==0xe3069283

def snapshot(tag):
    m=PMC();m.cb=ctypes.sizeof(m);h=k.GetCurrentProcess();assert ps.GetProcessMemoryInfo(h,ctypes.byref(m),m.cb);i=IOC();assert k.GetProcessIoCounters(h,ctypes.byref(i));print(f'MEMORY,{tag},ws={m.ws},peak_ws={m.peak_ws},private_commit={m.private_usage},peak_commit={m.peak_page},read_bytes={i.read_bytes},read_ops={i.reads},write_bytes={i.write_bytes}',flush=True)
def gpu_snapshot(tag):
    free,total=torch.cuda.mem_get_info();print(f'VRAM,{tag},device_free_bytes={free},device_total_bytes={total},allocated={torch.cuda.memory_allocated()},reserved={torch.cuda.memory_reserved()},peak_allocated={torch.cuda.max_memory_allocated()},peak_reserved={torch.cuda.max_memory_reserved()}',flush=True)
def load(path,device):
    # True original-file read; mmap ACCESS_COPY is private copy-on-write, never writes source file.
    assert path.stat().st_size==243886792,'checkpoint length'
    weights=[]
    with path.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_COPY) as mm:
        assert mm[:8]==b'BLDV12D\0','checkpoint magic';assert struct.unpack_from('<15Q',mm,8)==HEADER,'checkpoint metadata';assert mm[128:384]==bytes(range(256)),'tokenizer metadata'
        addr=ctypes.addressof(ctypes.c_ubyte.from_buffer(mm));assert helper.crc32c_file_bytes(addr,len(mm)-8)==struct.unpack_from('<Q',mm,len(mm)-8)[0],'checkpoint checksum'
        offset=384
        for r,c in shapes:
            n=r*c;a=np.ndarray((n,3),dtype='<f8',buffer=mm,offset=offset);assert np.isfinite(a).all() and (a[:,2]>=0).all(),'invalid tensor value';offset+=24*n
            b1,b2=struct.unpack_from('<2d',mm,offset);offset+=16;assert math.isfinite(b1) and math.isfinite(b2) and 0<=b1<=1 and 0<=b2<=1,'invalid optimizer powers'
            host=np.ascontiguousarray(a[:,0]).reshape(r,c);weights.append(torch.from_numpy(host).to(device,non_blocking=False));del a,host
        assert offset==len(mm)-8,'checkpoint length'
    torch.cuda.synchronize();return weights

def rms(x):return x/torch.sqrt(torch.mean(x*x,dim=-1,keepdim=True)+1e-5)
def model(seq,w,last_only=False,cache=None):
    n=len(seq);dev=w[0].device;pos=.002*torch.arange(1,n+1,dtype=torch.float64,device=dev).reshape(n,1)*torch.arange(1,D+1,dtype=torch.float64,device=dev).reshape(1,D);h=w[0][torch.tensor(seq,dtype=torch.long,device=dev)]+pos;dim=D//HEADS
    for l in range(L):
        i=1+6*l;x=rms(h);q,k,v=x@w[i],x@w[i+1],x@w[i+2]
        if cache is not None:cache[l][0][:n].copy_(k);cache[l][1][:n].copy_(v)
        def heads(z):return z.reshape(n,HEADS,dim).transpose(0,1).unsqueeze(0)
        ctx=F.scaled_dot_product_attention(heads(q),heads(k),heads(v),is_causal=True,dropout_p=0.)[0].transpose(0,1).reshape(n,D)
        if l==L-1 and last_only:ctx=ctx[-1:];h=h[-1:]
        h1=h+ctx@w[i+3];h=h1+torch.relu(rms(h1)@w[i+4])@w[i+5]
    return rms(h)@w[-1]

def append(token,n,w,cache):
    assert 2<=n<=1024 and 0<=token<V
    dev=w[0].device;dim=D//HEADS;pos=.002*torch.tensor([[min(n,64)]],dtype=torch.float64,device=dev)*torch.arange(1,D+1,dtype=torch.float64,device=dev).reshape(1,D)
    h=w[0][torch.tensor([token],dtype=torch.long,device=dev)]+pos
    for l in range(L):
        i=1+6*l;x=rms(h);q,k,v=x@w[i],x@w[i+1],x@w[i+2]
        slot=(n-1)%64;count=min(n,64);start=(n-count)%64;cache[l][0][slot:slot+1].copy_(k);cache[l][1][slot:slot+1].copy_(v)
        def heads(z):return z.reshape(-1,HEADS,dim).transpose(0,1).unsqueeze(0)
        kk=cache[l][0][:count] if start==0 else torch.cat((cache[l][0][start:],cache[l][0][:start]),dim=0);vv=cache[l][1][:count] if start==0 else torch.cat((cache[l][1][start:],cache[l][1][:start]),dim=0)
        ctx=F.scaled_dot_product_attention(heads(q),heads(kk),heads(vv),is_causal=False,dropout_p=0.)[0].transpose(0,1).reshape(1,D)
        h1=h+ctx@w[i+3];h=h1+torch.relu(rms(h1)@w[i+4])@w[i+5]
    return rms(h)@w[-1]

def online(tag,w,cache):
    steps=int(sys.argv[1]);assert steps in (8,128,512);text=b"Sabah" if steps==8 else b"The quiet morning light falls across the river."
    seq=[0]+[b+3 for b in text];prompt_len=len(seq);trace=[];ttft=0;later=0;generated=0;timings=[]
    with torch.inference_mode():
        for i in range(steps):
            t=time.perf_counter_ns();z=(append(seq[-1],len(seq),w,cache) if 0<i else model(seq,w,last_only=False,cache=cache)).cpu();best=int(z[-1].numpy().argmax());seq.append(best);elapsed=time.perf_counter_ns()-t;generated+=1;timings.append(elapsed)
            if i==0:ttft=elapsed;snapshot(f'{tag}-first')
            else:later+=elapsed
            trace.append(z.numpy().reshape(-1) if i==0 else z[-1].numpy().copy())
    Path(f"{tag}-steps.json").write_text(json.dumps(timings));arr=np.concatenate(trace);Path(f'{tag}-logits.bin').write_bytes(arr.astype('<f8',copy=False).tobytes());Path(f'{tag}-ids.bin').write_bytes(struct.pack('<'+'Q'*len(seq),*seq));print(f'ONLINE,{tag},generated={generated},ttft_ticks={ttft//100},decode_ticks={later//100},decode_tokens={generated-1},downloaded_bytes={(prompt_len+generated-1)*V*8}',flush=True);snapshot(f'{tag}-done');gpu_snapshot(f'{tag}-done');return arr,seq


def online_timeline(w,trial,expect):
    seq=[0]+[b+3 for b in b'The quiet morning light falls across the river.'];marks=[]
    with torch.inference_mode():
        begin=time.perf_counter_ns()
        for i in range(8):
            z=model(seq,w).cpu();best=int(z[-1].numpy().argmax());seq.append(best);marks.append(time.perf_counter_ns()-begin)
            if best==1:break
    assert struct.pack('<'+'Q'*len(seq),*seq)==expect and len(marks)==8
    print('TIMELINE,warm,'+str(trial)+','+','.join(str(marks[i]//100) for i in (0,1,3,7)),flush=True)
def main():
    start0=time.perf_counter_ns();snapshot('baseline');torch.cuda.init();dev=torch.device('cuda:0');gpu_snapshot('context')
    # Initialize FP64 library kernels before starting loader clock, analogous to native PTX JIT; setup is included in readiness.
    with torch.inference_mode():
        a=torch.ones((4,4),dtype=torch.float64,device=dev);z=a@a;v=a.reshape(1,1,4,4);s=F.scaled_dot_product_attention(v,v,v,is_causal=True);torch.cuda.synchronize();del a,z,v,s
    torch.cuda.reset_peak_memory_stats();load0=time.perf_counter_ns();snapshot('load-begin');w=load(Path('model.blmd'),dev);load1=time.perf_counter_ns();cache=[(torch.empty((64,D),dtype=torch.float64,device=dev),torch.empty((64,D),dtype=torch.float64,device=dev)) for _ in range(L)];torch.cuda.synchronize();ready=time.perf_counter_ns()
    print(f'READY,pytorch,QPC_hz=10000000,init_ticks={(load0-start0)//100},load_ticks={(load1-load0)//100},ready_ticks={(ready-start0)//100},weights_uploaded={sum(x.numel()*x.element_size() for x in w)}',flush=True);snapshot('ready');gpu_snapshot('ready')
    first,ids=online('first',w,cache);warm,ids2=online('warm',w,cache);assert np.array_equal(first,warm) and ids==ids2,'nondeterministic inference'
    print(f'WINDOW_STRESS,context=64,prompt={6 if int(sys.argv[1])==8 else 48},generated={sys.argv[1]},eos=continue',flush=True)
if __name__=='__main__':main()
