# Exact full-state same FP64 independent 10M CPU optimized Torch trajectory (bounded steps).
import sys,struct,json,time,hashlib,mmap
from pathlib import Path
args=sys.argv[:];steps=int(args[1]);assert steps in (2,8,32);sys.argv=[sys.argv[0],'1'];source=Path('pytorch-scale.py').read_text();exec(source.split('def load(',1)[0],globals());sys.argv=args
import numpy as np
base=Path.cwd();gname=f'scratch{steps}';cname=f'cpu{steps}';gd=base/gname;cd=base/cname;gpu=gd/f'{gname}-gpu-trained.blmd';initial=gd/'gpu-init64.blmd';cpuinit=cd/'init64.blmd';cpufinal=cd/f'{cname}-trained.blmd'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
known='2e24894ebd8e265d2658649fa7e89eb96735b4f537d077922aee356813bff05c';assert sha(initial)==known
has_cpu=cpufinal.exists();assert has_cpu or steps==32
if has_cpu:assert sha(cpuinit)==known
with gpu.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as mm:
    view=memoryview(mm)[:-8];actual_crc=crc32c(view);view.release();assert actual_crc==struct.unpack_from('<Q',mm,len(mm)-8)[0]
# Actual physical continuation proof. Compare entire state and last gradients/loss suffix.
resume_equal=None
if steps in (2,32):
    rn=f'resume{steps}';rd=base/rn;rp=rd/f'{rn}-gpu-trained.blmd';assert sha(rp)==sha(gpu);assert sha(rd/f'{rn}-grads.bin')==sha(gd/f'{gname}-grads.bin');gl=np.fromfile(gd/f'{gname}-losses.bin',dtype='<f8');rl=np.fromfile(rd/f'{rn}-losses.bin',dtype='<f8');assert np.array_equal(gl[-len(rl):],rl);resume_equal=True

def header(path,step):
    assert path.stat().st_size==243886792
    with path.open('rb') as f:raw=f.read(384)
    assert raw[:8]==b'BLDV12D\0';hdr=struct.unpack_from('<15Q',raw,8);assert hdr[:8]==(12,64,V,D,H,L,HEADS,BATCH) and hdr[9:11]==(step,step*2) and hdr[-3:]==(256,N,64);assert raw[128:]==bytes(range(256));return hdr
for path,step in ((initial,0),(gpu,steps)):header(path,step)
if has_cpu:header(cpuinit,0);header(cpufinal,steps)
def matrices(path):
    offset=384
    for r,c in shapes:
        a=np.memmap(path,mode='r',dtype='<f8',offset=offset,shape=(r*c,3));offset+=24*r*c
        with path.open('rb') as f:f.seek(offset);power=struct.unpack('<2d',f.read(16));offset+=16
        yield a,power,r,c
    assert offset==path.stat().st_size-8

def maxerr(a,b):
    a=np.asarray(a);b=np.asarray(b);assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all();return float(np.max(np.abs(a-b)))
initial_w=[]
for (p,pow,r,c),expected in zip(matrices(initial),init()):
    assert pow==(1.,1.) and np.count_nonzero(p[:,1:])==0;w=torch.from_numpy(np.array(p[:,0],copy=True)).reshape(r,c);assert torch.equal(w,expected);initial_w.append(w)
w=[torch.nn.Parameter(x.clone()) for x in initial_w];del initial_w
opt=torch.optim.Adam(w,lr=.005,betas=(.9,.999),eps=1e-8,foreach=True,fused=False);losses=[];t0=time.perf_counter_ns()
for step in range(steps):
    opt.zero_grad(set_to_none=True);bs=[example(TRAIN[(step*2+j)%len(TRAIN)]) for j in range(2)];targets=sum(len(y) for x,y in bs);loss=sum(F.cross_entropy(forward(x,w),torch.tensor(y),reduction='sum') for x,y in bs)/targets;loss.backward();opt.step();losses.append(loss.item())
elapsed=(time.perf_counter_ns()-t0)/1e6
arrays={k:np.memmap(gd/f'{gname}-{k}.bin',mode='r',dtype='<f8',shape=(N,)) for k in ('weights','m','v','grads')};cpu_grad=np.memmap(cd/f'{cname}-grads.bin',mode='r',dtype='<f8',shape=(N,)) if has_cpu else None;gloss=np.fromfile(gd/f'{gname}-losses.bin',dtype='<f8');cpu_loss=np.fromfile(cd/f'{cname}-losses.bin',dtype='<f8') if has_cpu else None;bias=struct.unpack('<2d',(gd/f'{gname}-bias.bin').read_bytes());errs_cpu={k:0. for k in ('weight','gradient','m','v','bias')} if has_cpu else None;errs_torch={k:0. for k in ('weight','gradient','m','v','bias')};offset=0;gpu_weights=[];cpu_weights=[];cpu_iter=iter(matrices(cpufinal)) if has_cpu else None
for l,(a,ap,r,c) in enumerate(matrices(gpu)):
    n=r*c;assert ap==bias
    if has_cpu:b,bp,rr,cc=next(cpu_iter);assert (r,c)==(rr,cc)
    for j,(key,storage,reference) in enumerate(zip(('weight','m','v'),('weights','m','v'),(w[l].detach().numpy().reshape(-1),opt.state[w[l]]['exp_avg'].numpy().reshape(-1),opt.state[w[l]]['exp_avg_sq'].numpy().reshape(-1)))):
        assert np.array_equal(arrays[storage][offset:offset+n],a[:,j]);errs_torch[key]=max(errs_torch[key],maxerr(a[:,j],reference))
        if has_cpu:errs_cpu[key]=max(errs_cpu[key],maxerr(a[:,j],b[:,j]))
    errs_torch['gradient']=max(errs_torch['gradient'],maxerr(arrays['grads'][offset:offset+n],w[l].grad.numpy().reshape(-1)));errs_torch['bias']=max(errs_torch['bias'],max(abs(ap[i]-x) for i,x in enumerate((.9**steps,.999**steps))))
    if has_cpu:errs_cpu['gradient']=max(errs_cpu['gradient'],maxerr(arrays['grads'][offset:offset+n],cpu_grad[offset:offset+n]));errs_cpu['bias']=max(errs_cpu['bias'],max(abs(ap[i]-bp[i]) for i in range(2)));cpu_weights.append(torch.from_numpy(np.array(b[:,0],copy=True)).reshape(r,c))
    gpu_weights.append(torch.from_numpy(np.array(a[:,0],copy=True)).reshape(r,c));offset+=n
assert offset==N;errs_torch['loss']=maxerr(gloss,np.array(losses));
if has_cpu:errs_cpu['loss']=maxerr(gloss,cpu_loss)
ids=encode('Sabah',False);z=torch.tensor(struct.unpack('<'+'d'*1554,(gd/f'{gname}-prompt.bin').read_bytes()),dtype=torch.float64).reshape(6,V)
with torch.no_grad():
    errs_torch['prompt']=float((z-forward(ids,w)).abs().max());same_weight_prompt=float((z-forward(ids,gpu_weights)).abs().max())
    if has_cpu:cpu_z=torch.tensor(struct.unpack('<'+'d'*1554,(cd/f'{cname}-prompt.bin').read_bytes()),dtype=torch.float64).reshape(6,V);errs_cpu['prompt']=float((z-cpu_z).abs().max())
    def greedy8(model):
        seq=ids[:]
        for _ in range(8):
            j=forward(seq,model)[-1].argmax().item();seq.append(j)
            if j==1:break
        return seq
    def getids(path):
        b=path.read_bytes();return list(struct.unpack('<'+'Q'*(len(b)//8),b))
    actual=getids(gd/f'{gname}-gpu-ids.bin');greedy_equal=actual==greedy8(gpu_weights)==greedy8(w)
    if has_cpu:greedy_equal = greedy_equal and actual==getids(cd/f'{cname}-ids.bin')==greedy8(cpu_weights)
report=dict(params=N,steps=steps,dtype='FP64',native_cpu_available=has_cpu,initial_sha_exact=True,new_gpu_crc32c_verified=True,physical_checkpoint_sha256=sha(gpu),resume_exact=resume_equal,gpu_vs_native_cpu=errs_cpu,gpu_vs_independent_optimized_torch=errs_torch,same_weight_prompt_max=same_weight_prompt,greedy_equal=greedy_equal,greedy=actual,loss_first=float(gloss[0]),loss_last=float(gloss[-1]),torch_oneoff_model_ms=elapsed)
print(json.dumps(report,indent=2),flush=True);gate=1e-8 if steps==2 else 1e-7;assert all(x<gate for x in list(errs_torch.values())+(list(errs_cpu.values()) if has_cpu else [])+[same_weight_prompt]) and greedy_equal
