import sys,time,hashlib,struct
from pathlib import Path
saved_args=sys.argv[:];sys.argv=[sys.argv[0],"32"]
source=Path(__file__).with_name("pytorch-scale.py").read_text(encoding="utf-8-sig")
exec(source.split('initial=load("init-fp64.blmd"',1)[0],globals());sys.argv=saved_args
mode,phase=sys.argv[1:3];assert mode in ('train','infer','verify') and phase in ('cold','warm')
trials=range(1 if phase=='cold' else 6)
if mode=='train':
    initial=load('init-fp64.blmd',0);native=load('train-fp64.blmd',32)
    assert all(torch.equal(a,b) for a,b in zip(initial,init()))
    for i in trials:
        t=time.perf_counter_ns();w=[torch.nn.Parameter(p.clone()) for p in initial];opt=torch.optim.Adam(w,lr=.005,betas=(.9,.999),eps=1e-8,foreach=True,fused=False);a=time.perf_counter_ns()
        for step in range(32):
            opt.zero_grad(set_to_none=True);total=0;value=0.
            for off in range(BATCH):
                x,y=example(TRAIN[(step*BATCH+off)%len(TRAIN)]);total+=len(y);value+=F.cross_entropy(forward(x,w),torch.tensor(y,dtype=torch.long),reduction='sum')
            (value/total).backward();opt.step()
        b=time.perf_counter_ns();err=max((p-q).abs().max().item() for p,q in zip(w,native));assert err<1e-6
        digest=hashlib.sha256(b''.join(p.detach().contiguous().numpy().tobytes() for p in w)).hexdigest()
        if phase=='cold' or i>0:print(f'RESULT,train,all,{i},{str(phase=="cold").lower()},{a-t},0,0,{b-a},32,{digest}',flush=True)
    sys.exit(0)
w=load('train-fp64.blmd',32)
with torch.no_grad():
 for label,prompt,steps,reps in (('short','Sabah',12,4),('long','The quiet morning light falls across the river.',8,2)):
    pre=encode(prompt,False);seq=pre[:];z=forward(seq,w);rows=[z]
    for _ in range(steps):seq.append(int(z[-1].argmax()));z=forward(seq,w)[-1:];rows.append(z)
    raw=Path(f'{label}-ids.bin').read_bytes();native_ids=list(struct.unpack('<'+'Q'*(len(raw)//8),raw));actual=torch.cat(rows,0);expected=torch.frombuffer(bytearray(Path(f'{label}-logits.bin').read_bytes()),dtype=torch.float64).reshape(-1,V)
    err=(actual-expected).abs().max().item();assert err<1e-9 and seq==native_ids and torch.equal(actual.argmax(-1),expected.argmax(-1));print(f'VERIFY,{label},{actual.numel()},{err},exact-ids',flush=True)
    if mode=='verify':continue
    for i in trials:
        prep=pre_ns=dec=0;digest=0
        for _ in range(reps):
            t=time.perf_counter_ns();seq=pre[:];a=time.perf_counter_ns();z=forward(seq,w);b=time.perf_counter_ns();prep+=a-t;pre_ns+=b-a;rows=[z]
            for tok in native_ids[len(pre):]:
                seq.append(tok);t=time.perf_counter_ns();z=forward(seq,w)[-1:];e=time.perf_counter_ns();dec+=e-t;rows.append(z)
            z=torch.cat(rows);assert (z-expected).abs().max().item()<1e-9 and torch.equal(z.argmax(-1),expected.argmax(-1));digest+=z.numel()
        if phase=='cold' or i>0:print(f'RESULT,infer,{label},{i},{str(phase=="cold").lower()},{prep},{pre_ns},{dec},0,{reps},{digest}',flush=True)
