import sys,struct,json,time,hashlib
from pathlib import Path
sys.argv=[sys.argv[0],'1'];exec(Path('pytorch-scale.py').read_text().split('def load(',1)[0],globals())
import numpy as np
from hashlib import sha256

def loadw(path,step,expected):
    with open(path,'rb') as f:
        h=hashlib.sha256()
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
        assert h.hexdigest()==expected;f.seek(0);raw=f.read(384)
    assert raw[:8]==b'BLDV12D\0';hdr=struct.unpack_from('<15Q',raw,8);assert hdr[:8]==(12,64,V,D,H,L,HEADS,BATCH) and hdr[9:11]==(step,step*BATCH) and hdr[-3:]==(256,N,64);assert raw[128:]==bytes(range(256))
    out=[];off=384
    for r,c in shapes:
        a=np.memmap(path,mode='r',dtype='<f8',offset=off,shape=(r*c,3));out.append(torch.from_numpy(np.array(a[:,0],copy=True)).reshape(r,c));off+=24*r*c+16
    assert off==Path(path).stat().st_size-8
    return out
initial=loadw('init-fp64.blmd',0,'2e24894ebd8e265d2658649fa7e89eb96735b4f537d077922aee356813bff05c');assert all(torch.equal(a,b) for a,b in zip(initial,init()))
expected_gpu_sha=os.getenv('BLOOD_QUALITY_CHECKPOINT_SHA256','d1add40fc6fac8a48a0b2831a395d347f3f04f3d449fc0d8e061ae13bde366b5').lower();assert len(expected_gpu_sha)==64;gpu=loadw('train-fp64.blmd',32,expected_gpu_sha);w=[torch.nn.Parameter(a.clone()) for a in initial]
opt=torch.optim.Adam(w,lr=.005,betas=(.9,.999),eps=1e-8,foreach=True,fused=False);t0=time.perf_counter_ns()
for step in range(32):
    opt.zero_grad(set_to_none=True);bs=[example(TRAIN[(step*BATCH+j)%len(TRAIN)]) for j in range(BATCH)];total=sum(len(y) for x,y in bs);loss=sum(F.cross_entropy(forward(x,w),torch.tensor(y),reduction='sum') for x,y in bs)/total;loss.backward();opt.step()
train_ms=(time.perf_counter_ns()-t0)/1e6
weight_max=max(float((a-b).abs().max()) for a,b in zip(gpu,w));assert weight_max<1e-7
report={};maxlogit=0.
with torch.no_grad():
    for name,docs in SETS.items():
        if name=='train':continue
        loss=[0.,0.,0.];correct=[0,0,0];total=0;agree=0
        for doc in docs:
            seq,y=example(doc);target=torch.tensor(y);z=[forward(seq,a) for a in (initial,gpu,w)];total+=len(y)
            for i,q in enumerate(z):loss[i]+=F.cross_entropy(q,target,reduction='sum').item();correct[i]+=(q.argmax(-1)==target).sum().item()
            maxlogit=max(maxlogit,(z[1]-z[2]).abs().max().item());agree+=(z[1].argmax(-1)==z[2].argmax(-1)).sum().item()
        report[name]={k:dict(ce=loss[i]/total,ppl=math.exp(loss[i]/total),correct=correct[i],total=total,accuracy=correct[i]/total) for i,k in enumerate(('initial','blood_gpu_checkpoint','torch_retrained'))};report[name]['argmax_agreement']=agree;assert agree==total and abs(loss[1]-loss[2])/total<1e-7
assert maxlogit<1e-7
print(json.dumps(dict(params=N,steps=32,dtype='FP64',doc_count=96,train=64,heldout=32,train_ms=train_ms,weight_max=weight_max,logit_max=maxlogit,metrics=report),indent=2),flush=True)

