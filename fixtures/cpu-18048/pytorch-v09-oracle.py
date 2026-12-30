# Independent CPU PyTorch oracle for frozen v09 18k stack. No external data.
import os,sys,math,struct,json
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"]="";os.environ["OMP_NUM_THREADS"]="1";os.environ["MKL_NUM_THREADS"]="1"
import torch
import torch.nn.functional as F
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
STEPS=int(sys.argv[1]);assert STEPS in (1,16)
TRAIN=["amber bird carries reeds.","amber cat finds berries.","amber fox follows tracks.","amber hare crosses grass.",
"blue bird finds seeds.","blue cat follows tracks.","blue fox crosses grass.","blue hare carries reeds.",
"green bird follows tracks.","green cat crosses grass.","green fox carries reeds.","green hare finds berries.",
"red bird crosses grass.","red cat carries reeds.","red fox finds berries.","red hare follows tracks.",
"amber bird finds berries.","amber cat crosses grass.","amber fox carries reeds.","amber hare follows tracks.",
"blue bird follows trails.","blue cat carries reeds.","blue fox finds berries.","blue hare crosses paths.",
"green bird crosses paths.","green cat finds berries.","green fox follows trails.","green hare carries reeds.",
"red bird carries reeds.","red cat follows trails.","red fox crosses paths.","red hare finds berries."]
VAL=["amber bird crosses paths.","amber fox finds seeds.","blue cat finds seeds.","blue hare follows trails.",
"green bird carries reeds.","green fox crosses grass.","red cat crosses paths.","red hare carries reeds."]
TEST=["amber cat follows trails.","amber hare finds seeds.","blue bird crosses grass.","blue fox carries reeds.",
"green cat carries reeds.","green hare follows trails.","red bird finds seeds.","red fox follows tracks."]
CHALLENGE=["amber bird and blue fox.","red hare and green cat.","green bird finds red seeds.","blue fox crosses red grass.",
"amber cat carries red reeds.","green hare follows red paths.","red bird follows blue tracks.","blue hare finds green berries."]
SETS={"train":TRAIN,"val":VAL,"test":TEST,"challenge":CHALLENGE}
all_docs=sum(SETS.values(),[]);assert len(all_docs)==len(set(all_docs))==56 and all(len(d.encode())+1<=32 for d in all_docs)
symbol=sorted(set(b for d in TRAIN for b in d.encode()));lookup={b:i+3 for i,b in enumerate(symbol)}
V,D,H,L,HEADS,BATCH,CTX=len(symbol)+3,32,64,2,4,2,32
shapes=[(V,D)]+[(D,D),(D,D),(D,D),(D,D),(D,H),(H,D)]*L+[(D,V)]
N=sum(r*c for r,c in shapes);assert N==18048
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
    pos=.002*torch.arange(1,n+1,dtype=torch.float32).reshape(n,1)*torch.arange(1,D+1,dtype=torch.float32).reshape(1,D)
    h=w[0][torch.tensor(seq,dtype=torch.long)]+pos
    mask=torch.triu(torch.ones((n,n),dtype=torch.bool),diagonal=1)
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
    assert len(raw)==216879 and raw[:8]==b"BLDV09F\0"
    assert crc32c(raw[:-8])==struct.unpack_from("<Q",raw,len(raw)-8)[0]
    f=struct.unpack_from("<3Q",raw,8);assert f==(9,CTX,len(raw)-40)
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
def greedy(w):
    ids=encode("amber bird",False)
    for _ in range(8):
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
initial=load("init-v09.blmd",0);native=load("train-v09.blmd",STEPS)
if STEPS==16:assert Path("train-v09.blmd").read_bytes()==Path("resume-v09.blmd").read_bytes()
assert all(torch.equal(a,b) for a,b in zip(initial,init()))
w=[torch.nn.Parameter(p.clone()) for p in initial]
opt=torch.optim.Adam(w,lr=.02,betas=(.9,.999),eps=1e-8,foreach=False,fused=False)
gradfile=Path("initial-grad.bin").read_bytes();assert len(gradfile)==12+4*N
targets,loss_native=struct.unpack_from("<Qf",gradfile);native_grad=torch.tensor(struct.unpack_from("<"+"f"*N,gradfile,12))
grad_report={}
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
        assert delta.max().item()<2e-5 and abs(loss.item()-loss_native)<2e-5,grad_report
    opt.step()
with torch.no_grad():
    ids=encode("amber bird",False)
    source=Path("prompt-logits.bin").read_bytes()
    actual=torch.tensor(struct.unpack("<"+"f"*(len(ids)*V),source)).reshape(len(ids),V)
    same=forward(ids,native);exact_weight_max=(same-actual).abs().max().item()
    assert exact_weight_max<2e-5
    native_ids=list(struct.unpack("<"+"Q"*(Path("generated-ids.bin").stat().st_size//8),Path("generated-ids.bin").read_bytes()))
    assert native_ids==greedy(native)
    result=dict(steps=STEPS,initial_identical=True,parameters=N,matrices=len(native),initial_gradient=grad_report,exact_native_weight_prompt_max_abs_error=exact_weight_max,trained_max_weight_delta=max((a-b).abs().max().item() for a,b in zip(native,w)),trained_max_prompt_delta=(same-forward(ids,w)).abs().max().item(),native_generated_ids=native_ids,oracle_generated_ids=greedy(w))
    if STEPS==16:result.update(native_metrics=metrics(native),oracle_metrics=metrics(w),initial_metrics=metrics(initial))
    print(json.dumps(result,indent=2),flush=True)
    # A-Z native and independent optimizer implementations can round differently; strict identical-weight gate above.
    assert result["trained_max_weight_delta"]<5e-4 and result["trained_max_prompt_delta"]<0.002 and native_ids==greedy(w),result
    if STEPS==16:
        for name in SETS:
            p=result["native_metrics"][name];q=result["oracle_metrics"][name]
            assert abs(p["loss"]-q["loss"])<5e-4 and p["correct"]==q["correct"],(name,p,q)
