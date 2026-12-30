# Independent CPU PyTorch oracle for frozen v09 18k stack. No external data.
import os,sys,math,struct,json
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"]="";os.environ["OMP_NUM_THREADS"]="1";os.environ["MKL_NUM_THREADS"]="1"
import torch
import torch.nn.functional as F
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
MODE=sys.argv[1];assert MODE in ("forward","trainone")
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
import hashlib
def load_state(path,step):
    raw=Path(path).read_bytes()
    assert len(raw)==216879 and raw[:8]==b"BLDV09F\0"
    assert crc32c(raw[:-8])==struct.unpack_from("<Q",raw,len(raw)-8)[0]
    data=raw[32:-8]
    assert data[:8]==b"BLDV08F\0" and crc32c(data[:-8])==struct.unpack_from("<Q",data,len(data)-8)[0]
    hdr=struct.unpack_from("<14Q",data,8)
    assert hdr[:8]==(8,32,V,D,H,L,HEADS,BATCH) and hdr[9:11]==(step,step*BATCH)
    off=120+len(symbol);w=[];m=[];v=[];bias=[]
    for rows,cols in shapes:
        n=rows*cols;triples=struct.unpack_from("<"+"f"*(3*n),data,off)
        w.append(torch.tensor(triples[0::3],dtype=torch.float32).reshape(rows,cols))
        m.append(torch.tensor(triples[1::3],dtype=torch.float32).reshape(rows,cols))
        v.append(torch.tensor(triples[2::3],dtype=torch.float32).reshape(rows,cols))
        off+=12*n;bias.append(torch.tensor(struct.unpack_from("<2f",data,off),dtype=torch.float32));off+=8
    assert off==len(data)-8
    return w,m,v,bias
def read_f32(path,n):
    data=Path(path).read_bytes();assert len(data)==n*4
    return torch.tensor(struct.unpack("<"+"f"*n,data),dtype=torch.float32)
def ids_file(path):
    data=Path(path).read_bytes();return list(struct.unpack("<"+"Q"*(len(data)//8),data))
def flat(w):return torch.cat([x.detach().flatten() for x in w])
def delta(a,b):
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    return (a-b).abs().max().item()
if MODE=="forward":
    w=load("train-v09.blmd",16)
    with torch.no_grad():expected=forward(encode("amber bird",False),w);gen=greedy(w)
    actual=read_f32("gpu-prompt-logits.bin",286).reshape(11,V)
    ref=read_f32("prompt-logits.bin",286).reshape(11,V)
    ids=ids_file("gpu-generated-ids.bin")
    result=dict(mode=MODE,checkpoint_sha256=hashlib.sha256(Path("train-v09.blmd").read_bytes()).hexdigest(),logits=286,max_abs_vs_pytorch=delta(actual,expected),max_abs_vs_native_cpu=delta(actual,ref),all_argmax_equal=bool(torch.equal(actual.argmax(-1),expected.argmax(-1))),greedy=ids,greedy_equal=ids==gen==ids_file("generated-ids.bin"))
    print(json.dumps(result,indent=2));assert result["max_abs_vs_pytorch"]<2e-5 and result["max_abs_vs_native_cpu"]<2e-5 and result["all_argmax_equal"] and result["greedy_equal"]
else:
    initial,m0,v0,b0=load_state("init-v09.blmd",0)
    assert all(torch.equal(a,b) for a,b in zip(initial,init())) and all(torch.count_nonzero(x).item()==0 for x in m0+v0)
    p=[torch.nn.Parameter(x.clone()) for x in initial]
    opt=torch.optim.Adam(p,lr=.02,betas=(.9,.999),eps=1e-8,foreach=False,fused=False)
    batch=[example(TRAIN[j]) for j in range(2)]
    total=sum(len(y) for x,y in batch)
    loss=sum(F.cross_entropy(forward(x,p),torch.tensor(y,dtype=torch.long),reduction="sum") for x,y in batch)/total
    loss.backward();g=flat([x.grad for x in p]);opt.step()
    gpu_g=read_f32("one-grads.bin",N);gpu_w=read_f32("one-weights.bin",N);gpu_m=read_f32("one-m.bin",N);gpu_v=read_f32("one-v.bin",N);gpu_bias=read_f32("one-bias.bin",2)
    gpu_loss=read_f32("one-losses.bin",1).item()
    cpu_grad_raw=Path("initial-grad.bin").read_bytes();targets,cpu_loss=struct.unpack_from("<Qf",cpu_grad_raw);cpu_g=torch.tensor(struct.unpack_from("<"+"f"*N,cpu_grad_raw,12))
    assert targets==total
    cpu_w,cpu_m,cpu_v,cpu_bias=load_state("reference-step1.blmd",1)
    cw,cm,cv,cb=load_state("one-gpu-trained.blmd",1)
    assert torch.equal(flat(cw),gpu_w) and torch.equal(flat(cm),gpu_m) and torch.equal(flat(cv),gpu_v) and all(torch.equal(x,gpu_bias) for x in cb)
    oracle_m=flat([opt.state[x]["exp_avg"] for x in p]);oracle_v=flat([opt.state[x]["exp_avg_sq"] for x in p])
    ids=ids_file("one-gpu-ids.bin");grad_error=delta(gpu_g,g)
    with torch.no_grad(): checkpoint_gen=greedy(cw);oracle_gen=greedy(p)
    result=dict(mode=MODE,params=N,targets=targets,gradient_vs_pytorch_max=grad_error,gradient_vs_native_cpu_max=delta(gpu_g,cpu_g),weight_vs_pytorch_max=delta(gpu_w,flat(p)),weight_vs_native_cpu_max=delta(gpu_w,flat(cpu_w)),m_vs_pytorch_max=delta(gpu_m,oracle_m),v_vs_pytorch_max=delta(gpu_v,oracle_v),m_vs_native_cpu_max=delta(gpu_m,flat(cpu_m)),v_vs_native_cpu_max=delta(gpu_v,flat(cpu_v)),bias_vs_native_cpu=delta(gpu_bias,cpu_bias[0]),gpu_loss=gpu_loss,pytorch_loss=loss.item(),native_cpu_loss=cpu_loss,loss_error=abs(gpu_loss-loss.item()),checkpoint_roundtrip_exact=True,greedy=ids,greedy_equal=ids==checkpoint_gen==oracle_gen)
    print(json.dumps(result,indent=2),flush=True)
    assert grad_error<2e-5 and result["gradient_vs_native_cpu_max"]<2e-5 and result["loss_error"]<2e-5
    # Same single step: bias-corrected Adam near-zero gradients can amplify tiny numerical differences but strict cap retained.
    assert all(result[key]<2e-5 for key in ("weight_vs_pytorch_max","weight_vs_native_cpu_max","m_vs_pytorch_max","v_vs_pytorch_max","m_vs_native_cpu_max","v_vs_native_cpu_max")) and result["bias_vs_native_cpu"]<1e-7 and result["greedy_equal"]
