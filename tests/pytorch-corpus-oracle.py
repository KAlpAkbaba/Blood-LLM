# Independent FP64 PyTorch oracle for explicit original v2 demo files.
# No engine dependency; no additional dataset, external data, or timing.
import os,math,struct,json,hashlib
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"]="";os.environ["OMP_NUM_THREADS"]="1";os.environ["MKL_NUM_THREADS"]="1"
import torch
import torch.nn.functional as F
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
V,D,H,L,HEADS,CONTEXT,SEED,BATCH=259,64,128,2,4,16,42,2
shapes=[(V,D)]+[(D,D),(D,D),(D,D),(D,D),(D,H),(H,D)]*L+[(D,V)]
N=sum(r*c for r,c in shapes);assert N==98688
def line_docs(path):
    raw=Path(path).read_bytes();digest=hashlib.sha256(raw).digest()
    raw.decode("utf-8",errors="strict")
    data=raw[3:] if raw.startswith(b"\xef\xbb\xbf") else raw
    parts=data.split(b"\n");docs=[]
    for i,line in enumerate(parts):
        if i<len(parts)-1 and line.endswith(b"\r"):line=line[:-1]
        if not line:continue
        assert b"\x00" not in line and b"\r" not in line and len(line)<=4096
        docs.append(line)
    assert 0<len(docs)<=128
    return docs,digest
def windows(docs):
    examples=[];provenance=[]
    for doc_i,doc in enumerate(docs):
        ids=[0]+[v+3 for v in doc]+[1];targets=[]
        for start in range(0,len(ids)-1,CONTEXT):
            end=min(start+CONTEXT,len(ids)-1)
            x=ids[start:end];y=ids[start+1:end+1]
            examples.append((x,y));provenance.append((doc_i,start,end))
            assert 1<=len(x)==len(y)<=CONTEXT
            targets.extend(y)
        assert targets==ids[1:],(doc_i,targets,ids)
    return examples,provenance
train_docs,th=line_docs("train.txt");val_docs,vh=line_docs("validation.txt");test_docs,eh=line_docs("test.txt")
all_docs=train_docs+val_docs+test_docs;assert len(all_docs)==len(set(all_docs))==8
train,train_prov=windows(train_docs);val,val_prov=windows(val_docs);test,test_prov=windows(test_docs)
assert [len(train),len(val),len(test)]==[15,8,7]
assert [sum(len(y) for _,y in ex) for ex in (train,val,test)]==[216,107,100]
state=SEED
for i in range(len(train)-1,0,-1):
    state=(state*1664525+1013904223)%4294967296;j=state%(i+1)
    train[i],train[j]=train[j],train[i];train_prov[i],train_prov[j]=train_prov[j],train_prov[i]
# The native corpus ID is independently reproduced from exact shuffled windows.
table=[]
for b in range(256):
    c=b
    for _ in range(8):c=(c>>1)^(0x82f63b78 if c&1 else 0)
    table.append(c)
def crc(data):
    c=0xffffffff
    for b in data:c=table[(c^b)&255]^(c>>8)
    return c^0xffffffff
def qword(x):return struct.pack("<Q",x)
def corpus_id(ex):
    b=bytearray(qword(len(ex)))
    for x,y in ex:
        b+=qword(len(x))
        for z in x:b+=qword(z)
        b+=qword(len(y))
        for z in y:b+=qword(z)
    return crc(b)
cid=corpus_id(train)
def read_state(step):
    raw=Path(f"state-{step}.blmd").read_bytes()
    assert len(raw)==2369272 and raw[:8]==b"BLDUCR2\0"
    assert crc(raw[:-8])==struct.unpack_from("<Q",raw,len(raw)-8)[0]
    assert struct.unpack_from("<4Q",raw,8)==(2,CONTEXT,SEED,2369128)
    assert raw[40:136]==th+vh+eh
    inner=raw[136:-8]
    assert inner[:8]==b"BLDV12D\0" and crc(inner[:-8])==struct.unpack_from("<Q",inner,len(inner)-8)[0]
    hdr=struct.unpack_from("<15Q",inner,8)
    assert hdr[:8]==(12,64,V,D,H,L,HEADS,BATCH) and hdr[9:12]==(step,2*step,cid) and hdr[-3:]==(256,N,64)
    assert inner[128:384]==bytes(range(256))
    offset=384;out=[]
    for r,c in shapes:
        triples=struct.unpack_from("<"+"d"*(3*r*c),inner,offset);offset+=24*r*c
        b1,b2=struct.unpack_from("<2d",inner,offset);offset+=16
        out.append(dict(p=torch.tensor(triples[::3],dtype=torch.float64).reshape(r,c),m=torch.tensor(triples[1::3],dtype=torch.float64).reshape(r,c),v=torch.tensor(triples[2::3],dtype=torch.float64).reshape(r,c),b1=b1,b2=b2))
    assert offset==len(inner)-8
    return out
def read_grad(step):
    raw=Path(f"gradient-{step}.bin").read_bytes();assert len(raw)==16+8*N
    n,loss=struct.unpack_from("<Qd",raw)
    return n,loss,torch.tensor(struct.unpack_from("<"+"d"*N,raw,16),dtype=torch.float64)
def init():
    result=[]
    for l,(r,c) in enumerate(shapes):
        values=[(((i*37+l*53+(i//7)*17)%101)-50)*.004+(.3 if l==0 and (i//c)%c==i%c else 0.) for i in range(r*c)]
        result.append(torch.tensor(values,dtype=torch.float32).double().reshape(r,c))
    return result
def rms(x):return x/torch.sqrt(torch.mean(x*x,dim=-1,keepdim=True)+1e-5)
def forward(seq,w):
    n=len(seq);assert 1<=n<=CONTEXT
    pos=.002*torch.arange(1,n+1,dtype=torch.float64).reshape(n,1)*torch.arange(1,D+1,dtype=torch.float64).reshape(1,D)
    h=w[0][torch.tensor(seq,dtype=torch.long)]+pos
    mask=torch.triu(torch.ones((n,n),dtype=torch.bool),diagonal=1)
    for l in range(L):
        i=1+6*l;x=rms(h);q,k,v=x@w[i],x@w[i+1],x@w[i+2];ctx=[]
        for j in range(0,D,D//HEADS):
            dim=D//HEADS;scores=(q[:,j:j+dim]@k[:,j:j+dim].T)/math.sqrt(dim)
            att=torch.softmax(scores.masked_fill(mask,float("-inf")),dim=-1)
            ctx.append(att@v[:,j:j+dim])
        h1=h+torch.cat(ctx,dim=-1)@w[i+3]
        h=h1+torch.relu(rms(h1)@w[i+4])@w[i+5]
    return rms(h)@w[-1]
def metrics(ex,w):
    with torch.no_grad():
        total=correct=0;loss=0.
        for x,y in ex:
            z=forward(x,w);t=torch.tensor(y,dtype=torch.long)
            loss+=F.cross_entropy(z,t,reduction="sum").item();total+=len(y);correct+=(z.argmax(-1)==t).sum().item()
    return dict(loss=loss/total,ppl=math.exp(loss/total),correct=correct,total=total)
init_native=read_state(0)
assert all(torch.equal(x["p"],y) for x,y in zip(init_native,init()))
assert all(torch.count_nonzero(x["m"])==0 and torch.count_nonzero(x["v"])==0 and x["b1"]==1 and x["b2"]==1 for x in init_native)
w=[torch.nn.Parameter(p.clone()) for p in init()]
opt=torch.optim.Adam(w,lr=.005,betas=(.9,.999),eps=1e-8,foreach=False,fused=False)
trace=[]
for step in range(2):
    opt.zero_grad(set_to_none=True);total=0;value=0.
    for off in range(BATCH):
        x,y=train[(step*BATCH+off)%len(train)]
        total+=len(y);value+=F.cross_entropy(forward(x,w),torch.tensor(y,dtype=torch.long),reduction="sum")
    loss=value/total;loss.backward()
    n,nloss,g=read_grad(step);assert n==total
    actual=torch.cat([p.grad.flatten() for p in w])
    gd=(actual-g).abs().max().item()
    assert gd<1e-9 and abs(loss.item()-nloss)<1e-9
    opt.step()
    native=read_state(step+1)
    entries=[]
    for i,(p,s) in enumerate(zip(w,native)):
        st=opt.state[p]
        diff=dict(matrix=i,weight_max_abs=(p.detach()-s["p"]).abs().max().item(),m_max_abs=(st["exp_avg"]-s["m"]).abs().max().item(),v_max_abs=(st["exp_avg_sq"]-s["v"]).abs().max().item(),b1_delta=abs(s["b1"]-.9**(step+1)),b2_delta=abs(s["b2"]-.999**(step+1)))
        assert max(diff["weight_max_abs"],diff["m_max_abs"],diff["v_max_abs"])<1e-8 and max(diff["b1_delta"],diff["b2_delta"])<1e-15,diff
        entries.append(diff)
    trace.append(dict(step=step+1,window_indices=[step*2,step*2+1],provenance=train_prov[step*2:step*2+2],targets=total,loss_native=nloss,loss_oracle=loss.item(),all_gradient_count=N,gradient_max_abs=gd,layers=entries))
assert Path("state-2.blmd").read_bytes()==Path("expected-final.blmd").read_bytes()
native_w=[s["p"] for s in read_state(2)]
# Native actual stdout metrics are separate from independent same-weight and independently trained metrics.
native_log={}
for line in Path("trace.log").read_text(encoding="utf-8-sig").splitlines():
    if line.startswith("METRICS,"):
        _,name,loss,ppl,correct,total=line.split(",")
        native_log[name]=dict(loss=float(loss),ppl=float(ppl),correct=int(correct),total=int(total))
scores={}
for name,ex in (("train",train),("validation",val),("test",test)):
    n=metrics(ex,native_w);o=metrics(ex,w);actual=native_log[name]
    assert abs(n["loss"]-actual["loss"])<1e-9 and abs(o["loss"]-actual["loss"])<1e-7
    assert n["correct"]==o["correct"]==actual["correct"] and n["total"]==o["total"]==actual["total"]
    scores[name]=dict(native=actual,same_saved_weight_oracle=n,independent_trained=o)
with torch.no_grad():
    prompt=[0]+[b+3 for b in "Çay".encode("utf-8")]
    actual=torch.tensor(struct.unpack("<"+"d"*(len(prompt)*V),Path("prompt-logits.bin").read_bytes()),dtype=torch.float64).reshape(len(prompt),V)
    error=(actual-forward(prompt,native_w)).abs().max().item();assert error<1e-9
    generated=prompt[:]
    for _ in range(5):
        next_id=forward(generated,native_w)[-1].argmax().item();generated.append(next_id)
        if next_id==1:break
    raw=Path("token-ids.bin").read_bytes();native_ids=list(struct.unpack("<"+"Q"*(len(raw)//8),raw))
    assert generated==native_ids
    cont=bytes(63 if x==2 else x-3 for x in generated[len(prompt):] if x>=2)
    assert cont==Path("continuation.bin").read_bytes()
    try:cont.decode("utf-8");valid=True
    except UnicodeDecodeError:valid=False
report=dict(initial_identical=True,parameters=N,context=CONTEXT,seed=SEED,raw_sha256=[x.hex() for x in (th,vh,eh)],corpus_crc32c=cid,unique_docs=8,window_counts=[15,8,7],target_counts=[216,107,100],train_schedule_provenance=train_prov,steps=trace,metrics=scores,prompt_logit_max_abs=error,generated_ids=native_ids,continuation_hex=cont.hex(),utf8_valid=valid,final_exact=True)
print(json.dumps(report,indent=2),flush=True)
