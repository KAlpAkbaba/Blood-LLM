# Independent CPU PyTorch FP64 oracle, no engine dependency.
import sys,struct,json,hashlib,time
from pathlib import Path
args=sys.argv[:];sys.argv=[sys.argv[0],'1'];source=Path('pytorch-scale.py').read_text();exec(source.split('def load(',1)[0],globals());sys.argv=args
steps=int(args[1]); assert steps in (1,8,32);gpu=f'scratch{steps}';cpu=f'cpu{steps}'
def state(path,step):
    raw=Path(path).read_bytes();assert raw[:8]==b'BLDV12D\0' and crc32c(raw[:-8])==struct.unpack_from('<Q',raw,len(raw)-8)[0];hdr=struct.unpack_from('<15Q',raw,8);assert hdr[:8]==(12,64,V,D,H,L,HEADS,BATCH) and hdr[9:11]==(step,step*2) and hdr[12:]==(len(symbol),N,64);assert struct.unpack('<d',struct.pack('<Q',hdr[8]))[0]==.005;assert raw[128:128+len(symbol)]==bytes(symbol)
    offset=128+len(symbol);w=[];mm=[];vv=[];powers=[]
    for r,c in shapes:
        data=torch.frombuffer(bytearray(raw[offset:offset+24*r*c]),dtype=torch.float64).reshape(-1,3);offset+=24*r*c
        for arr,i in zip((w,mm,vv),range(3)):arr.append(data[:,i].clone().reshape(r,c))
        powers.append(struct.unpack_from('<2d',raw,offset));offset+=16
    assert offset==len(raw)-8 and all(p==powers[0] for p in powers);return w,mm,vv,torch.tensor(powers[0],dtype=torch.float64)
def flat(xs):return torch.cat([x.flatten() for x in xs])
def vals(path,n):
    raw=Path(path).read_bytes();assert len(raw)==8*n;return torch.frombuffer(bytearray(raw),dtype=torch.float64)
def ids(path):
    b=Path(path).read_bytes();return list(struct.unpack('<'+'Q'*(len(b)//8),b))
def delta(a,b):
    assert a.shape==b.shape and torch.isfinite(a).all() and torch.isfinite(b).all();return float((a-b).abs().max())
def model(seq,w,optimized):
    n=len(seq);pos=.002*torch.arange(1,n+1,dtype=torch.float64).reshape(n,1)*torch.arange(1,D+1,dtype=torch.float64).reshape(1,D);h=w[0][torch.tensor(seq)]+pos;mask=torch.triu(torch.ones((n,n),dtype=torch.bool),diagonal=1);dim=D//HEADS
    for l in range(L):
        i=1+6*l;x=rms(h);q,k,v=x@w[i],x@w[i+1],x@w[i+2]
        if optimized:
            def heads(z):return z.reshape(n,HEADS,dim).transpose(0,1).unsqueeze(0)
            ctx=F.scaled_dot_product_attention(heads(q),heads(k),heads(v),is_causal=True)[0].transpose(0,1).reshape(n,D)
        else:
            parts=[]
            for j in range(0,D,dim):
                scores=(q[:,j:j+dim]@k[:,j:j+dim].T)/math.sqrt(dim);a=torch.softmax(scores.masked_fill(mask,float('-inf')),dim=-1);parts.append(a@v[:,j:j+dim])
            ctx=torch.cat(parts,dim=-1)
        h1=h+ctx@w[i+3];h=h1+torch.relu(rms(h1)@w[i+4])@w[i+5]
    return rms(h)@w[-1]
def greedy(w):
    seq=encode('Sabah',False)
    for _ in range(8):
        j=model(seq,w,True)[-1].argmax().item();seq.append(j)
        if j==1:break
    return seq
initial,m0,v0,b0=state('init64.blmd',0);assert all(torch.equal(x,y.double()) for x,y in zip(initial,init()));assert torch.count_nonzero(flat(m0))==torch.count_nonzero(flat(v0))==0 and torch.equal(b0,torch.ones(2,dtype=torch.float64))
def train(optimized):
    w=[torch.nn.Parameter(x.clone()) for x in initial];opt=torch.optim.Adam(w,lr=.005,betas=(.9,.999),eps=1e-8,foreach=optimized,fused=False);losses=[];t0=time.perf_counter_ns()
    for step in range(steps):
        opt.zero_grad(set_to_none=True);bs=[example(TRAIN[(step*2+j)%len(TRAIN)]) for j in range(2)];total=sum(len(y) for x,y in bs);loss=sum(F.cross_entropy(model(x,w,optimized),torch.tensor(y),reduction='sum') for x,y in bs)/total;loss.backward();losses.append(loss.item());grad=flat([p.grad for p in w]);opt.step()
    elapsed=(time.perf_counter_ns()-t0)/1e6;return w,grad,torch.tensor(losses,dtype=torch.float64),flat([opt.state[x]['exp_avg'] for x in w]),flat([opt.state[x]['exp_avg_sq'] for x in w]),elapsed
wg,mg,vg,bg=state(gpu+'-gpu-trained.blmd',steps);wc,mc,vc,bc=state(cpu+'-trained.blmd',steps)
for name,ref in (('weights',flat(wg)),('m',flat(mg)),('v',flat(vg)),('bias',bg)): assert torch.equal(vals(gpu+'-'+name+'.bin',len(ref)),ref)
gg=vals(gpu+'-grads.bin',N);gc=vals(cpu+'-grads.bin',N);lg=vals(gpu+'-losses.bin',steps);lc=vals(cpu+'-losses.bin',steps);zg=vals(gpu+'-prompt.bin',1554);zc=vals(cpu+'-prompt.bin',1554)
report={'params':N,'steps':steps,'dtype':'FP64','exact_initial_weights':True,'checkpoint_exact':True,'gpu_vs_native_cpu':{'weights':delta(flat(wg),flat(wc)),'grad':delta(gg,gc),'loss':delta(lg,lc),'m':delta(flat(mg),flat(mc)),'v':delta(flat(vg),flat(vc)),'bias':delta(bg,bc),'prompt':delta(zg,zc)},'loss_first':float(lg[0]),'loss_last':float(lg[-1]),'greedy':ids(gpu+'-gpu-ids.bin'),'greedy_exact':ids(gpu+'-gpu-ids.bin')==ids(cpu+'-ids.bin')==greedy(wg)==greedy(wc),'checkpoint_sha256':hashlib.sha256(Path(gpu+'-gpu-trained.blmd').read_bytes()).hexdigest()}
for name,optimized in [('gpu_vs_explicit_torch',False),('gpu_vs_optimized_torch',True)]:
    w,gt,lt,mt,vt,elapsed=train(optimized);report[name]={'weights':delta(flat(wg),flat(w).detach()),'grad':delta(gg,gt),'loss':delta(lg,lt),'m':delta(flat(mg),mt),'v':delta(flat(vg),vt),'bias':delta(bg,torch.tensor([.9**steps,.999**steps],dtype=torch.float64)),'prompt':delta(zg,model(encode('Sabah',False),w,optimized).flatten().detach())};report[name+'_oneoff_ms']=elapsed;report['greedy_exact'] &= report['greedy']==greedy(w)
print(json.dumps(report,indent=2),flush=True);gate=1e-8 if steps==1 else 1e-7;assert all(x<gate for k in ('gpu_vs_native_cpu','gpu_vs_explicit_torch','gpu_vs_optimized_torch') for x in report[k].values()) and report['greedy_exact']
