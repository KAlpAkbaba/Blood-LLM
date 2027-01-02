import torch,time,struct,sys,json
from pathlib import Path
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.cuda.init()
m=128;count=int(sys.argv[2]);mode=sys.argv[1];assert count in (128,1024);assert mode in ('strict','default');torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=mode=='default';v=Path(__file__).resolve().parent
model=Path('/official')
layout=json.loads((v/'LAYOUT.json').read_text());size=layout['raw_bytes'];files=layout['shards']
free0,total=torch.cuda.mem_get_info();assert free0>=12*1024**3;print('VRAM765,context',free0,total,sep=',',flush=True)
t=time.perf_counter_ns();flat=torch.empty(size//2,dtype=torch.bfloat16,device='cuda');weights={};base=0
for i,file in enumerate(files):
 path=model/file
 with path.open('rb') as f:
  prefix=f.read(8);hl=struct.unpack('<Q',prefix)[0];data=f.read(hl);assert prefix+data==(v/f'header-{i}.bin').read_bytes()
  header=json.loads(data);nbytes=path.stat().st_size-8-hl;offset=0
  while offset<nbytes:
   n=min(16777216,nbytes-offset);buf=bytearray(f.read(n));assert len(buf)==n;flat[(base+offset)//2:(base+offset+n)//2].copy_(torch.frombuffer(buf,dtype=torch.bfloat16));offset+=n
 for name,rec in header.items():
  if name=='__metadata__':continue
  a,b=rec['data_offsets'];assert rec['dtype']=='BF16' and name not in weights;weights[name]=flat[(base+a)//2:(base+b)//2].view(rec['shape'])
 base+=nbytes
assert base==size and len(weights)==layout['tensors']
torch.cuda.synchronize();print(f'LOAD758,{size},{(time.perf_counter_ns()-t)/1e6}',flush=True)
emb=weights['model.embed_tokens.weight'];nw=weights['model.norm.weight'];blocks=[]
for l in range(36):
 p=f'model.layers.{l}.';blocks.append([weights[p+n] for n in ['input_layernorm.weight','self_attn.q_proj.weight','self_attn.q_proj.bias','self_attn.k_proj.weight','self_attn.k_proj.bias','self_attn.v_proj.weight','self_attn.v_proj.bias','self_attn.o_proj.weight','post_attention_layernorm.weight','mlp.gate_proj.weight','mlp.up_proj.weight','mlp.down_proj.weight']])
freq=1/(1000000.0**(torch.arange(0,128,2,dtype=torch.float32,device='cuda')/128));ang=torch.arange(1152,dtype=torch.float32,device='cuda')[:,None]*freq[None,:];cs=torch.cat((ang.cos(),ang.cos()),-1).to(torch.bfloat16)[:,None,:];sn=torch.cat((ang.sin(),ang.sin()),-1).to(torch.bfloat16)[:,None,:]
cache=[[torch.empty((1152,256),device='cuda',dtype=torch.bfloat16),torch.empty((1152,256),device='cuda',dtype=torch.bfloat16)] for _ in range(36)]
source=json.loads((v/'PROMPTS.json').read_text())['ids'];ids=torch.tensor(source[:m],device='cuda');tokenbuf=torch.empty((1,),device="cuda",dtype=torch.long)
def rms(x,w):
 f=x.float();return (f*torch.rsqrt(f.square().mean(-1,keepdim=True)+1e-6)).to(torch.bfloat16)*w
def rope(x,h,pos):
 z=x.reshape(len(x),h,128);c=cs[pos:pos+len(x)];s=sn[pos:pos+len(x)];return (z*c+torch.cat((-z[:,:,64:],z[:,:,:64]),-1)*s).reshape(len(x),-1)
def heads(z,h):return z.reshape(len(z),h,128).transpose(0,1).unsqueeze(0)
prompt_n=m
force=len(sys.argv)>3 and sys.argv[3]=='forced';forced=struct.unpack('<'+'I'*count,(v/f'forced-{count}.bin').read_bytes()) if force else None
def body(pos,token):
 m=prompt_n if pos==0 else 1
 if pos!=0:tokenbuf.fill_(token)
 x=emb[ids if pos==0 else tokenbuf]
 for l,w in enumerate(blocks):
  n=rms(x,w[0]);q=rope(torch.nn.functional.linear(n,w[1],w[2]),16,pos);k=rope(torch.nn.functional.linear(n,w[3],w[4]),2,pos);val=torch.nn.functional.linear(n,w[5],w[6]);cache[l][0][pos:pos+m].copy_(k);cache[l][1][pos:pos+m].copy_(val)
  ctx=torch.nn.functional.scaled_dot_product_attention(heads(q,16),heads(cache[l][0][:pos+m],2).repeat_interleave(8,1),heads(cache[l][1][:pos+m],2).repeat_interleave(8,1),is_causal=pos==0,dropout_p=0.)[0].transpose(0,1).reshape(m,2048)
  y=x+torch.nn.functional.linear(ctx,w[7]);n2=rms(y,w[8]);g=torch.nn.functional.silu(torch.nn.functional.linear(n2,w[9]))*torch.nn.functional.linear(n2,w[10]);x=y+torch.nn.functional.linear(g,w[11])
 return rms(x,nw)
def logits(x):
 z=torch.nn.functional.linear(x[-1:],emb).cpu();return int(z.float().argmax()),z
torch.cuda.reset_peak_memory_stats();free1,_=torch.cuda.mem_get_info();print(f'VRAM765,ready,{free1},{torch.cuda.memory_allocated()}',flush=True)
with torch.inference_mode():
 for t in range(2):
  steps=count
  beg=time.perf_counter_ns();n=body(0,0);torch.cuda.synchronize();p1=time.perf_counter_ns();first,z=logits(n);p2=time.perf_counter_ns()
  seq=[first];lat=[];chosen=first
  for j in range(steps):
   a=time.perf_counter_ns();n=body(prompt_n+j,forced[j] if force else chosen);nxt,z=logits(n);dt=time.perf_counter_ns()-a;lat.append(dt/1e6);seq.append(nxt);chosen=nxt
  end=time.perf_counter_ns();print(f'BENCH791,{t},{steps},{(p1-beg)/1e6},{(p2-beg)/1e6},{sum(lat)},{max(lat)},{(end-p2)/1e6}',flush=True)
  if t==1:
   for j,token in enumerate(seq):print(f'PRED791,{j},{token}')
   for j,ms in enumerate(lat):print(f'LAT791,{j},{ms}')
free2,_=torch.cuda.mem_get_info();print(f'VRAM765,done,{free2},{torch.cuda.max_memory_allocated()},{torch.cuda.max_memory_reserved()}',flush=True)
