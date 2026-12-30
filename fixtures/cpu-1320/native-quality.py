# Independent quality measurement from actual Blood-native weight/checkpoint files.
# DENSE PyTorch numerical oracle only, not direct packed timing.
import sys,json
from pathlib import Path
sys.argv=[sys.argv[0],"verify","cold"]
source=Path(__file__).with_name("pytorch-benchmark.py").read_text(encoding="utf-8-sig")
exec(source.split('if mode=="verify":',1)[0],globals())
sets={"train":train,"validation":["blue fox jumps.","green dog runs."],"test":["yellow cat sits.","yellow fox jumps."],"challenge":["red cat sits. blue dog runs.","blue cat sits. red dog runs.","green fox jumps. red cat sits.","yellow dog runs. green cat sits.","red fox jumps. blue cat sits.","green cat sits. yellow dog runs.","red dog runs. green fox jumps.","blue dog runs. red fox jumps."]}
with torch.no_grad():
    base=read_weights();result={}
    for name in ("full","q8row","q4row","q4g8"):
        w=base if name=="full" else read_packed(name)
        result[name]={}
        for set_name,docs in sets.items():
            loss=kl=0.;correct=total=0;maxerr=0.
            for doc in docs:
                ids=encode(doc)
                a=forward(ids[:-1],base).double()
                b=forward(ids[:-1],w).double()
                lp=torch.log_softmax(a,-1);lq=torch.log_softmax(b,-1)
                kl+=(lp.exp()*(lp-lq)).sum().item()
                y=torch.tensor(ids[1:],dtype=torch.long)
                loss+=F.cross_entropy(b,y,reduction="sum").item()
                correct+=(b.argmax(-1)==y).sum().item();total+=len(y)
                maxerr=max(maxerr,(a-b).abs().max().item())
            result[name][set_name]=dict(loss=loss/total,ppl=math.exp(loss/total),kl=kl/total,correct=correct,total=total,max_abs_logit_delta=maxerr)
print(json.dumps(result,indent=2))
