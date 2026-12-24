"""Does a net tell too close from near by distance or by speed? Success per case on the corrected lesson, split by speed. usage: TAG METHOD SEEDS..."""
import sys,torch,numpy as np
from core.connectivity import build_connectivity
from training.arena import DistanceArena
from training.policy import make_brain,make_encoder,brain_act,as_drive
from training.gru import PPOGRU,gru_act
torch.set_num_threads(1); tag,method=sys.argv[1:3]; R=[]
for s in map(int,sys.argv[3:]):
    b=make_brain(build_connectivity(),s); e=make_encoder(b); sd=torch.load(f'net_{tag}_{method}_{s}.pt')
    if method=='ppo_gru': p=PPOGRU(b).policy; p.load_state_dict(sd); act=gru_act(p)
    else: b.load_state_dict(sd); act=brain_act(b)
    a=DistanceArena(900,e,31337); o=a.observe(); kind=np.where(a.starts_far,2,np.where(a.distance<.40,0,1)); v=np.linalg.norm(a.velocity,axis=1); st=None; ok=[]
    with torch.inference_mode():
        for _ in range(a.decisions): l,st=act(as_drive(o),st); o,_=a.step(l.argmax(-1).numpy()); ok.append(a.succeeding)
    g=np.mean(ok[-5:],0)>=a.steady; slow=v<.04
    row=[g[kind==0].mean(),g[(kind==0)&slow].mean(),g[(kind==0)&~slow].mean(),g[kind==1].mean(),g[(kind==1)&slow].mean(),g[(kind==1)&~slow].mean(),g[kind==2].mean()]; R.append(row); print(s,np.round(row,2))
print(tag,'mean: too close all/slow/fast, near all/slow/fast, far',np.round(np.mean(R,0),2))
