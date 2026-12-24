"""Draft: add the make-room lesson before the hunt. args: S seed order(csv of lessons before hunt) tag"""
import sys, json, os, time; S=sys.argv[1]; sys.path[:0]=[S+'/fz6',S]
import torch, numpy as np
import interfaces.sensory as SE; SE.NEAR_EDGE_M=float(os.environ.get('EDGE',.10))
from training.arena import *; from training.arena import NEAR_M,_TOUCH_M
from training.trace_rl import TraceRL; from training.policy import *; from training.policy import make_brain
from core.connectivity import build_connectivity; from experiments.brain_rl import teach
import re
from three import *
torch.set_num_threads(1); torch.set_flush_denormal(True)
seed,order,tag=int(sys.argv[2]),sys.argv[3].split(','),sys.argv[4]; EB=int(os.environ.get('EB',96)); HB=int(os.environ.get('HB',192))
K=dict(turn=TurnArena,nf=NearFarArena,three=ThreeArena); H=HuntClose if os.environ.get('CLOSE') else HuntArena
torch.manual_seed(seed); b=make_brain(build_connectivity(512),seed); e=make_encoder(b); l=TraceRL(b)
A=[c(64,e,seed) for c in [K[o] for o in order]+[H]]
def look(n=500):
    r=CommandReadout(b); a=HuntArena(n,e,999001); pot=None; o=a.observe(); W=[];D=[];C=[];P=[]
    with torch.inference_mode():
        for _ in range(80):
            x,pot=b(*map(hold,as_drive(o)),pot); q=r.logits(x.mean(1)); c=q.argmax(-1).numpy(); D.append(a.distance.copy()); P.append(q.softmax(-1).numpy()[:,2]); o,_=a.step(c); W.append(a.succeeding); C.append(c)
    W,D,C,P=map(np.array,(W,D,C,P)); k=D<.37
    return dict(hunt=(W[-5:].mean(0)>=.6).mean(),touch_end=(a.distance<=_TOUCH_M).mean(),back_close=(C[k]==2).mean(),back_try=P[k].mean(),stop_close=(C[k]==0).mean(),back_far=(C[~k]==2).mean())
def rep(stage,k):
    sc={n:evaluate(b,X(300,e,999001),X.decisions)['success'] for n,X in K.items()}
    print(json.dumps(dict(tag=tag,seed=seed,stage=stage,k=k,**{n:round(float(v),3) for n,v in {**sc,**look()}.items()},alert=round(l.alertness,2))),flush=True)
import copy
HuntArena.satisfying_reward=float(os.environ.get('SAT',.42)); slow=copy.deepcopy(b); RATE=float(os.environ.get('EMA',.03))
def blend():
    with torch.no_grad():
        for q,p in zip(slow.parameters(),b.parameters()): q.lerp_(p,RATE)
PF=f'{S}/pre_{seed}.pt'
if os.path.exists(PF):
    b,l=torch.load(PF,weights_only=False); e=make_encoder(b); A=[c(64,e,seed) for c in [K[o] for o in order]+[H]]; slow=copy.deepcopy(b)
else:
    for n in range(1,len(A)):
        for k in teach(l,A[:n],EB,'mixed'): pass
    torch.save((b,l),PF)
if os.environ.get('PRE'): sys.exit()
if os.environ.get('NOBLAME'): l.judge_neurons=False
l.lr*=float(os.environ.get('LRX',1)); l.changes_per_run=int(os.environ.get('CPR',8)); l.trace_decay=float(os.environ.get('LAM',.9))
BIG=int(os.environ.get('BIG',1)); A[-1]=H(64*BIG,e,seed)
slow.load_state_dict(b.state_dict())
for k in teach(l,A,HB,'mixed'):
    blend()
    if k%32==0:
        rep('hunt',k); fast=b; b=slow; rep('slow',k); b=fast
torch.save(b.state_dict(),f'{S}/h11_{tag}_{seed}.pt')
