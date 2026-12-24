import sys,torch,time,json,os; torch.set_num_threads(1); torch.set_flush_denormal(True)
from training.arena import *; from training.policy import *; from training.trace_rl import TraceRL; from training.ppo import PPO; from training.gru import PPOGRU,gru_act; from core.connectivity import build_connectivity; from experiments.brain_rl import teach
tag,m,s,n=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4])
if m=='rule':
    e=make_encoder(make_brain(build_connectivity(),0))
    for k in(True,False): HiddenArena.remembers=k; a=HiddenArena(1000,e,999001); print('rule remembers' if k else 'rule forgets',measure(a,24,lambda _:a.rule())); 
    sys.exit()
torch.manual_seed(s); b=make_brain(build_connectivity(),s); e=make_encoder(b); l=dict(arachnet=TraceRL,ppo=PPO,gru=PPOGRU)[m](b)
sc=lambda A:round(float(evaluate(b,A(500,e,999001),A.decisions,gru_act(l.policy) if m=='gru' else None)['success']),3)
T,H=TurnArena(64,e,s),HiddenArena(64,e,s); t=time.time()
for _ in teach(l,[T],48,'mixed'): pass
o=[(0,sc(TurnArena),sc(HiddenArena))]
for k in teach(l,[T,H],n,'mixed'):
    if k%(n//3)==0: o.append((k,sc(TurnArena),sc(HiddenArena)))
print(json.dumps(dict(tag=tag,m=m,seed=s,out=o,sec=round(time.time()-t))),flush=True)
