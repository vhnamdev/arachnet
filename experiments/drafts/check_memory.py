import os, sys, torch
from core.connectivity import build_connectivity
from training.arena import TurnArena, DistanceArena
from training.gru import PPOGRU
from training.policy import make_brain, make_encoder
from training.ppo import PPO
from training.trace_rl import TraceRL
torch.set_num_threads(1)
def go(cls):
    torch.manual_seed(0); b=make_brain(build_connectivity(),0); e=make_encoder(b); l=cls(b)
    for a in (TurnArena,TurnArena,DistanceArena,DistanceArena):
        x=a(16,e,0); l.update(x,6)
    p=torch.cat([q.detach().flatten() for q in l.policy.parameters()]) if hasattr(l,'policy') else torch.cat([q.detach().flatten() for q in b.parameters()])
    assert p.isfinite().all()
    imp=[f'{i.max():.1f}' for i in l.keeper.importance]
    print(cls.__name__, {k:os.environ.get(k) for k in ('KEEP','FADE','BUFFER','SPEED','REPLAY') if os.environ.get(k)}, f'{p.double().sum():.10f}', 'max importance',imp)
for c in (TraceRL,PPO,PPOGRU): go(c)
