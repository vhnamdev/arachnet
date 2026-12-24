import numpy as np,math
from core.connectivity import build_connectivity
from training.arena import *
from training.policy import *
b=make_brain(build_connectivity(),6); e=make_encoder(b); C=COMMANDS.index
def m(A,ch): a=A(2000,e,31337); f=ch(a); return round(float(measure(a,a.decisions,f)['success']),3)
print('avoid rule',m(AvoidArena,lambda a:lambda o:a.rule()))
for n in COMMANDS: print(' always',n,m(AvoidArena,lambda a:lambda o:np.full(2000,C(n))))
def blind(a): return lambda o: np.where(a.distance<.6,C('stop'),C('forward'))
print(' ignores width: stalk',m(AvoidArena,blind),'back<.95',m(AvoidArena,lambda a:lambda o:np.where(a.distance<.95,C('backward'),C('stop'))))
def noisy(a):
    r=np.random.default_rng(0); 
    def f(o):
        d=a.distance+.04*r.standard_normal(2000); w=a.width+.025*r.standard_normal(2000)
        return np.where(w>.29,np.where(d<.95,C('backward'),C('stop')),np.where(d>.6,C('forward'),C('stop')))
    return f
print(' noisy rule',m(AvoidArena,noisy))
print('lost rule',m(LostPreyArena,lambda a:lambda o:a.rule()))
def dead(a,know=True,fixed=None):
    left=np.abs(a.bearing).copy() if know else np.full(2000,fixed); s=np.sign(a.bearing)
    def f(o):
        go=left>TURN_RAD_S*.1; left[go]-=TURN_RAD_S*.2
        return np.where(go,np.where(s>0,C('turn_left'),C('turn_right')),C('stop'))
    return f
print(' perfect first bearing, counts own turns',m(LostPreyArena,dead))
for g in(80,97,115,130): print(' right side, same turn for all',g,m(LostPreyArena,lambda a:dead(a,False,math.radians(g))))
def only(a):
    k=[0]
    def f(o): k[0]+=1; return a.rule() if k[0]<=5 else np.full(2000,0*C('stop')+C('stop'))
    return f
print(' stops when it vanishes',m(LostPreyArena,only))
print('untrained',evaluate(b,AvoidArena(1000,e,1),16)['success'],evaluate(b,LostPreyArena(1000,e,1),45)['success'])
for A in(LostPreyArena,):
    a=A(4,e,0); o=a.observe(); 
    for i in range(6): print(i,[round(float(v.sum()),2) for v in o.values()],end=' '); o,_=a.step(a.rule())
