"""Draft lessons: three clear answers (too close: back, near: stand still, far: walk up)."""
import math, numpy as np
from training.arena import *; from training.arena import _unit,NEAR_M,_TOUCH_M
F,B=COMMANDS.index('forward'),COMMANDS.index('backward')
LO,HI=.35,.40   # below LO only backing off is right, above HI only standing still
class ThreeArena(NearFarArena):
    satisfying_reward=.75; steady=.8
    def reset(self):
        super().reset(); r,n=self._rng,self.copies
        self.kind=r.integers(0,3,n); b=r.uniform(-self._BEARING_RAD,self._BEARING_RAD,n)
        d=np.choose(self.kind,[r.uniform(.31,.36,n),r.uniform(.44,.54,n),r.uniform(1.1,1.6,n)]); self.position=d[:,None]*_unit(b)
        c=b+math.pi+r.uniform(-.4,.4,n); v=np.where(self.kind==0,r.uniform(.04,.08,n),r.uniform(0,.02,n)); self.velocity=v[:,None]*_unit(c)
        return self.observe()
    def _judge(self,command,before,was_seen,was_left):
        k=super()._judge(command,before,was_seen,was_left); k[:,0]=self._right; return k   # still teach while touching
    def _reward(self,command,before):
        self._right=np.where(self.kind==2,command==F,((command==B)&(before<HI))|((command==0)&(before>LO)))
        return self._right.astype(float)
class HuntRoom(HuntArena):
    """Same hunt and same score, but inside LO only backing off is paid."""
    def _judge(self,command,before,was_seen,was_left):
        k=super()._judge(command,before,was_seen,was_left); tight=was_seen&(before<LO); k[tight,0]=(command[tight]==B); return k
class HuntClose(HuntArena):
    """Training scenes only: half of the runs start around the waiting border, to practice stopping."""
    def reset(self):
        super().reset(); r,n=self._rng,self.copies; half=r.random(n)<.5
        b=r.uniform(-math.radians(60),math.radians(60),n); d=r.uniform(.40,.85,n)
        self.position=np.where(half[:,None],d[:,None]*_unit(b),self.position); return self.observe()
