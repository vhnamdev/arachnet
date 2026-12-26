"""Draft: fit the starting strengths of the turning compass (COMPASS=turn).

A ring of 16 columns with cells that hold a direction and two turn cells per column, simulated
without the rest of the brain. Only tracking is fitted: no reward, no lesson, no arena.
The numbers in `core.connectivity` come from 250 steps at rate 0.02 (seed 3), then 450 steps at
rate 0.006 with 96 scenes and three times the weight on the angle (seed 2).
Usage: python experiments/compass_fit.py SEED STEPS
"""
import torch,math,sys,json; torch.set_num_threads(1)
seed=int(sys.argv[1]); steps=int(sys.argv[2]); torch.manual_seed(seed)
N=16; sec=math.tau/N; ang=(torch.arange(N)+.5)*sec
gap=lambda d:(d+math.pi)%math.tau-math.pi
D=gap(ang[:,None]-ang[None,:])            # target minus source
f=1-math.exp(-.04/.2)
init=dict(ee=1.2,ei=.4,ew=.5,s=.5,sw=.4,sh=.4,si=.05,k=1.2,kw=.35,kj=.2,g=.6,go=.4)
P={k:torch.nn.Parameter(torch.tensor(float(v)).log()+.1*torch.randn(())) for k,v in init.items()}
hill=lambda d,w:torch.exp(-.5*(d/w)**2)
def mats():
    p={k:v.exp() for k,v in P.items()}
    Whh=p['ee']*hill(D,p['ew'])-p['ei']
    # Turning left moves the prey to the right: bearing falls.
    WhL=p['s']*hill(gap(D+p['sh']),p['sw'])-p['si']; WhR=p['s']*hill(gap(D-p['sh']),p['sw'])-p['si']
    Wt=p['k']*hill(D,p['kw'])-p['kj']
    return p,Whh,WhL,WhR,Wt
def run(M,b0,turn,seen,amp,jump=None):
    p,Whh,WhL,WhR,Wt=M; B=len(b0); h=l=r=torch.zeros(B,N); b=b0.clone(); out=[];bs=[]
    for t in range(turn.shape[1]):
        w=turn[:,t]; 
        if jump is not None: b=torch.where(jump[1]==t,jump[0],b)
        b=gap(b-w*.04)
        vis=(seen[:,t,None])*amp[:,None]*4*hill(gap(ang-b[:,None]),.3)
        rh,rl,rr=[torch.tanh(torch.relu(x)) for x in(h,l,r)]
        L=1.5*(w/math.radians(30)).clamp(0,1); R=1.5*(-w/math.radians(30)).clamp(0,1); L,R=torch.tanh(L)[:,None],torch.tanh(R)[:,None]
        h=h+f*(rh@Whh.T+rl@WhL.T+rr@WhR.T+vis-h)
        l=l+f*(rh@Wt.T+p['g']*L-p['go']*R-l); r=r+f*(rh@Wt.T+p['g']*R-p['go']*L-r)
        out.append(torch.tanh(torch.relu(h))); bs.append(b)
    return torch.stack(out,1),torch.stack(bs,1)
def scene(B,T=225):
    b0=(torch.rand(B)*2-1)*math.pi; seen=torch.zeros(B,T); seen[:,:25]=1
    v=math.radians(23.5)*(.6+.65*torch.rand(B))*torch.randint(-1,2,(B,)).float()
    turn=v[:,None].repeat(1,T); 
    a=torch.randint(0,100,(B,));n=torch.randint(20,120,(B,)); t=torch.arange(T)
    turn=torch.where((t>=a[:,None])&(t<a[:,None]+n[:,None]),0.,turn)*(1+.1*torch.randn(B,T//5+1).repeat_interleave(5,1)[:,:T])
    again=torch.rand(B)<.3; j=torch.randint(80,150,(B,)); jt=torch.where(again,j,-1); nb=(torch.rand(B)*2-1)*math.pi
    seen=torch.where(again[:,None]&(t>=j[:,None])&(t<j[:,None]+25),1.,seen)
    return b0,turn,seen,.3+.7*torch.rand(B),(nb,jt)
def decode(o):
    x,y=(o*ang.cos()).sum(-1),(o*ang.sin()).sum(-1); return torch.atan2(y,x),o.amax(-1),torch.sqrt(x*x+y*y+1e-8)/(o.sum(-1)+1e-6)
if __name__=="__main__":
    opt=torch.optim.Adam(P.values(),lr=.02)
    for i in range(steps):
        b0,tu,se,am,ju=scene(48); o,b=run(mats(),b0,tu,se,am,ju); d,m,c=decode(o)
        since=torch.zeros_like(b); 
        k=torch.arange(b.shape[1]); ok=(k>=25)&~((k>=ju[1][:,None])&(k<ju[1][:,None]+25)&(ju[1][:,None]>=0))
        e=1-torch.cos(d-b); loss=(e*ok).sum()/ok.sum()*20+((.6-m).clamp(min=0)**2*ok).mean()*5+((.6-c).clamp(min=0)**2).mean()*5+((m-.85).clamp(min=0)**2).mean()*5
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(P.values(),1.); opt.step()
        if i%50==0 or i==steps-1: print(i,round(loss.item(),3),'err deg',round(math.degrees(((gap(d-b).abs()*ok).sum()/ok.sum()).item()),1),flush=True)
    json.dump({k:v.exp().item() for k,v in P.items()},open(f'compass_{seed}.json','w')); print({k:round(v.exp().item(),3) for k,v in P.items()})
