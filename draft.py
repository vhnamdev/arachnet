import sys, json, os
import experiments.brain_rl as X
B = int(os.environ.get('BATCHES', 192)); X.CHECKPOINTS = B // 32; X.SCENES = 500
KEPT = []; make = X.SteadyCopy
X.SteadyCopy = lambda net: (KEPT.append(net), make(net))[1]
tag, method, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
for r in X.run(("hunt", "spider", method, seed, 999_001, "mixed", 96, B)):
    print(json.dumps(dict(tag=tag, **r)), flush=True)
import torch
net = KEPT[0]
torch.save(net.state_dict(), f'net_{tag}_{method}_{seed}.pt')
if getattr(getattr(net, 'neurons', None), 'learns_speed', False):
    tau = -net.dt / torch.log1p(-net.neurons.step_fraction.detach())
    print(tag, seed, {n: [round(float(x), 3) for x in tau[r].quantile(torch.tensor([0, .25, .5, .75, 1.]))] for n, r in net.regions.items()}, file=open('../tau.txt', 'a'))
