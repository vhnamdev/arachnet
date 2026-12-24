import sys, json, os, torch
import experiments.brain_rl as X
B = int(os.environ.get('BATCHES', 192)); X.CHECKPOINTS = B // 32; X.SCENES = 500
ENT, LR = float(os.environ.get('ENT', .01)), float(os.environ.get('LR', 3e-3))
X.METHODS["ppo_gru"] = lambda b: X.PPOGRU(b, entropy=ENT, lr=LR)
X.METHODS["ppo"] = lambda b: X.PPO(b, entropy=ENT, lr=LR)
if {"LR", "CUR", "MSG"} & set(os.environ): X.METHODS["arachnet"] = lambda b: X.TraceRL(b, lr=LR, curiosity=float(os.environ.get("CUR", .03)), message_decisions=int(os.environ.get("MSG", 2)))
KEPT = []; make = X.SteadyCopy
X.SteadyCopy = lambda net: (KEPT.append(make(net)), KEPT[-1])[1]
tag, method, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
if "LES" in os.environ:
    X.LESSONS = {n: X.LESSONS[n] for n in os.environ["LES"].split(",")}
if os.environ.get("PRAC") == "off": X.PRACTICE.pop("lost_prey")
for r in X.run((list(X.LESSONS)[-1], os.environ.get('WIRE', 'spider'), method, seed, 999_001, "mixed", 96, B)):
    print(json.dumps(dict(tag=tag, **r)), flush=True)
torch.save(KEPT[0].network.state_dict(), f'net_{tag}_{method}_{seed}.pt')
