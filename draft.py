import sys, json, os
import experiments.brain_rl as X
X.CHECKPOINTS = 6; X.SCENES = 500
tag, method, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
for r in X.run(("hunt", "spider", method, seed, 999_001, os.environ.get("TEACH", "mixed"), 96, 192)):
    print(json.dumps(dict(tag=tag, **r)), flush=True)
