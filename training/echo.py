"""Draft: the message also travels back in time, over the last REACH decisions."""
import os, torch
from . import trace_rl as T
from .trace_rl import *
from .trace_rl import _slope, _BORED_CURIOSITY
REACH = int(os.environ.get('REACH', 2)); KEEP = 24
TEACH = T.TEACH

class EchoRL(TraceRL):
    @torch.no_grad()
    def update(self, arena, decisions):
        brain, neurons, half = self.brain, self.brain.neurons, self.brain.half_size
        a = neurons.step_fraction
        matrix = brain.synapses.matrix(); dense = matrix.to_dense() if matrix.is_sparse else matrix
        observation = arena.reset(); v = brain.rest(arena.copies)
        if self.settles: self.alertness, self.usual_reward = self.lessons.get(type(arena), (1.0, 0.0))
        run = {n: [] for n in ("pushes", "influence", "sources", "features", "rewards", "kinds")}
        slopes, rates = [], [neurons.rate(v)]; learned, total = 0, 0.0
        learn_every = max(1, decisions // self.changes_per_run); curiosity = self.curiosity + _BORED_CURIOSITY * self.boredom
        for decision in range(decisions + 1):
            motion, detail = as_drive(observation); ext = torch.zeros_like(v)
            ext[..., brain.regions["motion_input"]] = motion; ext[..., brain.regions["detail_input"]] = detail
            mean = torch.zeros_like(v)
            for _ in range(BRAIN_STEPS):
                v = neurons(v, brain.synapses.current(matrix, rates[-1]) + ext); r = neurons.rate(v)
                slopes.append(_slope(v, r)); rates.append(r); mean += r / BRAIN_STEPS
            run["features"].append(value_features(brain, mean))
            if decision == decisions or decision - learned == learn_every:
                self._learn(run, learned)
                matrix = brain.synapses.matrix(); dense = matrix.to_dense() if matrix.is_sparse else matrix; learned = decision
            if decision == decisions: break
            policy = Categorical(logits=self.readout.logits(mean)); command = policy.sample()
            right = torch.as_tensor(arena.rule()) if TEACH else command
            chosen = torch.nn.functional.one_hot(right, len(COMMANDS)) - policy.probs
            start = torch.zeros_like(v); start[..., self.readout.region] = torch.einsum("bc,csn->bsn", chosen, self.readout.weights) / BRAIN_STEPS
            steps = min(REACH * BRAIN_STEPS, len(slopes)); n = len(slopes)
            pull = torch.zeros_like(v); told = torch.zeros_like(v); push, source = [], []; influence = torch.zeros_like(v)
            for back in range(steps):
                k = n - 1 - back
                heard = told + (start if back < BRAIN_STEPS else 0)      # effect of this step's rate
                influence += heard * rates[k + 1]
                pull = heard * slopes[k] + pull                          # pull already leaked
                p = a * pull; push.append(p); rk = rates[k]; source.append(torch.cat((rk, rk.flip(1)), -1))
                b = p @ dense; told = b[..., :half] + b[..., half:].flip(1); pull = (1 - a) * pull
            while len(push) < REACH * BRAIN_STEPS: push.append(torch.zeros_like(v)); source.append(torch.zeros_like(source[0]))
            run["pushes"].append(torch.stack(push)); run["sources"].append(torch.stack(source)); run["influence"].append(influence)
            if len(run["pushes"]) > KEEP: run["pushes"][-KEEP - 1] = run["sources"][-KEEP - 1] = None
            slopes, rates = slopes[-REACH * BRAIN_STEPS:], rates[-REACH * BRAIN_STEPS - 1:]
            observation, reward = arena.step(command.numpy()); reward = torch.as_tensor(reward, dtype=torch.float32); total += reward.mean().item()
            run["rewards"].append(reward - curiosity * policy.log_prob(command)); run["kinds"].append(torch.as_tensor(arena.kinds, dtype=torch.float32))
        self._judge_results(total / decisions, arena.satisfying_reward); self.lessons[type(arena)] = self.alertness, self.usual_reward
        return total

    def _learn(self, run, start, ratio=None):
        half, synapses, neurons = self.brain.half_size, self.brain.synapses, self.brain.neurons
        features = torch.stack(run["features"]); surprise, credit = self._credit(torch.stack(run["rewards"]), features @ self.value, start)
        value_change = torch.einsum("tb,tbf->f", credit, features[:-1])
        if TEACH: credit = (torch.arange(len(credit)) >= start).float()[:, None].expand_as(credit)
        change = 0; bias_change = 0
        for t in range(max(0, len(credit) - KEEP), len(credit)):
            w = run["pushes"][t] * credit[t][None, :, None, None]
            change = change + w.reshape(-1, half).T @ run["sources"][t].reshape(-1, 2 * half); bias_change = bias_change + w.sum((0, 1, 2))
        size = self._blame_by_kind(run, features, start) if self.judge_neurons else None
        scale = 1 / surprise.numel(); facing = torch.where(synapses.sign == 0, 1.0, synapses.sign * synapses.strength.sign())
        synapses.strength.grad = -scale * change[self.target, self.source] * facing; neurons.bias.grad = -scale * bias_change
        self.optimizer.param_groups[0]["lr"] = self.lr * self.alertness; before = synapses.strength.clone(), neurons.bias.clone(); self.optimizer.step()
        if size is not None:
            synapses.strength.copy_(before[0] + size[self.target] * (synapses.strength - before[0])); neurons.bias.copy_(before[1] + size * (neurons.bias - before[1]))
        self.value.grad = -scale * value_change; self.value_optimizer.step()
