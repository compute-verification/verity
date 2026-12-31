"""vLLM with its program.

    model = VerityVLLM(settings, accounting=[ForcedReads(), ForcedMatmul()])
    model.program                          # fixed before anything is served, from the settings alone
    run = model.serve(requests, challenge) # challenge(step) is asked once the step's schedule is fixed
    run.outputs, run.responses, run.advice
    run.replay(part)                       # one part's program, inputs and outputs, computed again

A part is a named call in the program: [("step", 2), ("row", 0), ("token", 1), ("forced matmul", 5)] is the sixth forced
multiply of the second token in the first row of step 2, and [("step", 2), ("forced read", 7)] is that step's eighth block.
It is computed again from the closest copy of the cache that vLLM kept, not from the start.

Settings are those of a scenario in `record.py`, with `requests`, the most the program has room for.
"""
import contextlib, dataclasses
import numpy as np
import torch
import accounting as protocols, case, fixed_order, from_torch, model as traced, record


def bits(t):
    return t.detach().float().contiguous().numpy().view(np.uint32).ravel().tolist()


@dataclasses.dataclass
class Part:
    program: bytes
    inputs: list
    outputs: list
    answered: list  # what the run answered for this part: the end of `outputs`, if it told the truth


class VerityVLLM:
    def __init__(self, settings, accounting=(), copies=2):
        """`copies`: vLLM keeps a copy of the cache every so many steps, to replay from."""
        self.settings, self.accounting, self.copies = settings, list(accounting), copies
        self.llm = record.engine(settings)
        self.model, = self.llm.apply_model(lambda m: m)
        self.config = case.config(record.settings(settings, settings["requests"]))
        sites = protocols.sites(self.model)
        for p in self.accounting:
            p.attach(sites)
        self.mirror = self.trace()
        self.stored = self.mirror.numbers.astype("<u4")
        self.program = from_torch.serving(self.config, self.mirror)

    def trace(self):
        traces, c = traced.export(self.model, self.config.positions), self.config
        if not self.accounting:
            return from_torch.Model(c.positions, *traces)
        return protocols.Accounted(c.positions, *traces, accounting=self.accounting)

    def begin(self, challenge):
        """Give each protocol its words, and collect what it answers before the layers run."""
        answers, at = [], 0
        for p in self.accounting:
            answers += p.begin(challenge[at:at + p.challenge])
            at += p.challenge
        return answers

    def end(self):
        for p in self.accounting:
            p.end()

    def serve(self, requests, challenge=None):
        """Requests are (prompt, most tokens to make, the step it arrives before)."""
        told, kept, forward = [], {}, self.model.forward

        def step(*args, **kwargs):
            """vLLM's one pass in a step. Its schedule is fixed by now."""
            t = len(told)
            asked = [int(x) for x in challenge(t)] if self.accounting else []
            answers = self.begin(asked)
            fixed_order.ANSWERS.clear()
            fixed_order.KEPT = {} if t % self.copies == 0 else None
            out = forward(*args, **kwargs)
            said = torch.cat(fixed_order.ANSWERS, 1) if fixed_order.ANSWERS else torch.zeros(len(out), 0)
            if fixed_order.KEPT is not None:
                kept[t] = fixed_order.KEPT
            fixed_order.KEPT = None
            self.end()
            told.append({"challenge": asked, "answers": answers, "said": bits(said)})
            return out
        self.model.forward = step
        try:
            sc = {**self.settings, "reqs": [(len(p), n, at) for p, n, at in requests], "repeat": {k: p for k, (p, _, _) in enumerate(requests)}}
            run = record.serve(self.llm, sc)
        finally:
            vars(self.model).pop("forward", None), vars(self.model).pop("compute_logits", None)
        run["requests"] = self.settings["requests"]
        if self.accounting:
            m = self.mirror
            run["accounting"] = {"blank": [m.challenge, m.said * self.config.budget], "answers": m.answers, "steps": told}
        return Run(self, run, kept)


class Run:
    def __init__(self, model, recorded, kept):
        self.model, self.recorded, self.kept = model, recorded, kept
        self.steps = case.load(recorded)[1]
        self.case = case.with_model(recorded, model.stored.tolist())
        self.outputs, self.advice = recorded["outputs"], self.case["advice"]

    @property
    def responses(self):
        """For each step, what the protocols answered: the reads' digests, then each token's masked products."""
        return [(s["answers"], s["said"]) for s in self.recorded.get("accounting", {"steps": []})["steps"]]

    def replay(self, part):
        (_, t), *where = part
        self.replayed = 0  # tokens computed again
        name, k = where.pop()
        challenge = lambda t: self.recorded["accounting"]["steps"][t]["challenge"]
        p, = [p for p in self.model.accounting if p.name == name]
        if not where:
            answers, at = self.model.begin(challenge(t)), self.offset(p, "answers")
            inputs, outputs = p.part(k, challenge(t)[self.offset(p):][:p.challenge], answers[at:])
            told = p.answer(k, self.responses[t][0][at:])
        else:
            with self.watched(p) as seen:
                self.token(t, *(i for _, i in where), challenge)
            inputs, outputs = p.part(seen[k])
            row, token = (i for _, i in where)
            before = sum(n for _, _, n in self.steps[t]["rows"][:row]) + token
            told = p.answer(k, self.responses[t][1][before * self.model.mirror.said:])
        self.model.end()
        return Part(case.part(from_torch.FAMILY, self.model.program, name, len(inputs), len(outputs)), inputs, outputs, told)

    def offset(self, p, of="challenge"):
        before = self.model.accounting[:self.model.accounting.index(p)]
        return sum(getattr(q, of) for q in before)

    @contextlib.contextmanager
    def watched(self, p):
        p.seen = []
        try:
            yield p.seen
        finally:
            p.seen = None

    def token(self, t, row, i, challenge):
        """Compute one token again, with those of its request that the closest copy of the cache lacks before it."""
        who, start, n = self.steps[t]["rows"][row]
        assert i < n
        index = [a["request"] for a in case.load(self.recorded)[0]].index(who)
        known, made, copy = self.recorded["prompts"][index] + self.outputs[index], {}, (0, traced.empty(self.model.model))
        layers = traced.attentions(self.model.model)
        for s in range(t + 1):
            for r, (other, first, count) in enumerate(self.steps[s]["rows"]):
                if other == who:
                    made |= dict.fromkeys(range(first, first + count), s)
                    if s in self.kept and first + count <= start + i and s < t:
                        copy = first + count, [self.kept[s][r][m] for m in layers]
        at, caches = copy
        one = traced.OneToken(self.model.model)
        with torch.no_grad(), fixed_order.ordered():
            for at in range(at, start + i + 1):
                self.model.begin(challenge(made[at]))
                for p in self.model.accounting:  # only the last token's calls are asked for
                    if getattr(p, "seen", None) is not None:
                        p.seen.clear()
                _, caches, _ = one(torch.tensor([known[at]]), torch.tensor([at]), caches)
        self.replayed = at - copy[0] + 1
