"""vLLM with its program.

    model = VerityVLLM(dict(model=path, max_model_len=64), Room(requests=8), accounting=[ForcedReads(), ForcedMatmul()])
    model.program                          # fixed before anything is served
    run = model.serve([Request(prompt, SamplingParams(temperature=0, max_tokens=8))], challenge)
    run.outputs, run.responses, run.advice
    run.replay(part)                       # one part's program, inputs and outputs, computed again

    with model.listen() as server:         # vLLM's HTTP server, at server.address
        ...
    server.runs                            # one after another, each a run of the same program

The first argument is vLLM's own engine arguments. `Room` is the most the program holds. `challenge(step)` is asked once the
step's schedule is fixed, and only with accounting. What the program does not express is refused by name.

A part is a named call in the program: [("step", 2), ("row", 0), ("token", 1), ("forced matmul", 5)] is the sixth forced
multiply of the second token in the first row of step 2, and [("step", 2), ("forced read", 7)] is that step's eighth block.
It is computed again from the closest copy of the cache that vLLM kept, not from the start.

vLLM runs here with the kernels `mirror/fixed_order.py` states, on the CPU. A GPU's kernels are not described yet.
"""
import contextlib, dataclasses
import numpy as np
import torch
from .errors import Refused
from .mirror import accounting as protocols, case, fixed_order, from_torch, model as traced, recurrent
from .mirror.schedule import Notes
from .mirror.serve import Request, Room, check_all, engine, record, serve, settings


def bits(t):
    return t.detach().float().contiguous().numpy().view(np.uint32).ravel().tolist()


@dataclasses.dataclass
class Part:
    program: bytes
    inputs: list
    outputs: list
    answered: list  # what the run answered for this part: the end of `outputs`, if it told the truth


class VerityVLLM:
    def __init__(self, engine_arguments, room, accounting=(), copies=2):
        """`copies`: vLLM keeps a copy of the cache every so many steps, to replay from."""
        self.room, self.accounting, self.copies = room, list(accounting), copies
        fixed_order.install()
        self.llm = engine(engine_arguments)
        self.core = self.llm.engine_core.engine_core
        self.model, = self.llm.apply_model(lambda m: m)
        self.settings = settings(self.llm, len(traced.attentions(self.model)), room)
        self.config = case.config(self.settings)
        if self.accounting and (self.config.prefix or self.config.spec or self.config.logprobs):
            raise Refused("setting-mismatch", "accounting with prefix caching, drafts or log probabilities is not expressed")
        if self.accounting and traced.two_routes(self.model):
            raise Refused("setting-mismatch", "accounting with an attention that multiplies its cached entries again is not expressed")
        if self.accounting and any(map(recurrent.is_state, traced.attentions(self.model))):
            raise Refused("setting-mismatch", "accounting with layers that keep a state is not expressed")
        sites = protocols.sites(self.model)
        for p in self.accounting:
            p.attach(sites)
        with torch.random.fork_rng(devices=[]):  # vLLM samples from the same generator
            traces = traced.export(self.model, self.config.positions)
        self.mirror = (protocols.Accounted(self.config.positions, *traces, accounting=self.accounting) if self.accounting
                       else from_torch.Model(self.config.positions, *traces))
        self.stored = self.mirror.numbers.astype("<u4")
        self.program = from_torch.serving(self.config, self.mirror)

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

    @contextlib.contextmanager
    def running(self, challenge=None):
        """One run of the program: what the engine serves inside. It yields the notes taken, whose `finish()` gives the `Run`."""
        told, kept, passes, notes = [], {}, fixed_order.watch(self.model), Notes()
        forward = self.model.forward

        def step(*args, **kwargs):
            """vLLM's one pass in a step. Its schedule is fixed by now."""
            t = len(told)
            asked = [int(x) for x in challenge(t)] if self.accounting else []
            answers = self.begin(asked)
            fixed_order.ANSWERS.clear()
            fixed_order.KEPT = {} if t % self.copies == 0 else None
            try:
                out = forward(*args, **kwargs)
                if fixed_order.KEPT is not None:
                    kept[t] = fixed_order.KEPT
            finally:
                fixed_order.KEPT = None
                self.end()
            said = torch.cat(fixed_order.ANSWERS, 1) if fixed_order.ANSWERS else torch.zeros(len(out), 0)
            told.append({"challenge": asked, "answers": answers, "said": bits(said)})
            return out

        def finish():
            run = record(notes, self.settings, self.room, passes)
            if self.accounting:
                m = self.mirror
                run["accounting"] = {"blank": [m.challenge, m.said * self.config.budget], "answers": m.answers, "steps": told}
            return Run(self, run, kept)
        self.model.forward, notes.finish = step, finish
        try:
            with notes.of(self.core):
                yield notes
        finally:  # the model as vLLM made it, for replay
            del self.model.forward, self.model.compute_logits

    def serve(self, requests, challenge=None):
        """Serve requests given here, and wait for them all."""
        check_all(requests, self.room)
        with self.running(challenge) as notes:
            serve(self.llm, requests)
        return notes.finish()

    def listen(self, challenge=None, port=0, **options):
        """vLLM's own HTTP server on this engine, as a context: `server.address`, and after it `server.runs`."""
        from .mirror.live import Server
        return Server(self, challenge, port, options)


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
            told = p.answer(seen, k, self.responses[t][1][before * self.model.mirror.said:])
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
                    made |= dict.fromkeys(range(first, first + count), (s, count > 1))
                    # vLLM's own attention is copied. A model with other layers is computed from the request's start.
                    if s < t and first + count <= start + i and set(layers) <= set(self.kept.get(s, {}).get(r, ())):
                        copy = first + count, [self.kept[s][r][m] for m in layers]
        at, caches = copy
        two = traced.two_routes(self.model.model)
        with torch.no_grad(), fixed_order.ordered():
            for at in range(at, start + i + 1):
                s, several = made[at]
                self.model.begin(challenge(s))
                for p in self.model.accounting:  # only the last token's calls are asked for
                    if getattr(p, "seen", None) is not None:
                        p.seen.clear()
                one = traced.OneToken(self.model.model, two and several)
                _, caches, _ = one(torch.tensor([known[at]]), torch.tensor([at]), traced.older(self.model.model, caches, self.model.config.positions))
        self.replayed = at - copy[0] + 1
