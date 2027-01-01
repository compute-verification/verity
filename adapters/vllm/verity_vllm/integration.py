"""vLLM with its program.

    model = VerityVLLM(dict(model=path, max_model_len=64), Room(requests=8), linear=accounting.BOTH)
    model.program                          # fixed before anything is served
    run = model.serve([Request(prompt, SamplingParams(temperature=0, max_tokens=8))], verifier)
    run.tokens, run.responses
    run.inputs, run.outputs, run.advice    # of the program
    run.materialize(run.kernels()[:3])     # the values at the edges of any kernel calls

    with model.listen() as server:         # vLLM's HTTP server, at server.address
        ...
    server.runs                            # one after another, each a run of the same program

The first argument is vLLM's own engine arguments. `Room` is the most the program holds. `linear` is what the linear layers
compute instead of their product, and `gate` is network accounting's. `verifier(step, answers)` gives a step's fresh words,
where there are any. What the program does not express is refused by name. A run is a `verity_program.execution.Execution`.

vLLM runs here with the kernels `mirror/fixed_order.py` states, on the CPU. A GPU's kernels are not described yet.
"""
import contextlib
import torch
from .errors import Refused
from .mirror import accounting, case, fixed_order, from_torch, model as traced, recurrent
from .mirror.schedule import Notes
from .network import gated
from .mirror.serve import Request, Room, check_all, engine, record, serve, settings


class VerityVLLM:
    def __init__(self, engine_arguments, room, linear=None, gate=None, copies=2):
        """`linear`: what every linear layer of the model's body computes instead of its product (`mirror.accounting.Linear`).
        `gate`: network accounting's gate on starting requests (`network.gated`).
        `copies`: vLLM keeps a copy of the cache every so many steps, to replay from."""
        self.room, self.linear, self.copies = room, linear, copies
        fixed_order.install()
        if linear:
            accounting.install(linear)
            engine_arguments = {**engine_arguments, "quantization": "verity"}
        if gate:
            if room.leave or gate.token_ns:
                raise Refused("setting-mismatch", "releases with requests that leave, or a clock that counts tokens, is not expressed")
            engine_arguments = {**engine_arguments, "scheduler_cls": gated(gate)}
        self.gate, self.llm = gate, engine(engine_arguments)
        self.core = self.llm.engine_core.engine_core
        self.model, = self.llm.apply_model(lambda m: m)
        self.settings = settings(self.llm, len(traced.attentions(self.model)), room)
        if gate:
            self.settings["tick"] = [gate.tick.sat_us, gate.tick.free_us]
        self.config = case.config(self.settings)
        if linear and (self.config.prefix or self.config.spec or self.config.logprobs):
            raise Refused("setting-mismatch", "accounting with prefix caching, drafts or log probabilities is not expressed")
        if linear and traced.two_routes(self.model):
            raise Refused("setting-mismatch", "accounting with an attention that multiplies its cached entries again is not expressed")
        if linear and any(map(recurrent.is_state, traced.attentions(self.model))):
            raise Refused("setting-mismatch", "accounting with layers that keep a state is not expressed")
        with torch.random.fork_rng(devices=[]):  # vLLM samples from the same generator
            traces = traced.export(self.model, self.config.positions)
        self.fresh = [m.verity_fresh for m in self.model.modules() if hasattr(m, "verity_fresh")][:1]  # every layer's
        self.mirror = from_torch.Model(self.config.positions, *traces)
        self.stored = self.mirror.numbers.astype("<u4")
        self.program = from_torch.serving(self.config, self.mirror)

    def answers(self, tokens):
        """What the layers left in the pass just made: the answers there is one of, then each token's."""
        once, each = ([getattr(m, name) for m, name, many in self.model.verity_answers if many == kind] for kind in (False, True))
        flat = lambda ts: from_torch.bits(torch.cat(ts)).tolist() if ts else []
        return flat([a.reshape(-1) for a in once]), flat([torch.cat([a[t].reshape(-1) for a in each]) for t in range(tokens)] if each else [])

    @contextlib.contextmanager
    def running(self, verifier=None):
        """One run of the program: what the engine serves inside. It yields the notes taken, whose `finish()` gives the `Run`."""
        told, kept, passes, notes = [], {}, fixed_order.watch(self.model), Notes()
        forward = self.model.forward

        def step(*args, **kwargs):
            """vLLM's one pass in a step. Its schedule is fixed by now."""
            t = len(told)
            asked = [int(x) for x in verifier(t, (told[-1]["answers"], told[-1]["said"]) if told else None)] if self.fresh else []
            for fresh in self.fresh:
                fresh.copy_(torch.tensor(asked))
            fixed_order.KEPT = {} if t % self.copies == 0 or notes.found else None
            try:
                out = forward(*args, **kwargs)
                if fixed_order.KEPT is not None:
                    kept[t] = fixed_order.KEPT
            finally:
                fixed_order.KEPT = None
            answers, said = self.answers(len(out))
            told.append({"challenge": asked, "answers": answers, "said": said})
            return out

        def finish():
            run = record(notes, self.settings, self.room, passes)
            if self.gate:  # the attester's releases, in its order, which is the order they were admitted in
                run["released"] = [self.gate.tick.close(self.gate.buckets[n]) for n in range(len(run["prompts"]))]
            if self.linear:
                m = self.mirror
                run["accounting"] = {"blank": [m.challenge, m.said * self.config.budget], "answers": m.answers, "steps": told}
            return Run(self, run, kept)
        self.model.forward, notes.finish = step, finish
        try:
            with notes.of(self.core):
                yield notes
        finally:  # the model as vLLM made it, for replay
            del self.model.forward, self.model.compute_logits

    def serve(self, requests, verifier=None):
        """Serve requests given here, and wait for them all."""
        check_all(requests, self.room)
        with self.running(verifier) as notes:
            serve(self.llm, requests)
        return notes.finish()

    def listen(self, verifier=None, port=0, **options):
        """vLLM's own HTTP server on this engine, as a context: `server.address`, and after it `server.runs`."""
        from .mirror.live import Server
        return Server(self, verifier, port, options)


class Run:
    def __init__(self, model, recorded, kept):
        self.model, self.recorded, self.kept = model, recorded, kept
        self.steps = case.load(recorded)[1]
        self.case = case.with_model(recorded, model.stored.tolist())
        self.tokens = recorded["outputs"]
        self.inputs, self.outputs, self.advice = (self.case[k] for k in ("inputs", "outputs", "advice"))

    @property
    def responses(self):
        """For each step, what the layers answered: once in the step, then for each of its tokens."""
        return [(s["answers"], s["said"]) for s in self.recorded.get("accounting", {"steps": []})["steps"]]

    def kernels(self, name=""):
        """Every kernel call of the run, or those of operations with this in their name."""
        body, out = self.model.mirror.body, []
        each, first = ([where for where, k in body.launches(p) if name in from_torch.op_name(k.node)] for p in (body.parts, body.first))
        for t, step in enumerate(self.steps):
            out += [(("step", t), *where) for where in first]
            for row, (_, _, tokens) in enumerate(step["rows"]):
                out += [(("step", t), ("row", row), ("token", i), *where) for i in range(tokens) for where in each]
        return out

    def materialize(self, calls):
        """The values at the edges of these kernel calls. vLLM's kernels make them again, token by token, from the closest copy of
        the cache."""
        mirror, made, self.replayed = self.model.mirror, {}, 0
        late, early = (dict(mirror.body.launches(p)) for p in (mirror.body.parts, mirror.body.first))
        tokens = {c[:3] if c[1][0] == "row" else c[:1] for c in calls}
        for at in sorted(tokens):
            (_, t), row, i = (*at, ("row", 0), ("token", 0))[:3]
            made[at] = self.token(t, row[1], i[1])
        out = []
        for c in calls:
            at = c[:3] if c[1][0] == "row" else c[:1]
            values, counts = made[at]
            out.append((late if len(at) == 3 else early)[c[len(at):]].ports(values, counts))
        return out

    def token(self, t, row, i):
        """Compute one token again, with those of its request that the closest copy of the cache lacks before it. Returns every
        value of its trace, and the entries each cache has in use."""
        who, start, n = self.steps[t]["rows"][row]
        assert i < n
        index = [a["request"] for a in case.load(self.recorded)[0]].index(who)
        known, made, copy = self.recorded["prompts"][index] + self.tokens[index], {}, (0, traced.empty(self.model.model))
        layers, mirror = traced.attentions(self.model.model), self.model.mirror
        for s in range(t + 1):
            for r, (other, first, count) in enumerate(self.steps[s]["rows"]):
                if other == who:
                    made |= dict.fromkeys(range(first, first + count), (s, count > 1))
                    # vLLM's own attention is copied. A model with other layers is computed from the request's start.
                    if s < t and first + count <= start + i and set(layers) <= set(self.kept.get(s, {}).get(r, ())):
                        copy = first + count, [self.kept[s][r][m] for m in layers]
        first = min(made)
        if copy[0] < first:  # it started with entries that another request computed, so they are in the copy of its first step
            s = made[first][0]
            r, (_, begin, count) = next((r, row) for r, row in enumerate(self.steps[s]["rows"]) if row[0] == who)
            if any(self.kept[s][r][m][0].shape[1] < begin + count for m in layers):
                raise Refused("setting-mismatch", "replay from another request's entries, in a layer with a sliding window")
            copy = first, [[x[:, -first:] for x in self.kept[s][r][m]] for m in layers]
        at, caches = copy
        with torch.no_grad(), fixed_order.ordered():
            for at in range(at, start + i + 1):
                s, several = made[at]
                trace = mirror.prompt if several and mirror.prompt else mirror.body
                caches = traced.older(self.model.model, caches, self.model.config.positions)
                fresh = torch.tensor(self.recorded["accounting"]["steps"][s]["challenge"], dtype=torch.int32) if self.model.fresh else ()
                values = trace.run([torch.tensor([known[at]]), torch.tensor([at]), *(c for pair in caches for c in pair)], fresh)
                caches = iter(trace.made[1:len(trace.given) - 1])
                caches = [[values[next(caches)] for _ in traced.entry(m)] for m in layers]
                self.replayed += 1
        return values, [min(at + 1, room) for room in sorted(set(mirror.rooms.values()), reverse=True)]
