"""What one run asked of vLLM's engine and what its scheduler decided, taken down as it serves. Every way of serving goes
through the engine's scheduler, so this is the same for requests given in Python and over HTTP."""
import contextlib
from . import fixed_order

REASONS = {0: "stop", 1: "length", 2: "abort"}
SAMPLING = ("temperature", "top_p", "top_k", "min_p", "seed", "max_tokens", "min_tokens", "presence_penalty", "frequency_penalty",
            "repetition_penalty", "stop_token_ids", "ignore_eos", "n")


class Notes:
    """A request is known by its place in the order of arrival: r0, r1, ..."""
    def __init__(self):
        self.records, self.steps = [], 0
        self.found = False  # whether a request of this step starts with entries that another computed
        self.requests, self.outputs, self.likely, self.noise = [], [], [], []

    @contextlib.contextmanager
    def of(self, core):
        """Take notes of an engine that has nothing left to do, from a state like a new one's."""
        scheduler, pending, place = core.scheduler, {}, {}
        assert not scheduler.has_unfinished_requests()
        while scheduler.has_requests():  # the runner has yet to hear that the last requests finished
            core.step()
        assert scheduler.reset_prefix_cache()
        fixed_order.NOISE.clear()
        # Behind a gate, a request arrives when the gate admits it.
        adding = "admit" if hasattr(scheduler, "admit") else "add_request"
        add, plan, update, drop = getattr(scheduler, adding), scheduler.schedule, scheduler.update_from_output, scheduler.finish_requests

        def add_request(request, *a, **k):
            fresh = request.request_id not in scheduler.requests
            out = add(request, *a, **k)
            if fresh:
                p = request.sampling_params
                place[request.request_id] = len(place)
                self.requests.append((list(request.prompt_token_ids), p)), self.outputs.append([]), self.likely.append([])
                self.records.append({
                    "kind": "arrive", "request": f"r{place[request.request_id]}", "before_step": self.steps,
                    "prompt_len": request.num_prompt_tokens, "sampling": {n: getattr(p, n) for n in SAMPLING},
                    "stops": sorted({*(p.stop_token_ids or ()), p._eos_token_id} - {None}), "held": sorted(p._all_stop_token_ids)})
            return out

        def schedule(*a, **k):
            out = plan(*a, **k)
            if out.total_num_scheduled_tokens:  # a schedule of no tokens is not a step
                start = {r.req_id: r.num_computed_tokens for r in out.scheduled_new_reqs}
                self.found = any(start.values())
                start |= zip(out.scheduled_cached_reqs.req_ids, out.scheduled_cached_reqs.num_computed_tokens)
                pending[id(out)], self.steps = (self.steps, start), self.steps + 1
            return out

        def update_from_output(out, ran, *a, **k):
            given = update(out, ran, *a, **k)
            if id(out) in pending:
                step, start = pending.pop(id(out))
                count, name = out.num_scheduled_tokens, lambda r: f"r{place[r]}"
                rows = [r for r in ran.req_ids if count.get(r)]
                assert sorted(rows) == sorted(count), "the runner's rows are not the scheduled requests"
                said = [o for each in (given or {}).values() for o in each.outputs]
                self.noise.append(fixed_order.NOISE[-1] if fixed_order.NOISE else None)  # None: every row greedy
                fixed_order.NOISE.clear()
                for o in said:
                    self.outputs[place[o.request_id]] += o.new_token_ids
                    if o.new_logprobs is not None:
                        self.likely[place[o.request_id]] += map(likely, *o.new_logprobs[:3])
                self.records.append({
                    "kind": "step", "step": step, "T": out.total_num_scheduled_tokens, "rows": [[name(r), start[r], count[r]] for r in rows],
                    "drafted": {name(r): len(d) for r, d in out.scheduled_spec_decode_tokens.items()},
                    "preempted": sorted(map(name, out.preempted_req_ids or ())),
                    "emitted": {name(o.request_id): len(o.new_token_ids) for o in said if o.new_token_ids},
                    "finished": {name(o.request_id): {"reason": REASONS[int(o.finish_reason)]} for o in said if o.finish_reason is not None}})
            return given

        def finish_requests(*a, **k):
            assert not pending, "a request left in the middle of a step"
            out = drop(*a, **k)
            self.records += [{"kind": "leave", "request": f"r{place[r.request_id]}", "before_step": self.steps} for r in out]
            return out
        changed = {adding: add_request, "schedule": schedule, "update_from_output": update_from_output,
                   "finish_requests": finish_requests}
        vars(scheduler).update(changed)
        try:
            yield self
        finally:
            for n in changed:
                del vars(scheduler)[n]


def likely(tokens, values, rank):
    """A sample's log probabilities by rank, its own token first among equals. vLLM gives that token first, then the likeliest."""
    mine, by = int(tokens[0]), {int(tokens[0]): (int(rank), float(values[0]))}
    by |= {int(t): (k, float(v)) for k, (t, v) in enumerate(zip(tokens[1:], values[1:]), 1)}
    return [[t, by[t][1], by[t][0]] for t in sorted(by, key=lambda t: (by[t][0], t != mine))]
