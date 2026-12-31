"""What vLLM's scheduler decided while it served: the arrivals, and each step's rows in the model runner's order."""
import contextlib

REASONS = {0: "stop", 1: "length", 2: "abort"}
SAMPLING = ("temperature", "top_p", "top_k", "min_p", "seed", "max_tokens", "min_tokens", "presence_penalty", "frequency_penalty",
            "repetition_penalty", "stop_token_ids", "ignore_eos", "n")


@contextlib.contextmanager
def watch(scheduler, name=lambda r: r):
    """Record a scheduler's decisions while it serves. `name` gives each request's name in the records."""
    records, pending, made = [], {}, 0
    add, plan, update = scheduler.add_request, scheduler.schedule, scheduler.update_from_output

    def add_request(request, *a, **k):
        fresh = request.request_id not in scheduler.requests
        out = add(request, *a, **k)
        if fresh:
            p = request.sampling_params
            records.append({"kind": "arrive", "request": name(request.request_id), "before_step": made, "prompt_len": request.num_prompt_tokens,
                            "sampling": {n: getattr(p, n) for n in SAMPLING},
                            "stops": sorted({*(p.stop_token_ids or ()), p._eos_token_id} - {None}), "held": sorted(p._all_stop_token_ids)})
        return out

    def schedule(*a, **k):
        nonlocal made
        out = plan(*a, **k)
        if out.total_num_scheduled_tokens:  # a schedule of no tokens is not a step
            start = {r.req_id: r.num_computed_tokens for r in out.scheduled_new_reqs}
            start |= zip(out.scheduled_cached_reqs.req_ids, out.scheduled_cached_reqs.num_computed_tokens)
            pending[id(out)], made = (made, start), made + 1
        return out

    def update_from_output(out, ran, *a, **k):
        given = update(out, ran, *a, **k)
        if id(out) in pending:
            step, start = pending.pop(id(out))
            count = out.num_scheduled_tokens
            rows = [r for r in ran.req_ids if count.get(r)]
            assert sorted(rows) == sorted(count), "the runner's rows are not the scheduled requests"
            said = [o for each in (given or {}).values() for o in each.outputs]
            records.append({"kind": "step", "step": step, "T": out.total_num_scheduled_tokens,
                            "rows": [[name(r), start[r], count[r]] for r in rows],
                            "drafted": {name(r): len(d) for r, d in out.scheduled_spec_decode_tokens.items()},
                            "preempted": sorted(map(name, out.preempted_req_ids or ())),
                            "emitted": {name(o.request_id): len(o.new_token_ids) for o in said if o.new_token_ids},
                            "finished": {name(o.request_id): {"reason": REASONS[int(o.finish_reason)]} for o in said if o.finish_reason is not None}})
        return given
    changed = {"add_request": add_request, "schedule": schedule, "update_from_output": update_from_output}
    vars(scheduler).update(changed)
    try:
        yield records
    finally:
        for n in changed:
            del vars(scheduler)[n]
