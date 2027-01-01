"""Network accounting on vLLM: requests start when its gate says so, and nothing else changes.

    gate = TickGate(Tick.of_ms(...), hold_s=60)
    model = VerityVLLM(engine_arguments, room, gate=gate)     # or LLM(..., scheduler_cls=gated(gate))

The gate is accounting's own (`verity.protocols.accounting.network.prover.admission`). vLLM has a setting for the scheduler's
class, so this is vLLM's scheduler with a gate in front: a request stays out of it until its step. The model, its kernels
and its compiled graph are vLLM's. The batches then follow from the releases the attester certified and from the registered
clock, which the program has too. So when a request reached the server is in neither the program's inputs nor its advice.
"""
from verity import hooks


def gated(gate, base=None):
    """vLLM's scheduler behind a gate. `base` is the class vLLM would use: `Scheduler`, or `AsyncScheduler` where it can."""
    if base is None:
        from vllm.v1.core.sched.scheduler import Scheduler as base
    from vllm.v1.core.sched.output import SchedulerOutput

    class Gated(base):
        began, outside = 0, ()

        def admit(self, request):
            self.outside = tuple(r for r in self.outside if r is not request)
            return super().add_request(request)

        def add_request(self, request):
            """vLLM ends a request's own name with eight characters of its own."""
            self.outside = *self.outside, request
            gate.add(request.request_id.rsplit("-", 1)[0], lambda: self.admit(request))

        def schedule(self, *args, **kwargs):
            waiting = lambda: len(self.waiting) + len(self.skipped_waiting)
            if not gate.ready(hooks.StepDue(self.began, len(self.running) + waiting(), waiting(), len(self.finished_req_ids))):
                return SchedulerOutput.make_empty()  # vLLM takes in what came and asks again
            out = super().schedule(*args, **kwargs)
            if out.total_num_scheduled_tokens:
                gate.on(hooks.StepBegan(self.began, tuple(out.num_scheduled_tokens), out.total_num_scheduled_tokens, waiting()))
                self.began += 1
            return out

        def get_num_unfinished_requests(self):
            return super().get_num_unfinished_requests() + len(self.outside)
    return Gated
