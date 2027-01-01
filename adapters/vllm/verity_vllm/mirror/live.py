"""vLLM's own HTTP server on an engine in this process, so that requests arrive when clients send them.

vLLM's server talks to its engine through a client. `Client` is one for the engine `VerityVLLM` holds, which runs in a
thread here and not in a process of its own. The routes, the templates and the tokenizer are vLLM's.

A program holds so many requests and steps. Before a request that might not fit, the engine finishes what it has and a new
run begins, of the same program with an empty cache. A request the program does not express gets an error and never
reaches the engine.

When a client goes away, or a stop string ends a reply, the request leaves before the engine's next step. A program made
without room for that (`Room.leave`) has the engine finish the request.
"""
import asyncio, collections, contextlib, queue, socket, threading, types
from ..errors import Refused
from .serve import check, check_stops


class Client:
    """What `AsyncLLM` asks of its engine. The rest of vLLM's client, such as sleep and LoRA, is not here."""
    engine_ranks_managed = [0]

    def __init__(self, model, challenge):
        self.model, self.core, self.challenge = model, model.core, challenge
        self.loop, self.outputs = asyncio.get_running_loop(), asyncio.Queue()
        self.inbox, self.waiting, self.closing = queue.Queue(), collections.deque(), False
        self.resources = types.SimpleNamespace(engine_dead=False)
        self.runs = []
        self.thread = threading.Thread(target=self.work, name="engine", daemon=True)
        self.thread.start()

    async def get_supported_tasks_async(self):
        return self.core.get_supported_tasks()

    async def add_request_async(self, request):
        from vllm.exceptions import VLLMValidationError
        p, room = request.sampling_params, self.model.room
        try:
            if p is None or request.mm_features or request.prompt_embeds is not None or request.lora_request:
                raise Refused("setting-mismatch", "only prompts of tokens are expressed")
            check(p, room)
            check_stops(p, room)
            if self.most(len(request.prompt_token_ids), p) > room.steps:
                raise Refused("advice-malformed", f"it may take more than the {room.steps} steps the program has room for")
        except Refused as e:
            raise VLLMValidationError(str(e)) from e
        self.inbox.put(request)

    async def abort_requests_async(self, ids):
        self.inbox.put(list(ids))

    async def get_output_async(self):
        out = await self.outputs.get()
        if isinstance(out, Exception):
            raise out
        return out

    async def reset_mm_cache_async(self):
        self.core.reset_mm_cache()

    def dp_engines_running(self):
        return False

    def shutdown(self, timeout=None):
        """Finish what was asked, and the last run."""
        self.closing = True
        self.inbox.put(None)
        self.thread.join(timeout)

    def most(self, prompt, p):
        """The most steps a request takes once it is the oldest. vLLM serves the oldest first and never preempts it, so
        requests together take no more than the sum. It may have been preempted before, and compute its tokens again."""
        c = self.model.config
        chunk = min(c.budget, c.threshold or c.budget)
        return -(-(prompt + p.max_tokens) // chunk) + p.max_tokens

    def take(self, wait):
        with contextlib.suppress(queue.Empty):
            while True:
                said = self.inbox.get(block=wait)
                wait = False
                if isinstance(said, list):  # these leave. Those that have finished are not known any more
                    self.waiting = collections.deque(r for r in self.waiting if r.request_id not in said)
                    if self.model.room.leave:
                        self.core.abort_requests(said)
                elif said is not None:
                    self.waiting.append(said)

    def tell(self, out):
        self.loop.call_soon_threadsafe(self.outputs.put_nowait, out)

    def work(self):
        from vllm.v1.engine import EngineCoreOutputs
        try:
            while True:
                while not self.waiting and not self.closing:
                    self.take(wait=True)
                self.take(wait=False)
                if not self.waiting:
                    return
                with self.model.running(self.challenge) as notes:
                    self.run(notes)
                self.runs.append(notes.finish())
        except Exception as e:  # the server stops, and `Server` raises it
            self.resources.engine_dead, self.failed = True, e
            self.tell(e)

    failed = None

    def run(self, notes):
        """Serve until the program might have no room for the next request, or the server closes."""
        room, scheduler, bound = self.model.room, self.core.scheduler, {}
        while True:
            self.take(wait=not self.waiting and not scheduler.has_unfinished_requests() and not self.closing)
            bound = {i: n for i, n in bound.items() if i in scheduler.requests}
            while self.waiting:
                request = self.waiting[0]
                most = self.most(len(request.prompt_token_ids), request.sampling_params)
                if len(notes.requests) == room.requests or notes.steps + sum(bound.values()) + most > room.steps:
                    break
                bound[self.waiting.popleft().request_id] = most
                self.core.add_request(*self.core.preprocess_add_request(request))
            if not scheduler.has_unfinished_requests():
                if self.waiting or self.closing:
                    return
                continue
            given, ran = self.core.step_fn()
            self.core.post_step(ran)
            for out in (given or {}).values():
                self.tell(out)


class Server:
    def __init__(self, model, challenge, port, options):
        self.model, self.challenge, self.options = model, challenge, options
        self.socket = socket.create_server(("127.0.0.1", port))
        self.address = "http://127.0.0.1:%d" % self.socket.getsockname()[1]
        self.ready, self.client, self.failed = threading.Event(), None, None

    @property
    def runs(self):
        return self.client.runs

    def __enter__(self):
        self.thread = threading.Thread(target=self.host, name="http", daemon=True)
        self.thread.start()
        self.ready.wait()
        if self.failed:
            raise self.failed
        return self

    def __exit__(self, *_):
        """Stop listening, once every request is answered."""
        self.http.should_exit = True
        self.thread.join()
        for failed in (self.failed, self.client.failed):
            if failed:
                raise failed

    def host(self):
        try:
            asyncio.run(self.listen())
        except Exception as e:
            self.failed = e
        finally:
            self.ready.set()

    async def listen(self):
        import uvicorn
        from vllm.entrypoints.launchers.api_server.app_state import init_app_state
        from vllm.entrypoints.launchers.app import build_app
        from vllm.entrypoints.launchers.cli_args import make_arg_parser
        from vllm.utils.argparse_utils import FlexibleArgumentParser
        from vllm.v1.engine.async_llm import AsyncLLM
        from vllm.v1.engine.core_client import EngineCoreClient
        config = self.model.llm.vllm_config
        args = make_arg_parser(FlexibleArgumentParser()).parse_args(["--model", config.model_config.model])
        vars(args).update(self.options)
        self.client, make = Client(self.model, self.challenge), EngineCoreClient.make_async_mp_client
        EngineCoreClient.make_async_mp_client = staticmethod(lambda *_, **__: self.client)
        try:
            engine = AsyncLLM(config, type(self.core_executor()), log_stats=False, log_requests=False)
        finally:
            EngineCoreClient.make_async_mp_client = staticmethod(make)
        tasks = await engine.get_supported_tasks()
        app = build_app(args, tasks, config.model_config)
        await init_app_state(engine, app.state, args, tasks)
        self.http = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        serving = asyncio.create_task(self.http.serve(sockets=[self.socket]))
        while not self.http.started and not serving.done():
            await asyncio.sleep(0.01)
        self.ready.set()
        await serving
        await asyncio.to_thread(self.client.shutdown)
        engine.shutdown()

    def core_executor(self):
        return self.model.core.model_executor
