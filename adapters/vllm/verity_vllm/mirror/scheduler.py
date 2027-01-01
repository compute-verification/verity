"""vLLM's scheduler and token loop, as one program fixed before any request arrives.

Written against vLLM d9105ea8: `Scheduler.schedule`, `GPUModelRunner._update_states`, `InputBatch.condense` and
`reorder_batch_to_split_decodes_and_prefills`.
Every request may run in any step. Tests on wires decide what happens. The model is a parameter: `Opaque` makes each
kernel one gate, and `from_torch.Model` is any model vLLM loaded.
"""
import dataclasses
from verity_program.frontend import (Array, Family, Wire, array, build, concat, cond, fill, gate, loop, named, record, rotate, scan,
                      unless, when)
from verity_program.gates import CONTROL

# `Gates.lean` holds the same table of names.
FAMILY = Family(1001, CONTROL,
              ["step", "arrivals", "running", "waiting", "place", "preempt", "row", "token", "layer", "attention", "scores"])


@dataclasses.dataclass(frozen=True)
class Config:
    """Engine settings, and the most the program can hold. All fixed at registration."""
    requests: int
    positions: int
    layers: int
    steps: int
    budget: int
    max_running: int
    blocks: int
    block_size: int
    threshold: int  # the longest prefill chunk, or zero
    noise: int = 0  # numbers of noise each random sample reads: the vocabulary, or zero for greedy sampling only
    prefix: bool = False  # vLLM's prefix caching
    cut: bool = False  # random samples with a top-k and a top-p of each request's own
    min_p: bool = False  # and, with `cut`, a min-p of each request's own
    penalties: bool = False  # repetition, frequency and presence penalties of each request's own
    logprobs: int = 0  # how many of the likeliest tokens' log probabilities each sample gives, or none
    processors: int = 0  # the vocabulary, for each request's own least number of tokens and logit bias; or zero
    stops: int = 1  # how many stop tokens a request may have
    leave: bool = False  # requests may leave before they finish
    split: int = 0  # rows of up to this many generated tokens go before the others, as vLLM has it for some layers; or zero
    tick: tuple = ()  # requests are released by a clock: what it gains in a step that leaves one waiting, and in any other
    spec: tuple = ()  # n-gram drafts: the most drafts, and the shortest and longest n-gram matched; or none

    @property
    def width(self):
        """Bits in a count of at most `positions`."""
        return self.positions.bit_length()


@record
class Asked:
    """What the outside world supplies for one request."""
    prompt: Array
    length: Wire
    limit: Wire
    stop: Array  # its stop tokens. A place it does not use holds a number that is no token


@record
class Drawn:
    """As `Asked`, for a request that may sample at random. vLLM draws the noise from its generator. Here it is an
    input: one row per sample, in order."""
    prompt: Array
    length: Wire
    limit: Wire
    stop: Array
    temperature: Wire
    noise: Array


@record
class Cut(Drawn):
    """As `Drawn`, with the request's top-k, a count, and its top-p, a number. A top-k of the vocabulary's size and a
    top-p of one keep every token."""
    top_k: Wire
    top_p: Wire


@record
class Least(Cut):
    """As `Cut`, with the request's min-p. A min-p of zero keeps every token."""
    min_p: Wire


def penalized(asked):
    """A request's inputs with its repetition, frequency and presence penalties after them. A repetition penalty of one
    and the others zero leave the scores as they are."""
    return dataclasses.make_dataclass(type(asked).__name__ + "Penalized", [(n, Wire) for n in ("repetition", "frequency", "presence")],
                                      bases=(type(asked),))(*(getattr(asked, f.name) for f in dataclasses.fields(asked)), 1, 1, 1)


def processed(asked, vocab):
    """A request's inputs with the least number of tokens it makes before it may stop, and a bias for each token's
    score, after them. A least of zero and biases of zero change nothing."""
    return dataclasses.make_dataclass(type(asked).__name__ + "Processed", [("least", Wire), ("bias", Array)], bases=(type(asked),))(
        *(getattr(asked, f.name) for f in dataclasses.fields(asked)), 1, array(vocab))


def among(token, some, zero):
    """Whether the token is one of some, as one bit."""
    first, *others = [gate("eq", token, x) for x in some]
    for x in others:
        first = gate("add", first, x)
    return gate("lt", zero, first) if others else first


@record
class Request:
    seen: Wire
    run: Wire
    done: Wire
    scheduled: Wire   # in this step
    computed: Wire
    known: Wire
    limit: Wire
    stop: Array
    held: Wire        # cache blocks
    todo: Wire        # tokens granted in this step
    seated: Wire
    returning: Wire   # it has had a row before
    tokens: Array     # the next token to compute comes first
    cache: tuple      # as the model lays it out
    drawn: tuple      # for random sampling: the temperature, and the noise rows yet to be used
    hashed: tuple     # for prefix caching: the positions in its full blocks that vLLM has hashed, and those found and not yet copied
    penalties: tuple  # its repetition, frequency and presence penalties, and its prompt's length
    logprobs: tuple   # for log probabilities: a record for each sample, in a ring turned to the next
    processed: tuple  # its prompt's length, least number of tokens and logit bias
    drafts: tuple     # for speculative decoding: how many drafts it has, and the drafts
    lead: tuple       # where rows are reordered: its prompt's length


@record
class Pool:
    free: Wire
    budget: Wire
    running: Wire
    full: Wire        # stop granting to running requests
    closed: Wire      # stop admitting requests
    preempted: Wire
    freed: Wire
    left: Wire
    zero: Wire
    one: Wire
    cached: tuple     # for prefix caching: blocks ever taken from the free queue, and whether the run is covered


@record
class Row:
    full: Wire
    holder: Wire


@record
class Engine:
    pool: Pool
    requests: Array
    rows: Array
    clock: tuple      # with releases: the time, and each request's release


def const(k):
    return gate("const", param=k)


def flag(b):
    return gate("flag", param=int(b))


def bits(n, width):
    """The bits of a count, high first, each made just before it is used."""
    return ((j, gate("bit", n, param=j)) for j in reversed(range(width)))


def times(n, width, f, state):
    """Apply f exactly n times. Uses one test per bit of n."""
    for j, bit in bits(n, width):
        state = when(bit, lambda s: loop(2 ** j, f, s), state)
    return state


def advance(a, n, width, sign=1):
    """Rotate by a count held on a wire."""
    for j, bit in bits(n, width):
        a = when(bit, lambda a: rotate(a, sign * 2 ** j), a)
    return a


def learn(b):
    """Turn an unknown flag into a constant on each arm. This is the only place a decision enters."""
    return cond(b, lambda: flag(True), lambda: flag(False))


def learn_count(n, width, zero):
    word = zero
    for j, bit in bits(n, width):
        word = when(bit, lambda w: gate("add", w, const(2 ** j)), word)
    return word


class Opaque:
    """A model whose kernels are single gates. It shows which operations ran and what they read."""
    hidden, weights = 1, ()

    def __init__(self, c):
        self.width, self.cache = c.width, array(c.layers, array(c.positions))

    def forward(self, w, token, position, count, cache, several=None):
        def body(s, entries):
            x, position, count = s
            x, entries = named("layer")(self.layer)(x, position, count, entries)
            return (x, position, count), entries
        (x, *_), cache = scan(body, (gate("embed", token), position, count), cache)
        return x, cache

    def sample(self, w, x, zero, one):
        return gate("sample", x)

    def shift(self, cache, n):
        """Drop the n newest entries of every layer's cache, so the older ones come first."""
        return scan(lambda n, entries: (n, advance(entries, n, self.width)), n, cache)[1]

    def layer(self, x, position, count, entries):
        entries = concat(fill(array(1), gate("kv", x, position)), entries[:-1])
        return gate("mlp", self.attention(x, count, entries), x), entries

    @property
    def attention(self):
        return named("attention")(self.attend)

    def attend(self, x, count, entries):
        """Over the cached positions, newest first."""
        def one(s):
            acc, x, entries = s
            return gate("attn", acc, x, entries[0]), x, rotate(entries, 1)
        return times(count, self.width, one, (gate("attn0", x), x, entries))[0]


def program(c, model):
    """The program for these settings. Its inputs are the requests, who has arrived by each step, and any weights.

    With prefix caching it also says whether the run is one this program covers: no request was preempted, and no block
    that had been freed was taken again. Outside that, vLLM's choice of block depends on its queue of free blocks, which the program doesn't keep."""
    bs = c.block_size
    assert not c.prefix or bs & (bs - 1) == 0, "blocks of a power of two"
    @named("token")
    def token(r, one, w, several):
        """One position of a request through the model. `several` says whether its row has more than one token."""
        count = gate("add", r.computed, one)
        x, r.cache, *said = model.forward(w, r.tokens[0], r.computed, count, r.cache, *((several,) if several != () else ()))
        r.computed, r.tokens = count, rotate(r.tokens, 1)
        return x, r, *said

    @named("row")
    def row(pool, r, w, kept, said):
        """Compute the granted tokens, then sample if they reach the last known one. `said` is what the model's
        accounting has answered for the step's tokens, the newest last."""
        # Only a model that computes a row of several tokens by another route asks.
        several = gate("lt", pool.one, r.todo) if getattr(model, "prompt", None) else ()

        def one(s):
            x, r, one, w, several, said = s
            x, r, *new = token(r, one, w, several)
            if new:
                said = rotate(said, 1)
                said[-1], = new
            return x, r, one, w, several, said

        def sample(s):
            pool, r, x, w, kept = s
            # The prompt and the tokens made so far, by position, for the penalties.
            seen = {"penalties": (absolute(r), r.known, *r.penalties)} if r.penalties else {}
            if r.processed:  # vLLM's minimum of tokens and logit bias
                seen["processors"] = (r.known, *r.processed, r.stop)
            if r.logprobs:
                seen["logprobs"] = c.logprobs
            if r.drawn:
                temperature, noise, *cut = r.drawn
                token = model.sample(w, x, pool.zero, pool.one, temperature, noise[0], *cut, **seen)
                r.drawn = temperature, rotate(noise, 1), *cut
            else:
                token = model.sample(w, x, pool.zero, pool.one, **seen)
            if r.logprobs:
                token, record = token
                records = r.logprobs[0]
                records[0] = record
                r.logprobs = rotate(records, 1),
            r.tokens[0] = token
            r.known = gate("add", r.known, pool.one)
            stopped = learn(among(r.tokens[0], r.stop, pool.zero))
            ended = gate("lt", pool.zero, gate("add", stopped, gate("eq", r.known, r.limit)))
            return *when(ended, leave, (pool, r, kept))[:2], x, w, kept

        def leave(s):
            pool, r, kept = s
            freed = r.held if isinstance(kept, tuple) else gate("sub", r.held, kept)
            pool.freed, pool.left = gate("add", pool.freed, freed), gate("add", pool.left, pool.one)
            r.done, r.run, r.held = pool.one, pool.zero, pool.zero
            return pool, r, kept
        if c.spec:
            return *checked(pool, r, w, kept, leave), said
        x, r, _, w, _, said = times(r.todo, c.width, one, (fill(model.hidden, pool.zero), r, pool.one, w, several, said))
        return *when(gate("eq", r.computed, r.known), sample, (pool, r, x, w, kept))[:2], said

    # Speculative decoding, greedy sampling only.
    def checked(pool, r, w, kept, leave):
        """Compute the granted tokens. From the last known one on, sample after each: while the sample is the draft
        that follows, the draft is accepted; the first that differs, or the sample after the last draft, is the next
        token. Then forget what was computed for the drafts that were not accepted."""
        end = gate("add", r.computed, r.todo)

        def one(s):
            x, pool, r, w, kept, going, last, sampled, end = s
            x, r = token(r, pool.one, w, ())

            def judge(s):
                x, pool, r, w, kept, going, last, sampled, end = s
                last = model.sample(w, x, pool.zero, pool.one)
                accepted = learn(gate("and", gate("lt", r.computed, end), gate("eq", last, r.tokens[0])))
                r.known = gate("add", r.known, pool.one)
                stopped = learn(among(last, r.stop, pool.zero))
                ended = gate("lt", pool.zero, gate("add", stopped, gate("eq", r.known, r.limit)))
                pool, r, kept = when(ended, leave, (pool, r, kept))
                return x, pool, r, w, kept, gate("and", accepted, gate("eq", ended, pool.zero)), last, pool.one, end
            return when(going, lambda s: when(gate("eq", s[2].computed, s[2].known), judge, s), (x, pool, r, w, kept, going, last, sampled, end))

        x, pool, r, w, kept, _, last, sampled, _ = times(r.todo, c.width, one, (
            fill(model.hidden, pool.zero), pool, r, w, kept, pool.one, pool.zero, pool.zero, end))

        def settle(s):
            pool, r, last = s
            back = gate("sub", gate("add", r.computed, pool.one), r.known)
            r.tokens = advance(r.tokens, back, c.width, -1)
            r.tokens[0] = last
            for j in range(1, c.spec[0] + 1):  # what is left of the drafts
                r.tokens[j] = when(gate("lt", const(j), back), lambda s: (s[1], s[1]), (r.tokens[j], pool.zero))[0]
            r.computed, r.cache = gate("sub", r.known, pool.one), model.shift(r.cache, back)
            return unless(r.done, lambda s: (s[0], propose(s[1], s[0].zero), s[2]), (pool, r, last))
        return when(sampled, settle, (pool, r, last))[:2]

    def propose(r, zero):
        """vLLM's n-gram drafts: the longest n-gram at the end of the tokens, from the shortest to the longest allowed,
        that also starts earlier, the earliest such; then the tokens after that earlier one, as many as fit."""
        most, shortest, longest = c.spec
        tokens = absolute(r)
        ending = advance(tokens, r.known, c.width)  # the last n tokens are its last n
        best, start = zero, zero
        for s in range(c.positions - 1):
            n = zero
            for v in range(1, longest + 1):
                same = gate("lt", const(s + v), r.known)
                for t in range(v):
                    same = gate("and", same, gate("eq", tokens[s + t], ending[c.positions - v + t]))
                n = when(same, lambda s: (s[1], s[1]), (n, const(v)))[0]
            best, start = when(gate("lt", best, n), lambda s: (s[2], s[3], *s[2:]), (best, start, n, gate("add", const(s), n)))[:2]
        count = gate("min", gate("min", const(most), gate("sub", const(c.positions), r.known)), gate("sub", r.known, start))
        count = when(gate("lt", best, const(shortest)), lambda s: (s[1], s[1]), (count, zero))[0]
        after = advance(tokens, start, c.width)
        r.drafts = count, after[:most]
        return r

    # The scheduler.
    def plan(pool, r):
        """How many tokens a request gets, the blocks it needs, and whether they are missing."""
        chunk = gate("min", gate("sub", gate("add", r.known, r.drafts[0]) if c.spec else r.known, r.computed), pool.budget)
        if c.spec:  # a position past the longest a request may be is never computed
            chunk = gate("min", chunk, gate("sub", const(c.positions - 1), r.computed))
        if c.threshold:
            chunk = gate("min", chunk, const(c.threshold))
        need = gate("sub", gate("ceilDiv", gate("add", r.computed, chunk), param=c.block_size), r.held)
        return chunk, need, gate("lt", pool.free, need)

    def grant(pool, r, chunk, need):
        pool.free, r.held = gate("sub", pool.free, need), gate("add", r.held, need)
        pool.budget = gate("sub", pool.budget, chunk)
        r.scheduled, r.todo = pool.one, chunk
        if c.spec:  # the drafts the row has room for go after the known tokens; vLLM drops the rest
            scheduled, (_, drafts) = gate("sub", gate("add", r.computed, chunk), r.known), r.drafts
            for j in range(c.spec[0]):
                r.tokens[1 + j] = when(gate("lt", const(j), scheduled), lambda s: (s[1], s[1]), (r.tokens[1 + j], drafts[j]))[0]
            r.drafts = pool.zero, drafts
        if c.prefix:  # vLLM hashes the full blocks of what it schedules
            r.hashed = floor_block(gate("add", r.computed, chunk)), *r.hashed[1:]
            pool.cached = gate("add", pool.cached[0], need), pool.cached[1]
        return pool, r

    # Prefix caching.
    def floor_block(x):
        """Rounded down to whole blocks."""
        for j in range(bs.bit_length() - 1):
            x = when(gate("bit", x, param=j), lambda x: gate("sub", x, const(2 ** j)), x)
        return x

    def absolute(r):
        """Its tokens by position."""
        return advance(r.tokens, r.computed, c.width, -1)

    def common(a, b):
        """Positions in the leading full blocks where two requests' tokens agree. vLLM compares the blocks' hashes."""
        n, still = const(0), flag(True)
        for k in range(c.positions // bs):
            for p in range(k * bs, (k + 1) * bs):
                still = gate("and", still, gate("eq", a[p], b[p]))
            n = when(still, lambda n: gate("add", n, const(bs)), n)
        return n

    def shared(e, mine, limit):
        """For the request at the head: the most positions any other request has hashed in common with it, that
        one's computed count and cache, and the most blocks of those that a running request holds."""
        best, got, source, hold = e.pool.zero, e.pool.zero, e.requests[0].cache, e.pool.zero
        for k in range(1, c.requests):
            j = e.requests[k]
            same = gate("min", gate("min", common(mine, absolute(j)), j.hashed[0]), limit)
            best, got, source = when(gate("lt", best, same), lambda s: (s[3], s[4], s[5], *s[3:]),
                                     (best, got, source, same, j.computed, j.cache))[:3]
            blocks = gate("min", gate("ceilDiv", same, param=bs), j.held)
            hold = when(gate("and", j.run, gate("lt", hold, blocks)), lambda s: (s[1], s[1]), (hold, blocks))[0]
        return best, got, source, hold

    @named("copy")
    def copy(e):
        """The head's row is next. Copy the entries it found when it was admitted: an earlier row of the same step may only
        just have computed them."""
        r = e.requests[0]
        mine, hit, got, source, found = absolute(r), r.hashed[1], e.pool.zero, r.cache, e.pool.zero
        for k in range(1, c.requests):
            j = e.requests[k]
            has = gate("min", common(mine, absolute(j)), gate("sub", j.computed, j.hashed[1]))
            got, source, found = cond(gate("lt", has, hit), lambda s, new: s, lambda s, new: new,
                                      (got, source, found), (j.computed, j.cache, e.pool.one))
        r.cache = model.shift(source, gate("sub", got, hit))
        r.hashed = r.hashed[0], e.pool.zero
        e.pool.cached = e.pool.cached[0], gate("and", e.pool.cached[1], found)
        e.requests[0] = r
        return e

    @named("preempt")
    def preempt(pool, r, need):
        """Drop a request's cache and return it to the queue. Its tokens stay."""
        if c.prefix:
            pool.cached = pool.cached[0], pool.zero
        pool.free, r.held = gate("add", pool.free, r.held), pool.zero
        if c.spec:
            r.drafts = pool.zero, r.drafts[1]
        r.tokens = advance(r.tokens, r.computed, c.width, -1)
        r.computed, r.run = pool.zero, pool.zero
        pool.running, pool.preempted = gate("sub", pool.running, pool.one), pool.one
        return pool, r, gate("lt", pool.free, need)

    def first(f, e, *more):
        """Apply f to the pool and the request at the head."""
        e.pool, e.requests[0], *out = f(e.pool, e.requests[0], *more)
        return (e, *out)

    def turn(e, k):
        e.requests = rotate(e.requests, k)
        return e

    @named("running")
    def continue_running(e):
        def visit(e):
            chunk, need, short = plan(e.pool, e.requests[0])

            def evict(s):
                e, need, _ = s
                e, short = first(preempt, e, need)
                return e, need, short

            def one(s):
                e, need, short = s
                return when(short, lambda s: when(s[0].requests[0].run, lambda s: unless(
                    s[0].requests[0].scheduled, evict, s), s), (turn(e, -1), need, short))

            def make_room(s):
                """Preempt the last running request until this one fits, and in the end this one."""
                e, need, short = loop(c.requests - 1, one, s)

                def give_up(s):
                    e, need, _ = evict(s)
                    e.pool.full = e.pool.one
                    return e, need, e.pool.one
                return when(short, give_up, (turn(e, -1), need, short))
            e, need, short = when(short, make_room, (e, need, short))
            return unless(short, lambda s: (*first(grant, *s), *s[1:]), (e, chunk, need))[0]

        def each(e):
            def in_budget(e):
                return when(gate("lt", e.pool.zero, e.pool.budget), visit, e)
            e = when(e.requests[0].run, lambda e: unless(e.pool.full, in_budget, e), e)
            return turn(e, 1)
        return loop(c.requests, each, e)

    @named("waiting")
    def admit_waiting(pool, requests):
        def close(s):
            s[0].closed = s[0].one
            return s

        def admit(s):
            pool, r = s
            r.run, pool.running = pool.one, gate("add", pool.running, pool.one)
            chunk, need, _ = plan(pool, r)
            return grant(pool, r, chunk, need)

        def consider(s):
            pool, r = s
            limit = const(c.max_running)
            room = gate("lt", pool.running, limit)
            room = gate("and", room, gate("lt", pool.zero, pool.budget))
            short = gate("lt", pool.free, gate("ceilDiv", r.known, param=c.block_size))
            return cond(room, lambda short, s: cond(short, close, admit, s), lambda short, s: close(s), short, s)

        def each(pool, r):
            return when(r.seen, lambda s: unless(s[1].done, lambda s: unless(s[1].run, lambda s: unless(
                s[0].closed, consider, s), s), s), (pool, r))
        return unless(pool.preempted, lambda s: scan(each, *s), (pool, requests))

    @named("waiting")
    def admit_cached(e):
        """As `admit_waiting`, where a request first finds the longest run of full blocks already hashed, up to one
        token short of its known ones. Those it doesn't compute. A found block that no running request holds is
        taken back from the free queue."""
        def look(e):
            r, pool = e.requests[0], e.pool
            mine = absolute(r)
            hit, _, _, hold = shared(e, mine, floor_block(gate("sub", r.known, pool.one)))
            blocks = gate("ceilDiv", hit, param=bs)
            back = gate("sub", blocks, gate("min", blocks, hold))
            room = gate("and", gate("lt", pool.running, const(c.max_running)), gate("lt", pool.zero, pool.budget))
            short = gate("lt", pool.free, gate("add", gate("sub", gate("ceilDiv", r.known, param=bs), blocks), back))

            def admit(s):
                e, mine, hit, blocks, back = s
                pool, r = e.pool, e.requests[0]
                r.run, pool.running = pool.one, gate("add", pool.running, pool.one)
                r.computed, r.tokens, r.held = hit, advance(mine, hit, c.width), blocks
                r.hashed = r.hashed[0], hit
                chunk, need, _ = plan(pool, r)
                pool, r = grant(pool, r, chunk, need)
                pool.free = gate("sub", pool.free, back)
                e.pool, e.requests[0] = pool, r
                return e, mine, hit, blocks, back

            def close(s):
                s[0].pool.closed = s[0].pool.one
                return s
            e.pool, e.requests[0] = pool, r
            s = e, mine, hit, blocks, back
            return cond(room, lambda short, s: cond(short, close, admit, s), lambda short, s: close(s), short, s)[0]

        def visit(e):
            waiting = lambda f: lambda e: unless(e.requests[0].run, f, e)
            e = when(e.requests[0].seen, lambda e: unless(e.requests[0].done, waiting(lambda e: unless(
                e.pool.closed, look, e)), e), e)
            return turn(e, 1)
        return unless(e.pool.preempted, lambda e: loop(c.requests, visit, e), e)

    @named("arrivals")
    def arrivals(requests, arrived, zero):
        """Requests become visible between steps. Their lengths are learned on arrival."""
        def meet(s):
            r, here, zero = s
            r.seen = learn(here)

            def lengths(s):
                r, zero = s
                r.known = learn_count(r.known, c.width, zero)
                r.limit = learn_count(r.limit, c.width, zero)
                return r, zero
            return when(r.seen, lengths, (r, zero))[0], here, zero

        def each(s, r):
            arrived, zero = s
            return (rotate(arrived, 1), zero), unless(r.seen, meet, (r, arrived[0], zero))[0]
        return scan(each, (arrived, zero), requests)[1]

    @named("releases")
    def released(e):
        """Who is released by now. With nothing to serve, the clock moves to the next release."""
        zero, one = e.pool.zero, e.pool.one
        now, closes = e.clock

        def look(s, r):
            busy, found, following, closes, zero, one = s
            new = gate("eq", r.seen, zero)
            busy = gate("add", busy, gate("and", r.seen, gate("eq", r.done, zero)))
            found, following = when(gate("and", new, gate("eq", found, zero)), lambda s: (s[2], s[3], *s[2:]), (found, following, one, closes[0]))[:2]
            return (busy, found, following, rotate(closes, 1), zero, one), ()
        busy, _, following, *_ = scan(look, (zero, zero, zero, closes, zero, one), e.requests)[0]
        now = when(gate("and", gate("eq", busy, zero), gate("lt", now, following)), lambda s: (s[1], s[1]), (now, following))[0]
        e.clock = now, closes
        return e, scan(lambda end, close: (end, gate("lt", close, end)), gate("add", now, one), closes)[1]

    @named("clock")
    def advanced(e):
        """After a step that computes, the clock gains what was registered for it."""
        def look(zero, r):
            return zero, gate("and", gate("and", r.seen, gate("eq", r.done, zero)), gate("eq", r.run, zero))
        left = scan(lambda n, one: (gate("add", n, one), ()), e.pool.zero, scan(look, e.pool.zero, e.requests)[1])[0]

        def gain(s):
            now, left, zero = s
            return cond(gate("lt", zero, left), *(lambda now, k=k: gate("add", now, const(k)) for k in c.tick), now), left, zero
        now = when(gate("lt", e.pool.budget, const(c.budget)), gain, (e.clock[0], left, e.pool.zero))[0]
        e.clock = now, e.clock[1]
        return e

    @named("departures")
    def departures(e, gone):
        """Requests that leave between steps, as when a client goes away. One that has finished has already left."""
        def go(e):
            pool, r = e.pool, e.requests[0]
            # As when a request finishes, a block another running request holds stays.
            freed = gate("sub", r.held, shared(e, absolute(r), r.hashed[0])[3]) if c.prefix else r.held
            pool.free, pool.running = gate("add", pool.free, freed), gate("sub", pool.running, r.run)
            r.done, r.run, r.held = pool.one, pool.zero, pool.zero
            e.pool, e.requests[0] = pool, r
            return e

        def visit(s):
            e, gone = s
            here = lambda e: unless(e.requests[0].done, go, e)
            e = when(gone[0], lambda e: when(e.requests[0].seen, here, e), e)
            return turn(e, 1), rotate(gone, 1)
        return loop(c.requests, visit, (e, gone))[0]

    # The model runner's rows.
    def holder(e, f, *more):
        """Bring the request in the first row to the head, run f, then restore the order."""
        who, width = e.rows[0].holder, max(1, (c.requests - 1).bit_length())
        e.requests = advance(e.requests, who, width)
        e, who, *more = f((e, who, *more))
        e.requests = advance(e.requests, who, width, -1)
        return e, *more

    def each_row(f, s):
        def one(s):
            s = f(s)
            s[0].rows = rotate(s[0].rows, 1)
            return s
        return loop(c.requests, one, s)

    @named("place")
    def place(e):
        """Drop requests that are not scheduled. Seat new ones, then returning ones. Close the gaps."""
        zero = e.pool.zero

        def drop(s):
            e, who = s

            def out(e):
                e.rows[0], e.requests[0] = Row(e.pool.zero, e.rows[0].holder), dataclasses.replace(
                    e.requests[0], seated=e.pool.zero)
                return e
            return unless(e.requests[0].scheduled, out, e), who
        e, = each_row(lambda s: (when(s[0].rows[0].full, lambda e: holder(e, drop)[0], s[0]),), (e,))

        def seat(s):
            e, index = s

            def take(s):
                e, index, _ = s
                e.rows[0] = Row(e.pool.one, index)
                return e, index, e.pool.one

            def look(s):
                return unless(s[2], lambda s: unless(s[0].rows[0].full, take, s), s)
            e, index, _ = each_row(look, (e, index, e.pool.zero))
            r = e.requests[0]
            r.seated = r.returning = e.pool.one
            e.requests[0] = r
            return e, index

        def seat_all(new, e):
            def visit(s):
                put = (lambda s: unless(s[0].requests[0].returning, seat, s)) if new else seat
                e, index = when(s[0].requests[0].scheduled, lambda s: unless(s[0].requests[0].seated, put, s), s)
                return turn(e, 1), gate("add", index, e.pool.one)
            return loop(c.requests, visit, (e, e.pool.zero))[0]
        e = seat_all(False, seat_all(True, e))

        def fill_gap(s):
            """The first row is free. Fill it with the last full row after it, if any.
            `index` counts the rows before it, which the backward scan meets first."""
            e, index = s

            def back(s):
                rows, skip, found, hold, zero, one = s
                rows = rotate(rows, -1)

                def take(s):
                    rows, skip, found, hold, zero, one = s
                    hold, rows[0] = rows[0].holder, Row(zero, rows[0].holder)
                    return rows, skip, one, hold, zero, one

                def pass_by(s):
                    return *s[:1], gate("sub", s[1], s[5]), *s[2:]
                return cond(gate("lt", zero, skip), pass_by, lambda s: unless(
                    s[2], lambda s: when(s[0][0].full, take, s), s), (rows, skip, found, hold, zero, one))
            zero, one = e.pool.zero, e.pool.one
            rows, _, found, hold, _, _ = loop(c.requests - 1, back, (e.rows, index, zero, zero, zero, one))

            def move(s):
                rows, hold, one = s
                rows[0] = Row(one, hold)
                return rows, hold, one
            e.rows = when(found, move, (rotate(rows, -1), hold, one))[0]
            return e, index

        def close(s):
            e, index = unless(s[0].rows[0].full, fill_gap, s)
            return e, gate("add", index, e.pool.one)
        return each_row(close, (e, zero))[0]

    def reorder(e):
        """vLLM's `reorder_batch_to_split_decodes_and_prefills`. Rows of generated tokens go first, then short pieces of
        prompts begun before, then longer ones, then new prompts. A row already among its kind's places stays."""
        zero, one = e.pool.zero, e.pool.one

        def kind(s):
            e, who, _ = s
            r = e.requests[0]
            long = gate("lt", const(c.split), r.todo)
            begun = lambda s: when(s[1], lambda s: (const(2), *s[1:]), (gate("lt", s[2], s[3]), *s[1:]))
            return e, who, when(gate("lt", e.pool.zero, r.computed), begun, (const(3), long, r.computed, *r.lead))[0]

        def look(s):
            e, kinds = s
            e, kinds[0] = when(e.rows[0].full, lambda s: holder(s[0], kind, s[1]), (e, const(4)))
            return e, rotate(kinds, 1)
        e, kinds = each_row(look, (e, fill(array(c.requests), zero)))
        # How many rows are of a kind before 1, 2, 3 and 4.
        ends = tuple(scan(lambda s, x: ((gate("add", s[0], gate("lt", x, s[1])), s[1]), ()), (zero, const(k)), kinds)[0][0] for k in range(1, 5))

        def aim(s, row):
            """The kind of row each place is for, and the row in it now, with its kind and whether it must move."""
            index, one, ends, kinds = s
            index, of = gate("add", index, one), const(0)
            for end in ends:
                of = gate("add", of, gate("lt", end, index))
            return (index, one, ends, rotate(kinds, 1)), (of, (row.holder, kinds[0], gate("eq", gate("eq", of, kinds[0]), flag(False))))
        places = scan(aim, (zero, one, ends, kinds), e.rows)[1]
        moving = scan(lambda s, x: (s, x[1]), (), places)[1]

        def find(s, x):
            """The first row of the kind wanted that still waits."""
            who, found, wanted, zero = s
            here = gate("and", gate("and", x[2], gate("eq", x[1], wanted)), gate("eq", found, zero))
            who, found, waits = when(here, lambda s: (s[3], s[4], s[5], *s[3:]), (who, found, x[2], x[0], here, zero))[:3]
            return (who, found, wanted, zero), (x[0], x[1], waits)

        def refill(s):
            moving, who, of, zero = s
            (who, *_), moving = scan(find, (who, zero, of, zero), moving)
            return moving, who, of, zero

        def each(s, x):
            (moving, zero), (of, (who, _, moves)) = s, x
            moving, who, *_ = when(moves, refill, (moving, who, of, zero))
            return (moving, zero), who
        after = scan(each, (moving, zero), places)[1]
        e.rows = scan(lambda s, row: (rotate(s, 1), Row(row.full, s[0])), after, e.rows)[1]
        return e

    @named("step")
    def step(e, arrived, w, *challenge):
        """One step. With accounting, `w` is what is stored, the step's challenge arrives once its schedule is fixed,
        and the step also gives the answers."""
        pool = e.pool
        pool.budget = const(c.budget)
        pool.full = pool.closed = pool.preempted = pool.freed = pool.left = pool.zero
        if c.tick:
            e, arrived = released(e)
        arrived, gone = arrived if c.leave else (arrived, None)
        requests = arrivals(e.requests, arrived, pool.zero)

        def reset(zero, r):
            r.scheduled = zero
            return zero, r
        _, e.requests = scan(reset, pool.zero, requests)
        if c.leave:
            e = departures(e, gone)
        e = continue_running(e)
        if c.prefix:
            e = admit_cached(e)
        else:
            e.pool, e.requests = admit_waiting(e.pool, e.requests)
        e = place(e)
        if c.split:
            e = named("reorder")(reorder)(e)
        if c.tick:
            e = advanced(e)

        answers, said = (), ()
        if challenge:
            assert not c.spec and not c.prefix
            blank = fill(array(model.begun), pool.zero), fill(array(model.answers), pool.zero)
            _, (w, answers) = when(gate("lt", e.pool.budget, const(c.budget)), lambda s: (s[0], model.begin(*s[0])),
                                   ((w, *challenge, pool.zero), blank))
            said = fill(array(c.budget, array(model.said)), pool.zero)

        def compute(s):
            e, who, w, said = s
            if c.prefix:
                e = when(gate("lt", e.pool.zero, e.requests[0].hashed[1]), copy, e)
            # A block another running request holds stays when this one leaves.
            kept = shared(e, absolute(e.requests[0]), e.requests[0].hashed[0])[3] if c.prefix else ()
            e.pool, e.requests[0], said = row(e.pool, e.requests[0], w, kept, said)
            return e, who, w, said
        e, w, said = each_row(lambda s: when(s[0].rows[0].full, lambda s: holder(s[0], compute, *s[1:]), s), (e, w, said))
        e.pool.free = gate("add", e.pool.free, e.pool.freed)
        e.pool.running = gate("sub", e.pool.running, e.pool.left)
        return (e, answers, said) if challenge else e

    def main(asked, arrived, *weights):
        w, *challenges = weights or ((),)
        zero, one, free = flag(False), flag(True), const(c.blocks)
        pool = Pool(free, *[zero] * 8, one, (zero, one) if c.prefix else ())

        def start(zero, a):
            z = [zero] * 5
            return zero, Request(*z, a.length, a.limit, a.stop, *[zero] * 4, a.prompt,
                                 fill(model.cache, zero), (a.temperature, a.noise, *((a.top_k, a.top_p) if c.cut else ()), *((a.min_p,) if c.min_p else ())) if c.noise else (), (zero, zero) if c.prefix else (),
                                 (a.length, a.repetition, a.frequency, a.presence) if c.penalties else (),
                                 (fill(array(c.positions, array(2 + 2 * c.logprobs)), zero),) if c.logprobs else (),
                                 (a.length, a.least, a.bias) if c.processors else (),
                                 (zero, fill(array(c.spec[0]), zero)) if c.spec else (), (a.length,) if c.split else ())
        _, requests = scan(start, zero, asked)
        rows = fill(array(c.requests, Row(1, 1)), zero)
        clock = (zero, arrived) if c.tick else ()
        arrived = Array(c.steps, ("record", tuple, ()), Wire(None, ())) if c.tick else arrived
        if challenges:
            def each(s, here):
                e, w, challenges = s
                e, *answers = step(e, here, w, challenges[0])
                return (e, w, rotate(challenges, 1)), tuple(answers)
            (e, *_), answered = scan(each, (Engine(pool, requests, rows, clock), w, *challenges), arrived)
        else:
            (e, _), _ = scan(lambda s, here: ((step(s[0], here, s[1]), s[1]), ()), (Engine(pool, requests, rows, clock), w), arrived)
        # The token rings.
        rings = scan(lambda s, r: (s, r.tokens), (), e.requests)[1]
        if challenges:
            assert not c.logprobs
            return rings, answered
        if c.logprobs:
            assert not c.prefix
            return rings, scan(lambda s, r: (s, r.logprobs[0]), (), e.requests)[1]
        if not c.prefix:
            return rings
        taken, covered = e.pool.cached
        return rings, gate("and", covered, gate("eq", gate("lt", const(c.blocks), taken), zero))
    return main


def inputs(c):
    assert c.cut or not c.min_p
    stop = array(c.stops)
    asked = (Least(array(c.positions), 1, 1, stop, 1, array(c.positions, array(c.noise)), 1, 1, 1) if c.min_p else
             Cut(array(c.positions), 1, 1, stop, 1, array(c.positions, array(c.noise)), 1, 1) if c.cut else
             Drawn(array(c.positions), 1, 1, stop, 1, array(c.positions, array(c.noise))) if c.noise else Asked(array(c.positions), 1, 1, stop))
    asked = penalized(asked) if c.penalties else asked
    asked = processed(asked, c.processors) if c.processors else asked
    if c.tick:  # when each request is released
        assert not c.leave
        return array(c.requests, asked), array(c.requests)
    # For each step, who has arrived by then and, where requests may leave, who leaves just before it.
    return array(c.requests, asked), array(c.steps, array(2, array(c.requests)) if c.leave else array(c.requests))


def registered(c):
    return build(FAMILY, program(c, Opaque(c)), *inputs(c))
