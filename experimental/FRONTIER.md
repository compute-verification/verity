# From operand hardness to a training cost bound

[Security](security/README.md#what-counts-as-training) defines training and
states the [all-operand conjecture](Training/Conjecture.md). Here we ask
what a protocol would have to establish to use it.

Suppose a successful training circuit has a collection of operands touching
at least $G$ gates of MAC work. At a fixed decoder budget $c$, every subset
costs at least $\beta$ extra bits per distinct source bit. We want a lower
bound on $N$, the number of occupied Boolean gates.

## What the proof needs

1. **Materialization.** Identify the selected operands visible in each block.
   Count each source bit once within a block. Let $V$ be the sum of these
   counts. If the protocol measures a declared circuit $\hat C$, justify
   the correspondence with the actual learner $C$ over the full input domain.
2. **Causality.** Show that every exempt input to the block is supplied by the
   learner's original inputs or constants. The same wiring must work across
   inputs. Charge all other inputs, including those from incorrect blocks.
3. **Complexity.** A block of at most $c$ gates is a decoder for everything
   visible in it. If it pays at most $\alpha$ imported bits per occupied gate,
   [the sum of the local bounds](Training/Rate.lean) gives $\beta V\le\alpha N$.

The remaining step is a **packing bound**. Let $r$ bound the selected work
per visible source bit, allowing $L$ exceptional gates across all blocks.
Then $G\le rV+L$. For $r,\alpha>0$,

$$
N\ge\frac{\beta(G-L)}{r\alpha}.
$$

[Lean proves the implication](Training/README.md#from-selected-operand-hardness-to-a-gate-lower-bound).
The parameters must refer to the same computation. Two uses of a weight
can share a single import. Splitting a MAC can leave a block without a
single complete operand. [Two partitions of one circuit](Examples/Reuse.lean)
demonstrate why a bound on exceptions is necessary.

## From a cost bound to a verdict

If $N$ counts declared gates, a separate transfer must bound $N$ in terms of
actual cost. If the policy grants a fixed import allowance per block, the proof
bounds the number of blocks. A charge for full blocks then bounds provisioned
capacity. Neither step follows from training success alone.

Once accounting implies a cost floor for the actual learner above budget $B$,
a positive verdict on prohibited computation requires some accounting claim to
fail. [The general implication](Training/Frontier.lean#L25-L43) counts these
errors on the original trials, including refusals. The verifier's randomness
and the learning task's starting checkpoints play different roles.

The [dense matrix calculation](../calibration/learning/learning/witnesses/README.md)
uses stronger word prices and whole MACs. Applying that calculation to frontier
training requires a lower bound on how much such work any successful algorithm
needs. The enwik8 experiment alone cannot establish that extrapolation.
