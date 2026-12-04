module

public import Definitions.Model.Computation
public import Definitions.Model.Amounts
public import Definitions.Model.Hardware
public import Definitions.Model.Training
public import Definitions.Model.Bad
public import Definitions.Model.Bound
public import Definitions.Model.Witness
public import Definitions.Model.Secure
public import Definitions.Model.Argument
public import Definitions.Model.Circuits
public import Definitions.Model.Resources
public import Definitions.Model.Goals

/-!
# The model (trusted)

What Verity bounds, with no subprotocol named: the files here change with the hardware or with what is assumed of
machine learning, and with nothing else. Security is that no computation is feasible on the hardware, in every
subprotocol's set and prohibited: `𝓗 ∩ D ∩ ℬ = ∅`, with `D` what the subprotocols' sets give. Each set is a
predicate on a computation alone, at public parameters, and none reads another.

* `Argument`: the security argument for any sets of computations, the form a subprotocol's guarantee has, and
  the five ways guarantees are built from guarantees.
* `Computation`: a computation, everything the machines did, and the frame of servers and windows it is measured at.
* `Hardware`: `𝓗`, the computations a hardware can run, a clause for each of its limits.
* `Amounts`: the computations consistent with the amounts the audits account for, one clause for each amount at
  each window.
* `Training`: a training bound, the earlier route's assumption about machine learning.
* `Bad`: the earlier route's `ℬ`, the computations that hold a reference training algorithm of more than a count,
  and the computations in which such an algorithm shares at most given amounts with the declared circuit.
* `Bound`: the earlier route's bound on training, a function of the hardware, the amounts, the training bound and
  the shared amounts: a limit of the hardware less the amount accounted for of it, with what is shared.
* `Circuits`: the sets in the cut bound's vocabulary, each a predicate on the developer's circuit: all but a few
  gates are blocks that read little (`InBlocks`), which the declared gates as inference blocks give with few
  undeclared gates, and each server's window as a block gives with what it carries in and what is delivered to it
  accounted for; and `ℬ`, the training circuits of more than a count; with the calculator `macBound` and the
  statements `BlocksBounded`, `InferenceBounded`, `WorkAccounted`, `MemoryAccounted` and `ReadsAccounted`.
* `Resources`: a resource as a quantity, a charge on each gate, and the sets stated in it: the whole computation
  uses at most a limit, the declared circuit's gates use at least an amount, the gates outside it use at most what
  is left (`OutsideBounded`); the hardware's limits on work, bits held and bits delivered (`Limits`); what the
  prohibited computations need outside the declared circuit (`Needs`); and the argument at any resources and any
  prohibited computations (`Exhausted`).
* `Goals`: the goals beside soundness, as definitions: completeness, with the rule that builds it for a list of
  subprotocols, non-interference, efficiency and privacy.
* `Secure`: the earlier route's statements, each at the clauses of `𝓗` it reads: at a count at least the bound
  (`Secure`, `TrainingBounded`); where work is all that is accounted for, at the compute rate alone
  (`WorkBounded`); and where the memory and bandwidth audits cover every window, at the other three
  (`MemoryBounded`). The witnesses are at the instance of `Witness`.

`Definitions.System` holds each subprotocol: what it enforces at its public parameters, its error, and the statement
that it enforces it.
-/
