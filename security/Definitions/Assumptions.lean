module

public import Definitions.Assumptions.Flock
public import Definitions.Hash
public import Definitions.Core
public import Definitions.ResourceAccounting
public import Definitions.Assumptions.ResourceAccounting
public import Definitions.Assumptions.Hash
public import Definitions.Assumptions.Pous
public import Definitions.Assumptions.Cut
public import Definitions.Assumptions.Pouw
public import Definitions.Assumptions.WeightSecurity
public import Definitions.Assumptions.Clock

/-!
# The named assumptions

The module a named assumption is declared in, with the modules under it (`assumptions_module` in `lean-audit.json`): the
few `Prop`s the guarantees take without proof because they are real assumptions (a hash's collision resistance, the
auditor's devices), each taken as a hypothesis, never an `axiom`. Every other premise a guarantee takes is a domain
hypothesis, part of what the guarantee says, which the lock lists under `domain` with a one-line `why`, or open: the
lock lists it under `open` with the issue that discharges it and its due date. An area moves an assumption of its own
here once it is one of the real ones, into a module under this one that reads nothing private when the area's readers
mustn't import the rest, since this one reads InferenceOnly: Flock's are `Definitions.Assumptions.Flock`, PoUW's hashless cost
models and Pearl-C's gap property per coin `Definitions.Assumptions.Pouw`, memory and bandwidth accounting's
`Definitions.Assumptions.ResourceAccounting`, keyed SHA-512 as a pseudorandom function `Definitions.Assumptions.Hash`, PoUS's
timed incompressibility `Definitions.Assumptions.Pous`, weight security's model claim under faults
`Definitions.Assumptions.WeightSecurity`, an auditor's device's clock within its registered drift
`Definitions.Assumptions.Clock` and the min-cut bound's cut conjectures `Definitions.Assumptions.Cut`, all of which this
module re-exports. The transport's `ImprintPathPrivate` and
`ChannelAuthentic` are `Definitions.Assumptions.Transport`, which it does not: the transport's premises sit apart so
that the other named assumptions elaborate without the transport's vocabulary, and their readers import it through
`Definitions.Core.Assumptions.Transport`.
-/
