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

/-!
# The model (trusted)

What Verity bounds, with no subprotocol named: the files here change with the hardware or with what is assumed of
machine learning, and with nothing else. Security is that no computation is feasible on the hardware, admitted by
every subprotocol and prohibited: `𝓗 ∩ 𝒜 ∩ ℬ = ∅`, with `𝒜` what the subprotocols' admissible sets give, the
amounts and what a reference training algorithm shares with the declared circuit. Each set is a predicate on a
computation alone, at public parameters, and none reads another.

* `Argument`: the security argument for any sets of computations, the form a subprotocol's guarantee has, and
  the four ways guarantees are built from guarantees.
* `Computation`: a computation, everything the machines did, and the frame of servers and windows it is measured at.
* `Hardware`: `𝓗`, the computations a hardware can run, a clause for each of its limits.
* `Amounts`: the computations consistent with the amounts the audits account for, one clause for each amount at
  each window.
* `Training`: a training bound, the one place an assumption about machine learning enters.
* `Bad`: `ℬ`, the computations that hold a reference training algorithm of more than a count, and the computations
  in which such an algorithm shares at most given amounts with the declared circuit.
* `Bound`: the bound on training, a function of the hardware, the amounts, the training bound and the shared
  amounts: a limit of the hardware less the amount accounted for of it, with what is shared. It is the calculator:
  an application is a choice of these parameters.
* `Secure`: the model's statements, each at the clauses of `𝓗` it reads: at a count at least the bound (`Secure`,
  `TrainingBounded`); where work is all that is accounted for, at the compute rate alone (`WorkBounded`); and where
  the memory and bandwidth audits cover every window, at the other three (`MemoryBounded`). The witnesses are at
  the instance of `Witness`.

`Definitions.System` holds each subprotocol: what it admits at its public parameters, its error, and the statement
that it enforces it.
-/
