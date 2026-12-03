module

public import Definitions.Model.Computation
public import Definitions.Model.Amounts
public import Definitions.Model.Hardware
public import Definitions.Model.Training
public import Definitions.Model.Bad
public import Definitions.Model.Bound
public import Definitions.Model.Witness
public import Definitions.Model.Secure
public import Definitions.Model.Subprotocol

/-!
# The model (trusted)

What Verity bounds, with no subprotocol named: the files here change with the hardware or with what is assumed of
machine learning, and with nothing else. Security is `𝓗 ∩ 𝒜 ∩ ℬ = ∅`: no computation is feasible on the hardware,
consistent with the amounts the subprotocols establish, and prohibited. Each set is a predicate on a computation
alone, at public parameters, and none reads another.

* `Computation`: a computation, everything the machines did, and the frame of servers and windows it is measured at.
* `Amounts`: `𝒜`, the computations consistent with the amounts, one clause for each amount at each window.
* `Hardware`: `𝓗`, the computations a hardware can run.
* `Training`: a training bound, the one place an assumption about machine learning enters.
* `Bad`: `ℬ`, the computations that hold a reference training algorithm of more than a count.
* `Bound`: the bound on training, a function of the hardware, the training bound and the amounts.
* `Secure`: the model's statement, `M ∈ 𝓗 ∧ M ∈ 𝒜 → M ∉ ℬ` at a count at least the bound, with its witnesses at the
  instance of `Witness`.
* `Subprotocol`: the form a subprotocol's guarantee has, and that subprotocols run together enforce every one's
  property with their errors added.

`Definitions.System` holds each subprotocol: the amount it establishes at its public parameters, its error, and the
statement that it does.
-/
