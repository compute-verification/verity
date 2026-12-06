module

public import Definitions.Model.Computation
public import Definitions.Model.Amounts
public import Definitions.Model.Hardware
public import Definitions.Model.Witness
public import Definitions.Model.Argument
public import Definitions.Model.Declared
public import Definitions.Model.Circuits
public import Definitions.Model.Resources
public import Definitions.Model.Goals
public import Definitions.Model.Specification

/-!
# The model (trusted)

What Verity bounds, with no subprotocol named: the files here change with the hardware or with what is assumed of
machine learning, and with nothing else. Security is that no computation is feasible on the hardware, in every
subprotocol's set and prohibited: `𝓗 ∩ D ∩ ℬ = ∅`, with `D` what the subprotocols' sets give. Each set is a
predicate on a computation alone, at public parameters, and none reads another.

* `Argument`: one run of the protocol, the prover against the attester and the verifier, whose one outcome is
  the transcript; the attester, an honest party; a layer, a sound layer and the composition claim, the other ways
  guarantees are built from guarantees, and the security argument for any sets of computations; the public
  parameters (`Parameters`), which name the enabled subprotocols, the feasible computations and the prohibited
  ones; and the one statement, over every value of them (`Secure`): where the enabled subprotocols are a stack of
  sound layers (`Layer.SoundIn`) that excludes the prohibited computations (`Parameters.Excludes`), an accepted
  run is not prohibited, outside their errors added. A configuration is a value of the public parameters.
* `Specification`: a protocol specification, its rounds each a prover's and a verifier's randomness space and
  function, a deadline and a `sent_at`; the verifier's side, its outputs, whether a transcript is on time and the
  honest prover, which the specification gives; a subprotocol, a specification with an enforced set and an
  error; the protocol as subprotocols applied in order (`ProtocolCompiler.Stack`); and the rule that takes each one's
  guarantee in its own game to the protocol's soundness (`StackSound`).
* `Declared`: the declared circuit by the end of each interval, which only grows (`DeclaredGrows`).
* `Computation`: a computation, everything the machines did, and the frame of servers and windows it is measured at.
* `Hardware`: `𝓗`, the computations a hardware can run, a clause for each of its limits.
* `Amounts`: the computations consistent with the amounts the audits account for, one clause for each amount at
  each window.
* `Circuits`: the sets in the cut bound's vocabulary, each a predicate on the developer's circuit: all but a few
  gates are blocks that read little (`InBlocks`), which the declared gates as inference blocks give with few
  undeclared gates, and each server's window as a block gives with what it carries in and what is delivered to it
  accounted for; and `ℬ`, the training circuits of more than a count; with the calculator `macBound` and the
  statements `BlocksBounded`, `InferenceBounded`, `WorkAccounted`, `MemoryAccounted`, `LinksAccounted` and
  `ReadsAccounted`.
* `Resources`: a resource as a quantity, a charge on each gate, and the sets stated in it: the whole computation
  uses at most a limit, the declared circuit's gates use at least an amount, the gates outside it use at most what
  is left (`OutsideBounded`); the hardware's limits on work, bits held and bits delivered (`Limits`); what the
  prohibited computations need outside the declared circuit (`Needs`); and the argument at any resources and any
  prohibited computations, a fact about sets (`Exhausted`).
* `Goals`: the goals beside soundness, as definitions: completeness, over every auxiliary input, with the rule
  that builds it for a list of subprotocols, non-interference, efficiency and privacy.
* `Witness`: the one small run the model's witnesses are stated at.

`Definitions.System` holds each subprotocol as a layer: its set at its public parameters, its error, and the
statement that the protocol is sound for it.
-/
