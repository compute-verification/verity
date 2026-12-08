module

public import Properties.Spec.Sound

/-!
# A run's bit is its last round's check

`Spec.Accepted`: in a log, the verifier's move by `build`, on the entries of the log it holds but the last, each at some
time, is the run's bit, and it accepts. `BitAccepted`: in the game against every prover, a run whose bit is 1 has its
log, up to its bit (`Spec.resultOf`), accepted so, with probability 1; that is, every spec is sound for it at 0.
`SoundOfAccepted` is its corollary: a spec is sound at 0 for every property of runs that such a last move gives.

The bit is not `Spec.verdictAt` on what the verifier holds: `verdictAt` computes again the bit of each run inside the
run, at one clock's reading, where the game's verifier read each such bit as it was output, at the reading then.
-/

@[expose] public section

namespace Core.Spec

open scoped ENNReal

/-- **The verifier accepts `log` at its last round**: on some device, and on the entries of `log` that it holds but the
last, each at some time, the verifier's move by `build` is the bit of the run itself, and it accepts. -/
def Accepted (S : Spec) (pp : S.Params) (x : S.Statement) (log : Log) : Prop :=
  ∃ (held : Log) (d : Device) (place : Nat) (τ : Entry → Nat),
    held = (log.of .verifier).pop.map (fun e => { e with time := τ e }) ∧
      build S pp .verifier x () held d = .output [] place (.ok ())

/-- **A run's bit is its verifier's last move**: every spec, at its parameters, on every statement, device family and fuel,
is sound at 0 for its run's log up to its bit being accepted (`Accepted`). -/
def BitAccepted : Prop :=
  ∀ (S : Spec) (pp : S.Params) (x : S.Statement) (device : Party → Nat → Device) (fuel : Nat),
    S.SoundFor pp x device fuel (fun run => Accepted S pp x (resultOf run.log).log) 0

/-- **A spec is sound at 0 for what its last move gives**: where every log `Accepted` holds of gives `G` of its run, `S` is
sound for `G` of the run up to its bit at 0, on every device family and for every fuel. -/
def SoundOfAccepted : Prop :=
  ∀ (S : Spec) (pp : S.Params) (x : S.Statement) (G : Run → Prop),
    (∀ log, Accepted S pp x (resultOf log).log → G (resultOf log)) →
      ∀ device fuel, S.SoundFor pp x device fuel (fun run => G (resultOf run.log)) 0

end Core.Spec
