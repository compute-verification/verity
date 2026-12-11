module

public import Properties.Spec.Sound

/-!
# The verifier's entries of a run inside are its moves

`Spec.MovedAt`: the verifier's entry at index `i` of a log is its move by `build` on the entries before it that it
holds, each at some time: a message it sends, or the bit of a run inside it outputs, with that bit's bytes.
`Spec.Moved`: every spec is sound at 0 for each of the verifier's entries of a run inside being so.
-/

@[expose] public section

namespace Core.Spec

/-- What the verifier holds of `log` before index `i`, each entry at the time `τ` gives it. -/
def heldBefore (log : Log) (i : Nat) (τ : Entry → Nat) : Log :=
  (Log.of (log.extract 0 i) .verifier).map fun e => { e with time := τ e }

/-- **The verifier's entry at `i` is its move**: on some device, and on what it holds of the log before `i`, each entry
at some time, the verifier's move by `build` sends a message at the entry's run and place, or outputs there the bit of
a run inside whose bytes the entry has. -/
def MovedAt (S : Spec) (pp : S.Params) (x : S.Statement) (log : Log) (i : Nat) (hi : i < log.size) : Prop :=
  ∃ (d : Capabilities) (τ : Entry → Nat),
    (∃ rs b s pg kp, build S pp .verifier x () (heldBefore log i τ) d = .send log[i].run log[i].place rs b s pg kp) ∨
      ∃ res, build S pp .verifier x () (heldBefore log i τ) d = .output log[i].run log[i].place res ∧
        log[i].bytes = if res.isOk then ACCEPT else REJECT

/-- **The verifier's entries of a run inside are its moves**: every spec, at its parameters, on every statement, device
family and fuel, is sound at 0 for each of the verifier's entries of the run's log in a run inside (`MovedAt`). -/
def Moved : Prop :=
  ∀ (S : Spec) (pp : S.Params) (x : S.Statement) (device : Party → Nat → Capabilities) (fuel : Nat),
    S.SoundFor pp x device fuel (fun run => ∀ i (hi : i < run.log.size), run.log[i].sender = .verifier →
      run.log[i].run ≠ [] → MovedAt S pp x run.log i hi) 0

end Core.Spec
