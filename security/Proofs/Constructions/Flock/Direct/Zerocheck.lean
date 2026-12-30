module

public import constructions.Flock.Verifier.Sumchecks
public import Proofs.Flock.Soundness.Discharge.Composed.Inner.Zerocheck
public import Proofs.Constructions.Flock.Shared.Reduce

/-!
# The clear zerocheck's round fold, and its ties

`fold_claim`: the verifier's round fold `zerocheckRounds clear` is `Composed.Zerocheck`'s replayed `claim`
definitionally. `tie_ok`: in the clear, two equal values tie.
-/

@[expose] public section

set_option autoImplicit false

namespace FlockArgument.Direct

open Flock
open FlockSoundness.Discharge.Composed.Zerocheck (claim)
open FlockArgument.Shared (foldRounds)
open Verity.Flock.Argument.Verifier (clear zerocheckRounds zerocheckClaim Tie)

/-! ## The verifier's round fold is the replayed claim -/

theorem fold_claim (r rho : Array F128) (p : _root_.Flock.Proof) (cs : ℕ → F128) (z : F128) (N : ℕ)
    (hρ : ∀ i < N, rho[i]! = cs i) : ∀ n ≤ N,
    (foldRounds (zerocheckRounds clear) r p cs n (zerocheckClaim clear p z)).1 = claim p.zerocheck r rho z n
  | 0, _ => rfl
  | n + 1, hn => by
    rw [foldRounds, List.range'_concat, List.foldl_append, ← foldRounds, List.foldl_cons, List.foldl_nil,
      Nat.zero_add, Nat.one_mul, claim, ← fold_claim r rho p cs z N hρ n (by omega), hρ n (by omega)]
    rfl

/-! ## The two ties -/

theorem tie_ok (t : Tie) {x y : F128} (h : x = y) : clear.tie t x y = .ok #[] := by
  subst h
  have hb : (x == x) = true := by
    change (x.lo == x.lo && x.hi == x.hi) = true
    simp
  simp only [hb, ite_true]
  rfl

end FlockArgument.Direct
