import evidence.Constructions.Flock.Verifier.Sumchecks
import Proofs.Flock.Soundness.Discharge.Composed.Inner.Zerocheck

/-!
# The clear zerocheck accepts the honest message, stated on the verifier's dataflow

`zerocheck_ties`: on any transcript, the two zerocheck equations `sumchecks clear` ties (`P_c(z) = final_c` and
`claim = final_a · final_b`, at the coins it reads, as `Shared.sumchecks_ok` states them) pass on the honest prover's
message `message`, a function of the tables `a`, `b`, `c` with `a·b = c` and of the coins, wherever no outer coin is `1`.
The honest prover carries its two skip rows between rounds (`carried`) and answers from them (`answer`); the
mathematics is `Composed.Zerocheck`'s (`claim_honest`, `final_ab`, `c_eval`), and the verifier's round fold
`zerocheckRounds clear` is its replayed `claim` definitionally (`fold_claim`).
-/

set_option autoImplicit false

namespace FlockArgument.Direct

open Flock FlockLevel3
open FlockSoundness.Discharge.Composed.Zerocheck
open Verity.Flock.Argument.Verifier (clear Sumcheck zerocheckRounds valueC finalC zerocheckClaim Tie)

local notation "𝔽" => FlockLevel3.GF128

/-! ## The honest prover -/

/-- The prover's carry: the A-side and B-side skip rows, bound at the coins so far. -/
abbrev Tables := (ℕ → 𝔽) × (ℕ → 𝔽)

/-- Round `j` of `n`'s message `(G(1), G(∞))` from the carried tables. -/
noncomputable def answer (n : ℕ) (r : ℕ → 𝔽) (j : ℕ) (uv : Tables) : 𝔽 × 𝔽 :=
  (∑ y ∈ Finset.range (2 ^ (n - j - 1)), eqR r (j + 1) (n - j - 1) y * uv.1 (2 * y + 1) * uv.2 (2 * y + 1),
   ∑ y ∈ Finset.range (2 ^ (n - j - 1)), eqR r (j + 1) (n - j - 1) y *
     (uv.1 (2 * y + 1) + uv.1 (2 * y)) * (uv.2 (2 * y + 1) + uv.2 (2 * y)))

/-- The carry after `j` rounds: each binds its lowest variable at its coin. -/
noncomputable def carried (ρ : ℕ → 𝔽) (uv : Tables) : ℕ → Tables
  | 0 => uv
  | j + 1 => (foldLo (ρ j) (carried ρ uv j).1, foldLo (ρ j) (carried ρ uv j).2)

/-- **The honest prover's zerocheck message** over `n = m − 6` residual variables, for the tables `a`, `b`, `c` (value
at address `s + 64·x`), the zerocheck vector `r`, the residual coins `rho` and the skip coin `z`. -/
noncomputable def message (n : ℕ) (a b c : ℕ → 𝔽) (r rho : Array F128) (z : F128) : ZerocheckProof :=
  let uv := carried (coin rho) (skipAt a (GF128.of z), skipAt b (GF128.of z))
  { round1ab := (Array.range 64).map fun i =>
      (∑ x ∈ Finset.range (2 ^ n), eqR (coin r) 0 n x * skipAt a (nodeL i) x * skipAt b (nodeL i) x).val
    round1c := (Array.range 64).map fun i =>
      (∑ x ∈ Finset.range (2 ^ n), eqR (coin r) 0 n x * skipAt c (nodeL i) x).val
    rounds := (Array.range n).map fun j => ((answer n (coin r) j (uv j)).1.val, (answer n (coin r) j (uv j)).2.val)
    finalA := ((uv n).1 0).val
    finalB := ((uv n).2 0).val
    finalC := (∑ x ∈ Finset.range (2 ^ n), eqR (coin r) 0 n x * skipAt c (GF128.of z) x).val }

theorem carried_eq (ρ : ℕ → 𝔽) (u v : ℕ → 𝔽) : ∀ j, carried ρ (u, v) j = (foldN ρ j u, foldN ρ j v)
  | 0 => rfl
  | j + 1 => by rw [carried, carried_eq ρ u v j]; rfl

/-- The carried prover is `Composed.Zerocheck`'s honest prover. -/
theorem message_eq (n : ℕ) (a b c : ℕ → 𝔽) (r rho : Array F128) (z : F128) :
    message n a b c r rho z = honest n a b c r rho z := by
  simp only [message, honest, carried_eq, answer, roundMsg]

/-! ## The verifier's round fold is the replayed claim -/

/-- `n` rounds of a sumcheck at the coins `c 0, c 1, …` (`Shared.foldRounds`). -/
def foldRounds (s : Sumcheck F128) (coordinates : Array F128) (p : _root_.Flock.Proof) (c : ℕ → F128) (n : ℕ)
    (x : F128) : F128 × Array F128 :=
  (List.range' 0 n).foldl (fun st i => (s.next i coordinates st.1 (s.message p i) (c i), st.2.push (c i))) (x, #[])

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

/-- **The honest message passes the zerocheck's two ties**, at any coins: the vector `r` with no coordinate `1`, the
residual coins `cs` (read by the claim as `rho`) and the skip coin `z`. -/
theorem zerocheck_ok (n : ℕ) (a b c : ℕ → 𝔽) (hvalid : ∀ i < 2 ^ (n + 6), a i * b i = c i)
    (r rho : Array F128) (z : F128) (cs : ℕ → F128) (hρ : ∀ i < n, rho[i]! = cs i) (hr : ∀ k < n, r[k]! ≠ 1)
    (p : _root_.Flock.Proof) (hp : p.zerocheck = message n a b c r rho z) :
    clear.tie .cEval (valueC clear p z) (finalC clear p) = .ok #[] ∧
      clear.tie .zerocheckFinal (foldRounds (zerocheckRounds clear) r p cs n (zerocheckClaim clear p z)).1
        (clear.product p.zerocheck.finalA p.zerocheck.finalB) = .ok #[] := by
  rw [message_eq] at hp
  refine ⟨tie_ok _ ?_, tie_ok _ ?_⟩
  · show dot (lagrange nodesL den6Inv z) p.zerocheck.round1c = p.zerocheck.finalC
    rw [hp]
    exact c_eval n a b c r rho z
  · rw [fold_claim r rho p cs z n hρ n le_rfl, hp]
    exact final_ab n a b c r rho z hvalid hr

/-! ## At the coins a transcript holds -/

/-- Round `t.k + i`'s first coin, as `sample` reads it (`Shared.coin`). -/
def coinAt (t : _root_.Flock.Transcript) (i : ℕ) : F128 := (t.rounds[t.k + i]!).coins.getD 0 0

/-- The zerocheck vector: the pinned coordinates, then round `t.k + 1`'s coins (`Shared.coordinatesAt`). -/
def coordinatesAt (t : _root_.Flock.Transcript) : Array F128 := pinned ++ (t.rounds[t.k + 1]!).coins

/-- The residual coins, rounds `t.k + 3 + i`. -/
def residualAt (t : _root_.Flock.Transcript) (i : ℕ) : F128 := (t.rounds[t.k + 3 + i]!).coins.getD 0 0

/-- The zerocheck's rounds from `t` (`Shared.zerocheckAt clear`). -/
def zerocheckAt (m : ℕ) (p : _root_.Flock.Proof) (t : _root_.Flock.Transcript) : F128 × Array F128 :=
  foldRounds (zerocheckRounds clear) (coordinatesAt t) p (residualAt t) (m - 6) (zerocheckClaim clear p (coinAt t 2))

/-- **The clear zerocheck accepts the honest message** on any transcript `t`: the two ties `Shared.sumchecks_ok`
reads, at the coins `t` holds, where no outer coin is `1`. -/
theorem zerocheck_ties (m : ℕ) (a b c : ℕ → 𝔽) (hvalid : ∀ i < 2 ^ m, a i * b i = c i) (hm : 6 ≤ m)
    (t : _root_.Flock.Transcript) (hr : ∀ k < (t.rounds[t.k + 1]!).coins.size, (t.rounds[t.k + 1]!).coins[k]! ≠ 1)
    (p : _root_.Flock.Proof) (hp : p.zerocheck = message (m - 6) a b c (coordinatesAt t)
      ((Array.range (m - 6)).map (residualAt t)) (coinAt t 2)) :
    clear.tie .cEval (valueC clear p (coinAt t 2)) (finalC clear p) = .ok #[] ∧
      clear.tie .zerocheckFinal (zerocheckAt m p t).1 (clear.product p.zerocheck.finalA p.zerocheck.finalB) =
        .ok #[] :=
  zerocheck_ok (m - 6) a b c (by rw [Nat.sub_add_cancel hm]; exact hvalid) _ _ _ _
    (fun i hi => get_map_range _ hi) (fun k _ => pinned_append_ne_one _ hr k) p hp

end FlockArgument.Direct
