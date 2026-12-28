import Proofs.Constructions.Poub.Play
import Proofs.Constructions.Poub.Compose
import Proofs.Poub.RemoteHeld.Binding

/-!
# PoUB: the receipts' binding term, bounded, for any strategy on Core's `play`

`sampling_play` leaves the receipts' binding term, a quantity of the strategy. Here it is bounded.

* **The fork form at any draw** (`binding_le`, `binding_le_cr`). The proof for the keyed draw
  (`ResourceAccounting.SecurityProofs.Remote.ReceiptsBindingOfFork`) reads the draw at two steps only: every opened set
  lies in `L_t`, and holds at most `s_t` receipts. With the draw `O` a parameter and those two as hypotheses, the
  binding term is at most `Σ_t √(|L_t|·k_t·(fork_t + split_t))`, the split counted only where both openings are
  accepted (`SplitShown`), which is all the argument uses. The draw the check makes meets both (`openings_spec`), so
  `rawBindingBound : RawBindingBound`.
* **No split on the graph** (`shown_fixed`, `splitShown_graph`). On the graph the prover's first turn is delivered the
  seed alone and answers with every window's roots; the closing coins are delivered to its second turn. A `Strategy`
  reads only what was delivered, so every window's record is a function of the seed (`window_fixed`), and a receipt
  accepted at two values of the closing coins has one verifier, root and rank. This is the graph's order of delivery,
  no assumption on the prover. The deployed session's order (window `t`'s coins before window `t + 1`'s roots) is not
  covered: there window `t`'s roots would have to be shown fixed by its cut.
* **The bound** (`binding_graph`, `binding_graph_fork`). For every strategy, with `U_t` a bound on window `t`'s receipts
  at every outcome, the binding term is at most `Σ_t √(U_t·1,024·fork_t)`, and under claim `cr/sha-512` at window `t`'s
  fork finder, at `q_t` SHA-512 calls, at most `Σ_t √(U_t·1,024)·q_t/2^256.5`. `U_t ≤ 2^64 − 1` always
  (`size_le_most`). The claim at a finder fails only where two runs exhibit a collision (`strictBirthday_of_no_find`).
* **The headlines** (`sampling_play_bound`, `sampling_play_even_bound`, `credited_play_bound`): `Play.lean`'s three at
  the deployed session, the binding term replaced by that sum; and as numbers (`term_le`, `sum_le`, `binding_numbers`,
  `error_most`).
-/

set_option autoImplicit false
set_option exponentiation.threshold 600

namespace Verity.Constructions.Poub.Binding

open Finset ResourceAccounting.TS ResourceAccounting.Remote.Sample Pouw.RelativeSecurity
open ResourceAccounting.SecurityProofs.TS.Plurality (Frk)
open ResourceAccounting.SecurityProofs.Remote.Binding (sum_prob_le cont_left cont_swap toReal_pr claims_pr)

variable {n κ : ℕ} {X : Type}

/-! ## The fork form, at any draw -/

/-- **Window `t`'s roots split under two accepted openings**: some receipt the window opens in `ω` and in its
continuation on `ζ` is accepted in both, at a verifier, root or rank that differs between them. `Receipts.Split` without
the two acceptances. -/
def SplitShown (R : Receipts n κ X) (O : Fin n → SampleCoins n κ X → Finset ℕ) (t : Fin n)
    (ω ζ : SampleCoins n κ X) : Prop :=
  ∃ p ∈ O t ω, p ∈ O t (cont t ω ζ) ∧
    Hash.RowLeaf.accepts R.hash R.hash (R.verifier t ω p) (R.root t ω p) (R.rank t ω p) (R.opened t ω p) ∧
    Hash.RowLeaf.accepts R.hash R.hash (R.verifier t (cont t ω ζ) p) (R.root t (cont t ω ζ) p)
      (R.rank t (cont t ω ζ) p) (R.opened t (cont t ω ζ) p) ∧
    ¬ (R.verifier t (cont t ω ζ) p = R.verifier t ω p ∧ R.root t (cont t ω ζ) p = R.root t ω p ∧
      R.rank t (cont t ω ζ) p = R.rank t ω p)

theorem splitShown_le_split [Fintype X] (R : Receipts n κ X) (O : Fin n → SampleCoins n κ X → Finset ℕ) (t : Fin n) :
    prob (fun y : SampleCoins n κ X × SampleCoins n κ X => SplitShown R O t y.1 y.2) ≤ (R.split O t).toReal := by
  rw [Receipts.split, toReal_pr]
  exact prob_mono fun y ⟨p, hp, hp', _, _, h⟩ => ⟨p, hp, hp', h⟩

/-- **Window `t`'s share of the binding term, at any draw `O`** whose opened sets lie in `L` and hold at most `k`
receipts: at most `√(|L|·k·(fork_t + Pr[SplitShown]))`. -/
theorem window_le [Fintype X] (R : Receipts n κ X) (O : Fin n → SampleCoins n κ X → Finset ℕ) (t : Fin n)
    (L : Finset ℕ) (k : ℕ) (hL : ∀ ω, O t ω ⊆ L) (hk : ∀ ω, (O t ω).card ≤ k) :
    prob (fun ω => ∃ p ∈ O t ω, R.Moved O t ω p) ≤
      √(L.card * k * ((R.fork O t).toReal +
        prob (fun y : SampleCoins n κ X × SampleCoins n κ X => SplitShown R O t y.1 y.2))) := by
  set a : ℕ → ℝ := fun p => prob (ResourceAccounting.SecurityProofs.TS.Plurality.Mov (cont t) (R.Shows O t p)) with ha
  set Fk : ℕ → SampleCoins n κ X × SampleCoins n κ X → Prop := fun p y => Frk (cont t) (R.Shows O t p) y.1 y.2
    with hFk
  have h1 : prob (fun ω => ∃ p ∈ O t ω, R.Moved O t ω p) ≤ ∑ p ∈ L, a p := by
    refine (prob_mono fun ω hω => ?_).trans
      (prob_exists_le L fun p ω => ResourceAccounting.SecurityProofs.TS.Plurality.Mov (cont t) (R.Shows O t p) ω)
    obtain ⟨p, hp, hacc, hne⟩ := hω
    exact ⟨p, hL ω hp, (R.opened t ω p).row, ⟨hp, hacc, rfl⟩, hne⟩
  have hsq : ∀ p, a p ^ 2 ≤ prob (Fk p) := fun p =>
    ResourceAccounting.SecurityProofs.TS.Plurality.moved_le_forked (opens := R.Shows O t p) (cont_left t) (cont_swap t)
  have hsum : ∑ p ∈ L, prob (Fk p) ≤ k * prob (fun y => ∃ p ∈ L, Fk p y) :=
    sum_prob_le L Fk (fun y => O t y.1) k (fun p y h => by
      obtain ⟨v, v', ⟨hp, -⟩, -⟩ := h
      exact hp) (fun y => hk y.1)
  have hbreak : prob (fun y => ∃ p ∈ L, Fk p y) ≤ (R.fork O t).toReal +
      prob (fun y : SampleCoins n κ X × SampleCoins n κ X => SplitShown R O t y.1 y.2) := by
    rw [Receipts.fork, toReal_pr]
    refine (prob_mono fun y hy => ?_).trans (prob_or_le _ _)
    obtain ⟨p, -, v, v', ⟨hp, hac, rfl⟩, ⟨hp', hac', rfl⟩, hne⟩ := hy
    by_cases hf : R.verifier t (cont t y.1 y.2) p = R.verifier t y.1 p ∧
        R.root t (cont t y.1 y.2) p = R.root t y.1 p ∧ R.rank t (cont t y.1 y.2) p = R.rank t y.1 p
    · left
      obtain ⟨hv, hr, hk'⟩ := hf
      rw [hv, hr, hk'] at hac'
      rcases Hash.SecurityProofs.RowBinding R.hash R.hash _ _ _ _ _ hac hac' with h | h | h
      · exact absurd h hne
      · exact ⟨p, hp, hp', Or.inl (by rw [hv, hk']; exact h)⟩
      · exact ⟨p, hp, hp', Or.inr (by rw [hv]; exact h)⟩
    · exact Or.inr ⟨p, hp, hp', hac, hac', hf⟩
  have hA : 0 ≤ ∑ p ∈ L, a p := Finset.sum_nonneg fun p _ => prob_nonneg _
  have hfin : (∑ p ∈ L, a p) ^ 2 ≤ L.card * k * ((R.fork O t).toReal +
      prob (fun y : SampleCoins n κ X × SampleCoins n κ X => SplitShown R O t y.1 y.2)) := by
    calc (∑ p ∈ L, a p) ^ 2 ≤ L.card * ∑ p ∈ L, a p ^ 2 := sq_sum_le_card_mul_sum_sq
      _ ≤ L.card * ∑ p ∈ L, prob (Fk p) :=
          mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun p _ => hsq p) (Nat.cast_nonneg _)
      _ ≤ L.card * (k * ((R.fork O t).toReal +
            prob (fun y : SampleCoins n κ X × SampleCoins n κ X => SplitShown R O t y.1 y.2))) :=
          mul_le_mul_of_nonneg_left (hsum.trans (mul_le_mul_of_nonneg_left hbreak (Nat.cast_nonneg _)))
            (Nat.cast_nonneg _)
      _ = _ := by ring
  exact h1.trans ((Real.sqrt_sq hA).symm.le.trans (Real.sqrt_le_sqrt hfin))

/-- **The receipts' binding term in its fork form, at any draw**: at most `Σ_t √(|L_t|·k_t·(fork_t + Pr[SplitShown_t]))`
where window `t`'s opened sets lie in `L_t` and hold at most `k_t` receipts. No hash is assumed. -/
theorem binding_le [Fintype X] (R : Receipts n κ X) (O : Fin n → SampleCoins n κ X → Finset ℕ) (L : Fin n → Finset ℕ)
    (k : Fin n → ℕ) (hL : ∀ t ω, O t ω ⊆ L t) (hk : ∀ t ω, (O t ω).card ≤ k t) :
    (R.binding O).toReal ≤ ∑ t, √((L t).card * k t * ((R.fork O t).toReal +
      prob (fun y : SampleCoins n κ X × SampleCoins n κ X => SplitShown R O t y.1 y.2))) := by
  rw [Receipts.binding, toReal_pr]
  refine (prob_mono fun ω hω => ?_).trans ((prob_exists_le Finset.univ fun t ω =>
    ∃ p ∈ O t ω, R.Moved O t ω p).trans
      (Finset.sum_le_sum fun t _ => window_le R O t (L t) (k t) (hL t) (hk t)))
  obtain ⟨t, h⟩ := hω
  exact ⟨t, Finset.mem_univ _, h⟩

/-- A fork break is a collision the window's fork finder outputs, at any draw. -/
theorem fork_le_finder [Fintype X] [Nonempty X] (R : Receipts n κ X) (O : Fin n → SampleCoins n κ X → Finset ℕ)
    (t : Fin n) (q : ℕ) : (R.fork O t).toReal ≤ (R.finder O t q).Pr (fun u => (R.hash u).bytes) := by
  rw [Receipts.fork, toReal_pr, Claims.Finder.Pr, claims_pr]
  refine prob_mono (Ω := SampleCoins n κ X × SampleCoins n κ X) fun y hy => ?_
  have hex : ∃ uv, R.Finds O t y.1 y.2 uv := by
    obtain ⟨p, hp, hp', h | h⟩ := hy
    · obtain ⟨u, hu, v, hv, hc⟩ := h
      exact ⟨(u, v), hc, p, hp, hp', Or.inl ⟨hu, hv⟩⟩
    · obtain ⟨u, hu, v, hv, hc⟩ := h
      exact ⟨(u, v), hc, p, hp, hp', Or.inr ⟨hu, hv⟩⟩
  refine ⟨hex.choose.1, hex.choose.2, ?_, hex.choose_spec.1⟩
  simp [Receipts.finder, hex]

/-- **The binding term under `cr/sha-512`, at any draw**: at most `Σ_t √(|L_t|·k_t·(q_t²/2^513 + Pr[SplitShown_t]))`. -/
theorem binding_le_cr [Fintype X] [Nonempty X] (R : Receipts n κ X) (O : Fin n → SampleCoins n κ X → Finset ℕ)
    (L : Fin n → Finset ℕ) (k q : Fin n → ℕ) (hL : ∀ t ω, O t ω ⊆ L t) (hk : ∀ t ω, (O t ω).card ≤ k t)
    (hq : ∀ t, Claims.StrictBirthday (fun u => (R.hash u).bytes) (R.finder O t (q t))) :
    (R.binding O).toReal ≤ ∑ t, √((L t).card * k t * ((q t : ℝ) ^ 2 / 2 ^ (513 : ℝ) +
      prob (fun y : SampleCoins n κ X × SampleCoins n κ X => SplitShown R O t y.1 y.2))) := by
  refine (binding_le R O L k hL hk).trans (Finset.sum_le_sum fun t _ => Real.sqrt_le_sqrt ?_)
  refine mul_le_mul_of_nonneg_left (add_le_add ?_ le_rfl) (by positivity)
  exact (fork_le_finder R O t (q t)).trans (hq t (q t) fun _ => le_rfl)

/-- Where a receipt accepted at `ω` and at a continuation from window `t`'s cut has one verifier, root and rank, no
window's roots split under two accepted openings. -/
theorem prob_splitShown [Fintype X] (R : Receipts n κ X) (O : Fin n → SampleCoins n κ X → Finset ℕ) (t : Fin n)
    (hF : ∀ ω ζ, ¬ SplitShown R O t ω ζ) :
    prob (fun y : SampleCoins n κ X × SampleCoins n κ X => SplitShown R O t y.1 y.2) = 0 := by
  have : (fun y : SampleCoins n κ X × SampleCoins n κ X => SplitShown R O t y.1 y.2) = fun _ => False :=
    funext fun y => propext ⟨hF y.1 y.2, False.elim⟩
  rw [this]
  unfold prob Claims.prUniform
  simp

/-- **Fixed roots, in the fork form, at any draw**: with no split under two accepted openings the binding term is at
most `Σ_t √(|L_t|·k_t·fork_t)`, `fork_t` the chance that two runs from window `t`'s cut hash a SHA-512 collision between
the checks of one receipt's two openings. No hash is assumed. -/
theorem binding_le_fork [Fintype X] (R : Receipts n κ X) (O : Fin n → SampleCoins n κ X → Finset ℕ)
    (L : Fin n → Finset ℕ) (k : Fin n → ℕ) (hL : ∀ t ω, O t ω ⊆ L t) (hk : ∀ t ω, (O t ω).card ≤ k t)
    (hF : ∀ t ω ζ, ¬ SplitShown R O t ω ζ) :
    (R.binding O).toReal ≤ ∑ t, √((L t).card * k t * (R.fork O t).toReal) := by
  refine (binding_le R O L k hL hk).trans (le_of_eq (Finset.sum_congr rfl fun t _ => ?_))
  rw [prob_splitShown R O t (hF t), add_zero]

/-- **Fixed roots, under `cr/sha-512`, at any draw**: with no split under two accepted openings the binding term is at
most `Σ_t √(|L_t|·k_t)·q_t/2^256.5`. -/
theorem binding_le_fixed [Fintype X] [Nonempty X] (R : Receipts n κ X) (O : Fin n → SampleCoins n κ X → Finset ℕ)
    (L : Fin n → Finset ℕ) (k q : Fin n → ℕ) (hL : ∀ t ω, O t ω ⊆ L t) (hk : ∀ t ω, (O t ω).card ≤ k t)
    (hq : ∀ t, Claims.StrictBirthday (fun u => (R.hash u).bytes) (R.finder O t (q t)))
    (hF : ∀ t ω ζ, ¬ SplitShown R O t ω ζ) :
    (R.binding O).toReal ≤ ∑ t, √((L t).card * k t) * q t / 2 ^ (256.5 : ℝ) := by
  refine (binding_le_cr R O L k q hL hk hq).trans (le_of_eq (Finset.sum_congr rfl fun t _ => ?_))
  have h2 : √((2 : ℝ) ^ (513 : ℝ)) = 2 ^ (256.5 : ℝ) := by
    rw [Real.sqrt_eq_rpow, ← Real.rpow_mul (by norm_num)]
    norm_num
  rw [prob_splitShown R O t (hF t), add_zero, Real.sqrt_mul (by positivity), Real.sqrt_div (by positivity),
    Real.sqrt_sq (by positivity), h2, mul_div_assoc]

/-- **The claim fails only on an exhibited collision**: where no two runs from window `t`'s cut hash two different
messages of one digest between the checks of one receipt's two openings, the window's fork finder meets
`cr/sha-512` at every cost. -/
theorem strictBirthday_of_no_find [Fintype X] [Nonempty X] (R : Receipts n κ X)
    (O : Fin n → SampleCoins n κ X → Finset ℕ) (t : Fin n) (q : ℕ) (h : ∀ ω ζ uv, ¬ R.Finds O t ω ζ uv) :
    Claims.StrictBirthday (fun u => (R.hash u).bytes) (R.finder O t q) := by
  intro q' _
  have h0 : (R.finder O t q).Pr (fun u => (R.hash u).bytes) ≤ 0 := by
    rw [Claims.Finder.Pr, claims_pr]
    refine (prob_mono (Ω := SampleCoins n κ X × SampleCoins n κ X) (q := fun _ => False) fun y hy => ?_).trans
      (by unfold prob Claims.prUniform; simp)
    obtain ⟨u, v, ho, -⟩ := hy
    have hn : ¬ ∃ uv, R.Finds O t y.1 y.2 uv := fun ⟨uv, hf⟩ => h _ _ _ hf
    simp [Receipts.finder, hn] at ho
  exact h0.trans (by positivity)

/-! ## The draw the check makes -/

section Raw

open ResourceAccounting.SecurityProofs.Remote

variable {m : ℕ} {s : Fin n → ℕ}

/-- The draw's units are at most its sample count. -/
theorem sample_card {k N : ℕ} {src : ByteArray} {us : Array ℕ} {read : ℕ}
    (h : Spot.Draw.sampleUnits (.subset k) N src = .ok (us, read)) : us.toList.toFinset.card ≤ k := by
  unfold Spot.Draw.sampleUnits at h
  cases hw : (Flock.Draw.drawWith (fun _ need => Spot.Draw.take src need) (.subset k) N).run 0 with
  | error w => rw [hw] at h; cases h
  | ok x =>
    obtain ⟨_ | d, r⟩ := x <;> rw [hw] at h <;> cases h
    unfold Flock.Draw.drawWith at hw
    dsimp only at hw
    rw [StateT.run_bind] at hw
    cases ho : (Flock.Draw.onWith (fun need => Spot.Draw.take src need) (2 * k * Flock.Draw.width N + 64)
        (Flock.Draw.subset k N)).run 0 with
    | error w => rw [ho] at hw; cases hw
    | ok y =>
      obtain ⟨v, r'⟩ := y
      obtain ⟨_, D, rfl, -, -, -, hD, -⟩ := Properties.Spot.SecurityProofs.onWith_take src _ (by omega) _ 0 _ _ ho
      rw [ho] at hw
      cases hw
      obtain ⟨π, -, -, hm⟩ := FlockSoundness.Discharge.Exec.subset_spec hD
      refine (Finset.card_le_card (t := (Finset.range k).image π) fun u hu => ?_).trans
        (Finset.card_image_le.trans (Finset.card_range k).le)
      obtain ⟨i, hi, rfl⟩ := (hm u).1 (by simpa using hu)
      exact Finset.mem_image.2 ⟨i, Finset.mem_range.2 hi, rfl⟩

theorem openings_spec (D : Run n m s κ X) (t : Fin n) (ω : SampleCoins n κ X) :
    (RawSample.openings D t ω).card ≤ D.samples t ω ∧ ∀ p ∈ RawSample.openings D t ω, p < D.size t ω := by
  unfold RawSample.openings RawSample.openedRaw
  cases h : Spot.Draw.sampleUnits (.subset (D.samples t ω)) (D.size t ω)
      (Properties.Spot.bytesOf (RawSample.coinBytes (ω.2 t))) with
  | error e => simp
  | ok r =>
    obtain ⟨us, rd⟩ := r
    exact ⟨sample_card h, fun p hp => sample_lt h (by simpa using hp)⟩

/-- The draw opens at most `s_t` receipts of window `t`. -/
theorem openings_card_le (D : Run n m s κ X) (t : Fin n) (ω : SampleCoins n κ X) : (RawSample.openings D t ω).card ≤ s t :=
  (openings_spec D t ω).1.trans (min_le_left _ _)

/-- The draw opens receipts below the window's size. -/
theorem openings_subset (D : Run n m s κ X) (t : Fin n) (ω : SampleCoins n κ X) {U : ℕ} (hU : (D.size t ω : ℕ) ≤ U) :
    RawSample.openings D t ω ⊆ Finset.range U :=
  fun p hp => Finset.mem_range.2 (((openings_spec D t ω).2 p hp).trans_le hU)

/-- **`RawBindingBound`, proved**: `ReceiptsBindingOfCR` at the draw the check makes. -/
theorem rawBindingBound : RawBindingBound := by
  intro n m s κ X _ _ D R L q hL hq
  refine (binding_le_cr R (RawSample.openings D) L s q hL (openings_card_le D) hq).trans
    (Finset.sum_le_sum fun t _ => Real.sqrt_le_sqrt ?_)
  exact mul_le_mul_of_nonneg_left (add_le_add le_rfl (splitShown_le_split R (RawSample.openings D) t)) (by positivity)

end Raw

end Verity.Constructions.Poub.Binding

namespace Verity.Constructions.Poub.InGraph

open Rounds Rounds.Execution
open _root_.Poub _root_.Poub.Session Properties.Poub ResourceAccounting.Remote.Sample
  ResourceAccounting.SecurityProofs.Remote.RawSample

variable {κ : ℕ} {X' : Type}

/-! ## No split on the graph -/

/-- A receipt whose opening is accepted is of a log that replays: where the replay fails no opening is presented. -/
theorem replay_of_accepts {p : P2Protocol.Params} {c : P2Protocol.Commitment} {A : Strategy κ X'} {t : Fin 6}
    {ω : SampleCoins 6 κ X'} {u : ℕ}
    (h : Hash.RowLeaf.accepts (receipts p c A).hash (receipts p c A).hash ((receipts p c A).verifier t ω u)
      ((receipts p c A).root t ω u) ((receipts p c A).rank t ω u) ((receipts p c A).opened t ω u)) :
    ∃ s, P2Protocol.replay p c (A ω) = .ok s := by
  cases hr : P2Protocol.replay p c (A ω) with
  | ok s => exact ⟨s, rfl⟩
  | error w =>
    have : ((receipts p c A).opened t ω u).salt = [] := by simp only [receipts, hr]
    have hs := h.2.1
    rw [this] at hs
    exact absurd hs (by decide)

theorem receipts_hash (p : P2Protocol.Params) (c : P2Protocol.Commitment) (A : Strategy κ X') :
    (receipts p c A).hash = Verity.sha512 := by
  simp only [receipts]

/-- A receipt's verifier, root and rank read its log only through its window's record and lengths, in the session the
log replays to. -/
theorem fields_congr {p : P2Protocol.Params} {c : P2Protocol.Commitment} {A : Strategy κ X'} {t : Fin 6}
    {ω ω' : SampleCoins 6 κ X'} {s s' : State} (hs : P2Protocol.replay p c (A ω) = .ok s)
    (hs' : P2Protocol.replay p c (A ω') = .ok s') (e1 : s.record t = s'.record t) (e2 : lengths s t = lengths s' t)
    (u : ℕ) :
    (receipts p c A).verifier t ω' u = (receipts p c A).verifier t ω u ∧
      (receipts p c A).root t ω' u = (receipts p c A).root t ω u ∧
      (receipts p c A).rank t ω' u = (receipts p c A).rank t ω u := by
  refine ⟨?_, ?_, ?_⟩ <;> simp only [receipts, hs, hs', e1, e2]

/-- **A receipt accepted at two values of the closing coins has one verifier, root and rank**, for every prover on the
graph: its window's record is fixed by the seed (`window_fixed`), which is all the prover's first turn is delivered. -/
theorem shown_fixed (σ : Prover) (B : Boundary) (p : P2Protocol.Params) (c : P2Protocol.Commitment) (z : Measurement)
    (seedOf : X' → Message) (coinMsg : (Fin 6 → Pous.Bits κ) → Message) (t : Fin 6) (ω ζ : SampleCoins 6 κ X') (u : ℕ)
    (h : Hash.RowLeaf.accepts (receipts p c (σ.strategy B p c z seedOf coinMsg)).hash
      (receipts p c (σ.strategy B p c z seedOf coinMsg)).hash
      ((receipts p c (σ.strategy B p c z seedOf coinMsg)).verifier t ω u)
      ((receipts p c (σ.strategy B p c z seedOf coinMsg)).root t ω u)
      ((receipts p c (σ.strategy B p c z seedOf coinMsg)).rank t ω u)
      ((receipts p c (σ.strategy B p c z seedOf coinMsg)).opened t ω u))
    (h' : Hash.RowLeaf.accepts (receipts p c (σ.strategy B p c z seedOf coinMsg)).hash
      (receipts p c (σ.strategy B p c z seedOf coinMsg)).hash
      ((receipts p c (σ.strategy B p c z seedOf coinMsg)).verifier t (cont t ω ζ) u)
      ((receipts p c (σ.strategy B p c z seedOf coinMsg)).root t (cont t ω ζ) u)
      ((receipts p c (σ.strategy B p c z seedOf coinMsg)).rank t (cont t ω ζ) u)
      ((receipts p c (σ.strategy B p c z seedOf coinMsg)).opened t (cont t ω ζ) u)) :
    (receipts p c (σ.strategy B p c z seedOf coinMsg)).verifier t (cont t ω ζ) u =
        (receipts p c (σ.strategy B p c z seedOf coinMsg)).verifier t ω u ∧
      (receipts p c (σ.strategy B p c z seedOf coinMsg)).root t (cont t ω ζ) u =
        (receipts p c (σ.strategy B p c z seedOf coinMsg)).root t ω u ∧
      (receipts p c (σ.strategy B p c z seedOf coinMsg)).rank t (cont t ω ζ) u =
        (receipts p c (σ.strategy B p c z seedOf coinMsg)).rank t ω u := by
  obtain ⟨s, hs⟩ := replay_of_accepts h
  obtain ⟨s', hs'⟩ := replay_of_accepts h'
  obtain ⟨e1, e2⟩ := window_fixed σ B p c z (seedOf ω.1) (coins := coinMsg ω.2) (coins' := coinMsg (cont t ω ζ).2)
    hs hs' t
  exact fields_congr hs hs' e1 e2 u

/-- **No split on the graph**: for every prover, no window's roots split under two accepted openings. -/
theorem splitShown_graph (σ : Prover) (B : Boundary) (p : P2Protocol.Params) (c : P2Protocol.Commitment)
    (z : Measurement) (seedOf : X' → Message) (coinMsg : (Fin 6 → Pous.Bits κ) → Message)
    (O : Fin 6 → SampleCoins 6 κ X' → Finset ℕ) (t : Fin 6) (ω ζ : SampleCoins 6 κ X') :
    ¬ Binding.SplitShown (receipts p c (σ.strategy B p c z seedOf coinMsg)) O t ω ζ :=
  fun ⟨u, _, _, h, h', hne⟩ => hne (shown_fixed σ B p c z seedOf coinMsg t ω ζ u h h')

/-! ## The binding term, bounded -/

/-- **The receipts' binding term of every prover on the graph**: at most `Σ_t √(U_t·1,024)·q_t/2^256.5`, where `U_t`
bounds window `t`'s receipts at every outcome and window `t`'s fork finder, at `q_t` SHA-512 calls, meets claim
`cr/sha-512`. -/
theorem binding_graph [Fintype X'] [Nonempty X'] (σ : Prover) (B : Boundary) (p : P2Protocol.Params)
    (c : P2Protocol.Commitment) (z : Measurement) (seedOf : X' → Message) (coinMsg : (Fin 6 → Pous.Bits κ) → Message)
    (blocks : Nat → ByteArray) (U q : Fin 6 → ℕ)
    (hU : ∀ t ω, ((run p c blocks (σ.strategy B p c z seedOf coinMsg)).size t ω : ℕ) ≤ U t)
    (hq : ∀ t, Claims.StrictBirthday (fun u => (Verity.sha512 u).bytes)
      ((receipts p c (σ.strategy B p c z seedOf coinMsg)).finder
        (openings (run p c blocks (σ.strategy B p c z seedOf coinMsg))) t (q t))) :
    ((receipts p c (σ.strategy B p c z seedOf coinMsg)).binding
        (openings (run p c blocks (σ.strategy B p c z seedOf coinMsg)))).toReal ≤
      ∑ t, √((U t : ℝ) * 1024) * q t / 2 ^ (256.5 : ℝ) := by
  have hq' : ∀ t, Claims.StrictBirthday (fun u => ((receipts p c (σ.strategy B p c z seedOf coinMsg)).hash u).bytes)
      ((receipts p c (σ.strategy B p c z seedOf coinMsg)).finder
        (openings (run p c blocks (σ.strategy B p c z seedOf coinMsg))) t (q t)) := fun t => by
    rw [receipts_hash]; exact hq t
  have h := Binding.binding_le_fixed (receipts p c (σ.strategy B p c z seedOf coinMsg))
    (openings (run p c blocks (σ.strategy B p c z seedOf coinMsg))) (fun t => Finset.range (U t)) (fun _ => 1024) q
    (fun t ω => Binding.openings_subset _ t ω (hU t ω))
    (Binding.openings_card_le (run p c blocks (σ.strategy B p c z seedOf coinMsg))) hq'
    (fun t ω ζ => splitShown_graph σ B p c z seedOf coinMsg _ t ω ζ)
  simpa using h

/-- **The same with no hypothesis on SHA-512**, the break returned as a term: the binding term of every prover on the
graph is at most `Σ_t √(U_t·1,024·fork_t)`, `fork_t` the chance that two runs of the prover and the check from window
`t`'s cut hash a SHA-512 collision between the checks of one receipt's two openings (`Receipts.fork`). -/
theorem binding_graph_fork [Fintype X'] (σ : Prover) (B : Boundary) (p : P2Protocol.Params)
    (c : P2Protocol.Commitment) (z : Measurement) (seedOf : X' → Message) (coinMsg : (Fin 6 → Pous.Bits κ) → Message)
    (blocks : Nat → ByteArray) (U : Fin 6 → ℕ)
    (hU : ∀ t ω, ((run p c blocks (σ.strategy B p c z seedOf coinMsg)).size t ω : ℕ) ≤ U t) :
    ((receipts p c (σ.strategy B p c z seedOf coinMsg)).binding
        (openings (run p c blocks (σ.strategy B p c z seedOf coinMsg)))).toReal ≤
      ∑ t, √((U t : ℝ) * 1024 * ((receipts p c (σ.strategy B p c z seedOf coinMsg)).fork
        (openings (run p c blocks (σ.strategy B p c z seedOf coinMsg))) t).toReal) := by
  have h := Binding.binding_le_fork (receipts p c (σ.strategy B p c z seedOf coinMsg))
    (openings (run p c blocks (σ.strategy B p c z seedOf coinMsg))) (fun t => Finset.range (U t)) (fun _ => 1024)
    (fun t ω => Binding.openings_subset _ t ω (hU t ω))
    (Binding.openings_card_le (run p c blocks (σ.strategy B p c z seedOf coinMsg)))
    (fun t ω ζ => splitShown_graph σ B p c z seedOf coinMsg _ t ω ζ)
  simpa using h

/-- A window holds at most `2^64 − 1` receipts, the most the check admits. -/
theorem size_le_most [Fintype X'] (p : P2Protocol.Params) (c : P2Protocol.Commitment) (blocks : Nat → ByteArray)
    (A : Strategy κ X') (t : Fin 6) (ω : SampleCoins 6 κ X') : ((run p c blocks A).size t ω : ℕ) ≤ MOST :=
  Nat.lt_succ_iff.1 ((run p c blocks A).size t ω).isLt

/-! ## Numbers -/

/-- One window's term is at most `2^-k` where `U·1,024·q²·4^k ≤ 2^513`. -/
theorem term_le {U q k : ℕ} (h : U * 1024 * q ^ 2 * 4 ^ k ≤ 2 ^ 513) :
    √((U : ℝ) * 1024) * q / 2 ^ (256.5 : ℝ) ≤ 1 / 2 ^ k := by
  have h2 : (2 : ℝ) ^ (256.5 : ℝ) = √((2 : ℝ) ^ (513 : ℕ)) := by
    rw [Real.sqrt_eq_rpow, ← Real.rpow_natCast, ← Real.rpow_mul (by norm_num)]
    norm_num
  rw [h2, div_le_div_iff₀ (Real.sqrt_pos.2 (by positivity)) (by positivity), one_mul]
  refine Real.le_sqrt_of_sq_le ?_
  have hsq : (√((U : ℝ) * 1024) * q * 2 ^ k) ^ 2 = ((U * 1024 * q ^ 2 * 4 ^ k : ℕ) : ℝ) := by
    rw [mul_pow, mul_pow, Real.sq_sqrt (by positivity)]
    push_cast
    rw [← pow_mul, mul_comm k 2, pow_mul]
    norm_num
  rw [hsq]
  exact_mod_cast h

/-- Six windows' terms, each of at most `U₀` receipts and `q₀` SHA-512 calls, are at most `6·2^-k` where
`U₀·1,024·q₀²·4^k ≤ 2^513`. -/
theorem sum_le {U q : Fin 6 → ℕ} {U₀ q₀ k : ℕ} (hU : ∀ t, U t ≤ U₀) (hq : ∀ t, q t ≤ q₀)
    (h : U₀ * 1024 * q₀ ^ 2 * 4 ^ k ≤ 2 ^ 513) :
    ∑ t, √((U t : ℝ) * 1024) * q t / 2 ^ (256.5 : ℝ) ≤ 6 / 2 ^ k := by
  have ht : ∀ t, √((U t : ℝ) * 1024) * q t / 2 ^ (256.5 : ℝ) ≤ 1 / 2 ^ k := fun t =>
    term_le ((Nat.mul_le_mul (Nat.mul_le_mul (Nat.mul_le_mul (hU t) le_rfl) (Nat.pow_le_pow_left (hq t) 2))
      le_rfl).trans h)
  refine (Finset.sum_le_sum fun t _ => ht t).trans (le_of_eq ?_)
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  ring

/-- **The binding bound at the deployed session, as numbers**: a window's term `√(U·1,024)·q/2^256.5` is at most
`2^-k`, so six windows' at most `6·2^-k` (`sum_le`). Rows: `U = 2^14`, `2^20`, and `2^64 − 1`, the most receipts the
check admits in a window; columns: `q = 2^64`, `2^80`, `2^100` SHA-512 calls. -/
theorem binding_numbers :
    (√(((2 ^ 14 : ℕ) : ℝ) * 1024) * (2 ^ 64 : ℕ) / 2 ^ (256.5 : ℝ) ≤ 1 / 2 ^ 180 ∧
      √(((2 ^ 14 : ℕ) : ℝ) * 1024) * (2 ^ 80 : ℕ) / 2 ^ (256.5 : ℝ) ≤ 1 / 2 ^ 164 ∧
      √(((2 ^ 14 : ℕ) : ℝ) * 1024) * (2 ^ 100 : ℕ) / 2 ^ (256.5 : ℝ) ≤ 1 / 2 ^ 144) ∧
    (√(((2 ^ 20 : ℕ) : ℝ) * 1024) * (2 ^ 64 : ℕ) / 2 ^ (256.5 : ℝ) ≤ 1 / 2 ^ 177 ∧
      √(((2 ^ 20 : ℕ) : ℝ) * 1024) * (2 ^ 80 : ℕ) / 2 ^ (256.5 : ℝ) ≤ 1 / 2 ^ 161 ∧
      √(((2 ^ 20 : ℕ) : ℝ) * 1024) * (2 ^ 100 : ℕ) / 2 ^ (256.5 : ℝ) ≤ 1 / 2 ^ 141) ∧
    (√((MOST : ℝ) * 1024) * (2 ^ 64 : ℕ) / 2 ^ (256.5 : ℝ) ≤ 1 / 2 ^ 155 ∧
      √((MOST : ℝ) * 1024) * (2 ^ 80 : ℕ) / 2 ^ (256.5 : ℝ) ≤ 1 / 2 ^ 139 ∧
      √((MOST : ℝ) * 1024) * (2 ^ 100 : ℕ) / 2 ^ (256.5 : ℝ) ≤ 1 / 2 ^ 119) := by
  refine ⟨⟨?_, ?_, ?_⟩, ⟨?_, ?_, ?_⟩, ⟨?_, ?_, ?_⟩⟩ <;> exact term_le (by norm_num [MOST])

/-- **The error at the deployed session, whatever sizes the prover picks, at `2^100` SHA-512 calls a window**: at most
`2^-40 + 6·2^-119`. -/
theorem error_most (q : Fin 6 → ℕ) (hq : ∀ t, q t ≤ 2 ^ 100) :
    1 / 2 ^ 40 + ∑ t : Fin 6, √((MOST : ℝ) * 1024) * q t / 2 ^ (256.5 : ℝ) ≤ 1 / 2 ^ 40 + 6 / 2 ^ 119 :=
  add_le_add le_rfl (sum_le (fun _ => le_rfl) hq (by norm_num [MOST]))

/-! ## The headlines -/

variable {I : Inputs} {X : Type}

/-- **At the deployed session, against every strategy: an accepted run has at most 2.71% of its receipts wrong, but for
`2^-40 + Σ_t √(U_t·1,024)·q_t/2^256.5`.** A probability over the attester's coins (its challenges and closing coins),
about Core's `play` of any `Strategy`: `sampling_play_point` with the binding term bounded (`binding_graph`).

`U_t` is the session's bound on window `t`'s receipts: a number no outcome's window `t` exceeds (`hU`), not one
record's count. With none known it is `2^64 − 1`, which the check enforces (`size_le_most`). A prover that picks unequal
windows pays each window's own term.

Hypotheses, by kind. `hq` is the one cryptographic hypothesis, an explicit break returned as an advantage term: claim
`cr/sha-512` (`Claims.StrictBirthday`) at window `t`'s fork finder (`Receipts.finder`), the SHA-512 collision finder
built from the strategy. On two values of the coins that share everything before window `t`'s closing coins it runs
the strategy and the check twice, and for a receipt both runs open it outputs two different messages of one digest
among what the two openings' checks hashed. Its cost `q_t` is the SHA-512 calls of those two runs: the prover's hash
budget, a parameter. The claim puts its chance at most `q_t²/2^513`. The rest are `sampling_play_point`'s: the graph's
parties and inputs (no assumption), `stored` (a fact of PoUS's setup), `faithful` (trust in the attester device),
`decoded` (a `Prop` still to be proved), and the breaks `StoreBreak`, `CloseBreak`, returned in the event. No idealized
primitive and no restriction on the prover's computation enters. That no window's roots split is no hypothesis: it is
the graph's order of delivery (`shown_fixed`). -/
theorem sampling_play_bound [Fintype X'] [Nonempty X'] (σ : Rounds.Execution.Strategy) (B : Boundary) {p : P2Protocol.Params}
    {c : P2Protocol.Commitment} {a v : Party} {witness : I "prover" X} {seedIn : I a Message × Nat}
    {sampleIn : I a Message} {measurement : I a Measurement} {receipt : X → Message → Option Message}
    {opening : X → Message → Message → Option Message} (ha : a ≠ "prover") (hv : v ≠ "prover") (z : Measurement)
    (seedOf : X' → Message) (coinMsg : (Fin 6 → Pous.Bits κ) → Message) (d : Message)
    (inputs : SampleCoins 6 κ X' → Nat → Provider I Id) (hs : ∀ ω j, inputs ω j seedIn.1 = some (seedOf ω.1))
    (hc : ∀ ω j, inputs ω j sampleIn = some (coinMsg ω.2)) (hz : ∀ ω j, inputs ω j measurement = some z)
    {blocks : Nat → ByteArray} {Ch : SampleCoins 6 κ X' → Closes} (stored : Stored c.held.reg blocks)
    (decoded : ∀ ω, Decoded ((Prover.ofStrategy σ).strategy B p c z seedOf coinMsg ω).log)
    (faithful : Faithful Ch coinsAt) (U q : Fin 6 → ℕ)
    (hU : ∀ t ω, ((run p c blocks ((Prover.ofStrategy σ).strategy B p c z seedOf coinMsg)).size t ω : ℕ) ≤ U t)
    (hq : ∀ t, Claims.StrictBirthday (fun u => (Verity.sha512 u).bytes)
      ((receipts p c ((Prover.ofStrategy σ).strategy B p c z seedOf coinMsg)).finder
        (openings (run p c blocks ((Prover.ofStrategy σ).strategy B p c z seedOf coinMsg))) t (q t))) :
    Pouw.pr (fun ω => ((Execution.play
        (σ.answers "prover" (inputs ω)
          (p2 B (fun _ => some (p, c)) "prover" a v witness seedIn sampleIn measurement receipt opening)
          fun _ => some d)
        (p2 B (fun _ => some (p, c)) "prover" a v witness seedIn sampleIn measurement receipt opening)
        fun _ => some d).run []).1 () = some [true] ∧
      ¬ StoreBreak c.held.reg blocks ((Prover.ofStrategy σ).strategy B p c z seedOf coinMsg ω) ∧
      ¬ CloseBreak p c (Ch ω) ((Prover.ofStrategy σ).strategy B p c z seedOf coinMsg ω) ∧
      271 / 10000 * ∑ t, (((run p c blocks ((Prover.ofStrategy σ).strategy B p c z seedOf coinMsg)).size t ω : ℕ) : ℝ) <
        (run p c blocks ((Prover.ofStrategy σ).strategy B p c z seedOf coinMsg)).incorrect ω) ≤
      1 / 2 ^ 40 + ∑ t, √((U t : ℝ) * 1024) * q t / 2 ^ (256.5 : ℝ) :=
  (sampling_play_point σ B ha hv z seedOf coinMsg d inputs hs hc hz (witness := witness) (receipt := receipt)
    (opening := opening) stored decoded faithful).trans
    (add_le_add le_rfl (binding_graph (Prover.ofStrategy σ) B p c z seedOf coinMsg blocks U q hU hq))

/-- **Six windows of one size: at most 0.4502511% wrong**, but for `2^-40 + Σ_t √(W_t·1,024)·q_t/2^256.5`:
`sampling_play_even` with the binding term bounded. `W_t` is the session's bound on window `t`'s receipts; the
hypotheses are `sampling_play_bound`'s. -/
theorem sampling_play_even_bound [Fintype X'] [Nonempty X'] (σ : Rounds.Execution.Strategy) (B : Boundary) {p : P2Protocol.Params}
    {c : P2Protocol.Commitment} {a v : Party} {witness : I "prover" X} {seedIn : I a Message × Nat}
    {sampleIn : I a Message} {measurement : I a Measurement} {receipt : X → Message → Option Message}
    {opening : X → Message → Message → Option Message} (ha : a ≠ "prover") (hv : v ≠ "prover") (z : Measurement)
    (seedOf : X' → Message) (coinMsg : (Fin 6 → Pous.Bits κ) → Message) (d : Message)
    (inputs : SampleCoins 6 κ X' → Nat → Provider I Id) (hs : ∀ ω j, inputs ω j seedIn.1 = some (seedOf ω.1))
    (hc : ∀ ω j, inputs ω j sampleIn = some (coinMsg ω.2)) (hz : ∀ ω j, inputs ω j measurement = some z)
    {blocks : Nat → ByteArray} {Ch : SampleCoins 6 κ X' → Closes} (stored : Stored c.held.reg blocks)
    (decoded : ∀ ω, Decoded ((Prover.ofStrategy σ).strategy B p c z seedOf coinMsg ω).log)
    (faithful : Faithful Ch coinsAt) (W q : Fin 6 → ℕ)
    (hU' : ∀ t ω, ((run p c blocks ((Prover.ofStrategy σ).strategy B p c z seedOf coinMsg)).size t ω : ℕ) ≤ W t)
    (hq : ∀ t, Claims.StrictBirthday (fun u => (Verity.sha512 u).bytes)
      ((receipts p c ((Prover.ofStrategy σ).strategy B p c z seedOf coinMsg)).finder
        (openings (run p c blocks ((Prover.ofStrategy σ).strategy B p c z seedOf coinMsg))) t (q t)))
    (U : ℕ) (hU : 1024 ≤ U) :
    Pouw.pr (fun ω => ((Execution.play
        (σ.answers "prover" (inputs ω)
          (p2 B (fun _ => some (p, c)) "prover" a v witness seedIn sampleIn measurement receipt opening)
          fun _ => some d)
        (p2 B (fun _ => some (p, c)) "prover" a v witness seedIn sampleIn measurement receipt opening)
        fun _ => some d).run []).1 () = some [true] ∧
      ¬ StoreBreak c.held.reg blocks ((Prover.ofStrategy σ).strategy B p c z seedOf coinMsg ω) ∧
      ¬ CloseBreak p c (Ch ω) ((Prover.ofStrategy σ).strategy B p c z seedOf coinMsg ω) ∧
      (∀ t, ((run p c blocks ((Prover.ofStrategy σ).strategy B p c z seedOf coinMsg)).size t ω : ℕ) = U) ∧
      4502511 / 1000000000 *
          ∑ t, (((run p c blocks ((Prover.ofStrategy σ).strategy B p c z seedOf coinMsg)).size t ω : ℕ) : ℝ) <
        (run p c blocks ((Prover.ofStrategy σ).strategy B p c z seedOf coinMsg)).incorrect ω) ≤
      1 / 2 ^ 40 + ∑ t, √((W t : ℝ) * 1024) * q t / 2 ^ (256.5 : ℝ) :=
  (sampling_play_even σ B ha hv z seedOf coinMsg d inputs hs hc hz (witness := witness) (receipt := receipt)
    (opening := opening) stored decoded faithful U hU).trans
    (add_le_add le_rfl (binding_graph (Prover.ofStrategy σ) B p c z seedOf coinMsg blocks W q hU' hq))

/-- **The credit: at most 8,224 bytes for each correct receipt, and at least 97.29% of the receipts correct**, but for
`2·(2^-40 + Σ_t √(U_t·1,024)·q_t/2^256.5)`: `credited_play_point` with the binding term bounded. The hypotheses are
`sampling_play_bound`'s. -/
theorem credited_play_bound [Fintype X'] [Nonempty X'] (σ : Rounds.Execution.Strategy) (B : Boundary) {p : P2Protocol.Params}
    {c : P2Protocol.Commitment} {a v : Party} {witness : I "prover" X} {seedIn : I a Message × Nat}
    {sampleIn : I a Message} {measurement : I a Measurement} {receipt : X → Message → Option Message}
    {opening : X → Message → Message → Option Message} (ha : a ≠ "prover") (hv : v ≠ "prover") (z : Measurement)
    (seedOf : X' → Message) (coinMsg : (Fin 6 → Pous.Bits κ) → Message) (d : Message)
    (inputs : SampleCoins 6 κ X' → Nat → Provider I Id) (hs : ∀ ω j, inputs ω j seedIn.1 = some (seedOf ω.1))
    (hc : ∀ ω j, inputs ω j sampleIn = some (coinMsg ω.2)) (hz : ∀ ω j, inputs ω j measurement = some z)
    {blocks : Nat → ByteArray} {Ch : SampleCoins 6 κ X' → Closes} (stored : Stored c.held.reg blocks)
    (decoded : ∀ ω, Decoded ((Prover.ofStrategy σ).strategy B p c z seedOf coinMsg ω).log)
    (faithful : Faithful Ch coinsAt) (U q : Fin 6 → ℕ)
    (hU : ∀ t ω, ((run p c blocks ((Prover.ofStrategy σ).strategy B p c z seedOf coinMsg)).size t ω : ℕ) ≤ U t)
    (hq : ∀ t, Claims.StrictBirthday (fun u => (Verity.sha512 u).bytes)
      ((receipts p c ((Prover.ofStrategy σ).strategy B p c z seedOf coinMsg)).finder
        (openings (run p c blocks ((Prover.ofStrategy σ).strategy B p c z seedOf coinMsg))) t (q t))) :
    Pouw.pr (fun ω => ((Execution.play
        (σ.answers "prover" (inputs ω)
          (p2 B (fun _ => some (p, c)) "prover" a v witness seedIn sampleIn measurement receipt opening)
          fun _ => some d)
        (p2 B (fun _ => some (p, c)) "prover" a v witness seedIn sampleIn measurement receipt opening)
        fun _ => some d).run []).1 () = some [true] ∧
      ¬ StoreBreak c.held.reg blocks ((Prover.ofStrategy σ).strategy B p c z seedOf coinMsg ω) ∧
      ¬ CloseBreak p c (Ch ω) ((Prover.ofStrategy σ).strategy B p c z seedOf coinMsg ω) ∧
      ((∀ out prof, verify p c ((Prover.ofStrategy σ).strategy B p c z seedOf coinMsg ω) = .accept out prof →
        P2.UNIT_BYTES * ∑ t, (run p c blocks ((Prover.ofStrategy σ).strategy B p c z seedOf coinMsg)).good t ω <
          out.qBytes) ∨
      271 / 10000 * ∑ t, (((run p c blocks ((Prover.ofStrategy σ).strategy B p c z seedOf coinMsg)).size t ω : ℕ) : ℝ) <
        (run p c blocks ((Prover.ofStrategy σ).strategy B p c z seedOf coinMsg)).incorrect ω)) ≤
      2 * (1 / 2 ^ 40 + ∑ t, √((U t : ℝ) * 1024) * q t / 2 ^ (256.5 : ℝ)) :=
  (credited_play_point σ B ha hv z seedOf coinMsg d inputs hs hc hz (witness := witness) (receipt := receipt)
    (opening := opening) stored decoded faithful).trans
    (mul_le_mul_of_nonneg_left
      (add_le_add le_rfl (binding_graph (Prover.ofStrategy σ) B p c z seedOf coinMsg blocks U q hU hq)) (by norm_num))

end Verity.Constructions.Poub.InGraph
