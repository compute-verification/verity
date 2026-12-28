import evidence.Constructions.Flock.Verifier.Sumchecks
import Proofs.Flock.Soundness.Refine.Exec

/-!
# What an accepted reduce stage is, for any way of holding a number

`sumchecks_ok`: a run of the shared sumchecks `sumchecks h` that returns, for any `h : Held A`, consumed
`6 + (m − 6) + (k_log − 6)` rounds of the transcript it started on, read its coins at fixed rounds (the zerocheck's
outer coins at `t.k + 1`, `z` at `t.k + 2`, `ρ_j` at `t.k + 3 + j`, the lincheck's `α`, `β`, `t_j` and `r′` after
them), and returned the reduced claims of the two round folds at those coins, with the three equations passed by
`h.tie` and the circuit fold returned. No law of `h` is read: the walk is the program's alone.
-/

set_option autoImplicit false

namespace FlockArgument.Shared

open Flock Transcript FlockSoundness.Refine
open Verity.Flock.Argument.Verifier
open Verity.Local (steps)

variable {A : Type} [Inhabited A] (h : Held A)

/-- Round `t.k + i`'s first coin, as `sample` reads it. -/
abbrev coin (t : Transcript) (i : ℕ) : F128 := (t.rounds[t.k + i]!).coins.getD 0 0

/-- The zerocheck's evaluation point: the pinned coordinates, then round `t.k + 1`'s coins. -/
def coordinatesAt (t : Transcript) : Array F128 := pinned ++ (t.rounds[t.k + 1]!).coins

/-- `n` rounds of a sumcheck on the claim, at the coins `c 0, c 1, …`: the claim and the coins pushed. -/
def foldRounds (s : Sumcheck A) (coordinates : Array F128) (p : Proof) (c : ℕ → F128) (n : ℕ) (x : A) :
    A × Array F128 :=
  (List.range' 0 n).foldl (fun st i => (s.next i coordinates st.1 (s.message p i) (c i), st.2.push (c i))) (x, #[])

/-- The zerocheck's rounds from `t`, at the coins of rounds `t.k + 3 + i`. -/
def zerocheckAt (m : ℕ) (p : Proof) (t : Transcript) : A × Array F128 :=
  foldRounds (zerocheckRounds h) (coordinatesAt t) p (fun i => (t.rounds[t.k + 3 + i]!).coins.getD 0 0) (m - 6)
    (zerocheckClaim h p (coin t 2))

/-- The lincheck's coins `α`, `β`. -/
def lincheckCoinsAt (m : ℕ) (t : Transcript) : F128 × F128 := (coin t (3 + (m - 6)), coin t (4 + (m - 6)))

/-- The lincheck's rounds from `t`, at the coins of rounds `t.k + 5 + (m − 6) + i`. -/
def lincheckAt (m kLog : ℕ) (p : Proof) (t : Transcript) : A × Array F128 :=
  foldRounds (lincheckRounds h) (coordinatesAt t) p (fun i => coin t (5 + (m - 6) + i)) (kLog - 6)
    (lincheckClaim h p (lincheckCoinsAt m t))

/-! ## Peeling the program's steps -/

section Peel

variable {α β : Type}

theorem lift_bind {x : V α} {f : α → TM β} {t t' : Transcript} {b : β}
    (hx : ((liftM x : TM α) >>= f) t = .ok (b, t')) : ∃ a, x = .ok a ∧ f a t = .ok (b, t') := by
  cases x with
  | error e => cases hx
  | ok a => exact ⟨a, rfl, hx⟩

theorem map_ok {α β : Type} {f : α → β} {x : TM α} {t t' : Transcript} {b : β}
    (h : (f <$> x) t = .ok (b, t')) : ∃ a, x t = .ok (a, t') ∧ b = f a := by
  rw [map_eq_pure_bind] at h
  obtain ⟨a, t₁, h₁, h₂⟩ := bind_ok h
  obtain ⟨rfl, rfl⟩ := pure_ok h₂
  exact ⟨a, h₁, rfl⟩

omit [Inhabited A] in
/-- `n` rounds of a sumcheck consume rounds `base + a, …` and return the fold at their first coins. -/
theorem rounds_ok (s : Sumcheck A) (coordinates : Array F128) (p : Proof) :
    ∀ (n a base : ℕ) (x : A × Array F128) (t t' : Transcript) (out : A × Array F128), t.k = base + a →
      (List.range' a n).foldlM (fun st i => s.round coordinates p i st) x t = .ok (out, t') →
      t'.rounds = t.rounds ∧ t'.k = t.k + n ∧
      out = (List.range' a n).foldl (fun st i => (s.next i coordinates st.1 (s.message p i)
        ((t.rounds[base + i]!).coins.getD 0 0), st.2.push ((t.rounds[base + i]!).coins.getD 0 0))) x := by
  intro n
  induction n with
  | zero =>
      intro a base x t t' out _ hr
      obtain ⟨rfl, rfl⟩ := pure_ok hr
      exact ⟨rfl, rfl, rfl⟩
  | succ n ih =>
      intro a base x t t' out hk hr
      rw [List.range'_succ, List.foldlM_cons] at hr
      obtain ⟨y, t₁, h₁, h₂⟩ := bind_ok hr
      unfold Sumcheck.round Verity.Flock.Argument.Verifier.challenge at h₁
      obtain ⟨t₂, k₂, h₁⟩ := absorbF_bind (by simpa only [bind_assoc] using h₁)
      obtain ⟨t₃, k₃, h₁⟩ := absorbF_bind h₁
      obtain ⟨-, -, t₄, r₄, kk₄, h₁⟩ := sample_bind h₁
      obtain ⟨rfl, rfl⟩ := pure_ok h₁
      have e1 : t₃.rounds = t.rounds := by rw [k₃.2, k₂.2]
      have e2 : t₃.k = t.k := by rw [k₃.1, k₂.1]
      obtain ⟨hr', hk', hout⟩ := ih (a + 1) base _ t₁ t' out (by rw [kk₄, e2, hk]; omega) h₂
      refine ⟨hr'.trans (r₄.trans e1), by rw [hk', kk₄, e2]; omega, ?_⟩
      rw [hout, r₄, e1, e2, hk, List.range'_succ, List.foldl_cons]

/-- Binding the statement keeps the rounds and the round counter. -/
theorem bindStatement_bind {st : Reducing} {pads : Option ByteArray} {p : Proof} {f : Unit → TM β}
    {t t' : Transcript} {b : β} (hb : (bindStatement st pads p >>= f) t = .ok (b, t')) :
    ∃ t₁, Keeps t t₁ ∧ f () t₁ = .ok (b, t') := by
  unfold bindStatement at hb
  simp only [bind_assoc] at hb
  obtain ⟨t₁, k₁, hb⟩ := label_bind hb
  obtain ⟨t₂, k₂, hb⟩ := absorbBytes_bind hb
  obtain ⟨t₃, k₃, hb⟩ := absorbBytes_bind hb
  obtain ⟨t₄, k₄, hb⟩ := label_bind hb
  have k : Keeps t t₄ := ⟨by rw [k₄.1, k₃.1, k₂.1, k₁.1], by rw [k₄.2, k₃.2, k₂.2, k₁.2]⟩
  cases pads with
  | none => exact ⟨t₄, k, by simpa only [pure_bind] using hb⟩
  | some root =>
    simp only [bind_assoc] at hb
    obtain ⟨t₅, k₅, hb⟩ := label_bind hb
    obtain ⟨t₆, k₆, hb⟩ := absorbBytes_bind hb
    exact ⟨t₆, ⟨by rw [k₆.1, k₅.1, k.1], by rw [k₆.2, k₅.2, k.2]⟩, hb⟩

end Peel

omit [Inhabited A] in
/-- The coins a fold pushes. -/
theorem foldRounds_snd (s : Sumcheck A) (coordinates : Array F128) (p : Proof) (c : ℕ → F128) (x : A) :
    ∀ n, (foldRounds s coordinates p c n x).2 = ((List.range n).map c).toArray
  | 0 => rfl
  | n + 1 => by
    rw [foldRounds, List.range'_concat, List.foldl_append, ← foldRounds, List.foldl_cons, List.foldl_nil,
      foldRounds_snd s coordinates p c x n]
    simp [List.range_succ]

/-- **An accepted reduce stage, for any held number.** -/
theorem sumchecks_ok (st : Reducing) (pads : Option ByteArray) (p : Proof) (hm : 14 ≤ st.m)
    {t t' : Transcript} {r : Reduced A} (hrun : sumchecks h st pads p t = .ok (r, t')) :
    t'.rounds = t.rounds ∧ t'.k = t.k + 6 + (st.m - 6) + (st.kLog - 6) ∧
      ∃ first second comb third,
        h.tie .cEval (valueC h p (coin t 2)) (finalC h p) = .ok first ∧
        h.tie .zerocheckFinal (zerocheckAt h st.m p t).1 (h.product p.zerocheck.finalA p.zerocheck.finalB) =
          .ok second ∧
        foldedCircuit st (coin t 2) (zerocheckAt h st.m p t).2 (lincheckCoinsAt st.m t)
          (lincheckAt h st.m st.kLog p t).2 = .ok comb ∧
        h.tie .lincheckFinal (lincheckAt h st.m st.kLog p t).1 (h.combine comb (partials h p)) = .ok third ∧
        r = reduced h p ⟨coin t 2, (zerocheckAt h st.m p t).2, coordinatesAt t⟩
          ⟨coin t (5 + (st.m - 6) + (st.kLog - 6)), (lincheckAt h st.m st.kLog p t).2.reverse⟩
          (first ++ second ++ third) := by
  unfold sumchecks outerPoint firstCoin lincheckCoins lastCoin at hrun
  simp only [bind_assoc, pure_bind] at hrun
  obtain ⟨t₆, k₆, hrun⟩ := bindStatement_bind hrun
  obtain ⟨-, -, t₇, r₇, kk₇, hrun⟩ := sampleVec_bind (by decide) hrun
  obtain ⟨-, -, t₈, r₈, kk₈, hrun⟩ := sampleVec_bind (by omega) hrun
  obtain ⟨t₉, k₉, hrun⟩ := absorbSlice_bind hrun
  obtain ⟨t₁₀, k₁₀, hrun⟩ := absorbSlice_bind hrun
  obtain ⟨-, -, t₁₁, r₁₁, kk₁₁, hrun⟩ := sample_bind hrun
  obtain ⟨first, hfirst, hrun⟩ := lift_bind hrun
  obtain ⟨zs, t₁₂, hz, hrun⟩ := bind_ok hrun
  obtain ⟨second, hsecond, hrun⟩ := lift_bind hrun
  obtain ⟨t₁₃, k₁₃, hrun⟩ := absorbF_bind hrun
  obtain ⟨t₁₄, k₁₄, hrun⟩ := absorbF_bind hrun
  obtain ⟨t₁₅, k₁₅, hrun⟩ := label_bind hrun
  obtain ⟨-, -, t₁₆, r₁₆, kk₁₆, hrun⟩ := sample_bind hrun
  obtain ⟨-, -, t₁₇, r₁₇, kk₁₇, hrun⟩ := sample_bind hrun
  obtain ⟨ls, t₁₈, hl, hrun⟩ := bind_ok hrun
  obtain ⟨comb, hcomb, hrun⟩ := lift_bind hrun
  obtain ⟨third, hthird, hrun⟩ := lift_bind hrun
  obtain ⟨t₁₉, k₁₉, hrun⟩ := absorbSlice_bind hrun
  obtain ⟨-, -, t₂₀, r₂₀, kk₂₀, hrun⟩ := sample_bind hrun
  obtain ⟨hr, ht⟩ := pure_ok hrun
  subst ht
  have hr₆ : t₆.rounds = t.rounds := k₆.2
  have hk₆ : t₆.k = t.k := k₆.1
  have hr₁₀ : t₁₀.rounds = t.rounds := by rw [k₁₀.2, k₉.2, r₈, r₇, hr₆]
  have hk₇ : t₇.k = t.k + 1 := by rw [kk₇, hk₆]
  have hk₁₀ : t₁₀.k = t.k + 2 := by rw [k₁₀.1, k₉.1, kk₈, hk₇]
  have hr₁₁ : t₁₁.rounds = t.rounds := by rw [r₁₁, hr₁₀]
  have hk₁₁ : t₁₁.k = t.k + 3 := by rw [kk₁₁, hk₁₀]
  have hO : (t₇.rounds[t₇.k]!).coins = (t.rounds[t.k + 1]!).coins := by rw [r₇, hr₆, hk₇]
  have hZ : (t₁₀.rounds[t₁₀.k]!).coins.getD 0 0 = coin t 2 := by rw [hr₁₀, hk₁₀]
  rw [Verity.Local.steps] at hz hl
  obtain ⟨hr₁₂, hk₁₂, hzs⟩ := rounds_ok _ _ _ (st.m - 6) 0 (t.k + 3) _ t₁₁ t₁₂ zs (by omega) hz
  have hzs' : zs = zerocheckAt h st.m p t := by
    rw [hzs, hr₁₁, hO, hZ]; rfl
  have hr₁₅ : t₁₅.rounds = t.rounds := by rw [k₁₅.2, k₁₄.2, k₁₃.2, hr₁₂, hr₁₁]
  have hk₁₅ : t₁₅.k = t.k + 3 + (st.m - 6) := by rw [k₁₅.1, k₁₄.1, k₁₃.1, hk₁₂, hk₁₁]
  have hA : (t₁₅.rounds[t₁₅.k]!).coins.getD 0 0 = coin t (3 + (st.m - 6)) := by
    rw [hr₁₅, hk₁₅, Nat.add_assoc]
  have hB : (t₁₆.rounds[t₁₆.k]!).coins.getD 0 0 = coin t (4 + (st.m - 6)) := by
    have e : t.k + 3 + (st.m - 6) + 1 = t.k + (4 + (st.m - 6)) := by omega
    rw [r₁₆, hr₁₅, kk₁₆, hk₁₅, e]
  obtain ⟨hr₁₈, hk₁₈, hls⟩ := rounds_ok _ _ _ (st.kLog - 6) 0 (t.k + 5 + (st.m - 6)) _ t₁₇ t₁₈ ls
    (by rw [kk₁₇, kk₁₆, hk₁₅]; omega) hl
  have hls' : ls = lincheckAt h st.m st.kLog p t := by
    rw [hls, hA, hB, r₁₇, r₁₆, hr₁₅, hO]
    simp only [lincheckAt, foldRounds, lincheckCoinsAt, coin, coordinatesAt, Nat.add_assoc]
  have hr₁₉ : t₁₉.rounds = t.rounds := by rw [k₁₉.2, hr₁₈, r₁₇, r₁₆, hr₁₅]
  have hk₁₉ : t₁₉.k = t.k + 5 + (st.m - 6) + (st.kLog - 6) := by
    rw [k₁₉.1, hk₁₈, kk₁₇, kk₁₆, hk₁₅]; omega
  have hS : (t₁₉.rounds[t₁₉.k]!).coins.getD 0 0 = coin t (5 + (st.m - 6) + (st.kLog - 6)) := by
    have e : t.k + 5 + (st.m - 6) + (st.kLog - 6) = t.k + (5 + (st.m - 6) + (st.kLog - 6)) := by omega
    rw [hr₁₉, hk₁₉, e]
  rw [hZ] at hfirst
  rw [hzs'] at hsecond
  rw [hZ, hzs', hA, hB, hls'] at hcomb
  rw [hls'] at hthird
  refine ⟨r₂₀.trans hr₁₉, by rw [kk₂₀, hk₁₉]; omega, first, second, comb, third, hfirst, hsecond, hcomb, hthird, ?_⟩
  rw [hr, hS, hZ, hO, hzs', hls']
  rfl

end FlockArgument.Shared
