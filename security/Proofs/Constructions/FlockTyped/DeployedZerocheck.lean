import Proofs.Constructions.FlockTyped.DeployedField
import Proofs.Constructions.FlockTyped.DeployedOrder
import Proofs.Flock.VBridge.Algebra.ZerocheckConverse

/-! The deployed zerocheck (`Flock.bindAndZerocheck`) against the typed check on the same proof and the same recorded
coins: it accepts exactly when the proof's `finalC` is the typed c and the typed product holds, and what it hands on is
the typed evaluations with the points in the order of the coins (`checkZerocheckLow`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness.Refine
open _root_.Flock (F128 Round ZcOut bindAndZerocheck)
open _root_.Flock.RecAlgebra (AnswersL zcStart zcFold)

/-- The proof's zerocheck numbers, as the typed response. `finalC`, which the verifier recomputes, is not in it. -/
def zerocheckResponse (S : Constraints) (p : _root_.Flock.ZerocheckProof) : ZerocheckResponse F128 S where
  rowAB i := p.round1ab[i.val]!
  rowC i := p.round1c[i.val]!
  rounds i := p.rounds[i.val]!
  a := p.finalA
  b := p.finalB

/-- The coins the deployed zerocheck reads from the record's rounds, from round k: round k is drawn and unused, then the
outer coordinates, z, and one round for each ρ. -/
def zerocheckCoins (S : Constraints) (rounds : Array Round) (k : ℕ) : ZerocheckCoins F128 S where
  outer i := (rounds[k + 1]!).coins[i.val]!
  z := (rounds[k + 2]!).coins.getD 0 0
  ρ i := (rounds[k + 3 + i.val]!).coins.getD 0 0

/-- The deployed zerocheck's output is these evaluations: the same words, entry i of a point its coordinate i. -/
structure Outputs (S : Constraints) (out : ZcOut) (e : Evaluations F128 F128 S) : Prop where
  z : out.z = e.z
  a : out.vA = e.a
  b : out.vB = e.b
  c : out.vC = e.c
  ρ_size : out.rho.size = S.m - 6
  ρ : ∀ i : Fin (S.m - 6), out.rho[i.val]! = e.ρ i
  outer_size : out.rRest.size = S.m - 6
  outer : ∀ i : Fin (S.m - 6), out.rRest[i.val]! = e.outer i

/-! ## The same numbers -/

theorem dot_row (a b : Array F128) (ha : a.size = 64) :
    _root_.Flock.dot a b = rowDot (fun i : Fin 64 => a[i.val]!) (fun i : Fin 64 => b[i.val]!) := by
  refine read.injective (((fOf_dot a b 64 ha).trans ?_).trans (congrArg read (rowDot_eq _ _)).symm)
  rw [map_sum]
  exact Finset.sum_congr rfl fun i _ => (map_mul read _ _).symm

theorem zerocheck_step_eq (r : Array F128) (rounds : Array (F128 × F128)) (i : ℕ) (s : F128 × Array F128)
    (c : Array F128) : (zStep r rounds i s c).1 = zerocheckRound r[i]! s.1 rounds[i]! (c.getD 0 0) := by
  refine fOf_injective ?_
  change fOf ((s.1 + r[i]! * rounds[i]!.1) * (1 + r[i]!).inv * (1 + c.getD 0 0) + rounds[i]!.1 * c.getD 0 0 +
    rounds[i]!.2 * c.getD 0 0 * (1 + c.getD 0 0)) = fOf ((s.1 + rounds[i]!.1 * r[i]!) * (1 + r[i]!).inv *
      (1 + c.getD 0 0) + rounds[i]!.1 * c.getD 0 0 + rounds[i]!.2 * (c.getD 0 0 * (1 + c.getD 0 0)))
  simp only [fOf_add, fOf_mul]
  ring

/-- The deployed rounds end at the typed rounds' claim. -/
theorem zerocheck_rounds_eq (r : Array F128) (p : _root_.Flock.ZerocheckProof) (C : ℕ → Array F128) (claim : F128) :
    ∀ n, (zcFold r p C n claim).1 =
      zerocheckRounds (fun i : Fin n => r[i.val]!) claim (fun i => p.rounds[i.val]!) fun i => (C i.val).getD 0 0
  | 0 => rfl
  | n + 1 => by
    unfold zcFold zerocheckRounds
    rw [List.range'_concat, List.foldl_append, Fin.foldl_succ_last]
    simp only [List.foldl_cons, List.foldl_nil, zerocheck_step_eq, Nat.zero_add, Nat.one_mul]
    exact congrArg (fun c => zerocheckRound r[n]! c p.rounds[n]! ((C n).getD 0 0)) (zerocheck_rounds_eq r p C claim n)

/-- The deployed first claim is the typed skip round. -/
theorem zerocheck_start_eq (S : Constraints) (p : _root_.Flock.ZerocheckProof) (z : F128) :
    zcStart p z = skipRound rowDot (skip.vanishing z) (skip.other z) (zerocheckResponse S p).rowAB
      (zerocheckResponse S p).rowC := by
  unfold zcStart skipRound
  rw [dot_row _ _ (combWeights_size z), dot_row _ _ (by rw [lagrange_size, nodesL_size])]
  congr 2
  funext i
  exact FlockLevel3.getElem!_range_map _ 64 i i.isLt

theorem outer_eq (S : Constraints) (coins : Array F128) (i : Fin (S.m - 6)) :
    (_root_.Flock.pinned ++ coins)[i.val]! = outerPoint pinned (fun j : Fin (S.m - 13) => coins[j.val]!) i := by
  have size : _root_.Flock.pinned.size = 7 := FlockLevel3.pinned_size
  unfold outerPoint pinned
  by_cases h : i.val < 7 <;> simp only [getElem!_def, Array.getElem?_append, size, h, ↓reduceIte, ↓reduceDIte]

/-- **The deployed final claim is the typed one.** -/
theorem zerocheck_claim_eq (S : Constraints) (p : _root_.Flock.ZerocheckProof) (rounds : Array Round) (k : ℕ) :
    (zcFold (_root_.Flock.pinned ++ (rounds[k + 1]!).coins) p (fun i => (rounds[k + 3 + i]!).coins) (S.m - 6)
        (zcStart p ((rounds[k + 2]!).coins.getD 0 0))).1 =
      (checkZerocheckLow skip pinned S (zerocheckResponse S p) (zerocheckCoins S rounds k)).2.claim := by
  rw [zerocheck_rounds_eq, zerocheck_start_eq S]
  have outer := funext (outer_eq S (rounds[k + 1]!).coins)
  rw [outer]
  rfl

/-- **The deployed c is the typed one.** -/
theorem zerocheck_c_eq (S : Constraints) (p : _root_.Flock.ZerocheckProof) (rounds : Array Round) (k : ℕ) :
    _root_.Flock.dot (_root_.Flock.lagrange _root_.Flock.nodesL _root_.Flock.den6Inv ((rounds[k + 2]!).coins.getD 0 0))
        p.round1c =
      (checkZerocheckLow skip pinned S (zerocheckResponse S p) (zerocheckCoins S rounds k)).1.c :=
  dot_row _ _ (by rw [lagrange_size, nodesL_size])

/-! ## The same verdict -/

/-- **An accepting deployed zerocheck, read by the typed check.** On the record's coins, the typed product holds and the
evaluations it leaves are the deployed output, word for word, at the points in the order of the coins. -/
theorem zerocheck_run (S : Constraints) (hm : 14 ≤ S.m) (digest cap : ByteArray) (p : _root_.Flock.ZerocheckProof)
    (t t' : _root_.Flock.Transcript) (out : ZcOut) (wf : RoundsWF t.rounds)
    (h : bindAndZerocheck S.m digest cap p t = .ok (out, t')) :
    let r := checkZerocheckLow skip pinned S (zerocheckResponse S p) (zerocheckCoins S t.rounds t.k)
    p.finalC = r.1.c ∧ r.2.Holds ∧ Outputs S out r.1 ∧ t'.rounds = t.rounds ∧ t'.k = t.k + 3 + (S.m - 6) := by
  intro r
  unfold bindAndZerocheck at h
  obtain ⟨t₁, k₁, h⟩ := label_bind h
  obtain ⟨t₂, k₂, h⟩ := absorbBytes_bind h
  obtain ⟨t₃, k₃, h⟩ := absorbBytes_bind h
  obtain ⟨t₄, k₄, h⟩ := label_bind h
  obtain ⟨-, -, t₅, r₅, kk₅, h⟩ := sampleVec_bind (by omega) h
  obtain ⟨-, n₅, t₆, r₆, kk₆, h⟩ := sampleVec_bind (by omega) h
  obtain ⟨t₇, k₇, h⟩ := absorbSlice_bind h
  obtain ⟨t₈, k₈, h⟩ := absorbSlice_bind h
  obtain ⟨-, -, t₉, r₉, kk₉, h⟩ := sample_bind h
  obtain ⟨hc, h⟩ := check_bind h
  obtain ⟨s, t₁₀, loop, h⟩ := bind_ok h
  obtain ⟨hab, h⟩ := check_bind h
  obtain ⟨t₁₁, k₁₁, h⟩ := absorbF_bind h
  obtain ⟨t₁₂, k₁₂, h⟩ := absorbF_bind h
  obtain ⟨rfl, rfl⟩ := pure_ok h
  have e₅ : t₅.rounds = t.rounds ∧ t₅.k = t.k + 1 :=
    ⟨by rw [r₅, k₄.2, k₃.2, k₂.2, k₁.2], by rw [kk₅, k₄.1, k₃.1, k₂.1, k₁.1]⟩
  have e₈ : t₈.rounds = t.rounds ∧ t₈.k = t.k + 2 := ⟨by rw [k₈.2, k₇.2, r₆, e₅.1], by rw [k₈.1, k₇.1, kk₆, e₅.2]⟩
  have e₉ : t₉.rounds = t.rounds ∧ t₉.k = t.k + 3 := ⟨by rw [r₉, e₈.1], by rw [kk₉, e₈.2]⟩
  rw [e₅.1, e₅.2] at n₅
  simp only [e₅.1, e₅.2, e₈.1, e₈.2] at hc hab loop ⊢
  rw [forIn_range_eq] at loop
  obtain ⟨r₁₀, k₁₀, -, hs⟩ := forIn_rounds _ (zStep (_root_.Flock.pinned ++ (t.rounds[t.k + 1]!).coins) p.rounds) 1 (by
      intro i st tt b tt' hb
      rcases hg : p.rounds[i]! with ⟨g1, ginf⟩
      simp only [hg] at hb
      obtain ⟨tt₁, kk₁, hb⟩ := absorbF_bind hb
      obtain ⟨tt₂, kk₂, hb⟩ := absorbF_bind hb
      obtain ⟨-, nn, tt₃, rr₃, kk₃, hb⟩ := sample_bind hb
      obtain ⟨rfl, rfl⟩ := pure_ok hb
      have e1 : tt₂.rounds = tt.rounds := by rw [kk₂.2, kk₁.2]
      have e2 : tt₂.k = tt.k := by rw [kk₂.1, kk₁.1]
      refine ⟨by rw [← e1, ← e2]; exact nn, by rw [rr₃, e1], by rw [kk₃, e2], ?_⟩
      rw [← e1, ← e2]
      simp [zStep, hg]) (S.m - 6) 0 t₉.k _ t₉ t₁₀ s (by omega) loop
  rw [e₉.1, e₉.2] at hs
  have points := zStep_fold (_root_.Flock.pinned ++ (t.rounds[t.k + 1]!).coins) p.rounds
    (fun i => (t.rounds[t.k + 3 + i]!).coins) (List.range' 0 (S.m - 6))
    (zcStart p ((t.rounds[t.k + 2]!).coins.getD 0 0), #[])
  have hs' : s = zcFold (_root_.Flock.pinned ++ (t.rounds[t.k + 1]!).coins) p (fun i => (t.rounds[t.k + 3 + i]!).coins)
      (S.m - 6) (zcStart p ((t.rounds[t.k + 2]!).coins.getD 0 0)) := hs
  have hρ : s.2 = (#[] : Array F128) ++ ((List.range' 0 (S.m - 6)).map fun i => (t.rounds[t.k + 3 + i]!).coins.getD 0 0).toArray := by
    rw [hs']; exact points
  have order := checkZerocheckLow_points skip pinned (zerocheckResponse S p) (zerocheckCoins S t.rounds t.k)
  have hc' := (eq_of_beq hc).symm.trans (zerocheck_c_eq S p t.rounds t.k)
  refine ⟨hc', ?_, ⟨rfl, rfl, rfl, hc', ?_, fun i => ?_, ?_, fun i => ?_⟩, ?_, ?_⟩
  · exact (zerocheck_claim_eq S p t.rounds t.k).symm.trans ((congrArg Prod.fst hs').symm.trans (eq_of_beq hab))
  · rw [hρ]; simp
  · refine Eq.trans ?_ (congrFun order.1 i).symm
    rw [hρ, getElem!_pos _ _ (by simp), Array.getElem_append_right (by simp)]
    simp [zerocheckCoins]
  · have size : _root_.Flock.pinned.size = 7 := FlockLevel3.pinned_size
    rw [Array.size_append, size, RoundsWF.get wf, n₅]
    omega
  · exact (outer_eq S _ i).trans (congrFun order.2 i).symm
  · rw [k₁₂.2, k₁₁.2, r₁₀, e₉.1]
  · rw [k₁₂.1, k₁₁.1, k₁₀, e₉.2]

/-- **The record answers the zerocheck's messages**: from round `t.k`, each round the zerocheck squeezes issued the coins
asked for, after the bytes the verifier frames from the statement and the proof. -/
structure ZerocheckAnswered (m : ℕ) (digest cap : ByteArray) (p : _root_.Flock.ZerocheckProof)
    (t : _root_.Flock.Transcript) : Prop where
  first : (t.rounds[t.k]!).n = 6
  outer : (t.rounds[t.k + 1]!).n = m - 13
  z : (t.rounds[t.k + 2]!).n = 1
  rounds : ∀ i < m - 6, (t.rounds[t.k + 3 + i]!).n = 1
  first_bytes : AnswersL (t.rounds[t.k]!) (t.pending.data.toList ++ encs [.label "flock-r1cs-v0".toUTF8, .bytes digest,
    .bytes cap, .label "flock-zerocheck-v0".toUTF8, .sq 2 6])
  outer_bytes : AnswersL (t.rounds[t.k + 1]!) (encs [.sq 2 (m - 13)])
  z_bytes : AnswersL (t.rounds[t.k + 2]!) (encs [.vec p.round1ab.toList, .vec p.round1c.toList, .sq 1 1])
  rounds_bytes : ∀ i < m - 6,
    AnswersL (t.rounds[t.k + 3 + i]!) (encs [.one (p.rounds[i]!).1, .one (p.rounds[i]!).2, .sq 1 1])

/-- **The two zerochecks accept the same messages.** On a record that answers them, the deployed zerocheck accepts
exactly when the proof's `finalC` is the typed c and the typed product holds. -/
theorem zerocheck_accepts_iff (S : Constraints) (hm : 14 ≤ S.m) (digest cap : ByteArray)
    (p : _root_.Flock.ZerocheckProof) (t : _root_.Flock.Transcript) (wf : RoundsWF t.rounds)
    (answered : ZerocheckAnswered S.m digest cap p t) :
    let r := checkZerocheckLow skip pinned S (zerocheckResponse S p) (zerocheckCoins S t.rounds t.k)
    (∃ out t', bindAndZerocheck S.m digest cap p t = .ok (out, t')) ↔ p.finalC = r.1.c ∧ r.2.Holds := by
  intro r
  constructor
  · rintro ⟨out, t', h⟩
    have run := zerocheck_run S hm digest cap p t t' out wf h
    exact ⟨run.1, run.2.1⟩
  · rintro ⟨hc, hab⟩
    obtain ⟨t', h, -⟩ := _root_.Flock.RecAlgebra.bindAndZerocheck_of_checks S.m hm digest cap p t answered.first
      answered.outer answered.z answered.rounds answered.first_bytes answered.outer_bytes answered.z_bytes
      answered.rounds_bytes rfl rfl (C := fun i => (t.rounds[t.k + 3 + i]!).coins) (fun _ _ => rfl)
      ((zerocheck_c_eq S p t.rounds t.k).trans hc.symm)
      (Prod.ext ((zerocheck_claim_eq S p t.rounds t.k).trans hab) rfl)
    exact ⟨_, t', h⟩

end Constructions.FlockTyped.Deployed
