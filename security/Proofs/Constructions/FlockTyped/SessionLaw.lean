module

public import Proofs.Constructions.FlockTyped.OpeningLaw
public import Proofs.Constructions.FlockTyped.ZerocheckPhase
public import Proofs.Constructions.FlockTyped.LincheckPhase
public import Proofs.Constructions.FlockTyped.LinkPhase
public import Proofs.Constructions.FlockTyped.RingSwitchPhase

/-! The composed laws, at a field of characteristic 2: the honest repetition's response passes `checkRepetition`
(`repetition_correct`, the library's `RepetitionCorrect`) and the honest session passes `flock`
(`session_correct`, `SessionCorrect`), from each phase's law. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset Verity Verity.Security

variable {F : Type} [Field F] [CharP F 2] [Extension F] (lagrange : F → Fin 64 → F) (skip : SkipDomain F)
  (pinned : Fin 7 → F) (facts : ∀ z, SkipFacts lagrange skip.nodes z (skip.vanishing z) (skip.other z))
  (fixed : ∀ i, pinned i ≠ 1) (packing : Packing F) (pf : PackingFacts packing) (ω : ℕ → F)
  {Digest : Type} [Inhabited Digest] (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : ℕ) (low : F → ℕ)

include facts fixed pf in
omit [Extension F] in
/-- **The front's law**: on a satisfying table, at the link claims of any link points and outer coins not 1, the front's
    check of the honest responses leaves the honest batched claim, which is true of the table, and equations and a
    product that hold; and the c the honest front repeats is the one the zerocheck's check leaves. -/
theorem honestFront_correct (S : Constraints) (z : Table S) (points : LinkPoints F S) (c : RepetitionCoins F S)
    (hz : Satisfies S z) (hout : ∀ i, c.zerocheck.outer i ≠ 1) :
    let f := honestFront lagrange skip pinned packing S z (link S points) c
    let v := checkFront lagrange skip pinned packing S (fun i => (link S points i).lift) f.2.1 f.2.2.1 f.2.2.2 c
    v.1 = f.1.1 ∧ Hold v.2.1 ∧ v.2.2.Holds ∧ f.1.1.Holds packing.pack z ∧
      (checkZerocheck skip pinned S f.2.1 c.zerocheck).1.c = f.1.2 := by
  intro f v
  obtain ⟨z₁, z₂, z₃⟩ := zerocheck_phase_correct lagrange skip pinned facts fixed S z c.zerocheck hz hout
  obtain ⟨l₁, l₂, l₃⟩ := lincheck_phase_correct lagrange S z _ c.lincheck hz z₃
  have hcs : ∀ i, (gather (lincheck lagrange S z (zerocheck lagrange skip pinned S z c.zerocheck).1
      c.lincheck).1 (Evaluations.cClaim lagrange (zerocheck lagrange skip pinned S z c.zerocheck).1)
      (link S points) i).Holds z := fun i => by
    unfold gather
    split_ifs
    · exact l₃
    · exact z₃.2.2
    · exact link_correct S z points _ hz
  obtain ⟨s₁, s₂, s₃⟩ := ringSwitch_correct packing pf S z _ c.ringSwitch hcs
  have hlift : (fun i => (link S points i).lift) = link S points := funext fun i => by
    simp only [Claim.lift, Sent.zero, zero_add]
  simp only [v, f, honestFront, checkFront, hlift]
  rw [z₁, l₁, s₁]
  exact ⟨rfl, List.forall_mem_append.mpr ⟨l₂, s₂⟩, z₂, s₃, rfl⟩

include facts fixed pf in
/-- **A repetition's law** (`RepetitionCorrect`). -/
theorem repetition_correct [DecidableEq Digest] : RepetitionCorrect lagrange skip pinned packing ω node leaf saltBits low := by
  intro S w points c hz h1 h2 hout hfit hsalt r chk
  obtain ⟨claim, equations, product, holds, -⟩ :=
    honestFront_correct lagrange skip pinned facts fixed packing pf S w.table points c hz hout
  have opened := opening_holds ω node leaf saltBits low packing.pack packing.bit S w _ c.opening h1 h2 hfit hsalt
    pf.pack_bit holds
  simp only [r, chk, repetition, checkRepetition, Common.mapResponse, Prod.map_fst, Prod.map_snd, id]
  rw [claim]
  exact ⟨List.forall_mem_append.mpr ⟨equations, opened.1⟩, product, opened.2⟩

omit [Field F] [CharP F 2] [Extension F] in
theorem take_drop_append (t x : List Bool) {n k b : ℕ} (hk : k + b ≤ n) (hn : n ≤ t.length) :
    ((t.take n ++ x).drop k).take b = (t.drop k).take b := by
  rw [List.drop_append_of_le_length (by simp; omega), List.take_append_of_le_length (by simp; omega), List.drop_take,
    List.take_take, Nat.min_eq_left (by omega)]

omit [Field F] [CharP F 2] [Extension F] in
/-- A repetition's tape keeps level 0's salts. -/
theorem saltsAt_repetition (S : Constraints) (w : Witness S) (r : ℕ) (hs : (w.repetition saltBits r).Salted saltBits) :
    saltsAt saltBits (schedule S.m) (w.repetition saltBits r).tape 0 = saltsAt saltBits (schedule S.m) w.tape 0 := by
  obtain ⟨n, hn⟩ : ∃ n, levelsAt S.m = n + 1 := ⟨levelsAt S.m - 1, by unfold levelsAt; split_ifs <;> omega⟩
  have hsch : schedule S.m = levelAt S.m 0 :: (List.range n).map fun l => levelAt S.m (l + 1) := by
    rw [schedule, hn, List.range_succ_eq_map, List.map_cons, List.map_map]; rfl
  set first := 2 ^ (levelAt S.m 0).d * saltBits
  have hfirst : first ≤ w.tape.length := by
    by_contra hlt
    have ht : (w.repetition saltBits r).tape = w.tape := by
      simp only [Witness.repetition, hsch, List.map_cons, List.headD_cons]
      rw [List.take_of_length_le (by omega), List.drop_of_length_le (by omega), List.append_nil]
    unfold Witness.Salted at hs
    rw [ht, hsch, List.map_cons, List.sum_cons] at hs
    omega
  simp only [saltsAt_eq, List.take_zero, List.map_nil, List.sum_nil, Nat.zero_add]
  refine List.map_congr_left fun p hp => ?_
  rw [List.mem_range, hsch] at hp
  simp only [List.getD_cons_zero] at hp
  simp only [Witness.repetition, hsch, List.map_cons, List.headD_cons]
  exact take_drop_append _ _ (by rw [← Nat.succ_mul]; exact Nat.mul_le_mul_right _ hp) hfirst

omit [CharP F 2] [Extension F] in
/-- A repetition's tape keeps level 0's salts, so its commitment is the table's. -/
theorem commitment_repetition (pack : Word → F) (unpack : F → Word) (S : Constraints) (w : Witness S) (r : ℕ)
    (hs : (w.repetition saltBits r).Salted saltBits) :
    commitment ω node leaf saltBits pack unpack S (w.repetition saltBits r) = commitment ω node leaf saltBits pack unpack S w := by
  simp only [commitment, saltsAt_repetition saltBits S w r hs]
  rfl

section session
variable {Op : ℕ → Type} {Blind : Type} {width : ℕ} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints)
  (encode : (s : DecidedStatement D commit) → Opening D (Blind := Blind) → Table (constraints s))

include facts fixed pf in
/-- **The session's law** (`SessionCorrect`). -/
theorem session_correct [DecidableEq F] [DecidableEq Digest] :
    SessionCorrect D commit constraints encode lagrange skip pinned packing ω node leaf saltBits low := by
  intro s a tape c hz h1 h2 ho₁ ho₂ hf₁ hf₂ hs
  have R₁ := repetition_correct lagrange skip pinned facts fixed packing pf ω node leaf saltBits low (constraints s)
    ((⟨encode s a, tape⟩ : Witness _).repetition saltBits 0) c.points c.first hz h1 h2 ho₁ hf₁ (hs 0 (by omega))
  have R₂ := repetition_correct lagrange skip pinned facts fixed packing pf ω node leaf saltBits low (constraints s)
    ((⟨encode s a, tape⟩ : Witness _).repetition saltBits 1) c.points c.second hz h1 h2 ho₂ hf₂ (hs 1 (by omega))
  rw [commitment_repetition ω node leaf saltBits _ _ _ _ _ (hs 0 (by omega))] at R₁
  rw [commitment_repetition ω node leaf saltBits _ _ _ _ _ (hs 1 (by omega))] at R₂
  obtain ⟨a₁, b₁, d₁⟩ := R₁
  obtain ⟨a₂, b₂, d₂⟩ := R₂
  simp only [flock, equations, session, memo_bit]
  simp only [Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq, List.mem_append, List.mem_cons, List.mem_nil_iff,
    or_false]
  refine ⟨⟨⟨d₁, d₂⟩, fun e he => ?_⟩, fun p hp => ?_⟩
  · exact he.elim (a₁ e) (a₂ e)
  · rcases hp with rfl | rfl
    · exact b₁
    · exact b₂
end session

end Constructions.FlockTyped
