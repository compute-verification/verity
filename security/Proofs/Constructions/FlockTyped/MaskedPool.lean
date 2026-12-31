module

public import Proofs.Constructions.FlockTyped.OpeningCarried
public import Proofs.Constructions.FlockTyped.OpeningRecovery
public import Proofs.Constructions.FlockTyped.MaskedStrategy
import Proofs.Constructions.FlockTyped.OpeningAsk

/-! Recovering level zero from the actual masked session. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

variable {F Digest : Type} {S : Constraints}

/-- The entries available to extraction. This needs no pads, witness
or computation of the front. A failed parse supplies no entries. -/
def maskedEntries (low : F → ℕ) (c : MaskedSessionCoins F S)
    (answer : Option (MaskedSessionResponse Digest F S)) : List (Entry Digest) :=
  match answer with
  | none => []
  | some r =>
    let one := fun (k : MaskedCoins F S) (u : MaskedResponse Digest F S) (o : MaskedOpenings Digest F) =>
      let folds := u.covered.opening.folds.modifyHead fun f => { f with rounds := [] }
      entries (checkedLevels low (hiddenSchedule S.m) r.root folds k.plain.opening) o.table
    one c.first r.first r.openings.1 ++ one c.second r.second r.openings.2

/-- The first cap is fixed before both link points. Later failures
to send a well-formed reply cannot affect it. -/
theorem masked_root_fixed (coin : Codec F) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
    (σ : Strategy) (d : MaskedSessionResponse Digest F S) (a b : MaskedSessionCoins F S)
    (fa : a.Fit) (fb : b.Fit) :
    let run := (maskedSessionPhase coin bits digest width S).sent d σ
    (run a).root = (run b).root := by
  have order := (maskedSessionPhase coin bits digest width S).sent_follows d σ
    ((maskedSessionPhase_fits coin bits digest width S _).mpr fa)
    ((maskedSessionPhase_fits coin bits digest width S _).mpr fb)
  simp only [maskedSessionPhase, twicePhase, Phase.Follows, true_implies, true_and] at order
  exact order.1

/-- Every level-zero entry in a parsed session is at a position of
the shared first word, regardless of which repetition supplied it. -/
theorem masked_first_entry [OfNat F 0] (low : F → ℕ) (c : MaskedSessionCoins F S) (r : MaskedSessionResponse Digest F S)
    (many : 0 < (hiddenSchedule S.m).length) (fit : c.Fit)
    (shaped : r.first.covered.opening.Shaped S.m ∧ r.second.covered.opening.Shaped S.m)
    (e : Entry Digest) (mem : e ∈ maskedEntries low c (some r)) (zero : e.level = 0) :
    let lv := (hiddenSchedule S.m).getD 0 noLevel
    e.cap = r.root ∧ e.lv = lv ∧ e.pos < 2 ^ lv.d := by
  have one (k : MaskedCoins F S) (u : MaskedResponse Digest F S) (o : MaskedOpenings Digest F)
      (fk : k.Fit) (su : u.covered.opening.Shaped S.m)
      (inRep : e ∈ entries (checkedLevels low (hiddenSchedule S.m) r.root
        (u.covered.opening.folds.modifyHead fun f => { f with rounds := [] }) k.plain.opening) o.table) :
      e.cap = r.root ∧ e.lv = (hiddenSchedule S.m).getD 0 noLevel ∧
        e.pos < 2 ^ ((hiddenSchedule S.m).getD 0 noLevel).d := by
    obtain ⟨_, lv, cp⟩ := checked_entry low _ _ _ _ _ inRep
    rw [zero] at lv cp
    obtain ⟨pos, atPos, member⟩ := mem_entries_pos inRep
    rw [zero] at atPos
    have len : (hiddenSchedule S.m).length = levelsAt S.m := by simp [hiddenSchedule, schedule]
    obtain ⟨_, first⟩ := checked_level low (hiddenSchedule S.m) r.root
      (u.covered.opening.folds.modifyHead fun f => { f with rounds := [] }) k.plain.opening 0
      (by omega) (by simp [len, su.2.1]) fk.1.2.1
    have eq := (Option.some.inj (atPos.symm.trans first))
    rw [(Prod.mk.inj (Prod.mk.inj eq).2).2] at member
    exact ⟨cp, lv, positions_lt low _ _ _ member⟩
  rcases List.mem_append.mp mem with h | h
  · exact one c.first r.first r.openings.1 fit.1 shaped.1 h
  · exact one c.second r.second r.openings.2 fit.2 shaped.2 h

/-- Either repetition can supply a row. The loss is charged once per
position in the shared table, regardless of how many times it was read. -/
theorem hits_masked_lost [OfNat F 0] [DecidableEq Digest] {Op : Nat → Type} {Blind : Type} {w : Nat}
    (coin : Codec F) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
    (D : CircuitDescription Op) (commit : Commitment Blind w)
    (constraints : DecidedStatement D commit → Constraints)
    (s : DecidedStatement D commit) (σ : Strategy)
    (d : MaskedSessionResponse Digest F (constraints s))
    (shape : (maskedSessionPhase coin bits digest width (constraints s)).Shaped d)
    (low : F → ℕ) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
    (saltBits : ℕ) (many : 0 < (hiddenSchedule (constraints s).m).length)
    (draws : List (MaskedSessionCoins F (constraints s))) (fit : ∀ c ∈ draws, c.Fit)
    (n : ℕ) (pos : 0 < n) :
    let lv := (hiddenSchedule (constraints s).m).getD 0 noLevel
    let size := 2 ^ lv.lanes + extraLanes
    let run := maskedRunResponse coin bits digest width D commit constraints s σ
    let answers := fun c => maskedEntries low c (run c)
    let trials := Transfer.pairs draws (seqs draws n)
    (hits trials (fun x => ∃ e ∈ answers x.1, e.level = 0 ∧
      opens node leaf saltBits e.cap lv.cap lv.d size e.pos e.row e.salt e.path = true ∧
      savedRow node leaf saltBits e.cap lv size (x.2.flatMap answers) e.pos = none) : ℝ) ≤
      ((2 ^ lv.d : ℕ) : ℝ) / (Real.exp 1 * n) * trials.length := by
  intro lv size run answers trials
  let phase := maskedSessionPhase coin bits digest width (constraints s)
  have key : ∀ c ∈ draws, ∀ e ∈ answers c, e.level = 0 →
      e.cap = (phase.sent d σ c).root ∧ e.pos < 2 ^ lv.d := by
    intro c hc e mem zero
    unfold answers at mem
    cases h : run c with
    | none => rw [h] at mem; exact False.elim (List.not_mem_nil mem)
    | some r =>
      rw [h] at mem
      have eq : phase.sent d σ c = r := masked_sent_reads coin bits digest width D commit constraints s σ c d r shape h
      have shaped : phase.Shaped (phase.sent d σ c) := phase.fill_shaped d _ shape
      rw [eq] at shaped ⊢
      have info := masked_first_entry low c r many (fit c hc)
        ((maskedSessionPhase_shaped coin bits digest width _ _).mp shaped) e mem zero
      exact ⟨info.1, info.2.2⟩
  have root : ∃ cap, ∀ c ∈ draws, (phase.sent d σ c).root = cap := by
    cases draws with
    | nil => exact ⟨[], by simp⟩
    | cons a xs =>
      refine ⟨(phase.sent d σ a).root, ?_⟩
      intro c hc
      exact masked_root_fixed coin bits digest width σ d c a (fit c hc) (fit a (by simp))
  obtain ⟨cap, fixed⟩ := root
  refine le_trans ?_ (hits_new_row node leaf saltBits cap lv size draws n pos answers)
  apply Nat.cast_le.mpr
  refine hits.mono_mem _ ?_
  rintro x hx ⟨e, mem, zero, ok, missing⟩
  have hc := (mem_pairs.mp hx).1
  obtain ⟨eq, lt⟩ := key x.1 hc e mem zero
  rw [eq, fixed x.1 hc] at ok missing
  exact ⟨e, mem, lt, ok, missing⟩

end Constructions.FlockTyped
