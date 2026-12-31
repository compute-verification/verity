module

public import Proofs.Constructions.FlockTyped.MaskedCap
public import Proofs.Constructions.FlockTyped.MaskedPool

/-! Rerunning either masked repetition after an intermediate cap. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

variable {F Digest : Type} [OfNat F 0]

/-- All challenges through the lanes of fold l, including the first
repetition only when the second is being rerun. -/
def sameSessionPrefix {S : Constraints} (second : Bool) (l : ℕ) (a b : MaskedSessionCoins F S) : Prop :=
  let c := if second then a.second else a.first
  let d := if second then b.second else b.first
  let front := fun k : MaskedCoins F S => (k.plain.zerocheck, k.plain.lincheck, k.plain.ringSwitch)
  a.points = b.points ∧ (second = true → a.first = b.first) ∧ front c = front d ∧
    sameCapPrefix l c.opening d.opening

omit [OfNat F 0] in
/-- The selected repetition of a parsed live session. -/
def laterEntries {S : Constraints} (low : F → ℕ) (second : Bool)
    (c : MaskedSessionCoins F S) (reply : Option (MaskedSessionResponse Digest F S)) : List (Entry Digest) :=
  match reply with
  | none => []
  | some r => maskedRepEntries low r.root (if second then c.second else c.first)
      (if second then r.second else r.first) (if second then r.openings.2 else r.openings.1)

/-- Fix the challenges up to a cap and rerun the remaining session.
The probability of seeing any new verified row of the next word is
bounded by its number of positions divided by e times the rerun count.
Neither a refusal nor a parse failure contributes rows to the pool. -/
theorem hits_masked_later [DecidableEq Digest] {Op : Nat → Type} {Blind : Type} {w : Nat}
    (coin : Codec F) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
    (D : CircuitDescription Op) (commit : Commitment Blind w)
    (constraints : DecidedStatement D commit → Constraints)
    (s : DecidedStatement D commit) (σ : Strategy)
    (d : MaskedSessionResponse Digest F (constraints s))
    (shape : (maskedSessionPhase coin bits digest width (constraints s)).Shaped d)
    (low : F → ℕ) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
    (saltBits : ℕ) (second : Bool) (l : ℕ) (valid : l < levelsAt (constraints s).m - 1)
    {X : Type} (draws : List X) (session : X → MaskedSessionCoins F (constraints s))
    (fit : ∀ c ∈ draws, (session c).Fit)
    (fixed : ∀ c ∈ draws, ∀ a ∈ draws, sameSessionPrefix second l (session c) (session a))
    (n : ℕ) (pos : 0 < n) :
    let lv := (hiddenSchedule (constraints s).m).getD (l + 1) noLevel
    let size := 2 ^ lv.lanes
    let run := maskedRunResponse coin bits digest width D commit constraints s σ
    let answers := fun x => laterEntries low second (session x) (run (session x))
    let trials := Transfer.pairs draws (seqs draws n)
    (hits trials (fun x => ∃ e ∈ answers x.1, e.level = l + 1 ∧
      opens node leaf saltBits e.cap lv.cap lv.d size e.pos e.row e.salt e.path = true ∧
      savedRow node leaf saltBits e.cap lv size (x.2.flatMap answers) e.pos = none) : ℝ) ≤
      ((2 ^ lv.d : ℕ) : ℝ) / (Real.exp 1 * n) * trials.length := by
  intro lv size run answers trials
  let k := fun x => if second then (session x).second else (session x).first
  let u := fun r : MaskedSessionResponse Digest F (constraints s) => if second then r.second else r.first
  let phase := maskedSessionPhase coin bits digest width (constraints s)
  let sent := fun x => phase.sent d σ (session x)
  let cap := fun c => ((u (sent c)).covered.opening.folds.map (·.cap)).getD l []
  have fk : ∀ c ∈ draws, (k c).Fit := by
    intro c hc
    cases second
    · exact (fit c hc).1
    · exact (fit c hc).2
  have su : ∀ c, (u (sent c)).covered.opening.Shaped (constraints s).m := by
    intro c
    have ok : phase.Shaped (sent c) := phase.fill_shaped d _ shape
    have both := (maskedSessionPhase_shaped coin bits digest width _ _).mp ok
    cases second
    · exact both.1
    · exact both.2
  refine hits_at_cap node leaf saltBits lv size (l + 1) draws n pos answers cap ?_ ?_
  · intro c hc a ha
    obtain ⟨points, prior, front, same⟩ := fixed c hc a ha
    have order := (masked_opening_order coin bits digest width σ d second (session c) (session a)
      (fit c hc) (fit a ha) points prior front).2.2
    exact hidden_cap_order coin bits digest width (k c).opening (k a).opening _ _
      (fk c hc).1 (fk a ha).1 (su c) (su a) order l valid same
  · intro c hc e mem level
    unfold answers laterEntries at mem
    cases h : run (session c) with
    | none => rw [h] at mem; exact False.elim (List.not_mem_nil mem)
    | some r =>
      rw [h] at mem
      have eq : sent c = r := masked_sent_reads coin bits digest width D commit constraints s σ (session c) d r shape h
      rw [← eq] at mem
      have info := masked_rep_entry low (sent c).root (k c) (u (sent c))
        (if second then (sent c).openings.2 else (sent c).openings.1) (fk c hc) (su c) e mem
      rw [level] at info
      exact ⟨info.1, info.2.2⟩

end Constructions.FlockTyped
