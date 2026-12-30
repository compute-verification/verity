import Proofs.Constructions.FlockTyped.OpeningLaw
import Proofs.Constructions.FlockTyped.ZerocheckPhase
import Proofs.Constructions.FlockTyped.LincheckPhase
import Proofs.Constructions.FlockTyped.LinkPhase
import Proofs.Constructions.FlockTyped.RingSwitchPhase

/-! The composed laws, at a field of characteristic 2: the honest repetition's response passes `checkRepetition`
(`repetition_correct`, the library's `RepetitionCorrect`) and the honest session passes `flock`
(`session_correct`, `SessionCorrect`), from each phase's law. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset Verity Verity.Security

variable {F : Type} [Field F] [CharP F 2] [Extension F] (lagrange : F → Fin 64 → F) (skip : SkipDomain F)
  (pinned : Fin 7 → F) (facts : ∀ z, SkipFacts lagrange skip.nodes z (skip.vanishing z) (skip.other z))
  (fixed : ∀ i, pinned i ≠ 1) (packing : Packing F) (pf : PackingFacts packing) (ω : ℕ → F)
  {Digest : Type} [Inhabited Digest] (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : ℕ) (low : F → ℕ)

include facts fixed pf in
/-- **A repetition's law** (`RepetitionCorrect`). -/
theorem repetition_correct [DecidableEq Digest] : RepetitionCorrect lagrange skip pinned packing ω node leaf saltBits low := by
  intro S w points c hz h1 h2 hout hfit hsalt r chk
  obtain ⟨z₁, z₂, z₃⟩ := zerocheck_phase_correct lagrange skip pinned facts fixed S w.table c.zerocheck hz hout
  obtain ⟨l₁, l₂, l₃⟩ := lincheck_phase_correct lagrange S w.table _ c.lincheck hz z₃
  have hcs : ∀ i, (gather (lincheck lagrange S w.table (zerocheck lagrange skip pinned S w.table c.zerocheck).1
      c.lincheck).1 (Evaluations.cClaim lagrange (zerocheck lagrange skip pinned S w.table c.zerocheck).1)
      (link S points) i).Holds w.table := fun i => by
    unfold gather
    split_ifs
    · exact l₃
    · exact z₃.2.2
    · exact link_correct S w.table points _ hz
  obtain ⟨s₁, s₂, s₃⟩ := ringSwitch_correct packing pf S w.table _ c.ringSwitch hcs
  have hO := opening_holds ω node leaf saltBits low packing.pack packing.bit S w _ c.opening h1 h2 hfit hsalt
    pf.pack_bit s₃
  have hlift : (fun i => (link S points i).lift) = link S points := funext fun i => by
    simp only [Claim.lift, Sent.zero, zero_add]
  simp only [r, chk, repetition, checkRepetition, Common.mapResponse, Prod.map_fst, Prod.map_snd, id, hlift]
  rw [z₁, l₁, s₁]
  refine ⟨fun e he => ?_, z₂, hO⟩
  rcases List.mem_append.mp he with he | he
  · exact l₂ e he
  · exact s₂ e he

section session
variable {Op : ℕ → Type} {Blind : Type} {width : ℕ} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : CircuitStatement D commit → Constraints)
  (encode : (s : CircuitStatement D commit) → Opening D (Blind := Blind) → Table (constraints s))

include facts fixed pf in
/-- **The session's law** (`SessionCorrect`). -/
theorem session_correct [DecidableEq F] [DecidableEq Digest] :
    SessionCorrect D commit constraints encode lagrange skip pinned packing ω node leaf saltBits low := by
  intro s a tape c hz h1 h2 ho₁ ho₂ hf₁ hf₂ hs
  have R₁ := repetition_correct lagrange skip pinned facts fixed packing pf ω node leaf saltBits low (constraints s)
    ⟨encode s a, tape⟩ c.points c.first hz h1 h2 ho₁ hf₁ hs
  have R₂ := repetition_correct lagrange skip pinned facts fixed packing pf ω node leaf saltBits low (constraints s)
    ⟨encode s a, tape⟩ c.points c.second hz h1 h2 ho₂ hf₂ hs
  obtain ⟨a₁, b₁, c₁, d₁⟩ := R₁
  obtain ⟨a₂, b₂, c₂, d₂⟩ := R₂
  simp only [flock, equations, session]
  simp only [Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq, List.mem_append, List.mem_cons, List.mem_nil_iff,
    or_false]
  refine ⟨⟨⟨d₁, d₂⟩, fun e he => ?_⟩, fun p hp => ?_⟩
  · rcases he with ((h | h) | h) | h
    · exact a₁ e h
    · exact a₂ e h
    · exact c₁ e h
    · exact c₂ e h
  · rcases hp with rfl | rfl
    · exact b₁
    · exact b₂
end session

end Constructions.FlockTyped
