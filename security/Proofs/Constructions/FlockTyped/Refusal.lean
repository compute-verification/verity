module

public import Proofs.Constructions.FlockTyped.DeployedPrefix

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common
open FlockSoundness.ZK (Strategy Responder run_eq_iff prCoin_fst prCoin_congr_equiv)
open scoped ENNReal

/-- The two final openings follow both repetitions. -/
theorem masked_session_split (S : Constraints) (bits : ℕ) :
    ∃ ts, maskedSessionTurns S bits = ts ++ [.send, .send] ∧
      sendCount ts = 1 + 2 * sendCount (maskedRepetitionTurns S bits) ∧
      ts.length = 2 + (maskedRepetitionTurns S bits).length + (maskedRepetitionTurns S bits).length := by
  let rep := maskedRepetitionTurns S bits
  let ts : List Move := [.send, .draw (2 * (24 + S.blocksLog) * bits)] ++ rep ++ rep
  have turns : maskedSessionTurns S bits = ts ++ [.send,.send] := by
    rw [maskedSessionTurns_eq, List.append_assoc (_ ++ _) rep]
  have n : sendCount ts = 1 + 2 * sendCount rep := by
    simp only [ts, sendCount_append, sendCount_send, sendCount_draw, show sendCount [] = 0 from rfl]
    omega
  have len : ts.length = 2 + rep.length + rep.length := by simp [ts]; omega
  exact ⟨ts, turns, n, len⟩

/-- A public refusal occurs within one of the repetitions. Neither final
opening can be visible on that branch. -/
theorem stops_before_openings {F : Type} [Add F] [Mul F] [OfNat F 0] [OfNat F 1] [DecidableEq F]
    (pinned : Fin 7 → F) (packing : Packing F) (sl : MaskSlot) (bits : ℕ)
    {S : Constraints} (c : MaskedSessionCoins F S) (stop : c.stops packing pinned sl = true) :
    sentBefore (maskedSessionTurns S bits) (c.stopsAt pinned packing sl bits) ≤
      1 + 2 * sendCount (maskedRepetitionTurns S bits) := by
  obtain ⟨ts, turns, n, len⟩ := masked_session_split S bits
  have found : ∃ t < ts.length, c.stopsAt pinned packing sl bits t = true := by
    rw [stops_staged, Bool.or_eq_true] at stop
    rw [len]
    rcases stop with h | h
    · obtain ⟨u, lt, hu⟩ := MaskedCoins.stopsAt_of_stopsAfter pinned packing sl bits _ _ h
      exact ⟨2 + u, by omega, by simp [MaskedSessionCoins.stopsAt, hu]⟩
    · obtain ⟨u, lt, hu⟩ := MaskedCoins.stopsAt_of_stopsAfter pinned packing sl bits _ _ h
      exact ⟨2 + (maskedRepetitionTurns S bits).length + u, by omega, by simp [MaskedSessionCoins.stopsAt, hu]⟩
  obtain ⟨t, lt, h⟩ := found
  apply Nat.le_of_not_lt
  intro many
  have le : sendCount ((maskedSessionTurns S bits).take t) ≤ sendCount ts := by
    rw [turns, List.take_append_of_le_length lt.le]
    exact List.Sublist.countP_le (List.take_sublist _ _)
  have off := ((lt_sentBefore_iff ..).mp many).2 t (le.trans_eq n)
  exact Bool.noConfusion (h.symm.trans off)

/-- The simulator's dummy randomness has the honest marginal law. -/
theorem SimWindow.uniform_dummy {F : Type} [Fintype F] [Nonempty F] {S : Constraints} {sl : MaskSlot}
    {b : ℕ} {α : Type} (f : Window F S sl b → α) :
    (PMF.uniformOfFintype (SimWindow F S sl b)).map (fun u => f u.dummy) =
      (PMF.uniformOfFintype (Window F S sl b)).map f := by
  have : Nonempty (Fin 2 → SimRepetition F S b) :=
    ⟨(Classical.ofNonempty : SimWindow F S sl b).reps⟩
  apply PMF.ext
  intro x
  rw [← PMF.toOuterMeasure_apply_singleton, ← PMF.toOuterMeasure_apply_singleton,
    toOuterMeasure_uniform_map, toOuterMeasure_uniform_map]
  exact (prCoin_congr_equiv SimWindow.equiv (fun p => f p.1 ∈ ({x} : Set α))).trans (prCoin_fst (E := Fin 2 → SimRepetition F S b) (fun t => f t ∈ ({x} : Set α)))


namespace Deployed
open _root_.Flock (F128)

private def once {Ω : Type} (f : Ω → List Message) : Strategy Ω (List Message) Unit 1 :=
  ⟨fun r _ _ => f r, fun _ _ _ _ _ => rfl⟩

private def silent : Responder (List Message) Unit 1 := ⟨fun _ _ => (), fun _ _ _ _ => rfl⟩

private theorem once_close {Ω : Type} [Fintype Ω] [Nonempty Ω] (f g : Ω → List Message) {ε : ℝ≥0∞}
    (h : StatClose ε ((PMF.uniformOfFintype Ω).map (FlockSoundness.ZK.run (once f) silent))
      ((PMF.uniformOfFintype Ω).map (FlockSoundness.ZK.run (once g) silent))) :
    StatClose ε ((PMF.uniformOfFintype Ω).map f) ((PMF.uniformOfFintype Ω).map g) := by
  have result := h.map (fun v => v 0)
  rw [PMF.map_comp, PMF.map_comp] at result
  exact result

private def fixedInput {Ω : Type} (f : Ω → (Fin 1 → Unit) → Fin 1 → List Message) :
    Strategy Ω (List Message) Unit 1 :=
  ⟨f, fun r u v i _ => congrArg (fun a => f r a i) (Subsingleton.elim u v)⟩

private theorem fixed_close {Ω T K : Type} [Fintype Ω] [Nonempty Ω]
    (f g : K → Ω → List Message) (c : K)
    (u v : T → (Fin 1 → Unit) → Fin 1 → List Message) (ε : ℝ≥0∞)
    (h : ∀ (P Q : Strategy Ω (List Message) Unit 1) (V : Responder (List Message) Unit 1),
      (∀ r x, P.msg r x = fun _ => f c r) → (∀ r x, Q.msg r x = fun _ => g c r) →
      ∀ U U' : Strategy T (List Message) Unit 1, U.msg = u → U'.msg = v →
      StatClose ε ((PMF.uniformOfFintype Ω).map (FlockSoundness.ZK.run P V))
        ((PMF.uniformOfFintype Ω).map (FlockSoundness.ZK.run Q V))) :
    StatClose ε ((PMF.uniformOfFintype Ω).map (f c)) ((PMF.uniformOfFintype Ω).map (g c)) :=
  once_close _ _ (h (once (f c)) (once (g c)) silent (fun _ _ => rfl) (fun _ _ => rfl)
    (fixedInput u) (fixedInput v) rfl rfl)

variable [Inhabited (ByteDigest 64)] {D : CircuitDescription RowOp} {blindBits width : ℕ}
  {commit : Commitment (Bits blindBits) width} (C : CommitmentCircuit commit)
  (s : DecidedStatement D commit) (least : Nat)

local notation "setup" => (constraints C · least)
local notation "shape" => constraints C s least
local notation "slot" => maskSlot C s
local notation "Draw" => FitCoins (E := F128) (shape)
local notation "Witness" => Opening D (Blind := Bits blindBits)
local notation "Tape" => Window F128 (shape) (slot) 1536

/-- Fixing the challenges is a special case of adaptive prefix privacy. -/
theorem fixed_preReplies {δ : ℝ≥0∞} (hide : Claims.Hm96Hiding deployedLeaf.My deployedLeaf.cs δ)
    (cov : Covered D commit setup (maskSlot C) s)
    (a b : Witness) (reg : RegionsPublic shape (encode C s least a))
    (reg' : RegionsPublic shape (encode C s least b)) (c : Draw) :
    let view := fun w => (PMF.uniformOfFintype (Tape)).map (preReplies C s least w c)
    StatClose (2 * (Fintype.card (SaltIndex shape) : ℝ≥0∞) * δ) (view a) (view b) := by
  let readOne := fun _ : Fin 1 → Unit => c
  let frameOne := fun (_ : Fin 1 → Unit) (ms : List Message) (_ : Fin 1) => ms
  exact fixed_close (preReplies C s least a) (preReplies C s least b) c
    (preMasked C s least readOne frameOne a) (preMasked C s least readOne frameOne b) _
    (preReplies_close C s least readOne frameOne hide cov a b reg reg')

end Deployed
end Constructions.FlockTyped
