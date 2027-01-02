module

public import Proofs.Constructions.FlockTyped.ChallengeWords

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Rounds.Execution Common
open Claims (Msg OC)
open Claims.ZKMal
open Claims.ZKMal.CoinLayer
open _root_.Flock (F128)

/-- The field words of an already checked response. -/
def responseFields (S : Constraints) (x : Msg) (j : ℕ) (m : Msg) : FlockDeploy.Coin :=
  wordBlock (openOf (CoinLayer.place (fun _ => blockFields S) x j) (coinOfD m)).cs

theorem unpack_history (S : Constraints) {x ρ : Msg} {spec : _root_.Flock.SessionSpec}
    {sts : Array _root_.Flock.Stmt} (session : sessOf x = some (spec, sts))
    (link : spec.points * spec.mPts = 2 * (24 + S.blocksLog)) (ms : List Msg)
    (parsed : ∀ j (hj : j < ms.length),
      parseD (CoinLayer.place (fun _ => blockFields S) x j) ρ ms[j] ≠ none) :
    unpackBlocks true S (ms.map rd) = unpackBlocks true S (ms.mapIdx (responseFields S x)) := by
  induction ms using List.reverseRecOn with
  | nil => rfl
  | append_singleton ms m ih =>
    have prior := ih fun j hj => by
      have h := parsed j (by simp; omega)
      rw [List.getElem_append_left hj] at h
      exact h
    have last := parsed ms.length (by simp)
    simp only [List.getElem_append_right le_rfl, Nat.sub_self, List.getElem_cons_zero] at last
    simp only [List.map_append, List.map_cons, List.map_nil, List.mapIdx_append,
      List.mapIdx_cons, List.mapIdx_nil, Nat.zero_add]
    refine unpack_parsed S session link (by simp) prior (ρ := ρ) (m := m)
      (op := openOf (CoinLayer.place (fun _ => blockFields S) x ms.length) (coinOfD m)) ?_
    rw [List.length_map]
    unfold parseD at last ⊢
    split
    · rfl
    · rename_i bad
      exact (last (ite_eq_right bad)).elim

variable {D : CircuitDescription RowOp} {blindBits width : ℕ}
  {commit : Commitment (Bits blindBits) width} (C : CommitmentCircuit commit)
  (s : DecidedStatement D commit) (least : Nat)

local notation "shape" => constraints C s least
local notation "Witness" => Opening D (Blind := Bits blindBits)
local notation "Tape" => Window F128 shape (maskSlot C s) 1536
local notation "Log" => List (Party × Message)

/-- For any history after Hello, the actual prover either refuses or
computes its next message from the authenticated field words alone.
The hash query log is exactly that of the opening checks. -/
theorem prover_history {x : Msg} {spec : _root_.Flock.SessionSpec} {sts : Array _root_.Flock.Stmt}
    (session : sessOf x = some (spec, sts))
    (link : spec.points * spec.mPts = 2 * (24 + (shape).blocksLog))
    (count : refK x = drawCount (maskedSessionTurns shape 128) + 2)
    (frame : Log → ℕ → Msg) (H : Msg → Msg) (a : Witness) (ν : CoinLayer.Nonce) (r : Tape)
    (hello ρ : Msg) (ops : List (Msg × Msg)) :
    let G := blockSession C s least frame x count
    let ms := ops.map Prod.snd
    ((G.prover a).next x ((hello, ρ) :: ops) (ν, r)).eval H =
      (if ((allOk (G.chk x ν ρ) 0 ms).eval H).1 then
        proverRound C s least (unpackBlocks true shape) (blockCut shape) frame a r
          (ms.mapIdx (responseFields shape x)) ms.length
      else [], ((allOk (G.chk x ν ρ) 0 ms).eval H).2) := by
  intro G ms
  apply Prod.ext
  case snd =>
    simp only [Proto.prover, strat, ocBind_eval]
    split <;> simp only [G, blockSession, treeSession, wrap, OC.eval, List.append_nil] <;> rfl
  unfold Proto.prover
  rw [strat_eval_cons]
  change (if ((allOk (G.chk x ν ρ) 0 ms).eval H).1 then
    proverRound C s least (unpackBlocks true shape) (blockCut shape) frame a r
      (ops.map fun p => rd p.2) (ops.map fun p => rd p.2).length else []) = _
  split
  · rename_i ok
    have checks := (allOk_eval H _ _ _).mp ok
    have fields := unpack_history shape (ρ := ρ) session link ms fun j hj => by
      intro bad
      have h := checks j hj
      rw [Nat.zero_add] at h
      simp only [G, blockSession, treeSession, wrap, bad, treeChk, OC.eval, Bool.false_eq_true] at h
    have eq : (ops.map fun p => rd p.2) = ms.map rd := by simp [ms, Function.comp_def]
    rw [eq, List.length_map]
    unfold proverRound
    rw [fields]
  · rfl

end Constructions.FlockTyped.Deployed
