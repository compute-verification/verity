module

public import Proofs.Constructions.FlockTyped.OpeningOrder
public import Proofs.Constructions.FlockTyped.OpeningFrames
public import Proofs.Constructions.FlockTyped.Parameters
public import Proofs.Constructions.FlockTyped.SessionChecks

/-! Projection supplies each sample exchange and every lane round.
The original readers determine frame boundaries, including the cap
or final word sharing the last lane's message. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Endpoint Rounds

namespace Lanes
variable {E : Type} (coin : Codec E) (bits : Nat)
local notation "Peer" => Endpoint Party Message Bool
local notation "num" => Format.number coin bits

section
variable [Zero E] [Add E] [Mul E] [Extension E] [OfNat E 1]

/-- Frame the coordinates as one point and request the prover's output.
At level zero the frame contains the value alone. In a fold it also
contains the coefficients. In both cases the batching challenge follows. -/
def samplePlan (g : Nat → E) (x : List E × E) (next : Peer) : Peer :=
  let log := (evaluateAt x.1.length).deliveryPlan some Arithmetic.eval (fun _ => false)
    (Sum.elim (fun _ => Linear.verifier) (fun _ => Linear.prover))
    (Sum.elim (fun _ => Linear.verifier) (fun _ => Linear.prover)) (sampleInputs g x.1)
  let point := (log.take x.1.length).map Delivery.value
  .send prover (((num).count x.1.length).write point)
    (receiveRuns Linear.prover prover (num).write (.send prover ((num).write x.2) next)
      (log.drop x.1.length) false)

omit [Extension E] in
/-- The verifier can erase the prover's table, even for a partial exchange. -/
theorem sampleRequest_eq (g : Nat → E) (x : List E × E) (next : Peer) :
    samplePlan coin bits g x next = sampleRequest coin bits x next := by
  unfold samplePlan sampleRequest
  rw [sample_plan]
  simp only [List.take_left' (List.length_map ..),List.drop_left' (List.length_map ..),List.map_map]
  simp only [Function.comp_def]
  erw [List.map_id]
  rfl

end

private theorem level_eq (m l : Nat) (rs : List (Wide E)) (ts : List Move)
    (ds : List Message) (len : rs.length = lanesAt m l) :
    levelRequest coin bits rs (Phase.request ts ds) =
      Phase.request (laneTurns m l bits ++ .send :: ts) (rs.map (num).wide.write ++ ds) := by
  rw [rounds_request _ _ len (lanesAt_pos m l)]
  simp only [lanesPhase,Phase.rounds,Phase.turns_append,Phase.turns_each]
  rfl

private theorem folds_eq (m : Nat) (ls : List Nat) (fs : List (FoldCoins E))
    (us : List Move) (es : List Message) (len : fs.length = ls.length)
    (fit : ∀ x ∈ ls.zip fs, FoldFits m x.1 x.2) :
    fs.foldr (foldRequest coin bits) (Phase.request us es) =
      Phase.request ((ls.flatMap fun l => laneTurns m l bits ++ foldTurns m l bits) ++ us)
        (fs.flatMap (foldDraws coin bits) ++ es) := by
  induction ls generalizing fs with
  | nil =>
    have h : fs = [] := List.length_eq_zero_iff.mp len
    subst fs
    rfl
  | cons l ls ih =>
    cases fs with
    | nil => simp at len
    | cons f fs =>
      rw [List.zip_cons_cons] at fit
      have h : FoldFits m l f := fit (l,f) (by simp)
      rw [List.foldr_cons,ih fs (Nat.succ.inj len) (fun x hx => fit x (by simp [hx]))]
      obtain ⟨a,b,ab⟩ := List.length_eq_two.mp h.2.1
      have tail := level_eq coin bits m l f.rounds
        ((foldTurns m l bits).tail ++ ((ls.flatMap fun i => laneTurns m i bits ++ foldTurns m i bits) ++ us))
        (tailDraws coin bits f.samples f.query ++ (fs.flatMap (foldDraws coin bits) ++ es)) h.1
      simp only [foldRequest,ab,List.foldr_cons,List.foldr_nil,
        List.flatMap_cons,foldDraws,List.append_assoc] at tail ⊢
      exact tail

theorem openingRequest_eq (S : Constraints) (c : OpeningCoins E) (fit : c.Fit S) :
    openingRequest coin bits c =
      Phase.request (openingTurns S.m bits) (openingDraws coin bits S.m c) := by
  obtain ⟨_,⟨nf,fs⟩,len,_⟩ := (OpeningCoins.fit_iff S c).mp fit
  let l := levelsAt S.m - 1
  have last := level_eq coin bits S.m l c.rounds (lastTurns S.m bits).tail
    (queryDraws coin bits c.query) len
  rw [openingRequest,openingTurns_eq,openingDraws_eq coin bits S c fit]
  have done := folds_eq coin bits S.m (List.range l) c.folds
    (laneTurns S.m l bits ++ lastTurns S.m bits)
    (c.rounds.map (num).wide.write ++ queryDraws coin bits c.query) (by simpa [l] using nf)
    ((forall_zip_range (fun i f => FoldFits S.m i f) c.folds l nf).mpr fs)
  erw [← last] at done
  exact congrArg (fun p : Peer => Endpoint.send prover (((num).count c.point.length).write c.point)
    (.recv prover fun _ => .send prover ((num).write c.batch) (.recv prover fun _ => p))) done

end Lanes

namespace Deployed
open _root_.Flock (F128)

def projectedOpening (S : Constraints) (limit : Nat) (c : OpeningCoins F128) :=
  (Lanes.openingRequest numberCodec 128 c).readFrames (fun _ reader => reader)
    ((Frame.openingChecks 128 512 S.m).map (Frame.receiveChecked prover limit))

theorem projectedOpening_eq (S : Constraints) (limit : Nat) (c : OpeningCoins F128) (fit : c.Fit S) :
    projectedOpening S limit c = (openingChecks S.m).endpoint limit c := by
  rw [projectedOpening,← opening_tests,Lanes.openingRequest_eq _ _ _ _ fit]
  rfl

end Deployed
end Constructions.FlockTyped
