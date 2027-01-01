module

public import Proofs.Constructions.FlockTyped.MaskedDrawsBack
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
      simp only [foldRequest,closeRequest,ab,List.foldr_cons,List.foldr_nil,
        List.flatMap_cons,foldDraws,List.append_assoc] at tail ⊢
      exact tail

private theorem levels_eq (m : Nat) (c : OpeningCoins E) (ls : List Nat) (fs : List (FoldCoins E))
    (len : fs.length = ls.length) (fit : ∀ x ∈ ls.zip fs, FoldFits m x.1 x.2)
    (last : c.rounds.length = lanesAt m (levelsAt m - 1)) :
    levelsRequest coin bits c fs =
      Phase.request ((ls.flatMap fun i => laneTurns m i bits ++ foldTurns m i bits) ++
        (laneTurns m (levelsAt m - 1) bits ++ lastTurns m bits))
        (fs.flatMap (foldDraws coin bits) ++ (c.rounds.map (num).wide.write ++ queryDraws coin bits c.query)) := by
  have endLevel := level_eq coin bits m (levelsAt m - 1) c.rounds (lastTurns m bits).tail
    (queryDraws coin bits c.query) last
  have done := folds_eq coin bits m ls fs
    (laneTurns m (levelsAt m - 1) bits ++ lastTurns m bits)
    (c.rounds.map (num).wide.write ++ queryDraws coin bits c.query) len fit
  erw [← endLevel] at done
  exact done

theorem openingRequest_eq (S : Constraints) (c : OpeningCoins E) (fit : c.Fit S) :
    openingRequest coin bits c =
      Phase.request (openingTurns S.m bits) (openingDraws coin bits S.m c) := by
  obtain ⟨_,⟨nf,fs⟩,len,_⟩ := (OpeningCoins.fit_iff S c).mp fit
  rw [openingRequest,openingTurns_eq,openingDraws_eq coin bits S c fit]
  have done := levels_eq coin bits S.m c (List.range (levelsAt S.m - 1)) c.folds
    (by simpa using nf) ((forall_zip_range (fun i f => FoldFits S.m i f) c.folds _ nf).mpr fs) len
  exact congrArg (fun p : Peer => Endpoint.send prover (((num).count c.point.length).write c.point)
    (.recv prover fun _ => .send prover ((num).write c.batch) (.recv prover fun _ => p))) done

variable {D : Type} (dg : Codec D) (db : Nat)
local notation "hiddenAt" => hiddenOpeningPhase coin bits dg db

private theorem hidden_draws (S : Constraints) (c : OpeningCoins E) (pair : Wide E × Wide E)
    (fit : c.FitAt (hiddenSchedule S.m) S) (f : FoldCoins E) (fs : List (FoldCoins E))
    (eq : c.folds = f :: fs) :
    ((hiddenAt) S.m).draws ⟨c,pair⟩ =
      [((num).count c.point.length).write c.point,(num).write c.batch] ++
      (f.rounds.map (num).wide.write ++ ((num).wide.write pair.1 :: (num).wide.write pair.2 ::
        (tailDraws coin bits f.samples f.query ++ (fs.flatMap (foldDraws coin bits) ++
          (c.rounds.map (num).wide.write ++ queryDraws coin bits c.query))))) := by
  obtain ⟨point,batch,folds,rounds,⟨qs,al,β⟩⟩ := c
  cases eq
  obtain ⟨fp,zero,⟨nf,fits⟩,fr,fq,fa⟩ := (hiddenFit_iff S point batch f fs rounds ⟨qs,al,β⟩).mp fit
  obtain ⟨r,rs,z₀,z₁,β₀,β₁,us,as,b,rfl⟩ := foldFits_ofFn (lanesAt_pos S.m 0) zero
  rw [← Nat.sub_add_cancel (lanesAt_pos S.m (levelsAt S.m - 1))] at fr
  obtain ⟨x,xs,rfl⟩ := exists_cons_ofFn fr
  obtain ⟨point,rfl⟩ := exists_ofFn fp
  obtain ⟨qs,rfl⟩ := exists_ofFn fq
  obtain ⟨al,rfl⟩ := exists_ofFn fa
  have tail : (Phase.list (List.range' 1 (levelsAt S.m - 2)) (foldPhase coin bits dg db S.m)).draws fs =
      fs.flatMap (foldDraws coin bits) := by
    rw [Phase.draws, List.flatMap_congr fun y my => foldPhase_draws coin bits dg db S.m _ _
      ((forall_zip_range' (fun l f => FoldFits S.m l f) fs 1 _ nf).mpr fits y my)]
    conv_rhs => rw [← List.map_snd_zip (l₁ := List.range' 1 (levelsAt S.m - 2)) (l₂ := fs) (by simp [nf])]
    rw [List.flatMap_map]
  simp only [Phase.draws] at tail
  simp only [hiddenOpeningPhase,closePhase,lastPhase,samplePhase,Phase.draws,lanesPhase_draws,
    List.headD_cons,List.tail_cons,getD_ofFn,getD_cons,List.getD_cons_zero,tail]
  simp [tailDraws,queryDraws,writeVector_eq,Format.count]

theorem hiddenRequest_eq (S : Constraints) (c : HiddenCoins E)
    (fit : c.opening.FitAt (hiddenSchedule S.m) S) :
    hiddenRequest coin bits c =
      Phase.request ((hiddenAt) S.m).turns (((hiddenAt) S.m).draws c) := by
  obtain ⟨o,pair⟩ := c
  obtain ⟨f,fs,eq⟩ := hiddenFit_cons fit
  change o.folds = f :: fs at eq
  have shape := (hiddenFit_iff S o.point o.batch f fs o.rounds o.query).mp (by rw [← eq]; exact fit)
  obtain ⟨_,zero,⟨nf,fits⟩,last,_⟩ := shape
  have rest := levels_eq coin bits S.m o (List.range' 1 (levelsAt S.m - 2)) fs
    (by simpa using nf) ((forall_zip_range' (fun l f => FoldFits S.m l f) fs 1 _ nf).mpr fits) last
  let m := S.m
  let l := levelsAt m - 1
  let us := ((List.range' 1 (levelsAt m - 2)).flatMap fun i => laneTurns m i bits ++ foldTurns m i bits) ++
    (laneTurns m l bits ++ lastTurns m bits)
  let es := fs.flatMap (foldDraws coin bits) ++ (o.rounds.map (num).wide.write ++ queryDraws coin bits o.query)
  have lanes := level_eq coin bits m 0 f.rounds
    (.draw (2 * bits) :: .draw (2 * bits) :: (closeTurns (hiddenQueries m) (levelAt m 1).cols bits ++ us))
    ((num).wide.write pair.1 :: (num).wide.write pair.2 :: (tailDraws coin bits f.samples f.query ++ es)) zero.1
  obtain ⟨a,b,ab⟩ := List.length_eq_two.mp zero.2.1
  rw [hidden_draws coin bits dg db S o pair fit f fs eq]
  simp only [hiddenRequest,eq,List.headD_cons,List.tail_cons,closeRequest,ab,List.foldr_cons,List.foldr_nil,
    rest,tailDraws,List.flatMap_cons,List.flatMap_nil,List.append_assoc] at lanes ⊢
  exact congrArg (fun p : Peer => Endpoint.send prover (((num).count o.point.length).write o.point)
    (.recv prover fun _ => .send prover ((num).write o.batch) (.recv prover fun _ => p))) lanes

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
