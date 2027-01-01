module

public import Proofs.Constructions.FlockTyped.OpeningOrder
public import Proofs.Constructions.FlockTyped.OpeningFrames
public import Proofs.Constructions.FlockTyped.Parameters
public import Proofs.Constructions.FlockTyped.SessionChecks

/-! Projection supplies each level's requests through the last lane.
The original readers determine frame boundaries, including the cap
or final word sharing the last lane's message. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Endpoint Rounds

namespace Phase
local notation "Peer" => Endpoint Party Message Bool

def prepend (ts : List Move) (ds : List Message) (next : Peer) : Peer :=
  request ts ds >>= fun ok => if ok then next else .done false

theorem prepend_request (ts us : List Move) (ds es : List Message)
    (h : ds.length = drawCount ts) :
    prepend ts ds (request us es) = request (ts ++ us) (ds ++ es) := by
  induction ts generalizing ds with
  | nil =>
    have e : ds = [] := List.length_eq_zero_iff.mp h
    subst ds
    rfl
  | cons t ts ih =>
    cases t with
    | send =>
      rw [drawCount_send] at h
      exact congrArg (fun p : Peer => Endpoint.recv prover fun _ => p) (ih ds h)
    | draw n =>
      rw [drawCount_draw] at h
      cases ds with
      | nil => simp at h
      | cons d ds => exact congrArg (Endpoint.send prover d) (ih ds (Nat.succ.inj h))

end Phase

namespace Lanes
variable {E : Type} [Zero E] [Add E] [Mul E] [Extension E] [OfNat E 1]
  (coin : Codec E) (bits : Nat)
local notation "Peer" => Endpoint Party Message Bool
local notation "num" => Format.number coin bits

/-- No table values are required for communication planning. Even a
zero-size front issues exactly the requests proved by rounds_request. -/
def levelRequest (split : Bool) (rs : List (Wide E)) (ts : List Move)
    (ds : List Message) (next : Peer) : Peer :=
  let f : Front E := ⟨0,fun _ => 0,fun _ => 0⟩
  let log := (f.roundsM split rs recordReceive recordSend).run []
  receiveRuns Linear.prover prover (num).wide.write (Phase.prepend ts ds next) log.2 false

private theorem level_eq (split : Bool) (m l : Nat) (rs : List (Wide E)) (ts us : List Move)
    (ds es : List Message) (len : rs.length = lanesAt m l) (fit : ds.length = drawCount ts) :
    levelRequest coin bits split rs ts ds (Phase.request us es) =
      Phase.request ((laneTurns m l bits ++ .send :: ts) ++ us)
        ((rs.map (num).wide.write ++ ds) ++ es) := by
  unfold levelRequest
  rw [Phase.prepend_request _ _ _ _ fit,rounds_request _ _ _ _ len (lanesAt_pos m l),
    List.append_assoc,List.append_assoc]
  simp only [lanesPhase,Phase.rounds,Phase.turns_append,Phase.turns_each]
  rfl

def foldRequest (m : Nat) (x : Nat × FoldCoins E) (next : Peer) : Peer :=
  let ts := (foldPhase coin bits .nothing 0 m x.1).turns
  let n := (lanesPhase coin bits (lanesAt m x.1)).turns.length
  levelRequest coin bits true x.2.rounds (ts.drop (n+1))
    (tailDraws coin bits x.2.samples x.2.query) next

private theorem folds_eq (m : Nat) (ls : List Nat) (fs : List (FoldCoins E))
    (us : List Move) (es : List Message) (len : fs.length = ls.length)
    (fit : ∀ x ∈ ls.zip fs, FoldFits m x.1 x.2) :
    (ls.zip fs).foldr (foldRequest coin bits m) (Phase.request us es) =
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
      rw [List.zip_cons_cons] at fit ⊢
      have h : FoldFits m l f := fit (l,f) (by simp)
      rw [List.foldr_cons,ih fs (Nat.succ.inj len) (fun x hx => fit x (by simp [hx]))]
      have drop : (foldPhase coin bits .nothing 0 m l).turns.drop
          ((lanesPhase coin bits (lanesAt m l)).turns.length+1) = (foldTurns m l bits).tail := by
        rw [foldPhase,Phase.turns_via,Phase.turns_append,← List.drop_drop,List.drop_left]
        rfl
      have count : (tailDraws coin bits f.samples f.query).length = drawCount (foldTurns m l bits).tail := by
        rw [tailDraws,List.length_append,length_flatMap_const _ _ 2 (by intros; rfl),h.2.1]
        rfl
      dsimp only [foldRequest]
      rw [drop,level_eq _ _ _ _ _ _ _ _ _ _ h.1 count,List.flatMap_cons,List.flatMap_cons,
        List.append_assoc,List.append_assoc]
      simp only [foldDraws,List.append_assoc]
      rfl

def openingRequest (m : Nat) (c : OpeningCoins E) : Peer :=
  let last := levelsAt m - 1
  let ts := (lastPhase coin bits m).turns
  let n := (lanesPhase coin bits (lanesAt m last)).turns.length
  let finish := levelRequest coin bits false c.rounds (ts.drop (n+1))
    (queryDraws coin bits c.query) (.done true)
  let levels := ((List.range last).zip c.folds).foldr (foldRequest coin bits m) finish
  Phase.prepend (lanesBefore m bits 0) (headDraws coin bits c 0) levels

theorem openingRequest_eq (S : Constraints) (c : OpeningCoins E) (fit : c.Fit S) :
    openingRequest coin bits S.m c =
      Phase.request (openingTurns S.m bits) (openingDraws coin bits S.m c) := by
  obtain ⟨_,⟨nf,fs⟩,len,_⟩ := (OpeningCoins.fit_iff S c).mp fit
  let l := levelsAt S.m - 1
  have drop : (lastPhase coin bits S.m).turns.drop
      ((lanesPhase coin bits (lanesAt S.m l)).turns.length+1) = (lastTurns S.m bits).tail := by
    rw [lastPhase,Phase.turns_append,← List.drop_drop,List.drop_left]
    rfl
  have last := level_eq coin bits false S.m l c.rounds (lastTurns S.m bits).tail []
    (queryDraws coin bits c.query) [] len rfl
  rw [List.append_nil,List.append_nil] at last
  unfold openingRequest
  dsimp only
  rw [drop,show (Endpoint.done true : Peer) = Phase.request [] [] from rfl,last]
  change Phase.prepend _ _ (((List.range l).zip c.folds).foldr _
    (Phase.request (laneTurns S.m l bits ++ lastTurns S.m bits) _)) = _
  rw [folds_eq _ _ _ _ _ _ _ (by simpa [l] using nf)
    ((forall_zip_range (fun i f => FoldFits S.m i f) c.folds l nf).mpr fs)]
  rw [openingTurns_eq,openingDraws_eq coin bits S c fit]
  rw [Phase.prepend_request _ _ _ _ (length_headDraws coin bits S 0 (Nat.zero_le _) c fit)]
  rfl

end Lanes

namespace Deployed
open _root_.Flock (F128)

def projectedOpening (S : Constraints) (limit : Nat) (c : OpeningCoins F128) :=
  (Lanes.openingRequest numberCodec 128 S.m c).readFrames (fun _ reader => reader)
    ((openingChecks S.m).tests.map (Phase.receiveChecked limit))

theorem projectedOpening_eq (S : Constraints) (limit : Nat) (c : OpeningCoins F128) (fit : c.Fit S) :
    projectedOpening S limit c = (openingChecks S.m).endpoint limit c := by
  rw [projectedOpening,Lanes.openingRequest_eq _ _ _ _ fit]
  rfl

end Deployed
end Constructions.FlockTyped
