module
import Mathlib.Data.List.Forall2
public import Proofs.Constructions.FlockTyped.OpeningSchedule
public import security.Proofs.Transmission
public import constructions.FlockTyped.Request
public import Proofs.Constructions.FlockTyped.FormatLaw

/-! The public request ignores replies, even for ill-sized challenges.
Across well-sized challenges, the field width fixes the transfer layout.
Neither fact assumes honest replies or correct decoding. -/
public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Endpoint Rounds
section
variable {E : Type}

/-- Public challenge lengths at level l. -/
@[expose] def FoldFits (m l : Nat) (fc : FoldCoins E) : Prop :=
  fc.rounds.length = lanesAt m l ∧ fc.samples.length = 2 ∧
    (∀ zb ∈ fc.samples, zb.1.length = (levelAt m (l + 1)).cols + 4) ∧
    fc.query.queries.length = (levelAt m l).queries ∧
    fc.query.alpha.length = Nat.log2 ((levelAt m l).queries - 1) + 1

/-- The opening challenges have the prescribed lengths at every level. -/
theorem OpeningCoins.fit_iff (S : Constraints) (c : OpeningCoins E) : c.Fit S ↔
    c.point.length = S.m - 7 ∧ (c.folds.length = levelsAt S.m - 1 ∧
      ∀ l (h : l < c.folds.length), FoldFits S.m l c.folds[l]) ∧ c.rounds.length = lanesAt S.m (levelsAt S.m - 1) ∧
      c.query.queries.length = (levelAt S.m (levelsAt S.m - 1)).queries ∧
      c.query.alpha.length = Nat.log2 ((levelAt S.m (levelsAt S.m - 1)).queries - 1) + 1 := by
  have R3 := levelsAt_ge S.m
  simp only [OpeningCoins.Fit, OpeningCoins.FitAt, length_schedule,
    schedule_getD S.m _ (show levelsAt S.m - 1 < _ by omega), lanesAt_last, FoldFits, List.get_eq_getElem, and_assoc]
  refine and_congr_right fun _ => and_congr_right fun n => and_congr_left fun _ => forall₂_congr fun l h => ?_
  rw [schedule_getD S.m l (by omega), schedule_getD S.m (l + 1) (by omega)]
  rfl

variable [OfNat E 0]

theorem zeroOpeningCoins_fit (S : Constraints) : (zeroOpeningCoins (E := E) S.m).Fit S := by
  refine (OpeningCoins.fit_iff S _).mpr ⟨by simp [zeroOpeningCoins], ⟨by simp [zeroOpeningCoins], fun i h => ?_⟩,
    by simp [zeroOpeningCoins, lanesAt_last], by simp [zeroOpeningCoins], by simp [zeroOpeningCoins]⟩
  simp only [zeroOpeningCoins, List.length_map, List.length_range] at h
  simp [zeroOpeningCoins, FoldFits]

theorem zeroCoins_fit (S : Constraints) : (zeroCoins (E := E) S).Fit :=
  ⟨zeroOpeningCoins_fit S, zeroOpeningCoins_fit S⟩

end

namespace Network
variable {E : Type} (coin : Codec E) (bits : Nat)
local notation "Peer" => Endpoint Party Message Bool

private theorem level_fixed (rs : List (Wide E)) {next : Peer}
    (h : next.Nonadaptive) : (Lanes.levelRequest coin bits rs next).Nonadaptive := by
  induction rs with
  | nil => exact h
  | cons r rs ih =>
    rw [Lanes.levelRequest_cons]
    exact ⟨fun _ _ => rfl,fun _ => ih⟩

private theorem close_fixed (f : FoldCoins E) {next : Peer}
    (h : next.Nonadaptive) : (Lanes.closeRequest coin bits f next).Nonadaptive := by
  unfold Lanes.closeRequest
  refine List.foldrRecOn (motive := Nonadaptive) _ _ ?_ ?_
  · exact ⟨fun _ _ => rfl,fun _ => h⟩
  · exact fun _ rest _ _ => ⟨fun _ _ => rfl,fun _ => rest⟩

private theorem levels_fixed (c : OpeningCoins E) (fs : List (FoldCoins E)) :
    (Lanes.levelsRequest coin bits c fs).Nonadaptive := by
  unfold Lanes.levelsRequest
  refine List.foldrRecOn (motive := Nonadaptive) _ _ (level_fixed coin bits _ ?_) ?_
  · exact True.intro
  exact fun _ tail f _ => level_fixed coin bits _ (close_fixed coin bits f tail)

private theorem twice_fixed (S : Constraints) (pts : LinkPoints E S) {a b : Peer}
    (ha : a.Nonadaptive) (hb : b.Nonadaptive) : (twice coin bits S pts a b).Nonadaptive := by
  refine ⟨fun _ _ => rfl,fun _ => ?_⟩
  exact ha.bind fun _ => hb.bind fun _ =>
    ⟨fun _ _ => rfl,fun _ => ⟨fun _ _ => rfl,fun _ => True.intro⟩⟩

variable [Zero E] (S : Constraints)

private theorem front_fixed (ch : RepetitionCoins E S) : (frontRequest coin S ch).Nonadaptive := by
  unfold frontRequest
  exact nonadaptive_receiveRuns _ _ _ (by trivial) _ _

/-- The request fixes every transfer before the replies are known.
The receiver can still reject a malformed frame and stop early. -/
theorem request_nonadaptive (c : SessionCoins E S) :
    (request coin bits S c).Nonadaptive := by
  have rep (ch : RepetitionCoins E S) : (repetitionRequest coin bits S ch).Nonadaptive := by
    apply (front_fixed coin S ch).bind
    exact fun _ => ⟨fun _ _ => rfl,fun _ => ⟨fun _ _ => rfl,fun _ => levels_fixed coin bits _ _⟩⟩
  exact twice_fixed coin bits S _ (rep c.first) (rep c.second)

theorem maskedRepetition_nonadaptive (ch : MaskedCoins E S) :
    (maskedRepetitionRequest coin bits S ch).Nonadaptive := by
  refine ⟨fun _ _ => rfl,fun _ => ?_⟩
  apply (front_fixed coin S ch.plain).bind
  intro _
  apply Nonadaptive.bind
  · unfold Lanes.hiddenRequest
    refine ⟨fun _ _ => rfl,fun _ => ⟨fun _ _ => rfl,fun _ => level_fixed coin bits _ ?_⟩⟩
    exact ⟨fun _ _ => rfl,fun _ => close_fixed coin bits _ (levels_fixed coin bits _ _)⟩
  intro _
  unfold innerRequest
  exact List.foldrRecOn (motive := Nonadaptive) _ _ (by trivial) fun _ tail _ _ =>
    ⟨fun _ _ => rfl,fun _ => tail⟩

/-- The masked request is also independent of all replies, even
when a challenge list has the wrong length. -/
theorem maskedRequest_nonadaptive (c : MaskedSessionCoins E S) :
    (maskedRequest coin bits S c).Nonadaptive := by
  exact twice_fixed coin bits S _ (maskedRepetition_nonadaptive coin bits S c.first)
    (maskedRepetition_nonadaptive coin bits S c.second)

omit [Zero E] in
/-- The cap and both repetitions suffice for every challenge. The two
deferred openings are never needed, regardless of the received values. -/
theorem twice_challenges (points : LinkPoints E S) {p q : Peer} (hp : p.Nonadaptive) (hq : q.Nonadaptive)
    (ys : List Message) (len : ys.length = 1 + p.inputCount [] + q.inputCount []) (ans : Nat → Message) :
    (twice coin bits S points p q).sentStream ans =
      ((twice coin bits S points p q).repliesTo ys).flatMap Prod.snd := by
  cases ys with
  | nil => simp at len; omega
  | cons y ys =>
    rw [twice,sentStream,sentStream,repliesTo,repliesTo,List.flatMap_cons]
    apply congrArg (_ ++ ·)
    apply hp.sentStream_bind (n := q.inputCount []) _ ys (by simp only [List.length_cons] at len; omega)
    intro _ zs hz a
    apply hq.sentStream_bind (n := 0) _ zs (by rw [Nat.add_zero,hz])
    intro _ ws hw _
    rw [List.length_eq_zero_iff.mp hw]
    rfl

end Network

variable {E : Type} (coin : Codec E) (bits : Nat)
  (long : ∀ e, (coin.encode e).length = bits)
local notation "num" => Format.number coin bits
local notation "Peer" => Endpoint Party Message Bool
include long

private theorem same_count {xs ys : List E} (len : xs.length = ys.length) :
    (((num).count xs.length).write xs).length = (((num).count ys.length).write ys).length := by
  simp [Format.count,List.length_flatten,List.map_map,Function.comp_def,length_number coin bits long,List.map_const',len]

namespace Lanes
variable {p q : Peer}

private theorem level_layout {xs ys : List (Wide E)} (len : xs.length = ys.length)
    (rest : SameLayout p q) :
    SameLayout (levelRequest coin bits xs p) (levelRequest coin bits ys q) := by
  induction xs generalizing ys with
  | nil => cases ys with
    | nil => exact rest
    | cons => simp at len
  | cons x xs ih =>
    cases ys with
    | nil => simp at len
    | cons y ys =>
      rw [levelRequest_cons,levelRequest_cons]
      exact .send (by rw [length_wide coin bits long,length_wide coin bits long])
        (.recv fun _ => ih (Nat.succ.inj len))

private theorem query_layout {x y : QueryCoins E} (batch : Bool)
    (qs : x.queries.length = y.queries.length) (al : x.alpha.length = y.alpha.length)
    (rest : SameLayout p q) :
    SameLayout (queryRequest coin bits x batch p) (queryRequest coin bits y batch q) := by
  refine .send (same_count coin bits long qs) (.send (same_count coin bits long al) ?_)
  cases batch
  · exact .send ((long _).trans (long _).symm) rest
  · exact .recv fun _ => .send ((long _).trans (long _).symm) rest

private theorem sample_layout {x y : List E × E} (len : x.1.length = y.1.length)
    (rest : SameLayout p q) :
    SameLayout (sampleRequest coin bits x p) (sampleRequest coin bits y q) :=
  .send (same_count coin bits long len) (.recv fun _ => .send ((long _).trans (long _).symm) rest)

/-- Both modes use the same fold sequence. The masked request inserts
two wide fields and a reply between the first level and its close. -/
private theorem openings_layout {sch : List Level} {S : Constraints} {x y : OpeningCoins E}
    (hx : x.FitAt sch S) (hy : y.FitAt sch S) :
    SameLayout (openingRequest coin bits x) (openingRequest coin bits y) ∧
    ∀ a b, SameLayout (hiddenRequest coin bits ⟨x,a⟩) (hiddenRequest coin bits ⟨y,b⟩) := by
  obtain ⟨px,nx,fx,rx,qx,ax⟩ := hx
  obtain ⟨py,ny,fy,ry,qy,ay⟩ := hy
  let step := fun f g : FoldCoins E => f.rounds.length = g.rounds.length ∧
    ∀ {u v : Peer}, SameLayout u v → SameLayout (closeRequest coin bits f u) (closeRequest coin bits g v)
  have steps : List.Forall₂ step x.folds y.folds := by
    apply List.forall₂_of_length_eq_of_get (nx.trans ny.symm)
    intro i hi hj
    obtain ⟨r,n,pts,qs,al⟩ := fx i hi
    obtain ⟨r',n',pts',qs',al'⟩ := fy i hj
    refine ⟨r.trans r'.symm,fun {u v} rest => ?_⟩
    have samples := List.forall₂_of_length_eq_of_get
      (R := fun a b : List E × E => a.1.length = b.1.length) (n.trans n'.symm)
      (fun _ _ _ => (pts _ (List.get_mem ..)).trans (pts' _ (List.get_mem ..)).symm)
    unfold closeRequest
    generalize (x.folds.get ⟨i,hi⟩).samples = xs, (y.folds.get ⟨i,hj⟩).samples = ys at samples ⊢
    induction samples with
    | nil => exact query_layout coin bits long true (qs.trans qs'.symm) (al.trans al'.symm) rest
    | cons len _ ih => exact sample_layout coin bits long len ih
  have tail {fs gs} (h : List.Forall₂ step fs gs) :
      SameLayout (levelsRequest coin bits x fs) (levelsRequest coin bits y gs) := by
    induction h with
    | nil =>
      exact level_layout coin bits long (rx.trans ry.symm)
        (query_layout coin bits long false (qx.trans qy.symm) (ax.trans ay.symm) .done)
    | cons h _ ih => exact level_layout coin bits long h.1 (h.2 ih)
  constructor
  · exact sample_layout coin bits long (px.trans py.symm) (.recv fun _ => tail steps)
  intro a b
  refine sample_layout coin bits long (px.trans py.symm) (.recv fun _ => ?_)
  have pair {u v : Peer} (rest : SameLayout u v) :
      SameLayout (.send prover ((num).wide.write a.1) (.send prover ((num).wide.write a.2) (.recv prover fun _ => u)))
        (.send prover ((num).wide.write b.1) (.send prover ((num).wide.write b.2) (.recv prover fun _ => v))) :=
    .send (by rw [length_wide coin bits long,length_wide coin bits long])
      (.send (by rw [length_wide coin bits long,length_wide coin bits long]) (.recv fun _ => rest))
  generalize x.folds = fs, y.folds = gs at steps ⊢
  cases steps with
  | nil => exact pair (query_layout coin bits long true rfl rfl (tail .nil))
  | cons h hs => exact level_layout coin bits long h.1 (pair (h.2 (tail hs)))

end Lanes

namespace Network
variable [Zero E] (S : Constraints)

private theorem front_layout (a b : RepetitionCoins E S) :
    SameLayout (frontRequest coin S a) (frontRequest coin S b) := by
  unfold frontRequest
  apply SameLayout.of_sources _ _ long .done
  simp only [frontLog,zeroLog,Linear.transcript,Linear.conversation,Linear.exchange,switchLog,
    List.map_append,List.map_flatMap,List.map_map,List.map_ofFn,Function.comp_def,List.map_cons,List.map_nil]

omit [Zero E] in
private theorem twice_layout {p q r s : Peer} (x y : LinkPoints E S)
    (first : SameLayout p q) (second : SameLayout r s) :
    SameLayout (twice coin bits S x p r) (twice coin bits S y q s) := by
  refine .recv fun _ => .send ?_ (first.bind fun _ => second.bind fun _ =>
    .recv fun _ => .recv fun _ => .done)
  exact (length_writeVector _ _ (length_vector coin bits long _) 2 x).trans
    (length_writeVector _ _ (length_vector coin bits long _) 2 y).symm

theorem request_layout {a b : SessionCoins E S} (ha : a.Fit) (hb : b.Fit) :
    SameLayout (request coin bits S a) (request coin bits S b) := by
  have rep {x y : RepetitionCoins E S} (hx : x.opening.Fit S) (hy : y.opening.Fit S) :
      SameLayout (repetitionRequest coin bits S x) (repetitionRequest coin bits S y) :=
    (front_layout coin bits long S x y).bind fun _ => (Lanes.openings_layout coin bits long hx hy).1
  exact twice_layout coin bits long S _ _ (rep ha.1 hb.1) (rep ha.2 hb.2)

theorem maskedRequest_layout {a b : MaskedSessionCoins E S} (ha : a.Fit) (hb : b.Fit) :
    SameLayout (maskedRequest coin bits S a) (maskedRequest coin bits S b) := by
  have rep {x y : MaskedCoins E S} (hx : x.Fit) (hy : y.Fit) :
      SameLayout (maskedRepetitionRequest coin bits S x) (maskedRepetitionRequest coin bits S y) := by
    refine .recv fun _ => (front_layout coin bits long S x.plain y.plain).bind fun _ =>
      ((Lanes.openings_layout coin bits long hx.1 hy.1).2 x.pair y.pair).bind fun _ => ?_
    exact .recv fun _ => .send ((long _).trans (long _).symm) <|
      .recv fun _ => .send (same_count coin bits long (hx.2.1.trans hy.2.1.symm)) <|
      .recv fun _ => .send ((long _).trans (long _).symm) <|
      .recv fun _ => .send (same_count coin bits long (hx.2.2.trans hy.2.2.symm)) .done
  exact twice_layout coin bits long S _ _ (rep ha.1 hb.1) (rep ha.2 hb.2)

end Network
end Constructions.FlockTyped
