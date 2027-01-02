module
public import security.Proofs.Protocols.Strategy
public import Proofs.Constructions.FlockTyped.SessionChecks
public import Proofs.Constructions.FlockTyped.HiddenSchedule
import Mathlib.Data.List.Forall2

/-! Count incoming frames on the actual verifier request. The reply
parser determines the target count independently of the field log. -/
public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Endpoint Rounds Network
open _root_.Flock (F128)

section
variable {E : Type} (coin : Codec E)
local notation "run" => receiveRuns Linear.prover prover coin.encode (Endpoint.done true)
local notation "fromP" => fun x : E => (Delivery.mk Linear.prover Linear.verifier x : Delivery Nat E)
local notation "fromV" => fun x : E => (Delivery.mk Linear.verifier Linear.prover x : Delivery Nat E)
variable {es : List (Delivery Nat E)} {n : Nat}

private theorem outgoing (xs : List E) (h : ReadsFrom prover (run es false) n true) :
    ReadsFrom prover (run (xs.map fromV ++ es) false) n true := by
  induction xs with
  | nil => exact h
  | cons _ _ ih => exact .send ih

private theorem exchange {xs ys : List E} (hx : xs ≠ []) (hy : ys ≠ [])
    (h : ReadsFrom prover (run es false) n true) :
    ReadsFrom prover (run (xs.map fromP ++ (ys.map fromV ++ es)) false) (n+1) true := by
  cases xs with
  | nil => contradiction
  | cons _ xs =>
    clear hx
    refine .recv fun _ => ?_
    change ReadsFrom prover (run (xs.map fromP ++ (ys.map fromV ++ es)) true) n true
    induction xs with
    | nil =>
      cases ys with
      | nil => contradiction
      | cons y ys => exact .send (outgoing coin ys h)
    | cons _ _ ih => exact ih

private theorem rounds_read {k : Nat} (r : Fin k → E) (q : Fin k → E × E)
    (h : ReadsFrom prover (run es false) n true) :
    ReadsFrom prover (run (Linear.conversation k r q ++ es) false) (n+k) true := by
  unfold Linear.conversation
  suffices ∀ is : List (Fin k), ReadsFrom prover
      (run ((is.flatMap fun i => Linear.exchange (q i) (r i)) ++ es) false) (n+is.length) true by
    simpa only [List.length_finRange] using this (List.finRange k)
  intro is
  induction is with
  | nil => exact h
  | cons i is ih =>
    rw [List.flatMap_cons,List.append_assoc,List.length_cons,Nat.add_succ]
    exact .recv fun _ => .send ih

private theorem switch_read (S : Constraints) (r : RingSwitchResponse E S) (ch : RingSwitchCoins E S) :
    ReadsFrom prover (run (switchLog S r ch) false) S.claims true := by
  unfold switchLog
  generalize h : List.finRange S.claims = is
  have len : (List.finRange S.claims).length = S.claims := List.length_finRange
  rw [h] at len
  conv => arg 3; rw [← len]
  clear len h
  induction is with
  | nil =>
    simpa only [List.flatMap_nil,List.nil_append,List.length_nil,List.append_nil] using
      outgoing coin (es := []) (List.ofFn ch.batch) .done
  | cons i is ih =>
    rw [List.flatMap_cons,List.append_assoc,List.append_assoc,List.length_cons]
    exact exchange coin (xs := List.ofFn (r.slices i)) (ys := List.ofFn (ch.points i))
      (by simp only [ne_eq,List.ofFn_eq_nil_iff]; decide)
      (by simp only [ne_eq,List.ofFn_eq_nil_iff]; decide) ih

end

/-- The front receives one frame for each maximal run of incoming fields.
The challenge before the first row can be empty. -/
theorem front_read (S : Constraints) (ch : RepetitionCoins F128 S) :
    ReadsFrom prover (frontRequest numberCodec S ch) (frontFrames S).tests.length true := by
  rw [front_tests,List.length_map]
  dsimp only [frontRequest,frontLog,zeroLog,Linear.transcript]
  simp only [List.append_assoc,List.cons_append,List.nil_append]
  rw [show (frontLengths S).length = ((S.claims + 1 + (S.kLog-6)) + 1 + (S.m-6)) + 1 by
    simp [frontLengths]; omega]
  refine outgoing numberCodec _ ?_
  refine exchange numberCodec (ys := [ch.zerocheck.z]) (by simp) (by simp) ?_
  refine rounds_read numberCodec _ _ (.recv fun _ => .send (.send ?_))
  refine rounds_read numberCodec _ _ ?_
  refine exchange numberCodec (xs := (List.finRange 64).map fun _ => 0) (ys := [ch.lincheck.last])
    (List.ne_nil_of_length_pos (by rw [List.length_map,List.length_finRange]; decide)) (by simp) ?_
  exact switch_read numberCodec S _ _

open Lanes

local notation "Peer" => Endpoint Party Message Bool
variable {p : Peer} {n : Nat}

private theorem level_read (rs : List (Wide F128)) (h : ReadsFrom prover p n true) :
    ReadsFrom prover (levelRequest numberCodec 128 rs p) (n + rs.length) true := by
  induction rs with
  | nil => exact h
  | cons r rs ih =>
    rw [levelRequest_cons,List.length_cons,Nat.add_succ]
    exact .send (.recv fun _ => ih)

private theorem close_read (f : FoldCoins F128) (h : ReadsFrom prover p n true) :
    ReadsFrom prover (closeRequest numberCodec 128 f p) (n + 1 + f.samples.length) true := by
  unfold closeRequest
  induction f.samples with
  | nil => exact .send (.send (.recv fun _ => .send h))
  | cons x xs ih =>
    rw [List.length_cons,Nat.add_succ]
    exact .send (.recv fun _ => .send ih)

private theorem fold_count (m i : Nat) :
    (foldFrames m i).tests.length = lanesAt m i + 3 := by
  dsimp +instances only [foldFrames,id,inferInstance,Format.Framed.map,Format.Framed.pair,
    Format.Framed.many,Format.Framed.one]
  have := lanesAt_pos m i
  simp
  omega

private theorem levels_count (m : Nat) (is : List Nat) :
    (levelFrames m is).tests.length = (is.flatMap fun i => (foldFrames m i).tests).length + 4 := by
  dsimp +instances only [levelFrames,id,inferInstance,Format.Framed.map,Format.Framed.pair,
    Format.Framed.many,Format.Framed.one,Format.Framed.indexed]
  simp [lanesAt_last]

private theorem levels_read {m : Nat} {c : OpeningCoins F128} (last : c.rounds.length = 4)
    {fs : List (FoldCoins F128)} {is : List Nat}
    (fit : List.Forall₂ (fun f i => f.rounds.length = lanesAt m i ∧ f.samples.length = 2) fs is) :
    ReadsFrom prover (levelsRequest numberCodec 128 c fs) (levelFrames m is).tests.length true := by
  rw [levels_count]
  induction fit with
  | nil =>
    rw [List.flatMap_nil,List.length_nil,← last]
    exact level_read _ (.send (.send (.send .done)))
  | @cons f i fs is h _ ih =>
    rw [List.flatMap_cons,List.length_append,fold_count]
    have step := level_read f.rounds (close_read f ih)
    rw [h.1,h.2] at step
    convert step using 1 <;> first | rfl | omega

private theorem opening_read {S : Constraints} {sch : List Level} {c : OpeningCoins F128}
    (fit : c.FitAt sch S) (len : sch.length = levelsAt S.m)
    (lanes : ∀ i, i < levelsAt S.m → (sch.getD i noLevel).lanes = lanesAt S.m i) :
    let n := (levelFrames S.m (List.range (levelsAt S.m - 1))).tests.length + 2
    ReadsFrom prover (openingRequest numberCodec 128 c) n true ∧
      ∀ pair, ReadsFrom prover (hiddenRequest numberCodec 128 ⟨c,pair⟩)
        (hiddenFrames S.m).tests.length true := by
  have matchLevels : List.Forall₂
      (fun f i => f.rounds.length = lanesAt S.m i ∧ f.samples.length = 2)
      c.folds (List.range (levelsAt S.m - 1)) := by
    apply List.forall₂_of_length_eq_of_get (by rw [fit.2.1,len,List.length_range])
    intro i hi hj
    have := fit.2.2.1 i hi
    rw [List.get_eq_getElem (l := List.range _),List.getElem_range]
    exact ⟨this.1.trans (lanes i (by simp only [List.length_range] at hj; omega)),this.2.1⟩
  constructor
  · exact .send (.recv fun _ => .send (.recv fun _ => levels_read fit.2.2.2.1 matchLevels))
  intro pair
  have pos := levelsAt_ge S.m
  rw [show List.range (levelsAt S.m - 1) = 0 :: List.range' 1 (levelsAt S.m - 2) by
    rw [List.range_eq_range',show levelsAt S.m - 1 = (levelsAt S.m - 2) + 1 by omega,
      List.range'_succ]] at matchLevels
  unfold hiddenRequest
  dsimp only
  generalize c.folds = fs at matchLevels ⊢
  cases matchLevels with
  | @cons f _ fs _ h tail =>
    have rest := close_read f (levels_read fit.2.2.2.1 tail)
    have count : (hiddenFrames S.m).tests.length =
        (levelFrames S.m (List.range' 1 (levelsAt S.m - 2))).tests.length +
          1 + f.samples.length + 1 + f.rounds.length + 2 := by
      dsimp +instances only [hiddenFrames,id,inferInstance,Format.Framed.map,Format.Framed.pair,
        Format.Framed.many,Format.Framed.one]
      have := lanesAt_pos S.m 0
      simp [h.1,h.2]
      omega
    rw [count]
    exact .send (.recv fun _ => .send (.recv fun _ => level_read _ (.send (.send (.recv fun _ => rest)))))

private theorem repetition_read (S : Constraints) (c : RepetitionCoins F128 S) (fit : c.opening.Fit S) :
    ReadsFrom prover (repetitionRequest numberCodec 128 S c) (plainRepFrames S).tests.length true := by
  have opening := (opening_read (sch := schedule S.m) fit (length_schedule _)
    (fun i hi => by rw [schedule_getD _ _ hi]; rfl)).1
  have front := front_read S c
  dsimp +instances only [plainRepFrames,id,inferInstance,Format.Framed.map,Format.Framed.pair,Format.Framed.one]
  rw [List.length_append,List.length_append,List.length_append,List.length_singleton,List.length_singleton,
    Nat.add_comm 1, Nat.add_comm 1,Nat.add_assoc _ 1 1]
  exact front.bind opening

theorem maskedRepetition_read (S : Constraints) (c : MaskedCoins F128 S) (fit : c.Fit) :
    ReadsFrom prover (maskedRepetitionRequest numberCodec 128 S c) (maskedRepFrames S).tests.length true := by
  have opening := (opening_read fit.1 (hiddenSchedule_length _)
    (fun i hi => (hiddenSchedule_shape _ i hi).2.1)).2 c.pair
  have front := front_read S c.plain
  have inner : ReadsFrom prover (innerRequest numberCodec 128 c.inner) 4 true :=
    .recv fun _ => .send (.recv fun _ => .send (.recv fun _ => .send (.recv fun _ => .send .done)))
  dsimp +instances only [maskedRepFrames,id,inferInstance,Format.Framed.map,Format.Framed.pair,Format.Framed.one]
  rw [List.length_append,List.length_singleton,Nat.add_comm 1,List.length_append,List.length_append]
  exact .recv fun _ => front.bind (opening.bind inner)

private theorem twice_read (S : Constraints) (points : LinkPoints F128 S)
    {q : Peer} (first : ReadsFrom prover p n true) (second : ReadsFrom prover q n true) :
    ReadsFrom prover (Network.twice numberCodec 128 S points p q) (n + (n + 2) + 1) true :=
  .recv fun _ => .send (first.bind (second.bind (.recv fun _ => .recv fun _ => .done)))

/-- One shared cap, two repetitions and both deferred openings. The
format gives the exact number of inputs, for arbitrary reply contents. -/
theorem session_read (S : Constraints) (c : SessionCoins F128 S) (fit : c.Fit) :
    ReadsFrom prover (sessionRequest S c) (plainFraming S).tests.length true := by
  dsimp +instances only [plainFraming,id,inferInstance,Format.Framed.map,Format.Framed.pair,Format.Framed.one]
  rw [List.length_append,List.length_singleton,Nat.add_comm 1,List.length_append,List.length_append]
  exact twice_read S c.points (repetition_read S _ fit.1) (repetition_read S _ fit.2)

theorem maskedSession_read (S : Constraints) (c : MaskedSessionCoins F128 S) (fit : c.Fit) :
    ReadsFrom prover (Network.maskedRequest numberCodec 128 S c) (maskedFraming S).tests.length true := by
  dsimp +instances only [maskedFraming,id,inferInstance,Format.Framed.map,Format.Framed.pair,Format.Framed.one]
  rw [List.length_append,List.length_singleton,Nat.add_comm 1,List.length_append,List.length_append]
  exact twice_read S c.points (maskedRepetition_read S _ fit.1) (maskedRepetition_read S _ fit.2)

end Constructions.FlockTyped.Deployed

namespace Constructions.FlockTyped
open Verity Endpoint Rounds Rounds.Execution
variable {A : Type}
local notation "Readers" => List (Endpoint Party Bool (Option Message))

/-- Run the actual peer on the delivered challenge bits, with the public
request and its readers. There is no future challenge tape. -/
@[expose] def Network.bitStrategy (v : Endpoint Party Message Bool) (fs : Readers) (p : Endpoint Party Bool A) :=
  let q := messagePeer verifier prover (fun _ f => f) v.fragment fs p
  Strategy.turns fun k ds => ((q.repliesTo (ds.flatten.map fun b => [b]))[k]?).map Prod.snd

namespace Deployed

@[expose] def bitStrategy {A : Type} (S : Constraints) (limit : Nat) (p : Endpoint Party Bool A) :=
  Network.bitStrategy (sessionRequest S (zeroCoins S))
    ((plainFraming S).tests.map (Frame.receiveChecked prover limit)) p

@[expose] def maskedBitStrategy {A : Type} (S : Constraints) (limit : Nat) (p : Endpoint Party Bool A) :=
  Network.bitStrategy (Network.maskedRequest numberCodec 128 S (zeroMaskedCoins S))
    ((maskedFraming S).tests.map (Frame.receiveChecked prover limit)) p

end Deployed
end Constructions.FlockTyped
