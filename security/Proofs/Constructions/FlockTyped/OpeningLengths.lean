module

public import Proofs.Constructions.FlockTyped.OpeningCausal
public import Proofs.Constructions.FlockTyped.Counts.Draws

/-! Which sizes of the plain opening depend on the witness? -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

variable {E Digest : Type}
section arithmetic
variable [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [Inhabited Digest]
  (ω : Nat → E) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (low : E → Nat)
  (saltBits : Nat) (pack : Word → E) (unpack : E → Word)

omit [Inv E] in
private theorem Front.rounds_size_eq (split : Bool) (rs : List (Wide E)) (f g : Front E)
    (h : f.size = g.size) : (f.rounds split rs).1.size = (g.rounds split rs).1.size := by
  induction rs generalizing f g with
  | nil => exact h
  | cons r rs ih =>
    rw [Front.rounds_cons,Front.rounds_cons]
    apply ih
    split <;> simp [Front.split,Front.halve,h]

private theorem commitRows_length (lv : Level) (row : Nat → List Word) (ss : List (List Bool)) :
    (commitRows node leaf lv row ss).2.length = 2 ^ (lv.d - (lv.d - lv.cap)) := by
  unfold commitRows Common.Merkle.Tree.cap Common.Merkle.publish
  exact Common.Merkle.cap_length node (Nat.sub_le _ _) (by simp)

private def foldSizes (r : Fold Digest E) := (r.rounds.length,r.cap.length)

private theorem foldLevel_sizes (sch : List Level) (l : Nat) (tape : List Bool) (cm : Committed Digest)
    (f : Front E) (c : FoldCoins E) :
    let x := foldLevel ω node leaf low saltBits unpack sch l tape cm f c
    let lv := sch.getD (l + 1) noLevel
    x.1.1.size = (f.rounds true c.rounds).1.size ∧
    foldSizes x.2.1 = (c.rounds.length,2 ^ (lv.d - (lv.d - lv.cap))) := by
  have keep (ss : List (List E × E)) (a : Front E × List (E × Said E)) :
      (ss.foldl (fun (g,ys) (z,β) =>
        let (more,y) := sample g.table z
        ((g.join more β).tabled, ys ++ [(y, Front.message { g with weight := more })])) a).1.size =
        a.1.size := by
    induction ss generalizing a with
    | nil => rfl
    | cons x xs ih => rw [List.foldl_cons,ih]; rfl
  simp only [foldLevel,foldSizes,Front.join,commitLevel,commitRows_length,Front.length_rounds]
  exact ⟨keep c.samples ((f.rounds true c.rounds).1,[]), trivial⟩

private theorem levels_sizes (sch : List Level) (t u : List Bool) (xs : List (Nat × FoldCoins E))
    (a b : Front E × Committed Digest × List (Fold Digest E) × Openings Digest)
    (size : a.1.size = b.1.size) (prev : a.2.2.1.map foldSizes = b.2.2.1.map foldSizes) :
    let x := xs.foldl (levelStep ω node leaf low saltBits unpack sch t) a
    let y := xs.foldl (levelStep ω node leaf low saltBits unpack sch u) b
    x.1.size = y.1.size ∧ x.2.2.1.map foldSizes = y.2.2.1.map foldSizes := by
  induction xs generalizing a b with
  | nil => exact ⟨size,prev⟩
  | cons p xs ih =>
    have ha := foldLevel_sizes ω node leaf low saltBits unpack sch p.1 t a.2.1 a.1 p.2
    have hb := foldLevel_sizes ω node leaf low saltBits unpack sch p.1 u b.2.1 b.1 p.2
    simp only [List.foldl_cons]
    apply ih
    · exact ha.1.trans ((Front.rounds_size_eq _ _ _ _ size).trans hb.1.symm)
    · simp only [levelStep,List.map_append,List.map_cons,List.map_nil,prev,ha.2,hb.2]

end arithmetic
section lengths
variable (coin : Codec E) (bits : Nat) (digest : Codec Digest) (db : Nat)
  (width : ∀ x, (coin.encode x).length = bits) (dw : ∀ x, (digest.encode x).length = db)

private theorem length_list {X : Type} (f : Format X) (k : Nat) (h : ∀ x, (f.write x).length = k)
    (xs : List X) : ((Format.list f).write xs).length = xs.length + (xs.length * k + 1) := by
  simp only [Format.list,List.length_append,List.length_replicate,List.length_cons,← List.flatMap_def,
    length_flatMap_const _ _ k h]

include width in
private theorem length_said (x : Said E) :
    ((Format.number coin bits).said.write x).length = 4 * bits := by
  simp only [Format.said,Format.pair,List.length_append,length_wide coin bits width]
  omega

include width dw in
private theorem fold_lengths (m l : Nat) (a b : Fold Digest E) (same : foldSizes a = foldSizes b) :
    let p := foldPhase coin bits digest db m l
    (p.messages a).map List.length = (p.messages b).map List.length := by
  obtain ⟨rs,cap⟩ := Prod.mk.inj same
  simp only [foldPhase,lanesPhase,Phase.rounds,closePhase,samplePhase,Phase.messages,
    List.map_append,List.map_flatten,List.map_ofFn,Function.comp_def,List.map_cons,List.map_nil,
    Format.fixedList,Format.fields_eq,Format.pair,List.length_append,
    length_list _ _ (length_said coin bits width),length_list _ db (show ∀ x,
      ((Format.fixed digest db).write x).length = db from dw),
    length_said coin bits width,length_number coin bits width,List.length_drop,rs,cap]

include width dw

private theorem folds_lengths (m : Nat) (ls : List Nat) (as bs : List (Fold Digest E))
    (same : as.map foldSizes = bs.map foldSizes) :
    let p := Phase.list ls (foldPhase coin bits digest db m)
    (p.messages as).map List.length = (p.messages bs).map List.length := by
  induction ls generalizing as bs with
  | nil => rfl
  | cons l ls ih =>
    cases as <;> cases bs <;> simp only [List.map_nil,List.map_cons,List.cons.injEq] at same
    · rfl
    · contradiction
    · contradiction
    · simp only [Phase.messages,List.zip_cons_cons,List.flatMap_cons,List.map_append]
      exact congrArg₂ List.append (fold_lengths coin bits digest db width dw m l _ _ same.1)
        (ih _ _ same.2)

private theorem response_lengths (m : Nat) (a b : OpeningResponse Digest E)
    (fs : a.folds.map foldSizes = b.folds.map foldSizes)
    (ls : a.last.length = b.last.length) (ws : a.word.length = b.word.length) :
    (openingMessages coin bits digest db m a).map List.length =
      (openingMessages coin bits digest db m b).map List.length := by
  have hh := folds_lengths coin bits digest db width dw m (List.range (levelsAt m - 1)) _ _ fs
  simp only [Phase.messages] at hh
  simp only [openingMessages,openingPhase,lastPhase,lanesPhase,Phase.rounds,Phase.messages,
    List.map_append,List.map_flatten,List.map_ofFn,Function.comp_def,List.map_cons,List.map_nil,
    Format.fields_eq,Format.pair,List.length_append,hh,
    length_list _ _ (length_said coin bits width),length_list _ _ (length_number coin bits width),
    length_said coin bits width,length_number coin bits width,List.length_drop,ls,ws]

variable [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [Inhabited Digest]
  (ω : Nat → E) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (low : E → Nat)
  (saltBits : Nat) (pack : Word → E) (unpack : E → Word)

/-- Even for challenge lists of unexpected lengths, the honest opening
sends the same number of bits in every frame across witnesses, salt
tapes and batched claims. This excludes the subsequent path answers. -/
theorem opening_frame_lengths (S : Constraints) (w v : Witness S) (a b : Batched E E S)
    (c : OpeningCoins E) :
    let frames := fun w b => openingMessages coin bits digest db S.m
      (opening ω node leaf low saltBits pack unpack S w b c).2
    (frames w a).map List.length = (frames v b).map List.length := by
  let sch := schedule S.m
  let start := fun (w : Witness S) (b : Batched E E S) =>
    ((firstFront S (packed pack w) b c).1,
      (commitLevel ω node leaf unpack (sch.getD 0 noLevel) (packed pack w)
        (saltsAt saltBits sch w.tape 0)).1, ([] : List (Fold Digest E)), ([] : Openings Digest))
  have h := levels_sizes ω node leaf low saltBits unpack sch w.tape v.tape
    ((List.range (sch.length - 1)).zip c.folds) (start w a) (start v b) rfl rfl
  dsimp only
  rw [opening_view,opening_view]
  apply response_lengths coin bits digest db width dw
  · exact h.2
  · rw [Front.length_rounds,Front.length_rounds]
  · rw [List.length_map,List.length_map,List.length_range,List.length_range]
    exact congrArg (2 * ·) (Front.rounds_size_eq false c.rounds _ _ h.1)

end lengths
section answers

private theorem Format.list_length_eq {X : Type} (f : Format X) {xs ys : List X}
    (h : (xs.map f.write).map List.length = (ys.map f.write).map List.length) :
    ((Format.list f).write xs).length = ((Format.list f).write ys).length := by
  have n := congrArg List.length h
  simp only [List.length_map] at n
  simp only [Format.list,List.length_append,List.length_replicate,List.length_cons,List.length_flatten,h,n]

private theorem column_length {X : Type} (f : Format X) (k : Nat) (h : ∀ x, (f.write x).length = k)
    (is : List Nat) (a b : Nat → List X) (e : ∀ i, (a i).length = (b i).length) :
    ((Format.list (Format.list f)).write (is.map a)).length =
      ((Format.list (Format.list f)).write (is.map b)).length := by
  apply Format.list_length_eq
  simp only [List.map_map,Function.comp_def,length_list f k h,e]

private def sameColumns (a b : Committed Digest) : Prop :=
  (∀ i, (a.rows.getD i []).length = (b.rows.getD i []).length) ∧
  (∀ i, (a.salts.getD i []).length = (b.salts.getD i []).length)

variable [Inhabited Digest] (digest : Codec Digest) (db : Nat) (dw : ∀ x, (digest.encode x).length = db)
local notation "answer" => Format.queried (Format.paths digest db)

include dw in
private theorem answer_length {a b : Committed Digest} (h : sameColumns a b)
    (lv : Level) (is : List Nat) :
    ((answer).write (answersAt a lv is)).length = ((answer).write (answersAt b lv is)).length := by
  have bit : ∀ x, (Format.bit.write x).length = 1 := fun _ => rfl
  have word : ∀ x, (Format.word.write x).length = 128 := length_writeVector _ _ bit 128
  have path := column_length (Format.fixed digest db) db dw is
    (Common.Merkle.siblings a.layers (lv.d - lv.cap)) (Common.Merkle.siblings b.layers (lv.d - lv.cap))
    (by intro i; simp only [Common.Merkle.siblings_length])
  have row := column_length Format.word 128 word is (fun i => a.rows.getD i []) (fun i => b.rows.getD i []) h.1
  have salt := column_length Format.bit 1 bit is (fun i => a.salts.getD i []) (fun i => b.salts.getD i []) h.2
  simp only [answersAt,Common.Merkle.Tree.batch,Common.Oracle.gather_eq,List.map_map,Function.comp_def,
    Format.queried,Format.map,Format.pair,List.length_append,Format.rows_eq,Format.salts_eq,Format.words_eq,
    Format.bits_eq,Format.paths_eq,Format.fixedList,Format.fields_eq]
  exact congrArg₂ Nat.add row (congrArg₂ Nat.add salt path)

variable [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E]
  (ω : Nat → E) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (low : E → Nat)
  (saltBits : Nat) (pack : Word → E) (unpack : E → Word)

omit [Extension E] in
private theorem commit_columns (sch : List Level) (l : Nat) (t u : List Bool) (eq : t.length = u.length)
    (g g' : Nat → E) :
    let lv := sch.getD l noLevel
    sameColumns (commitLevel ω node leaf unpack lv g (saltsAt saltBits sch t l)).1
      (commitLevel ω node leaf unpack lv g' (saltsAt saltBits sch u l)).1 := by
  constructor <;> intro i <;>
    simp only [commitLevel,commitRows,Common.Merkle.publish,saltsAt_eq,List.getD_eq_getElem?_getD,List.getElem?_map] <;>
    cases (List.range (2 ^ (sch[l]?.getD noLevel).d))[i]? <;> simp [codeRow,eq]

include dw

private theorem levels_answers (sch : List Level) (t u : List Bool) (eq : t.length = u.length)
    (xs : List (Nat × FoldCoins E))
    (a b : Front E × Committed Digest × List (Fold Digest E) × Openings Digest)
    (cm : sameColumns a.2.1 b.2.1)
    (prev : (a.2.2.2.map (answer).write).map List.length = (b.2.2.2.map (answer).write).map List.length) :
    let x := xs.foldl (levelStep ω node leaf low saltBits unpack sch t) a
    let y := xs.foldl (levelStep ω node leaf low saltBits unpack sch u) b
    sameColumns x.2.1 y.2.1 ∧
      (x.2.2.2.map (answer).write).map List.length = (y.2.2.2.map (answer).write).map List.length := by
  induction xs generalizing a b with
  | nil => exact ⟨cm,prev⟩
  | cons p xs ih =>
    simp only [List.foldl_cons]
    apply ih
    · exact commit_columns ω node leaf saltBits unpack sch (p.1 + 1) t u eq
        (a.1.rounds true p.2.rounds).1.table (b.1.rounds true p.2.rounds).1.table
    · simp only [levelStep,List.map_append,List.map_cons,List.map_nil,prev]
      exact congrArg (_ ++ ·) (congrArg (fun n => [n]) (answer_length digest db dw cm
        (sch.getD p.1 noLevel) (positions low (sch.getD p.1 noLevel) p.2.query.queries)))

/-- All rows, authentication paths and salt strings have matching sizes.
Equal tape lengths suffice even when both tapes run short. -/
theorem opening_answer_length (S : Constraints) (w v : Witness S) (a b : Batched E E S)
    (c : OpeningCoins E) (eq : w.tape.length = v.tape.length) :
    let frame := fun w b => (Format.queries digest db).write
      (opening ω node leaf low saltBits pack unpack S w b c).1
    (frame w a).length = (frame v b).length := by
  let sch := schedule S.m
  let start := fun (w : Witness S) (b : Batched E E S) =>
    let state := (prepareOpening ω node leaf saltBits pack unpack S w).1
    ((firstFront S state.1.fn b c).1,state.2,([] : List (Fold Digest E)),([] : Openings Digest))
  have h := levels_answers digest db dw ω node leaf low saltBits unpack sch w.tape v.tape eq
    ((List.range (sch.length - 1)).zip c.folds) (start w a) (start v b)
    (commit_columns ω node leaf saltBits unpack sch 0 _ _ eq
      (prepareOpening ω node leaf saltBits pack unpack S w).1.1.fn
      (prepareOpening ω node leaf saltBits pack unpack S v).1.1.fn) rfl
  rw [Format.queries_eq]
  apply Format.list_length_eq
  simp only [opening,openingLevels,lastLevel,List.map_append,List.map_cons,List.map_nil]
  exact congrArg₂ List.append h.2 (congrArg (fun n => [n]) (answer_length digest db dw h.1
    (sch.getD (sch.length - 1) noLevel) (positions low (sch.getD (sch.length - 1) noLevel) c.query.queries)))

end answers

section complete
open Verity.Security
variable (coin : Codec E) (bits : Nat) (digest : Codec Digest) (db : Nat)
  (width : ∀ x, (coin.encode x).length = bits) (dw : ∀ x, (digest.encode x).length = db)
include width

private theorem front_lengths (S : Constraints) (a b : RepetitionResponse Digest E E S) :
    (frontMessages coin bits S a.zerocheck a.lincheck a.ringSwitch).map List.length =
      (frontMessages coin bits S b.zerocheck b.lincheck b.ringSwitch).map List.length := by
  simp only [frontMessages,frontPhase,zerocheckPhase,lincheckPhase,ringSwitchPhase,
    Phase.rounds,Phase.messages,List.map_append,List.map_flatten,List.map_ofFn,
    Function.comp_def,List.map_cons,List.map_nil,Format.pair,List.length_append,
    length_number coin bits width,length_vector coin bits width]

variable [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [Inhabited Digest]
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)
  (ω : Nat → E) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
  (saltBits : Nat) (low : E → Nat)
include dw
local notation "rep" => repetition lagrange skip pinned packing ω node leaf saltBits low

private theorem repetition_lengths (S : Constraints) (w v : Witness S)
    (links : Fin (2 * S.regions.length) → Claim E E S) (c : RepetitionCoins E S)
    (eq : w.tape.length = v.tape.length) :
    let a := rep S w links c
    let b := rep S v links c
    let p := repetitionPhase coin bits digest db S
    (p.messages a.2).map List.length = (p.messages b.2).map List.length ∧
      ((Format.queries digest db).write a.1).length = ((Format.queries digest db).write b.1).length := by
  let batch := fun (x : Witness S) =>
    (honestFront lagrange skip pinned packing S x.table links c).1.1
  constructor
  · simp only [repetitionPhase,Phase.messages,List.map_append]
    exact congrArg₂ List.append (front_lengths coin bits width S (rep S w links c).2 (rep S v links c).2)
      (opening_frame_lengths coin bits digest db width dw ω node leaf low saltBits packing.pack packing.bit
        S w v (batch w) (batch v) c.opening)
  · exact opening_answer_length digest db dw ω node leaf low saltBits packing.pack packing.bit
      S w v (batch w) (batch v) c.opening eq

variable {Op : Nat → Type} {Blind : Type} {n : Nat} (D : CircuitDescription Op) (commit : Commitment Blind n)
  (constraints : DecidedStatement D commit → Constraints)
  (encode : (s : DecidedStatement D commit) → Opening D (Blind := Blind) → Table (constraints s))

/-- For fixed public data and challenges, every honest reply in the
plain session has a witness-independent size. This includes the cap,
both repetitions and both sets of paths. No acceptance, validity or
randomness assumption is needed. The tape length is public. -/
theorem session_frame_lengths (s : DecidedStatement D commit) (a b : Opening D (Blind := Blind))
    (t u : List Bool) (eq : t.length = u.length) (c : SessionCoins E (constraints s)) :
    let lengths := fun x tape => (sessionMessages coin bits digest db (constraints s)
      (session D commit constraints encode lagrange skip pinned packing ω node leaf saltBits low s x tape c)).map
        List.length
    lengths a t = lengths b u := by
  let w : Witness (constraints s) := ⟨encode s a,t⟩
  let v : Witness (constraints s) := ⟨encode s b,u⟩
  have one (r : Nat) (ch : RepetitionCoins E (constraints s)) :=
    repetition_lengths coin bits digest db width dw lagrange skip pinned packing ω node leaf saltBits low
      (constraints s) (w.repetition saltBits r) (v.repetition saltBits r) (link (constraints s) c.points) ch
      (by simp only [Witness.repetition,repetitionTape,w,v,List.length_append,List.length_take,List.length_drop,eq])
  have cap : (commitment ω node leaf saltBits packing.pack packing.bit _ w).length =
      (commitment ω node leaf saltBits packing.pack packing.bit _ v).length := by
    simp only [commitment,prepareOpening,commitLevel,commitRows_length]
  dsimp only
  rw [session_eq,session_eq]
  simp only [sessionMessages,sessionPhase,twicePhase,Phase.messages,List.map_append,List.map_cons,List.map_nil,
    Format.fixedList,Format.fields_eq,length_list (Format.fixed digest db) db dw]
  change _ = _
  rw [cap,(one 0 c.first).1,(one 1 c.second).1,(one 0 c.first).2,(one 1 c.second).2]

end complete
end Constructions.FlockTyped
