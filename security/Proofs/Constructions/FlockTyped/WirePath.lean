module

public import Proofs.Constructions.FlockTyped.HashInput

/-! Verify an opening directly from the four framed blocks. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Common Verity Verity.Circuit Word64

variable {n : Nat} {O : Shape}

/-- Both the cap and the sibling path use the same exact-width reader. -/
def checkedDigests (k : Nat) (out : (Frame.fieldsOutput n O).Pos → Bool) :
    Option (Fin k → Sha512.Digest.Pos → UInt64) :=
  if Frame.runCheck (Frame.checkFields n O k) out then
    some fun j => hashInput (n := n) (O := O) 8 j.val out
  else none

theorem checkedDigests_eq (k : Nat) (p : Program BoolGate (Frame.buffer n) O)
    (m : Rounds.Message) (fit : m.length ≤ n) :
    let out := (Frame.withFields 512 p).run @BoolGate.eval id (Frame.delivered n m)
    checkedDigests (n := n) (O := O) k out =
      ((Format.fixedList digestCodec 512).read m).bind (fun (xs,_) =>
        (decodeExact k xs).map (fun ds j => Hm96.big (ds j).val)) := by
  simp only [checkedDigests, Frame.runCheck_eq, Frame.checkFields_eq, decide_eq_true_eq]
  rw [Format.suffix_digest.fieldCount p m fit,
    ← Format.fields_eq _ _ (Format.width_fixed digestCodec 512)]
  cases hr : (Format.fixedList digestCodec 512).read m with
  | none => simp [Format.fixedList] at hr ⊢; simp [hr]
  | some pair =>
    obtain ⟨xs,t⟩ := pair
    cases hd : decodeExact k xs with
    | none =>
      have size := decodeExact_eq_none_iff.mp hd
      unfold Format.fixedList at hr
      simp [hr, hd, size]
    | some ds =>
      rw [decodeExact_eq_some_iff] at hd
      subst xs
      have e := hr
      unfold Format.fixedList at e
      simp [e]
      funext j
      exact hashInput_path p m fit _ t hr j.val (ds j) (by simp)

variable {a b e : Nat} {P Q S : Shape}

def checkedPath (c d w i : Nat)
    (roots : (Frame.fieldsOutput n O).Pos → Bool)
    (row : (Frame.fieldsOutput a P).Pos → Bool)
    (salt : (Frame.fieldsOutput b Q).Pos → Bool)
    (siblings : (Frame.fieldsOutput e S).Pos → Bool) : Bool :=
  match checkedRow (n := a) (O := P) (a := b) (P := Q) w row salt with
  | none => false
  | some input =>
    Merkle.checkInputs eval (· != 0) (fun bit => if bit then 1 else 0)
      (Merkle.checkProgram (Hm96.leaf Hm96.parameters (2*w))
        (Sha512.node Hm96.parameters.k Hm96.parameters.iv) (equal 8) c (d-c)) i
      (checkedDigests (n := n) (O := O) (Merkle.count 1 c) roots) input
      (checkedDigests (n := e) (O := S) (d-c) siblings)

/-- Each input is a prefix. The continuations consume the remaining fields. -/
theorem checkedPath_eq (c d w i : Nat)
    (p : Program BoolGate (Frame.buffer n) O) (q : Program BoolGate (Frame.buffer a) P)
    (u : Program BoolGate (Frame.buffer b) Q) (v : Program BoolGate (Frame.buffer e) S)
    (cap row salt path : Rounds.Message) (hc : cap.length ≤ n) (hr : row.length ≤ a)
    (hs : salt.length ≤ b) (hp : path.length ≤ e) :
    checkedPath (n := n) (O := O) (a := a) (P := P) (b := b) (Q := Q) (e := e) (S := S) c d w i
      ((Frame.withFields 512 p).run @BoolGate.eval id (Frame.delivered n cap))
      ((Frame.withFields 128 q).run @BoolGate.eval id (Frame.delivered a row))
      ((Frame.withFields 1 u).run @BoolGate.eval id (Frame.delivered b salt))
      ((Frame.withFields 512 v).run @BoolGate.eval id (Frame.delivered e path)) =
    match (Format.fixedList digestCodec 512).read cap, Format.words.read row,
        Format.bits.read salt, (Format.fixedList digestCodec 512).read path with
    | some (roots,_), some (r,_), some (s,_), some (siblings,_) =>
      nativePath roots c d w i r s siblings
    | _, _, _, _ => false := by
  unfold checkedPath
  rw [checkedRow_eq w q u row salt hr hs, checkedDigests_eq _ p cap hc,
    checkedDigests_eq _ v path hp, ← pathProgram_eq]
  cases Format.words.read row with
  | none => cases (Format.fixedList digestCodec 512).read cap <;> rfl
  | some pair =>
    obtain ⟨r,_⟩ := pair
    cases Format.bits.read salt with
    | none => cases (Format.fixedList digestCodec 512).read cap <;> rfl
    | some pair =>
      obtain ⟨s,_⟩ := pair
      by_cases widths : r.length = w ∧ s.length = 1536
      · simp [guard, widths]
        cases (Format.fixedList digestCodec 512).read cap with
        | none => simp [Merkle.checkInputs]
        | some roots =>
          cases (Format.fixedList digestCodec 512).read path with
          | none =>
            cases decodeExact (Merkle.count 1 c) roots.1 <;> simp [Merkle.checkInputs]
          | some siblings =>
            simp only [pathProgram, CheckPath.program, widths.1, widths.2, beq_self_eq_true,
              Bool.true_and, Merkle.checkList, Merkle.checkListWith]
            rfl
      · cases (Format.fixedList digestCodec 512).read cap <;>
          cases (Format.fixedList digestCodec 512).read path <;>
          simp [guard, widths, pathProgram, CheckPath.program, Bool.and_eq_true]

open scoped Program
open Shape (axis)

def digestInputs (n : Nat) (O : Shape) (k : Nat) :
    Code (Frame.fieldsOutput n O) (Merkle.Layer Sha512.Digest k) :=
  .ret (.ofFn (O := Shape.prod (axis k) (axis 512)) fun (i,j) => (Frame.item n 512 i.val O).get j) ≫ (Hm96.hashProgram 8).map k

theorem digestInputs_eq (k : Nat) (out : (Frame.fieldsOutput n O).Pos → Bool) :
    Word64.run (digestInputs n O k) (Word64.bit ∘ out) =
      fun (i,j) => hashInput (n := n) (O := O) 8 i.val out j := by
  funext ij
  obtain ⟨i,j⟩ := ij
  unfold digestInputs Word64.run hashInput hashInputProgram
  simp only [Program.run_seq, Program.run_ret, Program.feed]
  erw [Program.run_map (Hm96.hashProgram 8) k _ i j]
  simp only [Function.comp_apply, Wiring.get_ofFn]
  unfold Word64.run
  rw [Program.run_seq, Program.run_ret]
  rfl

abbrev Query (c k : Nat) (A B C D : Shape) :=
  A.sum ((Limb.sum (axis (c+k))).sum ((B.sum C).sum D))

def pathFields (n a b e : Nat) (O P Q S : Shape) (c k w : Nat) :
    Code (Query c k (Frame.fieldsOutput n O) (Frame.fieldsOutput a P)
      (Frame.fieldsOutput b Q) (Frame.fieldsOutput e S)) Limb :=
  let valid := Frame.both (Frame.checkFields n O (Merkle.count 1 c))
    (Frame.both (.ret (.left (axis (c+k)) (.id Limb))) (Frame.both
      (Frame.both (Frame.checkFields a P w) (Frame.checkFields b Q 1536))
      (Frame.checkFields e S k)))
  let inputs := (digestInputs n O (Merkle.count 1 c)).parallel
    (Program.parallel (.ret (.right Limb (.id (axis (c+k))))) (Program.parallel
      ((hashInputProgram a (2*w) 0 P).parallel (hashInputProgram b 24 0 Q))
      (digestInputs e S k)))
  guardBits valid (inputs ≫ Merkle.checkProgram (Hm96.leaf Hm96.parameters (2*w))
    (Sha512.node Hm96.parameters.k Hm96.parameters.iv) (equal 8) c k)

def queryBits {A B C D : Shape} (c k i : Nat) (roots : A.Pos → Bool) (row : B.Pos → Bool)
    (salt : C.Pos → Bool) (siblings : D.Pos → Bool) : (Query c k A B C D).Pos → Bool :=
  Sum.elim roots (Sum.elim (Sum.elim (fun _ => decide (i >>> k < 2^c))
    (Merkle.address id (c+k) i)) (Sum.elim (Sum.elim row salt) siblings))

theorem pathFields_eq (c d w i : Nat)
    (roots : (Frame.fieldsOutput n O).Pos → Bool) (row : (Frame.fieldsOutput a P).Pos → Bool)
    (salt : (Frame.fieldsOutput b Q).Pos → Bool) (siblings : (Frame.fieldsOutput e S).Pos → Bool) :
    (Word64.run (pathFields n a b e O P Q S c (d-c) w)
      (Word64.bit ∘ queryBits (A := Frame.fieldsOutput n O) (B := Frame.fieldsOutput a P)
        (C := Frame.fieldsOutput b Q) (D := Frame.fieldsOutput e S) c (d-c) i roots row salt siblings)
      0 != 0) =
    checkedPath (n := n) (O := O) (a := a) (P := P) (b := b) (Q := Q) (e := e) (S := S)
      c d w i roots row salt siblings := by
  dsimp only [pathFields]
  rw [guardBits_eq]
  unfold queryBits Word64.run
  simp only [Program.run_seq]
  simp -index only [Frame.both_eq, Sum.comp_elim]
  simp -index only [Program.run_parallel]
  simp only [Program.run_ret, Program.inputs_left, Program.inputs_right, Program.inputs_id]
  simp only [Sum.elim_inl, Sum.elim_inr, ← Word64.run.eq_def]
  simp -index only [digestInputs_eq]
  simp only [checkedPath, checkedRow, checkedDigests, Frame.runCheck_eq, Merkle.checkInputs]
  simp -index only [Frame.both_eq]
  by_cases h : ((Frame.checkFields a P w).run @BoolGate.eval id row 0 &&
      (Frame.checkFields b Q 1536).run @BoolGate.eval id salt 0) = true
  · by_cases cap : (Frame.checkFields n O (Merkle.count 1 c)).run @BoolGate.eval id roots 0 = true <;>
      by_cases path : (Frame.checkFields e S (d-c)).run @BoolGate.eval id siblings 0 = true <;>
      simp [h, cap, path]
    rfl
  · simp [h]

def readPath (c d w : Nat) (p : Program BoolGate (Frame.buffer n) O)
    (q : Program BoolGate (Frame.buffer a) P) (u : Program BoolGate (Frame.buffer b) Q)
    (v : Program BoolGate (Frame.buffer e) S) :
    Code (Query c (d-c) (Frame.buffer n) (Frame.buffer a) (Frame.buffer b) (Frame.buffer e)) Limb :=
  let parse := (Frame.withFields 512 p).parallel
    (Program.parallel (.ret (.id (Limb.sum (axis (c+(d-c)))))) (Program.parallel
      ((Frame.withFields 128 q).parallel (Frame.withFields 1 u)) (Frame.withFields 512 v)))
  parse.expand @boolean ≫ pathFields n a b e O P Q S c (d-c) w

theorem readPath_eq (c d w i : Nat)
    (p : Program BoolGate (Frame.buffer n) O) (q : Program BoolGate (Frame.buffer a) P)
    (u : Program BoolGate (Frame.buffer b) Q) (v : Program BoolGate (Frame.buffer e) S)
    (cap row salt path : Rounds.Message) (hc : cap.length ≤ n) (hr : row.length ≤ a)
    (hs : salt.length ≤ b) (hp : path.length ≤ e) :
    (Word64.run (readPath c d w p q u v) (Word64.bit ∘
      queryBits (A := Frame.buffer n) (B := Frame.buffer a) (C := Frame.buffer b)
        (D := Frame.buffer e) c (d-c) i (Frame.delivered n cap) (Frame.delivered a row)
          (Frame.delivered b salt) (Frame.delivered e path)) 0 != 0) =
    match (Format.fixedList digestCodec 512).read cap, Format.words.read row,
        Format.bits.read salt, (Format.fixedList digestCodec 512).read path with
    | some (roots,_), some (r,_), some (s,_), some (siblings,_) =>
      nativePath roots c d w i r s siblings
    | _, _, _, _ => false := by
  rw [← checkedPath_eq c d w i p q u v cap row salt path hc hr hs hp, ← pathFields_eq]
  dsimp only [readPath]
  unfold Word64.run
  simp only [Program.run_seq]
  have h := @expand_boolean
  unfold Word64.run at h
  rw [h]
  unfold queryBits
  simp -index only [Program.run_parallel,
    Program.run_ret, Program.inputs_id]


end Constructions.FlockTyped.Deployed
