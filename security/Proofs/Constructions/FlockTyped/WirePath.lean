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

end Constructions.FlockTyped.Deployed
