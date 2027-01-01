module

public import constructions.FlockTyped.OpeningAddress
public import Proofs.Constructions.FlockTyped.WirePath
public import Proofs.Constructions.FlockTyped.DeployedOpeningPaths
import Proofs.Constructions.FlockTyped.OpeningAsk
import Proofs.Flock.VBridge.Algebra.ToVStar

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Common Verity.Circuit Word64
open Shape (axis)
open scoped Program
open _root_.Flock (F128)
open FlockSoundness.Refine (slotsOf)

def querySlot (lv : Level) (j : Fin lv.queries) : Nat × Nat :=
  let slot := (slotsOf lv.strata)[j.val]'(by rw [slots_length]; exact j.isLt)
  (lv.d-slot.1,slot.2)

def queryAddress (lv : Level) (j : Fin lv.queries) :
    Program BoolGate (axis 128) (Limb.sum (axis (lv.cap + (lv.d-lv.cap)))) :=
  let addr := slotAddress 128 64 (lv.cap + (lv.d-lv.cap)) (querySlot lv j).1 (querySlot lv j).2
  .let addr (.id _) (.let (Frame.verdict _ true) (.id _)
    (.ret (.append (.right _ (.id _)) (.left _ (.right _ (.id _))))))

theorem queryAddress_eq (lv : Level) (j : Fin lv.queries) (xs : List F128)
    (hj : j.val < xs.length) :
    let i := (positions low lv xs).getD j.val 0
    (queryAddress lv j).run @BoolGate.eval id (packing.bit xs[j.val]) =
      Sum.elim (fun _ => decide (i >>> (lv.d-lv.cap) < 2^lv.cap))
        (Merkle.address id (lv.cap + (lv.d-lv.cap)) i) := by
  have hs : j.val < (slotsOf lv.strata).length := by rw [slots_length]; exact j.isLt
  let slot := (slotsOf lv.strata)[j.val]
  let i := (slot.2 <<< (lv.d-slot.1)) ||| low xs[j.val] % 2^(lv.d-slot.1)
  have atIndex : (positions low lv xs)[j.val]? = some i := by
    have hz : j.val < ((slotsOf lv.strata).zip xs).length := by simp; omega
    unfold positions
    erw [List.getElem?_map, List.getElem?_eq_getElem hz, List.getElem_zip]
    rfl
  have fit : i >>> (lv.d-lv.cap) < 2^lv.cap := by
    have h := positions_lt low lv xs i (List.mem_of_getElem? atIndex)
    rw [Nat.shiftRight_eq_div_pow, Nat.div_lt_iff_lt_mul (by positivity), ← pow_add]
    exact h.trans_le (Nat.pow_le_pow_right (by decide) (by omega))
  have bits (r : Fin 128) (hr : r.val < 64) :
      packing.bit xs[j.val] r = (low xs[j.val]).testBit r.val := by
    change xs[j.val].bit r.val = _
    rw [F128.bit, ite_eq_left hr]
    exact Flock.RecAlgebra.shift_bit _ hr
  have addr := slotAddress_eq (width := 128) (used := 64) (lv.cap + (lv.d-lv.cap))
    (lv.d-slot.1) slot.2 (low xs[j.val]) (packing.bit xs[j.val]) (by decide)
    xs[j.val].lo.toNat_lt bits
  simp only [List.getD_eq_getElem?_getD, atIndex, Option.getD_some, decide_eq_true fit,
    queryAddress, Program.run_let, Program.inputs_id, Program.run_ret, Program.inputs_pair,
    Program.inputs_left, Program.inputs_right, Sum.elim_inl, Sum.elim_inr]
  funext r
  cases r with
  | inl r =>
    have : r = 0 := Subsingleton.elim _ _
    subst r
    exact Frame.verdict_eq _ _ _
  | inr r =>
    apply (congrFun addr r).trans
    change i.testBit r.val = decide ((i >>> r.val) % 2 ≠ 0)
    rw [Nat.testBit_eq_decide_div_mod_eq, Nat.shiftRight_eq_div_pow]
    apply decide_eq_decide.mpr
    omega

variable {n a b e : Nat} {O P Q S : Shape}

def challengePath (lv : Level) (j : Fin lv.queries) (w : Nat)
    (p : Program BoolGate (Frame.buffer n) O) (q : Program BoolGate (Frame.buffer a) P)
    (u : Program BoolGate (Frame.buffer b) Q) (v : Program BoolGate (Frame.buffer e) S) :
    Code ((Frame.buffer n).sum ((axis 128).sum
      (((Frame.buffer a).sum (Frame.buffer b)).sum (Frame.buffer e)))) Limb :=
  let addr := Program.parallel (.ret (.id (Frame.buffer n))) ((queryAddress lv j).parallel
    (.ret (.id (((Frame.buffer a).sum (Frame.buffer b)).sum (Frame.buffer e)))))
  addr.expand @boolean ≫ readPath lv.cap lv.d w p q u v

theorem challengePath_eq (lv : Level) (j : Fin lv.queries) (w : Nat)
    (xs : List F128) (hj : j.val < xs.length)
    (p : Program BoolGate (Frame.buffer n) O) (q : Program BoolGate (Frame.buffer a) P)
    (u : Program BoolGate (Frame.buffer b) Q) (v : Program BoolGate (Frame.buffer e) S)
    (cap row salt path : Rounds.Message) (hc : cap.length ≤ n) (hr : row.length ≤ a)
    (hs : salt.length ≤ b) (hp : path.length ≤ e) :
    (Word64.run (challengePath lv j w p q u v) (Word64.bit ∘
      Sum.elim (Frame.delivered n cap) (Sum.elim (packing.bit xs[j.val]) (Sum.elim
        (Sum.elim (Frame.delivered a row) (Frame.delivered b salt)) (Frame.delivered e path))))
        0 != 0) =
    match (Format.fixedList digestCodec 512).read cap, Format.words.read row,
        Format.bits.read salt, (Format.fixedList digestCodec 512).read path with
    | some (roots,_), some (r,_), some (s,_), some (siblings,_) =>
      nativePath roots lv.cap lv.d w ((positions low lv xs).getD j.val 0) r s siblings
    | _, _, _, _ => false := by
  refine Eq.trans ?_ (readPath_eq lv.cap lv.d w ((positions low lv xs).getD j.val 0)
    p q u v cap row salt path hc hr hs hp)
  dsimp only [challengePath]
  rw [run_boolean_seq]
  simp -index only [Program.run_parallel, Program.run_ret, Program.inputs_id,
    queryAddress_eq lv j xs hj, queryBits]

end Constructions.FlockTyped.Deployed
