module

public import Proofs.Constructions.FlockTyped.OpeningFormat
public import Proofs.Constructions.FlockTyped.DeployedPacking
public import Proofs.Constructions.FlockTyped.FormatLaw

/-! Field and digest wires in the order consumed by the verifier. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

variable {α : Type} {w n : Nat}

/-- All bit patterns of this width are meaningful, in this wire order. -/
def Codec.OnWires (c : Codec α) (repr : α → Bits w) : Prop :=
  ∀ b : Bits w, (c.decode (List.ofFn b)).map repr = some b

theorem bits_write (b : Bits w) : (Format.vector .bit w).write b = List.ofFn b := by
  induction w with
  | zero => simp [Format.vector, Format.writeVector]
  | succ w ih =>
    simp only [Format.vector] at ih ⊢
    rw [Format.writeVector, ih, List.ofFn_succ]
    rfl

def Codec.ofBits (pack : Bits w → α) (repr : α → Bits w) : Codec α where
  encode x := List.ofFn (repr x)
  decode m := (Frame.readBits w m).map pack

theorem Codec.ofBits_eq (pack : Bits w → α) (repr : α → Bits w) :
    Codec.ofBits pack repr = ((Format.vector .bit w).map pack repr).codec := by
  have width := ((Format.suffix_bit.vector w).map pack repr)
  rw [Nat.mul_one] at width
  unfold Codec.ofBits Format.codec
  congr 1
  · funext x
    exact (bits_write (repr x)).symm
  · funext m
    rw [Frame.readBits_eq]
    split
    · rename_i len
      have read := reads_next_vector _ reads_bit w (Frame.padded w m) []
      rw [bits_write, Frame.padded_eq w m len.ge, List.take_of_length_le len.le,
        List.append_nil] at read
      change (Format.vector .bit w).read m = some (_, []) at read
      simp [Format.map, read]
    · rename_i len
      have eq := width.decode m
      have bad : Frame.skipFixed w m ≠ some [] := by
        unfold Frame.skipFixed
        split <;> simp [List.drop_eq_nil_iff]
        omega
      rw [decide_eq_false bad, Option.isSome_eq_false_iff, Option.isNone_iff_eq_none] at eq
      exact eq.symm

theorem mapped_bits (pack : Bits w → α) (repr : α → Bits w)
    (inv : ∀ b, repr (pack b) = b) :
    Codec.OnWires ((Format.vector .bit w).map pack repr).codec repr := by
  intro b
  rw [← Codec.ofBits_eq]
  have same : Frame.padded w (List.ofFn b) = b := by
    funext i
    simp [Frame.padded]
  simp [Codec.ofBits, Frame.readBits_eq, same, inv]

namespace Deployed

def digestBits (d : ByteDigest w) : Bits (8*w) :=
  fun i => Bits.ofBytes d.val (i.cast (by rw [d.property]))

def wireNumber := Codec.ofBits packing.pack packing.bit

def wireDigest : Codec (ByteDigest 64) :=
  Codec.ofBits (fun b => ⟨Bits.toBytes b, by rw [Bits.toBytes_size]⟩) digestBits

theorem wireNumber_eq : wireNumber = numberCodec :=
  Codec.ofBits_eq _ _

theorem wireDigest_eq : wireDigest = digestCodec := by
  rw [wireDigest, Codec.ofBits_eq]
  rfl

theorem number_wires : numberCodec.OnWires packing.bit :=
  mapped_bits packing.pack packing.bit (fun b => funext (packing_facts.bit_pack b))

theorem byte_wires (w : Nat) : (Format.bytes w).codec.OnWires digestBits := by
  unfold Format.bytes
  apply mapped_bits
  intro b
  funext i
  simp only [Bits.ofBytes, Fin.val_cast]
  simp only [ByteArray.getElem_eq_getElem_data, Bits.toBytes,
    Array.getElem_ofFn, UInt8.toBitVec_ofBitVec, BitVec.getLsbD_cast,
    BitVec.getLsbD_ofBoolListLE, List.getD, List.getElem?_ofFn,
    show i.val%8 < 8 by omega, ↓reduceDIte, Option.getD,
    show i.val/8*8+i.val%8 = i.val by omega]
  simp

theorem digest_wires : digestCodec.OnWires (digestBits (w := 64)) := byte_wires 64

end Deployed

namespace Codec.OnWires
variable {c : Codec α} {repr : α → Bits w}

theorem take (h : c.OnWires repr) (m : Message) (fit : w ≤ m.length) :
    (c.decode (m.take w)).map repr = some (Frame.padded w m) := by
  have e := h (Frame.padded w m)
  rw [Frame.padded_eq _ _ fit] at e
  exact e

/-- Projecting the field wires gives the typed value in the verifier's
representation. The same program passes the exact suffix to its consumer. -/
theorem field (h : c.OnWires repr) (m : Message) (fit : m.length ≤ n) :
    let out := (Frame.field n w).run @Circuit.BoolGate.eval id (Frame.delivered n m)
    ((Format.fixed c w).read m).map (fun (x,t) => (repr x, Frame.delivered n t)) =
      if out (.inl 0) then none else some (out ∘ Sum.inr ∘ Sum.inl, out ∘ Sum.inr ∘ Sum.inr) := by
  simp only [Frame.delivered, Frame.field_eq _ _ fit, Format.fixed_read, Sum.elim_inl,
    decide_eq_true_eq]
  by_cases hw : w ≤ m.length
  · rw [ite_eq_left hw, ite_eq_right (Nat.not_lt.mpr hw)]
    obtain ⟨x,hx,eq⟩ := Option.map_eq_some_iff.mp (h.take m hw)
    rw [hx, ← eq]
    rfl
  · rw [ite_eq_right hw, ite_eq_left (Nat.lt_of_not_ge hw)]
    rfl


theorem count (h : c.OnWires repr) (k : Nat) (m : Message) :
    (Format.readCount (Format.fixed c w) k m).map
      (fun (xs,t) => (xs.length, xs.flatMap (List.ofFn ∘ repr), t)) =
      if k*w ≤ m.length then some (k, m.take (k*w), m.drop (k*w)) else none := by
  induction k generalizing m with
  | zero => simp [Format.readCount]
  | succ k ih =>
    rw [Format.readCount, Format.fixed_read, Nat.succ_mul, Nat.add_comm (k*w) w]
    by_cases hw : w ≤ m.length
    · obtain ⟨x,hx,eq⟩ := Option.map_eq_some_iff.mp (h.take m hw)
      rw [ite_eq_left hw, hx]
      simp only [Option.map_some, Option.bind_some]
      have step := congrArg (Option.map (fun (k,b,t) => (k+1, m.take w ++ b,t))) (ih (m.drop w))
      refine Eq.trans ?_ (Eq.trans step ?_)
      · cases Format.readCount (Format.fixed c w) k (m.drop w) with
        | none => rfl
        | some pair =>
          simp only [Option.map_some, List.length_cons, List.flatMap_cons, Function.comp_apply,
            eq, Frame.padded_eq _ _ hw]
      · rw [List.length_drop, List.drop_drop, List.take_drop]
        have split := List.take_append_drop w (m.take (w + k*w))
        rw [List.take_take, Nat.min_eq_left (Nat.le_add_right w _)] at split
        split <;> split <;> first | omega | rfl | simp only [Option.map_some, split]
    · rw [ite_eq_right hw, ite_eq_right (by omega)]
      rfl

theorem block (h : c.OnWires repr) (m : Message) (fit : m.length ≤ n) :
    let p := Frame.withFields w (n := n) (.ret (.id _))
    let out := p.run @Circuit.BoolGate.eval id (Frame.delivered n m)
    (Frame.decodeFields n w (Frame.buffer n) out).map
      (fun (k,b,t) => (k,b,Frame.contents n t)) =
    ((Format.fixedList c w).read m).map
      (fun (xs,t) => (xs.length, xs.flatMap (List.ofFn ∘ repr), t)) := by
  simp only [Frame.delivered, Frame.withFields_read _ _ _ fit, Format.fixedList,
    Format.fields_eq, Format.list]
  cases hr : Frame.read m with
  | none => rfl
  | some pair =>
    obtain ⟨k,body⟩ := pair
    have size : body.length ≤ n := by
      rw [Frame.read_eq] at hr
      split at hr <;> simp at hr
      rw [← hr.2, List.length_drop]
      omega
    simp only [Option.bind_some, h.count, Circuit.Program.run_ret, Circuit.Program.inputs_id]
    split
    · simp only [Option.map_some, Frame.contents_input _ (by simp; omega : (body.drop (k*w)).length ≤ n)]
    · rfl


end Codec.OnWires

namespace Format
variable {f : Format α} {repr : α → Bits w}

private theorem element
    (h : ∀ (m : Message) (x : α) (t : Message), f.read m = some (x,t) →
      Frame.padded w m = repr x ∧ t = m.drop w)
    (k : Nat) (m : Message) (xs : List α)
    (t : Message) (ok : readCount f k m = some (xs,t))
    (i : Nat) (x : α) (atIndex : xs[i]? = some x) :
    Frame.padded w (m.drop (i*w)) = repr x := by
  induction k generalizing m xs i with
  | zero =>
    rw [readCount] at ok
    cases ok
    simp at atIndex
  | succ k ih =>
    rw [readCount] at ok
    obtain ⟨⟨y,u⟩,hy,rest⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨ey,rfl⟩ := h m y u hy
    obtain ⟨⟨ys,v⟩,hs,e⟩ := Option.map_eq_some_iff.mp rest
    cases e
    cases i with
    | zero =>
      simp at atIndex
      simp [← atIndex, ey]
    | succ i =>
      rw [Nat.succ_mul, Nat.add_comm (i*w) w, ← List.drop_drop]
      exact ih _ ys hs i atIndex

theorem item {O : Circuit.Shape}
    (h : ∀ (m : Message) (x : α) (t : Message), f.read m = some (x,t) →
      Frame.padded w m = repr x ∧ t = m.drop w)
    (p : Circuit.Program Circuit.BoolGate (Frame.buffer n) O)
    (m : Message) (fit : m.length ≤ n) (xs : List α)
    (t : Message) (ok : f.list.read m = some (xs,t))
    (i : Nat) (x : α) (atIndex : xs[i]? = some x) :
    let reader := Frame.withFields w p
    Circuit.Program.feed (Frame.item n w i O)
      (reader.run @Circuit.BoolGate.eval id (Frame.delivered n m)) = repr x := by
  dsimp only
  rw [Frame.item_eq _ w i m fit]
  simp only [list, Frame.read_eq] at ok
  split at ok
  · exact element h (Frame.ones m) _ xs t ok i x atIndex
  · contradiction

theorem word_read (m : Message) (x : Word) (t : Message) (ok : word.read m = some (x,t)) :
    Frame.padded 128 m = x ∧ t = m.drop 128 := by
  have hs := suffix_word m
  rw [ok, Frame.skipFixed] at hs
  split at hs
  · rename_i fit
    have r := reads_word (Frame.padded 128 m) (m.drop 128)
    change word.read (word.write _ ++ _) = _ at r
    rw [word, bits_write, Frame.padded_eq _ _ fit, List.take_append_drop] at r
    rw [← word, ok] at r
    cases r
    exact ⟨rfl,rfl⟩
  · contradiction

end Format

namespace Codec.OnWires
variable {c : Codec α} {repr : α → Bits w}
theorem item {O : Circuit.Shape} (h : c.OnWires repr)
    (p : Circuit.Program Circuit.BoolGate (Frame.buffer n) O)
    (m : Message) (fit : m.length ≤ n) (xs : List α)
    (t : Message) (ok : (Format.fixedList c w).read m = some (xs,t))
    (i : Nat) (x : α) (atIndex : xs[i]? = some x) :
    let reader := Frame.withFields w p
    Circuit.Program.feed (Frame.item n w i O)
      (reader.run @Circuit.BoolGate.eval id (Frame.delivered n m)) = repr x := by
  rw [Format.fixedList, Format.fields_eq] at ok
  refine Format.item ?_ p m fit xs t ok i x atIndex
  intro b y u read
  rw [Format.fixed_read] at read
  split at read
  · rename_i hw
    obtain ⟨z,hz,e⟩ := Option.map_eq_some_iff.mp read
    cases e
    have bits := h.take b hw
    rw [hz, Option.map_some] at bits
    exact ⟨(Option.some.inj bits).symm,rfl⟩
  · contradiction

end Codec.OnWires

open Verity.Circuit

def Frame.fieldCount (n : Nat) (O : Shape) (out : (Frame.fieldsOutput n O).Pos → Bool) : Option Nat :=
  if out (.inr (.inl 0)) then none
  else some (Frame.unpack (Frame.buffer n) (n.log2+1) (out ∘ Sum.inl)).1

def Frame.listSize (n : Nat) (x : (Frame.buffer n).Pos → Bool) : Option Nat :=
  let p := Frame.withLength (n := n) (O := Frame.buffer n) (.ret (.id _))
  (Frame.decode n (Frame.buffer n) (p.run @BoolGate.eval id x)).map Prod.fst

namespace Format
variable {f : Format α}

private theorem count_length (c : Nat) (m : Message) (xs : List α) (t : Message)
    (h : readCount f c m = some (xs,t)) : xs.length = c := by
  induction c generalizing m xs with
  | zero =>
    rw [readCount] at h
    cases h
    rfl
  | succ c ih =>
    rw [readCount] at h
    obtain ⟨⟨x,u⟩,_,rest⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨⟨ys,v⟩,hs,e⟩ := Option.map_eq_some_iff.mp rest
    cases e
    exact congrArg Nat.succ (ih u ys hs)

theorem listSize_eq (m : Message) (fit : m.length ≤ n) (xs : List α) (t : Message)
    (ok : f.list.read m = some (xs,t)) :
    Frame.listSize n (Frame.delivered n m) = some xs.length ∧ xs.length ≤ n := by
  dsimp only [Frame.listSize, Frame.delivered]
  rw [Frame.withLength_read _ _ fit]
  simp only [Format.list, Frame.read_eq] at ok
  rw [Frame.read_eq]
  split
  · rename_i valid
    simp only [valid, ↓reduceIte, Option.bind_some] at ok
    have len : xs.length = Frame.ones m := count_length _ _ _ _ ok
    rw [len]
    exact ⟨rfl,by omega⟩
  · simp_all

theorem Suffix.fieldCount {O : Shape} (h : Suffix f.read (Frame.skipFixed w))
    (p : Program BoolGate (Frame.buffer n) O) (m : Message) (fit : m.length ≤ n) :
    let out := (Frame.withFields w p).run @BoolGate.eval id (Frame.delivered n m)
    Frame.fieldCount n O out = (f.list.read m).map (fun (xs,_) => xs.length) := by
  have count (out : (Frame.fieldsOutput n O).Pos → Bool) :
      Frame.fieldCount n O out = (Frame.decodeFields n w O out).map Prod.fst := by
    simp only [Frame.fieldCount, Frame.decodeFields]
    split <;> rfl
  have valid := h.block m
  simp only [Frame.delivered, count, Frame.withFields_read _ _ _ fit]
  simp only [Format.list, Frame.skipBlock] at valid ⊢
  cases hr : Frame.read m with
  | none => rfl
  | some pair =>
    obtain ⟨c,b⟩ := pair
    simp only [hr, Option.bind_some] at valid ⊢
    cases hs : readCount f c b with
    | none =>
      rw [hs] at valid
      split at valid <;> first | contradiction | (split <;> first | contradiction | rfl)
    | some y =>
      obtain ⟨xs,t⟩ := y
      rw [hs] at valid
      split at valid
      · rename_i fit'
        rw [ite_eq_left fit']
        exact congrArg some (count_length c b xs t hs).symm
      · contradiction
variable {r : Message → Option Message}

private theorem Suffix.atIndex (h : Suffix f.read r) (k : Nat) (m : Message)
    (xs : List α) (t : Message) (ok : readCount f k m = some (xs,t))
    (i : Nat) (x : α) (atIndex : xs[i]? = some x) :
    ∃ u v, Frame.times r i (some m) = some u ∧ f.read u = some (x,v) := by
  induction k generalizing m xs i with
  | zero =>
    rw [readCount] at ok
    cases ok
    simp at atIndex
  | succ k ih =>
    rw [readCount] at ok
    obtain ⟨⟨y,u⟩,hy,rest⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨⟨ys,v⟩,hs,e⟩ := Option.map_eq_some_iff.mp rest
    cases e
    cases i with
    | zero =>
      simp at atIndex
      exact ⟨m,u,rfl,atIndex ▸ hy⟩
    | succ i =>
      rw [Frame.times, Option.bind_some, ← h m, hy, Option.map_some]
      exact ih u ys hs i atIndex

/-- The circuit stops just before the selected entry. The suffix still
fits the original buffer, even if the next format has a different width. -/
theorem Suffix.seek (h : Suffix f.read r)
    {p : Program BoolGate (Frame.buffer n) (Frame.cursor n)} (hp : Frame.Advances p r)
    (m : Message) (fit : m.length ≤ n) (xs : List α) (t : Message)
    (ok : f.list.read m = some (xs,t)) (i : Nat) (hi : i ≤ n)
    (x : α) (atIndex : xs[i]? = some x) :
    ∃ u v, u.length ≤ n ∧ f.read u = some (x,v) ∧
      Frame.remaining ((Frame.seek i hi p).run @BoolGate.eval id (Frame.delivered n m)) =
        some (Frame.delivered n u) := by
  obtain ⟨eq, size⟩ := hp.seek i hi m fit
  simp only [Format.list, Frame.read_eq] at ok
  split at ok
  · rename_i valid
    simp only [Option.bind_some] at ok
    have bound : i < Frame.ones m := by
      have length : xs.length = Frame.ones m := count_length _ _ _ _ ok
      rw [← length]
      exact (List.getElem?_eq_some_iff.mp atIndex).choose
    obtain ⟨u,v,hu,hv⟩ := h.atIndex _ _ xs t ok i x atIndex
    simp only [Frame.read_eq, valid, ↓reduceIte, Option.map_some, Nat.min_eq_left bound.le, hu] at eq size
    exact ⟨u,v,size u rfl,hv,eq⟩
  · contradiction

end Format

end Constructions.FlockTyped
