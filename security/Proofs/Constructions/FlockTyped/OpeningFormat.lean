module

public import Proofs.Constructions.FlockTyped.MessageCodecs
public import constructions.FlockTyped.MaskedConversation

/-! Exact parsing decisions for the two deferred replies. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Format
open Verity Rounds

variable {X Y Z : Type}

def Suffix (read : Message → Option (X × Message)) (r : Message → Option Message) : Prop :=
  ∀ m, (read m).map Prod.snd = r m

variable {a : Message → Option (X × Message)} {b : Message → Option (Y × Message)}
  {r s : Message → Option Message} {f : Format X} {g : Format Y}

theorem Suffix.join (h : Suffix a r) (k : Suffix b s) (op : X → Y → Z) :
    Suffix (fun m => (a m).bind fun (x, u) => (b u).map fun (y, t) => (op x y, t))
      (fun m => (r m).bind s) := by
  intro m
  dsimp only
  rw [← h m]
  cases a m with
  | none => rfl
  | some pair =>
    obtain ⟨x,u⟩ := pair
    simp only [Option.map_some, Option.bind_some]
    rw [← k u]
    cases b u <;> rfl

theorem Suffix.pair (h : Suffix f.read r) (k : Suffix g.read s) :
    Suffix (f.pair g).read (fun m => (r m).bind s) := h.join k Prod.mk

theorem Suffix.map (h : Suffix f.read r) (to : X → Y) (back : Y → X) :
    Suffix (f.map to back).read r := by
  intro m
  rw [← h m]
  simp only [Format.map]
  cases f.read m <;> rfl

private theorem times_none (r : Message → Option Message) (j : Nat) :
    Frame.times r j none = none := by
  induction j with
  | zero => rfl
  | succ j ih => exact ih

theorem Suffix.count (h : Suffix f.read r) (c : Nat) :
    Suffix (readCount f c) (fun m => Frame.times r c (some m)) := by
  induction c with
  | zero => exact fun _ => rfl
  | succ c ih =>
    intro m
    dsimp only
    rw [readCount, Frame.times, Option.bind_some, ← h m]
    cases f.read m with
    | none => exact (times_none r c).symm
    | some pair =>
      obtain ⟨x,u⟩ := pair
      simp only [Option.map_some, Option.bind_some]
      have eq := ih u
      dsimp only at eq
      rw [← eq]
      cases readCount f c u <;> rfl

theorem Suffix.list (h : Suffix f.read r) : Suffix (Format.list f).read (Frame.skipList r) := by
  intro m
  simp only [Format.list, Frame.skipList, Frame.read_eq]
  split
  · exact h.count _ _
  · exact (times_none r _).symm

theorem chain_fixed (i j : Nat) (m : Message) :
    (Frame.skipFixed i m).bind (Frame.skipFixed j) = Frame.skipFixed (i+j) m := by
  unfold Frame.skipFixed
  split
  · simp only [Option.bind_some, List.length_drop, List.drop_drop]
    split <;> split <;> first | rfl | omega
  · rw [ite_eq_right (by omega)]
    rfl

theorem Suffix.fixedPair {w v : Nat} (a : Suffix f.read (Frame.skipFixed w))
    (b : Suffix g.read (Frame.skipFixed v)) :
    Suffix (f.pair g).read (Frame.skipFixed (w+v)) := by
  intro u
  rw [← chain_fixed]
  exact a.pair b u

theorem Suffix.block {w : Nat} (h : Suffix f.read (Frame.skipFixed w)) :
    Suffix (Format.list f).read (Frame.skipBlock w) := by
  have step (c : Nat) : Suffix (readCount f c) (Frame.skipFixed (c*w)) := by
    induction c with
    | zero => simp [Suffix, readCount, Frame.skipFixed]
    | succ c ih =>
      rw [Nat.succ_mul, Nat.add_comm (c*w) w]
      intro m
      rw [← chain_fixed]
      exact h.join ih List.cons m
  intro m
  simp only [Format.list, Frame.skipBlock]
  cases Frame.read m with
  | none => rfl
  | some pair => exact step pair.1 pair.2

theorem Suffix.vector {w : Nat} (h : Suffix f.read (Frame.skipFixed w)) (c : Nat) :
    Suffix (Format.vector f c).read (Frame.skipFixed (c*w)) := by
  induction c with
  | zero => simp [Suffix, Format.vector, readVector, Frame.skipFixed]
  | succ c ih =>
    rw [Nat.succ_mul, Nat.add_comm (c*w) w]
    intro m
    rw [← chain_fixed]
    exact h.join ih prepend m

theorem Suffix.decode (h : Suffix f.read r) (m : Message) :
    (f.codec.decode m).isSome = decide (r m = some []) := by
  rw [← h m]
  simp only [codec]
  cases f.read m with
  | none => rfl
  | some pair =>
    obtain ⟨_, t⟩ := pair
    cases t <;> simp

theorem Suffix.fixed {w : Nat} (h : Suffix f.read (Frame.skipFixed w)) :
    Suffix (Format.fixed f.codec w).read (Frame.skipFixed w) := by
  intro m
  rw [fixed_read]
  unfold Frame.skipFixed
  split
  · rename_i fit
    have ok := h.decode (m.take w)
    simp [Frame.skipFixed, List.length_take, Nat.min_eq_left fit] at ok
    obtain ⟨x,hx⟩ := Option.isSome_iff_exists.mp ok
    rw [hx]
    rfl
  · rfl

theorem suffix_bit : Suffix bit.read (Frame.skipFixed 1) := by
  intro m
  cases m <;> simp [bit, fixed_read, Codec.bit, Frame.skipFixed]

theorem suffix_word : Suffix word.read (Frame.skipFixed 128) := suffix_bit.vector 128

theorem suffix_salts : Suffix salts.read (Frame.skipList (Frame.skipBlock 1)) := by
  rw [salts_eq, bits_eq]
  exact suffix_bit.block.list

theorem suffix_paths {c : Codec X} {w : Nat} (h : Suffix (fixed c w).read (Frame.skipFixed w)) :
    Suffix (paths c w).read (Frame.skipList (Frame.skipBlock w)) := by
  rw [paths_eq, fixedList, fields_eq]
  exact h.block.list

theorem suffix_queried {c : Codec X} {w : Nat} (h : Suffix (fixed c w).read (Frame.skipFixed w)) :
    Suffix (queried (paths c w)).read (Frame.skipQueried w) := by
  unfold queried
  rw [rows_eq, words_eq]
  apply Suffix.map
  exact suffix_word.block.list.pair (suffix_salts.pair (suffix_paths h))

theorem suffix_queries {c : Codec X} {w : Nat} (h : Suffix (fixed c w).read (Frame.skipFixed w)) :
    Suffix (queries c w).read (Frame.skipQueries w) := by
  rw [queries_eq]
  exact (suffix_queried h).list

theorem Suffix.decides {n : Nat}
    {p : Circuit.Program Circuit.BoolGate (Frame.buffer n) (Frame.cursor n)}
    (hp : Frame.Advances p r) (h : Suffix f.read r) (m : Message) (fit : m.length ≤ n) :
    (Frame.complete p).run @Circuit.BoolGate.eval id (Frame.delivered n m) 0 =
      (f.codec.decode m).isSome := by
  rw [hp.complete m fit, h.decode]

theorem queries_wellFormed {c : Codec X} {w n : Nat}
    (h : Suffix (fixed c w).read (Frame.skipFixed w)) (m : Message) (fit : m.length ≤ n) :
    (Frame.complete (Frame.queries w n)).run @Circuit.BoolGate.eval id (Frame.delivered n m) 0 =
      ((queries c w).codec.decode m).isSome :=
  Suffix.decides (Frame.advances_queries w n) (suffix_queries h) m fit

theorem maskedReply_wellFormed {coin : Codec X} {digest : Codec Y} {bits w n : Nat}
    (a : Suffix (number coin bits).read (Frame.skipFixed bits))
    (b : Suffix (fixed digest w).read (Frame.skipFixed w)) (m : Message) (fit : m.length ≤ n) :
    (Frame.complete (Frame.maskedReply bits w n)).run @Circuit.BoolGate.eval id (Frame.delivered n m) 0 =
      ((maskedReply coin bits digest w).codec.decode m).isSome := by
  rw [maskedReply_eq]
  refine Suffix.decides ((Frame.advances_queries w n).seq (Frame.advances_inner bits w n)) ?_ m fit
  unfold maskedOpenings
  rw [bits_eq]
  apply Suffix.map
  exact (suffix_queries b).pair (a.pair (suffix_bit.block.pair
    ((a.fixedPair a).block.pair (suffix_salts.pair (suffix_paths b)))))

open Deployed

theorem suffix_number : Suffix (number numberCodec 128).read (Frame.skipFixed 128) :=
  (suffix_word.map packing.pack packing.bit).fixed

theorem suffix_digest : Suffix (fixed digestCodec 512).read (Frame.skipFixed 512) := by
  apply Suffix.fixed (f := bytes 64)
  unfold bytes
  apply Suffix.map
  exact suffix_bit.vector (8*64)

theorem suffix_digestBlock : Suffix (fixedList digestCodec 512).read (Frame.skipBlock 512) := by
  rw [fixedList, fields_eq]
  exact suffix_digest.block

theorem plain_opening_parse {n : Nat} (m : Message) (fit : m.length ≤ n) :
    (Frame.complete (Frame.queries 512 n)).run @Circuit.BoolGate.eval id (Frame.delivered n m) 0 =
      ((queries digestCodec 512).codec.decode m).isSome :=
  queries_wellFormed suffix_digest m fit

theorem masked_opening_parse {n : Nat} (m : Message) (fit : m.length ≤ n) :
    (Frame.complete (Frame.maskedReply 128 512 n)).run @Circuit.BoolGate.eval id (Frame.delivered n m) 0 =
      ((maskedReply numberCodec 128 digestCodec 512).codec.decode m).isSome :=
  maskedReply_wellFormed suffix_number suffix_digest m fit

end Constructions.FlockTyped.Format
