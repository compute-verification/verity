module

public import Proofs.Constructions.FlockTyped.WireQuery

/-! Read the initial cap and the caps sent at the ends of folds. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Circuit Rounds

namespace Frame
variable {n : Nat}

def exhausted (n : Nat) (s : (buffer n).Pos → Bool) : Bool := !s (source flag 0)

theorem exhausted_eq (m : Message) (fit : m.length ≤ n) :
    exhausted n (delivered n m) = m.isEmpty := by
  cases n with
  | zero =>
    simp at fit
    simp [fit, exhausted, delivered, source, input]
  | succ n =>
    cases m <;> simp [exhausted, delivered, source, input, flag]

/-- A final block keeps the payload but rejects any trailing delivery. -/
def finalBlock (n w : Nat) (x : (buffer n).Pos → Bool) : Option (Block n) :=
  let out := fields n w x
  if (remaining (n := n) (out ∘ Sum.inr)).any (exhausted n) then some out else none

theorem block_tail (w : Nat) (x : (buffer n).Pos → Bool) :
    (block n w).run @BoolGate.eval id x = fields n w x ∘ Sum.inr := by
  simp only [fields, block, Program.run_seq, Program.run_ret, Program.inputs_right,
    Program.inputs_id, Function.comp_def]

private theorem no_more {s : (cursor n).Pos → Bool} {t : Option Message}
    (h : Holds s t) : (remaining s).any (exhausted n) = decide (t = some []) := by
  rw [h.1]
  cases t with
  | none => rfl
  | some m =>
    rw [Option.map_some, Option.any_some, exhausted_eq m (h.2 m rfl)]
    cases m <;> rfl

theorem finalBlock_eq (w : Nat) (m : Message) (fit : m.length ≤ n) :
    finalBlock n w (delivered n m) =
      if skipBlock w m = some [] then some (fields n w (delivered n m)) else none := by
  have eq := no_more (advances_block n w m fit)
  rw [block_tail] at eq
  dsimp only [finalBlock]
  simp only [eq, decide_eq_true_eq]

end Frame

namespace Format
theorem suffix_said :
    Suffix (number Deployed.numberCodec 128).said.read (Frame.skipFixed 512) := by
  have wide : Suffix (number Deployed.numberCodec 128).wide.read (Frame.skipFixed 256) :=
    (suffix_number.fixedPair suffix_number).map _ _
  exact wide.fixedPair wide

end Format

namespace Deployed
open Constructions.FlockTyped.Frame
variable {n : Nat}

def SameCap (raw : Block n) (typed : List (ByteDigest 64)) : Prop :=
  ∃ m : Message, m.length ≤ n ∧ raw = fields n 512 (delivered n m) ∧
    (Format.fixedList digestCodec 512).read m = some (typed,[])

theorem initialCap_eq (m : Message) (fit : m.length ≤ n) :
    Option.Rel (SameCap (n := n)) (finalBlock n 512 (delivered n m))
      ((Format.fixedList digestCodec 512).codec.decode m) := by
  rw [finalBlock_eq _ _ fit, ← Format.suffix_digestBlock m]
  dsimp only [Format.codec]
  cases h : (Format.fixedList digestCodec 512).read m with
  | none => exact .none
  | some pair =>
    obtain ⟨roots,t⟩ := pair
    cases t with
    | nil => exact .some ⟨m,fit,rfl,h⟩
    | cons => exact .none

def afterPrefix (p : Program BoolGate (buffer n) (cursor n))
    (next : ((buffer n).Pos → Bool) → Option (Block n))
    (x : (buffer n).Pos → Bool) := (remaining (p.run @BoolGate.eval id x)).bind next

theorem capAfter {α β : Type} {f : Format α} {r : Message → Option Message}
    {p : Program BoolGate (buffer n) (cursor n)}
    (h : Format.Suffix f.read r) (hp : Advances p r)
    {g : Format β} {get : β → List (ByteDigest 64)}
    {k : ((buffer n).Pos → Bool) → Option (Block n)}
    (next : ∀ t : Message, t.length ≤ n →
      Option.Rel (SameCap (n := n)) (k (delivered n t)) ((g.codec.decode t).map get))
    (m : Message) (fit : m.length ≤ n) :
    Option.Rel (SameCap (n := n)) (afterPrefix p k (delivered n m))
      (((f.pair g).codec.decode m).map (fun z => get z.2)) := by
  obtain ⟨eq,size⟩ := hp m fit
  rw [← h m] at eq size
  dsimp only [afterPrefix, Format.codec, Format.pair]
  rw [eq]
  cases read : f.read m with
  | none => exact .none
  | some pair =>
    obtain ⟨_,t⟩ := pair
    rw [read] at size
    have rest := next t (size t rfl)
    dsimp only [Format.codec] at rest
    simp only [Option.bind_some]
    cases h' : g.read t with
    | none => rw [h'] at rest; exact rest
    | some pair =>
      obtain ⟨_,u⟩ := pair
      rw [h'] at rest
      cases u <;> exact rest

local notation "num" => Format.number numberCodec 128
local notation "digests" => Format.fixedList digestCodec 512

private theorem finalCap_eq (t : Message) (fit : t.length ≤ n) :
    Option.Rel (SameCap (n := n)) (finalBlock n 512 (delivered n t))
      (((digests).codec.decode t).map id) := by
  simpa using initialCap_eq t fit

def foldCap (n : Nat) (x : (buffer n).Pos → Bool) : Option (Block n) :=
  afterPrefix (block n 512) (finalBlock n 512) x

theorem foldCap_eq (m : Message) (fit : m.length ≤ n) :
    Option.Rel (SameCap (n := n)) (foldCap n (delivered n m))
      ((((num).said.list.pair digests).codec.decode m).map Prod.snd) :=
  capAfter Format.suffix_said.block (advances_block n 512) finalCap_eq m fit

/-- The first masked fold also carries the blinded value, padding and
the next claim before the cap. Later folds use foldCap. -/
def firstMaskedCap (n : Nat) :=
  afterPrefix (block n 512) <| afterPrefix (Frame.fixed n 256) <|
    afterPrefix (block n 256) <| afterPrefix (Frame.fixed n 512) (finalBlock n 512)

theorem firstMaskedCap_eq (m : Message) (fit : m.length ≤ n) :
    Option.Rel (SameCap (n := n)) (firstMaskedCap n (delivered n m))
      ((((num).said.list.pair ((num).wide.pair ((num).wide.list.pair
        ((num).said.pair digests)))).codec.decode m).map fun z => z.2.2.2.2) := by
  have wide : Format.Suffix (num).wide.read (skipFixed 256) :=
    (Format.suffix_number.fixedPair Format.suffix_number).map _ _
  exact capAfter Format.suffix_said.block (advances_block n 512)
    (capAfter wide (advances_fixed n 256)
      (capAfter wide.block (advances_block n 256)
        (capAfter Format.suffix_said (advances_fixed n 512) finalCap_eq))) m fit

end Deployed
end Constructions.FlockTyped
