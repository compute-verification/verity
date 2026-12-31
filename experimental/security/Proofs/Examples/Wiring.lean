module

public import verity.circuits.Codec
public import verity.Layout
meta import verity.circuits.Codec
meta import verity.Layout

/-! A compact scan over one axis of a cache. -/
@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
open Verity.Program.Wiring
open Verity.Program (Word BitOp Body Description number)
open Verity.Program.Description (parseNumber)
open Verity.Dataflow (Program Batch)
set_option autoImplicit false
namespace Verity.Program.Example.Rotation

-- A self-contained Verity address program. A scan over the address bits,
-- with initial carry one, adds one modulo 2^width. Bit zero arrives first.
def increment (width : Nat) : Description :=
  let add : Body :=
    .input <|
    .nand 0 1 <| .nand 0 2 <| .nand 1 2 <| .nand 3 4 <| .nand 2 2 <|
    .output 5 (.result [6])
  ⟨[(1,add)], .scan width 0 [1] 0 (.result [])⟩

abbrev Request := Fin 256
abbrev Suffix := Fin 80 × Fin 131072
abbrev Cache := Request × Suffix

def next (q : Request) : Request := q + 1
def turn : Cache → Cache := Prod.map next id

def outer {A B X : Type} (parser : Reader (A → B)) : Reader (A × X → B × X) :=
  both Prod.map parser (fixed id)

-- The scan format fixes its wiring interface. It records the trip count
-- and a complete section for the varying axis. The step only forwards wires.
def loop {S : Type} (n : Nat) (f : S → S) : Verity.Program.Code BitOp S S :=
  let step : Verity.Program.Code BitOp (S ⊕ Empty) (S ⊕ Empty) := .ret (Sum.map f id)
  .let (.scan n step) (Sum.elim id (fun x => x.2.elim)) (.ret (Sum.inr ∘ Sum.inl))

def readLoop {S : Type} (r : Reader (S → S)) : Reader (Verity.Program.Code BitOp S S) :=
  both loop parseNumber r

def cache := readLoop (outer (X := Suffix) (read 256 256))
def code (count : Nat) := number count ++ (true :: (increment 8).encode)

private def eval (q : Request) : Option Request :=
  match (increment 8).link with
  | none => none
  | some p => lookup p q

-- Bound peak memory during kernel reduction by splitting the byte in half.
private theorem byNibbles (p : Request → Prop)
    (h : ∀ i j : Fin 16, p ⟨i.val * 16 + j.val, by omega⟩) : ∀ q, p q := by
  intro q
  have e := h ⟨q.val / 16, by omega⟩ ⟨q.val % 16, by omega⟩
  have eq : q = (⟨q.val / 16 * 16 + q.val % 16, by omega⟩ : Request) := by
    apply Fin.ext
    simp only
    omega
  exact Eq.mpr (congrArg p eq) e

set_option maxHeartbeats 90000000 in
private theorem allRequests : ∀ q, eval q = some (next q) := by
  apply byNibbles
  iterate 16
    refine Fin.cases ?_ ?_
    decide +kernel
  intro i
  exact Fin.elim0 i

private theorem verified (d : Description)
    (h : ∀ q : Request, (match d.link with
      | none => none
      | some p => lookup (m := 256) p q) = some (next q)) :
    Represents (read 256 256) (true :: d.encode) next := by
  cases e : d.link with
  | none =>
    have b := h 0
    rw [e] at b
    exact False.elim (Option.some_ne_none (next 0) b.symm)
  | some p =>
    apply program_ok e
    intro i
    have b := h i
    rw [e] at b
    exact b

theorem increment_ok : Represents (read 256 256) (true :: (increment 8).encode) next :=
  verified (increment 8) allRequests

theorem loop_ok (count : Nat) :
    Represents cache (code count) (loop count turn) := by
  have outer_ok := increment_ok.both (fixed_ok (id : Suffix → Suffix)) Prod.map
  simpa [code, turn, cache, readLoop, outer] using (number_ok count).both outer_ok loop

theorem decode_rotation (count : Nat) :
    decode cache (code count) = some (loop count turn) := (loop_ok count).decode_eq


open Verity.Dataflow

def jump (n : Nat) (i : Cache) : Cache :=
  (⟨(i.1.val + n) % 256, Nat.mod_lt _ (by decide)⟩, i.2)

theorem jump_succ (n : Nat) (i : Cache) :
    jump (n+1) i = turn (jump n i) := by
  apply Prod.ext
  · apply Fin.ext
    change (i.1.val + (n+1)) % 256 = ((i.1.val+n)%256 + 1)%256
    rw [Nat.mod_add_mod, Nat.add_assoc]
  · rfl

theorem carried (n : Nat) (x : Batch Cache n Empty → Bool) (i : Cache) :
    iterateM (m := Id) (n := n) (Y := Empty)
      (fun _ z => z ∘ Sum.map turn id) x (.inl i) = x (.inl (jump n i)) := by
  induction n with
  | zero =>
    have e : jump 0 i = i := Prod.ext (Fin.ext (Nat.mod_eq_of_lt i.1.isLt)) rfl
    rw [e]; rfl
  | succ n ih =>
    rw [jump_succ]
    exact ih (Sum.elim (fun s => x (.inl (turn s)))
      (fun a => x (.inr (a.1.succ,a.2))))

theorem jump_correct (n : Nat) (x : Cache → Bool) (i : Cache)
    (eval : ∀ {I O}, Verity.Instruction (Verity.Program.Node Verity.Program.BitOp)
        Verity.Program.Binding I O → (I → Bool) → O → Bool) :
    (loop n turn).run (m := Id) eval id x i = x (jump n i) := by
  exact carried n (x ∘ Sum.elim id (fun z => z.2.elim)) i


set_option autoImplicit false

-- The two payloads decode to the same mathematical value. Sending the
-- raw input distinguishes them. This is why the endpoint law covers all bits.
def spare : Wires (Option Bool) → Bool := Sum.elim (fun _ => false) (fun _ => true)
#guard Layout.decode (A := Option Bool) spare == none
#guard Layout.encode (none : Option Bool) (Sum.inr ()) == false
#guard spare (Sum.inr ())
example : True := by
  fail_if_success have mixed : Wires (Option Bool) = Wires (Bool × Bool) := rfl
  trivial

-- Export a small irregular map with repetition and a dropped wire.
def irregular : Fin 4 → Fin 3 := fun i => if i = 1 then 0 else 2
def small := false :: explicit irregular

-- A budget miss must not trigger an expansion of the entire cache.
#guard (write (id : Fin 2684354560 → Fin 2684354560) 2048).isNone
#guard write irregular 256 == some small
#guard (write irregular 4).isNone
#guard write next 93 (some ⟨_,increment_ok⟩) == some (true :: (increment 8).encode)
#guard (write next 92 (some ⟨_,increment_ok⟩)).isNone
#guard (decode (read 1 2) (false :: number 2)).isNone
#guard (decode (read 4 3) (small ++ [true])).isNone
#guard (decode (read 4 3) small.dropLast).isNone
#guard (decode (read 0 0) [false]).isSome
#guard (decode (read 256 4) (true :: (increment 8).encode)).isNone
#guard (decode (read 256 256) (true :: (increment 8).encode.dropLast)).isNone
#guard (decode cache ((code 4097) ++ [false])).isNone
#guard (decode cache (code 4097).dropLast).isNone
#guard (increment 8).encode.length == 92
#guard (code 1000000000000).length == 172
#guard (decode cache (code 1000000000000)).isSome
#guard jump 4097 (255,79,131071) == (0,79,131071)

-- The circuit below is the result of unrolling an actual named call.
-- Its inputs are forwarded, not copied into a table of cache slots.
private abbrev stride := 80 * 131072
private abbrev slots := 256 * stride

private def rotated : CircuitDescription BitOp :=
  let p : Verity.Dataflow.Program (Instruction BitOp GatesOnly) String Cache Cache :=
    .annotate "turn" (.ret turn)
  let q : Verity.Program BitOp slots :=
    .let (Verity.Program.recordAnnotations (fun _ => 1) p) Numbering.index (.ret Fin.elim0)
  ((q.unroll []).get (by rfl)).1

private def rotation : Blocks :=
  Blocks.axis stride (by decide) ((decode (read 256 256) (true :: (increment 8).encode)).get
    (by rw [increment_ok.decode_eq]; rfl))

private theorem sameInput :
    (Blocks.identity slots (by decide)).wires =
      ⟨slots,fun i => (Numbering.index (Numbering.name (O := Cache) i)).val⟩ := by
  rw [Blocks.identity_wires]
  simp [Numbering.index_name]

private theorem sameOutput :
    rotation.wires =
      ⟨slots,fun i => (Numbering.index (turn (Numbering.name i))).val⟩ := by
  unfold rotation
  simp only [increment_ok.decode_eq, Option.get_some, Blocks.axis_wires]
  apply congrArg (Family.mk slots)
  funext i
  change _ = stride * (next ⟨i.val / stride, _⟩).val +
    (Numbering.index (Numbering.name (O := Suffix) ⟨i.val % stride, _⟩)).val
  rw [Numbering.index_name]

private def compact : CircuitDescription.Compact rotated where
  inputCount := slots
  size := Nat.le_refl _
  inputs := by intros; rfl
  calls := by
    intro c hc
    change c ∈ [_] at hc
    rw [List.mem_singleton] at hc
    subst c
    exact (some ⟨_,sameInput⟩, some ⟨_,sameOutput⟩)

private def nand : ∀ k, Nat → Option (BitOp k)
  | 2, 0 => some .nand
  | _, _ => none
private def unpack := CircuitDescription.decode nand (fun _ => 0)

private def packed := rotated.encode (fun _ => 0) (some compact)

private def roundtrip : Bool := Id.run do
  let .ok d := unpack packed | return false
  let [c] := d.calls | return false
  let [a] := rotated.calls | return false
  if d.size != slots || c.start != slots || c.stop != slots ||
      c.path != a.path || c.tag != a.tag || c.inputs.count != slots ||
      c.outputs.count != slots then return false
  for q in [:256] do
    for j in [q * stride, q * stride + 1, (q+1) * stride - 1, slots] do
      if c.inputs.get? j != a.inputs.get? j || c.outputs.get? j != a.outputs.get? j then
        return false
  return true

#guard packed.utf8ByteSize < 3000
#guard roundtrip

-- Mixed explicit and compact sections, with two reads of the same wire.
private def repeated : CircuitDescription BitOp where
  size := 3
  gate i := if h : 2 ≤ i.val then .apply .nand (fun _ => ⟨1,h⟩) else .input
  outputCount := 2
  output := fun j => ⟨1+j.val,by omega⟩
  tests := [2,2]
  calls := [⟨5,[3],2,3,⟨2,Fin.val⟩,.one 0⟩]

private def repeatedPacking : CircuitDescription.Compact repeated where
  inputCount := 2
  size := by decide
  inputs := by intro i h; exact dite_eq_right (Nat.not_le.mpr h)
  sources := fun i => by
    refine Fin.cases none (Fin.cases none (Fin.cases ?_ (fun j => nomatch j))) i
    exact some ⟨⟨1,#[1,1],by decide⟩, congrArg (Family.mk 2) (funext (by decide))⟩
  outputs := some ⟨⟨2,#[1],by decide⟩, congrArg (Family.mk 2) (funext (by decide))⟩

#guard Id.run do
  let text := repeated.encode (fun _ => 0) (some repeatedPacking)
  let .ok d := unpack text | return false
  return d.encode (fun _ => 0) == repeated.encode (fun _ => 0)

#guard [
  "[4,1,[],[0,[0]],null,[],[]]",                    -- empty width
  "[4,2,[],[2,[1]],null,[],[]]",                    -- past the last input
  "[4,2,[[0,[2,[1]]]],[],null,[],[]]",              -- forward reference
  "[4,2,[[1,[2,[0]]]],[],null,[],[]]",              -- unknown gate
  "[4,2,[],[],null,[],[[0,[],1,2,[2,[0]],[]]]]",    -- input after entry
  "[4,2,[],[],null,[],[[0,[],1,1,[],[2,[0]]]]]",    -- output after exit
  "[4,1,[],[],null,[1],[]]",                        -- invalid test
  "[3,[null],[1,[0]],null,[],[]]",                  -- compact refs require v4
  "[4,2,[],[2,[0]],null,[],[]] "                    -- trailing whitespace
].all fun s => (unpack s).toOption.isNone

end Verity.Program.Example.Rotation
