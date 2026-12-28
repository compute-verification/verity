import security.Properties.SPOT
import security.Definitions.Protocols.Circuit
import security.Definitions.Protocols.Commitment

/-!
# From a witness of a circuit statement to Core's claim of a request

Core's two-stage SPOT reads a request as the claim `Local D eval opens resolve`: the request names a path of `D` and a
key for each gate, and some trace follows the wires of the path's gates and opens the key of each of its inputs and
outputs. An argument for one circuit against commitments proves a `CircuitStatement`: a witness is one trace with an
opening of every port. Everything here is about ONE request and ONE witness; nothing is counted.
-/

set_option autoImplicit false

namespace FlockArgument.Spot

open Verity Verity.Security Verity.Properties
open Rounds (Message)

variable {Op : Nat → Type} {Blind K : Type} {width : Nat} {D : CircuitDescription Op}
  {commit : Commitment Blind width}

/-- One bit of one committed tuple: the commitment, its slot, the tuple's size and the bit's place in it. -/
structure BitKey (width : Nat) where
  slot : Nat
  commitment : Bits width
  size : Nat
  index : Nat

/-- **The opening relation of a commitment, bit by bit**: some tuple of the key's size and some randomness commit to
the key's commitment at its slot, and the tuple holds `z` at the key's index. -/
def Opens (commit : Commitment Blind width) (k : BitKey width) (z : Bool) : Prop :=
  ∃ (v : Bits k.size) (r : Blind), commit k.slot v r = k.commitment ∧ ∃ h : k.index < k.size, v ⟨k.index, h⟩ = z

/-- **A witness gives Core's claim, or names a gate whose key it does not open.** The request resolves to a path of
`D` whose gates the statement claims. Then the witness's trace is the trace Core's claim asks for, unless `opens`
rejects the witness's bit at some input or output of the path. -/
theorem local_or_differs (eval : ∀ {n}, Op n → Bits n → Bool) (opens : K → Bool → Prop)
    (resolve : Message → Option (Statement D K)) (st : CircuitStatement D commit) {q : Message} {path : List Nat}
    {keys : D.Gate → K} {leaf : SubcircuitDescription D.Gate}
    (named : resolve q = some (path, keys)) (found : D.query path = some leaf)
    (claimed : ∀ g, leaf.contains g = true → st.inside g) (w : st.Witness) (holds : st.Holds eval w) :
    Local D eval opens resolve q ∨ ∃ g ∈ leaf.inputs ++ leaf.outputs, ¬opens (keys g) (w.trace g) := by
  by_cases all : ∀ g ∈ leaf.inputs ++ leaf.outputs, opens (keys g) (w.trace g)
  · exact .inl ⟨path, keys, leaf, named, found, w.trace, all, fun g inside => holds.1 g (claimed g inside)⟩
  · exact .inr (Classical.byContradiction fun none => all fun g mem =>
      Classical.byContradiction fun no => none ⟨g, mem, no⟩)

/-- The key of `g` is bit `j` of port `i` of the statement. -/
def Keyed (st : CircuitStatement D commit) (keys : D.Gate → BitKey width) (g : D.Gate) : Prop :=
  ∃ (i : Fin st.ports.length) (j : Fin (st.ports.get i).1.gates.length), (st.ports.get i).1.gates.get j = g ∧
    keys g = ⟨(st.ports.get i).1.slot, (st.ports.get i).2, (st.ports.get i).1.gates.length, j.val⟩

/-- The key of a gate under ordered ports: its bit of the first port that lists it. -/
def keyOfPorts {G : Type} [DecidableEq G] (ports : Ports G width) (g : G) : BitKey width :=
  match ports.find? (fun e => e.1.gates.contains g) with
  | some e => ⟨e.1.slot, e.2, e.1.gates.length, e.1.gates.idxOf g⟩
  | none => ⟨0, fun _ => false, 0, 0⟩

/-- A gate that some port lists is keyed by the ports. -/
theorem keyed_of_mem (st : CircuitStatement D commit) {g : D.Gate} (listed : ∃ e ∈ st.ports, g ∈ e.1.gates) :
    Keyed st (keyOfPorts st.ports) g := by
  obtain ⟨e, mem, inside⟩ := listed
  cases found : st.ports.find? (fun e => e.1.gates.contains g) with
  | none => exact absurd (List.find?_eq_none.mp found e mem) (by simpa using inside)
  | some e₀ =>
    have hit : g ∈ e₀.1.gates := by simpa using List.find?_some found
    obtain ⟨i, at_⟩ := List.mem_iff_get.mp (List.mem_of_find?_eq_some found)
    subst at_
    exact ⟨i, ⟨_, List.idxOf_lt_length_of_mem hit⟩, by simp, by unfold keyOfPorts; rw [found]⟩

/-- A witness opens the key of every gate a port lists, to its own bit. -/
theorem opens_of_holds (eval : ∀ {n}, Op n → Bits n → Bool) (st : CircuitStatement D commit)
    {keys : D.Gate → BitKey width} {g : D.Gate} (keyed : Keyed st keys g) (w : st.Witness)
    (holds : st.Holds eval w) : Opens commit (keys g) (w.trace g) := by
  obtain ⟨i, j, at_, key⟩ := keyed
  rw [key]
  exact ⟨(st.ports.get i).1.read w.trace, w.blind i, holds.2 i, j.isLt, congrArg w.trace at_⟩

/-- **The claim link, for the whole opening relation.** A request that resolves to a path of `D` whose gates the
statement claims and whose inputs and outputs the statement's ports list, each under the key of its bit: any witness
of the statement makes Core's claim of the request hold, with `opens` every opening of the commitment. -/
theorem local_of_holds (eval : ∀ {n}, Op n → Bits n → Bool) (resolve : Message → Option (Statement D (BitKey width)))
    (st : CircuitStatement D commit) {q : Message} {path : List Nat} {keys : D.Gate → BitKey width}
    {leaf : SubcircuitDescription D.Gate}
    (named : resolve q = some (path, keys)) (found : D.query path = some leaf)
    (claimed : ∀ g, leaf.contains g = true → st.inside g)
    (keyed : ∀ g ∈ leaf.inputs ++ leaf.outputs, Keyed st keys g) (w : st.Witness) (holds : st.Holds eval w) :
    Local D eval (Opens commit) resolve q :=
  (local_or_differs eval _ resolve st named found claimed w holds).resolve_right fun ⟨g, mem, no⟩ =>
    no (opens_of_holds eval st (keyed g mem) w holds)

/-! ## One opening per commitment

Core's `Coverage.sound` asks that `opens` be binding: a key opens to at most one bit. `Chosen` keeps one opening of
each commitment that has any, so it is binding with no assumption; a witness that reads a port otherwise is, with the
kept opening, a collision of the commitment. -/

/-- The bit at the key's index of one fixed opening of its commitment, where the commitment has an opening. -/
def Chosen (commit : Commitment Blind width) (k : BitKey width) (z : Bool) : Prop :=
  ∃ h : (∃ (v : Bits k.size) (r : Blind), commit k.slot v r = k.commitment),
    ∃ lt : k.index < k.size, Classical.choose h ⟨k.index, lt⟩ = z

theorem binding_chosen (commit : Commitment Blind width) : Commitment.Binding (Chosen commit) := by
  rintro k u v ⟨h, lt, rfl⟩ ⟨h', lt', rfl⟩
  rfl

/-- **A witness that disagrees with the fixed opening is half of a collision.** -/
theorem collision_of_differs (eval : ∀ {n}, Op n → Bits n → Bool) (st : CircuitStatement D commit)
    {keys : D.Gate → BitKey width} {g : D.Gate} (keyed : Keyed st keys g) (w : st.Witness)
    (holds : st.Holds eval w) (differs : ¬Chosen commit (keys g) (w.trace g)) : Nonempty (Collision commit) := by
  obtain ⟨i, j, at_, key⟩ := keyed
  rw [key] at differs
  unfold Chosen at differs
  have h : ∃ (v : Bits (st.ports.get i).1.gates.length) (r : Blind),
      commit (st.ports.get i).1.slot v r = (st.ports.get i).2 := ⟨_, _, holds.2 i⟩
  obtain ⟨r₀, same⟩ := Classical.choose_spec h
  by_cases eq : Classical.choose h = (st.ports.get i).1.read w.trace
  · exact absurd ⟨h, j.isLt, by rw [eq]; exact congrArg w.trace at_⟩ differs
  · exact ⟨⟨_, _, _, _, r₀, w.blind i, eq, same.trans (holds.2 i).symm⟩⟩

/-- **The claim link, for one opening per commitment.** As `local_of_holds` with the binding relation `Chosen`: any
witness of the statement makes Core's claim hold, or is half of a collision of the commitment. -/
theorem local_or_collision (eval : ∀ {n}, Op n → Bits n → Bool)
    (resolve : Message → Option (Statement D (BitKey width))) (st : CircuitStatement D commit) {q : Message}
    {path : List Nat} {keys : D.Gate → BitKey width} {leaf : SubcircuitDescription D.Gate}
    (named : resolve q = some (path, keys)) (found : D.query path = some leaf)
    (claimed : ∀ g, leaf.contains g = true → st.inside g)
    (keyed : ∀ g ∈ leaf.inputs ++ leaf.outputs, Keyed st keys g) (w : st.Witness) (holds : st.Holds eval w) :
    Local D eval (Chosen commit) resolve q ∨ Nonempty (Collision commit) :=
  (local_or_differs eval _ resolve st named found claimed w holds).imp_right fun ⟨g, mem, no⟩ =>
    collision_of_differs eval st (keyed g mem) w holds no

end FlockArgument.Spot
