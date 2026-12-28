import constructions.Spot.Protocol
import constructions.Spot.Circuit
import verity.protocols.proof.Normalize

/-! Runs by evaluation, and a layout of three depths at which the hypotheses of `sound_circuit` hold
    together.

    Runs by evaluation, at no stage and at one, two and three, over a base argument that only reads
    its statement. The declaration is a string of bits and a statement is one bit, true when correct.
    Each challenge is one bit and keeps one half of the bits still selected. -/
set_option autoImplicit false
namespace Spot.Toy
open Verity Rounds

inductive Ask : Inputs where
  | work : Ask "P" Unit
  | coin : Ask "V" Message

/-- The base argument: no message, and the verdict is the statement's bit. -/
def base : Interaction Ask "P" "V" (Fin 1) (Fin 1) :=
  .apply (.compute fun xs => [xs 0 == [true]]) id (.ret fun _ => .inr ())

/-- A stage whose reply is one bit, and the stage that closes the selection. -/
def inner : Stage Ask "V" Unit := ⟨(.coin, 1), some ⟨1, fun _ _ => some [true]⟩⟩
def closing : Stage Ask "V" Unit := ⟨(.coin, 1), none⟩

/-- The bits still selected after the messages that follow the declaration. -/
def narrow (bits : List Bool) : List Message → List Bool
  | [] => bits
  | [c] => if c == [true] then bits.drop (bits.length / 2) else bits.take (bits.length / 2)
  | c :: _ :: rest =>
    narrow (if c == [true] then bits.drop (bits.length / 2) else bits.take (bits.length / 2)) rest

def select : List Message → Option (List Message)
  | [] => none
  | d :: rest => some ((narrow d rest).map fun b => [b])

/-- The verifier's verdict on the public messages of a run of the stages. -/
def verdict (ss : List (Stage Ask "V" Unit)) (messages : List Message) : Bool :=
  (normalize (spot Ask.work ss select 8 fun _ => base)).decide messages

def honest : Message := List.replicate 8 true
/-- Bit 2 is incorrect. -/
def cheating : Message := [true, true, false, true, true, true, true, true]

-- No stage: the base argument runs on every statement.
#guard verdict [] [honest]
#guard !verdict [] [cheating]

-- One stage: the challenge keeps the lower or the upper four bits.
#guard verdict [closing] [honest, [false]]
#guard !verdict [closing] [cheating, [false]]
#guard verdict [closing] [cheating, [true]]

-- A stage with a reply and the closing stage, the shape of Core's `Rounds.spot`.
#guard verdict [inner, closing] [honest, [false], [true], [true]]
#guard !verdict [inner, closing] [cheating, [false], [true], [true]]
#guard verdict [inner, closing] [cheating, [false], [true], [false]]

-- Three stages. One of the eight sequences of challenges selects the incorrect bit.
#guard verdict [inner, inner, closing] [honest, [false], [true], [true], [true], [false]]
#guard !verdict [inner, inner, closing] [cheating, [false], [true], [true], [true], [false]]
#guard verdict [inner, inner, closing] [cheating, [false], [true], [true], [true], [true]]

-- A reply of the wrong width is rejected.
#guard !verdict [inner, closing] [honest, [false], [], [true]]

end Spot.Toy

/-! ## A layout of three depths

    Eight input gates under a binary tree: a block is a path of bits, its gates those whose index
    starts with the path. Each challenge is one bit and selects one child of the block selected
    before, so three challenges select one gate. Every leaf's gate is committed with the
    declaration, as one entry. -/
namespace Spot.Tree
open Verity Verity.Security

def D : CircuitDescription fun _ => Unit := ⟨8, fun _ => .input, 0, Fin.elim0, .empty⟩

/-- The bits of a gate's index, the most significant first. -/
def bits (g : Fin 8) : List Bool := [g.val / 4 % 2 == 1, g.val / 2 % 2 == 1, g.val % 2 == 1]

def blocks : Blocks D (List Bool) where
  gates b g := b <+: bits g
  parent b := if b.length ≤ 1 then none else some b.dropLast

/-- After the challenges cs the one block selected is the path cs. -/
def design : Design Bool (List Bool) := ⟨fun cs => some [cs]⟩

def coins : List (List Bool) := [[false, true], [false, true], [false, true]]

def commit : Commitment Unit 1 := fun _ _ _ _ _ => false

/-- The entry that commits the gates of a block. -/
def entry (b : List Bool) : Entry D.Gate 1 := (⟨0, (List.finRange 8).filter fun g => decide (b <+: bits g)⟩, fun _ => false)

def table : List Bool → List (Entry D.Gate 1)
  | [] => (runs coins).map entry
  | _ => []

/-- A base argument's extractor that always returns the all-false trace. -/
def extracted : Extracted Unit blocks commit (fun _ _ => false) Bool where
  ports _ b := [entry b]
  witness _ _ := some ⟨fun _ => false, fun _ => ()⟩
  holds _ _ _ _ := ⟨fun _ _ => trivial, fun i => match i with | ⟨0, _⟩ => rfl⟩

private theorem kid_eq {b b' : List Bool} (kid : blocks.kid b b') : ∃ c, b' = b ++ [c] := by
  unfold Blocks.kid blocks at kid
  simp only at kid
  split at kid
  · cases kid
  · next long =>
    have ne : b' ≠ [] := fun e => long (by simp [e])
    exact ⟨b'.getLast ne, by rw [← Option.some.inj kid, List.dropLast_concat_getLast]⟩

private theorem hits_lt {U : Type} (l : List U) (event : U → Prop) {u : U} (mem : u ∈ l) (no : ¬event u) :
    hits l event + 1 ≤ l.length := by
  induction l with
  | nil => cases mem
  | cons a l ih =>
    rw [hits.cons, List.length_cons]
    rcases List.mem_cons.mp mem with rfl | mem
    · have : hits [u] event = 0 := hits.zero _ fun w hw => by rw [List.mem_singleton.mp hw]; exact no
      have := List.countP_le_length (p := fun r => @decide (event r) (Classical.propDecidable _)) (l := l)
      unfold hits at *
      omega
    · have : hits [a] event ≤ 1 := List.countP_le_length
      have := ih mem
      omega

/-- COUNT. From any incorrect block of the first depth, at most 7 of the 8 sequences of challenges
    end at a block that is not incorrect: coverage 1/8. -/
theorem coverage : Coverage design blocks.kid coins (fun bad => ∃ c, bad [c]) 7 := by
  intro bad ⟨c₁, wrong₁⟩ forced
  obtain ⟨b₂, kid₂, wrong₂⟩ := forced [] c₁ [[c₁]] (by decide) rfl [c₁] List.mem_cons_self wrong₁
  obtain ⟨c₂, rfl⟩ := kid_eq kid₂
  obtain ⟨b₃, kid₃, wrong₃⟩ := forced [c₁] c₂ [[c₁, c₂]] (Nat.lt_succ_self 2) rfl [c₁, c₂] List.mem_cons_self wrong₂
  obtain ⟨c₃, rfl⟩ := kid_eq kid₃
  have mem : [c₁, c₂, c₃] ∈ runs coins := by cases c₁ <;> cases c₂ <;> cases c₃ <;> decide
  have := hits_lt (runs coins) (Clean design bad) mem fun ⟨S, sel, clean⟩ => by
    cases sel
    exact clean _ List.mem_cons_self wrong₃
  exact Nat.le_of_lt_succ this

/-- Every block selected before the last stage is the disjoint union of its two children. -/
theorem refined : Refined design blocks coins.length := by
  intro h c S short sel b hb
  cases sel
  rw [List.mem_singleton.mp hb]
  have small : (h ++ [c]).length < 3 := by
    simp only [List.length_append, List.length_singleton]
    exact short
  refine ⟨fun g => ⟨fun ⟨t, at_⟩ => ?_, fun ⟨b', kid, inside⟩ => ?_⟩, fun b' b'' g kid' kid'' in' in'' => ?_⟩
  · match t, at_ with
    | [], at_ => exact absurd (congrArg List.length at_) (by simp [bits] at small ⊢; omega)
    | x :: t, at_ =>
      refine ⟨h ++ [c] ++ [x], ?_, t, by simpa using at_⟩
      show (if (h ++ [c] ++ [x]).length ≤ 1 then none else some (h ++ [c] ++ [x]).dropLast) = _
      rw [ite_eq_right (by simp), List.dropLast_concat]
  · obtain ⟨x, rfl⟩ := kid_eq kid
    exact (List.prefix_append _ _).trans inside
  · obtain ⟨x, rfl⟩ := kid_eq kid'
    obtain ⟨y, rfl⟩ := kid_eq kid''
    exact (List.prefix_of_prefix_length_le in' in'' (by simp)).eq_of_length (by simp)

/-- Each gate lies in one committed entry, and each port is committed with the declaration. -/
theorem tables : Tables design blocks extracted table coins where
  separate cs _ e e' he he' g hg hg' := by
    have leaf {e : Entry D.Gate 1} (listed : Listed table cs.dropLast e) : ∃ r ∈ runs coins, e = entry r := by
      obtain ⟨i, -, mem⟩ := listed
      cases at_ : cs.dropLast.take i with
      | nil =>
        rw [at_] at mem
        obtain ⟨r, hr, rfl⟩ := List.mem_map.mp mem
        exact ⟨r, hr, rfl⟩
      | cons => rw [at_] at mem; cases mem
    obtain ⟨r, hr, rfl⟩ := leaf he
    obtain ⟨r', hr', rfl⟩ := leaf he'
    have in_ : r <+: bits g := of_decide_eq_true (List.mem_filter.mp hg).2
    have in' : r' <+: bits g := of_decide_eq_true (List.mem_filter.mp hg').2
    rw [(List.prefix_of_prefix_length_le in' in_ (by rw [length_of_runs hr, length_of_runs hr']; exact Nat.le_refl _)).eq_of_length
      (by rw [length_of_runs hr, length_of_runs hr'])]
  shared cs mem S sel b hb p hp := by
    cases sel
    rw [List.mem_singleton.mp hb] at hp
    rw [List.mem_singleton.mp hp]
    exact ⟨0, Nat.zero_le _, List.mem_map_of_mem mem, fun g _ m lt => absurd lt (Nat.not_lt_zero m)⟩

/-- Each gate on the boundary of a selected block is in the block's port. -/
theorem ported : Ported design blocks extracted coins := by
  intro cs _ S sel b hb g edge
  cases sel
  have := List.mem_singleton.mp hb
  subst this
  have inside : b <+: bits g := by
    rcases edge with (⟨h, -⟩ | ⟨-, k, -, src⟩) | ⟨h, -⟩
    · exact h
    · cases src
    · exact h
  exact ⟨entry b, List.mem_singleton_self _, List.mem_filter.mpr ⟨List.mem_finRange g, decide_eq_true inside⟩⟩

/-- The hypotheses of `sound_circuit` hold together at this layout, with the references the runs fix. -/
example (trials : List Unit) (accepted : List Bool × Unit → Prop) :=
  sound_circuit coverage refined tables ported trials
    (reference_few table (extracted.value design) trials coins) accepted

end Spot.Tree
