module

public import constructions.FlockTyped.Simulator
public import Proofs.Constructions.FlockTyped.OpeningRing
public import Proofs.Constructions.FlockTyped.MaskedSessionLaw
public import Definitions.Core.Hm96
public import Mathlib.Data.Fintype.Pi
public import Mathlib.Data.Fintype.Prod
public import Mathlib.Data.ZMod.Defs

/-! Masked Flock's zero knowledge, the interfaces: the hash's hiding assumption in the library's form (`LeafHides`), the
prover's and the simulator's windows as finite types, and the links from the masked session to the zero-knowledge core's
one table (`FlockSoundness.ZK.Table`), each a named statement. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Common
open scoped ENNReal

/-! ## The hash's hiding -/

/-- A salt of `saltBits` bits, as the hiding assumption draws it: a vector over GF(2). -/
abbrev SaltBits (saltBits : ℕ) := Fin saltBits → ZMod 2

/-- The salt as the leaf reads it. -/
def SaltBits.bits {saltBits : ℕ} (y : SaltBits saltBits) : List Bool := List.ofFn fun i => decide (y i = 1)

/-- **hm96's form of a leaf** (`verity/commitments/hm96/PROTOCOL.md`): the leaf of content `col` under salt `y` is
    `H(dig(col) + My(y), cs(y))`, with `dig(col)` the content's digest, `My(y)` the pinned key's GF(2)-linear hash of the
    salt and `cs(y)` the salt's own hash. -/
structure Hm96Leaf {Digest : Type} (leaf : List Word → List Bool → Digest) (saltBits : ℕ) where
  B : Type
  C : Type
  [group : AddCommGroup B]
  [finite : Fintype B]
  [decidable : DecidableEq B]
  My : SaltBits saltBits → B
  cs : SaltBits saltBits → C
  H : B × C → Digest
  dig : List Word → B
  leaf_eq : ∀ col y, leaf col y.bits = H (dig col + My y, cs y)

attribute [instance] Hm96Leaf.group Hm96Leaf.finite Hm96Leaf.decidable

/-- **`LeafHides leaf δ`: the leaf is an hm96 leaf that hides**, up to δ a leaf. A named assumption about the hash,
    statistical and not computational: for a uniform salt, the pair (My(y), cs(y)) is within δ of (U, cs(y)) for a fresh
    uniform U on every event (`Claims.Hm96Hiding`). At hm96-sha512 it is the common-reference-string step
    `hash-derived-key`, that the pinned key is one of those hm96 §3's leftover-hash bound covers at δ = 2^-193; the form
    (`Hm96Leaf`) is a fact about hm96's definition. -/
def LeafHides {Digest : Type} (leaf : List Word → List Bool → Digest) (saltBits : ℕ) (δ : ℝ≥0∞) : Prop :=
  ∃ M : Hm96Leaf leaf saltBits, Claims.Hm96Hiding M.My M.cs δ

/-- `LeafHides` can hold: a leaf that reads neither its content nor its salt hides at δ = 0. A witness that the `Prop`
    is satisfiable, not a claim about SHA-512. -/
theorem leafHides_const {Digest : Type} (d : Digest) (saltBits : ℕ) : LeafHides (fun _ _ => d) saltBits 0 := by
  refine ⟨⟨Unit, Unit, fun _ => (), fun _ => (), fun _ => d, fun _ => (), fun _ _ => rfl⟩, fun E => ?_⟩
  simp only [Claims.PrENNReal, add_zero, Fintype.univ_unit, Finset.univ_product_univ.symm, Finset.sum_product,
    Finset.sum_singleton, Fintype.card_prod, Fintype.card_unit, one_mul]
  exact le_rfl

/-! ## The wide numbers are finite -/

/-- A wide number as its two words. -/
def Wide.equiv {A : Type} : Wide A ≃ A × A where
  toFun a := (a.c0, a.c1)
  invFun p := ⟨p.1, p.2⟩
  left_inv _ := rfl
  right_inv _ := rfl

instance instFintypeWide {A : Type} [Fintype A] : Fintype (Wide A) := Fintype.ofEquiv _ Wide.equiv.symm

instance instDecidableEqWide {A : Type} [DecidableEq A] : DecidableEq (Wide A) := Wide.equiv.decidableEq

/-! ## The windows are finite -/

section windows
variable {E : Type} [Fintype E] [DecidableEq E] {S : Constraints} {sl : MaskSlot} {saltBits : ℕ}

/-- A repetition's pads window as a product. -/
def PadsWindow.equiv {k : ℕ} : PadsWindow E k saltBits ≃ (Fin k → E) × (Fin innerPadding → E) × (Fin k → E) ×
    (Fin innerPadding → E) × (Fin (2 ^ innerDepth k) → Fin saltBits → Bool) × (Fin saltBits → Bool) where
  toFun p := (p.h, p.hPad, p.μ, p.μPad, p.salts, p.tauSalt)
  invFun p := ⟨p.1, p.2.1, p.2.2.1, p.2.2.2.1, p.2.2.2.2.1, p.2.2.2.2.2⟩
  left_inv _ := rfl
  right_inv _ := rfl

instance instFintypePadsWindow {k : ℕ} : Fintype (PadsWindow E k saltBits) := Fintype.ofEquiv _ PadsWindow.equiv.symm

/-- The prover's window as a product. -/
def Window.equiv : Window E S sl saltBits ≃ (Fin (maskedTapeLength saltBits S.m) → Bool) ×
    (Fin (2 ^ S.blocksLog * 2 ^ sl.log) → Bool) × (Fin extraLanes → Fin (2 ^ (hiddenLevel0 S.m).cols) → E) ×
    (Fin (2 ^ (hiddenLevel0 S.m).lanes + extraLanes) → Fin (hiddenLevel0 S.m).tPad → E) ×
    (Fin 2 → PadsWindow E (padCount S) saltBits) where
  toFun t := (t.salts, t.slot, t.extra, t.pad, t.pads)
  invFun t := ⟨t.1, t.2.1, t.2.2.1, t.2.2.2.1, t.2.2.2.2⟩
  left_inv _ := rfl
  right_inv _ := rfl

instance instFintypeWindow : Fintype (Window E S sl saltBits) := Fintype.ofEquiv _ Window.equiv.symm

instance instNonemptyWindow [Nonempty E] : Nonempty (Window E S sl saltBits) :=
  let e : E := Classical.ofNonempty
  ⟨⟨fun _ => false, fun _ => false, fun _ _ => e, fun _ _ => e,
    fun _ => ⟨fun _ => e, fun _ => e, fun _ => e, fun _ => e, fun _ _ => false, fun _ => false⟩⟩⟩

instance instNonemptySimWindow [Nonempty E] : Nonempty (SimWindow E S sl saltBits) :=
  let e : E := Classical.ofNonempty
  ⟨⟨Classical.ofNonempty, fun _ => ⟨fun _ => e, fun _ _ => e, e, e, fun _ => e, fun _ => e, fun _ _ => false,
    fun _ => false⟩⟩⟩

/-- One simulated repetition's fresh numbers as a product. -/
def SimRepetition.equiv : SimRepetition E S saltBits ≃ (Fin (padCount S) → E) × (Fin 2 → Fin 128 → E) × E × E ×
    (Fin (padCount S + innerPadding) → E) × (Fin (2 ^ innerDepth (padCount S)) → E) ×
    (Fin (2 ^ innerDepth (padCount S)) → Fin saltBits → Bool) × (Fin saltBits → Bool) where
  toFun f := (f.covered, f.slices, f.ρ, f.σ, f.y, f.columns, f.salts, f.tauSalt)
  invFun f := ⟨f.1, f.2.1, f.2.2.1, f.2.2.2.1, f.2.2.2.2.1, f.2.2.2.2.2.1, f.2.2.2.2.2.2.1, f.2.2.2.2.2.2.2⟩
  left_inv _ := rfl
  right_inv _ := rfl

instance instFintypeSimRepetition : Fintype (SimRepetition E S saltBits) :=
  Fintype.ofEquiv _ SimRepetition.equiv.symm

/-- The simulator's window as a product. -/
def SimWindow.equiv : SimWindow E S sl saltBits ≃ Window E S sl saltBits × (Fin 2 → SimRepetition E S saltBits) where
  toFun t := (t.dummy, t.reps)
  invFun t := ⟨t.1, t.2⟩
  left_inv _ := rfl
  right_inv _ := rfl

instance instFintypeSimWindow : Fintype (SimWindow E S sl saltBits) := Fintype.ofEquiv _ SimWindow.equiv.symm

end windows

/-! ## The links, stated

Each is a named statement that nothing yet proves, to be proved on its own. -/

section links
variable {F : Type} [Field F] [CharP F 2] [Extension F] [DecidableEq F] (lagrange : F → Fin 64 → F)
  (skip : SkipDomain F) (pinned : Fin 7 → F) (packing : Packing F) (ω : ℕ → F) (padding : F)
  {Digest : Type} [Inhabited Digest] (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
  (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (point : ℕ → F) (low : F → ℕ)

/-- The slot's bit that a table filled from `bits` holds at bit v of packed word x. -/
def slotBitAt (S : Constraints) (sl : MaskSlot) (bits : ℕ → Bool) (x v : ℕ) : Bool :=
  bits ((128 * x + v) / 2 ^ S.kLog * 2 ^ sl.log + ((128 * x + v) % 2 ^ S.kLog - sl.start))

/-- **Link 3: the ring switch's slices are affine in the slot's bits.** On a slot of whole words, every claim's slices of
    the table filled from `bits` are those of the table filled with zeros plus Σ_x eq(p, x)·(bit v of slot word x), x
    over the slot's words. -/
def SlicesAffine : Prop := ∀ (S : Constraints) (sl : MaskSlot) (z : Table S) (bits : ℕ → Bool)
  (cs : Fin S.claims → Claim F F S) (c : RingSwitchCoins F S) (k : Fin S.claims) (v : Fin 128), sl.Aligned S →
  (ringSwitch packing S (fillSlot sl bits z) cs c).2.slices k v =
    (ringSwitch packing S (fillSlot sl (fun _ => false) z) cs c).2.slices k v +
      ((sl.words S).map fun x => if slotBitAt S sl bits x v.val then eqAt (cs k).tail x else 0).sum

/-- **Link 4: the link claims' slices are public.** At a table satisfying constraints whose regions are of whole words
    and which do not read the slot, filled from any bits, the slices of every link claim are those of the public table
    filled from any other bits: the simulator's. -/
def LinkSlicesPublic : Prop := ∀ (S : Constraints) (sl : MaskSlot) (z : Table S) (bits bits' : ℕ → Bool)
  (points : LinkPoints F S) (ab cc : Claim F F S) (c : RingSwitchCoins F S) (i : Fin (2 * S.regions.length))
  (v : Fin 128), S.WholeWords → sl.Unread S → Satisfies S z →
  (ringSwitch packing S (fillSlot sl bits z) (gather ab cc (link S points)) c).2.slices (linkClaim S i) v =
    (ringSwitch packing S (fillSlot sl bits' (publicTable S)) (gather ab cc (link S points)) c).2.slices
      (linkClaim S i) v

variable {Op : ℕ → Type} {Blind : Type} {width : ℕ} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints)
  (encode : (s : DecidedStatement D commit) → Opening D (Blind := Blind) → Table (constraints s))
  (slot : DecidedStatement D commit → MaskSlot)

/-- **Link 13′: the simulator stops exactly where the honest prover does.** Under the session law's hypotheses (the
    pads' salts of `saltBits` bits among them), at
    coins of the deployed lengths, the simulator answers on every simulator tape exactly where the masked session
    answers. -/
def SimulateStops : Prop := ∀ s a (tape : MaskedTape F (constraints s)) (r : SimTape F (constraints s) saltBits)
  (c : MaskedSessionCoins F (constraints s)),
  Satisfies (constraints s) (encode s a) → (slot s).Unread (constraints s) →
  25 ≤ (constraints s).m → (constraints s).m ≤ 35 → c.Fit →
  (∀ r < 2, ((maskedWitness D commit constraints encode slot s a tape).repetition saltBits r).Salted saltBits) →
  (∀ r, (tape.pads r).Salted saltBits) →
  (simulate (Digest := Digest) lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low D commit
      constraints slot s r c).isSome =
    (maskedSession (Digest := Digest) D commit constraints encode slot lagrange skip pinned packing ω padding node leaf
      tauLeaf saltBits point low s a tape c).isSome

/-- **Link 13′ holds** (`SimulateStops`): both stop on the coins' own stop, and the honest masked prover's inner rows
    never fail under the relation (`masked_session_answers`). -/
theorem simulate_stops [DecidableEq Digest]
    (facts : ∀ z, SkipFacts lagrange skip.nodes z (skip.vanishing z) (skip.other z)) (fixed : ∀ i, pinned i ≠ 1)
    (pf : PackingFacts packing) :
    SimulateStops lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low D commit constraints encode
      slot := by
  intro s a tape r c hz hu h1 h2 hc hs hp
  cases h : c.stops packing pinned (slot s)
  · rw [masked_session_answers lagrange skip pinned facts fixed packing pf ω padding node leaf tauLeaf saltBits point low
      D commit constraints encode slot s a tape c hz hu h1 h2 hc.1 hc.2 hs hp h]
    simp only [simulate, h, Bool.false_eq_true, ite_false, Option.isSome_some]
  · simp only [simulate, maskedSession, h, ite_true, Option.isSome_none]

end links

end Constructions.FlockTyped
