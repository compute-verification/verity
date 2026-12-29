module

public import constructions.PearlPlus.Headline

/-! What is open, each item as a `Prop`, with what is proved toward it. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.PearlPlus
open Common Rounds Rounds.Execution Verity

/-- The only η at which every sample is within its sources of uniform, whatever the scheme:
    η = `sources.length`, at which the headline says nothing. η = 0 fails for every scheme once the
    prover may pick a total above the number of sources (`sample_not_uniform`, `Satisfiable.lean`);
    what η a concrete hash meets at the totals a prover lays out is not bounded here. -/
theorem within_all {Src : Type} (draw : Src → List Nat) (t : Nat) (sources : List Src) (W : Nat) :
    Within draw t sources W sources.length := within_iff.mpr fun _ =>
  Nat.le_trans (Nat.mul_le_mul_right _ List.countP_le_length) (Nat.le_add_left _ _)

/-- **Open: a collision of the commitment gives one of its hash**, by the reduction `f`: it returns a
    collision of the hash for every collision of the commitment. The library returns the commitment's
    (`findBreak`); the reduction is of the deployed functions, to SHA-512. -/
def BreakCollides (S : Scheme) (hash : List Nat → Nat) (f : Common.Opened S.opens → Option (HashCollision hash)) :
    Prop := ∀ c, (f c).isSome = true

/-- **Open: two sequences of declared roots with one salt give a collision of the hash**, by the reduction
    `g`. The library computes the salt from the declaration. -/
def SaltCollides (S : Scheme) (hash : List Nat → Nat)
    (g : (coin : Nat) → HashCollision (S.salt coin) → Option (HashCollision hash)) : Prop :=
  ∀ coin c, (g coin c).isSome = true

/-- The finder of the hash's break on two openings of tile u: `findBreak` through the reduction `f`. -/
def findHashBreak (S : Scheme) {hash : List Nat → Nat} (f : Common.Opened S.opens → Option (HashCollision hash))
    (roots : List Nat) (salt : Nat) (T : Ticket) (u : Nat) : Finder (TileOpening × TileOpening) (HashCollision hash) :=
  Finder.map (fun w => findBreak S roots salt T u w.1 w.2) f

/-- **`holds_binds`, down to the hash.** ONE pair of openings, under `BreakCollides`: they show the same
    rows, or `findHashBreak` returns a collision of the hash. -/
theorem holds_binds_hash {S : Scheme} {hash : List Nat → Nat}
    {f : Common.Opened S.opens → Option (HashCollision hash)} (reduces : BreakCollides S hash f)
    {roots : List Nat} {salt : Nat} {T : Ticket} {u : Nat} {o o' : TileOpening} {b b' : Bool}
    (h : Tile.Holds S roots salt T u o b) (h' : Tile.Holds S roots salt T u o' b') :
    (o.a.map (·.1) = o'.a.map (·.1) ∧ o.b.map (·.1) = o'.b.map (·.1) ∧ b = b') ∨
      Finder.Finds (findHashBreak S f roots salt T u) (o, o') :=
  (holds_binds h h').imp id fun found => by
    obtain ⟨c, hc⟩ := Option.isSome_iff_exists.mp found
    simp only [Finder.Finds, findHashBreak, Finder.map, hc, Option.bind_some]
    exact reduces c

/-- The toy scheme's reduction: the two values when their hashes agree, else the two paths. -/
def Toy.breakPair (c : Common.Opened Toy.scheme.opens) : Option (HashCollision Common.Toy.mix) :=
  if h : c.left ≠ c.right ∧ Common.Toy.mix c.left = Common.Toy.mix c.right then some (.mk _ _ h.1 h.2)
  else if h : c.leftOpening ≠ c.rightOpening ∧ Common.Toy.mix c.leftOpening = Common.Toy.mix c.rightOpening then
    some (.mk _ _ h.1 h.2)
  else none

attribute [local irreducible] Common.Toy.mix in
/-- Toward them: both hold of the toy scheme and its hash. -/
theorem Toy.breakCollides : BreakCollides Toy.scheme Common.Toy.mix Toy.breakPair := by
  rintro ⟨⟨_, root, i⟩, v, v', π, π', differ, h, h'⟩
  change (Common.Toy.mix π == root && π[i]? == some (Common.Toy.mix v)) = true at h
  change (Common.Toy.mix π' == root && π'[i]? == some (Common.Toy.mix v')) = true at h'
  simp only [Bool.and_eq_true, beq_iff_eq] at h h'
  unfold Toy.breakPair
  split
  · rfl
  · next no =>
    have ne : π ≠ π' := by
      rintro rfl
      exact no ⟨differ, Option.some.inj (h.2.symm.trans h'.2)⟩
    rw [dite_eq_left_of_eq_true (eq_true ⟨ne, h.1.trans h'.1.symm⟩)]
    rfl

attribute [local irreducible] Common.Toy.mix in
/-- The toy salt's reduction: the coin before each sequence of roots. -/
def Toy.saltPair (coin : Nat) (c : HashCollision (Toy.scheme.salt coin)) : Option (HashCollision Common.Toy.mix) :=
  some ⟨Common.Toy.mix (coin :: c.right), coin :: c.left, coin :: c.right, (), (), fun e => c.differ (List.cons.inj e).2,
    c.same, rfl⟩

theorem Toy.saltCollides : SaltCollides Toy.scheme Common.Toy.mix Toy.saltPair := fun _ _ => rfl

/-- The actual tree opens at each of its positions under its own domain. -/
def Scheme.Opens (S : Scheme) (domain : List Nat) (vs : List (List Nat)) : Prop :=
  ∀ i v, vs[i]? = some v → S.opens domain (S.commit vs) i v (S.path vs i) = true

/-- What an honest prover's work must satisfy to be served: its messages survive the wire, its operands
    are declared, the commitment opens what it commits, every tile's product is defined and keeps the
    rules, and the ticket has tickets. -/
structure Servable (S : Scheme) (w : Witness) (c1 : Message) : Prop where
  declaration : dec S.width (w.declaration S) = w.operands.map S.commit
  ticket : let c := S.salt (unword c1) (w.operands.map S.commit)
           let words := (w.ticket S c).words
           dec S.width (enc S.width words) = words
  openings : ∀ c2 : Message, ∀ os,
    let c := S.salt (unword c1) (w.operands.map S.commit)
    (picks S (w.ticket S c) (unword c2)).mapM (w.opening S c) = some os →
    let words := unframes (os.map TileOpening.words)
    dec S.width (enc S.width words) = words
  declared : ∀ call ∈ w.calls, call.1 < w.operands.length
  inputs : ∀ call g a b, (call, g, a, b) ∈ w.laid S →
    S.Opens (domainA (S.salt (unword c1) (w.operands.map S.commit)) call) a ∧ S.Opens (domainB call) b
  leaves : let roots := w.operands.map S.commit
           let c := S.salt (unword c1) roots
           S.Opens (domainT c (tiles S (w.ticket S c)).length roots) (w.leaves S c)
  inRange : ∀ c g a b, (c, g, a, b) ∈ w.laid S → (∀ i ∈ g.rows, i < a.length) ∧ ∀ j ∈ g.cols, j < b.length
  admissible : ∀ c g a b, (c, g, a, b) ∈ w.laid S →
    ∃ words, S.product (S.salt (unword c1) (w.operands.map S.commit))
      ⟨S.commit b, c.shape, g, rowsAt a g.rows, rowsAt b g.cols⟩ = some words ∧ S.rule c.shape g words = true
  ticketed : 0 < total S (w.ticket S (S.salt (unword c1) (w.operands.map S.commit)))

/-- **An honest run is accepted**, for every servable work and both challenges at their widths. Proved
    where the sample draws below the total (`complete`). -/
def Complete (S : Scheme) (saltBits sampleBits : Nat) : Prop :=
  ∀ (w : Witness) (c1 c2 : Message), c1.length = saltBits → c2.length = sampleBits → Servable S w c1 →
    verdict S saltBits sampleBits (honest S w) (w.declaration S) c1 c2 = some [true]

end Constructions.PearlPlus
