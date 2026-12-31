module

public import constructions.Common.Merkle
public import constructions.Common.Break

/-! Binding of a binary Merkle cap at a fixed position. The leaf input
can include a salt. Both paths are supplied by the caller. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.Common.Merkle

variable {Digest : Type} [DecidableEq Digest] (node : Digest → Digest → Digest)

/-- **The node collision on two climbs**: two different digests that climb paths of one length from one index to
    one digest give, at the first height where the two inputs differ and the outputs agree, that pair. -/
def climbCollision : (a b : Digest) → (idx : Nat) → (p q : List Digest) → p.length = q.length → a ≠ b →
    climb node a idx p = climb node b idx q → HashCollision (fun x : Digest × Digest => node x.1 x.2)
  | _, _, _, [], [], _, differ, same => (differ same).elim
  | _, _, _, [], _ :: _, len, _, _ => nomatch len
  | _, _, _, _ :: _, [], len, _, _ => nomatch len
  | a, b, idx, s :: p, t :: q, len, differ, same =>
    if hi : idx % 2 = 0 then
      if h : node a s = node b t then HashCollision.mk (a, s) (b, t) (fun e => differ (congrArg Prod.fst e)) h
      else climbCollision (node a s) (node b t) (idx / 2) p q (Nat.succ.inj len) h
        (by simpa only [climb, hi, ite_true] using same)
    else
      if h : node s a = node t b then HashCollision.mk (s, a) (t, b) (fun e => differ (congrArg Prod.snd e)) h
      else climbCollision (node s a) (node t b) (idx / 2) p q (Nat.succ.inj len) h
        (by simpa only [climb, hi, ite_false] using same)

/-- Two different authenticated inputs at one index yield the actual
inputs of a collision, either at the leaf or along the paths. -/
def hashCollision {A : Type} (leaf : A → Digest) {cap : List Digest} {k i : Nat}
    {x y : A} {p q : List Digest} (different : x ≠ y)
    (left : opensAt node cap k i (leaf x) p = true)
    (right : opensAt node cap k i (leaf y) q = true) :
    HashCollision leaf ⊕ HashCollision (fun z : Digest × Digest => node z.1 z.2) :=
  if h : leaf x = leaf y then .inl (HashCollision.mk x y different h)
  else by
    simp only [opensAt, Bool.and_eq_true, beq_iff_eq] at left right
    exact .inr (climbCollision node _ _ _ _ _ (left.1.trans right.1.symm) h
      (Option.some.inj (left.2.symm.trans right.2)))

end Constructions.Common.Merkle
