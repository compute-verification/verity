import PousVerifier.Merkle
import Proofs.Constructions.Binding
import Proofs.Flock.Bytes

/-!
# PoUS's tree path: `verifyPath` as a recursion, and that it binds its leaf digest

`verifyPath_eq` reads `PousVerifier.Merkle.verifyPath`, RFC 9162's inclusion check, as `climb`, a recursion over the path
whose left and right turns depend on the index and the leaf count alone. `climb_bind`: two runs from one index to one root
start at one digest, or the nodes' strings (`climbHashed`) hold an explicit SHA-512 collision.
-/

set_option autoImplicit false

namespace Verity.Constructions.Merkle

open PousVerifier.Merkle Properties.Certifier.Bytes

local instance : LawfulBEq ByteArray where
  eq_of_beq h := ByteArray.ext (beq_iff_eq.1 h)
  rfl {a} := by show (a.data == a.data) = true; exact beq_self_eq_true _

theorem append_inj {a b a' b' : ByteArray} (h : a ++ b = a' ++ b') (hs : a.size = a'.size) : a = a' ∧ b = b' := by
  have h' := congrArg bs h
  rw [bs_append, bs_append] at h'
  obtain ⟨h1, h2⟩ := split_bytes h' hs
  exact ⟨h1, bs_inj h2⟩

/-- One step up a path at `(fn, sn)` from `r` past the sibling `q`: the next `(fn, sn)` and the node's string. -/
def stepOf (fn sn : Nat) (r q : ByteArray) : Nat × Nat × ByteArray :=
  if fn % 2 = 1 ∨ fn = sn then
    let ab := if fn % 2 = 0 then strip (fn + 1) fn sn else (fn, sn)
    (ab.1 / 2, ab.2 / 2, ByteArray.mk #[1] ++ q ++ r)
  else (fn / 2, sn / 2, ByteArray.mk #[1] ++ r ++ q)

/-- `verifyPath`'s loop from `(fn, sn, r)`: the root it reaches, none where it fails. -/
def climb : Nat → Nat → ByteArray → List ByteArray → Option ByteArray
  | _, sn, r, [] => if sn = 0 then some r else none
  | fn, sn, r, q :: ps =>
    if q.size ≠ DIGEST ∨ sn = 0 then none
    else climb (stepOf fn sn r q).1 (stepOf fn sn r q).2.1 (Flock.Sha512.hash (stepOf fn sn r q).2.2) ps

/-- The nodes' strings that loop hashes. -/
def climbHashed : Nat → Nat → ByteArray → List ByteArray → ByteArray → Prop
  | _, _, _, [], _ => False
  | fn, sn, r, q :: ps, y => y = (stepOf fn sn r q).2.2 ∨
    climbHashed (stepOf fn sn r q).1 (stepOf fn sn r q).2.1 (Flock.Sha512.hash (stepOf fn sn r q).2.2) ps y

theorem pure_id {α : Type} (a : α) : (pure a : Id α) = a := rfl

/-- **`verifyPath` is `climb`**: the index is in the tree and the loop from the leaf reaches the root. -/
theorem verifyPath_eq (root : ByteArray) (n i : Nat) (leaf : ByteArray) (path : Array ByteArray) :
    verifyPath root n i leaf path = (decide (i < n) && climb i (n - 1) leaf path.toList == some root) := by
  unfold verifyPath
  simp only [Id.run]
  rw [← Array.forIn_toList]
  by_cases h : n ≤ i
  · simp [h, Nat.not_lt.2 h, pure_id]
  simp only [h, ↓reduceIte, Nat.not_le.1 h, decide_true, Bool.true_and]
  generalize i = fn, n - 1 = sn, leaf = r
  induction path.toList generalizing fn sn r with
  | nil =>
    simp only [List.forIn_nil, pure_bind, climb]
    by_cases h0 : sn = 0
    · subst h0; rfl
    · show (sn == 0 && r == root) = ((if sn = 0 then some r else none) == some root)
      simp [h0]
  | cons q ps ih =>
    simp only [List.forIn_cons, climb, bind_assoc]
    by_cases hq : q.size ≠ DIGEST ∨ sn = 0
    · have : (q.size != DIGEST || sn == 0) = true := by
        rcases hq with hq | hq <;> simp [hq]
      simp only [this, ↓reduceIte, pure_bind, hq]
      rfl
    · have : (q.size != DIGEST || sn == 0) = false := by
        simp only [not_or, not_not] at hq; simp [hq.1, hq.2]
      simp only [this, Bool.false_eq_true, ↓reduceIte, hq]
      rw [← ih]
      unfold stepOf
      by_cases h1 : fn % 2 = 1 ∨ fn = sn
      · have : (fn % 2 == 1 || fn == sn) = true := by rcases h1 with h1 | h1 <;> simp [h1]
        simp only [this, eq_true h1, ↓reduceIte]
        by_cases h2 : fn % 2 = 0
        · have h2' : (fn % 2 == 0) = true := by simp [h2]
          simp only [h2', eq_true h2, ↓reduceIte, pure_bind, node]
        · have h2' : (fn % 2 == 0) = false := by simp [h2]
          simp only [h2', eq_false h2, Bool.false_eq_true, ↓reduceIte, pure_bind, node]
      · have : (fn % 2 == 1 || fn == sn) = false := by
          simp only [not_or] at h1; simp [h1.1, h1.2]
        simp only [this, Bool.false_eq_true, ↓reduceIte, pure_bind, h1, node]

theorem stepOf_fst (fn sn : Nat) (r q r' q' : ByteArray) :
    (stepOf fn sn r q).1 = (stepOf fn sn r' q').1 ∧ (stepOf fn sn r q).2.1 = (stepOf fn sn r' q').2.1 := by
  unfold stepOf; split <;> exact ⟨rfl, rfl⟩

/-- A node's string names its children, of 64 bytes each. -/
theorem stepOf_inj {fn sn : Nat} {r q r' q' : ByteArray} (hr : r.size = 64) (hr' : r'.size = 64) (hq : q.size = 64)
    (hq' : q'.size = 64) (h : (stepOf fn sn r q).2.2 = (stepOf fn sn r' q').2.2) : r = r' := by
  unfold stepOf at h
  split at h
  · exact (append_inj h (by simp [ByteArray.size_append, hq, hq'])).2
  · exact (append_inj (append_inj h (by simp [ByteArray.size_append, hr, hr'])).1 rfl).2

/-- **The loop binds its start**: two runs from one `(fn, sn)` to one root start at one digest, or the nodes collide. -/
theorem climb_bind {R : ByteArray} : ∀ (ps ps' : List ByteArray) (fn sn : Nat) (r r' : ByteArray), r.size = 64 →
    r'.size = 64 → climb fn sn r ps = some R → climb fn sn r' ps' = some R →
      r = r' ∨ Collides (climbHashed fn sn r ps) (climbHashed fn sn r' ps')
  | [], [], fn, sn, r, r', _, _, h, h' => by
    unfold climb at h h'; split at h <;> simp_all
  | [], q' :: ps', fn, sn, r, r', _, _, h, h' => by
    unfold climb at h h'; split at h <;> simp_all
  | q :: ps, [], fn, sn, r, r', _, _, h, h' => by
    unfold climb at h h'; split at h' <;> simp_all
  | q :: ps, q' :: ps', fn, sn, r, r', hr, hr', h, h' => by
    unfold climb at h h'
    split at h; · cases h
    split at h'; · cases h'
    rename_i hq hq'
    have hq : q.size = 64 := by simp only [not_or, not_not] at hq; exact hq.1
    have hq' : q'.size = 64 := by simp only [not_or, not_not] at hq'; exact hq'.1
    obtain ⟨e1, e2⟩ := stepOf_fst fn sn r q r' q'
    rw [e1, e2] at h
    rcases climb_bind ps ps' _ _ _ _ (hash_size _) (hash_size _) h h' with e | b
    · rcases eq_or_collides (X := climbHashed fn sn r (q :: ps)) (Y := climbHashed fn sn r' (q' :: ps'))
        (.inl rfl) (.inl rfl) e with e | b
      · exact .inl (stepOf_inj hr hr' hq hq' e)
      · exact .inr b
    · refine .inr (b.mono (fun _ hy => .inr ?_) fun _ hy => .inr hy)
      rw [e1, e2]; exact hy

end Verity.Constructions.Merkle
