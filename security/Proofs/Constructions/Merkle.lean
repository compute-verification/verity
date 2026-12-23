import PousVerifier.Merkle
import Proofs.Constructions.Binding
import Proofs.Flock.Bytes
import Proofs.Properties.Pous.TimedAudit

/-!
# PoUS's tree path: `verifyPath` as a recursion, and that it binds its leaf digest

`verifyPath_eq` reads `PousVerifier.Merkle.verifyPath`, RFC 9162's inclusion check, as `climb`, a recursion over the path
whose left and right turns depend on the index and the leaf count alone. `climb_bind`: two runs from one index to one root
start at one digest, or the nodes' strings (`climbHashed`) hold an explicit SHA-512 collision.

`pathBinds`: a leaf on an accepted path to the root of the tree over `leaves` is the tree's leaf at its index, or one of
the tree's node strings (`nodeInputs`) and another node-shaped string collide. It reads the tree level by level: the
root of `n` leaves is the root of the `⌈n/2⌉` nodes that pair them, the last one carried up when `n` is odd
(`mth_levAt`), and each pairing is among the tree's node strings (`pair_mem`, `levAt_nodeInputs`). Each step of the
loop is one such level, or, where its node is the level's last and carried, the step of the level above
(`stepOf_promote`). `nodeInputs` and the two unfoldings it reads (`mth_node`, `nodeInputs_eq`) are PoUS's timed
audit's, the one place the tree's node strings are defined.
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

/-! ## A path binds its leaf -/

open PousVerifier.Properties (nodeInputs)
open PousVerifier.Properties.SecurityProofs (mth_node nodeInputs_eq)

/-- A string an inner node hashes: `0x01` and two digests of 64 bytes. -/
def NodeShaped (y : ByteArray) : Prop := ∃ l r : ByteArray, l.size = 64 ∧ r.size = 64 ∧ y = ByteArray.mk #[1] ++ l ++ r

/-- Leaf `x` of an array, empty past its end, as `mth` reads it. -/
def at_ (L : Array ByteArray) (x : Nat) : ByteArray := L[x]?.getD .empty

/-- The level above the `n` leaves of `L` from `lo`: node `j` pairs leaves `2j` and `2j + 1`, and the last is carried
up alone when `n` is odd. -/
def levAt (L : Array ByteArray) (lo n : Nat) : Array ByteArray :=
  Array.ofFn fun j : Fin ((n + 1) / 2) =>
    if 2 * j.val + 1 < n then node (at_ L (lo + 2 * j.val)) (at_ L (lo + 2 * j.val + 1)) else at_ L (lo + 2 * j.val)

theorem at_levAt {L : Array ByteArray} {lo n j : Nat} (hj : j < (n + 1) / 2) :
    at_ (levAt L lo n) j =
      if 2 * j + 1 < n then node (at_ L (lo + 2 * j)) (at_ L (lo + 2 * j + 1)) else at_ L (lo + 2 * j) := by
  simp [at_, levAt, hj]

theorem mth_one (L : Array ByteArray) (lo : Nat) : mth L lo 1 = at_ L lo := by
  rw [mth]; rfl

/-! ## The split -/

theorem split_two : PousVerifier.Merkle.split 2 = 1 := rfl

theorem split_eq_one {n : Nat} (h2 : 2 ≤ n) (h : PousVerifier.Merkle.split n = 1) : n = 2 := by
  unfold PousVerifier.Merkle.split at h
  have h0 : Nat.log2 (n - 1) = 0 := by
    rcases Nat.pow_eq_one.1 h with h' | h'
    · omega
    · exact h'
  have := (Nat.log2_eq_iff (by omega)).1 h0
  omega

/-- The split's facts above two leaves: a power of two, at least 2, strictly below `n`, at least half of it, and the
split of the level above is its half. -/
theorem split_facts {n : Nat} (h3 : 3 ≤ n) :
    2 ≤ PousVerifier.Merkle.split n ∧ PousVerifier.Merkle.split n % 2 = 0 ∧ PousVerifier.Merkle.split n < n ∧
      n ≤ 2 * PousVerifier.Merkle.split n ∧
      PousVerifier.Merkle.split ((n + 1) / 2) = PousVerifier.Merkle.split n / 2 := by
  have hne : n - 1 ≠ 0 := by omega
  obtain ⟨hlo, hhi⟩ := (Nat.log2_eq_iff hne).1 rfl
  generalize ht : Nat.log2 (n - 1) = t at hlo hhi
  have ht1 : 1 ≤ t := by
    rcases Nat.eq_zero_or_pos t with h | h
    · rw [h] at hhi; omega
    · exact h
  obtain ⟨u, rfl⟩ : ∃ u, t = u + 1 := ⟨t - 1, by omega⟩
  have hp : 2 ^ (u + 1) = 2 * 2 ^ u := by rw [Nat.pow_succ, Nat.mul_comm]
  have hp2 : 2 ^ (u + 1 + 1) = 2 * 2 ^ (u + 1) := by rw [Nat.pow_succ, Nat.mul_comm]
  have hu : 1 ≤ 2 ^ u := Nat.one_le_two_pow
  have hs : PousVerifier.Merkle.split n = 2 ^ (u + 1) := by unfold PousVerifier.Merkle.split; rw [ht]
  have hm : PousVerifier.Merkle.split ((n + 1) / 2) = 2 ^ u := by
    unfold PousVerifier.Merkle.split
    have : Nat.log2 ((n + 1) / 2 - 1) = u :=
      (Nat.log2_eq_iff (by omega)).2 ⟨by omega, by rw [Nat.pow_succ]; omega⟩
    rw [this]
  refine ⟨by omega, by rw [hs, hp]; omega, by omega, by omega, by rw [hm, hs, hp]; omega⟩

/-! ## Two trees read alike -/

theorem mth_congr : ∀ (m : Nat) (A B : Array ByteArray) (a b : Nat), 1 ≤ m →
    (∀ j < m, at_ A (a + j) = at_ B (b + j)) → mth A a m = mth B b m ∧ nodeInputs A a m = nodeInputs B b m := by
  intro m
  induction m using Nat.strong_induction_on with
  | _ m ih =>
  intro A B a b hm h
  by_cases h1 : m = 1
  · subst h1
    have e : ∀ (X : Array ByteArray) x, nodeInputs X x 1 = [] := fun X x => by rw [nodeInputs]; simp
    refine ⟨by rw [mth_one, mth_one]; simpa using h 0 (by omega), by rw [e, e]⟩
  · have hk := split_lt (n := m) (by omega)
    have hk0 := split_pos m
    obtain ⟨l1, l2⟩ := ih (PousVerifier.Merkle.split m) hk A B a b hk0 fun j hj => h j (by omega)
    obtain ⟨r1, r2⟩ := ih (m - PousVerifier.Merkle.split m) (by omega) A B (a + PousVerifier.Merkle.split m)
        (b + PousVerifier.Merkle.split m) (by omega) fun j hj => by
      have := h (PousVerifier.Merkle.split m + j) (by omega); rwa [← Nat.add_assoc, ← Nat.add_assoc] at this
    refine ⟨by rw [mth_node A a m (by omega), mth_node B b m (by omega), l1, r1], ?_⟩
    rw [nodeInputs_eq A a m (by omega), nodeInputs_eq B b m (by omega), l1, r1, l2, r2]

/-! ## A level -/

/-- **The root of `n` leaves is the root of the level above them.** -/
theorem mth_levAt : ∀ (n : Nat) (L : Array ByteArray) (lo : Nat), 1 ≤ n →
    mth L lo n = mth (levAt L lo n) 0 ((n + 1) / 2) := by
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
  intro L lo hn
  by_cases h1 : n = 1
  · subst h1
    rw [mth_one, mth_one, show (0 : Nat) = 0 + 0 from rfl, at_levAt (by omega)]
    simp
  by_cases h2 : n = 2
  · subst h2
    rw [mth_node L lo 2 le_rfl, split_two, mth_one, mth_one, show (2 + 1) / 2 = 1 from rfl, mth_one,
      at_levAt (by omega)]
    simp [node]
  obtain ⟨hk2, hke, hkn, hk2n, hks⟩ := split_facts (n := n) (by omega)
  set k := PousVerifier.Merkle.split n
  have hm2 : 2 ≤ (n + 1) / 2 := by omega
  rw [mth_node L lo n (by omega), mth_node (levAt L lo n) 0 ((n + 1) / 2) hm2, hks,
    ih k hkn L lo (by omega), ih (n - k) (by omega) L (lo + k) (by omega)]
  have hl := (mth_congr (k / 2) (levAt L lo n) (levAt L lo k) 0 0 (by omega) fun j hj => by
    rw [Nat.zero_add, at_levAt (by omega), at_levAt (by omega), ite_eq_left (by omega), ite_eq_left (by omega)]).1
  have hr := (mth_congr ((n - k + 1) / 2) (levAt L lo n) (levAt L (lo + k) (n - k)) (k / 2) 0 (by omega)
    fun j hj => by
      rw [Nat.zero_add, at_levAt (by omega), at_levAt (by omega)]
      have e1 : lo + 2 * (k / 2 + j) = lo + k + 2 * j := by omega
      rw [e1]
      by_cases hc : 2 * j + 1 < n - k
      · rw [ite_eq_left (by omega), ite_eq_left hc]
      · rw [ite_eq_right (by omega), ite_eq_right hc]).1
  rw [show (k + 1) / 2 = k / 2 by omega, show (n + 1) / 2 - k / 2 = (n - k + 1) / 2 by omega, Nat.zero_add, hl, hr]

/-- **Each pairing of a level is one of the tree's node strings.** -/
theorem pair_mem : ∀ (n : Nat) (L : Array ByteArray) (lo j : Nat), 2 * j + 1 < n →
    ByteArray.mk #[1] ++ at_ L (lo + 2 * j) ++ at_ L (lo + 2 * j + 1) ∈ nodeInputs L lo n := by
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
  intro L lo j hj
  by_cases h2 : n = 2
  · subst h2
    obtain rfl : j = 0 := by omega
    rw [nodeInputs_eq L lo 2 le_rfl, split_two, mth_one, mth_one]
    exact List.mem_cons_self
  obtain ⟨hk2, hke, hkn, hk2n, -⟩ := split_facts (n := n) (by omega)
  rw [nodeInputs_eq L lo n (by omega)]
  refine List.mem_cons_of_mem _ (List.mem_append.2 ?_)
  by_cases hl : 2 * j + 1 < PousVerifier.Merkle.split n
  · exact .inl (ih _ hkn L lo j hl)
  · right
    have := ih (n - PousVerifier.Merkle.split n) (by omega) L (lo + PousVerifier.Merkle.split n) (j - PousVerifier.Merkle.split n / 2) (by omega)
    rwa [show lo + PousVerifier.Merkle.split n + 2 * (j - PousVerifier.Merkle.split n / 2) = lo + 2 * j by omega] at this

/-- **The level's node strings are the tree's.** -/
theorem levAt_nodeInputs : ∀ (n : Nat) (L : Array ByteArray) (lo : Nat), 1 ≤ n →
    ∀ x ∈ nodeInputs (levAt L lo n) 0 ((n + 1) / 2), x ∈ nodeInputs L lo n := by
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
  intro L lo hn x hx
  by_cases hs : n ≤ 2
  · rw [nodeInputs] at hx
    simp only [show (n + 1) / 2 ≤ 1 by omega, ↓reduceDIte] at hx
    cases hx
  obtain ⟨hk2, hke, hkn, hk2n, hks⟩ := split_facts (n := n) (by omega)
  set k := PousVerifier.Merkle.split n with hk
  have hm2 : 2 ≤ (n + 1) / 2 := by omega
  have cl := mth_congr (k / 2) (levAt L lo n) (levAt L lo k) 0 0 (by omega) fun j hj => by
    rw [Nat.zero_add, at_levAt (by omega), at_levAt (by omega), ite_eq_left (by omega), ite_eq_left (by omega)]
  have cr := mth_congr ((n - k + 1) / 2) (levAt L lo n) (levAt L (lo + k) (n - k)) (k / 2) 0 (by omega)
    fun j hj => by
      rw [Nat.zero_add, at_levAt (by omega), at_levAt (by omega)]
      have e1 : lo + 2 * (k / 2 + j) = lo + k + 2 * j := by omega
      rw [e1]
      by_cases hc : 2 * j + 1 < n - k
      · rw [ite_eq_left (by omega), ite_eq_left hc]
      · rw [ite_eq_right (by omega), ite_eq_right hc]
  rw [nodeInputs_eq _ 0 _ hm2, hks, show (n + 1) / 2 - k / 2 = (n - k + 1) / 2 by omega, Nat.zero_add, cl.1, cl.2,
    cr.1, cr.2] at hx
  have ihk : ∀ x ∈ nodeInputs (levAt L lo k) 0 (k / 2), x ∈ nodeInputs L lo k := by
    have := ih k hkn L lo (by omega); rwa [show (k + 1) / 2 = k / 2 by omega] at this
  rw [nodeInputs_eq L lo n (by omega), ← hk, mth_levAt k L lo (by omega), mth_levAt (n - k) L (lo + k) (by omega),
    show (k + 1) / 2 = k / 2 by omega]
  rcases List.mem_cons.1 hx with rfl | hx
  · exact List.mem_cons_self
  refine List.mem_cons_of_mem _ (List.mem_append.2 ?_)
  rcases List.mem_append.1 hx with hx | hx
  · exact .inl (ihk x hx)
  · exact .inr (ih (n - k) (by omega) L (lo + k) (by omega) x hx)

/-! ## The loop's steps -/

theorem strip_fuel : ∀ (f g a : Nat), a < f → a < g → strip f a a = strip g a a
  | 0, _, _, h, _ => absurd h (Nat.not_lt_zero _)
  | _ + 1, 0, _, _, h => absurd h (Nat.not_lt_zero _)
  | f + 1, g + 1, a, hf, hg => by
    simp only [strip]
    split
    · rename_i hc
      simp only [Bool.and_eq_true, beq_iff_eq, bne_iff_ne, ne_eq] at hc
      exact strip_fuel f g (a / 2) (by omega) (by omega)
    · rfl

/-- **A node carried up is the step of the level above**: where the node is the last of its level and even, the
loop's step is the one it takes at the level above. -/
theorem stepOf_promote {fn : Nat} (r q : ByteArray) (he : fn % 2 = 0) (h2 : 2 ≤ fn) :
    stepOf fn fn r q = stepOf (fn / 2) (fn / 2) r q := by
  have hs : strip (fn + 1) fn fn = strip fn (fn / 2) (fn / 2) := by
    simp only [strip]; rw [ite_eq_left (by simp [he]; omega)]
  unfold stepOf
  simp only [or_true, ↓reduceIte, he]
  rw [hs]
  by_cases h' : fn / 2 % 2 = 0
  · rw [ite_eq_left h', strip_fuel fn (fn / 2 + 1) (fn / 2) (by omega) (by omega)]
  · rw [ite_eq_right h']
    obtain ⟨f, hf⟩ : ∃ f, fn = f + 1 := ⟨fn - 1, by omega⟩
    rw [hf]
    simp only [strip]
    rw [ite_eq_right (by simp [show (f + 1) / 2 % 2 ≠ 0 by rw [← hf]; exact h'])]

theorem levAt_size {cur : Array ByteArray} {sn : Nat} (hc : ∀ j ≤ sn, (at_ cur j).size = 64) :
    ∀ j ≤ sn / 2, (at_ (levAt cur 0 (sn + 1)) j).size = 64 := by
  intro j hj
  rw [at_levAt (by omega)]
  split
  · exact Properties.Certifier.Bytes.hash_size _
  · exact hc _ (by omega)

/-- **The loop binds its leaf, level by level.** -/
theorem climb_binds : ∀ (ps : List ByteArray) (cur : Array ByteArray) (fn sn : Nat) (r : ByteArray),
    (∀ j ≤ sn, (at_ cur j).size = 64) → r.size = 64 → fn ≤ sn → climb fn sn r ps = some (mth cur 0 (sn + 1)) →
      r = at_ cur fn ∨ Collides (· ∈ nodeInputs cur 0 (sn + 1)) NodeShaped := by
  intro ps
  induction ps with
  | nil =>
    intro cur fn sn r _ _ hf h
    unfold climb at h
    split at h
    · rename_i h0
      subst h0
      obtain rfl : fn = 0 := by omega
      left
      rw [mth_one] at h
      exact Option.some.inj h
    · cases h
  | cons q ps ih =>
    suffices H : ∀ sn (cur : Array ByteArray) fn (r : ByteArray), (∀ j ≤ sn, (at_ cur j).size = 64) → r.size = 64 →
        fn ≤ sn → sn ≠ 0 → q.size = 64 →
        climb (stepOf fn sn r q).1 (stepOf fn sn r q).2.1 (Flock.Sha512.hash (stepOf fn sn r q).2.2) ps =
          some (mth cur 0 (sn + 1)) →
        r = at_ cur fn ∨ Collides (· ∈ nodeInputs cur 0 (sn + 1)) NodeShaped by
      intro cur fn sn r hc hr hf h
      unfold climb at h
      split at h
      · cases h
      rename_i hq
      simp only [not_or, not_not] at hq
      exact H sn cur fn r hc hr hf hq.2 (by simpa [DIGEST] using hq.1) h
    intro sn
    induction sn using Nat.strong_induction_on with
    | _ sn ihs =>
    intro cur fn r hc hr hf hsn hq h
    have hm : mth cur 0 (sn + 1) = mth (levAt cur 0 (sn + 1)) 0 (sn / 2 + 1) := by
      rw [mth_levAt (sn + 1) cur 0 (by omega), show (sn + 1 + 1) / 2 = sn / 2 + 1 by omega]
    have hc' := levAt_size hc
    have hsub : ∀ x ∈ nodeInputs (levAt cur 0 (sn + 1)) 0 (sn / 2 + 1), x ∈ nodeInputs cur 0 (sn + 1) := by
      have := levAt_nodeInputs (sn + 1) cur 0 (by omega)
      rwa [show (sn + 1 + 1) / 2 = sn / 2 + 1 by omega] at this
    by_cases hC : fn = sn ∧ fn % 2 = 0
    · obtain ⟨rfl, he⟩ := hC
      rw [stepOf_promote r q he (by omega), hm] at h
      rcases ihs (fn / 2) (by omega) (levAt cur 0 (fn + 1)) (fn / 2) r hc' hr le_rfl (by omega) hq h with e | b
      · left
        rw [e, at_levAt (by omega), ite_eq_right (by omega), show 0 + 2 * (fn / 2) = fn by omega]
      · exact .inr (b.mono hsub fun _ h => h)
    · have hstep : stepOf fn sn r q = (fn / 2, sn / 2,
          if fn % 2 = 1 then ByteArray.mk #[1] ++ q ++ r else ByteArray.mk #[1] ++ r ++ q) := by
        unfold stepOf
        by_cases ho : fn % 2 = 1
        · rw [ite_eq_left (Or.inl ho), ite_eq_right (by omega), ite_eq_left ho]
        · rw [ite_eq_right (by omega), ite_eq_right ho]
      rw [hstep, hm] at h
      dsimp only at h
      rcases ih (levAt cur 0 (sn + 1)) (fn / 2) (sn / 2) _ hc' (Properties.Certifier.Bytes.hash_size _) (by omega) h
        with e | b
      · have hpair : 2 * (fn / 2) + 1 < sn + 1 := by omega
        rw [at_levAt (by omega), ite_eq_left hpair] at e
        unfold node at e
        have hA := hc (2 * (fn / 2)) (by omega)
        have hy : NodeShaped (if fn % 2 = 1 then ByteArray.mk #[1] ++ q ++ r else ByteArray.mk #[1] ++ r ++ q) := by
          split
          · exact ⟨q, r, hq, hr, rfl⟩
          · exact ⟨r, q, hr, hq, rfl⟩
        rcases eq_or_collides (X := (· ∈ nodeInputs cur 0 (sn + 1))) (Y := NodeShaped)
            (pair_mem (sn + 1) cur 0 (fn / 2) hpair) hy e.symm with e' | b
        · left
          by_cases ho : fn % 2 = 1
          · rw [ite_eq_left ho] at e'
            have := (append_inj e' (by simp [ByteArray.size_append, hA, hq])).2
            rw [← this, show 0 + 2 * (fn / 2) + 1 = fn by omega]
          · rw [ite_eq_right ho] at e'
            have h1 := (append_inj e' (by simp [ByteArray.size_append, hA, hr])).1
            have := (append_inj h1 rfl).2
            rw [← this, show 0 + 2 * (fn / 2) = fn by omega]
        · exact .inr b
      · exact .inr (b.mono hsub fun _ h => h)

/-- **A Merkle path binds its leaf**: a 64-byte leaf on a path `verifyPath` accepts to the root of RFC 6962's tree
over 64-byte `leaves` is the tree's leaf at its index, or one of the tree's node strings (`nodeInputs`) and another
node-shaped string have one SHA-512 digest. -/
theorem pathBinds (leaves : Array ByteArray) (i : Nat) (leaf : ByteArray) (path : Array ByteArray)
    (hw : ∀ k (hk : k < leaves.size), leaves[k].size = 64) (hl : leaf.size = 64)
    (hv : verifyPath (mth leaves 0 leaves.size) leaves.size i leaf path = true) :
    leaf = leaves[i]! ∨ Collides (· ∈ nodeInputs leaves 0 leaves.size) NodeShaped := by
  rw [verifyPath_eq] at hv
  simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hv
  obtain ⟨hi, hc⟩ := hv
  have hn : leaves.size - 1 + 1 = leaves.size := by omega
  have hc' : climb i (leaves.size - 1) leaf path.toList = some (mth leaves 0 (leaves.size - 1 + 1)) := by
    rw [hn]; exact hc
  have hsz : ∀ j ≤ leaves.size - 1, (at_ leaves j).size = 64 := fun j hj => by
    simp only [at_, Array.getElem?_eq_getElem (show j < leaves.size by omega), Option.getD_some]
    exact hw j (by omega)
  rcases climb_binds _ leaves i (leaves.size - 1) leaf hsz hl (by omega) hc' with e | b
  · left
    rw [e, at_, Array.getElem?_eq_getElem hi, Option.getD_some, getElem!_pos leaves i hi]
  · rw [hn] at b
    exact .inr b

end Verity.Constructions.Merkle
