import Proofs.Constructions.FlockTyped.SoundBounds

/-! (d) proved: a collision of an entry's opening returns a collision of the leaf or the node hash
(`merkle_binding`), and on a run whose root does not move with the coins every broken draw holds a colliding pair
of the fresh run and one rerun, so the broken draws number at most `BrokenPairs`' count (`broken_pairs_of_rooted`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Common

section merkle
variable {Digest : Type} [DecidableEq Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (saltBits : Nat)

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

/-- A verifying opening's path has the level's length and its leaf climbs to the cap's entry. -/
theorem opens_climb {cap : List Digest} {c d lanes pos : Nat} {row : List Word} {salt : List Bool}
    {path : List Digest} (h : opens node leaf saltBits cap c d lanes pos row salt path = true) :
    path.length = d - c ∧ cap[pos >>> (d - c)]? = some (climb node (leaf row salt) pos path) := by
  unfold opens at h
  simp only [Bool.and_eq_true, beq_iff_eq] at h
  obtain ⟨⟨⟨_, len⟩, _⟩, at_⟩ := h
  refine ⟨len, ?_⟩
  split at at_
  · rename_i e found
    rw [found, of_decide_eq_true at_]
  · cases at_

/-- **The Merkle break**: two different rows opening one cap, level and position return a collision of the leaf
    hash where their leaves agree, else of the node hash on the climb. -/
def merkleBreak (k : Collision (entryOpens node leaf saltBits)) :
    HashCollision (fun x : List Word × List Bool => leaf x.1 x.2) ⊕ HashCollision (fun x : Digest × Digest => node x.1 x.2) :=
  if h : leaf k.left k.leftOpening.1 = leaf k.right k.rightOpening.1 then
    .inl (HashCollision.mk (k.left, k.leftOpening.1) (k.right, k.rightOpening.1)
      (fun e => k.differ (congrArg Prod.fst e)) h)
  else
    have l := opens_climb node leaf saltBits k.opensLeft
    have r := opens_climb node leaf saltBits k.opensRight
    .inr (climbCollision node _ _ _ _ _ (l.1.trans r.1.symm) h (Option.some.inj (l.2.symm.trans r.2)))

/-- **(d) Merkle binding**, by the reduction `merkleBreak`. -/
theorem merkle_binding : MerkleBinding node leaf saltBits := ⟨merkleBreak node leaf saltBits⟩

end merkle

/-! ## (d) Broken, in pairs -/

open Classical in
theorem sum_ite {A : Type} (Q : A → Prop) (c : Nat) (l : List A) :
    (l.map fun a => if Q a then c else 0).sum = c * hits l Q := by
  induction l with
  | nil => simp [hits]
  | cons x l ih =>
    rw [List.map_cons, List.sum_cons, ih, hits.cons]
    by_cases q : Q x <;> simp [q, hits, Nat.mul_add]

open Classical in
/-- A sequence of n draws from xs with some entry in Q: at most n · |xs|^(n−1) · |Q ∩ xs|, by the entry. -/
theorem hits_seqs_any {A : Type} (xs : List A) (Q : A → Prop) : ∀ n : Nat,
    hits (seqs xs n) (fun k => ∃ a ∈ k, Q a) ≤ n * xs.length ^ (n - 1) * hits xs Q
  | 0 => by simp [seqs, vectors, hits]
  | n + 1 => by
    rw [seqs_succ, hits.flatMap]
    have each : ∀ a ∈ xs, hits ((seqs xs n).map (a :: ·)) (fun k => ∃ b ∈ k, Q b) ≤
        (if Q a then xs.length ^ n else 0) + n * xs.length ^ (n - 1) * hits xs Q := by
      intro a _
      rw [hits_map]
      by_cases q : Q a
      · simp only [q, ite_true]
        have : hits (seqs xs n) (fun k => ∃ b ∈ a :: k, Q b) ≤ (seqs xs n).length := List.countP_le_length
        rw [length_seqs] at this
        exact Nat.le_add_right_of_le this
      · simp only [q, ite_false, Nat.zero_add]
        refine (hits.mono _ fun k h => ?_).trans (hits_seqs_any xs Q n)
        obtain ⟨b, mem, qb⟩ := h
        rcases List.mem_cons.mp mem with rfl | mem
        · exact (q qb).elim
        · exact ⟨b, mem, qb⟩
    refine (sum_le _ each).trans ?_
    rw [sum_add, sum_const]
    rw [sum_ite, Nat.add_sub_cancel]
    cases n with
    | zero => simp
    | succ n => exact le_of_eq (by rw [Nat.add_sub_cancel]; ring)

section broken
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E]
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)
  (ω : Nat → E) {Digest : Type} [DecidableEq Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (saltBits : Nat) (low : E → Nat)

/-- A fold whose every step appends to the middle list keeps the list it starts from as a prefix. -/
theorem foldl_appends {α β γ δ : Type} (F : α × List δ × β → γ → α × List δ × β)
    (step : ∀ acc z, ∃ y, (F acc z).2.1 = acc.2.1 ++ y) :
    ∀ (l : List γ) (acc : α × List δ × β), ∃ y, (l.foldl F acc).2.1 = acc.2.1 ++ y
  | [], _ => ⟨[], (List.append_nil _).symm⟩
  | z :: l, acc => by
    obtain ⟨y, hy⟩ := step acc z
    obtain ⟨y', hy'⟩ := foldl_appends F step l (F acc z)
    exact ⟨y ++ y', by rw [List.foldl_cons, hy', hy, List.append_assoc]⟩

/-- Such a fold keeps the middle list's first entry. -/
theorem foldl_head {α β γ δ : Type} (F : α × List δ × β → γ → α × List δ × β)
    (step : ∀ acc z, ∃ y, (F acc z).2.1 = acc.2.1 ++ y) (l : List γ) (a : α) (d : δ) (rest : List δ) (b : β) :
    (l.foldl F (a, d :: rest, b)).2.1[0]? = some d := by
  obtain ⟨y, hy⟩ := foldl_appends F step l (a, d :: rest, b)
  rw [hy]; rfl

omit [DecidableEq Digest] in
/-- Pairs with their first entries mapped are the pairs of the mapped list. -/
theorem pairs_map {X X' Y : Type} (f : X → X') (xs : List X) (ys : List Y) :
    (Transfer.pairs xs ys).map (fun w => (f w.1, w.2)) = Transfer.pairs (xs.map f) ys := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [Transfer.pairs, List.flatMap_cons, List.map_append, List.map_map, List.map_cons] at ih ⊢
    rw [ih]; rfl

omit [DecidableEq Digest] in
/-- An entry is of the level its index names, with that level's parameters and cap. -/
theorem mem_entries {levels : List (Level × List Digest × List Nat)} {o : Openings Digest} {e : Entry Digest}
    (h : e ∈ entries levels o) : ∃ pos, levels[e.level]? = some (e.lv, e.cap, pos) := by
  unfold entries at h
  obtain ⟨⟨⟨lv, cap, pos⟩, l⟩, hz, he⟩ := List.mem_flatMap.mp h
  obtain ⟨⟨p, row, salt, path⟩, _, rfl⟩ := List.mem_map.mp he
  exact ⟨pos, List.mem_zipIdx_iff_getElem?.mp hz⟩

omit [DecidableEq Digest] in
/-- Level 0 of the opening's check is the schedule's first level under the cap it was given. -/
theorem checkFrom_zero {A : Type} [Sent E A] {pack : Word → E} {sch : List Level} {S : Constraints}
    {cap : List Digest} {b : Batched E A S} {r : OpeningResponse Digest A} {c : OpeningCoins E} {o : Openings Digest}
    {start : Carried E A} {x : Level × List Digest × List Nat}
    (h : (checkFrom ω pack low sch S cap b r c o start).2.2[0]? = some x) : sch[0]? = some x.1 ∧ x.2.1 = cap := by
  unfold checkFrom at h
  dsimp only at h
  obtain ⟨hs, hc⟩ := List.getElem?_zip_eq_some.mp h
  obtain ⟨hc, -⟩ := List.getElem?_zip_eq_some.mp hc
  rw [foldl_head _ fun acc z => ⟨_, rfl⟩] at hc
  exact ⟨hs, (Option.some.inj hc).symm⟩

omit [DecidableEq Digest] in
/-- A level-0 entry of a transcript is under the response's root, at the schedule's first level. -/
theorem level_zero_entry {S : Constraints} {t : RunTranscript (E := E) (Digest := Digest) S} {e : Entry Digest}
    (he : e ∈ sessionEntries lagrange skip pinned packing ω low S t) (h0 : e.level = 0) :
    ∃ m, t.2 = some m ∧ e.cap = m.root ∧ (schedule S.m)[0]? = some e.lv := by
  obtain ⟨c, _ | m⟩ := t
  · simp [sessionEntries, repEntries] at he
  · refine ⟨m, rfl, ?_⟩
    have : ∀ w, e ∈ repEntries lagrange skip pinned packing ω low S (c, some m) w →
        e.cap = m.root ∧ (schedule S.m)[0]? = some e.lv := by
      intro w hw
      obtain ⟨pos, hl⟩ := mem_entries hw
      rw [h0] at hl
      have := checkFrom_zero ω low hl
      exact ⟨this.2, this.1⟩
    rcases List.mem_append.mp he with h | h
    · exact this 0 h
    · exact this 1 h

/-- **A broken draw holds a colliding pair**: on a run whose root does not move with the coins, a broken draw's fresh
    run and one of its reruns collide at level 0 (`collide`). -/
theorem broken_collide {S : Constraints} (run : Run (E := E) (Digest := Digest) S)
    (rooted : ∀ c c' m m', run c = some m → run c' = some m' → m.root = m'.root) (c : SessionCoins E S)
    (k : List (SessionCoins E S))
    (h : Broken lagrange skip pinned packing ω node leaf saltBits low S (k.map fun c => (c, run c)) (c, run c)) :
    ∃ a ∈ k, (collide lagrange skip pinned packing ω node leaf saltBits low S false (c, run c) (a, run a)).isSome := by
  obtain ⟨e, he, h0, hop, r, hfill, hne⟩ := h
  unfold fill at hfill
  obtain ⟨e', hfind, rfl⟩ := Option.map_eq_some_iff.mp hfill
  have hpos := List.find?_some hfind
  obtain ⟨t, ht, he'⟩ := List.mem_flatMap.mp (List.mem_of_find?_eq_some hfind)
  obtain ⟨he', hsel⟩ := List.mem_filter.mp he'
  obtain ⟨a, ha, rfl⟩ := List.mem_map.mp ht
  refine ⟨a, ha, ?_⟩
  simp only [Bool.and_eq_true, beq_iff_eq] at hsel hpos
  obtain ⟨m, hm, hcap, hlv⟩ := level_zero_entry lagrange skip pinned packing ω low he h0
  obtain ⟨m', hm', hcap', hlv'⟩ := level_zero_entry lagrange skip pinned packing ω low he' hsel.1
  have cond : decide (e.level ≠ 0) = false ∧ e.level = e'.level ∧ e.cap = e'.cap ∧ e.lv = e'.lv ∧ e.pos = e'.pos :=
    ⟨by simp [h0], h0.trans hsel.1.symm, hcap.trans ((rooted _ _ _ _ hm hm').trans hcap'.symm),
      Option.some.inj (hlv.symm.trans hlv'), hpos.symm⟩
  unfold collide
  refine List.findSome?_isSome_iff.mpr ⟨e, he, List.findSome?_isSome_iff.mpr ⟨e', he', ?_⟩⟩
  split
  case isFalse no => exact (no cond).elim
  refine Collision.between_isSome (fun same => hne same.symm) hop ?_
  show entryOpens node leaf saltBits (e.cap, e.lv, e.pos) e'.row (e'.salt, e'.path)
  rw [cond.2.2.1, cond.2.2.2.1, cond.2.2.2.2]
  exact hsel.2

/-- **(d) Broken, in pairs**, on every prover whose run's root does not move with the coins: each broken draw is
    counted at a rerun whose pair with the fresh run collides (`broken_collide`), each such pair once per position of
    the rerun among `reruns` and per choice of the other reruns. -/
theorem broken_pairs_of_rooted (S : Constraints) {Prover : Type} (run : Prover → Run (E := E) (Digest := Digest) S)
    (points : List (LinkPoints E S)) (coins : List (RepetitionCoins E S)) (reruns : Nat)
    (rooted : ∀ P c c' m m', run P c = some m → run P c' = some m' → m.root = m'.root) :
    BrokenPairs lagrange skip pinned packing ω node leaf saltBits low S run points coins reruns := by
  intro P
  have draws : seededDraws points coins (seqs (sessions points coins) reruns) =
      Transfer.pairs (sessions points coins) (seqs (sessions points coins) reruns) := by
    unfold seededDraws sessions
    rw [← pairs_map]
  rw [draws]
  refine (hits.mono _ fun d h => broken_collide lagrange skip pinned packing ω node leaf saltBits low (run P)
    (rooted P) d.1 d.2 h).trans ?_
  unfold Transfer.pairs
  rw [hits.rows, hits.rows, ← sum_mul]
  exact sum_le _ fun x _ => hits_seqs_any (sessions points coins)
    (fun a => (collide lagrange skip pinned packing ω node leaf saltBits low S false (x, run P x) (a, run P a)).isSome)
    reruns

end broken

end Constructions.FlockTyped
