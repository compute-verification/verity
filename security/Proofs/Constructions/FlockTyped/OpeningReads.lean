import Proofs.Constructions.FlockTyped.FrontSound

/-! Where the opening's messages are read: a reader of fixed length reads its value from the messages it takes alone
(`Fixed`); so the opening's value, first message and levels below l are read from the messages before level l's lanes
(`readOpening_head`, `head_fixed`), and each lane message from its own (`readOpening_fold`, `listM_drop`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

section fixed
variable {X Y : Type}

/-- **A reader of k messages whose value they fix**: it takes exactly k, and two inputs agreeing on their first k give
    the same value where both read. -/
def Fixed (r : Replies X) (k : Nat) : Prop :=
  Takes r k ∧ ∀ ms ms' x x' rest rest', r ms = some (x, rest) → r ms' = some (x', rest') → ms.take k = ms'.take k →
    x = x'

theorem bind_of_reads {r : Replies X} {g : X → Replies Y} {ms ms' : List Message} {x : X} (h : r ms = some (x, ms')) :
    (r >>= g) ms = g x ms' := by
  simp [bind, StateT.bind, h]

theorem fixed_pure (x : X) : Fixed (pure x : Replies X) 0 :=
  ⟨takes_pure x, fun _ _ _ _ _ _ h h' _ => (pure_reads h).1.symm.trans (pure_reads h').1⟩

theorem fixed_next (f : Format X) : Fixed (Replies.next f) 1 := by
  refine ⟨takes_next f, fun ms ms' x x' rest rest' h h' same => ?_⟩
  obtain ⟨m, rfl, d⟩ := next_reads h
  obtain ⟨m', rfl, d'⟩ := next_reads h'
  simp only [List.take_succ_cons, List.take_zero, List.cons.injEq, and_true] at same
  subst same
  rw [d] at d'
  exact Option.some.inj d'

theorem fixed_bind {r : Replies X} {g : X → Replies Y} {a b : Nat} (hr : Fixed r a) (hg : ∀ x, Fixed (g x) b) :
    Fixed (r >>= g) (a + b) := by
  refine ⟨takes_bind hr.1 fun x => (hg x).1, fun ms ms' y y' rest rest' h h' same => ?_⟩
  obtain ⟨x, m₁, e₁, e₂⟩ := bind_reads h
  obtain ⟨x', m₁', e₁', e₂'⟩ := bind_reads h'
  have sa : ms.take a = ms'.take a := by
    have := congrArg (List.take a) same
    simpa [List.take_take] using this
  obtain rfl := hr.2 _ _ _ _ _ _ e₁ e₁' sa
  obtain ⟨-, rfl⟩ := hr.1 _ _ _ e₁
  obtain ⟨-, rfl⟩ := hr.1 _ _ _ e₁'
  refine (hg x).2 _ _ _ _ _ _ e₂ e₂' ?_
  have := congrArg (List.drop a) same
  rw [List.drop_take, List.drop_take] at this
  simpa using this

theorem fixed_listM {r : Replies X} {k : Nat} (h : Fixed r k) : ∀ n, Fixed (listM r n) (n * k)
  | 0 => by simpa [listM] using fixed_pure ([] : List X)
  | n + 1 => by
    rw [listM, show (n + 1) * k = k + (n * k + 0) by rw [Nat.succ_mul, Nat.add_zero, Nat.add_comm]]
    exact fixed_bind h fun _ => fixed_bind (fixed_listM h n) fun _ => fixed_pure _

theorem fixed_mapM {A : Type} (g : A → Replies X) (k : A → Nat) (h : ∀ a, Fixed (g a) (k a)) :
    ∀ xs : List A, Fixed (xs.mapM g) (xs.map k).sum
  | [] => by simpa using fixed_pure ([] : List X)
  | a :: xs => by
    rw [List.mapM_cons, List.map_cons, List.sum_cons, ← Nat.add_zero (List.map k xs).sum]
    exact fixed_bind (h a) fun _ => fixed_bind (fixed_mapM g k h xs) fun _ => fixed_pure _

theorem fixed_takes {r : Replies X} {k : Nat} (h : Fixed r k) : Takes r k := h.1

/-- The values a mapM reads, one an element. -/
theorem mapM_length {A : Type} (g : A → Replies X) : ∀ (xs : List A) (ms : List Message) (ys : List X)
    (rest : List Message), xs.mapM g ms = some (ys, rest) → ys.length = xs.length
  | [], ms, ys, rest, h => by
    obtain ⟨rfl, -⟩ := pure_reads (by simpa using h)
    rfl
  | a :: xs, ms, ys, rest, h => by
    rw [List.mapM_cons] at h
    obtain ⟨y, m₁, -, e₂⟩ := bind_reads h
    obtain ⟨ys', m₂, e₃, e₄⟩ := bind_reads e₂
    obtain ⟨rfl, -⟩ := pure_reads e₄
    simp [mapM_length g xs _ _ _ e₃]

/-- **n values read one a message from message p** are their messages'. -/
theorem listM_drop (f : Format X) (ms : List Message) : ∀ (n p : Nat) (v : List X) (rest : List Message),
    listM (Replies.next f) n (ms.drop p) = some (v, rest) →
      rest = ms.drop (p + n) ∧ v.length = n ∧ ∀ k < n, (ms[p + k]?).bind f.codec.decode = v[k]?
  | 0, p, v, rest, h => by
    obtain ⟨rfl, rfl⟩ := pure_reads (by simpa [listM] using h)
    exact ⟨rfl, rfl, fun k hk => absurd hk (Nat.not_lt_zero _)⟩
  | n + 1, p, v, rest, h => by
    rw [listM] at h
    obtain ⟨x, ms', e₁, e₂⟩ := bind_reads h
    obtain ⟨xs, ms'', e₃, e₄⟩ := bind_reads e₂
    obtain ⟨rfl, rfl⟩ := pure_reads e₄
    obtain ⟨rfl, d⟩ := next_drop e₁
    obtain ⟨rfl, len, ih⟩ := listM_drop f ms n (p + 1) xs ms'' e₃
    refine ⟨by rw [Nat.add_assoc, Nat.add_comm 1 n], by simp [len], fun k hk => ?_⟩
    cases k with
    | zero => simpa using d
    | succ k => simpa [Nat.add_assoc, Nat.add_comm 1] using ih k (by omega)

end fixed

section opening
variable {E Digest : Type} [OfNat E 0] (coin : Codec E) (numberBits : Nat) (digest : Codec Digest)
  (digestBits : Nat)
local notation "num" => Format.number coin numberBits

/-- The messages a level below the last takes: its lane messages, its close and two samples, and its batch. -/
def foldSends (m l : Nat) : Nat := lanesAt m l - 1 + 4

omit [OfNat E 0] in
theorem fixed_readFold (m l : Nat) :
    Fixed (readFold coin numberBits digest digestBits m l : Replies (Fold Digest E)) (foldSends m l) := by
  have h : Fixed (readFold coin numberBits digest digestBits m l : Replies (Fold Digest E))
      ((lanesAt m l - 1) * 1 + (1 + (1 + (1 + (1 + 0))))) := by
    unfold readFold
    refine fixed_bind (fixed_listM (fixed_next _) _) fun head => ?_
    refine fixed_bind (fixed_next _) fun tc => ?_
    rcases tc with ⟨tail, cap⟩
    exact fixed_bind (fixed_next _) fun _ => fixed_bind (fixed_next _) fun _ =>
      fixed_bind (fixed_next _) fun _ => fixed_pure _
  simpa [foldSends] using h

/-- Level l's first message, within the opening's: past its value, first message and the levels below. -/
def foldAt (m l : Nat) : Nat := 2 + ((List.range l).map (foldSends m)).sum

/-- The opening's value, first message and levels below l, read. -/
def readHead (m l : Nat) : Replies (E × Said E × List (Fold Digest E)) := do
  let value ← Replies.next num
  let first ← Replies.next (num).said
  let folds ← (List.range l).mapM (readFold coin numberBits digest digestBits m)
  pure (value, first, folds)

omit [OfNat E 0] in
/-- The opening's value and first message, then the levels in `ls`, read: a reader of fixed length. -/
theorem fixed_head (m : Nat) (ls : List Nat) :
    Fixed (do
      let value ← Replies.next num
      let first ← Replies.next (num).said
      let folds ← ls.mapM (readFold coin numberBits digest digestBits m)
      pure (value, first, folds) : Replies (E × Said E × List (Fold Digest E)))
      (1 + (1 + ((ls.map (foldSends m)).sum + 0))) :=
  fixed_bind (fixed_next _) fun value => fixed_bind (fixed_next _) fun first =>
    fixed_bind (fixed_mapM (readFold coin numberBits digest digestBits m) (foldSends m)
      (fixed_readFold coin numberBits digest digestBits m) ls) fun folds => fixed_pure (value, first, folds)

omit [OfNat E 0] in
theorem fixed_readHead (m l : Nat) :
    Fixed (readHead coin numberBits digest digestBits m l : Replies (E × Said E × List (Fold Digest E))) (foldAt m l) := by
  have h := fixed_head coin numberBits digest digestBits m (List.range l)
  unfold readHead foldAt
  simpa only [Nat.add_zero, ← Nat.add_assoc] using h

omit [OfNat E 0] in
/-- **The head of the opening, read**: its value, first message and levels below l are `readHead`'s, and level l
    below the last is read past them. -/
theorem readOpening_head (m l : Nat) (hl : l < levelsAt m) (ms rest : List Message) (o : OpeningResponse Digest E)
    (h : readOpening coin numberBits digest digestBits m ms = some (o, rest)) :
    (∃ rest', readHead coin numberBits digest digestBits m l ms = some ((o.value, o.first, o.folds.take l), rest') ∧
      rest' = ms.drop (foldAt m l)) ∧ o.folds.length = levelsAt m - 1 := by
  unfold readOpening at h
  obtain ⟨value, ms₁, e₁, h₁⟩ := bind_reads h
  obtain ⟨first, ms₂, e₂, h₂⟩ := bind_reads h₁
  obtain ⟨folds, ms₃, e₃, h₃⟩ := bind_reads h₂
  obtain ⟨head, ms₄, -, h₄⟩ := bind_reads h₃
  obtain ⟨tw, ms₅, -, h₅⟩ := bind_reads h₄
  obtain ⟨rfl, -⟩ := pure_reads h₅
  have len := mapM_length _ _ _ _ _ e₃
  simp only [List.length_range] at len
  refine ⟨?_, by simpa using len⟩
  rw [show levelsAt m - 1 = l + (levelsAt m - 1 - l) by omega, List.range_add, List.mapM_append] at e₃
  obtain ⟨a, ms₃', ea, eb⟩ := bind_reads e₃
  obtain ⟨b, ms₃'', -, ec⟩ := bind_reads eb
  obtain ⟨rfl, -⟩ := pure_reads ec
  have la := mapM_length _ _ _ _ _ ea
  simp only [List.length_range] at la
  refine ⟨ms₃', ?_, ?_⟩
  · simp only [List.take_left' la]
    unfold readHead
    rw [bind_of_reads e₁, bind_of_reads e₂, bind_of_reads ea]
    rfl
  · obtain ⟨-, rfl⟩ := (fixed_head coin numberBits digest digestBits m (List.range l)).1 ms _ ms₃'
      (by rw [bind_of_reads e₁, bind_of_reads e₂, bind_of_reads ea]; rfl)
    rw [foldAt]
    congr 1
    omega

omit [OfNat E 0] in
/-- A level's lane messages, read: its first `lanesAt − 1`, then the close's. -/
theorem readFold_head (m l : Nat) (ms rest : List Message) (f : Fold Digest E)
    (h : readFold coin numberBits digest digestBits m l ms = some (f, rest)) :
    ∃ head tail rest', listM (Replies.next (num).said) (lanesAt m l - 1) ms = some (head, rest') ∧
      f.rounds = head ++ tail := by
  unfold readFold at h
  obtain ⟨head, ms₁, e₁, h₁⟩ := bind_reads h
  obtain ⟨tc, ms₂, -, h₂⟩ := bind_reads h₁
  obtain ⟨_, ms₃, -, h₃⟩ := bind_reads h₂
  obtain ⟨_, ms₄, -, h₄⟩ := bind_reads h₃
  obtain ⟨_, ms₅, -, h₅⟩ := bind_reads h₄
  obtain ⟨rfl, -⟩ := pure_reads h₅
  exact ⟨head, tc.1, ms₁, e₁, rfl⟩

/-- **Where the opening's lanes are read**: level l below the last past `foldAt m l` messages, the last level's lane
    messages past every level below. -/
theorem readOpening_lanes (m : Nat) (ms rest : List Message) (o : OpeningResponse Digest E)
    (h : readOpening coin numberBits digest digestBits m ms = some (o, rest)) :
    (∀ l < levelsAt m - 1, ∃ rest', readFold coin numberBits digest digestBits m l (ms.drop (foldAt m l)) =
      some (o.folds.getD l ⟨[], [], [], (0, 0)⟩, rest')) ∧
    ∃ head tail rest', listM (Replies.next (num).said) (lanesAt m (levelsAt m - 1) - 1)
      (ms.drop (foldAt m (levelsAt m - 1))) = some (head, rest') ∧ o.last = head ++ tail := by
  unfold readOpening at h
  obtain ⟨value, ms₁, e₁, h₁⟩ := bind_reads h
  obtain ⟨first, ms₂, e₂, h₂⟩ := bind_reads h₁
  obtain ⟨folds, ms₃, e₃, h₃⟩ := bind_reads h₂
  obtain ⟨head, ms₄, e₄, h₄⟩ := bind_reads h₃
  obtain ⟨tw, ms₅, -, h₅⟩ := bind_reads h₄
  obtain ⟨rfl, -⟩ := pure_reads h₅
  obtain ⟨rfl, -⟩ := next_drop (p := 0) (by simpa using e₁)
  obtain ⟨rfl, -⟩ := next_drop e₂
  have mapTakes := fun (xs : List Nat) => (fixed_mapM (readFold coin numberBits digest digestBits m) (foldSends m)
    (fixed_readFold coin numberBits digest digestBits m) xs).1
  refine ⟨fun l hl => ?_, ?_⟩
  · have e₃' := e₃
    rw [show levelsAt m - 1 = l + ((levelsAt m - 1 - l - 1) + 1) by omega, List.range_add, List.mapM_append,
      List.range_succ_eq_map, List.map_cons, List.mapM_cons] at e₃'
    obtain ⟨a, msa, ea, eb⟩ := bind_reads e₃'
    obtain ⟨b, msb, eb₁, ec⟩ := bind_reads eb
    obtain ⟨rfl, -⟩ := pure_reads ec
    obtain ⟨y, msy, ey, ey'⟩ := bind_reads eb₁
    obtain ⟨b', msb', -, ey''⟩ := bind_reads ey'
    obtain ⟨rfl, -⟩ := pure_reads ey''
    have la := mapM_length _ _ _ _ _ ea
    simp only [List.length_range] at la
    obtain ⟨-, hsa⟩ := mapTakes _ _ _ _ ea
    have pos : msa = ms.drop (foldAt m l) := by
      rw [hsa, List.drop_drop]
      simp only [foldAt]
    rw [pos, Nat.add_zero] at ey
    have : (a ++ y :: b').getD l ⟨[], [], [], (0, 0)⟩ = y := by
      rw [List.getD_eq_getElem?_getD, List.getElem?_append_right (by omega), la, Nat.sub_self]; rfl
    exact ⟨msy, by rw [this]; exact ey⟩
  · obtain ⟨-, hs₃⟩ := mapTakes _ _ _ _ e₃
    refine ⟨head, tw.1, ms₄, ?_, rfl⟩
    have pos : ms₃ = ms.drop (foldAt m (levelsAt m - 1)) := by
      rw [hs₃, List.drop_drop]
      simp only [foldAt]
    rw [← pos]
    exact e₄

end opening

end Constructions.FlockTyped
