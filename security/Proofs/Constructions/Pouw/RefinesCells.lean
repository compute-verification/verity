import Proofs.Constructions.Pouw.Salt

/-!
# PoUW, a run's tiles as one list

The deployed check numbers a pass's tiles over its records in order (`Pass.tile?`, `Pass.offsets`), counts them
(`Pass.tileCount`, which `load` holds to the commitment's count) and weighs every pass's together (`tickets`). Here each
is read off one list, `cellsOf`: the tile at an id is the list's entry there (`enumerated`), the count is its length
(`load_count`, `tileCount_cells`), and the run's tickets are its passes' lists in order, ticket `u` naming the tile at
`slot u` (`tickets_ids`) with its `tileTickets` at the run's denominator (`tickets_weights`).
-/

set_option autoImplicit false

namespace Verity.Constructions.Pouw.Refines

open PouwCommit PouwVerifier.PearlPlus Properties.Pouw.PearlPlus Properties.Pouw.Commit
open Verity.Constructions.Pouw
open _root_.Pouw.PearlPlus.Sample (cells)

/-- The pass's tiles in the order of its records, each with its record and the record's place. -/
def cellsOf (p : Pass) : List ((UnitRecord × ℕ) × (List ℕ × List ℕ)) :=
  p.records.zipIdx.flatMap fun rp => (p.scheme.tiles rp.1.matmul.m rp.1.matmul.n).map (Prod.mk rp)

/-- A tile's tickets: its `ticketWeight` scaled to the denominator `den` (`tickets`' last step). -/
def tileTickets (r : UnitRecord) (den : ℕ) (rows cols : List ℕ) : ℕ :=
  (ticketWeight r rows cols).1 * (den / (ticketWeight r rows cols).2)

/-! ## The count -/

/-- **`load` holds a pass to its commitment's count of tiles** (`Load.lean`'s last refusal). -/
theorem load_count {coins : EpochCoins} {man : Lean.Json} {p : Pass} (h : load coins man = .ok p) :
    p.tileCount = p.count :=
  (load_ok h).count

/-- `Pass.tile?`'s loop as a recursion over the records with their places, from the id `b` the first one starts at. -/
def tileGo (G : UnitRecord → List (List ℕ × List ℕ)) (tid : ℕ) : List (UnitRecord × ℕ) → ℕ → Option (ℕ × List ℕ × List ℕ)
  | [], _ => none
  | x :: l, b => if tid < b + (G x.1).length then some (x.2, (G x.1)[tid - b]!.1, (G x.1)[tid - b]!.2)
      else tileGo G tid l (b + (G x.1).length)

theorem forIn_tileGo (s : Scheme) (tid : ℕ) : ∀ (L : List (UnitRecord × ℕ)) (b : ℕ),
    (forIn (m := Id) L ((none : Option (Option (ℕ × List ℕ × List ℕ))), b) fun x __s =>
      if tid < __s.2 + (s.tiles x.1.matmul.m x.1.matmul.n).length then
        pure (ForInStep.done (some (some (x.2, (s.tiles x.1.matmul.m x.1.matmul.n)[tid - __s.2]!.1,
          (s.tiles x.1.matmul.m x.1.matmul.n)[tid - __s.2]!.2)), __s.2))
      else pure (ForInStep.yield (none, __s.2 + (s.tiles x.1.matmul.m x.1.matmul.n).length))).1 =
      (tileGo (fun r => s.tiles r.matmul.m r.matmul.n) tid L b).map some
  | [], b => rfl
  | x :: L, b => by
    rw [List.forIn_cons]
    by_cases h : tid < b + (s.tiles x.1.matmul.m x.1.matmul.n).length
    · simp [h, tileGo]; rfl
    · simp only [h, ite_false, tileGo]
      exact forIn_tileGo s tid L _

theorem tile?_tileGo (p : Pass) (tid : ℕ) : p.tile? tid = tileGo (fun r => p.scheme.tiles r.matmul.m r.matmul.n) tid p.records.zipIdx 0 := by
  unfold Pass.tile?
  simp only [Id.run]
  generalize hF : forIn (m := Id) p.records.zipIdx ((none : Option (Option (ℕ × List ℕ × List ℕ))), 0) _ = F
  have hg := forIn_tileGo p.scheme tid p.records.zipIdx 0
  rw [hF] at hg
  rcases F with ⟨a, c⟩
  simp only at hg
  subst hg
  cases tileGo _ _ _ _ <;> rfl

/-- The tiles of records with their places, in order, each with its record and place. -/
def cellsAt (G : UnitRecord → List (List ℕ × List ℕ)) (L : List (UnitRecord × ℕ)) :
    List ((UnitRecord × ℕ) × (List ℕ × List ℕ)) :=
  L.flatMap fun rp => (G rp.1).map (Prod.mk rp)

/-- The deployed walk from `b` finds the tile at place `tid - b` of the records' tiles, with its record's place. -/
theorem tileGo_cells (G : UnitRecord → List (List ℕ × List ℕ)) (tid : ℕ) : ∀ (L : List (UnitRecord × ℕ)) (b : ℕ),
    b ≤ tid → tileGo G tid L b = ((cellsAt G L)[tid - b]?).map fun c => (c.1.2, c.2)
  | [], _, _ => by simp [tileGo, cellsAt]
  | x :: L, b, le => by
    unfold tileGo
    rw [cellsAt, List.flatMap_cons]
    by_cases lt : tid < b + (G x.1).length
    · have i : tid - b < (G x.1).length := by omega
      rw [ite_eq_left lt, List.getElem?_append_left (by simpa using i), List.getElem?_map, List.getElem?_eq_getElem i,
        getElem!_pos (G x.1) (tid - b) i]
      rfl
    · rw [ite_eq_right lt, tileGo_cells G tid L _ (by omega), List.getElem?_append_right (by simp; omega), List.length_map,
        show tid - b - (G x.1).length = tid - (b + (G x.1).length) by omega]
      rfl

theorem cellsAt_zipIdx (p : Pass) :
    cellsAt (fun r => p.scheme.tiles r.matmul.m r.matmul.n) p.records.zipIdx = cellsOf p := rfl

/-- The tile `tile?` gives at an id is the one at that place among the pass's tiles in the order of its records. -/
theorem tile?_cells (p : Pass) (tid : ℕ) : p.tile? tid = ((cellsOf p)[tid]?).map fun c => (c.1.2, c.2) := by
  rw [tile?_tileGo, tileGo_cells _ _ _ _ (Nat.zero_le _), Nat.sub_zero, cellsAt_zipIdx]

/-- **The deployed enumeration.** The tile `tile?` gives at an id is of the record at its place. -/
def Enumerated (p : Pass) : Prop :=
  ∀ tid pos rows cols, p.tile? tid = some (pos, rows, cols) →
    (cellsOf p)[tid]? = some ((p.records[pos]!, pos), (rows, cols))

theorem enumerated (p : Pass) : Enumerated p := by
  intro tid pos rows cols h
  rw [tile?_cells] at h
  obtain ⟨⟨⟨r, _⟩, _⟩, e, h⟩ := Option.map_eq_some_iff.1 h
  cases h
  have mem := List.mem_of_getElem? e
  simp only [cellsOf, List.mem_flatMap, List.mem_map, Prod.exists, Prod.mk.injEq] at mem
  obtain ⟨_, _, mem, _, _, _, ⟨rfl, rfl⟩, _⟩ := mem
  rw [e, getElem!_def, List.mem_zipIdx_iff_getElem?.mp mem]

/-- The record a tile of `tile?` belongs to is one of the pass's. -/
theorem tile?_mem {p : Pass} {tid pos : ℕ} {rows cols : List ℕ} (h : p.tile? tid = some (pos, rows, cols)) :
    p.records[pos]! ∈ p.records := by
  have mem := List.mem_of_getElem? (enumerated p _ _ _ _ h)
  simp only [cellsOf, List.mem_flatMap, List.mem_map, Prod.exists, Prod.mk.injEq] at mem
  obtain ⟨_, _, mem, _, _, _, ⟨rfl, rfl⟩, _⟩ := mem
  exact List.mem_of_getElem? (List.mem_zipIdx_iff_getElem?.mp mem)

theorem tileCount_cells (p : Pass) : (cellsOf p).length = p.tileCount := by
  rw [Pass.tileCount, _root_.Pouw.PearlPlus.Bridge.NoiseProofs.foldl_add, cellsOf, List.length_flatMap]
  simp only [List.length_map, Nat.zero_add]
  rw [show (fun a : UnitRecord × ℕ => (p.scheme.tiles a.1.matmul.m a.1.matmul.n).length) =
    (fun r => (p.scheme.tiles r.matmul.m r.matmul.n).length) ∘ Prod.fst from rfl, ← List.map_map, List.zipIdx_map_fst]


/-! ## The run's tiles as one list -/

/-- A place in a sequence of blocks of the given lengths: the block and the place in it. -/
def locate : List ℕ → ℕ → Option (ℕ × ℕ)
  | [], _ => none
  | n :: ns, u => if u < n then some (0, u) else (locate ns (u - n)).map fun x => (x.1 + 1, x.2)

theorem getElem?_flatMap_locate {α β : Type} (f : α → List β) : ∀ (L : List α) (u : ℕ),
    (L.flatMap f)[u]? = (locate (L.map fun a => (f a).length) u).bind fun x => L[x.1]?.bind fun a => (f a)[x.2]?
  | [], _ => rfl
  | a :: L, u => by
    rw [List.flatMap_cons, List.map_cons, locate]
    by_cases h : u < (f a).length
    · rw [List.getElem?_append_left h, ite_eq_left h]
      simp
    · rw [List.getElem?_append_right (by omega), ite_eq_right h, getElem?_flatMap_locate f L]
      cases locate (L.map fun a => (f a).length) (u - (f a).length) <;> simp

theorem getElem?_ids {α : Type} (g : α → ℕ) : ∀ (L : List α) (k u : ℕ),
    ((L.zipIdx k).flatMap fun x => (List.range (g x.1)).map (Prod.mk x.2))[u]? =
      (locate (L.map g) u).map fun x => (x.1 + k, x.2)
  | [], _, _ => rfl
  | a :: L, k, u => by
    rw [List.zipIdx_cons, List.flatMap_cons, List.map_cons, locate]
    by_cases h : u < g a
    · rw [List.getElem?_append_left (by simpa using h), ite_eq_left h]
      simp [h]
    · rw [List.getElem?_append_right (by simp; omega), ite_eq_right h, List.length_map, List.length_range,
        getElem?_ids g L (k + 1), Option.map_map]
      congr 1
      funext x
      simp only [Function.comp_def, Prod.mk.injEq, and_true]
      omega

theorem locate_lt : ∀ (ns : List ℕ) (u : ℕ) (x : ℕ × ℕ), locate ns u = some x → ∃ n, ns[x.1]? = some n ∧ x.2 < n
  | [], _, _, h => by cases h
  | n :: ns, u, x, h => by
    unfold locate at h
    by_cases lt : u < n
    · rw [ite_eq_left lt] at h
      cases h
      exact ⟨n, rfl, lt⟩
    · rw [ite_eq_right lt] at h
      obtain ⟨y, hy, rfl⟩ := Option.map_eq_some_iff.1 h
      obtain ⟨m, hm, l⟩ := locate_lt ns _ y hy
      exact ⟨m, by simpa using hm, l⟩

/-- The run's tile at a place among every pass's tiles in order: its pass and its id in the pass. -/
def slot (ps : List Pass) (u : ℕ) : Option (ℕ × ℕ) := locate (ps.map fun p => (cellsOf p).length) u

/-! ## The run's tickets -/

/-- The running sums from `s` before each entry. -/
def sumsFrom {α : Type} (len : α → ℕ) : List α → ℕ → List ℕ
  | [], _ => []
  | r :: rs, s => s :: sumsFrom len rs (s + len r)

theorem foldl_offsets {α : Type} (len : α → ℕ) : ∀ (rs : List α) (l : List ℕ) (s : ℕ),
    (rs.foldl (fun (acc : List ℕ × ℕ) r => (acc.1 ++ [acc.2], acc.2 + len r)) (l, s)).1 = l ++ sumsFrom len rs s
  | [], l, s => by simp [sumsFrom]
  | r :: rs, l, s => by rw [List.foldl_cons, foldl_offsets len rs, sumsFrom]; simp

theorem ids_range {α β : Type} (G : α → List β) (O : List ℕ) : ∀ (rs : List α) (l0 : List ℕ) (s : ℕ),
    O = l0 ++ sumsFrom (fun r => (G r).length) rs s →
    ((rs.zipIdx l0.length).flatMap fun rp => (G rp.1).zipIdx.map fun cx => O[rp.2]! + cx.2) =
      List.range' s (rs.map fun r => (G r).length).sum
  | [], _, _, _ => by simp
  | r :: rs, l0, s, hO => by
    rw [List.zipIdx_cons, List.flatMap_cons, List.map_cons, List.sum_cons]
    have head : O[l0.length]! = s := by rw [hO, sumsFrom]; simp
    have ih := ids_range G O rs (l0 ++ [s]) (s + (G r).length) (by rw [hO, sumsFrom]; simp)
    rw [List.length_append, List.length_singleton] at ih
    rw [ih, head]
    rw [show (fun cx : β × ℕ => s + cx.2) = (s + ·) ∘ Prod.snd from rfl, ← List.map_map, List.zipIdx_map_snd,
      List.map_add_range', Nat.add_zero, List.range'_append_1]

theorem sum_lengths (p : Pass) :
    (p.records.map fun r => (p.scheme.tiles r.matmul.m r.matmul.n).length).sum = (cellsOf p).length := by
  rw [tileCount_cells, Pass.tileCount, _root_.Pouw.PearlPlus.Bridge.NoiseProofs.foldl_add, Nat.zero_add]

/-- **The run's tickets name its tiles in order**: pass by pass, each pass's tiles by their ids. -/
theorem tickets_fst (ps : List Pass) :
    (tickets ps).map (·.1) = ps.zipIdx.flatMap fun x => (List.range (cellsOf x.1).length).map (Prod.mk x.2) := by
  rw [tickets_eq', cells]
  simp only [List.map_flatMap, List.map_map]
  refine List.flatMap_congr fun x _ => ?_
  have ids := ids_range (fun r : UnitRecord => x.1.scheme.tiles r.matmul.m r.matmul.n) x.1.offsets x.1.records [] 0
    (by rw [Pass.offsets, foldl_offsets])
  rw [List.range_eq_range', ← sum_lengths, ← ids]
  simp only [List.map_flatMap, List.map_map, List.length_nil]
  rfl

/-- **Ticket `u` of the run names the tile at `slot u`.** -/
theorem tickets_ids (ps : List Pass) (u : ℕ) (h : u < (tickets ps).length) :
    some ((tickets ps)[u]).1 = slot ps u := by
  have e := congrArg (·[u]?) (tickets_fst ps)
  simp only [List.getElem?_map, List.getElem?_eq_getElem h, Option.map_some] at e
  rw [e, getElem?_ids (fun p => (cellsOf p).length) ps 0 u, slot]
  cases locate _ u <;> rfl

private theorem flatMap_zipIdx_fst {β : Type} (ps : List Pass) (f : Pass → List β) :
    (ps.zipIdx.flatMap fun x => f x.1) = ps.flatMap f := by
  rw [← List.flatMap_map Prod.fst f ps.zipIdx, List.zipIdx_map_fst]

/-- **The run's tickets are its tiles' `tileTickets`** at the run's denominator, in order. -/
theorem tickets_weights (ps : List Pass) :
    (tickets ps).map (·.2) = ps.flatMap fun p => (cellsOf p).map fun x => tileTickets x.1.1 (ticketDen ps) x.2.1 x.2.2 := by
  rw [tickets_eq', cells, ← flatMap_zipIdx_fst]
  simp only [List.map_flatMap, List.map_map, cellsOf]
  refine List.flatMap_congr fun x _ => List.flatMap_congr fun a _ => ?_
  show List.map ((fun rc : List ℕ × List ℕ => tileTickets a.1 (ticketDen ps) rc.1 rc.2) ∘ Prod.fst) _ =
    List.map (fun rc : List ℕ × List ℕ => tileTickets a.1 (ticketDen ps) rc.1 rc.2) _
  rw [← List.map_map, List.zipIdx_map_fst]

end Verity.Constructions.Pouw.Refines
