module

public import Proofs.Properties.Pouw.PearlPlus.Tie

/-!
# PoUW, a run's tiles as one list

The deployed check numbers a pass's tiles over its records in order (`Pass.tile?`, `Pass.offsets`), counts them
(`Pass.tileCount`) and weighs every pass's together (`tickets`). Here each
is read off one list, `cellsOf`: the tile at an id is the list's entry there (`enumerated`), the count is its length
(`tileCount_cells`), and the run's tickets are its passes' lists in order, ticket `u` naming the tile at
`slot u` (`tickets_ids`) with its `tileTickets` at the run's denominator (`tickets_weights`).
-/

@[expose] public section

set_option autoImplicit false

namespace Verity.Constructions.PearlPlus.Refines

open PouwCommit PouwVerifier.PearlPlus Properties.Pouw.PearlPlus
open Verity.Constructions.PearlPlus
open _root_.Pouw.PearlPlus.Sample (cells tileLoop tileLoop_cons grid before before_zero before_succ offsets_get)

/-- The pass's tiles in the order of its records, each with its record and the record's place. -/
def cellsOf (p : Pass) : List ((UnitRecord × ℕ) × (List ℕ × List ℕ)) :=
  p.records.zipIdx.flatMap fun rp => (p.scheme.tiles rp.1.matmul.m rp.1.matmul.n).map (Prod.mk rp)

/-- A tile's tickets: its `ticketWeight` scaled to the denominator `den` (`tickets`' last step). -/
def tileTickets (r : UnitRecord) (den : ℕ) (rows cols : List ℕ) : ℕ :=
  (ticketWeight r rows cols).1 * (den / (ticketWeight r rows cols).2)

/-! ## The tiles by their ids, and their count -/

/-- `Pass.tile?`'s loop from the id `b` the first record starts at reads the records' tiles as one list. -/
theorem tileLoop_cells (s : Scheme) (tid : ℕ) : ∀ (L : List (UnitRecord × ℕ)) (b : ℕ), b ≤ tid →
    tileLoop s tid L b =
      (L.flatMap fun rp => (s.tiles rp.1.matmul.m rp.1.matmul.n).map (Prod.mk rp))[tid - b]?.map fun x => (x.1.2, x.2)
  | [], _, _ => rfl
  | (r, pos) :: L, b, le => by
    rw [tileLoop_cons, List.flatMap_cons]
    split
    · rename_i lt
      have i : tid - b < (s.tiles r.matmul.m r.matmul.n).length := by omega
      rw [List.getElem?_append_left (by simpa using i)]
      simp [i]
    · rw [List.getElem?_append_right (by simp; omega), List.length_map, tileLoop_cells s tid L _ (by omega), Nat.sub_add_eq]

/-- **The deployed enumeration.** The tile `tile?` gives at an id is the one at that place among the pass's tiles in
the order of its records. -/
theorem tile?_cells (p : Pass) (tid : ℕ) : p.tile? tid = (cellsOf p)[tid]?.map fun x => (x.1.2, x.2) :=
  tileLoop_cells p.scheme tid p.records.zipIdx 0 (Nat.zero_le _)

theorem enumerated (p : Pass) (tid pos : ℕ) (rows cols : List ℕ) (h : p.tile? tid = some (pos, rows, cols)) :
    (cellsOf p)[tid]? = some ((p.records[pos]!, pos), (rows, cols)) := by
  rw [tile?_cells] at h
  obtain ⟨⟨⟨r, _⟩, _⟩, hx, e⟩ := Option.map_eq_some_iff.1 h
  cases e
  obtain ⟨rp, hr, e⟩ := List.mem_flatMap.1 (List.mem_of_getElem? hx)
  obtain ⟨_, -, e⟩ := List.mem_map.1 e
  cases e
  rw [hx, getElem!_def, List.mem_zipIdx_iff_getElem?.1 hr]

theorem tile?_lt {p : Pass} {tid pos : ℕ} {rows cols : List ℕ} (h : p.tile? tid = some (pos, rows, cols)) :
    tid < (cellsOf p).length :=
  (List.getElem?_eq_some_iff.1 (enumerated p tid pos rows cols h)).1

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

theorem locate_sum : ∀ (ns : List ℕ) (j n t : ℕ), ns[j]? = some n → t < n → locate ns ((ns.take j).sum + t) = some (j, t)
  | [], _, _, _, h, _ => by cases h
  | m :: ns, 0, n, t, h, lt => by
    cases h
    simp [locate, lt]
  | m :: ns, j + 1, n, t, h, lt => by
    simp only [List.getElem?_cons_succ] at h
    rw [List.take_succ_cons, List.sum_cons, locate, ite_eq_right (by omega),
      show m + (ns.take j).sum + t - m = (ns.take j).sum + t by omega, locate_sum ns j n t h lt]
    rfl

/-- The run's tile at a place among every pass's tiles in order: its pass and its id in the pass. -/
def slot (ps : List Pass) (u : ℕ) : Option (ℕ × ℕ) := locate (ps.map fun p => (cellsOf p).length) u

/-- Every tile of a pass has a place among the ticket's tiles. -/
theorem slot_of {ps : List Pass} {j tid : ℕ} {p : Pass} (hp : ps[j]? = some p) (lt : tid < (cellsOf p).length) :
    ∃ u, slot ps u = some (j, tid) :=
  ⟨((ps.map fun p => (cellsOf p).length).take j).sum + tid,
    locate_sum _ j _ tid (by rw [List.getElem?_map, hp]; rfl) lt⟩

/-! ## The run's tickets -/

/-- Records' tiles, numbered from the offsets `O` lists, are numbered in order. -/
theorem ids_range (s : Scheme) (O : List ℕ) : ∀ (rs : List UnitRecord) (k b : ℕ),
    (∀ j < rs.length, O[k + j]! = b + before s rs j) →
    ((rs.zipIdx k).flatMap fun rp => (grid s rp.1).zipIdx.map fun cx => O[rp.2]! + cx.2) =
      List.range' b (rs.map fun r => (grid s r).length).sum
  | [], _, _, _ => by simp
  | r :: rs, k, b, hO => by
    have head := hO 0 (by simp)
    rw [before_zero, Nat.add_zero, Nat.add_zero] at head
    rw [List.zipIdx_cons, List.flatMap_cons, List.map_cons, List.sum_cons,
      ids_range s O rs (k + 1) (b + (grid s r).length) fun j hj => by
        rw [Nat.add_right_comm, Nat.add_assoc, hO (j + 1) (by simpa using hj), before_succ, Nat.add_assoc], head,
      show (fun cx : (List ℕ × List ℕ) × ℕ => b + cx.2) = (b + ·) ∘ Prod.snd from rfl, ← List.map_map,
      List.zipIdx_map_snd, List.map_add_range', Nat.add_zero, List.range'_append_1]

theorem sum_lengths (p : Pass) :
    (p.records.map fun r => (p.scheme.tiles r.matmul.m r.matmul.n).length).sum = (cellsOf p).length := by
  rw [tileCount_cells, Pass.tileCount, _root_.Pouw.PearlPlus.Bridge.NoiseProofs.foldl_add, Nat.zero_add]

/-- **The run's tickets name its tiles in order**: pass by pass, each pass's tiles by their ids. -/
theorem tickets_fst (ps : List Pass) :
    (tickets ps).map (·.1) = ps.zipIdx.flatMap fun x => (List.range (cellsOf x.1).length).map (Prod.mk x.2) := by
  rw [tickets_eq', cells]
  simp only [List.map_flatMap, List.map_map]
  refine List.flatMap_congr fun x _ => ?_
  have ids := ids_range x.1.scheme x.1.offsets x.1.records 0 0 fun j hj => by
    rw [Nat.zero_add, Nat.zero_add, offsets_get x.1 hj]
  rw [List.range_eq_range', ← sum_lengths]
  refine Eq.trans ?_ (congrArg (List.map (Prod.mk x.2)) ids)
  simp only [List.map_flatMap, List.map_map]
  rfl

/-- **Ticket `u` of the run names the tile at `slot u`.** -/
theorem tickets_ids (ps : List Pass) (u : ℕ) (h : u < (tickets ps).length) :
    some ((tickets ps)[u]).1 = slot ps u := by
  have e := congrArg (·[u]?) (tickets_fst ps)
  simp only [List.getElem?_map, List.getElem?_eq_getElem h, Option.map_some] at e
  rw [e, getElem?_flatMap_locate, slot]
  simp only [List.length_map, List.length_range]
  rw [show (ps.zipIdx.map fun x => (cellsOf x.1).length) = ps.map fun p => (cellsOf p).length from
    map_zipIdx_fst (fun p => (cellsOf p).length) ps 0]
  cases h : locate (ps.map fun p => (cellsOf p).length) u with
  | none => rfl
  | some x =>
    obtain ⟨n, hn, lt⟩ := locate_lt _ u x h
    rw [List.getElem?_map] at hn
    obtain ⟨p, hp, rfl⟩ := Option.map_eq_some_iff.1 hn
    simp [List.getElem?_zipIdx, hp, lt]

/-- **The run's tickets are its tiles' `tileTickets`** at the run's denominator, in order. -/
theorem tickets_weights (ps : List Pass) :
    (tickets ps).map (·.2) = ps.flatMap fun p => (cellsOf p).map fun x => tileTickets x.1.1 (ticketDen ps) x.2.1 x.2.2 := by
  rw [tickets_eq', cells, ← flatMap_zipIdx_fst _ ps 0]
  simp only [List.map_flatMap, List.map_map, cellsOf]
  refine List.flatMap_congr fun x _ => List.flatMap_congr fun a _ => ?_
  show List.map ((fun rc : List ℕ × List ℕ => tileTickets a.1 (ticketDen ps) rc.1 rc.2) ∘ Prod.fst) _ =
    List.map (fun rc : List ℕ × List ℕ => tileTickets a.1 (ticketDen ps) rc.1 rc.2) _
  rw [← List.map_map, List.zipIdx_map_fst]

end Verity.Constructions.PearlPlus.Refines
