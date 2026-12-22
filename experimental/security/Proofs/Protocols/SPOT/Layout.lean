import security.Definitions.Protocols.Layout
import security.Proofs.Protocols.SPOT.Extracted

/-! A checked two-stage layout meets the structural hypotheses of
    two-stage SPOT under the uniform design: its executable checks give
    the `Refinement` and the `Tables` that `two_stage_extracted` and
    `two_stage_sound` read. The first challenge selects one block and the
    second one child of it. The
    prover's strategy fixes the stage-one commitments, and the stage-two
    commitments given the first sample. -/
set_option autoImplicit false
namespace Verity.Security.Sampled
variable {Op : Nat → Type} {D : CircuitDescription Op} (L : PortLayout D) {width : Nat}

namespace PortLayout

/-- The first challenge selects one block and the second one child of
    it, each uniformly. -/
def design : SPOT.SamplingDesign (Fin L.blocks) (Fin L.children) (Fin L.blocks) :=
  ⟨List.finRange L.blocks, List.finRange L.children, fun i => [i], fun _ => L.children, fun _ r _ => [r]⟩

theorem cover (j : Fin L.blocks) (g : D.Gate) : L.parent j g ↔ ∃ k, L.child j k g := Iff.rfl

theorem apart (j : Fin L.blocks) (k l : Fin L.children) (g : D.Gate) (a : L.child j k g) (b : L.child j l g) :
    k = l :=
  congrArg Prod.snd (Option.some.inj (a.symm.trans b))

theorem ports_fst (one : Fin L.blocks → Nat → Bits width) (two : Nat → Bits width)
    (j : Fin L.blocks) (k : Fin L.children) : (L.ports one two j k).map (·.1) = L.listed j k := by
  unfold ports listed
  rw [PortShape.read_map]
  congr 1 <;> (funext q; rw [Option.map_map]; cases (L.one j)[q]? <;> cases (L.two j)[q]? <;> rfl)

private theorem covers_some {j : Fin L.blocks} {k : Fin L.children} {g : D.Gate}
    (h : L.covers (some (j,k)) g = true) : ∃ p ∈ L.listed j k, g ∈ p.gates := by
  obtain ⟨p,mem,inside⟩ := List.any_eq_true.mp h
  exact ⟨p,mem,List.contains_iff_mem.mp inside⟩

theorem ported_of (ok : L.ported = true) (one : Fin L.blocks → Nat → Bits width) (two : Nat → Bits width)
    (j : Fin L.blocks) (k : Fin L.children) (g : D.Gate) (edge : D.boundary (L.child j k) g) :
    ∃ p ∈ L.ports one two j k, g ∈ p.1.gates := by
  suffices found : ∃ p ∈ L.listed j k, g ∈ p.gates by
    obtain ⟨p,mem,inside⟩ := found
    rw [← L.ports_fst one two] at mem
    obtain ⟨e,he,rfl⟩ := List.mem_map.mp mem
    exact ⟨e,he,inside⟩
  unfold ported at ok
  rw [Bool.and_eq_true] at ok
  have gates := fun h => Bool.and_eq_true_iff.mp (List.all_eq_true.mp ok.1 h (List.mem_finRange h))
  have reads := fun h g (mem : g ∈ D.sources h) => List.all_eq_true.mp (gates h).2 g mem
  have across : ∀ h, g ∈ D.sources h → L.owner g ≠ L.owner h →
      L.covers (L.owner h) g = true ∧ L.covers (L.owner g) g = true := by
    intro h mem differ
    have := reads h g mem
    rw [Bool.or_eq_true, beq_iff_eq, Bool.and_eq_true] at this
    exact this.resolve_left differ
  rcases edge with (⟨inside,input⟩ | ⟨outside,h,inside,mem⟩) | ⟨inside,⟨i,rfl⟩ | ⟨h,outside,mem⟩⟩
  · have := (gates g).1
    rw [input, Bool.false_or, show L.owner g = some (j,k) from inside] at this
    exact L.covers_some this
  · have := (across h mem fun same => outside (same.trans inside)).1
    rw [show L.owner h = some (j,k) from inside] at this
    exact L.covers_some this
  · have := List.all_eq_true.mp ok.2 i (List.mem_finRange i)
    rw [show L.owner (D.output i) = some (j,k) from inside] at this
    exact L.covers_some this
  · have := (across h mem fun same => outside (same.symm.trans inside)).2
    rw [show L.owner g = some (j,k) from inside] at this
    exact L.covers_some this

private theorem eq_of_nodup_map {α β : Type} {f : α → β} {l : List α} (distinct : (l.map f).Nodup) {a b : α}
    (ha : a ∈ l) (hb : b ∈ l) (same : f a = f b) : a = b := by
  induction l with
  | nil => cases ha
  | cons x xs ih =>
    rw [List.map_cons, List.nodup_cons] at distinct
    rcases List.mem_cons.mp ha with rfl | ha' <;> rcases List.mem_cons.mp hb with rfl | hb'
    · rfl
    · exact absurd (List.mem_map.mpr ⟨b,hb',same.symm⟩) distinct.1
    · exact absurd (List.mem_map.mpr ⟨a,ha',same⟩) distinct.1
    · exact ih distinct.2 ha' hb'

private theorem first_fst (one : Fin L.blocks → Nat → Bits width) : (L.first one).map (·.1) = L.stageOne := by
  unfold first stageOne
  rw [List.map_flatMap]
  congr 1
  funext j
  rw [List.map_map]
  exact List.zipIdx_map_fst _ _

private theorem second_fst (two : Nat → Bits width) (i : Fin L.blocks) : (L.second two i).map (·.1) = L.two i := by
  unfold second
  rw [List.map_map]
  exact List.zipIdx_map_fst _ _

theorem separate_of (ok : L.separate = true) (one : Fin L.blocks → Nat → Bits width) (two : Nat → Bits width)
    (i : Fin L.blocks) : ∀ e ∈ L.first one ++ L.second two i, ∀ e' ∈ L.first one ++ L.second two i,
      ∀ g ∈ e.1.gates, g ∈ e'.1.gates → e = e' := by
  unfold separate at ok
  rw [Bool.and_eq_true] at ok
  have here := Bool.and_eq_true_iff.mp (List.all_eq_true.mp ok.2 i (List.mem_finRange i))
  have table : (L.first one ++ L.second two i).map (·.1) = L.stageOne ++ L.two i := by
    rw [List.map_append, L.first_fst, L.second_fst]
  have placed : ∀ e ∈ L.first one ++ L.second two i, ∀ g ∈ e.1.gates, L.slot g = some e.1.slot := by
    intro e he g hg
    have mem : e.1 ∈ L.stageOne ++ L.two i := table ▸ List.mem_map_of_mem he
    rcases List.mem_append.mp mem with early | late
    · exact beq_iff_eq.mp (List.all_eq_true.mp (List.all_eq_true.mp ok.1 _ early) g hg)
    · exact beq_iff_eq.mp (List.all_eq_true.mp (List.all_eq_true.mp here.1 _ late) g hg)
  have distinct : ((L.first one ++ L.second two i).map fun e => e.1.slot).Nodup := by
    have := of_decide_eq_true here.2
    rwa [← table, List.map_map] at this
  intro e he e' he' g hg hg'
  exact eq_of_nodup_map distinct he he'
    (Option.some.inj ((placed e he g hg).symm.trans (placed e' he' g hg')))

private theorem mem_read {α : Type} {s : PortShape} {one two : Nat → Option α} {k : Fin s.children} {a : α}
    (mem : a ∈ s.read one two k) : (∃ q, one q = some a) ∨ ∃ q, two q = some a := by
  obtain ⟨r,-,found⟩ := List.mem_filterMap.mp mem
  cases r with
  | one q => exact .inl ⟨q,found⟩
  | two q => exact .inr ⟨q,found⟩

theorem shared_of (closed : L.closed = true) (interior : L.interior = true)
    (one : Fin L.blocks → Nat → Bits width) (two : Nat → Bits width) (j : Fin L.blocks) (k : Fin L.children) :
    ∀ p ∈ L.ports one two j k, p ∈ L.first one ∨
      p ∈ L.second two j ∧ ∀ g ∈ p.1.gates, ¬D.boundary (L.parent j) g := by
  intro p mem
  rcases mem_read mem with ⟨q,found⟩ | ⟨q,found⟩
  · obtain ⟨port,at_,rfl⟩ := Option.map_eq_some_iff.mp found
    refine .inl (List.mem_flatMap.mpr ⟨j,List.mem_finRange j,List.mem_map.mpr ⟨(port,q),?_,rfl⟩⟩)
    exact List.mem_zipIdx_iff_getElem?.mpr at_
  · obtain ⟨port,at_,rfl⟩ := Option.map_eq_some_iff.mp found
    refine .inr ⟨List.mem_map.mpr ⟨(port,q),List.mem_zipIdx_iff_getElem?.mpr at_,rfl⟩,fun g hg edge => ?_⟩
    have facts := List.all_eq_true.mp (List.all_eq_true.mp (List.all_eq_true.mp interior j (List.mem_finRange j))
      port (List.mem_of_getElem? at_)) g hg
    simp only [Bool.and_eq_true, beq_iff_eq] at facts
    obtain ⟨⟨block,computed⟩,internal⟩ := facts
    have inside : ∀ h, L.parent j h ↔ (L.owner h).map (·.1) = some j := fun h => by
      constructor
      · rintro ⟨k,own⟩
        rw [show L.owner h = some (j,k) from own]
        rfl
      · intro own
        obtain ⟨⟨j',k⟩,owned,same⟩ := Option.map_eq_some_iff.mp own
        exact ⟨k,by cases same; exact owned⟩
    rcases edge with (⟨-,input⟩ | ⟨outside,-⟩) | ⟨-,⟨i,rfl⟩ | ⟨h,outside,mem⟩⟩
    · rw [computed] at input; cases input
    · exact outside ((inside g).mpr block)
    · have := List.all_eq_true.mp internal i (List.mem_finRange i)
      simp at this
    · have := List.all_eq_true.mp (List.all_eq_true.mp closed h (List.mem_finRange h)) g mem
      rw [Bool.or_eq_true, beq_iff_eq, block] at this
      rcases this with unowned | same
      · rw [Option.isNone_iff_eq_none] at unowned
        rw [unowned] at block
        cases block
      · exact outside ((inside h).mpr same.symm)

variable (one : Fin L.blocks → Nat → Bits width) (two : Fin L.blocks → Nat → Bits width)

/-- The children partition each block and every statement ports its
    child's boundary. -/
theorem refinement (ok : L.check = true) :
    Refinement L.design D L.parent (fun j => L.child j.1 j.2) fun w j => L.ports one (two w.1) j.1 j.2 := by
  simp only [check, Bool.and_eq_true] at ok
  exact ⟨L.cover, L.apart, fun w j g edge => L.ported_of ok.1.1.1 one (two w.1) j.1 j.2 g edge⟩

/-- The entries of both stages under the commitments of a strategy. -/
def tables (ok : L.check = true) :
    Tables L.design D L.parent fun w j => L.ports one (two w.1) j.1 j.2 where
  one := L.first one
  two i := L.second (two i) i
  separate i := by
    simp only [check, Bool.and_eq_true] at ok
    exact L.separate_of ok.1.2 one (two i) i
  shared w j selected p mem := by
    simp only [check, Bool.and_eq_true] at ok
    obtain rfl : j = ⟨w.1, w.2⟩ := by
      have : j ∈ [(⟨w.1, w.2⟩ : L.design.Child)] := by
        simpa [SPOT.SamplingDesign.selected, design] using selected
      exact List.mem_singleton.mp this
    exact L.shared_of ok.1.1.2 ok.2 one (two w.1) w.1 w.2 p mem

/-! ## Coverage of the design

One block and one child of it, each uniform. -/

private theorem once {d : Nat} (k : Fin d) : (List.finRange d).countP (fun r => [r].contains k) = 1 := by
  have same : (fun r : Fin d => [r].contains k) = fun r => r == k := by
    funext r
    rw [List.contains_cons, List.contains_nil, Bool.or_false]
    exact Bool.eq_iff_iff.mpr ⟨fun h => (beq_iff_eq.mp h).symm ▸ beq_self_eq_true _, fun h => (beq_iff_eq.mp h).symm ▸ beq_self_eq_true _⟩
  rw [same]
  have le : List.count k (List.finRange d) ≤ 1 := List.nodup_iff_count.mp (List.nodup_finRange d) k
  have pos : 0 < List.count k (List.finRange d) := List.count_pos_iff.mpr (List.mem_finRange k)
  exact Nat.le_antisymm le pos

/-- The blocks a set of incorrect blocks holds. -/
def bad (M : Fin L.blocks → Bool) : Nat := ((List.finRange L.blocks).filter (M ·)).length

private theorem min_ones {α : Type} (l : List α) (ne : l ≠ []) : ((l.map fun _ => 1).min?).getD 0 = 1 := by
  cases l with
  | nil => contradiction
  | cons x xs =>
    have all : ∀ ys : List α, (ys.map fun _ => 1).foldl min 1 = 1 := by
      intro ys
      induction ys <;> simp_all
    rw [List.map_cons, List.min?_cons', all]
    rfl

theorem undetected (kids : 0 < L.children) (M : Fin L.blocks → Bool) :
    L.design.undetected M = L.blocks*L.children - L.bad M := by
  have min : L.design.minDetections = fun _ => 1 := by
    funext a
    show (([a].flatMap fun _ => (List.finRange L.children).map fun k =>
      (List.finRange L.children).countP fun r => [r].contains k).min?).getD 0 = 1
    simp only [List.flatMap_singleton, once]
    exact min_ones _ fun empty => by have := congrArg List.length empty; simp at this; omega
  show (List.finRange L.blocks).length * (List.finRange L.children).length -
    (((List.finRange L.blocks).filter fun a => !([a].all fun b => !M b)).map L.design.minDetections).sum = _
  rw [min, sum_const, Nat.mul_one]
  simp [bad]

/-- With m incorrect blocks or more, all but m of the pairs of challenges can miss. -/
theorem coverage (kids : 0 < L.children) {m : Nat} (some : 0 < m) (few : m ≤ L.blocks*L.children) :
    Coverage L.design (fun M => m ≤ L.bad M) ⟨L.blocks*L.children - m,L.blocks*L.children⟩ := by
  have size : L.design.first.length * L.design.second.length = L.blocks*L.children := by simp [design]
  refine Coverage.of_counts _ _ _ (by simp [ErrorRate.valid]; omega) (by rw [size]; omega) fun M harm => ?_
  rw [L.undetected kids, size]
  show _ ≤ L.blocks*L.children * (L.blocks*L.children - m) / (L.blocks*L.children)
  rw [Nat.mul_div_cancel_left _ (by omega)]
  omega

/-- Sixteen blocks of two children with one incorrect block or more: at
    most 31 of the 32 pairs of challenges miss it. -/
theorem coverage_pairs (blocks : L.blocks = 16) (children : L.children = 2) :
    Coverage L.design (fun M => 1 ≤ L.bad M) ⟨31,32⟩ := by
  have general := L.coverage (m := 1) (by omega) (by omega) (by rw [blocks, children]; omega)
  have rate : (⟨L.blocks*L.children - 1,L.blocks*L.children⟩ : ErrorRate) = ⟨31,32⟩ := by rw [blocks, children]
  exact rate ▸ general

end PortLayout
end Verity.Security.Sampled
