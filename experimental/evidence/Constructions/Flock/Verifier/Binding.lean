import security.Proofs.Accounting.Compute.Binding
import evidence.Constructions.Flock.Verifier.Statement

/-! A checked two-stage layout meets the structural hypotheses of
    `Verity.Compute.two_stage_binding`. The first challenge selects one
    block and the second one child of it. The prover's strategy fixes the
    stage-one commitments, and the stage-two commitments given the first
    sample. What the argument's extractor returns stays a parameter. -/
set_option autoImplicit false
namespace Verity.TwoStage
open Verity.Security Verity.Compute
variable {Op : Nat → Type} {D : CircuitDescription Op} (L : Layout D)
  {Blind : Type} {width : Nat}

namespace Layout

/-- One position per block, which needs that block alone. -/
def batch : Batch (Fin L.blocks) (Fin L.blocks) := ⟨List.finRange L.blocks,fun i => [i],L.children⟩

/-- The statement SPOT selects for sample w and block j: child w.2 of
    block j, under the stage-one commitments and the stage-two commitments
    sent after first sample w.1. -/
def extracted (commit : Commitment Blind width) (one : Fin L.blocks → Nat → Bits width)
    (two : Fin L.blocks → Nat → Bits width)
    (witness : ∀ (w : Fin L.blocks × Fin L.children) j,
      Option (L.statement commit one (two w.1) j w.2).Witness) : Extracted L.batch D commit :=
  ⟨L.child,fun w j => L.ports one (two w.1) j w.2,witness⟩

theorem cover (j : Fin L.blocks) (g : D.Gate) : L.parent j g ↔ ∃ k, L.child j k g := Iff.rfl

theorem apart (j : Fin L.blocks) (k l : Fin L.children) (g : D.Gate) (a : L.child j k g) (b : L.child j l g) :
    k = l :=
  congrArg Prod.snd (Option.some.inj (a.symm.trans b))

theorem ports_fst (one : Fin L.blocks → Nat → Bits width) (two : Nat → Bits width)
    (j : Fin L.blocks) (k : Fin L.children) : (L.ports one two j k).map (·.1) = L.listed j k := by
  unfold ports listed
  rw [Shape.read_map]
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

private theorem mem_read {α : Type} {s : Shape} {one two : Nat → Option α} {k : Fin s.children} {a : α}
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

open Classical in
/-- `two_stage_binding_total` for a checked layout. One stage-one trace
    decides which blocks are incorrect. Either enough positions survive,
    or the accepted samples are at most the undetected ones, the samples
    where extraction failed, those whose witnesses read one entry two
    ways, and β, whose square is at most the number of entries times the
    pairs of runs that read an entry differently. Each such pair, and each
    sample of the third term, is a collision of the commitment. -/
theorem binding (ok : L.check = true) (commit : Commitment Blind width)
    (eval : ∀ {n}, Op n → Bits n → Bool) (t : Target)
    (enough : sufficient L.blocks L.children t = true)
    (one : Fin L.blocks → Nat → Bits width) (two : Fin L.blocks → Nat → Bits width)
    (witness : ∀ (w : Fin L.blocks × Fin L.children) j,
      Option (L.statement commit one (two w.1) j w.2).Witness)
    (sound : ∀ w j a, witness w j = some a → CircuitStatement.Holds _ eval a)
    (accepted : Fin L.blocks × Fin L.children → Prop) :
    let x := L.extracted commit one two witness
    ∃ first : D.Trace, ∃ β : Nat,
      β * β ≤ ((L.first one).length + (L.batch.positions.map fun i => (L.second (two i) i).length).sum) *
        (((L.first one).map fun e => hits (twice L.batch.samples) (collide (x.value e))).sum +
          (L.batch.positions.map fun i => ((L.second (two i) i).map fun e =>
            hits (twice (L.batch.row i)) (collide (x.value e))).sum).sum) ∧
      (t.minSurvivors ≤ (PoUW.credited L.batch.positions L.batch.needs fun j =>
          decide (incorrect D eval (fun g => some (first g)) L.parent j)).length ∨
        hits L.batch.samples accepted ≤ t.maxUndetected
          + hits L.batch.samples (fun w => accepted w ∧ ∃ j ∈ L.batch.needs w.1, x.witness w j = none)
          + hits L.batch.samples (fun w => ∃ e ∈ L.first one ++ L.second (two w.1) w.1, x.conflict w e) + β) := by
  simp only [check, Bool.and_eq_true] at ok
  obtain ⟨⟨⟨ported,closed⟩,separate⟩,interior⟩ := ok
  exact two_stage_binding_total L.batch t (by simpa [batch] using enough) D eval commit
    (L.extracted commit one two witness) sound L.parent L.cover L.apart
    (fun w j g edge => L.ported_of ported one (two w.1) j w.2 g edge)
    (L.first one) (fun i => L.second (two i) i)
    (fun i => L.separate_of separate one (two i) i)
    (fun w j needed p mem => by
      obtain rfl : j = w.1 := List.mem_singleton.mp needed
      exact L.shared_of closed interior one (two w.1) w.1 w.2 p mem)
    accepted

end Layout
end Verity.TwoStage

namespace Verity.Flock.Argument
open Verity.Security Verity.Compute TwoStage

open Classical in
/-- The conclusion for two-stage SPOT over Flock's row commitments. The
    prover's strategy is its stage-one message and, for each first sample,
    its stage-two message. The statement of sample (i,k) is `selected`, the
    one whose commitments the verifier hands to Flock. `witness` is what an
    extractor for Flock returns for each sample, and `sound` that what it
    returns satisfies the statement: the knowledge-soundness side. -/
theorem binding {D : CircuitDescription Op} (L : Layout D) (ok : L.check = true) (t : Target)
    (enough : sufficient L.blocks L.children t = true)
    (stageOne : ByteArray) (stageTwo : Fin L.blocks → ByteArray)
    (witness : ∀ (w : Fin L.blocks × Fin L.children) j, Option (selected L stageOne (stageTwo w.1) j w.2).Witness)
    (sound : ∀ w j a, witness w j = some a → CircuitStatement.Holds _ Op.eval a)
    (accepted : Fin L.blocks × Fin L.children → Prop) :
    let one := fun (j : Fin L.blocks) q => bitsOf 1024 (entry stageOne (L.ones*j.val+q))
    let two := fun (i : Fin L.blocks) q => bitsOf 1024 (entry (stageTwo i) q)
    let x := L.extracted rowCommitment one two witness
    ∃ first : D.Trace, ∃ β : Nat,
      β * β ≤ ((L.first one).length + (L.batch.positions.map fun i => (L.second (two i) i).length).sum) *
        (((L.first one).map fun e => hits (twice L.batch.samples) (collide (x.value e))).sum +
          (L.batch.positions.map fun i => ((L.second (two i) i).map fun e =>
            hits (twice (L.batch.row i)) (collide (x.value e))).sum).sum) ∧
      (t.minSurvivors ≤ (PoUW.credited L.batch.positions L.batch.needs fun j =>
          decide (incorrect D Op.eval (fun g => some (first g)) L.parent j)).length ∨
        hits L.batch.samples accepted ≤ t.maxUndetected
          + hits L.batch.samples (fun w => accepted w ∧ ∃ j ∈ L.batch.needs w.1, x.witness w j = none)
          + hits L.batch.samples (fun w => ∃ e ∈ L.first one ++ L.second (two w.1) w.1, x.conflict w e) + β) :=
  L.binding ok rowCommitment Op.eval t enough (fun j q => bitsOf 1024 (entry stageOne (L.ones*j.val+q)))
    (fun i q => bitsOf 1024 (entry (stageTwo i) q)) witness sound accepted

end Verity.Flock.Argument
