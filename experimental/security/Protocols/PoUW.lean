import Circuit

/-! PoUW compares a tuple of declared bits with the actual trace.
    A position can denote a bit of any nominated product in any period.
    In an application, instantiate v by projecting the common declaration.
    E specifies exactly which inputs can vary. -/
set_option autoImplicit false
namespace Verity.PoUW
variable {W G I : Type}

/-- One run. The ordered inputs to an observed operation carry the
    designated values. An absent input cannot stand for a zero bit. -/
def Materialized (τ : G → Bool) (v : I → Bool) (source : I → Option G) :=
  ∀ i, (source i).map τ = some (v i)

/-- One actual source per selected position throughout E.
    S selects eligible sources, for example the computed gates in a block.
    The same gate may supply multiple positions. -/
def Matches (E : W → Prop) (τ : W → G → Bool) (v : W → I → Bool)
    (S : G → Prop) (selected : I → Prop) :=
  ∀ i, selected i → ∃ g, S g ∧ ∀ w, E w → τ w g = v w i

/-- Give a matched bit its mathematical meaning on the same runs.
    The position and the actual source must each work across the family.
    A proof about a declared equation cannot upgrade source eligibility. -/
theorem Matches.project {J : Type} {E : W → Prop} {τ : W → G → Bool}
    {v : W → I → Bool} {S : G → Prop} {selected : I → Prop}
    (h : Matches E τ v S selected) (atPos : J → I)
    {target : W → J → Bool} {keep : J → Prop}
    (used : ∀ j, keep j → selected (atPos j))
    (eq : ∀ j, keep j → ∀ w, E w → v w (atPos j) = target w j) :
    Matches E τ target S keep := by
  intro j hj
  obtain ⟨g,eligible,same⟩ := h _ (used j hj)
  exact ⟨g,eligible,fun w hw => (same w hw).trans (eq j hj w hw)⟩

/-- Functional correspondence follows from materialization at fixed positions.
    The construction identifies the operation and locates its sources in S.
    Take S to be all gates when there is no placement claim. -/
theorem match_inputs {E : W → Prop} {τ : W → G → Bool} {v : W → I → Bool}
    {source : I → Option G} {S : G → Prop}
    (inside : ∀ i g, source i = some g → S g) (nonempty : ∃ w, E w)
    (seen : ∀ w, E w → Materialized (τ w) (v w) source) :
    Matches E τ v S (fun _ => True) := by
  obtain ⟨w,hw⟩ := nonempty
  intro i _
  cases h : source i with
  | none => have eq := seen w hw i; simp [h] at eq
  | some g => exact ⟨g,inside i g h,fun u hu => by simpa [h] using seen u hu i⟩

/-- A match gives work credit only after ruling out copies of primary
    inputs. Requiring the source in a particular block is stronger. -/
theorem Matches.computed {Op : Nat → Type} {C : CircuitDescription Op}
    {E : W → Prop} {τ : W → C.Trace} {v : W → I → Bool} {selected : I → Prop}
    (h : Matches E τ v (fun _ => True) selected)
    (fresh : ∀ i, selected i → ∀ g, C.computed g = false →
      ∃ w, E w ∧ τ w g ≠ v w i) :
    Matches E τ v (fun g => C.computed g = true) selected := by
  intro i hi
  obtain ⟨g,_,eq⟩ := h i hi
  refine ⟨g,?_,eq⟩
  cases op : C.computed g with
  | true => exact op
  | false =>
    obtain ⟨w,hw,ne⟩ := fresh i hi g op
    exact (ne (eq w hw)).elim

/-- Different functions need distinct sources. A difference at a single
    run per pair suffices. Use this only when adding credits. -/
def DistinctOn (E : W → Prop) (v : W → I → Bool) (positions : List I) :=
  positions.Pairwise fun i j => ∃ w, E w ∧ v w i ≠ v w j

/-- Pick one source for each position. Two positions cannot use the
    same gate if their values differ on even one run in E. -/
theorem Matches.assign {E : W → Prop} {τ : W → G → Bool} {v : W → I → Bool}
    {S : G → Prop} {positions : List I}
    (supply : Matches E τ v S (· ∈ positions)) (distinct : DistinctOn E v positions) :
    ∃ r : List (G × I), r.map Prod.snd = positions ∧
      (r.map Prod.fst).Nodup ∧ ∀ p ∈ r, S p.1 ∧ ∀ w, E w → τ w p.1 = v w p.2 := by
  unfold Matches at supply
  unfold DistinctOn at distinct
  induction positions with
  | nil => exact ⟨[],rfl,by simp,by simp⟩
  | cons a rest ih =>
    obtain ⟨g,valid,atG⟩ := supply a (by simp)
    obtain ⟨sep,tail⟩ := List.pairwise_cons.mp distinct
    obtain ⟨r,eq,unique,ok⟩ := ih (fun p mem => supply p (List.mem_cons_of_mem a mem)) tail
    refine ⟨(g,a)::r,by simp [eq],List.nodup_cons.mpr ⟨?_,unique⟩,?_⟩
    · intro used
      obtain ⟨p,h,pg⟩ := List.mem_map.mp used
      obtain ⟨w,hw,ne⟩ := sep p.2 (eq ▸ List.mem_map_of_mem h)
      change p.fst = g at pg
      exact ne ((atG w hw).symm.trans (pg ▸ (ok p h).2 w hw))
    · intro p mem
      rcases List.mem_cons.mp mem with rfl | inside
      · exact ⟨valid,atG⟩
      · exact ok p inside

/-- Charge an eligible list of computed gates at most once. Candidate
    positions are nominated in D. The list of actual operations is in C.
    To price a joint computation more sharply requires a separate bound. -/
theorem Matches.work {Op : Nat → Type} {C : CircuitDescription Op}
    {E : W → Prop} {τ : W → C.Trace} {v : W → I → Bool}
    {positions : List I} (ops : List C.Gate)
    (supply : Matches E τ v (fun g => g ∈ ops ∧ C.computed g = true) (· ∈ positions))
    (distinct : DistinctOn E v positions) :
    positions.length ≤ (ops.eraseDups.filter C.computed).length := by
  obtain ⟨r,eq,once,ok⟩ := supply.assign distinct
  have inside : r.map Prod.fst ⊆ ops.eraseDups.filter C.computed := by
    intro g hg
    obtain ⟨p,mem,rfl⟩ := List.mem_map.mp hg
    obtain ⟨used,computed⟩ := (ok p mem).1
    exact List.mem_filter.mpr ⟨by simpa using used,computed⟩
  rw [← eq,List.length_map]
  simpa only [List.length_map] using once.length_le_of_subset inside

end Verity.PoUW
