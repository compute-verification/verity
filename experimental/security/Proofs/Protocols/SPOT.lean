import verity.circuits.Evaluation
import security.Definitions.Protocols.SPOT
import security.Proofs.Causality
import security.Proofs.Protocols.Commitment
import security.Properties.SPOT

set_option autoImplicit false
namespace Verity.SPOT.Table
open Rounds

/-- All little-endian bit strings, in table order. -/
def word : Nat → Nat → Message
  | 0, _ => []
  | n+1, i => decide (i % 2 = 1) :: word n (i / 2)

def words (n : Nat) := (List.range (2^n)).map (word n)

def rawPairs (m n : Nat) := (words m).flatMap fun a => (words n).map (Prod.mk a)

private theorem word_index (n i : Nat) (h : i < 2^n) :
    (word n i).length = n ∧
    (word n i).foldr (fun b x => 2*x + b.toNat) 0 = i := by
  induction n generalizing i with
  | zero => simp [word]; omega
  | succ n ih =>
    rw [Nat.pow_succ] at h
    have step := ih (i / 2) (by omega)
    simp only [word,List.length_cons,step.1,List.foldr_cons,step.2,true_and]
    rcases Nat.mod_two_eq_zero_or_one i with e|e <;> simp [e] <;> omega

theorem lookup_words {X : Type} (xs : List X) {n : Nat} (size : xs.length = 2^n) :
    (words n).map (lookup xs) = xs.map some := by
  apply List.ext_getElem (by simp [words,size])
  intro i h h'
  have lt : i < 2^n := by simpa [words] using h
  obtain ⟨len,index⟩ := word_index n i lt
  simp only [words,List.getElem_map,List.getElem_range,lookup,len,size,ite_true,index]
  exact List.getElem?_eq_getElem _

/-- Count every raw pair, including repeated table entries. No assumption
    that decoded challenges are distinct or even uniformly distributed. -/
theorem decode_pairs {A R B : Type} (s : Table A R B) {m n : Nat}
    (first : s.first.length = 2^m) (second : s.second.length = 2^n) :
    (rawPairs m n).map (fun x => s.decode x.1 x.2) = s.pairs.map some := by
  simp only [rawPairs,List.map_flatMap,List.map_map,Function.comp_def]
  let combine := fun (a : Option A) (r : Option R) => do return (← a, ← r)
  change (words m).flatMap (fun a =>
    (words n).map (fun r => combine (lookup s.first a) (lookup s.second r))) = _
  have e : ((words m).map (lookup s.first)).flatMap (fun a =>
      ((words n).map (lookup s.second)).map (combine a)) = s.pairs.map some := by
    rw [lookup_words _ first,lookup_words _ second]
    simp only [List.flatMap_map,List.map_map,pairs,List.map_flatMap]
    rfl
  simpa only [List.flatMap_map,List.map_map,Function.comp_def] using e

variable {A R B : Type} (s : Table A R B) (w : A × R)

/-- The executable list and the two quantifiers used in coverage agree. -/
theorem selected_iff (P : (b : B) → Fin (s.children b) → Prop) :
    (∀ i ∈ s.selected w, P i.1 i.2) ↔
    ∀ b ∈ s.stageOne w.1, ∀ k ∈ s.perParent w.1 w.2 b, P b k := by
  simp only [selected,List.mem_flatMap,List.mem_map]
  constructor
  · exact fun h b hb k hk => h ⟨b,k⟩ ⟨b,hb,k,hk,rfl⟩
  · rintro h _ ⟨b,hb,k,hk,rfl⟩
    exact h b hb k hk

end Verity.SPOT.Table

namespace Verity.SPOT
open Rounds

/-- Batching preserves order, multiplicities and empty samples. -/
theorem batch_injective {w : Nat} {xs ys : List Message} {m : Message}
    (left : batch w xs = some m) (right : batch w ys = some m) : xs = ys := by
  unfold batch at left right
  split at left <;> try contradiction
  split at right <;> try contradiction
  rename_i hx hy
  have eq := Option.some.inj (left.trans right.symm)
  clear left right m
  induction xs generalizing ys with
  | nil =>
    cases ys with
    | nil => rfl
    | cons y ys =>
      have h := hy.2 y (by simp)
      have := congrArg List.length eq
      simp only [List.flatten_cons,List.length_append,List.flatten_nil,List.length_nil] at this
      omega
  | cons x xs ih =>
    have h := hx.2 x (by simp)
    cases ys with
    | nil =>
      have := congrArg List.length eq
      simp only [List.flatten_cons,List.length_append,List.flatten_nil,List.length_nil] at this
      omega
    | cons y ys =>
      have k := hy.2 y (by simp)
      obtain ⟨rfl,tail⟩ := List.append_inj eq (h.trans k.symm)
      exact congrArg (List.cons _) (ih ⟨hx.1,fun z hz => hx.2 _ (by simp [hz])⟩
        ⟨hy.1,fun z hz => hy.2 _ (by simp [hz])⟩ tail)

private theorem encode_iff {X : Type} (f : X → Option Message) (xs : List X) (ys : List Message) :
    xs.mapM f = some ys ↔ xs.map f = ys.map some := by
  induction xs generalizing ys with
  | nil => cases ys <;> simp
  | cons x xs ih =>
    cases ys <;> cases h : f x <;>
      simp [List.mapM_cons,h,Option.bind_eq_some_iff,ih] <;> exact and_comm

namespace SamplingDesign

theorem statements_iff {A R B : Type} {n : B → Nat} (s : SamplingDesign A R n)
    (w : A × R) (encode : (b : B) → Fin (n b) → Option Message) (ms : List Message) :
    s.statements w.1 w.2 encode = some ms ↔ Verity.Properties.Encodes s w encode ms := by
  simp only [statements,Option.bind_eq_bind,Option.bind_eq_some_iff,encode_iff,Verity.Properties.Encodes]

/-- Each sampled child has a statement that the argument checked. -/
theorem selected_of_statements {A R B : Type} {n : B → Nat} (s : SamplingDesign A R n)
    (w : A × R) (encode : (b : B) → Fin (n b) → Option Message)
    (correct : (b : B) → Fin (n b) → Prop) (proved : Message → Prop)
    {ms : List Message} (prep : s.statements w.1 w.2 encode = some ms)
    (all : ∀ msg ∈ ms, proved msg)
    (sound : ∀ b ∈ s.stageOne w.1, ∀ k msg, encode b k = some msg → proved msg → correct b k) :
    Security.Selected s w correct := by
  obtain ⟨xs,hx,enc⟩ := (s.statements_iff w encode ms).mp prep
  unfold Security.Selected
  rw [hx]
  intro i hi
  have mem := List.mem_map_of_mem (f := fun i : Partition.Child n => encode i.1 i.2) hi
  rw [enc] at mem
  obtain ⟨msg,hm,he⟩ := List.mem_map.mp mem
  exact sound i.1 (s.selected_parent _ _ _ hx i hi) i.2 msg he.symm (all msg hm)

end SamplingDesign

/-- Any successful encoding of a sample fits the unbatched verifier.
    No injectivity or totality assumption on the statement encoder. -/
theorem Table.fits_statements {A R B : Type} {s : Table A R B} {capacity : Nat}
    (fits : s.fits capacity) {a : A} {r : R} (ha : a ∈ s.first) (hr : r ∈ s.second)
    {encode : (b : B) → Fin (s.children b) → Option Message} {ms : List Message}
    (made : s.design.statements a r encode = some ms) :
    0 < capacity ∧ ms.length ≤ capacity := by
  obtain ⟨xs,selected,eq⟩ := (s.design.statements_iff (a,r) encode ms).mp made
  change some (s.selected (a,r)) = some xs at selected
  cases selected
  have len := congrArg List.length eq
  simp only [List.length_map] at len
  simp only [Table.fits,Bool.and_eq_true_iff,decide_eq_true_eq,List.all_eq_true] at fits
  exact ⟨fits.1,len ▸ fits.2 a ha r hr⟩

end Verity.SPOT

namespace Verity.Security

section
variable {Op : Nat → Type} {B I : Type} (D : CircuitDescription Op)
    (eval : ∀ {n}, Op n → Bits n → Bool)

/-- Given the same block inputs, computing a gate or copying its correct
    value yields the same assignment. This also verifies the copied gates. -/
private theorem agree_inside (inside : D.Gate → Prop) (a w : D.Trace)
    (inputs : ∀ g, D.enters inside g → a g = w g)
    (step : ∀ g, inside g → D.correctAt eval a g ∨ a g = w g)
    (valid : ∀ g, inside g → D.correctAt eval w g)
    (g : D.Gate) (hg : inside g) : a g = w g ∧ D.correctAt eval a g := by
  induction g using (measure (fun i : D.Gate => i.val)).wf.induction with
  | h g ih =>
    have eq := valid g hg
    have choice := step g hg
    unfold CircuitDescription.correctAt at eq choice ⊢
    cases gate : D.gate g with
    | input => exact ⟨inputs g (.inl ⟨hg,by simp [CircuitDescription.computed,gate]⟩),trivial⟩
    | apply op src =>
      rw [gate] at eq choice
      have rhs : w g = eval op (fun i => a ((src i).castLE (Nat.le_of_lt g.isLt))) := by
        rw [eq]
        apply congrArg (eval op)
        funext i
        let s := (src i).castLE (Nat.le_of_lt g.isLt)
        by_cases hs : inside s
        · exact (ih s (src i).isLt hs).1.symm
        · exact (inputs s (.inr ⟨hs,g,hg,by
            simp only [CircuitDescription.sources,gate,List.mem_ofFn]
            exact ⟨i,rfl⟩⟩)).symm
      have e : a g = w g := choice.elim (fun h => Eq.trans h rhs.symm) id
      exact ⟨e,e.trans rhs⟩

/-- Fix keys before the corresponding challenge. The same interpretation
    works for every block and every other protocol reading these values.
    Only the inputs and outputs of the selected block need openings. -/
theorem committed_io {Key : Type} {opens : Key → Bool → Prop}
    (binding : Commitment.Binding opens) :
    ∃ read : Key → Option Bool, (∀ k x, read k = some x ↔ opens k x) ∧
      ∀ (key : D.Gate → Key) (inside : D.Gate → Prop),
        LocallyCorrect D eval (read ∘ key) inside ↔
          ∃ t, (∀ g, D.boundary inside g → opens (key g) (t g)) ∧
               ∀ g, inside g → D.correctAt eval t g := by
  obtain ⟨read,h⟩ := binding.assignment
  refine ⟨read,h,fun key inside => ?_⟩
  simp only [LocallyCorrect,Function.comp_apply,h]

variable (io : D.PartialTrace)

open Classical in
/-- Local correctness is exactly evaluation on the given inputs and
    agreement on the outputs. The default is never used for a missing
    input of a correct block, since the right side also checks presence. -/
theorem block_iff (inside : D.Gate → Prop) :
    let part : CircuitDescription Op :=
      { D with gate := fun g => if inside g then D.gate g else .input, parts := .empty }
    LocallyCorrect D eval io inside ↔
      ∀ g, D.boundary inside g → io g = some (part.evaluate eval (fun i => (io i).getD false) g) := by
  intro part
  let x := fun g => (io g).getD false
  let a : D.Trace := part.evaluate eval x
  have evals (g) (h : inside g) : D.correctAt eval a g := by
    have eq := part.evaluate_correct eval x g
    unfold CircuitDescription.correctAt at eq ⊢
    rw [show part.gate g = D.gate g from ite_eq_left h] at eq
    cases gate : D.gate g <;> rw [gate] at eq <;> exact eq
  constructor
  · rintro ⟨w,edge,valid⟩
    have inputs (g) (h : D.enters inside g) : a g = w g := by
      apply (part.evaluate_input eval x g ?_).trans
      · simp [x,edge g (.inl h)]
      · rcases h with ⟨hg,raw⟩ | ⟨outside,_⟩
        · cases gate : D.gate g <;> simp [CircuitDescription.computed,part,hg,gate] at raw ⊢
        · simp [CircuitDescription.computed,part,outside]
    have same := agree_inside D eval inside a w inputs (fun g h => .inl (evals g h)) valid
    intro g h
    change io g = some (a g)
    rw [edge g h,h.elim (inputs g) (fun out => (same g out.1).1)]
  · exact fun edge => ⟨a,edge,evals⟩

variable (block : B → D.Gate → Prop)
  (disjoint : ∀ i j g, block i g → block j g → i = j)

include disjoint in
/-- In a partition, an input of another block is an output of its producer. -/
private theorem shared (i j : B) (g : D.Gate) (inside : block j g)
    (edge : D.boundary (block i) g) : D.boundary (block j) g := by
  by_cases eq : i = j
  · exact eq ▸ edge
  have outside : ¬block i g := fun h => eq (disjoint i j g h inside)
  rcases edge with (⟨h,_⟩ | ⟨_,k,hk,src⟩) | ⟨h,_⟩
  · contradiction
  · exact .inr ⟨inside,.inr ⟨k,fun h => eq (disjoint i j k hk h),src⟩⟩
  · contradiction

include disjoint in
/-- One assignment works for all locally correct blocks in a partition.
    An unrelated commitment to an internal gate cannot change the result. -/
theorem common_completion :
    ∃ t, ∀ b, LocallyCorrect D eval io (block b) →
      (∀ g, D.boundary (block b) g → io g = some (t g)) ∧
      ∀ g, block b g → D.correctAt eval t g := by
  classical
  let cut := fun g => ∃ b, D.boundary (block b) g
  let part : CircuitDescription Op :=
    { D with gate := fun g => if cut g then .input else D.gate g, parts := .empty }
  let x := fun g => (io g).getD false
  let t : D.Trace := part.evaluate eval x
  refine ⟨t,?_⟩
  rintro b ⟨w,edge,valid⟩
  have same (g) (h : D.boundary (block b) g) : t g = w g := by
    have hc : cut g := ⟨b,h⟩
    exact (part.evaluate_input eval x g (by simp [CircuitDescription.computed,part,hc])).trans
      (by simp [x,edge g h])
  refine ⟨fun g h => by rw [same g h]; exact edge g h,?_⟩
  have step (g) (inside : block b g) : D.correctAt eval t g ∨ t g = w g := by
    by_cases h : cut g
    · obtain ⟨j,hj⟩ := h
      exact .inr (same g (shared D block disjoint j b g inside hj))
    · have eq := part.evaluate_correct eval x g
      unfold CircuitDescription.correctAt at eq ⊢
      rw [show part.gate g = D.gate g by simp [part,h]] at eq
      left
      cases gate : D.gate g <;> rw [gate] at eq <;> exact eq
  exact fun g h => (agree_inside D eval _ t w (fun i hi => same i (.inl hi)) step valid g h).2

include disjoint in
theorem sampled_iff (ids : I → B) :
    Sampled ids (fun b t => ∀ g, D.boundary (block b) g → io g = some (t g))
      (fun b t => ∀ g, block b g → D.correctAt eval t g) ↔
    ∀ i, ¬incorrect D eval io block (ids i) := by
  constructor
  · rintro ⟨t,h⟩ i bad
    exact bad ⟨t,h i⟩
  · intro h
    obtain ⟨t,valid⟩ := common_completion D eval io block disjoint
    exact ⟨t,fun i => valid _ (Classical.byContradiction (h i))⟩

/-- Stage two must reuse the stage-one inputs and outputs. The other
    values can be chosen after the first challenge. -/
theorem refinement_iff (inside : D.Gate → Prop) (child : B → D.Gate → Prop)
    (cover : ∀ g, inside g ↔ ∃ j, child j g)
    (apart : ∀ i j g, child i g → child j g → i = j) :
    LocallyCorrect D eval io inside ↔
      ∃ next : D.PartialTrace, (∀ g, D.boundary inside g → next g = io g) ∧
        ∀ j, LocallyCorrect D eval next (child j) := by
  constructor
  · rintro ⟨w,edge,valid⟩
    exact ⟨fun g => some (w g), fun g h => (edge g h).symm,
      fun j => ⟨w,fun _ _ => rfl,fun g h => valid g ((cover g).mpr ⟨j,h⟩)⟩⟩
  · rintro ⟨next,reuse,good⟩
    obtain ⟨t,valid⟩ := common_completion D eval next child apart
    refine ⟨t,?_,?_⟩
    · intro g h
      rw [← reuse g h]
      rcases h with (⟨hg,raw⟩ | ⟨outside,k,hk,src⟩) | ⟨hg,out⟩
      · obtain ⟨j,hj⟩ := (cover g).mp hg
        exact (valid j (good j)).1 g (.inl (.inl ⟨hj,raw⟩))
      · obtain ⟨j,hj⟩ := (cover k).mp hk
        exact (valid j (good j)).1 g (.inl (.inr
          ⟨fun hj' => outside ((cover g).mpr ⟨j,hj'⟩),k,hj,src⟩))
      · obtain ⟨j,hj⟩ := (cover g).mp hg
        apply (valid j (good j)).1 g
        refine .inr ⟨hj,?_⟩
        rcases out with h | ⟨k,hk,src⟩
        · exact .inl h
        · exact .inr ⟨k,fun h => hk ((cover k).mpr ⟨j,h⟩),src⟩
    · intro g h
      obtain ⟨j,hj⟩ := (cover g).mp h
      exact (valid j (good j)).2 g hj

end

variable {H : Type}

/-- Count independent continuations at each history. Repetition encodes
    weights. The sample, later messages and verdict may all depend on h.
    Use the original list of runs, including refusals and aborts. -/
theorem sampling {R B I : Type} (histories : List H) (coins : List R)
    (M : H × R → B → Prop) (one : H × R → Prop)
    (sample : H × R → I → B) (k : Nat) : Sampling histories coins M one sample k := by
  intro early detected rate
  obtain ⟨bad,eq⟩ := early.factor
  refine hits.sequential histories coins (fun h => ∃ b, bad h b) _
    List.countP_le_length ?_ ?_
  · intro w ok
    exact (eq w) ▸ ok.2
  · intro h has
    refine Nat.le_trans (hits.mono coins ?_) (rate h (bad h) has)
    intro r ok
    have e := detected (h,r) ok.1
    rw [eq (h,r)] at e
    exact e

end Verity.Security

namespace Verity.Security
variable {A R B : Type} {s : SPOT.Table A R B}
    {harmful : (B → Bool) → Prop} {ε : ErrorRate}

open Rounds (Message)
open SPOT.Table (rawPairs)

/-- Lift coverage to checks of encoded statements on raw bit strings.
    A base proof concerns one message. Its interpretation must establish
    correctness for the child that emitted it. No injectivity is assumed.
    The incorrect children here are fixed per decoded first challenge. -/
theorem Coverage.statements (coverage : Coverage s.design s.first s.second harmful ε) {m n : Nat}
    (first : s.first.length = 2^m) (second : s.second.length = 2^n)
    (M : B → Bool) (lost : harmful M)
    (bad : A → (b : B) → Fin (s.children b) → Prop)
    (forced : ∀ a ∈ s.first, ∀ b ∈ s.stageOne a, M b = true → ∃ k, bad a b k)
    (encode : Message → A → (b : B) → Fin (s.children b) → Option Message)
    (one exception : Message × Message → Prop) (proved : Message × Message → Message → Prop)
    (checked : ∀ x, one x → ¬exception x → ∃ ms,
      s.statements x (encode x.1) = some ms ∧ ∀ msg ∈ ms, proved x msg)
    (sound : ∀ x w, s.decode x.1 x.2 = some w → ∀ b k msg,
      encode x.1 w.1 b k = some msg → proved x msg → ¬bad w.1 b k) :
    hits (rawPairs m n) one ≤ ε.allowance (rawPairs m n).length + hits (rawPairs m n) exception := by
  let ok := fun w : A × R => ∀ i ∈ s.selected w, ¬bad w.1 i.1 i.2
  let good := fun x : Option (A × R) => ∃ w, x = some w ∧ ok w
  let read := fun x : Message × Message => s.decode x.1 x.2
  have same : (rawPairs m n).map read = s.pairs.map some := s.decode_pairs first second
  have size := congrArg List.length same
  simp only [List.length_map] at size
  have count : hits (rawPairs m n) (fun x => good (read x)) = hits s.pairs ok := by
    have h := congrArg (fun l => hits l good) same
    simp only [hits,List.countP_map] at h
    refine h.trans ?_
    apply List.countP_congr
    intro w _
    simp [good]
  rw [size]
  refine Nat.le_trans (hits.split _ ?_) (Nat.add_le_add
    (Nat.le_trans (Nat.le_of_eq count) (coverage.2.2 M lost bad forced)) (Nat.le_refl _))
  intro x yes
  by_cases err : exception x
  · exact .inr err
  obtain ⟨ms,prep,all⟩ := checked x yes err
  obtain ⟨w,hw,ready⟩ := Option.bind_eq_some_iff.mp prep
  exact .inl ⟨w,hw,s.design.selected_of_statements w (encode x.1 w.1)
    (fun b k => ¬bad w.1 b k) (proved x) ready all (fun b _ => sound x w hw b)⟩

section
variable {n : B → Nat} {sampler : SPOT.SamplingDesign A R n}
  {as : List A} {rs : List R}

/-- Charge local argument errors separately, on the same challenge pairs. -/
theorem Coverage.bound (coverage : Coverage sampler as rs harmful ε) (M : B → Bool)
    (bad : A → (b : B) → Fin (n b) → Prop)
    (forced : ∀ a ∈ as, ∀ b ∈ sampler.stageOne a, M b = true → ∃ k, bad a b k)
    (one exception : A × R → Prop)
    (checked : ∀ w, one w → ¬exception w → Selected sampler w (fun b k => ¬bad w.1 b k)) :
    let pairs := as.flatMap fun a => rs.map (Prod.mk a)
    ¬harmful M ∨ hits pairs one ≤ ε.allowance pairs.length + hits pairs exception := by
  intro pairs
  by_cases h : harmful M
  · refine Or.inr (Nat.le_trans (hits.split pairs ?_)
      (Nat.add_le_add (coverage.2.2 M h bad forced) (Nat.le_refl _)))
    intro w yes
    by_cases err : exception w
    · exact .inr err
    · exact .inl (checked w yes err)
  · exact Or.inl h

/-- The intermediate opening is fixed before the second challenge. -/
theorem Coverage.openings {Y : Type} (coverage : Coverage sampler as rs harmful ε)
    (M : B → Bool) (lost : harmful M) {opens : A → Y → Prop}
    (binding : Commitment.Binding opens)
    (correct : A → Y → (b : B) → Fin (n b) → Prop)
    (forced : ∀ a ∈ as, ∀ b ∈ sampler.stageOne a, M b = true → ∀ y, ∃ k, ¬correct a y b k) :
    let pairs := as.flatMap fun a => rs.map (Prod.mk a)
    hits pairs (fun w => ∃ y, opens w.1 y ∧ Selected sampler w (correct w.1 y)) ≤
      ε.allowance pairs.length := by
  intro pairs
  apply binding.count pairs Prod.fst (fun w y => Selected sampler w (correct w.1 y))
  intro read
  refine Nat.le_trans (hits.mono _ ?_) (coverage.2.2 M lost
    (fun a b k => ¬correct a (read a) b k) (fun a ha b hb h => forced a ha b hb h (read a)))
  intro w checks
  unfold Selected at checks ⊢
  cases e : sampler.stageTwo w.1 w.2 <;> simp [e] at checks ⊢ <;> assumption

end

/-- Fix the public challenge distribution and the error limit. The
    circuit, block indices, sampling design and intermediate reply type
    may all vary with the private declaration x. Both openings are for
    this prefix. No independence between the exceptional events is used. -/
theorem private_sampling {X D : Type} {Block Reply : X → Type}
    (pairs : List (A × R)) (error : ErrorRate)
    {children : ∀ x, Block x → Nat} (design : ∀ x, SPOT.SamplingDesign A R (children x))
    (firsts : X → List A) (seconds : X → List R)
    (eligible : X → Prop) (harm : ∀ x, (Block x → Bool) → Prop) (M : ∀ x, Block x → Bool)
    (correct : ∀ x, A → Reply x → (b : Block x) → Fin (children x b) → Prop)
    {opens : D → X → Prop} (d : D) (first : Commitment.Binding opens)
    {refines : ∀ x, A → Reply x → Prop} (second : ∀ x, Commitment.Binding (refines x))
    (certified : ∀ x, eligible x →
      pairs.Perm ((firsts x).flatMap fun a => (seconds x).map (Prod.mk a)) ∧
      Coverage (design x) (firsts x) (seconds x) (harm x) error)
    (forced : ∀ x, eligible x → ∀ a ∈ firsts x, ∀ b ∈ (design x).stageOne a,
      M x b = true → ∀ y, ∃ k, ¬correct x a y b k)
    (one exception : A × R → Prop)
    (verified : ∀ w ∈ pairs, one w → ¬exception w →
      ∃ x, opens d x ∧ eligible x ∧ ∃ y, refines x w.1 y ∧ Selected (design x) w (correct x w.1 y)) :
    hits pairs (fun w => one w ∧ ¬∃ x, opens d x ∧ eligible x ∧ ¬harm x (M x)) ≤
      error.allowance pairs.length + hits pairs exception := by
  apply first.declaration d pairs one exception
    (fun x w => eligible x ∧ ∃ y, refines x w.1 y ∧ Selected (design x) w (correct x w.1 y))
    (fun x _ => eligible x ∧ ¬harm x (M x)) verified
  intro x
  by_cases ok : eligible x
  · by_cases lost : harm x (M x)
    · obtain ⟨same,coverage⟩ := certified x ok
      have bound := coverage.openings (M x) lost (second x) (correct x) (forced x ok)
      simp only [hits,same.countP_eq,same.length_eq]
      exact Nat.le_trans (hits.mono _ (fun _ h => h.1.2)) bound
    · simp [hits,ok,lost]
  · simp [hits,ok]

/-- One gate assignment gives the parent and child blocks. Coverage
    depends only on the sampler. No extra cover or disjointness premise. -/
theorem Coverage.two_stage {Op : Nat → Type} {D : CircuitDescription Op}
    (p : Partition D.Gate B) {sampler : SPOT.SamplingDesign A R p.children}
    {as : List A} {rs : List R} (coverage : Coverage sampler as rs harmful ε)
    (eval : ∀ {n}, Op n → Bits n → Bool)
    (io : D.PartialTrace) (next : A → B → D.PartialTrace)
    (reuse : ∀ a ∈ as, ∀ b ∈ sampler.stageOne a, ∀ g,
      D.boundary (p.parent b) g → next a b g = io g)
    (M : B → Bool) (marked : ∀ b, M b = true ↔ incorrect D eval io p.parent b)
    (one exception : A × R → Prop)
    (checked : ∀ w, one w → ¬exception w →
      Selected sampler w (fun b k => LocallyCorrect D eval (next w.1 b) (p.child b k))) :
    let pairs := as.flatMap fun a => rs.map (Prod.mk a)
    ¬harmful M ∨ hits pairs one ≤ ε.allowance pairs.length + hits pairs exception := by
  apply coverage.bound M (fun a b k => incorrect D eval (next a b) (p.child b) k) _ one exception
  · intro w yes clean
    have h := checked w yes clean
    unfold Selected at h ⊢
    cases e : sampler.stageTwo w.1 w.2 <;> simp [incorrect,e] at h ⊢ <;> assumption
  intro a ha b hb lost
  apply Classical.byContradiction
  intro none
  exact (marked b).mp lost ((refinement_iff D eval io (p.parent b) (p.child b)
    (fun _ => Iff.rfl) (p.disjoint b)).mpr
    ⟨next a b, reuse a ha b hb, fun k => Classical.byContradiction fun h => none ⟨k,h⟩⟩)

end Verity.Security
