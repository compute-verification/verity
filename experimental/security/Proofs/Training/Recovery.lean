import security.Proofs.Training.Weights
import verity.Circuit.Growth

/-! Transfer a bound on declared bits to the actual trace. A fixed
    circuit that recovers the trace can supply each of its computed
    bits as one bit of advice regardless of how often it is used. -/
set_option autoImplicit false
namespace Verity.Learning
open PoUW CircuitDescription
variable {Op : Nat → Type} {W I O : Type} {u c k : Nat}
  {eval : ∀ {a}, Op a → Bits a → Bool} {free : W → I → Bool}

/-- A decoder can return additional input wires at no gate cost.
    It pays for every additional advice bit. -/
private theorem fill {n : Nat} {y : W → O → Bool} (small : withConstants free ⟶[eval, (fun _ => True), c, k] y)
    (extra : W → Bits u) (z : W → Bits n)
    (link : ∀ j, (∃ p, ∀ w, y w p = z w j) ∨
      ∃ i, ∀ w, Sum.elim id (Sum.elim (free w) (extra w)) i = z w j) :
    withConstants free ⟶[eval, (fun _ => True), c, k+u] z := by
  classical
  obtain ⟨a,q,price,feed,read,ok⟩ := (reconstruct_wires ..).mpr small
  let big : CircuitDescription Op := {
    size := q.size + n
    gate := fun g => if h : g.val < q.size then q.gate ⟨g.val,h⟩ else .input
    outputCount := q.outputCount
    output := Fin.castAdd n ∘ q.output
    parts := .empty }
  let old : q.Gate → big.Gate := Fin.castAdd n
  let new : Fin n → big.Gate := Fin.natAdd q.size
  have grow : q.grows big := by
    refine ⟨Nat.le_add_right _ _,fun i => ?_,Nat.le_refl _,fun _ => rfl⟩
    simp [big,i.isLt]
  have charged : big.computedGates ⊆ q.computedGates.map old := by
    intro g h
    have op := (List.mem_filter.mp h).2
    by_cases e : g.val < q.size
    · exact List.mem_map.mpr ⟨⟨g.val,e⟩,List.mem_filter.mpr ⟨List.mem_finRange _,by
        cases hg : q.gate ⟨g.val,e⟩ <;> simp [computed,big,e,hg] at op ⊢ <;> contradiction⟩,rfl⟩
    · simp [computed,big,e] at op
  have cost : big.computedGates.length ≤ c := by
    have h := List.Nodup.length_le_of_subset ((List.nodup_finRange big.size).filter big.computed) charged
    rw [List.length_map] at h
    exact Nat.le_trans h price
  let more := fun w => Fin.addCases (motive := fun _ => Bool) (a w) (extra w)
  let inputs := fun w => Sum.elim id (Sum.elim (free w) (more w))
  let left := fun i => Sum.map id (Sum.map id (Fin.castAdd u)) (feed i)
  let right := fun j => if h : ∃ i, ∀ w, Sum.elim id (Sum.elim (free w) (extra w)) i = z w j
    then Sum.map id (Sum.map id (Fin.natAdd k)) h.choose else .inl false
  let supply : big.Gate → Bool ⊕ I ⊕ Fin (k+u) := Fin.addCases left right
  let value := fun w => big.evaluate eval (inputs w ∘ supply)
  have back (w : W) : value w ∘ old ∘ read = y w := by
    obtain ⟨_,agree⟩ := q.prefix_values big eval grow
      (Sum.elim id (Sum.elim (free w) (a w)) ∘ feed) (inputs w ∘ supply)
    have h := ok w trivial
    rw [agree (by
      intro g _
      change _ = inputs w (supply (old g))
      simp only [supply,old,Fin.addCases_left]
      rcases e : feed g with b | i | f <;>
        simp [left,e,inputs,more])] at h
    exact h
  have source (j : Fin n) : ∃ g, ∀ w, value w g = z w j := by
    rcases link j with ⟨p,hp⟩ | other
    · exact ⟨old (read p),fun w => (congrFun (back w) p).trans (hp w)⟩
    · refine ⟨new j,fun w => ?_⟩
      have raw : big.computed (new j) = false := by
        simp [computed,new,big,Nat.not_lt.mpr (Nat.le_add_right q.size j.val)]
      unfold value
      rw [big.evaluate_input eval _ _ raw,Function.comp_apply]
      simp only [supply,new,Fin.addCases_right,right]
      split
      case isFalse no => exact (no other).elim
      rename_i witness
      have h := witness.choose_spec w
      rcases e : witness.choose with b | i | f <;> rw [e] at h <;>
        simpa [inputs,more] using h
  apply (reconstruct_wires ..).mp
  exact ⟨more,big,cost,supply,fun j => (source j).choose,
    fun w _ => funext fun j => (source j).choose_spec w⟩

/-- Every input to the comparison circuit must come from the priced
    declaration y, a free bit or a constant. One fixed comparison circuit
    suffices. No particular placement of the declared bits is needed. -/
theorem trade_gates_for_bits {J : Type} {n : Nat} {y : W → O → Bool} {z : W → Bits n}
    {access : W → J → Bool} (small : withConstants free ⟶[eval, (fun _ => True), c, k] y)
    (allowed : ∀ j, (∃ p, ∀ w, y w p = access w j) ∨
      ∃ i, ∀ w, Sum.elim id (free w) i = access w j)
    (recover : access ⟶[eval, (fun _ => True), u] z) :
    withConstants free ⟶[eval, (fun _ => True), c, k+u] z := by
  obtain ⟨q,cost,feed,read,ok⟩ := recover
  let run := fun w => q.evaluate eval (access w ∘ feed)
  let extra (w : W) (i : Fin u) :=
    if h : i.val < q.computedGates.length then run w (q.computedGates.get ⟨_,h⟩) else false
  apply fill small extra
  intro j
  have eq (w) : run w (read j) = z w j := congrFun (ok w trivial) j
  cases op : q.computed (read j) with
  | false =>
    have inp (w) : access w (feed (read j)) = z w j :=
      (q.evaluate_input eval (access w ∘ feed) _ op).symm.trans (eq w)
    rcases allowed (feed (read j)) with ⟨p,h⟩ | ⟨b|i,h⟩
    · exact .inl ⟨p,fun w => (h w).trans (inp w)⟩
    · exact .inr ⟨.inl b,fun w => (h w).trans (inp w)⟩
    · exact .inr ⟨.inr (.inl i),fun w => (h w).trans (inp w)⟩
  | true =>
    have mem : read j ∈ q.computedGates := List.mem_filter.mpr ⟨List.mem_finRange _,op⟩
    obtain ⟨l,h⟩ := List.mem_iff_get.mp mem
    refine .inr ⟨.inr (.inr (l.castLE cost)),fun w => ?_⟩
    change extra w _ = _
    simp [extra,l.isLt]
    exact (congrArg (run w) h).trans (eq w)

/-- This consumes the fixed substitutions from PoUW.residual. Inputs
    must be accessible under the study's conventions. The decoder is
    allowed to read each remaining computed gate as one extra bit.
    No identification of a matrix or weight appears in these premises. -/
theorem recover_trace {P : Type} (C : CircuitDescription Op)
    (τ : W → C.Trace) (v : W → P → Bool) (credit : List P)
    (raw : ∀ g, C.computed g = false → ∃ i, ∀ w, Sum.elim id (free w) i = τ w g)
    (small : withConstants free ⟶[eval, (fun _ => True), c, k] (fun w (p : {p // p ∈ credit}) => v w p.val))
    (r : List (C.Gate × P)) (used : r.map Prod.snd = credit)
    (count : (C.computedGates.filter fun g => (r.lookup g).isNone).length ≤ u)
    (same : ∀ w, replay C eval r (inputs C (τ w)) (v w) = τ w) :
    withConstants free ⟶[eval, (fun _ => True), c, k+u] τ := by
  refine trade_gates_for_bits small ?_ (rebuild_trace eval C (fun _ => True) τ v credit r used count
    (fun w _ => same w))
  rintro (g|p)
  · cases op : C.computed g with
    | true => exact .inr ⟨.inl false,fun w => by simp [given,inputs,op]⟩
    | false =>
      obtain ⟨i,h⟩ := raw g op
      exact .inr ⟨i,fun w => by simpa [given,inputs,op] using h w⟩
  · exact .inl ⟨p,fun _ => rfl⟩

/-- The verifier argument need only supply actual sources for the
    credited bits when their prerequisite blocks are correct. The
    remaining budget u includes uncredited work and lost credits.
    No assumption about learning or the meaning of a MAC is used. -/
theorem from_credit {n t : Nat} {P B : Type}
    (C : CircuitDescription Op) (x : W → C.Trace)
    (raw : ∀ g, C.computed g = false → ∃ i, ∀ w, Sum.elim id (free w) i = x w g)
    (D : CircuitDescription Op) (values : W → D.Trace)
    (reg : D.Gate → Bool) (group : D.Gate → Fin n)
    (policy : D.policy reg group c k = true)
    (fixed : ∀ g, D.computed g = false → reg g = true → ∃ i, ∀ w, free w i = values w g)
    (js : List (Fin n)) (count : js.length ≤ t)
    (correct : ∀ j ∈ js, ∀ g ∈ D.groupGates group j, ∀ w, D.correctAt eval (values w) g)
    (positions : List P) (read : P → D.Gate) (needs : P → List B) (excluded : B → Bool)
    (good : W → B → Prop) (clear : ∀ b, excluded b = false → ∀ w, good w b)
    (work : Matches (fun _ => True) (fun w => C.evaluate eval (x w)) (fun w => values w ∘ read)
      (· ∈ C.computedGates) (eligible (fun _ => True) positions needs good))
    (distinct : DistinctOn (fun _ => True) (fun w => values w ∘ read) (credited positions needs excluded))
    (localBit : ∀ p ∈ credited positions needs excluded, ∃ j ∈ js, D.touches group j (read p))
    (budget : C.computedGates.length ≤ (credited positions needs excluded).length + u) :
    withConstants free ⟶[eval, (fun _ => True), t*c, t*k + u] (fun w => C.evaluate eval (x w)) := by
  let credit := credited positions needs excluded
  let v := fun w => values w ∘ read
  obtain ⟨r,used,cost,ok⟩ := PoUW.residual C eval (fun _ : W => True)
    (fun w => C.evaluate eval (x w)) v (fun w _ => C.evaluate_correct eval (x w))
    positions needs excluded good (fun b h w _ => clear b h w) work distinct
  refine recover_trace C _ v credit ?_ ?_ r used (by omega) (fun w => ok w trivial)
  · intro g h
    obtain ⟨i,eq⟩ := raw g h
    exact ⟨i,fun w => (eq w).trans (C.evaluate_input eval (x w) g h).symm⟩
  · exact D.reconstruct_blocks eval reg group free values policy fixed js count correct
      (fun p : {p // p ∈ credit} => read p.val) (fun p => localBit p.val p.property)

/-- Full coverage follows by projection for any MAC interpretation.
    A different choice of operands uses the same trace theorem. -/
theorem MACs.from_trace {C : CircuitDescription Op} (m : MACs C) {τ : W → C.Trace}
    (small : withConstants free ⟶[eval, (fun _ => True), c, k] τ) : m.phi3 eval free τ 1 1 c k :=
  ⟨by decide,Nat.le_refl _,List.finRange _,List.nodup_finRange _,Nat.le_refl _,
    Complexity.project eval _ small (fun i : m.Positions (List.finRange m.count) => m.weight i.1.val i.2)⟩

end Verity.Learning
