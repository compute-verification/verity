module

public import verity.protocols.accounting.compute.Batch
public import verity.protocols.proof.Sampling
public import security.Proofs.Accounting.Compute.Conditional
public import security.Proofs.Complexity.Trace
public import security.Proofs.Finite

/-! Transfer to the actual circuit. A sampling inequality and a separate
    agreement or source hypothesis concern the same surviving positions. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Compute
open Replay
variable {Block Pos : Type} {Op : Nat → Type}

/-- Supply only the surviving positions, even if the full tuple and the
    declared tuple disagree everywhere else. Each excluded bit adds at
    most event gate to the cost of recovering the whole trace. -/
theorem restrict_positions {W : Type} {c : Nat}
    (C : CircuitDescription Op) (eval : ∀ {n}, Op n → Bits n → Bool)
    (E : W → Prop) (τ : W → C.Trace) (z declared : W → Pos → Bool)
    (positions : List Pos) (keep : Pos → Bool)
    (valid : ∀ a, E a → ∀ g, C.correctAt eval (τ a) g)
    (full : (available C τ z positions) ⟶[eval,E,c] τ)
    (agree : ∀ i ∈ positions.filter keep, ∀ a, E a → declared a i = z a i) :
    (available C τ declared (positions.filter keep)) ⟶[eval,E,c + (positions.length - (positions.filter keep).length)] τ := by
  let lost := (positions.attach.filter fun i => ¬keep i.val).map (Sum.inr (α := C.Gate))
  have size : lost.length = positions.length - (positions.filter keep).length := by
    have total := List.length_eq_countP_add_countP keep (l := positions)
    unfold lost
    rw [List.length_map, ← List.countP_eq_length_filter, ← List.countP_eq_length_filter,
        List.countP_attach (p := fun i => ¬keep i)]
    omega
  rw [← size]
  refine Complexity.drop_wires C E _ τ Sum.inl eval valid ?_ full lost ?_
  · exact fun g h => ⟨.inl g,fun w _ => by simp [available,inputs,h]⟩
  rintro (g|i) outside
  · exact ⟨.inl g,fun _ _ => rfl⟩
  have kept : i.val ∈ positions.filter keep := by
    apply List.mem_filter.mpr
    refine ⟨i.property,Classical.byContradiction fun h => outside ?_⟩
    exact List.mem_map_of_mem (List.mem_filter.mpr ⟨List.mem_attach _ i,decide_eq_true h⟩)
  exact ⟨.inr ⟨i.val,kept⟩,agree _ kept⟩

/-- Count failures on the original sample space including aborts. -/
private theorem combine {Seed : Type} (pairs : List Seed) (ε : ErrorRate)
    {event samplingError agreementError goal : Seed → Prop} {enough : Prop}
    (sampling : enough ∨ hits pairs event ≤ ε.allowance pairs.length + hits pairs samplingError)
    (work : enough → ∀ w, event w → ¬agreementError w → goal w) :
    hits pairs (fun w => event w ∧ ¬goal w) ≤
      ε.allowance pairs.length + hits pairs samplingError + hits pairs agreementError := by
  rcases sampling with ok | rare
  · refine Nat.le_trans (hits.mono pairs ?_) (Nat.le_add_left _ _)
    intro w h
    exact Classical.byContradiction fun clean => h.2 (work ok w h.1 clean)
  · exact Nat.le_trans (hits.mono pairs (fun _ h => h.1)) (Nat.le_trans rare (Nat.le_add_right _ _))

/-- Agreement links the surviving declared bits to the corresponding bits
    of z throughout E. A separate argument prices the full tuple z jointly.
    Sampling bounds what can be lost when only the surviving bits are supplied.
    C can depend on the sample pair but is fixed across E for each pair. -/
theorem trace_recovery {W Seed : Type} {c : Nat} (pairs : List Seed) (b : Batch Pos Block) (k : Nat) (ε : ErrorRate) (M : Block → Bool)
    (event samplingError agreementError : Seed → Prop)
    (sampling : ¬(b.survivors M).length < k ∨
      hits pairs event ≤ ε.allowance pairs.length + hits pairs samplingError)
    (C : Seed → CircuitDescription Op)
    (eval : ∀ {n}, Op n → Bits n → Bool) (E : W → Prop)
    (τ : ∀ w, W → (C w).Trace) (z declared : Seed → W → Pos → Bool)
    (valid : ∀ w a, E a → ∀ g, (C w).correctAt eval (τ w a) g)
    (full : ∀ w, event w → ¬agreementError w →
      (available (C w) (τ w) (z w) b.positions) ⟶[eval,E,c] (τ w))
    (agreement : ∀ w, event w → ¬agreementError w →
      ∀ i ∈ b.survivors M, ∀ a, E a → declared w a i = z w a i) :
    hits pairs (fun w => event w ∧
      ¬((available (C w) (τ w) (declared w) (b.survivors M))
        ⟶[eval,E,c + (b.positions.length - k)] (τ w))) ≤
      ε.allowance pairs.length + hits pairs samplingError + hits pairs agreementError := by
  apply combine pairs ε sampling
  intro safe w h clean
  have enough := Nat.le_of_not_gt safe
  obtain ⟨q,cost,ok⟩ := restrict_positions (C w) eval E (τ w) (z w) (declared w) b.positions
    (fun i => (b.needs i).all fun j => !M j) (valid w) (full w h clean) (agreement w h clean)
  unfold Batch.survivors at enough
  exact ⟨q, Nat.le_trans cost (Nat.add_le_add_left (Nat.sub_le_sub_left enough _) _),ok⟩

/-- An alternative when we can locate distinct computed sources for
    surviving bits alone. The budget counts all actual computed gates.
    This proof needs no hypothesis about the excluded positions. -/
theorem trace_recovery_of_matches {W Seed : Type} {u : Nat} (pairs : List Seed) (b : Batch Pos Block) (k : Nat) (ε : ErrorRate) (M : Block → Bool)
    (event samplingError matchError : Seed → Prop)
    (sampling : ¬(b.survivors M).length < k ∨
      hits pairs event ≤ ε.allowance pairs.length + hits pairs samplingError)
    (C : Seed → CircuitDescription Op)
    (eval : ∀ {n}, Op n → Bits n → Bool) (E : W → Prop)
    (τ : ∀ w, W → (C w).Trace) (declared : Seed → W → Pos → Bool)
    (budget : ∀ w, (C w).computedGates.length ≤ u + k)
    (valid : ∀ w a, E a → ∀ g, (C w).correctAt eval (τ w a) g)
    (matched : ∀ w, event w → ¬matchError w →
      Matches E (τ w) (declared w) (· ∈ (C w).computedGates) (· ∈ b.survivors M))
    (separate : ∀ w, event w → ¬matchError w →
      DistinctOn E (declared w) (b.survivors M)) :
    hits pairs (fun w => event w ∧
      ¬((available (C w) (τ w) (declared w) (b.survivors M)) ⟶[eval,E,u] (τ w))) ≤
      ε.allowance pairs.length + hits pairs samplingError + hits pairs matchError := by
  apply combine pairs ε sampling
  intro safe w h clean
  have enough := Nat.le_of_not_gt safe
  obtain ⟨r,used,cost,ok⟩ := residual_of_matches (C w) eval E (τ w) (declared w)
    (valid w) (b.survivors M) (matched w h clean) (separate w h clean)
  have cap := budget w
  exact recover_trace eval (C w) E (τ w) (declared w) _ r used (by omega) ok

/-- One public budget u for all eligible openings of d. Sampling and agreement
    refer to the same x. The block type and cost c x can vary with x. -/
theorem trace_recovery_of_opening {W Seed X D : Type} {B : X → Type} {u : Nat}
    (pairs : List Seed) (k : Nat) (ε : ErrorRate) (opens : D → X → Prop) (d : D) (eligible : X → Prop)
    (b : ∀ x, Batch Pos (B x)) (M : ∀ x, B x → Bool) (c : X → Nat)
    (event samplingError agreementError : Seed → Prop)
    (sampling : hits pairs (fun w => event w ∧
        ¬∃ x, opens d x ∧ eligible x ∧ ¬((b x).survivors (M x)).length < k) ≤
      ε.allowance pairs.length + hits pairs samplingError)
    (budget : ∀ x, opens d x → eligible x →
      c x + ((b x).positions.length - k) ≤ u)
    (C : Seed → CircuitDescription Op)
    (eval : ∀ {n}, Op n → Bits n → Bool) (E : W → Prop)
    (τ : ∀ w, W → (C w).Trace) (z declared : X → Seed → W → Pos → Bool)
    (valid : ∀ w a, E a → ∀ g, (C w).correctAt eval (τ w a) g)
    (full : ∀ x, opens d x → eligible x → ∀ w, event w → ¬agreementError w →
      (available (C w) (τ w) (z x w) (b x).positions) ⟶[eval,E,c x] (τ w))
    (agreement : ∀ x, opens d x → eligible x → ∀ w, event w → ¬agreementError w →
      ∀ i ∈ (b x).survivors (M x), ∀ a, E a → declared x w a i = z x w a i) :
    hits pairs (fun w => event w ∧ ¬∃ x, opens d x ∧ eligible x ∧ ¬((b x).survivors (M x)).length < k ∧
      ((available (C w) (τ w) (declared x w) ((b x).survivors (M x)))
        ⟶[eval,E,u] (τ w))) ≤
      ε.allowance pairs.length + hits pairs samplingError + hits pairs agreementError := by
  by_cases ok : ∃ x, opens d x ∧ eligible x ∧ ¬((b x).survivors (M x)).length < k
  · obtain ⟨x,hx,h,safe⟩ := ok
    refine Nat.le_trans (hits.mono pairs ?_) (trace_recovery pairs (b x) k ε (M x)
      event samplingError agreementError (.inl safe) C eval E τ (z x) (declared x) valid
      (full x hx h) (agreement x hx h))
    rintro w ⟨yes,fail⟩
    refine ⟨yes,?_⟩
    rintro ⟨q,cost,correct⟩
    exact fail ⟨x,hx,h,safe,q,Nat.le_trans cost (budget x hx h),correct⟩
  · exact Nat.le_trans (hits.mono pairs (fun _ h => ⟨h.1,ok⟩))
      (Nat.le_trans sampling (Nat.le_add_right _ _))

end Verity.Compute
