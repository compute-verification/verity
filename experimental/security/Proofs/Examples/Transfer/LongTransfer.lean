module

public import security.Proofs.Transfer.ProbedGroups
public import security.Proofs.Transfer.Groups
public import security.Proofs.Examples.Transfer.VaryingInputs
public import security.Proofs.Transfer.Sampling
public import security.Proofs.Examples.Transfer.LongLaws
public import security.Proofs.Examples.Transfer.Positive
public import security.Proofs.Examples.Transfer.RobustProducts

/-! For a frequent family of reports with at most e erroneous cells,
    recover arbitrary private outputs on every draw. The private task
    and checking a random sample enter only in the security theorem. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.LongDot
open Verity Program InputComplexity Classical
open FullHash (raw Listed)
open Positive (ids distinct_ids length_ids)
open EdgeProducts (X Ports Draw)

variable {t m n h e keep d q s num den r u maxDegree : Nat}
  {C : CircuitDescription BitOp} {xs : List (Bits h)} {V : Type} {rs : List (V → Bool)}
  {b : Cost}

def wrong (Y report : Draw V h → Cell t m × Slot n → Bool)
    (w : Draw V h) (i : Cell t m) :=
  (pairs (List.finRange n) (List.finRange 5)).any fun a => decide (report w (i,a) ≠ Y w (i,a))

private theorem ports (x : Bits h) (p : Ports V h) :
    (∃ b, ∀ z, X (x,z) p = b) ∨
      ∃ (v : V) (f : Bool → Bool), ∀ z, X (x,z) p = f (z v) := by
  rcases p with p|v
  · exact .inl ⟨raw x p,fun _ => rfl⟩
  exact .inr ⟨v,id,fun _ => rfl⟩

theorem correct_cell {Y report : Draw V h → Cell t m × Slot n → Bool}
    {w : Draw V h} {i : Cell t m} (hz : wrong Y report w i ≠ true) (a : Slot n) :
    report w (i,a) = Y w (i,a) :=
  byContradiction fun ne => hz (List.any_eq_true.mpr
    ⟨a,pairs_mem.mpr ⟨List.mem_finRange _,List.mem_finRange _⟩,decide_eq_true ne⟩)

/-- Retain rows of the report in which the actual gates inherit
    the tested distinctions, regardless of which rows were wrong. -/
theorem witnessed [Listed V] (x : Bits h) (Y : Draw V h → Cell t m × Slot n → Bool)
    (check : Tests u maxDegree (fun z => Y (x,z))) (coins : Uniform rs)
    (retain : keep + 2*u*d*maxDegree + 256*e ≤ t*(m*m))
    (feed : C.Gate → Ports V h) (pin : Cell t m × Slot n → C.Gate)
    (high : (63*128)^(d+1)*rs.length < (64*127)^(d+1)*hits rs (fun z =>
      (ids t m).countP (wrong Y (fun w => trace C feed X w ∘ pin) (x,z)) ≤ e)) :
    let atPin z p := trace C feed X (x,z) (pin p)
    ∃ js : List (Cell t m), js.Nodup ∧ keep ≤ js.length ∧
      (∀ i ∈ js, ∀ j ∈ js, ∀ a b, (∀ z, atPin z (i,a) = atPin z (j,b)) → (i,a) = (j,b)) ∧
      (∀ i ∈ js, ∀ a p (f : Bool → Bool), ¬∀ z, atPin z (i,a) = f (X (x,z) p)) ∧
      ∀ i ∈ js, ∀ j ∈ js, ∀ a b (P : Bool → Bool → Prop),
        Forceable 6 (fun z => P (Y (x,z) (i,a)) (Y (x,z) (j,b))) →
        ∃ z, P (atPin z (i,a)) (atPin z (j,b)) := by
  let draw (z : V → Bool) := (x,z)
  let values z := Y (x,z)
  let bad z := wrong Y (fun w => trace C feed X w ∘ pin) (draw z)
  exact probed_groups (d := d) (e := e) (r := 128) (n := keep)
    draw (ids t m) distinct_ids pin values check.locality
    (ports x) check.different (by
      intro i a b
      obtain ⟨l,size,h⟩ := check.constant i a b
      exact ⟨l,by omega,h⟩) check.single Listed.items Listed.all coins bad
    (fun _ _ hz a => correct_cell hz a)
    high (by rw [length_ids]; exact retain)

/-- Two ways to bound the private output. Use one NAND per block to
    bound all communication, or one block to bound the external inputs
    of the selected outputs. -/
def budgets (b : Cost) (L s n q : Nat) :=
  (1 ≤ b.cLoc ∧ 2 ≤ b.kLoc ∧ s+n*5*(2*s+q) ≤ b.cTot ∧ 2*(s+n*5*(2*s+q)) ≤ b.kTot) ∨
  (L+s ≤ b.cLoc ∧ min (2*s) (s+q) ≤ b.kLoc ∧ L+s ≤ b.cTot ∧ min (2*s) (s+q) ≤ b.kTot)

theorem transfer [Listed V] (Y : Draw V h → Cell t m × Slot n → Bool)
    (tests : ∀ x, Tests u maxDegree (fun z => Y (x,z)))
    (pos : 0 < n) (coins : Uniform rs)
    (tail : den * (63*128)^(d+1) ≤ num * (64*127)^(d+1))
    (retain : keep + 2*u*d*maxDegree + 256*e ≤ t*(m*m))
    (feed : C.Gate → Ports V h) (pin : Cell t m × Slot n → C.Gate)
    (large : num * (pairs xs rs).length < den * hits (pairs xs rs)
      (fun w => (ids t m).countP (wrong Y (fun w => trace C feed X w ∘ pin) w) ≤ e)) :
    keep*(n*5) ≤ C.computedGates.length ∧
    (C.computedGates.length ≤ keep*(n*5)+s → budgets b (keep*(n*5)) s n q →
      ∀ read : Fin q → C.Gate,
      DistributionalComm (pairs xs rs) Prod.fst xs raw b (fun _ => True)
        (fun w => trace C feed X w ∘ read)) := by
  let report w := trace C feed X w ∘ pin
  obtain ⟨x,many⟩ := large_fiber (Nat.pow_pos (by decide)) tail large
  let draw (z : V → Bool) := (x,z)
  let bad z := wrong Y report (draw z)
  have high : (63*128)^(d+1)*rs.length <
      (64*127)^(d+1)*hits rs (fun z => (ids t m).countP (bad z) ≤ e) := by
    have same (E : Draw V h → Prop) :
        hits (rs.map (Prod.mk x)) (fun w => E w ∧ w.1 = x) = hits rs (fun z => E (x,z)) := by
      simp [hits,List.countP_map,Function.comp_def]
    rw [List.length_map,same] at many
    exact many
  let slots := pairs (List.finRange n) (List.finRange 5)
  have size : slots.length = n*5 := by simp [slots]
  have check := tests x
  have covered := witnessed x Y check coins retain feed pin high
  obtain ⟨js,nd,enough,diff,fresh,both⟩ := covered
  have zero i (hi : i ∈ js) j (hj : j ∈ js) (ne : i ≠ j) a b :
      ∃ z, trace C feed X (draw z) (pin (i,a)) = false ∧
        trace C feed X (draw z) (pin (j,b)) = false :=
    both i hi j hj a b (fun u v => u = false ∧ v = false) (check.zeros i j ne a b)
  have uniq : slots.Nodup := pairs_unique (List.nodup_finRange _) (List.nodup_finRange _)
  have step := groups_of_outputs (b := b) (task := Prod.fst) (ws := pairs xs rs)
    (data := raw) (xs := xs) (g := 0) (K := 0) (s := s) (q := q) (feed := feed) (X := X)
    js nd slots uniq (by rintro ⟨a,b⟩; simp [slots]) (by rw [size]; omega) pin
    (fun i hi j hj a b eq => diff i hi j hj a b (fun _ => eq _))
    (fun i hi a p eq => fresh i hi a p id (fun _ => eq _)) (by
      intro i hi j hj ne a b
      obtain ⟨z,w⟩ := zero i hi j hj ne a b
      exact ⟨draw z,w⟩)
  rw [size] at step
  have le := Nat.mul_le_mul_right (n*5) enough
  refine ⟨Nat.le_trans le step.1,?_⟩
  intro room budget read
  rcases budget with ⟨hc,hk,work,bits⟩|⟨hc,hk,work,bits⟩
  · exact step.2 (Nat.le_trans room (Nat.add_le_add_right le s))
      (EdgeProducts.inputs_of_large large hc hk) hc hk (by simpa using work)
      (by simpa using bits) read
  have many : keep * (n*5) ≤ (Verity.Transfer.varying C feed (X ∘ draw)).length := by
    apply Nat.le_trans le
    rw [← size,← pairs_length]
    apply varying.count (pairs js slots) (pairs_unique nd uniq) pin
    · rintro ⟨i,a⟩ hi
      exact fresh i (pairs_mem.mp hi).1 a
    rintro ⟨i,a⟩ hi ⟨j,b⟩ hj pol eq
    have mi := (pairs_mem.mp hi).1
    have mj := (pairs_mem.mp hj).1
    cases pol
    · exact diff i mi j mj a b (fun z => by simpa [trace] using eq z)
    have neq (z) (same : trace C feed X (draw z) (pin (i,a)) =
        trace C feed X (draw z) (pin (j,b))) : False := by
      have h := eq z
      change trace C feed X (draw z) (pin (i,a)) =
        (trace C feed X (draw z) (pin (j,b)) ^^ true) at h
      simp [same] at h
    by_cases ij : i = j
    · subst j
      by_cases ab : a = b
      · exact Prod.ext rfl ab
      obtain ⟨z,h⟩ := both i mi i mj a b Eq (check.equal i a b ab)
      exact (neq z h).elim
    obtain ⟨z,h,g⟩ := zero i mi j mj ij a b
    exact (neq z (h.trans g.symm)).elim
  have positive := Nat.lt_of_lt_of_le
    (Nat.pos_of_mul_pos_left (Nat.lt_of_le_of_lt (Nat.zero_le _) large))
    (show hits (pairs xs rs) _ ≤ (pairs xs rs).length from List.countP_le_length)
  exact EdgeProducts.of_varying (b := b) (feed := feed) read x id
    many positive room hc hk work bits

open SPOT

/-- Uniform checks of whole cells, with replacement. All pins are fixed
    before sampling. The prover may select its private wires afterward. -/
theorem sampled_security {a : Nat} [Listed V] (Y : Draw V h → Cell t m × Slot n → Bool)
    (tests : ∀ x, Tests u maxDegree (fun z => Y (x,z)))
    (pos : 0 < n) (coins : Uniform rs)
    (security : 0 < a) (depth : d + 1 = 89*a)
    (retain : keep + 2*u*d*maxDegree + 256*e ≤ t*(m*m))
    (nonempty : 0 < t*(m*m)) (enough : t*(m*m) ≤ r*(e+1))
    (room : C.computedGates.length ≤ keep*(n*5)+s)
    (budget : budgets b (keep*(n*5)) s n q)
    {Q : Bits h → Bits q → Prop} (hard : Task.Hard xs (Comm raw · b) Q 1 (2^a))
    (feed : C.Gate → Ports V h) (pin : Cell t m × Slot n → C.Gate)
    (out : List (Cell t m) × Unit → Fin q → C.Gate) :
    let fail := wrong Y (fun w => trace C feed X w ∘ pin)
    Task.Joint (pairs (pairs xs rs) (pairs (draws (ids t m) (r*a)) [()])) (fun p => p.1.1)
      (fun p => ∀ i ∈ p.2.1, fail p.1 i ≠ true)
      (fun p => trace C feed X p.1 ∘ out p.2) Q 2 (2^a) := by
  intro fail
  have tail : 2^a * (63*128)^(d+1) ≤ 1 * (64*127)^(d+1) := by
    rw [depth,Nat.one_mul,Nat.pow_mul,Nat.pow_mul,← Nat.mul_pow]
    exact Nat.pow_le_pow_left (by decide) a
  have res := audit (ws := pairs xs rs) (task := Prod.fst) (r := r) (e := e)
    (ids t m) (by rwa [length_ids]) (by rwa [length_ids]) security fail
    (fun z w => trace C feed X w ∘ out z) hard (fun large z =>
      (transfer (b := b) (e := e) Y tests pos coins tail retain feed pin
        (by rwa [Nat.one_mul])).2 room budget (out z))
  apply joint_of_either (a := 2) (b := 1)
  rw [Nat.one_mul]
  exact res

end Verity.Transfer.LongDot
