import security.Proofs.Transfer.ProbedGroups
import security.Proofs.Transfer.Groups
import security.Proofs.Examples.Transfer.VaryingInputs
import security.Proofs.Transfer.Sampling
import security.Proofs.Examples.Transfer.LongCircuit
import security.Proofs.Examples.Transfer.LongTests
import security.Proofs.Examples.Transfer.Positive
import security.Proofs.Examples.Transfer.RobustProducts

/-! For a frequent family of reports with at most e erroneous cells,
    recover arbitrary private outputs on every draw. The private task
    and checking a random sample enter only in the security theorem. -/
set_option autoImplicit false
namespace Verity.Transfer.LongDot
open Verity Program InputComplexity Classical
open FullHash (raw Listed)
open Positive (ids distinct_ids length_ids)
open EdgeProducts (X Ports Draw)

variable {t m n h e keep d q s num den r : Nat}
  {C : CircuitDescription BitOp} {xs : List (Bits h)} {rs : List (Tape t m n)}
  {b : Cost}

def wrong (port : Layout t m n h) (report : Draw (Coin t m n) h → Cell t m × Slot n → Bool)
    (w : Draw (Coin t m n) h) (i : Cell t m) :=
  (pairs (List.finRange n) (List.finRange 5)).any fun a => decide (report w (i,a) ≠ T port w (i,a))

private def cells (m : Nat) (v : Fin t) :=
  (pairs (List.finRange m) (List.finRange m)).map (Prod.mk v)

private theorem ports (port : Layout t m n h) (x : Bits h) (p : Ports (Coin t m n) h) :
    (∃ b, ∀ z, X (x,applyMask port x z) p = b) ∨
      ∃ (v : Coin t m n) (f : Bool → Bool), ∀ z, X (x,applyMask port x z) p = f (z v) := by
  rcases p with p|⟨j,a|u⟩
  · exact .inl ⟨raw x p,fun _ => rfl⟩
  · exact .inr ⟨(j,.inl a),fun b => raw x (port (j,a)) ^^ b,fun _ => rfl⟩
  exact .inr ⟨(j,.inr u),id,fun _ => rfl⟩

/-- Two ways to bound the private output. Use one NAND per block to
    bound all communication, or one block to bound the external inputs
    of the full trace. -/
def budgets (b : Cost) (L s n q : Nat) :=
  (1 ≤ b.cLoc ∧ 2 ≤ b.kLoc ∧ s+n*5*(2*s+q) ≤ b.cTot ∧ 2*(s+n*5*(2*s+q)) ≤ b.kTot) ∨
  (L+s ≤ b.cLoc ∧ 2*s ≤ b.kLoc ∧ L+s ≤ b.cTot ∧ 2*s ≤ b.kTot)

theorem transfer (port : Layout t m n h) (pos : 0 < n) (coins : Uniform rs)
    (tail : den * (63*128)^(d+1) ≤ num * (64*127)^(d+1))
    (retain : keep + 2*d*(m*m) + 256*e ≤ t*(m*m))
    (feed : C.Gate → Ports (Coin t m n) h) (pin : Cell t m × Slot n → C.Gate)
    (large : num * (pairs xs rs).length < den * hits (pairs xs rs)
      (fun w => (ids t m).countP (wrong port (fun w => trace C feed X w ∘ pin) w) ≤ e)) :
    keep*(n*5) ≤ C.computedGates.length ∧
    (C.computedGates.length ≤ keep*(n*5)+s → budgets b (keep*(n*5)) s n q →
      ∀ read : Fin q → C.Gate,
      InformationalSimplicity (pairs xs rs) Prod.fst xs raw b (fun _ => True)
        (fun w => trace C feed X w ∘ read)) := by
  let report w := trace C feed X w ∘ pin
  obtain ⟨x,many⟩ := large_fiber (Nat.pow_pos (by decide)) tail large
  let draw z := (x,applyMask port x z)
  let bad z := wrong port report (draw z)
  have high : (63*128)^(d+1)*rs.length <
      (64*127)^(d+1)*hits rs (fun z => (ids t m).countP (bad z) ≤ e) := by
    have eq := permute (coins.perm _ (cancel port x))
      (fun z => (ids t m).countP (wrong port report (x,z)) ≤ e)
    unfold bad draw
    rw [eq]
    have same (E : Draw (Coin t m n) h → Prop) :
        hits (rs.map (Prod.mk x)) (fun w => E w ∧ w.1 = x) = hits rs (fun z => E (x,z)) := by
      simp [hits,List.countP_map,Function.comp_def]
    rw [List.length_map,same] at many
    exact many
  have ok z i (hz : bad z i ≠ true) a :
      trace C feed X (draw z) (pin (i,a)) = table z (i,a) := by
    have yes : report (draw z) (i,a) = T port (draw z) (i,a) :=
      byContradiction fun ne => hz (List.any_eq_true.mpr
        ⟨a,pairs_mem.mpr ⟨List.mem_finRange _,List.mem_finRange _⟩,decide_eq_true ne⟩)
    simpa [report,draw,T,cancel] using yes
  let slots := pairs (List.finRange n) (List.finRange 5)
  have size : slots.length = n*5 := by simp [slots]
  have covered := probed_groups (d := d) (e := e) (r := 128) (n := keep) (Δ := m*m)
    draw (ids t m) distinct_ids pin table Prod.fst Prod.fst (cells m) (by simp [cells])
    (fun i => List.mem_map.mpr ⟨i.2,pairs_mem.mpr ⟨List.mem_finRange _,List.mem_finRange _⟩,rfl⟩)
    (ports port x) different constant single Listed.items Listed.all coins bad ok
    high (by rw [length_ids]; exact retain)
  obtain ⟨js,nd,enough,diff,fresh,both⟩ := covered
  have zero i (hi : i ∈ js) j (hj : j ∈ js) (ne : i ≠ j) a b :
      ∃ z, trace C feed X (draw z) (pin (i,a)) = false ∧
        trace C feed X (draw z) (pin (j,b)) = false :=
    both i hi j hj a b (fun u v => u = false ∧ v = false) (zeros i j ne a b)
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
      obtain ⟨z,h⟩ := both i mi i mj a b Eq (equal i a b ab)
      exact (neq z h).elim
    obtain ⟨z,h,g⟩ := zero i mi j mj ij a b
    exact (neq z (h.trans g.symm)).elim
  have positive := Nat.lt_of_lt_of_le
    (Nat.pos_of_mul_pos_left (Nat.lt_of_le_of_lt (Nat.zero_le _) large))
    (show hits (pairs xs rs) _ ≤ (pairs xs rs).length from List.countP_le_length)
  exact (EdgeProducts.of_varying (b := b) (feed := feed) x (applyMask port x)
    many positive room hc hk work bits).select read

open SPOT

/-- Uniform checks of whole cells, with replacement. All pins are fixed
    before sampling. The prover may select its private wires afterward. -/
theorem sampled_security {a : Nat} (port : Layout t m n h) (pos : 0 < n) (coins : Uniform rs)
    (security : 0 < a) (depth : d + 1 = 89*a)
    (retain : keep + 2*d*(m*m) + 256*e ≤ t*(m*m))
    (nonempty : 0 < t*(m*m)) (enough : t*(m*m) ≤ r*(e+1))
    (room : C.computedGates.length ≤ keep*(n*5)+s)
    (budget : budgets b (keep*(n*5)) s n q)
    {Q : Bits h → Bits q → Prop} (hard : Task.Hard xs (Within raw · b) Q 1 (2^a))
    (feed : C.Gate → Ports (Coin t m n) h) (pin : Cell t m × Slot n → C.Gate)
    (out : List (Cell t m) × Unit → Fin q → C.Gate) :
    let fail := wrong port (fun w => trace C feed X w ∘ pin)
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
      (transfer (b := b) (e := e) port pos coins tail retain feed pin
        (by rwa [Nat.one_mul])).2 room budget (out z))
  apply joint_of_either (a := 2) (b := 1)
  rw [Nat.one_mul]
  exact res

end Verity.Transfer.LongDot
