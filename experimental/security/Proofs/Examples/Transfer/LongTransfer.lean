import security.Proofs.Transfer.ProbedGroups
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

theorem transfer (port : Layout t m n h) (pos : 0 < n) (coins : Uniform rs)
    (tail : den * (63*128)^(d+1) ≤ num * (64*127)^(d+1))
    (retain : keep + 2*d*(m*m) + 256*e ≤ t*(m*m))
    (feed : C.Gate → Ports (Coin t m n) h) (pin : Cell t m × Slot n → C.Gate)
    (large : num * (pairs xs rs).length < den * hits (pairs xs rs)
      (fun w => (ids t m).countP (wrong port (fun w => trace C feed X w ∘ pin) w) ≤ e)) :
    keep*(n*5) ≤ C.computedGates.length ∧
    (C.computedGates.length ≤ keep*(n*5)+s → 1 ≤ b.cLoc → 2 ≤ b.kLoc →
      s+n*5*(2*s+q) ≤ b.cTot → 2*(s+n*5*(2*s+q)) ≤ b.kTot →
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
  have result := probed_groups (b := b) (task := Prod.fst) (ws := pairs xs rs)
    (data := raw) (xs := xs) (g := 0) (K := 0) (s := s) (q := q)
    (d := d) (e := e) (r := 128) (n := keep) (Δ := m*m)
    draw (ids t m) distinct_ids slots (pairs_unique (List.nodup_finRange _) (List.nodup_finRange _))
    (by rintro ⟨a,b⟩; simp [slots]) (by rw [size]; omega)
    pin table Prod.fst Prod.fst (cells m) (by simp [cells])
    (fun i => List.mem_map.mpr ⟨i.2,pairs_mem.mpr ⟨List.mem_finRange _,List.mem_finRange _⟩,rfl⟩)
    (ports port x) different constant single zeros Listed.items Listed.all coins bad ok
    high (by rw [length_ids]; exact retain)
  rw [size] at result
  refine ⟨result.1,fun room hc hk work bits =>
    result.2 room (EdgeProducts.inputs_of_large large hc hk) hc hk ?_ ?_⟩
  · simpa using work
  simpa using bits

open SPOT

/-- Uniform checks of whole cells, with replacement. All pins are fixed
    before sampling. The prover may select its private wires afterward. -/
theorem sampled_security {a : Nat} (port : Layout t m n h) (pos : 0 < n) (coins : Uniform rs)
    (security : 0 < a) (depth : d + 1 = 89*a)
    (retain : keep + 2*d*(m*m) + 256*e ≤ t*(m*m))
    (nonempty : 0 < t*(m*m)) (enough : t*(m*m) ≤ r*(e+1))
    (room : C.computedGates.length ≤ keep*(n*5)+s)
    (hc : 1 ≤ b.cLoc) (hk : 2 ≤ b.kLoc)
    (work : s+n*5*(2*s+q) ≤ b.cTot) (bits : 2*(s+n*5*(2*s+q)) ≤ b.kTot)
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
        (by rwa [Nat.one_mul])).2 room hc hk work bits (out z))
  apply joint_of_either (a := 2) (b := 1)
  rw [Nat.one_mul]
  exact res

end Verity.Transfer.LongDot
