module

public import Definitions.Model.Circuits
public import Proofs.Slowdown.CutCharged
public import Proofs.Slowdown.Secure

/-!
# Inference circuits and training circuits: the proofs

`InferenceBounded` is `HECharged` at the partition of the developer's circuit into the declared blocks and one block
of the undeclared gates, charged whole (`split`). That block holds whole at most its own gates of MACs and reads at
most `f` gates a gate, so the blocks read at most `n k + f U` between them and the declared blocks' squares sum to
at most `n k²`. The count `N ≤ U + T + ½ √(S O / q) + ½ √(S T / (q b))` is then at most
`n (k + α) + R + p √N` at `O ≤ o N` (`count_le`), and a number at most `s + p √N` is at most
`((p + √(p² + 4 s)) / 2)²` (`le_of_le_add_mul_sqrt`).

`WorkAccounted`: every computed gate of the developer's circuit is in a window, each window's undeclared gates are
at most their work, and their work is at most what the compute rate leaves beside the declared gates' (`work_outside`).
-/

@[expose] public section

namespace Slowdown.SecurityProofs

open Verity ResourceAccounting ResourceAccounting.SecurityProofs.Actual Finset Slowdown.Security Slowdown.Cut

/-- A number at most `s + p √N` is at most `((p + √(p² + 4 s)) / 2)²`. -/
theorem le_of_le_add_mul_sqrt {N s p : ℝ} (hN : 0 ≤ N) (hs : 0 ≤ s) (hp : 0 ≤ p) (h : N ≤ s + p * √N) :
    N ≤ ((p + √(p ^ 2 + 4 * s)) / 2) ^ 2 := by
  have hD : 0 ≤ √(p ^ 2 + 4 * s) := Real.sqrt_nonneg _
  have hD2 : √(p ^ 2 + 4 * s) ^ 2 = p ^ 2 + 4 * s := Real.sq_sqrt (by positivity)
  have hx : 0 ≤ √N := Real.sqrt_nonneg _
  have hx2 : √N ^ 2 = N := Real.sq_sqrt hN
  have hle : √N ≤ (p + √(p ^ 2 + 4 * s)) / 2 := by
    by_contra hlt
    rw [not_le] at hlt
    nlinarith [mul_pos (sub_pos.2 hlt) (show (0 : ℝ) < √N - (p - √(p ^ 2 + 4 * s)) / 2 by linarith)]
  calc N = √N ^ 2 := hx2.symm
    _ ≤ ((p + √(p ^ 2 + 4 * s)) / 2) ^ 2 := pow_le_pow_left₀ hx hle 2

/-- A square root is at most `B ≥ 0` where its argument is at most `B²`. -/
theorem sqrt_le_of_le_sq {A B : ℝ} (hB : 0 ≤ B) (h : A ≤ B ^ 2) : √A ≤ B := (Real.sqrt_le_left hB).2 h

/-- **The count in closed form.** A count `N ≤ X + workHEOn (n k + f U) (n k²) q b O` with `X ≤ U` and at most `o`
output wires a MAC is at most `macBound` at the `R` of `U` undeclared gates. -/
theorem count_le {n k f U X : ℕ} {q b o N O : ℝ} (hq : 0 < q) (hb : 0 < b) (ho : 0 ≤ o) (hN : 0 ≤ N) (hO : O ≤ o * N)
    (hX : X ≤ U) (h : N ≤ (X : ℝ) + workHEOn (n * k + f * U) (n * k ^ 2) q b O) :
    N ≤ macBound n k q b o (unaccountedMacs n k f U q b) := by
  have hqb : 0 < q * b := mul_pos hq hb
  have hk : (0 : ℝ) ≤ k := Nat.cast_nonneg k
  have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  have hf : (0 : ℝ) ≤ f := Nat.cast_nonneg f
  have hU : (0 : ℝ) ≤ U := Nat.cast_nonneg U
  have hXU : (X : ℝ) ≤ U := Nat.cast_le.2 hX
  have h1 : √(((n * k ^ 2 : ℕ) : ℝ) * O / q) ≤ k * √(n * o / q) * √N := by
    refine sqrt_le_of_le_sq (by positivity) ?_
    rw [mul_pow, mul_pow, Real.sq_sqrt (by positivity), Real.sq_sqrt hN]
    push_cast
    rw [div_le_iff₀ hq]
    have : (n : ℝ) * k ^ 2 * O ≤ n * k ^ 2 * (o * N) := mul_le_mul_of_nonneg_left hO (by positivity)
    calc (n : ℝ) * k ^ 2 * O ≤ n * k ^ 2 * (o * N) := this
      _ = k ^ 2 * (n * o / q) * N * q := by field_simp
  have h2 : √(((n * k ^ 2 : ℕ) : ℝ) * ((n * k + f * U : ℕ) : ℝ) / (q * b)) ≤
      n * √(k ^ 3 / (q * b)) + k * √(n * f * U / (q * b)) := by
    refine sqrt_le_of_le_sq (by positivity) ?_
    have ha : √((k : ℝ) ^ 3 / (q * b)) ^ 2 = k ^ 3 / (q * b) := Real.sq_sqrt (by positivity)
    have hc : √((n : ℝ) * f * U / (q * b)) ^ 2 = n * f * U / (q * b) := Real.sq_sqrt (by positivity)
    have hcross : 0 ≤ 2 * (n * √((k : ℝ) ^ 3 / (q * b))) * (k * √((n : ℝ) * f * U / (q * b))) := by positivity
    have hexp : (n * √((k : ℝ) ^ 3 / (q * b)) + k * √((n : ℝ) * f * U / (q * b))) ^ 2 =
        n ^ 2 * (k ^ 3 / (q * b)) + k ^ 2 * (n * f * U / (q * b)) +
          2 * (n * √((k : ℝ) ^ 3 / (q * b))) * (k * √((n : ℝ) * f * U / (q * b))) := by
      rw [add_sq, mul_pow, mul_pow, ha, hc]
      ring
    rw [hexp]
    push_cast
    have : (n : ℝ) * k ^ 2 * (n * k + f * U) / (q * b) =
        n ^ 2 * (k ^ 3 / (q * b)) + k ^ 2 * (n * f * U / (q * b)) := by
      field_simp
    linarith
  have hsum : N ≤ (n * (k + alphaHE k q b) + unaccountedMacs n k f U q b) + k / 2 * √(n * o / q) * √N := by
    unfold workHEOn at h
    unfold alphaHE unaccountedMacs
    push_cast at h ⊢
    have h1' := h1
    have h2' := h2
    push_cast at h1' h2'
    linarith [h1', h2', hXU]
  have hs : 0 ≤ n * (k + alphaHE k q b) + unaccountedMacs n k f U q b := by
    unfold alphaHE unaccountedMacs
    positivity
  exact le_of_le_add_mul_sqrt hN hs (by positivity) hsum

section Split

variable {C : Circuit} {B : ℕ} (Q : Fin B → Finset (Fin C.N))

open Classical in
/-- **The declared blocks and one block of the rest**: unit `u < B` is `Q u`, and unit `B` the computed gates in no
`Q u`. -/
noncomputable def split : Partition C (B + 1) where
  unit g := if C.isInput g = true then none else
    if h : ∃ u, g ∈ Q u then some (Classical.choose h).castSucc else some (Fin.last B)
  input_iff g := by
    by_cases hg : C.isInput g = true
    · simp [hg]
    · by_cases h : ∃ u, g ∈ Q u <;> simp [hg, h]

variable {Q}

theorem split_gates_castSucc (hd : ∀ u v, u ≠ v → Disjoint (Q u) (Q v)) (hc : ∀ u, Q u ⊆ C.computed) (u : Fin B) :
    (split Q).gates u.castSucc = Q u := by
  classical
  ext g
  rw [Partition.mem_gates]
  change (if C.isInput g = true then none else
    if h : ∃ u, g ∈ Q u then some (Classical.choose h).castSucc else some (Fin.last B)) = some u.castSucc ↔ g ∈ Q u
  by_cases hg : C.isInput g = true
  · rw [if_pos hg]
    refine ⟨fun h => by simp at h, fun h => ?_⟩
    have := (mem_filter.1 (hc u h)).2
    rw [hg] at this
    exact absurd this (by simp)
  · rw [if_neg hg]
    by_cases hex : ∃ u, g ∈ Q u
    · rw [dif_pos hex, Option.some.injEq, Fin.castSucc_inj]
      refine ⟨fun h => h ▸ Classical.choose_spec hex, fun h => ?_⟩
      by_contra hne
      exact disjoint_left.1 (hd _ _ hne) (Classical.choose_spec hex) h
    · rw [dif_neg hex, Option.some.injEq]
      exact ⟨fun h => absurd h.symm (Fin.castSucc_lt_last u).ne, fun h => absurd ⟨u, h⟩ hex⟩

theorem split_gates_last : (split Q).gates (Fin.last B) = C.computed \ univ.biUnion Q := by
  classical
  ext g
  rw [Partition.mem_gates, mem_sdiff, Circuit.computed, mem_filter, mem_biUnion]
  change (if C.isInput g = true then none else
    if h : ∃ u, g ∈ Q u then some (Classical.choose h).castSucc else some (Fin.last B)) = some (Fin.last B) ↔ _
  by_cases hg : C.isInput g = true
  · rw [if_pos hg]
    simp [hg]
  · rw [if_neg hg]
    have hg' : C.isInput g = false := by simpa using hg
    by_cases hex : ∃ u, g ∈ Q u
    · rw [dif_pos hex, Option.some.injEq]
      obtain ⟨u, hu⟩ := hex
      exact ⟨fun h => absurd h (Fin.castSucc_lt_last _).ne, fun h => absurd ⟨u, mem_univ _, hu⟩ h.2⟩
    · rw [dif_neg hex]
      exact ⟨fun _ => ⟨⟨mem_univ _, hg'⟩, fun ⟨u, _, hu⟩ => hex ⟨u, hu⟩⟩, fun _ => rfl⟩

end Split

/-- A set of gates reads at most `f` gates a gate from outside itself. -/
theorem card_into_le {C : Circuit} {f : ℕ} (hf : C.FanIn f) (S : Finset (Fin C.N)) : (C.into S).card ≤ f * S.card := by
  classical
  have hsub : C.into S ⊆ S.biUnion C.reads := fun a ha => by
    obtain ⟨-, g, hg, hag⟩ := (mem_filter.1 ha).2
    exact mem_biUnion.2 ⟨g, hg, hag⟩
  calc (C.into S).card ≤ (S.biUnion C.reads).card := card_le_card hsub
    _ ≤ ∑ g ∈ S, (C.reads g).card := card_biUnion_le
    _ ≤ ∑ _g ∈ S, f := sum_le_sum fun g _ => hf g
    _ = f * S.card := by rw [sum_const, smul_eq_mul, mul_comm]

theorem cut_fanIn {L : Type*} (A : Placed L) (S : Finset (Fin A.N)) {f : ℕ} (hf : A.FanIn f) : (A.cut S).FanIn f :=
  fun (g : Fin A.N) => by
    change (if g ∈ S then A.reads g else ∅).card ≤ f
    split_ifs
    · exact hf g
    · simp

/-- Every MAC has a gate. -/
theorem one_le_card_mac {C : Circuit} {ι : Type} (W : Work C ι) (s : W.Mac) : 1 ≤ (W.mac s).card :=
  card_pos.2 ((W.M s.1).mac_connected s.2).1

theorem InferenceBounded : Guarantees.InferenceBounded := by
  classical
  intro L E _ F c k n f U βw βx b o Y hw hx hb ho hY M hI hU hf
  rintro ⟨ι, V, _, _, _, W, val, hval, hshare, hH, hE, hO, hlt⟩
  obtain ⟨B, hB, Q, hd, hQ, hck⟩ := hI
  have hc : ∀ u, Q u ⊆ (M.circuit F).D.computed := fun u g hg =>
    (mem_inter.1 (hQ ▸ (mem_biUnion.2 ⟨u, mem_univ _, hg⟩ : g ∈ univ.biUnion Q))).1
  let P : Partition (M.circuit F).D (B + 1) := split Q
  let G : Finset (Fin (B + 1)) := univ.filter fun u => u ≠ Fin.last B
  have hGc : Gᶜ = {Fin.last B} := by
    ext u
    simp [G]
  have hlast : P.gates (Fin.last B) = M.undeclared F := by
    change (split Q).gates (Fin.last B) = _
    rw [split_gates_last, hQ]
    exact sdiff_inter_self_left _ _
  have hfan : (M.circuit F).D.FanIn f := cut_fanIn M.run.A _ hf
  have hUc : (P.gates (Fin.last B)).card ≤ U := hlast ▸ hU
  have hsumG : ∀ φ : Fin (B + 1) → ℕ, ∑ u ∈ G, φ u = ∑ u : Fin B, φ u.castSucc := fun φ => by
    rw [sum_filter, Fin.sum_univ_castSucc]
    simp [(Fin.castSucc_lt_last _).ne]
  have hreads : ReadsOn (M.circuit F) P G k (n * k + f * U) (n * k ^ 2) := by
    refine ⟨fun u hu => ?_, ?_, ?_⟩
    · obtain ⟨u', rfl⟩ := Fin.exists_castSucc_eq.2 (mem_filter.1 hu).2
      rw [show P.gates u'.castSucc = Q u' from split_gates_castSucc hd hc u']
      exact (hck u').2
    · rw [Fin.sum_univ_castSucc]
      refine Nat.add_le_add ?_ ?_
      · calc ∑ u : Fin B, ((M.circuit F).unregistered (P.gates u.castSucc)).card ≤ ∑ _u : Fin B, k :=
              sum_le_sum fun u _ => by
                rw [show P.gates u.castSucc = Q u from split_gates_castSucc hd hc u]
                exact (hck u).2
          _ = B * k := by simp
          _ ≤ n * k := Nat.mul_le_mul_right k hB
      · calc ((M.circuit F).unregistered (P.gates (Fin.last B))).card
            ≤ ((M.circuit F).D.into (P.gates (Fin.last B))).card :=
              card_le_card sdiff_subset
          _ ≤ f * (P.gates (Fin.last B)).card := card_into_le hfan _
          _ ≤ f * U := Nat.mul_le_mul_left f hUc
    · rw [hsumG]
      calc ∑ u : Fin B, ((M.circuit F).unregistered (P.gates u.castSucc)).card ^ 2 ≤ ∑ _u : Fin B, k ^ 2 :=
            sum_le_sum fun u _ => by
              rw [show P.gates u.castSucc = Q u from split_gates_castSucc hd hc u]
              exact Nat.pow_le_pow_left (hck u).2 2
        _ = B * k ^ 2 := by simp
        _ ≤ n * k ^ 2 := Nat.mul_le_mul_right _ hB
  have hcount := (Slowdown.Cut.SecurityProofs.HECharged ι V (M.circuit F) W val k (B + 1) c 1 (n * k + f * U)
    (n * k ^ 2) P G
    βw βx b hw hx hb hval hshare hH hE hreads).1
  have hX : ∑ u ∈ Gᶜ, (W.inside (P.gates u)).card ≤ U := by
    rw [hGc, sum_singleton]
    have := Slowdown.Cut.SecurityProofs.card_inside_mul_le W (P.gates (Fin.last B)) (γ := 1) (one_le_card_mac W)
    omega
  have hle := count_le (mul_pos hw hx) hb ho (Nat.cast_nonneg _) hO hX hcount
  exact absurd (hle.trans hY) (not_le.2 hlt)

theorem WorkAccounted : Guarantees.WorkAccounted := by
  intro L E _ F hw x_w hOn M hW hP hx
  change (M.undeclared F).card ≤ _
  have hsub : M.undeclared F ⊆ (univ : Finset (Fin F.n)).biUnion fun i =>
      (univ : Finset (Fin F.cuts.J)).biUnion fun j => M.window F i j \ M.declared := by
    intro g hg
    obtain ⟨hgc, hgd⟩ := mem_sdiff.1 hg
    have hin : g ∈ M.run.A.region (univ.biUnion F.server) (Set.Iio F.t) := by
      by_contra hno
      have : (M.circuit F).D.isInput g = true := cut_isInput_of_not_mem M.run.A hno
      simp [Circuit.computed, this] at hgc
    obtain ⟨hcomp, hxg, htg⟩ := (mem_region M.run.A).1 hin
    obtain ⟨i, -, hi⟩ := mem_biUnion.1 hxg
    obtain ⟨j, hj⟩ := cuts_exists_mem F.cuts (Set.mem_Iio.1 htg)
    exact mem_biUnion.2 ⟨i, mem_univ _, mem_biUnion.2 ⟨j, mem_univ _,
      mem_sdiff.2 ⟨(mem_region M.run.A).2 ⟨hcomp, hi, hj⟩, hgd⟩⟩⟩
  have hwin : ∀ i j, (M.window F i j \ M.declared).card ≤ hw.compute (F.server i) * F.len j - x_w i j := by
    intro i j
    have h1 : (M.window F i j \ M.declared).card ≤ M.run.A.work M.usage.π (M.window F i j \ M.declared) := by
      unfold Placed.work
      calc (M.window F i j \ M.declared).card = ∑ _g ∈ M.window F i j \ M.declared, 1 := by simp
        _ ≤ ∑ g ∈ M.window F i j \ M.declared, M.usage.π g := sum_le_sum fun g hg =>
            hP g ((mem_region M.run.A).1 (mem_sdiff.1 hg).1).1
    exact h1.trans (work_outside M.run.A hW (hOn i) _ _ M.declared (hx i j))
  calc (M.undeclared F).card ≤ _ := card_le_card hsub
    _ ≤ ∑ i, ((univ : Finset (Fin F.cuts.J)).biUnion fun j => M.window F i j \ M.declared).card := card_biUnion_le
    _ ≤ ∑ i, ∑ j, (M.window F i j \ M.declared).card := sum_le_sum fun i _ => card_biUnion_le
    _ ≤ F.undeclaredWork hw x_w := sum_le_sum fun i _ => sum_le_sum fun j _ => hwin i j

end Slowdown.SecurityProofs
