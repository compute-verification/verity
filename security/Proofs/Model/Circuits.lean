module

public import Definitions.Model.Circuits
public import Proofs.Slowdown.CutCharged
public import Proofs.ResourceAccounting.Actual.Outside
public import Proofs.ResourceAccounting.Actual.ServerBlocks
public import Proofs.Slowdown.CutWitness
public import Proofs.Model.Resources

/-!
# Inference circuits and training circuits: the proofs

`BlocksBounded` is the count over a set of blocks (`bound_on`) with shared arrays (`count_shared`), at the
partition of the developer's circuit into the blocks and one block of the gates in none, charged whole (`split`),
`U` gates in all. That block holds whole at most its own gates of MACs and reads at most `f` gates a gate, so the
blocks read at most `T = n k + f U` between them. The count
`N ≤ U + T + F (k/2) √(B O / q) + F (k/2) √(B T / (q b))`
is then at most `n (k + F α) + R + p √N` at `O ≤ o N` (`count_le`), and a number at most `s + p √N` is at most
`((p + √(p² + 4 s)) / 2)²` (`le_of_le_add_mul_sqrt`). `InferenceBounded` is it at the declared blocks, the gates
in none the undeclared gates and the declared gates left out (`inference_inBlocks`).

`WorkAccounted`: every computed gate of the developer's circuit is in a window, and each window's undeclared gates
are at most their work, the work outside the declared circuit there (`used_work`). `TrainingNeedsWork` is
`InferenceBounded` read the other way, at the undeclared gates of `WorkAccounted`.

`MemoryAccounted` is `OutsideBounded` at the bits held and the registered inputs, a server carrying across a cut
only what it holds there (`carried_le_held`), and `LinksAccounted` is it at the bits delivered, their limit the
links' capacity over the window (`Limits`). `TrainingNeedsReads` is `BlocksBounded` read the other way, at the
windows as blocks (`ReadsAccounted`). `ReadsAccounted`: the windows are pairwise disjoint
and hold every computed gate of the developer's circuit; what a window reads there is what it reads in the actual
circuit (`cut_into`), a gate a bit; and outside the registered inputs that is at most what its server carries
across the cut that opens it plus what crosses the server's boundary (`width_into_region_inter_le_boundary`), which
is at most what is delivered (`reads_le_delivered`).

The witnesses are at the toy matmul run on one leaf, whose circuit is the toy whatever is declared
(`toyRun_circuit`), so it is a training circuit at the toy's arrays, prices, (H) and (E) (`training_of_toy`).
`InferenceBounded_nontrivial`'s undeclared gates are `InferenceBounded`'s own conclusion at the bound zero.
-/

@[expose] public section

namespace Verity.SecurityProofs

open Verity ResourceAccounting ResourceAccounting.SecurityProofs.Actual Finset Verity.Security Slowdown.Cut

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

/-- **The count over a set of blocks, with shared arrays.** The blocks of `G` each read at most `k` gates outside
`θ`, all the blocks read at most `T` between them, and the blocks outside `G` are charged whole. With the matmuls on
arrays no `ω + 1` of which are pairwise multiplied, (H) at `k` and (E) at `b`, `N` is at most the MACs the blocks
outside `G` hold whole and `T + F (k/2) √(|G| O / q) + F (k/2) √(|G| T / (q b))`. -/
theorem count_shared {ι ρ V : Type} [Fintype ι] [DecidableEq ι] [Fintype ρ] [DecidableEq V] {d : RegisteredCircuit}
    {W : Work d.D ι} {val : Finset (Fin d.D.N) → V} {k T ω m : ℕ} {Gr : SimpleGraph ρ}
    {A : ρ → Finset (Finset (Fin d.D.N))} {e : ι → ρ × ρ} {β : ρ → ℝ} {q b : ℝ} (P : Partition d.D m)
    (G : Finset (Fin m)) (hω : 0 < ω) (hβ : ∀ r, 0 ≤ β r) (hq : 0 < q) (hb : 0 < b) (hA : Arrays W Gr A e ω)
    (hval : ValuesInjective W val) (hqe : CostsAtLeast e β q) (hH : Assumptions.Hardness d A val β k)
    (hE : Assumptions.Exports W b) (hk : ∀ u ∈ G, (d.unregistered (P.gates u)).card ≤ k)
    (hT : ∑ u, (d.unregistered (P.gates u)).card ≤ T) :
    (W.N : ℝ) ≤ ((∑ u ∈ Gᶜ, (W.inside (P.gates u)).card : ℕ) : ℝ) + T +
      shareF ω * (k / 2 * √(G.card * W.O / q)) + shareF ω * (k / 2 * √(G.card * T / (q * b))) := by
  have hω1 : (1 : ℝ) ≤ ω := Nat.one_le_cast.2 hω
  have hF : (0 : ℝ) ≤ 2 * (1 - 1 / ω) := by
    have h1 : (0 : ℝ) ≤ 1 - 1 / ω := by
      rw [sub_nonneg, div_le_iff₀ (by linarith : (0 : ℝ) < ω)]
      linarith
    linarith
  have hpi := Slowdown.Cut.SecurityProofs.sharedArraysClique hω hβ hq hA hval hqe hH
  have hp : (0 : ℝ) ≤ 2 * (1 - 1 / ω) * (k ^ 2 / (4 * q)) :=
    mul_nonneg hF (div_nonneg (sq_nonneg _) (mul_pos four_pos hq).le)
  have hk2 : (0 : ℝ) ≤ k / 2 := div_nonneg (Nat.cast_nonneg k) zero_le_two
  have hg : (0 : ℝ) ≤ G.card := Nat.cast_nonneg _
  have hT0 : (0 : ℝ) ≤ T := Nat.cast_nonneg _
  have hdiv : (T : ℝ) / W.bY ≤ T / b := Slowdown.Cut.SecurityProofs.div_bY_le W hb hT0 hE
  have h1 : √(piMax d W k * G.card * Slowdown.Cut.SecurityProofs.outOn P W G) ≤
      shareF ω * (k / 2 * √(G.card * W.O / q)) := by
    rw [shareF, ← Slowdown.Cut.SecurityProofs.sqrt_scaled hk2, ← Real.sqrt_mul hF]
    refine Real.sqrt_le_sqrt ?_
    calc (piMax d W k : ℝ) * G.card * Slowdown.Cut.SecurityProofs.outOn P W G
        ≤ 2 * (1 - 1 / ω) * (k ^ 2 / (4 * q)) * G.card * W.O :=
          mul_le_mul (mul_le_mul_of_nonneg_right hpi hg)
            (Nat.cast_le.2 (Slowdown.Cut.SecurityProofs.outOn_le P W G)) (Nat.cast_nonneg _) (mul_nonneg hp hg)
      _ = 2 * (1 - 1 / ω) * ((k / 2) ^ 2 * (G.card * W.O / q)) := by ring
  have h2 : √(piMax d W k * G.card * (T / W.bY)) ≤ shareF ω * (k / 2 * √(G.card * T / (q * b))) := by
    rw [shareF, ← Slowdown.Cut.SecurityProofs.sqrt_scaled hk2, ← Real.sqrt_mul hF]
    refine Real.sqrt_le_sqrt ?_
    calc (piMax d W k : ℝ) * G.card * (T / W.bY)
        ≤ 2 * (1 - 1 / ω) * (k ^ 2 / (4 * q)) * G.card * (T / b) :=
          mul_le_mul (mul_le_mul_of_nonneg_right hpi hg) hdiv
            (div_nonneg hT0 (Slowdown.Cut.SecurityProofs.bY_nonneg W)) (mul_nonneg hp hg)
      _ = 2 * (1 - 1 / ω) * ((k / 2) ^ 2 * (G.card * T / (q * b))) := by ring
  have hwhole : ∑ u ∈ Gᶜ, ∑ a, (Slowdown.Cut.SecurityProofs.inBlock P W u a).card =
      ∑ u ∈ Gᶜ, (W.inside (P.gates u)).card :=
    sum_congr rfl fun u _ => (Slowdown.Cut.SecurityProofs.card_whole_eq P W u).symm
  have h := Slowdown.Cut.SecurityProofs.bound_on W P G hk hT
  rw [hwhole] at h
  linarith

/-- **The count in closed form.** A count `N ≤ X + T + F (k/2) √(B O / q) + F (k/2) √(B T / (q b))` at
`T = n k + f U`, with `X ≤ U`, `B ≤ n` and at most `o` output wires a MAC, is at most `macBound` at the `R` of `U`
undeclared gates. -/
theorem count_le {n k f U X B ω : ℕ} {q b o N O : ℝ} (hq : 0 < q) (hb : 0 < b) (ho : 0 ≤ o) (hN : 0 ≤ N)
    (hO : O ≤ o * N) (hX : X ≤ U) (hB : B ≤ n)
    (h : N ≤ (X : ℝ) + ((n * k + f * U : ℕ) : ℝ) + shareF ω * (k / 2 * √(B * O / q)) +
      shareF ω * (k / 2 * √(B * ((n * k + f * U : ℕ) : ℝ) / (q * b)))) :
    N ≤ macBound n k ω q b o (unaccountedMacs n k f U ω q b) := by
  have hqb : 0 < q * b := mul_pos hq hb
  have hk : (0 : ℝ) ≤ k := Nat.cast_nonneg k
  have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  have hf : (0 : ℝ) ≤ f := Nat.cast_nonneg f
  have hU : (0 : ℝ) ≤ U := Nat.cast_nonneg U
  have hB0 : (0 : ℝ) ≤ B := Nat.cast_nonneg B
  have hXU : (X : ℝ) ≤ U := Nat.cast_le.2 hX
  have hBn : (B : ℝ) ≤ n := Nat.cast_le.2 hB
  have hF : 0 ≤ shareF ω := Real.sqrt_nonneg _
  have hO0 : 0 ≤ o * N := mul_nonneg ho hN
  have h1 : √((B : ℝ) * O / q) ≤ √(n * o / q) * √N := by
    refine sqrt_le_of_le_sq (by positivity) ?_
    rw [mul_pow, Real.sq_sqrt (by positivity), Real.sq_sqrt hN, div_le_iff₀ hq]
    by_cases hOs : 0 ≤ O
    · calc (B : ℝ) * O ≤ n * (o * N) := mul_le_mul hBn hO hOs hn
        _ = n * o / q * N * q := by field_simp
    · have : (B : ℝ) * O ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hB0 (not_le.1 hOs).le
      have h0 : (0 : ℝ) ≤ n * o / q * N * q := by positivity
      linarith
  have h2 : (k : ℝ) * √(B * ((n * k + f * U : ℕ) : ℝ) / (q * b)) ≤
      n * √(k ^ 3 / (q * b)) + k * √(n * f * U / (q * b)) := by
    have ha : √((k : ℝ) ^ 3 / (q * b)) ^ 2 = k ^ 3 / (q * b) := Real.sq_sqrt (by positivity)
    have hc : √((n : ℝ) * f * U / (q * b)) ^ 2 = n * f * U / (q * b) := Real.sq_sqrt (by positivity)
    have hcross : 0 ≤ 2 * (n * √((k : ℝ) ^ 3 / (q * b))) * (k * √((n : ℝ) * f * U / (q * b))) := by positivity
    have hexp : (n * √((k : ℝ) ^ 3 / (q * b)) + k * √((n : ℝ) * f * U / (q * b))) ^ 2 =
        n ^ 2 * (k ^ 3 / (q * b)) + k ^ 2 * (n * f * U / (q * b)) +
          2 * (n * √((k : ℝ) ^ 3 / (q * b))) * (k * √((n : ℝ) * f * U / (q * b))) := by
      rw [add_sq, mul_pow, mul_pow, ha, hc]
      ring
    have hsq : √((B : ℝ) * ((n * k + f * U : ℕ) : ℝ) / (q * b)) ^ 2 = B * ((n * k + f * U : ℕ) : ℝ) / (q * b) :=
      Real.sq_sqrt (by positivity)
    refine abs_le_of_sq_le_sq' ?_ (by positivity) |>.2
    rw [mul_pow, hsq, hexp]
    push_cast
    have e : (n : ℝ) * ((n : ℝ) * k + f * U) * k ^ 2 / (q * b) =
        n ^ 2 * (k ^ 3 / (q * b)) + k ^ 2 * (n * f * U / (q * b)) := by
      field_simp
    have hle : (k : ℝ) ^ 2 * ((B : ℝ) * ((n : ℝ) * k + f * U) / (q * b)) ≤
        n * ((n : ℝ) * k + f * U) * k ^ 2 / (q * b) := by
      rw [show (k : ℝ) ^ 2 * ((B : ℝ) * ((n : ℝ) * k + f * U) / (q * b)) =
        B * ((n : ℝ) * k + f * U) * k ^ 2 / (q * b) by ring]
      exact div_le_div_of_nonneg_right
        (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hBn (by positivity)) (by positivity)) hqb.le
    linarith
  have hsum : N ≤ (n * (k + shareF ω * alphaHE k q b) + unaccountedMacs n k f U ω q b) +
      shareF ω * (k / 2 * √(n * o / q)) * √N := by
    unfold alphaHE unaccountedMacs
    push_cast at h ⊢
    have h1' : shareF ω * (k / 2 * √((B : ℝ) * O / q)) ≤ shareF ω * (k / 2 * (√(n * o / q) * √N)) :=
      mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left h1 (by positivity)) hF
    have h2' : shareF ω * (k / 2 * √((B : ℝ) * ((n : ℝ) * k + f * U) / (q * b))) ≤
        shareF ω * ((n * √((k : ℝ) ^ 3 / (q * b)) + k * √((n : ℝ) * f * U / (q * b))) / 2) := by
      refine mul_le_mul_of_nonneg_left ?_ hF
      have := h2
      push_cast at this
      linarith
    nlinarith [h1', h2', hXU]
  have hs : 0 ≤ n * (k + shareF ω * alphaHE k q b) + unaccountedMacs n k f U ω q b := by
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

theorem BlocksBounded : Guarantees.BlocksBounded := by
  classical
  intro L E _ F k n f U ω q b o Y hω hq hb ho hY M hI hf
  rintro ⟨ι, ρ, V, _, _, _, _, W, Gr, A, e, β, val, hβ, hA, hval, hqe, hH, hE, hO, hlt⟩
  obtain ⟨B, hB, Q, hd, hQ, hU, hk⟩ := hI
  have hc : ∀ u, Q u ⊆ (M.circuit F).D.computed := fun u g hg => hQ (mem_biUnion.2 ⟨u, mem_univ _, hg⟩)
  let P : Partition (M.circuit F).D (B + 1) := split Q
  let G : Finset (Fin (B + 1)) := univ.filter fun u => u ≠ Fin.last B
  have hGc : Gᶜ = {Fin.last B} := by
    ext u
    simp [G]
  have hGcard : G.card = B := by
    have h := card_compl_add_card G
    rw [hGc, card_singleton, Fintype.card_fin] at h
    omega
  have hlast : P.gates (Fin.last B) = (M.circuit F).D.computed \ univ.biUnion Q := split_gates_last
  have hfan : (M.circuit F).D.FanIn f := cut_fanIn M.run.A _ hf
  have hUc : (P.gates (Fin.last B)).card ≤ U := by
    rw [hlast]
    exact hU
  have hkG : ∀ u ∈ G, ((M.circuit F).unregistered (P.gates u)).card ≤ k := by
    intro u hu
    obtain ⟨u', rfl⟩ := Fin.exists_castSucc_eq.2 (mem_filter.1 hu).2
    rw [show P.gates u'.castSucc = Q u' from split_gates_castSucc hd hc u']
    exact hk u'
  have hT : ∑ u, ((M.circuit F).unregistered (P.gates u)).card ≤ n * k + f * U := by
    rw [Fin.sum_univ_castSucc]
    refine Nat.add_le_add ?_ ?_
    · calc ∑ u : Fin B, ((M.circuit F).unregistered (P.gates u.castSucc)).card ≤ ∑ _u : Fin B, k :=
            sum_le_sum fun u _ => by
              rw [show P.gates u.castSucc = Q u from split_gates_castSucc hd hc u]
              exact hk u
        _ = B * k := by simp
        _ ≤ n * k := Nat.mul_le_mul_right k hB
    · calc ((M.circuit F).unregistered (P.gates (Fin.last B))).card
          ≤ ((M.circuit F).D.into (P.gates (Fin.last B))).card :=
            card_le_card sdiff_subset
        _ ≤ f * (P.gates (Fin.last B)).card := card_into_le hfan _
        _ ≤ f * U := Nat.mul_le_mul_left f hUc
  have hcount := count_shared (W := W) (val := val) P G hω hβ hq hb hA hval hqe hH hE hkG hT
  rw [hGcard] at hcount
  have hX : ∑ u ∈ Gᶜ, (W.inside (P.gates u)).card ≤ U := by
    rw [hGc, sum_singleton]
    have := Slowdown.Cut.SecurityProofs.card_inside_mul_le W (P.gates (Fin.last B)) (γ := 1) (one_le_card_mac W)
    omega
  have hle := count_le hq hb ho (Nat.cast_nonneg _) hO hX hB hcount
  exact absurd (hle.trans hY) (not_le.2 hlt)

/-- The declared blocks are blocks of the developer's circuit, and the gates in none are undeclared or declared
gates left out. -/
theorem inference_inBlocks {L E : Type*} [DecidableEq L] (F : Frame L) {c k n G U : ℕ} {M : Computation L E}
    (hI : M ∈ Inference F c k n G) (hU : M ∈ UndeclaredAtMost F U) : M ∈ InBlocks F k n (U + G) := by
  classical
  obtain ⟨B, hB, Q, hd, hQ, hG, hck⟩ := hI
  refine ⟨B, hB, Q, hd, hQ.trans inter_subset_left, ?_, fun u => (hck u).2⟩
  have hsub : (M.circuit F).D.computed \ univ.biUnion Q ⊆
      M.undeclared F ∪ (((M.circuit F).D.computed ∩ M.declared) \ univ.biUnion Q) := by
    intro g hg
    obtain ⟨hgc, hgq⟩ := mem_sdiff.1 hg
    by_cases hgd : g ∈ M.declared
    · exact mem_union_right _ (mem_sdiff.2 ⟨mem_inter.2 ⟨hgc, hgd⟩, hgq⟩)
    · exact mem_union_left _ (mem_sdiff.2 ⟨hgc, hgd⟩)
  exact (card_le_card hsub).trans ((card_union_le _ _).trans (Nat.add_le_add hU hG))

theorem InferenceBounded : Guarantees.InferenceBounded := by
  intro L E _ F c k n f U G ω q b o Y hω hq hb ho hY M hI hU hf
  exact BlocksBounded F k n f (U + G) ω q b o Y hω hq hb ho hY M (inference_inBlocks F hI hU) hf

theorem WorkAccounted : Guarantees.WorkAccounted := by
  intro L E _ F Z M hP hZ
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
  have hwin : ∀ i j, (M.window F i j \ M.declared).card ≤ Z i j := by
    intro i j
    have h1 : (M.window F i j \ M.declared).card ≤ M.run.A.work M.usage.π (M.window F i j \ M.declared) := by
      unfold Placed.work
      calc (M.window F i j \ M.declared).card = ∑ _g ∈ M.window F i j \ M.declared, 1 := by simp
        _ ≤ ∑ g ∈ M.window F i j \ M.declared, M.usage.π g := sum_le_sum fun g hg =>
            hP g ((mem_region M.run.A).1 (mem_sdiff.1 hg).1).1
    have h2 : (F.work i j).used M M.declaredᶜ ≤ Z i j := hZ i j
    have h3 : (F.work i j).used M M.declaredᶜ = M.run.A.work M.usage.π (M.window F i j \ M.declared) := by
      rw [sdiff_eq_inter_compl]
      exact used_work _ _ _ M _
    exact h1.trans (h3 ▸ h2)
  calc (M.undeclared F).card ≤ _ := card_le_card hsub
    _ ≤ ∑ i, ((univ : Finset (Fin F.cuts.J)).biUnion fun j => M.window F i j \ M.declared).card := card_biUnion_le
    _ ≤ ∑ i, ∑ j, (M.window F i j \ M.declared).card := sum_le_sum fun i _ => card_biUnion_le
    _ ≤ ∑ i, ∑ j, Z i j := sum_le_sum fun i _ => sum_le_sum fun j _ => hwin i j

theorem TrainingNeedsWork : Guarantees.TrainingNeedsWork := by
  intro L E _ F c k n f ω G Z q b o Y hω hq hb ho hY M hM
  obtain ⟨⟨⟨hP, hf⟩, hI⟩, hT⟩ := hM
  by_contra hno
  exact InferenceBounded F c k n f _ G ω q b o Y hω hq hb ho hY M hI
    (WorkAccounted F Z M hP fun i j => not_not.1 fun h => hno ⟨(i, j), h⟩) hf hT

theorem MemoryAccounted : Guarantees.MemoryAccounted := by
  intro L E _ F hw i j x_s hOn M hMem hx
  rw [carriedAtMost_eq]
  rw [registeredHeldAtLeast_eq] at hx
  exact carried_le_held _ _ _ _
    (OutsideBounded (F.held i j) Computation.registered _ x_s ⟨held_atMost hw (hOn i) _ hMem, hx⟩)

theorem LinksAccounted : Guarantees.LinksAccounted := by
  intro L E _ _ F hw i j x_b M hLinks hx
  rw [registeredDeliveredAtLeast_eq] at hx
  exact OutsideBounded (F.delivered i j) Computation.registered _ x_b
    ⟨(Limits hw (F.server i) (F.cuts.τ j.castSucc) (F.cuts.τ j.succ)).2.2 hLinks, hx⟩

theorem ReadsAccountedBut : Guarantees.ReadsAccountedBut := by
  classical
  intro L E _ F hw s y W bad M hC hB hs hy hW
  have hwin : ∀ i j, M.window F i j ⊆ M.run.A.region (univ.biUnion F.server) (Set.Iio F.t) := fun i j =>
    region_subset M.run.A (subset_biUnion_of_mem F.server (mem_univ i)) fun t ht =>
      Set.mem_Iio.2 (ht.2.trans_le ((F.cuts.mono (Fin.le_last _)).trans F.cuts.last.le))
  obtain ⟨Q, hbad, hgood⟩ : ∃ Q : Fin (F.n * F.cuts.J) → Finset (Fin (M.circuit F).D.N),
      (∀ u, finProdFinEquiv.symm u ∈ bad → Q u = ∅) ∧ ∀ u, finProdFinEquiv.symm u ∉ bad →
        Q u = M.window F (finProdFinEquiv.symm u).1 (finProdFinEquiv.symm u).2 :=
    ⟨fun u => if finProdFinEquiv.symm u ∈ bad then ∅ else
      M.window F (finProdFinEquiv.symm u).1 (finProdFinEquiv.symm u).2,
      fun u hu => by simp only [hu, ↓reduceIte], fun u hu => by simp only [hu, ↓reduceIte]; rfl⟩
  refine ⟨F.n * F.cuts.J, le_rfl, Q, fun u v huv => ?_, fun g hg => ?_, ?_, fun u => ?_⟩
  · by_cases hu : finProdFinEquiv.symm u ∈ bad
    · rw [hbad u hu]
      exact disjoint_empty_left _
    by_cases hv : finProdFinEquiv.symm v ∈ bad
    · rw [hbad v hv]
      exact disjoint_empty_right _
    rw [hgood u hu, hgood v hv]
    refine disjoint_left.2 fun g hgu hgv => huv (finProdFinEquiv.symm.injective (Prod.ext ?_ ?_))
    · by_contra hne
      exact disjoint_left.1 (F.disjoint _ _ hne) ((mem_region M.run.A).1 hgu).2.1 ((mem_region M.run.A).1 hgv).2.1
    · exact cuts_eq_of_mem F.cuts ((mem_region M.run.A).1 hgu).2.2 ((mem_region M.run.A).1 hgv).2.2
  · obtain ⟨u, -, hgu⟩ := mem_biUnion.1 hg
    by_cases hu : finProdFinEquiv.symm u ∈ bad
    · rw [hbad u hu] at hgu
      exact absurd hgu (notMem_empty g)
    rw [hgood u hu] at hgu
    refine mem_filter.2 ⟨mem_univ _, ?_⟩
    exact (cut_isInput_of_mem M.run.A (hwin _ _ hgu)).trans ((mem_region M.run.A).1 hgu).1
  · have hsub : (M.circuit F).D.computed \ univ.biUnion Q ⊆ bad.biUnion fun w => M.window F w.1 w.2 := by
      intro g hg
      obtain ⟨hgc, hgn⟩ := mem_sdiff.1 hg
      have hin : g ∈ M.run.A.region (univ.biUnion F.server) (Set.Iio F.t) := by
        by_contra hno
        have : (M.circuit F).D.isInput g = true := cut_isInput_of_not_mem M.run.A hno
        simp [Circuit.computed, this] at hgc
      obtain ⟨hcomp, hxg, htg⟩ := (mem_region M.run.A).1 hin
      obtain ⟨i, -, hi⟩ := mem_biUnion.1 hxg
      obtain ⟨j, hj⟩ := cuts_exists_mem F.cuts (Set.mem_Iio.1 htg)
      have hgw : g ∈ M.window F i j := (mem_region M.run.A).2 ⟨hcomp, hi, hj⟩
      by_cases hb : (i, j) ∈ bad
      · exact mem_biUnion.2 ⟨(i, j), hb, hgw⟩
      · refine absurd (mem_biUnion.2 ⟨finProdFinEquiv (i, j), mem_univ _, ?_⟩) hgn
        rw [hgood _ (by rwa [Equiv.symm_apply_apply]), Equiv.symm_apply_apply]
        exact hgw
    calc _ ≤ (bad.biUnion fun w => M.window F w.1 w.2).card := card_le_card hsub
      _ ≤ ∑ w ∈ bad, (M.window F w.1 w.2).card := card_biUnion_le
      _ ≤ ∑ _w ∈ bad, W := sum_le_sum fun w hw => hW w.1 w.2 hw
      _ = bad.card * W := by simp
  · by_cases hu : finProdFinEquiv.symm u ∈ bad
    · rw [hbad u hu]
      simp [RegisteredCircuit.unregistered, Circuit.into]
    rw [hgood u hu]
    have hs := hs _ _ hu
    have hy := hy _ _ hu
    set i := (finProdFinEquiv.symm u).1
    set j := (finProdFinEquiv.symm u).2
    have hsub : (M.circuit F).unregistered (M.window F i j) ⊆ M.run.A.into (M.window F i j) ∩ M.registeredᶜ := by
      intro a ha
      obtain ⟨hin, hθ⟩ := mem_sdiff.1 ha
      have hin' : a ∈ (M.run.A.cut (M.run.A.region (univ.biUnion F.server) (Set.Iio F.t))).into (M.window F i j) :=
        hin
      rw [cut_into M.run.A (hwin i j)] at hin'
      exact mem_inter.2 ⟨hin', mem_compl.2 hθ⟩
    have hread : M.run.A.width (((M.run.A.into (M.window F i j)).filter fun g => M.run.A.x g ∉ F.server i) ∩
        M.registeredᶜ) ≤ y :=
      (reads_le_delivered M.run.A (F.server i) _ _ _).trans ((used_delivered _ _ _ M _).ge.trans hy)
    calc ((M.circuit F).unregistered (M.window F i j)).card
        ≤ (M.run.A.into (M.window F i j) ∩ M.registeredᶜ).card := card_le_card hsub
      _ ≤ M.run.A.width (M.run.A.into (M.window F i j) ∩ M.registeredᶜ) :=
          (card_eq_sum_ones _).trans_le (sum_le_sum fun g _ => (hB.one_bit g).ge)
      _ ≤ s + y := (width_into_region_inter_le_boundary M.run.A (F.server i) _ _ _
          (forward_of_causal M.run.A hC _)).trans (Nat.add_le_add hs hread)

theorem ReadsAccounted : Guarantees.ReadsAccounted := by
  intro L E _ F hw s y M hC hB hs hy
  simpa using ReadsAccountedBut F hw s y 0 ∅ M hC hB (fun i j _ => hs i j) (fun i j _ => hy i j)
    fun _ _ h => absurd h (notMem_empty _)

/-- A window's computed gates number at most its server's compute over its ticks, where the computation is within
the compute rate and every computed gate uses at least one unit. -/
theorem window_card_le {L E : Type*} [DecidableEq L] (F : Frame L) (hw : Hardware L E) (hOn : F.On hw)
    {M : Computation L E} (hW : M ∈ WorkWithin hw) (hP : M ∈ Priced) (i : Fin F.n) (j : Fin F.cuts.J) :
    (M.window F i j).card ≤ hw.compute (F.server i) * F.len j :=
  calc (M.window F i j).card = ∑ _g ∈ M.window F i j, 1 := by simp
    _ ≤ ∑ g ∈ M.window F i j, M.usage.π g := sum_le_sum fun g hg => hP g ((mem_region M.run.A).1 hg).1
    _ ≤ hw.compute (F.server i) * F.len j := hW (F.server i) (hOn i) _ _

/-- More gates may be in no block. -/
theorem inBlocks_mono {L E : Type*} [DecidableEq L] (F : Frame L) {k n U U' : ℕ} (h : U ≤ U')
    {M : Computation L E} (hM : M ∈ InBlocks F k n U) : M ∈ InBlocks F k n U' := by
  obtain ⟨B, hB, Q, hd, hsub, hcard, hk⟩ := hM
  exact ⟨B, hB, Q, hd, hsub, hcard.trans h, hk⟩

theorem TrainingNeedsReads : Guarantees.TrainingNeedsReads := by
  intro L E _ F hw ω s y q b o Y hω hq hb ho hY M hM
  obtain ⟨⟨hC, hB⟩, hT⟩ := hM
  by_contra hno
  have hs : ∀ i j, M ∈ CarriedAtMost F i j s := fun i j => by
    rw [carriedAtMost_eq]
    exact not_not.1 fun h => hno ⟨Sum.inl (i, j), h⟩
  have hy : ∀ i j, M ∈ (F.delivered i j).OutsideAtMost Computation.registered y := fun i j =>
    not_not.1 fun h => hno ⟨Sum.inr (i, j), h⟩
  exact BlocksBounded F _ _ M.run.A.N 0 ω q b o Y hω hq hb ho (by simpa [unaccountedMacs] using hY) M
    (ReadsAccounted F hw s y M hC hB hs hy) (fun g => (Finset.card_le_univ _).trans (by simp)) hT

/-- A circuit with `C`'s fields is `C`. -/
theorem circuit_eq (C : Circuit) (i : Fin C.N → Bool) (r : Fin C.N → Finset (Fin C.N))
    (h1 : ∀ g, ∀ a ∈ r g, a < g) (h2 : ∀ g, i g = true → r g = ∅)
    (o : (g : Fin C.N) → ((a : Fin C.N) → BitVec (C.w a)) → BitVec (C.w g))
    (h3 : ∀ g (v v' : (a : Fin C.N) → BitVec (C.w a)), (∀ a ∈ r g, v a = v' a) → o g v = o g v')
    (out : Finset (Fin C.N)) (hi : i = C.isInput) (hr : r = C.reads) (ho : o = C.op) (hout : out = C.outputs) :
    (⟨C.N, C.w, i, r, h1, h2, o, h3, out⟩ : Circuit) = C := by
  subst hi hr ho hout
  rfl

theorem ofCircuit_congr {C C' : Circuit} (h : C = C') (h1 : ∀ g ∈ (∅ : Finset (Fin C.N)), C.isInput g = true)
    (h2 : ∀ g ∈ (∅ : Finset (Fin C'.N)), C'.isInput g = true) :
    RegisteredCircuit.ofCircuit C ∅ h1 = RegisteredCircuit.ofCircuit C' ∅ h2 := by
  subst h
  rfl

/-- The toy run's servers compute the toy's computed gates in the frame. -/
theorem toyRun_region :
    ToyRun.placed.region (univ.biUnion ToyRun.frame.server) (Set.Iio ToyRun.frame.t) = Toy.C.computed := by
  ext g
  rw [mem_region]
  simp [Circuit.computed]

/-- The toy run's computed gates as a circuit are the toy. -/
theorem toyRun_cut : ToyRun.placed.cut Toy.C.computed = Toy.C := by
  unfold Placed.cut
  refine circuit_eq Toy.C _ _ _ _ _ _ _ ?_ ?_ ?_ (by decide)
  · funext g
    by_cases h : g ∈ Toy.C.computed
    · simp only [h, ↓reduceIte]
    · simp only [h, ↓reduceIte]
      simpa [Circuit.computed] using h
  · funext g
    by_cases h : g ∈ Toy.C.computed
    · simp only [h, ↓reduceIte]
    · simp only [h, ↓reduceIte]
      exact (Toy.C.input_reads g (by simpa [Circuit.computed] using h)).symm
  · funext g
    by_cases h : g ∈ Toy.C.computed <;> simp only [h, ↓reduceIte] <;> rfl

/-- The toy run's circuit is the toy, whatever is declared. -/
theorem toyRun_circuit (S : Finset (Fin Toy.C.N)) : (ToyRun.computation S).circuit ToyRun.frame = Toy.d := by
  unfold Computation.circuit Placed.declaration
  refine ofCircuit_congr ?_ _ _
  show ToyRun.placed.cut (ToyRun.placed.region (univ.biUnion ToyRun.frame.server) (Set.Iio ToyRun.frame.t)) = Toy.C
  rw [toyRun_region]
  exact toyRun_cut

/-- A computation whose circuit in the frame is the toy is a training circuit of more than one MAC. -/
theorem training_of_toy {L E : Type*} [DecidableEq L] {F : Frame L} {M : Computation L E}
    (h : M.circuit F = Toy.d) {k : ℕ} : M ∈ TrainingCircuit F k 2 1 1 1 1 := by
  unfold TrainingCircuit
  rw [Set.mem_setOf_eq, h]
  refine ⟨Unit, Fin 2, Finset (Fin Toy.C.N), inferInstance, inferInstance, inferInstance, inferInstance, Toy.W, ⊤,
    Toy.arrays, Toy.edge, ![1, 1], Toy.val, ?_, Slowdown.Cut.SecurityProofs.toy_arrays,
    Slowdown.Cut.SecurityProofs.toy_values, Slowdown.Cut.SecurityProofs.toy_costs,
    Slowdown.Cut.SecurityProofs.toy_hardness k, Slowdown.Cut.SecurityProofs.toy_exports 1, ?_, ?_⟩
  · intro r
    fin_cases r <;> simp
  · rw [Slowdown.Cut.SecurityProofs.toy_O, Slowdown.Cut.SecurityProofs.toy_N]
    norm_num
  · rw [Slowdown.Cut.SecurityProofs.toy_N]
    norm_num

theorem toyRun_training (S : Finset (Fin Toy.C.N)) {k : ℕ} :
    ToyRun.computation S ∈ TrainingCircuit ToyRun.frame k 2 1 1 1 1 :=
  training_of_toy (toyRun_circuit S)

theorem toyRun_fanIn (S : Finset (Fin Toy.C.N)) : ToyRun.computation S ∈ FanInAtMost 2 := by
  show Toy.C.FanIn 2
  unfold Circuit.FanIn
  decide

/-- The toy's two MACs, a block each, read two gates each. -/
theorem toy_blocks : ∀ d : RegisteredCircuit, d = Toy.d → ∃ Q : Fin 2 → Finset (Fin d.D.N),
    (∀ u v, u ≠ v → Disjoint (Q u) (Q v)) ∧ univ.biUnion Q = d.D.computed ∧
      ∀ u, (Q u).card ≤ 1 ∧ (d.unregistered (Q u)).card ≤ 2 := by
  rintro _ rfl
  exact ⟨fun u => {Toy.yGate u}, by decide, by decide, by decide⟩

/-- The bound at no block and no gate charged is zero. -/
theorem macBound_zero : macBound 0 2 2 1 1 1 (unaccountedMacs 0 2 2 0 2 1 1) ≤ 1 := by
  simp [macBound, unaccountedMacs]

/-- The toy run with every gate declared has no undeclared gate. -/
theorem toyRun_undeclared : ToyRun.computation univ ∈ UndeclaredAtMost ToyRun.frame 0 :=
  (card_eq_zero.2 (sdiff_eq_empty_iff_subset.2 (subset_univ _))).le

theorem InferenceBounded_honest : Guarantees.InferenceBounded_honest := by
  obtain ⟨Q, hdis, hun, hQ⟩ := toy_blocks _ (toyRun_circuit univ)
  have hun' : univ.biUnion Q = ((ToyRun.computation univ).circuit ToyRun.frame).D.computed ∩ univ :=
    hun.trans (inter_univ _).symm
  exact ⟨⟨2, le_rfl, Q, hdis, hun'.subset, (card_eq_zero.2 (sdiff_eq_empty_iff_subset.2 hun'.superset)).le, hQ⟩,
    toyRun_undeclared, toyRun_fanIn _, toyRun_training _⟩

theorem InferenceBounded_nontrivial : Guarantees.InferenceBounded_nontrivial := by
  have hI : ToyRun.computation ∅ ∈ Inference ToyRun.frame 1 2 0 0 :=
    ⟨0, le_rfl, fun u => u.elim0, fun u => u.elim0, by simp,
      (card_le_card (sdiff_subset.trans inter_subset_right)).trans card_empty.le, fun u => u.elim0⟩
  exact ⟨macBound_zero, hI, toyRun_fanIn _, fun hU => InferenceBounded ToyRun.frame 1 2 0 2 0 0 2 1 1 1 1 two_pos
    one_pos one_pos zero_le_one macBound_zero _ hI hU (toyRun_fanIn _) (toyRun_training _), toyRun_training _⟩

theorem InferenceBounded_nontrivial_excepted : Guarantees.InferenceBounded_nontrivial_excepted := by
  obtain ⟨Q, -, hun, hQ⟩ := toy_blocks _ (toyRun_circuit univ)
  have hcard : (((ToyRun.computation univ).circuit ToyRun.frame).D.computed).card ≤ 2 := by
    rw [← hun]
    exact card_biUnion_le.trans ((sum_le_card_nsmul _ _ 1 fun u _ => (hQ u).1).trans (by simp))
  exact ⟨macBound_zero, ⟨0, le_rfl, fun u => u.elim0, fun u => u.elim0, by simp,
    (card_le_card (sdiff_subset.trans inter_subset_left)).trans hcard, fun u => u.elim0⟩,
    toyRun_undeclared, toyRun_fanIn _, toyRun_training _⟩

end Verity.SecurityProofs
