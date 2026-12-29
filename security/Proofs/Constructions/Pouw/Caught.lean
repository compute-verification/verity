module

public import Proofs.Constructions.Pouw.Published

/-!
# PoUW, the share of the tickets on tiles that are not good

`published_answers` bounds the published number. The statement under it is about a set: the tiles that are not good at the
values one prover's answers show (`badTiles`), fixed before the sample. `ticketShare_answers`: over a uniform sample, an
accepted answer leaves that set more than the published ε of the tickets, ε taken at the answer's own count of samples the
check found over the inert-work bound, with probability at most `DELTA`, or two answers collide.
-/

@[expose] public section

namespace Verity.Constructions.Pouw

open _root_.Pouw (drawsIn MissBound Ticket)
open PouwVerifier.PearlPlus
open Properties.Pouw.PearlPlus hiding Cell
open Finset
open _root_.Pouw.PearlC _root_.Pouw.PearlPlus _root_.Pouw.PearlPlus.Bridge _root_.Pouw.PearlPlus.Sample

variable {Q R S : Type}

/-- The tiles at the positions `bad` hold at most the share `ε` of the tickets. -/
def TicketShare (passes : List Pass) (bad : Finset ℕ) (ε : ℚ) : Prop :=
  ∑ u ∈ bad, (weightsOf (tickets passes) u : ℝ) ≤
    (ε : ℝ) * ∑ u ∈ range (tickets passes).length, (weightsOf (tickets passes) u : ℝ)

/-- **Every sample on a tile that is not good is one the check found over its bound**, in an accepted run of a served
instance, at any values at which each requested tile that carries a ticket is good or over its bound. -/
theorem caught_le (saltOf : S → List ℕ) (rootOf : ℕ → List ℕ) (H : Q → R) (s : S) {passes : List Pass} {U : Workload}
    {τ : Trace} {t n : ℕ} {i : Input} {opener : ℕ → ℕ → Except String TileOpening} {c : Sample passes t}
    (hrun : Drawn passes i opener c n) (ht : i.testInstance = false)
    (good : ∀ pl, plan i = .ok pl → pl.passes = passes → (check i opener).accept = true → i.testInstance = false →
      ∀ c ∈ cells passes, c.weight.1 ∈ pl.todo → tileCells c ≠ 0 → GoodCell saltOf rootOf H s passes U τ c ∨
        ∃ o why, opener c.i c.weight.1.2 = .ok o ∧
          checkTile c.p (noiseOf c.p c.weight.1.2) c.weight.1.2 o = .overInertBound why) :
    ∃ pl, plan i = .ok pl ∧
      drawsIn (badTiles saltOf rootOf H s passes U τ) c ≤ overInertBoundDraws pl (replay pl opener) := by
  classical
  obtain ⟨pl, hpl, rfl, rfl, ⟨hacc, -, w, hw, rfl⟩, hpicks⟩ := hrun
  refine ⟨pl, hpl, ?_⟩
  have hid : ∀ j, ∃ c' ∈ cells pl.passes, (cells pl.passes)[(c j).1.1]? = some c' ∧
      tileOf (tickets pl.passes) (c j) = c'.weight.1 ∧ c'.weight.1 ∈ pl.todo ∧ tileCells c' ≠ 0 := fun j => by
    have hlt := (c j).1.2.trans_eq (tickets_length _)
    have hc' := List.getElem?_eq_getElem hlt
    have he : tileOf (tickets pl.passes) (c j) = (cells pl.passes)[(c j).1.1].weight.1 := by simp [tileOf, tickets_eq]
    refine ⟨_, List.getElem_mem hlt, hc', he, picks_todo hpl (List.getElem_mem hlt) ?_, fun h0 => ?_⟩
    · rw [← he, hpicks]; exact List.mem_ofFn.2 ⟨j, rfl⟩
    · have h := weightsOf_cell hc'
      rw [tileWeight_cast, h0, Nat.cast_zero, mul_zero, mul_zero, Nat.cast_eq_zero] at h
      exact absurd (c j).2.2 (by omega)
  rw [overDraws_eq hpl, List.countP_congr (q := IsOver pl opener) fun x hx => ?_]
  · rw [hpicks, List.ofFn_eq_map, List.countP_map, List.countP_eq_length_filter,
      ← List.toFinset_card_of_nodup ((List.nodup_finRange _).filter _)]
    refine card_le_card fun j hj => ?_
    obtain ⟨c', hc', hget, he, hdo, ha⟩ := hid j
    simp only [badTiles, mem_filter, mem_univ, true_and, mem_range] at hj
    obtain ⟨-, c'', hc'', hbad⟩ := hj
    obtain rfl := Option.some.inj (hget.symm.trans hc'')
    rcases good pl hpl rfl hacc ht c' hc' hdo ha with hg | ⟨o, why, ho, hov⟩
    · exact absurd hg hbad
    · have hp! : pl.passes[c'.weight.1.1]! = c'.p := by
        rw [List.getElem!_eq_getElem?_getD, show pl.passes[c'.weight.1.1]? = _ from (mem_cells.1 hc').1]; rfl
      simp only [List.mem_toFinset, List.mem_filter, List.mem_finRange, true_and, Function.comp, he, IsOver, verdictOf]
      rw [hp!, (cell_tile hc').1, show opener c'.weight.1.1 c'.weight.1.2 = .ok o from ho]
      simp only [hov]
  · rw [hpicks] at hx
    obtain ⟨j, rfl⟩ := List.mem_ofFn.1 hx
    obtain ⟨c', -, -, he, hdo, -⟩ := hid j
    simp [he, hdo]

variable {passes : List Pass} {t : ℕ}

/-- **The tiles that are not good hold at most the published ε of the tickets**: over a uniform sample, one prover's
accepted answer on a served instance leaves them more, at the values its answers show and at the answer's own count of
samples over the bound, with probability at most `DELTA`, or two of its answers collide. -/
theorem ticketShare_answers (A : Answers passes t) (H : Q → R) (s : S)
    (hone : ∀ c i opener pl, A c i opener → plan i = .ok pl → pl.passes = passes → OneOperand passes) :
    Claims.Pr (fun c => ∃ n i opener pl, A c i opener ∧ Drawn passes i opener c n ∧ i.testInstance = false ∧
        plan i = .ok pl ∧
        ¬ TicketShare passes (badTiles (fun _ : S => runSalt passes) (runRoot passes) H s passes A.workload A.trace)
          (epsilon t (overInertBoundDraws pl (replay pl opener)) DELTA)) ≤ (DELTA : ℝ) ∨
      Rewound A := by
  by_cases hr : Rewound A
  · exact .inr hr
  refine .inl (pr_drawn_le (U := A.workload) (τ := A.trace) (fun _ : S => runSalt passes) (runRoot passes) H s
    fun c ⟨n, i, opener, pl, hA, hrun, ht, hpl, hn⟩ => ?_)
  obtain ⟨pl', hpl', hle⟩ := caught_le (fun _ : S => runSalt passes) (runRoot passes) H s (U := A.workload)
    (τ := A.trace) hrun ht fun pl hpl hp hacc ht k hk hdo hw =>
      (answer_good A H s (hone c i opener pl hA hpl hp) hA hpl hp hacc ht hk hdo hw).imp_right (·.resolve_right hr)
  cases hpl.symm.trans hpl'
  refine lt_of_le_of_lt (mul_le_mul_of_nonneg_right ?_ (sum_nonneg fun _ _ => Nat.cast_nonneg _)) (not_le.1 hn)
  exact_mod_cast epsilon_mono t DELTA hle

end Verity.Constructions.Pouw
