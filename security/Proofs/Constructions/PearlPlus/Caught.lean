module

public import Proofs.Constructions.PearlPlus.Published

/-!
# PoUW, the share of the tickets on tiles that are not good

`published_answers` bounds the published number. The statement under it is about a set: the tiles that are not good at the
values one prover's answers show (`badTiles`), fixed before the sample. `ticketShare_answers`: over a uniform sample, an
accepted answer leaves that set more than the published ε of the tickets, ε taken at the answer's own count of samples the
check found over the inert-work bound, with probability at most `DELTA`, or two answers collide.
-/

@[expose] public section

namespace Verity.Constructions.PearlPlus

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

end Verity.Constructions.PearlPlus
