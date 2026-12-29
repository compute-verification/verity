module

public import Proofs.Constructions.PearlPlus.Extract

/-!
# PoUW, the published number

The run's commitment, and so its passes, come before the sample (`RunSpec.afterOrder`: `RUN`, then `SAMPLE_FLIP`). Fix the
passes and let the sample vary: the answers one prover gives, each to its own sample, show the values behind the roots
(`workloadOf`, `traceOf`), fixed before the sample. `published_answers`: the published number exceeds the good tiles' work at
those values with probability at most `DELTA`, or two of those answers collide (`Rewound`). `ticketShare_answers` is the
statement under it, about a set: over a uniform sample, an accepted answer leaves the tiles that are not good at those
values (`badTiles`) more than the published ε of the tickets, ε taken at the answer's own count of samples the check
found over the inert-work bound, with probability at most `DELTA`, or two answers collide.
-/

@[expose] public section

namespace Verity.Constructions.PearlPlus

open PouwVerifier.PearlPlus Finset
open Properties.Pouw.PearlPlus hiding Cell
open _root_.Pouw.PearlC _root_.Pouw.PearlPlus _root_.Pouw.PearlPlus.Bridge _root_.Pouw.PearlPlus.Sample

variable {Q R S : Type} {passes : List Pass} {t : ℕ}

/-- What a prover answers on each sample: an input of the check and openings. -/
abbrev Answers (passes : List Pass) (t : ℕ) : Type :=
  Sample passes t → Input → (ℕ → ℕ → Except String TileOpening) → Prop

/-- On the sample `c` the prover opens the requested tile `x` as `o`, in an answer the check accepts. -/
def Answers.Opens (A : Answers passes t) (c : Sample passes t) (x : ℕ × ℕ) (o : TileOpening) : Prop :=
  ∃ i opener pl, A c i opener ∧ plan i = .ok pl ∧ pl.passes = passes ∧ (check i opener).accept = true ∧
    x ∈ pl.todo ∧ opener x.1 x.2 = .ok o

/-- **Two of one prover's answers collide**: SHA-512 gives one digest to two different messages, each hashed in checking an
opening of an accepted answer, on one sample or on two. -/
def Rewound (A : Answers passes t) : Prop :=
  ∃ c c' x x' o o' p p', A.Opens c x o ∧ A.Opens c' x' o' ∧ passes[x.1]? = some p ∧ passes[x'.1]? = some p' ∧
    Collides (· ∈ tileHashed p x.2 o) (· ∈ tileHashed p' x'.2 o')

/-- The tiles some accepted answer opens, and one such opening of each. -/
def Answers.Reached (A : Answers passes t) (x : ℕ × ℕ) : Prop := ∃ o c, A.Opens c x o

open Classical in
noncomputable def Answers.opening (A : Answers passes t) (pi tid : ℕ) : Except String TileOpening :=
  if h : A.Reached (pi, tid) then .ok h.choose else .error "no accepted answer opens it"

theorem Answers.opening_ok {A : Answers passes t} {pi tid : ℕ} {o : TileOpening} (h : A.opening pi tid = .ok o) :
    ∃ c, A.Opens c (pi, tid) o := by
  unfold Answers.opening at h
  split at h
  · rename_i hr
    cases h
    exact hr.choose_spec
  · cases h

theorem Answers.Opens.accepted {A : Answers passes t} {c : Sample passes t} {x : ℕ × ℕ} {o : TileOpening}
    (h : A.Opens c x o) {p : Pass} (hp : passes[x.1]? = some p) : Accepted p x.2 o := by
  obtain ⟨i, opener, pl, -, hpl, rfl, hacc, hx, ho⟩ := h
  obtain ⟨pl', hpl', -, hall⟩ := accept_checks i opener hacc
  cases hpl.symm.trans hpl'
  obtain ⟨p', o', hp', ho', ha, -⟩ := hall x.1 x.2 hx
  cases hp.symm.trans hp'
  cases ho.symm.trans ho'
  exact ha

/-- The workload and the trace a prover's answers show. -/
noncomputable def Answers.workload (A : Answers passes t) : Workload := workloadOf passes A.opening
noncomputable def Answers.trace (A : Answers passes t) : Trace := traceOf passes A.opening

/-- Each requested tile of an accepted answer that carries a ticket is good at the values all the answers show, or over its
bound, or two answers collide. -/
theorem answer_good (A : Answers passes t) (H : Q → R) (s : S) (hone : OneOperand passes) {c : Sample passes t} {i : Input}
    {opener : ℕ → ℕ → Except String TileOpening} {pl : Plan} (hA : A c i opener) (hpl : plan i = .ok pl)
    (hp : pl.passes = passes) (h : (check i opener).accept = true) (ht : i.testInstance = false)
    {k : _root_.Pouw.PearlPlus.Sample.Cell} (hk : k ∈ cells passes) (hdo : k.weight.1 ∈ pl.todo) (hw : tileCells k ≠ 0) :
    GoodCell (fun _ : S => runSalt passes) (runRoot passes) H s passes A.workload A.trace k ∨
      (∃ o why, opener k.i k.weight.1.2 = .ok o ∧
        checkTile k.p (noiseOf k.p k.weight.1.2) k.weight.1.2 o = .overInertBound why) ∨ Rewound A := by
  subst hp
  rcases extract_on hpl ht hone A.opening with hx | ⟨pi, tid, pi', tid', p, p', o, o', hp, hp', ho, ho', hc⟩
  swap
  · obtain ⟨c₁, h₁⟩ := A.opening_ok ho
    obtain ⟨c₂, h₂⟩ := A.opening_ok ho'
    exact .inr (.inr ⟨c₁, c₂, _, _, o, o', p, p', h₁, h₂, hp, hp', hc⟩)
  -- the answer's own opening `o`, and the reference `hr.choose` whose values are the ones shown
  obtain ⟨_, hpl', -, hall⟩ := accept_checks i opener h
  cases hpl.symm.trans hpl'
  obtain ⟨p, o, hp, ho, hacc, -⟩ := hall k.i k.weight.1.2 hdo
  obtain ⟨hpi, hrec, -⟩ := mem_cells.1 hk
  cases hpi.symm.trans hp
  have hL := layout_of hpl ht A.opening
  have hof := cell_tileOf hL hk
  obtain ⟨pos, rows, cols, ht', -⟩ := id hof
  have hO : A.Opens c (k.i, k.weight.1.2) o := ⟨i, opener, pl, hA, hpl, rfl, h, hdo, ho⟩
  have hr : A.Reached (k.i, k.weight.1.2) := ⟨o, c, hO⟩
  have hop : A.opening k.i k.weight.1.2 = .ok hr.choose := by unfold Answers.opening; exact choose_of hr
  obtain ⟨c', hO'⟩ := hr.choose_spec
  obtain ⟨cm, hcm, hoc, hh⟩ := hx _ _ _ _ pos rows cols _ ⟨hpi, hop, hO'.accepted hpi, ht'⟩ hof
  have hpm := List.mem_of_getElem? hpi
  have hrm := List.mem_of_getElem? hrec
  obtain ⟨-, -, -, -, hid, -⟩ := hL.unit _ hpm _ hrm
  rw [← (cell_audit hL hk).2.1] at hid
  obtain ⟨man, -, hload⟩ := mapM_ok_mem (planMeans i pl hpl).2.1 _ hpm
  rcases tile_good (fun _ => runSalt pl.passes) (runRoot pl.passes) H s hload hof hcm (salt_of hpl _ hpm)
    (by rw [hid]; exact root_of hone _ hpm _ hrm)
    (fun r hr => by obtain ⟨pos, hpos⟩ := List.getElem?_of_mem hr; exact decOf_eq hL hpi hpos)
    (cell_ticket hk hw) hacc (hO'.accepted hpi) hoc with hg | ⟨why, hov⟩ | hcol
  · exact .inl hg
  · exact .inr (.inl ⟨o, why, ho, hov⟩)
  · exact .inr (.inr ⟨c, c', _, _, o, _, k.p, k.p, hO, hO', hpi, hpi, hcol.mono (fun _ => id) fun x hx =>
      (List.mem_append.1 hx).elim id fun hx => leafHashed_sub ht' (hh ▸ hx)⟩)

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
  classical
  by_cases hr : Rewound A
  · exact .inr hr
  refine .inl ((_root_.Pouw.pr_mono fun c ⟨n, i, opener, pl, hA, hrun, ht, hpl, hn⟩ => ?_).trans
    (epsilon_missBound t DELTA (by decide) _ (weightsOf (tickets passes))
      (badTiles (fun _ => runSalt passes) (runRoot passes) H s passes A.workload A.trace) (filter_subset _ _)))
  obtain ⟨pl', hpl', -, rfl, ⟨hacc, -⟩, hpicks⟩ := hrun
  cases hpl.symm.trans hpl'
  refine lt_of_le_of_lt (mul_le_mul_of_nonneg_right ?_ (sum_nonneg fun _ _ => Nat.cast_nonneg _)) (not_le.1 hn)
  exact Rat.cast_le.2 <| epsilon_mono t DELTA <| caught_le _ _ H s hpl hpicks fun k hk hdo hw =>
    (answer_good A H s (hone c i opener pl hA hpl rfl) hA hpl rfl hacc ht hk hdo hw).imp_right (·.resolve_right hr)

/-- **The published number stands for good work**: over a uniform sample, one prover's accepted answer overstates
the good tiles' work, at the values its answers show, with probability at most `DELTA`, or two of its answers collide. -/
theorem published_answers (A : Answers passes t) (H : Q → R) (s : S)
    (hone : ∀ c i opener pl, A c i opener → plan i = .ok pl → pl.passes = passes → OneOperand passes) :
    Claims.Pr (fun c => ∃ n i opener, A c i opener ∧ Drawn passes i opener c n ∧
        ¬ CreditClaim (fun _ : S => runSalt passes) (runRoot passes) H s passes A.workload A.trace n) ≤ (DELTA : ℝ) ∨
      Rewound A := by
  refine (ticketShare_answers A H s hone).imp_left
    (le_trans (_root_.Pouw.pr_mono fun c ⟨n, i, opener, hA, hrun, hn⟩ => ?_))
  obtain ⟨pl, hpl, hdraws, rfl, ⟨hacc, -, w, hw, rfl⟩, -⟩ := id hrun
  cases ht : i.testInstance
  · exact ⟨_, i, opener, pl, hA, hrun, ht, hpl, fun share => hn (credit_of_share _ _ H s hpl hacc hw (hdraws ▸ share))⟩
  · exact absurd (claim_zero (test_credit hacc hw ht)) hn

end Verity.Constructions.PearlPlus
