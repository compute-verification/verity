module

public import Proofs.Constructions.Pouw.Extract

/-!
# PoUW, the published number with no `Committed`

The run's commitment, and so its passes, come before the sample (`RunSpec.afterOrder`: `RUN`, then `SAMPLE_FLIP`). Fix the
passes and let the sample vary: the answers one prover gives, each to its own sample, show the values behind the roots
(`workloadOf`, `traceOf`), fixed before the sample. `published_answers`: the published number exceeds the good tiles' work at
those values with probability at most `DELTA`, or two of those answers collide (`Rewound`).
-/

@[expose] public section

namespace Verity.Constructions.Pouw

open PouwVerifier.PearlPlus Properties.Pouw.PearlPlus
open _root_.Pouw (pr)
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
noncomputable def Answers.workload (A : Answers passes t) : Workload := workloadOf passes A.Reached A.opening
noncomputable def Answers.trace (A : Answers passes t) : Trace := traceOf passes A.Reached A.opening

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
  rcases extract_on hpl ht hone A.Reached A.opening with hx | ⟨pi, tid, pi', tid', p, p', o, o', -, -, hp, hp', ho, ho', hc⟩
  swap
  · obtain ⟨c₁, h₁⟩ := A.opening_ok ho
    obtain ⟨c₂, h₂⟩ := A.opening_ok ho'
    exact .inr (.inr ⟨c₁, c₂, _, _, o, o', p, p', h₁, h₂, hp, hp', hc⟩)
  have hL := layout_of hpl ht A.Reached A.opening
  refine cell_good _ _ H s h hpl hL (salt_of hpl) (root_of hone) hk hdo hw fun o cm ho hacc hcm => ?_
  have hpi := (mem_cells.1 hk).1
  have hof := cell_tileOf hL hk
  obtain ⟨pos, rows, cols, ht', -⟩ := id hof
  have hO : A.Opens c (k.i, k.weight.1.2) o := ⟨i, opener, pl, hA, hpl, rfl, h, hdo, ho⟩
  have hr : A.Reached (k.i, k.weight.1.2) := ⟨o, c, hO⟩
  have hop : A.opening k.i k.weight.1.2 = .ok hr.choose := by unfold Answers.opening; exact choose_of hr
  obtain ⟨c', hO'⟩ := hr.choose_spec
  obtain ⟨cm', hcm', hoc, hh⟩ := hx _ _ _ _ pos rows cols _ ⟨hr, hpi, hop, hO'.accepted hpi, ht'⟩ hof
  cases hcm.symm.trans hcm'
  refine ⟨_, hO'.accepted hpi, hoc, fun hcol => ⟨c, c', _, _, o, _, k.p, k.p, hO, hO', hpi, hpi,
    hcol.mono (fun _ => id) fun x hx => ?_⟩⟩
  rcases List.mem_append.1 hx with hx | hx
  · exact hx
  · exact leafHashed_sub ht' (hh ▸ hx)

/-- **The published number stands for good work, with no `Committed`**: over a uniform sample, one prover's accepted answer overstates
the good tiles' work, at the values its answers show, with probability at most `DELTA`, or two of its answers collide. -/
theorem published_answers (A : Answers passes t) (H : Q → R) (s : S)
    (hone : ∀ c i opener pl, A c i opener → plan i = .ok pl → pl.passes = passes → OneOperand passes) :
    pr (fun c => ∃ n i opener, A c i opener ∧ Drawn passes i opener c n ∧
        ¬ CreditClaim (fun _ : S => runSalt passes) (runRoot passes) H s passes A.workload A.trace n) ≤ (DELTA : ℝ) ∨
      Rewound A := by
  by_cases hr : Rewound A
  · exact .inr hr
  refine .inl (pr_drawn_le (U := A.workload) (τ := A.trace) _ _ H s fun c ⟨n, i, opener, hA, hrun, hn⟩ =>
    drawn_credit _ _ H s hrun (fun pl hpl hp hacc ht k hk hdo hw => ?_) hn)
  exact (answer_good A H s (hone c i opener pl hA hpl hp) hA hpl hp hacc ht hk hdo hw).imp_right (·.resolve_right hr)

end Verity.Constructions.Pouw
