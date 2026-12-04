module

public import Proofs.System.Run

/-!
# The deployments' witnesses

`RemoteSecure` and `OnsiteSecure` each have an honest lemma, their premises holding together at a run the verifier
accepts and whose circuit is feasible, and a nontrivial one, the statement failing at the verifier that accepts
everything.

* `RemoteSecure_honest` is at the toy matmul's run (`ToyRun`). The audit samples every proof block of the toy
  (`toyDesign`) and its session is ideal: the developer registers the proof blocks its transcript has incorrect and
  the session accepts where none of them is sampled (`toySession`, `toyAnalysis`), so both errors are zero. The
  compute audit is ideal too: it accepts where the account does two units of work in the window on the schedule
  the run induces (`toyJoint`, `toyAudited`). The one program registers no proof block and computes the toy with
  every gate declared (`toyAudit`).
* `OnsiteSecure_honest` is at the model's witness run over two windows of one tick (`frame2`), the server's input
  registered (`kept`). The other end of the server's one link is the auditor's device. At the first window's cut,
  tick 0, the capacity audit's premise is that it enforces the registered inputs held; at the second's the run is
  audited for capacity (`keptAudited`), the ideal audit accepting where the capacity account holds one bit over
  tick 0. The attester's record is what its links delivered.
* `RemoteSecure_nontrivial` and `OnsiteSecure_nontrivial` are at the toy with no gate declared, which is feasible
  and a training circuit of more than one MAC.

Neither honest lemma is at Flock, Pearl-C or PoUS's game: the argument system and the audits are ideal ones.
-/

@[expose] public section

namespace Slowdown.SecurityProofs.Witness

open Verity Verity.Game ResourceAccounting ResourceAccounting.SecurityProofs.Actual Slowdown.Security
  Slowdown.Security.Witness Slowdown.Cut Spot.Sampling Finset

open scoped ENNReal

/-- The design that samples every proof block of the toy. -/
abbrev toyDesign : Verity.SamplingDesign (Fin Toy.d.m) := ⟨Unit, fun _ => univ⟩

/-- The ideal session: the developer registers the proof blocks its transcript has incorrect, and the session
accepts where none of them is sampled. -/
abbrev toySession (S R : Finset (Fin Toy.d.m)) : Game Bool := .ret (decide (Disjoint S R))

/-- The ideal session's analysis: the transcript committed is what is registered. -/
def toyAnalysis : ExtractionAnalysis toyDesign (Finset (Fin Toy.d.m)) toySession where
  Tr := Finset (Fin Toy.d.m)
  incorrect X := X
  committed R _ := R
  ks _ _ _ _ := 0
  link _ R _ u X := if u ∈ X ∧ u ∉ R then 1 else 0
  cover S R τ u X hS hX := by
    by_cases hR : u ∈ R
    · have h : ¬ Disjoint S R := fun h => Finset.disjoint_left.1 h hS hR
      simp [Game.prob, h]
    · simp only [Game.prob, hX, hR, not_false_eq_true, and_self, ite_true, zero_add]
      split_ifs <;> simp

theorem toyAnalysis_knowledge : toyAnalysis.KnowledgeSound fun _ _ => 0 := by
  intro R τ tgt
  have h : ∀ ω, atTgt (toyDesign.draw ω) (tgt ω) (toyAnalysis.ks (toyDesign.draw ω) R (τ ω)) = 0 := fun ω => by
    cases h : tgt ω <;> simp [atTgt, toyAnalysis]
  simp [h, avg]

theorem toyAnalysis_binding : toyAnalysis.BindSound fun _ _ => 0 := by
  intro R τ tgt
  have h : ∀ ω, atTgt (toyDesign.draw ω) (tgt ω)
      (fun u => toyAnalysis.link (toyDesign.draw ω) R (τ ω) u (toyAnalysis.committed R τ)) = 0 := fun ω => by
    cases h : tgt ω <;> simp [atTgt, toyAnalysis]
  simp [h, avg]

/-- A sample of every proof block misses no set of one. -/
theorem toyDesign_miss : toyDesign.miss 1 = 0 := by
  simp only [SamplingDesign.miss, ENNReal.iSup_eq_zero]
  intro B hB
  have hne : ¬ Disjoint univ B := fun h => by
    obtain ⟨u, hu⟩ := card_pos.1 hB
    exact Finset.disjoint_left.1 h (mem_univ u) hu
  simp [SamplingDesign.missProb, Game.prCoin, avg, hne]

/-- The device: five bits of state and of memory, five ops of each class and five bits read a tick, with no side
channel. -/
abbrev toyDevice : Device Empty := ⟨5, 5, fun _ => 5, 5, Empty.elim⟩

/-- The schedule the toy run induces on the device at its one leaf, every gate a TC op of the one account. -/
noncomputable abbrev toySchedule : Schedule Empty Unit :=
  ToyRun.actual.schedule {()} ∅ (fun _ => some .tc) (fun _ => ()) (fun _ _ => ()) ((), ()) Empty.elim

theorem toyRun_width (S : Finset (Fin Toy.C.N)) : ToyRun.placed.width S ≤ 5 :=
  (sum_le_sum_of_subset (subset_univ S)).trans (by decide)

theorem toySchedule_fits : toySchedule.Fits toyDevice := by
  intro t
  refine ⟨fun o => ?_, ?_, fun i => i.elim, ?_, ?_⟩
  · simpa [Actual.Run.schedule] using (card_le_univ _).trans (by simp)
  all_goals simpa [Actual.Run.schedule] using toyRun_width _

/-- The ideal joint audit of the toy run: each audit's window is the one tick, and it accepts where the account
does two units of work in it. -/
noncomputable abbrev toyJoint : Run toyDevice Unit Unit Unit Unit where
  acct _ := ()
  win _ := ⟨0, 1⟩
  schedule _ := toySchedule
  fits _ := toySchedule_fits
  accepts _ _ := 2 ≤ toySchedule.work ⟨0, 1⟩ () fun _ => 1

/-- The toy run as an audited run, the device its one leaf. -/
noncomputable abbrev toyAudited : Audited Unit Unit toyDevice Unit Unit Unit Unit where
  audit := toyJoint
  run _ := ToyRun.actual
  usage _ := ⟨fun _ => 1, fun _ _ => ()⟩
  registered _ := ∅
  registered_input _ := fun _ h => absurd h (notMem_empty _)
  acct _ _ := ()
  cls _ _ := some .tc
  chip := {()}
  mem := ∅
  hbm := ((), ())
  side := Empty.elim
  induced _ := rfl

/-- The account does the toy's two units of work in the window. -/
theorem toySchedule_work : toySchedule.work ⟨0, 1⟩ () (fun _ => 1) = 2 := by
  rw [← covers_work ToyRun.actual {()} ∅ (fun _ => some .tc) (fun _ => ()) (fun _ _ => ()) ((), ()) Empty.elim
    (π := fun _ => 1) (fun _ _ => rfl) ⟨0, 1⟩ ()]
  simp only [union_empty]
  change ToyRun.placed.work (fun _ => 1) ((ToyRun.placed.region {()} (Set.Ico 0 1)).filter fun _ => () = ()) = 2
  rw [toyRun_regionAt (show (0 : ℕ) ∈ Set.Ico 0 1 from ⟨le_rfl, Nat.one_pos⟩)]
  decide

/-- **The remote deployment's run at the toy.** The developer registers the proof blocks its transcript has
incorrect, the audit samples every proof block, and the verifier's output is the audit's view with the compute
audit's verdict. The one program registers no proof block and computes the toy with every gate declared. -/
noncomputable abbrev toyAudit : Interaction ((Bool × Finset (Fin Toy.d.m)) × Bool) (Computation Unit Unit) :=
  ⟨(audit toyDesign _ toySession).map fun o => (o, true), Unit, fun _ => ⟨∅, fun _ => PUnit.unit⟩,
    fun _ _ => ToyRun.computation univ⟩

theorem toyAudit_committed : CommittedComputed toyAudit ToyRun.frame Toy.d toyAnalysis Prod.fst := by
  intro P
  refine ⟨Unit, inferInstance, inferInstance,
    fun _ => (⟨∅, fun _ => PUnit.unit⟩ : Strategy (audit toyDesign _ toySession)), fun _ o => (o, true),
    fun Ev => ?_, fun ξ o => ⟨rfl, toy_declared _ (toyRun_circuit univ) _ rfl⟩⟩
  simp [Interaction.run, Game.against, Game.value, Game.prob, audit, avg, Game.map, Game.bind]
  rfl

theorem toyAudit_audited (i : Fin ToyRun.frame.n) (j : Fin ToyRun.frame.cuts.J) :
    ComputeAudited toyAudit ToyRun.frame i j (fun a => a.2 = true) (fun _ => 2) 0 := by
  have hj : j = (0 : Fin 1) := Subsingleton.elim _ _
  subst hj
  intro P
  refine ⟨Empty, Unit, Unit, Unit, Unit, inferInstance, inferInstance, inferInstance, inferInstance, inferInstance,
    inferInstance, inferInstance, inferInstance, toyDevice, toyAudited, fun _ => ((true, univ), true), .compute, 0,
    1, fun _ => 1, 0, 2, fun Ev => ?_, fun ω => ?_, fun ω _ => toySchedule_work.ge, fun ω => by simp, rfl,
    (union_empty _).symm, rfl, rfl, fun _ _ _ => rfl, fun o => le_of_eq (Pouw.pr_eq_zero fun x hx => ?_)⟩
  · simp [Interaction.run, Game.against, Game.value, audit, Game.map, Game.bind, Game.draw]
  · simp [Audited.computation]
  · have h := hx.2
    simp only [Run.work, toySchedule_work] at h
    norm_num at h

/-- The amounts of work leave no work undeclared on `toyHardware`. -/
theorem toy_undeclaredWork : ToyRun.frame.undeclaredWork toyHardware (fun _ _ => 2) = 0 := by
  simp [Frame.undeclaredWork, Frame.len, Hardware.ofLeaves]

/-- **`RemoteSecure`'s honest lemma**: its premises hold together at a run the verifier accepts and whose circuit
is feasible. At `toyAudit` on `toyHardware` over the frame's one window: the amounts of work leave nothing
undeclared, the ideal session is knowledge sound and binding with no error, what the audit commits is what the
machines computed, the window is audited for work at two units with no error, the verifier accepts the program
(the audit's verdict, the policy's check of the toy at `(1, 2)`-inference blocks, and the work at the threshold),
and the program's circuit is within the compute rate, every computed gate using one unit and reading at most two
gates. -/
theorem RemoteSecure_honest :
    ToyRun.frame.On toyHardware ∧
      macBound 5 2 2 1 1 1
          (unaccountedMacs 5 2 2 (ToyRun.frame.undeclaredWork toyHardware (fun _ _ => 2) + 0 * 1) 2 1 1) ≤
        macBound 5 2 2 1 1 1 0 ∧
      toyAnalysis.KnowledgeSound (fun _ _ => 0) ∧ toyAnalysis.BindSound (fun _ _ => 0) ∧
      CommittedComputed toyAudit ToyRun.frame Toy.d toyAnalysis Prod.fst ∧
      (∀ i j, ComputeAudited toyAudit ToyRun.frame i j (fun a => a.2 = true) (fun _ => 2) 0) ∧
      Game.value (fun a => ¬ ((a.1.1 = true ∧ CompliesNested 1 2 5 Toy.d) ∧
        ∀ (_ : Fin ToyRun.frame.n) (_ : Fin ToyRun.frame.cuts.J), a.2 = true ∧ 2 ≤ 2)) (toyAudit.run ()) = 0 ∧
      ∀ a, toyAudit.circuit () a ∈ WorkWithin toyHardware ∩ Priced ∩ FanInAtMost 2 := by
  obtain ⟨hon, -, -, -, -, hcomplies, hfeasible⟩ := RemoteNoTraining_honest
  refine ⟨hon, le_of_eq ?_, toyAnalysis_knowledge, toyAnalysis_binding, toyAudit_committed, toyAudit_audited, ?_,
    fun _ => hfeasible⟩
  · rw [toy_undeclaredWork]
    simp [unaccountedMacs]
  · simp [Interaction.run, Game.against, Game.value, audit, Game.map, Game.bind, hcomplies]

/-- **`RemoteSecure` at the verifier that accepts everything fails.** At the thresholds of no block, no proof block
excepted and no work left undeclared on `toyHardware`, where the bound is at most one MAC: the toy with no gate
declared is within the compute rate, every computed gate using one unit and reading at most two gates, and is a
training circuit of more than one MAC, so accepting it is not sound at the statement's error. -/
theorem RemoteSecure_nontrivial :
    macBound 0 2 2 1 1 1
        (unaccountedMacs 0 2 2 (ToyRun.frame.undeclaredWork toyHardware (fun _ _ => 2) + 0 * 1) 2 1 1) ≤ 1 ∧
      ¬ Sound ((idle (ToyRun.computation ∅)).run ()) (fun _ => True)
        (fun a => (idle (ToyRun.computation ∅)).circuit () a ∈ WorkWithin toyHardware ∩ Priced ∩ FanInAtMost 2 →
          (idle (ToyRun.computation ∅)).circuit () a ∉ TrainingCircuit ToyRun.frame 2 2 1 1 1 1)
        (toyDesign.miss (0 + 1) + 0 + 0 +
          ∑ _ : Fin ToyRun.frame.n, ∑ _ : Fin ToyRun.frame.cuts.J, ENNReal.ofReal 0) := by
  refine ⟨by rw [toy_undeclaredWork]; exact macBound_zero, fun h => ?_⟩
  have hbad : ToyRun.computation ∅ ∈ WorkWithin toyHardware ∩ Priced ∩ FanInAtMost 2 ∧
      ToyRun.computation ∅ ∈ TrainingCircuit ToyRun.frame 2 2 1 1 1 1 :=
    ⟨⟨⟨toyRun_workWithin ∅, fun _ _ => le_rfl⟩, toyRun_fanIn _⟩, toyRun_training _⟩
  simp [Verity.Sound, Interaction.run, Game.against, toyDesign_miss, hbad.1, hbad.2] at h

/-- Two windows of one tick each. -/
abbrev cuts2 : Cuts 2 := ⟨2, fun j => j.val, fun _ _ h => h, rfl, rfl⟩

/-- The frame: the server `{true}` over the two windows. -/
abbrev frame2 : Frame Bool := Frame.single {true} 2 cuts2

/-- The model's witness run with the server's input registered and every other gate the declared circuit's. -/
abbrev kept : Computation Bool Unit :=
  ⟨actual, usage, {0}, by decide, univ.filter fun g => decide (g.val = 0) = false⟩

/-- The device: eight bits of state and of memory, eight ops of each class and eight bits read a tick, with no
side channel. -/
abbrev keptDevice : Device Empty := ⟨8, 8, fun _ => 8, 8, Empty.elim⟩

/-- The schedule the witness run induces on the device whose memory is the server's leaf, the server's input
charged to the account `true` and every other gate to `false`. -/
noncomputable abbrev keptSchedule : Schedule Empty Bool :=
  actual.schedule ∅ {true} (fun _ => some .tc) (fun g => decide (g.val = 0)) usage.link ((), true) Empty.elim

theorem run_width (S : Finset (Fin run.N)) : run.width S ≤ 4 :=
  (sum_le_sum_of_subset (subset_univ S)).trans (by decide)

theorem keptSchedule_fits : keptSchedule.Fits keptDevice := by
  intro t
  have h8 : ∀ f : Bool → ℕ, (∀ a, f a ≤ 4) → ∑ a, f a ≤ 8 := fun f hf => by
    rw [Fintype.sum_bool]
    have := hf true
    have := hf false
    omega
  refine ⟨fun o => h8 _ fun a => ?_, h8 _ fun a => ?_, fun i => i.elim, h8 _ fun a => ?_, h8 _ fun a => ?_⟩
  · simp only [Actual.Run.schedule]
    exact (card_le_univ _).trans_eq (Fintype.card_fin 4)
  all_goals
    simp only [Actual.Run.schedule]
    exact run_width _

/-- The ideal joint audit of the witness run: each audit's window is tick 0, the capacity audit charges the
account `true`, and an audit accepts where that account holds one bit of device memory over the tick. -/
noncomputable abbrev keptJoint : Run keptDevice Bool Unit Unit Unit where
  acct r := match r with
    | .capacity => true
    | _ => false
  win _ := ⟨0, 1⟩
  schedule _ := keptSchedule
  fits _ := keptSchedule_fits
  accepts _ _ := 1 ≤ keptSchedule.held ⟨0, 1⟩ true

/-- The witness run as an audited run, the device's memory the server's leaf. -/
noncomputable abbrev keptAudited : Audited Bool Unit keptDevice Bool Unit Unit Unit where
  audit := keptJoint
  run _ := actual
  usage _ := usage
  registered _ := {0}
  registered_input _ := by decide
  acct _ g := decide (g.val = 0)
  cls _ _ := some .tc
  chip := ∅
  mem := {true}
  hbm := ((), true)
  side := Empty.elim
  induced _ := rfl

/-- The server holds its input at every tick. -/
theorem kept_state (t : ℕ) : (0 : Fin run.N) ∈ actual.state {true} t := by
  simp only [Actual.Run.state, mem_filter, mem_univ, true_and]
  exact Or.inl ⟨true, mem_singleton_self _, by decide, by decide⟩

/-- The capacity account holds the server's input over tick 0. -/
theorem keptSchedule_held : 1 ≤ keptSchedule.held ⟨0, 1⟩ true := by
  change 1 ≤ ∑ τ ∈ Finset.Ico 0 (0 + 1), (keptSchedule τ).mem true
  rw [Nat.Ico_succ_singleton, sum_singleton]
  simp only [Actual.Run.schedule]
  exact (by decide : 1 ≤ run.w 0).trans
    (single_le_sum (f := fun a => run.w a) (fun _ _ => Nat.zero_le _) (mem_filter.2 ⟨kept_state 1, rfl⟩))

/-- The server holds its registered input at the cut that opens the first window. -/
theorem kept_held (i : Fin frame2.n) : kept ∈ RegisteredHeldAtLeast frame2 i (0 : Fin 2) 1 := by
  have h0 : (0 : Fin run.N) ∈ actual.state {true} 0 ∩ {0} := mem_inter.2 ⟨kept_state 0, mem_singleton_self _⟩
  exact (by decide : 1 ≤ run.w 0).trans (single_le_sum (f := fun a => run.w a) (fun _ _ => Nat.zero_le _) h0)

/-- The run's registered inputs are audited for capacity at the second window, its cut the end of tick 0. -/
theorem kept_audited (i : Fin frame2.n) :
    RegisteredAudited (idle kept) frame2 i (1 : Fin 2) (fun _ => 1 ≤ keptSchedule.held ⟨0, 1⟩ true) (fun _ => 1)
      0 := by
  intro P
  refine ⟨Empty, Bool, Unit, Unit, Unit, inferInstance, inferInstance, inferInstance, inferInstance, inferInstance,
    inferInstance, inferInstance, inferInstance, keptDevice, keptAudited, fun _ => (), .compute, 0, 1,
    fun Ev => ?_, fun ω => rfl, fun ω h => h, fun ω => by simp, fun ω g hg => ?_, (empty_union _).symm, rfl, rfl,
    fun x q => le_of_eq (Pouw.pr_eq_zero fun s hs => ?_)⟩
  · simp [Interaction.run, Game.against, Game.value, Game.draw]
  · exact mem_singleton.2 (Fin.ext (by simpa using hg))
  · have h : ((keptSchedule.held ⟨0, 1⟩ true : ℕ) : ℝ) < 1 := by simpa [Run.held] using hs.2
    exact absurd hs.1 (not_le.2 (by exact_mod_cast h))

/-- At any tick the server reads at most one bit from outside it. -/
theorem run_into (t : ℕ) :
    run.width ((run.into (run.region {true} (Set.Ico t (t + 1)))).filter fun a => run.x a ∉ ({true} : Finset Bool)) ≤
      1 := by
  by_cases h : (0 : ℕ) ∈ Set.Ico t (t + 1)
  · rw [region_eq _ h]
    decide
  · rw [region_empty _ h]
    decide

/-- The attester's links deliver at most one bit to the server in a window. -/
theorem kept_observed (i : Fin frame2.n) (j : Fin frame2.cuts.J) :
    kept.observed frame2 i j (hw 1 1 1) {false} ≤ 1 := by
  unfold Computation.observed
  have hI : Finset.Ico (frame2.cuts.τ j.castSucc) (frame2.cuts.τ j.succ) = {j.val} := Nat.Ico_succ_singleton _
  rw [hI, sum_singleton]
  exact (width_mono run fun a ha => mem_filter.2 ⟨(mem_filter.1 ha).1, (mem_filter.1 ha).2.1⟩).trans
    (run_into j.val)

/-- The other end of the server's link is the auditor's device. -/
theorem kept_covered (i : Fin frame2.n) : Covered (hw 1 1 1).ends (hw 1 1 1).β {false} (frame2.server i) := by
  simp [Covered, uncertifiedLinkCapacity, Hardware.ofLeaves]

/-- **`OnsiteSecure`'s honest lemma**: its premises hold together at a run the verifier accepts and whose circuit
is feasible. At `idle kept` on the hardware `hw 1 1 1` over the two windows of `frame2`, the auditor's device the
leaf outside: registration's check is that the server's link ends at it, and enforces its set; the registered
inputs held are audited at each window's cut, at the first by the premise at tick 0 and at the second for capacity
at one bit with no error; the attester enforces its record of what its links delivered; the verifier accepts the
program, the server's memory less the bit held at most `0` and each count at most `1`; and the program's circuit
is within the latencies, the memory and the links, every gate holding one bit. -/
theorem OnsiteSecure_honest :
    frame2.On (hw 1 1 1) ∧
      (registration frame2 (hw 1 1 1) {false} fun _ : Unit =>
        ∀ i, Covered (hw 1 1 1).ends (hw 1 1 1).β {false} (frame2.server i)).Enforces (idle kept) ∧
      (∀ i j, RegisteredHeldAudited (idle kept) frame2 i j (fun _ => 1 ≤ keptSchedule.held ⟨0, 1⟩ true)
        (fun _ => 1) 0) ∧
      (∀ i j, (countOn frame2 i j (hw 1 1 1) {false} (fun _ : Unit => True)
        (fun _ => kept.observed frame2 i j (hw 1 1 1) {false}) 0).Enforces (idle kept)) ∧
      Game.value (fun _ : Unit => ¬ ((∀ i, Covered (hw 1 1 1).ends (hw 1 1 1).β {false} (frame2.server i)) ∧
        ∀ i j, (1 ≤ keptSchedule.held ⟨0, 1⟩ true ∧ (hw 1 1 1).M (frame2.server i) - 1 ≤ 0) ∧ True ∧
          kept.observed frame2 i j (hw 1 1 1) {false} ≤ 1)) ((idle kept).run ()) = 0 ∧
      ∀ a, (idle kept).circuit () a ∈
        Causal (hw 1 1 1) ∩ Boolean ∩ HeldWithin (hw 1 1 1) ∩ DeliveredWithin (hw 1 1 1) := by
  have hfeasible := OnsiteNoTraining_honest.2.2.2.2.2
  have haccept : (∀ i, Covered (hw 1 1 1).ends (hw 1 1 1).β {false} (frame2.server i)) ∧
      ∀ i j, (1 ≤ keptSchedule.held ⟨0, 1⟩ true ∧ (hw 1 1 1).M (frame2.server i) - 1 ≤ 0) ∧ True ∧
        kept.observed frame2 i j (hw 1 1 1) {false} ≤ 1 :=
    ⟨kept_covered, fun i j => ⟨⟨keptSchedule_held, by simp [Hardware.ofLeaves]⟩, trivial, kept_observed i j⟩⟩
  have key : ∀ Q : Prop, Q → Game.value (fun _ : Unit => ¬ Q) ((idle kept).run ()) = 0 := fun Q hQ => by
    simp [Interaction.run, Game.against, hQ]
  refine ⟨fun _ => Set.mem_univ _, registration_enforces _ _ _ _ _ fun _ h => h,
    fun i => Fin.forall_fin_two.2 ⟨⟨fun h => absurd h (lt_irrefl 0), fun _ => enforces_idle kept _ (kept_held i)⟩,
      ⟨fun _ => kept_audited i, fun h => absurd h Nat.one_ne_zero⟩⟩,
    fun i j => enforces_idle kept _ rfl, key _ haccept,
    fun _ => ⟨⟨⟨hfeasible.1.1, hfeasible.2⟩, hfeasible.1.2.2.1⟩, hfeasible.1.2.2.2⟩⟩

/-- The toy's run is within the latencies, the memory and the links of `toyHardware`, every gate holding one
bit. -/
theorem toyRun_feasible (S : Finset (Fin Toy.C.N)) :
    ToyRun.computation S ∈
      Causal toyHardware ∩ Boolean ∩ HeldWithin toyHardware ∩ DeliveredWithin toyHardware := by
  have hB : Toy.C.Boolean := ⟨fun _ => rfl, by decide⟩
  refine ⟨⟨⟨fun _ _ _ => le_rfl, hB⟩, fun X _ t => ?_⟩, fun _ _ _ hx => absurd rfl hx,
    fun e y a b => ?_⟩
  · rcases X.eq_empty_or_nonempty with rfl | hX
    · simp [Actual.Run.mem, Actual.Run.state, Circuit.width]
    · exact (toyRun_width _).trans (by simpa [Hardware.ofLeaves] using Nat.le_mul_of_pos_left 5 (card_pos.2 hX))
  · have he : ToyRun.placed.readOn (fun _ _ => ()) e y (Set.Ico a b) = ∅ := by
      ext g
      simp [Placed.readOn]
    change ToyRun.placed.width (ToyRun.placed.readOn (fun _ _ => ()) e y (Set.Ico a b)) ≤ _
    rw [he]
    simp [Circuit.width]

/-- **`OnsiteSecure` at the verifier that accepts everything fails.** At the thresholds of nothing carried and
nothing delivered outside the registered inputs, where the bound at the frame's one window is at most one MAC: the
toy with no gate declared is within the latencies, the memory and the links of `toyHardware`, every gate holding
one bit, and is a training circuit of more than one MAC, so accepting it is not sound at the statement's error. -/
theorem OnsiteSecure_nontrivial :
    macBound (ToyRun.frame.n * ToyRun.frame.cuts.J) (0 + 0) 2 1 1 1 0 ≤ 1 ∧
      ¬ Sound ((idle (ToyRun.computation ∅)).run ()) (fun _ => True)
        (fun a => (idle (ToyRun.computation ∅)).circuit () a ∈
            Causal toyHardware ∩ Boolean ∩ HeldWithin toyHardware ∩ DeliveredWithin toyHardware →
          (idle (ToyRun.computation ∅)).circuit () a ∉ TrainingCircuit ToyRun.frame (0 + 0) 2 1 1 1 1)
        (∑ _ : Fin ToyRun.frame.n, ∑ _ : Fin ToyRun.frame.cuts.J, (ENNReal.ofReal 0 + 0)) := by
  refine ⟨by simp [macBound, alphaHE], fun h => ?_⟩
  have hbad := toyRun_feasible ∅
  have htrain : ToyRun.computation ∅ ∈ TrainingCircuit ToyRun.frame (0 + 0) 2 1 1 1 1 := toyRun_training _
  simp [Verity.Sound, Interaction.run, Game.against, hbad, htrain] at h

end Slowdown.SecurityProofs.Witness
