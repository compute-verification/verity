module

public import Proofs.System.Run
public import Proofs.Pous.StreamedWipe.Honest
public import Proofs.Pous.PeriodWitnesses
public import Proofs.Poub.Bandwidth.Honest
public import Proofs.Pouw.PearlC.Rev1Witness
public import Proofs.Pouw.PearlC.Completeness

/-!
# The deployments' witnesses

`RemoteSecure`, `RemoteRegisteredSecure`, `OnsiteSecure`, `OnsiteWipeSecure`, `OnsiteLogSecure` and
`OnsiteWipeLogSecure` each have an honest lemma, their premises holding together at a run the verifier accepts and
whose circuit is feasible, and a nontrivial one, the statement failing at the verifier that accepts everything.

* `RemoteSecure_honest` is at the toy matmul's run (`ToyRun`). The audit samples every proof block of the toy
  (`toyDesign`) and its session is ideal: the developer registers the proof blocks its transcript has incorrect and
  the session accepts where none of them is sampled (`toySession`, `toyAnalysis`), so both errors are zero. The
  audit of work is ideal too: it enforces two units of work in the window with no error. The one program registers
  no proof block and computes the toy with every gate declared (`toyAudit`).
* `RemoteRegisteredSecure_honest` is at the same run at every registration, the registration a log and its check
  the remote check, which the example's remote log passes (`Verity.Registration.Example.remote`).
* `OnsiteSecure_honest` is at the model's witness run over two windows of one tick (`frame2`), the server's input
  registered (`kept`). The other end of the server's one link is the auditor's device. At the first window's cut,
  tick 0, the capacity audit's premise is that it enforces the registered inputs held; at the second's the run is
  audited for capacity (`keptAudited`), the ideal audit accepting where the capacity account holds one bit over
  tick 0. The attester's record is what its links delivered.
* `OnsiteWipeSecure_honest` is at the same run and the wipe of one label of one bit against the honest server
  (`PousStreamedWipe.honest`), at any number of bits of prior content: the challenger accepts it on every run, and
  the server carries nothing outside its registered input across either cut. The run's verdict reads nothing of
  the wipe's game.
* `OnsiteLogSecure_honest` and `OnsiteWipeLogSecure_honest` are at the example's log on site
  (`Verity.Registration.Example.onsite`), which passes the check on site with every boundary link mediated, and
  at one registered input on its host over one window (`siteKept`), which computes nothing. The window opens at
  tick 0, so PoUS's audit there is the premise; the wipe is against the honest server.
* The nontrivial lemmas are at the toy with no gate declared, which is feasible and a training circuit of more than
  one MAC: on one leaf (`ToyRun`), and for the two at a log on the example's host (`siteToy`), where the log passes
  the check and PoUS accept everything.

No deployment's honest lemma is at Flock or Pearl-C: the argument system and the audit of work are ideal ones.
The capacity audit is an ideal one in each but `OnsitePousSecure_honest`, where it is PoUS's period.

Each subprotocol's tie to the machines has an instance here: `toyAudit_committed` (`CommittedComputed`),
`pearl_tie` (`PearlCAudited`), `feed_tie` (`PoubAudited`), `kept_wipe` (`WipeAtMachine`), `kept_audited`
(`RegisteredAudited`), and one no deployment's statement takes, `held_audited` (`CapacityAudited`).

PoUS's tie at its deployed check has one too, `PousRegisteredRun_honest` (`PousRegisteredAudited`): a server of
one leaf holding `C`'s `FULL` bits as registered inputs (`storeAudited`), the capacity audit's verdict the
verifier's whole decision on the certified session outside a break, at the deployed budget and the certificate
`S₀`. `OnsitePousSecure_honest` is `OnsitePousSecure`'s honest lemma at that run on the hardware `hw 1 FULL 1`:
its premises hold together, the circuit is feasible at every coin, and the verifier accepts at every coin or the
session's play holds a SHA-512 collision. Nothing ties the session's store to the values the server's gates hold:
no premise of the tie asks it.

PoUS's tie over a period has one, `PousPooledRun_honest` (`PousPooledAudited`): the same store over a period of `U`
sessions, the certified session at each tick, each auditing the cut that opens the next window of a frame of
`U + 1` windows of one tick. `OnsitePousPooledSecure_honest` is `OnsitePousPooledSecure`'s honest lemma at that run
at `10,080` sessions, where `M = 210` meets the count at `δ' = 2^-64`.

PoUB's tie has one, `PoubDeliveredRun_honest` (`PoubAudited`): a store of `N` blocks of `b` bits on the leaf
outside the server, each bit a registered input, read by one gate of the server over the frame's window
(`feedComputation`), the run the bandwidth audit's game against its honest device (`feedPlay`). The game accepts at
every coin and the links deliver the device's ingress, the store's `N b` bits. The gates' values are not the game's
store: no premise of the tie asks it.

`accounted_honest` is the limits' leftovers at one run (`MemoryAccounted`, `LinksAccounted`): two registered
inputs, one on the server's leaf and one on the leaf outside, and one gate of the server that reads both (`both`),
on the hardware `hw 1 1 1`. Its stack is a subprotocol that enforces the registered bit the server holds and one
that enforces the registered bit its link delivers: the first leaves nothing of the server's memory and the second
nothing of its link, so thresholds of `0` and `0` hold.

PoUW's tie has one, `PouwWorkRun_honest` (`PearlCAudited`): the toy run, each of its two gates using `137,472`
units, the run Pearl-C's game against the honest program on one unit of shape `1 × 1024 × 128`, whose reference
work is `274,944` (`pearlRun`). The protocol is rev1's at the H100 record with no noise, and the cost model has two
programs, the honest reference and the one that commits nothing (`witnessCM`), so the gap property per coin holds
there at gap `1/10` with no failure. The audit accepts at every coin and the declared gates do the unit's reference
work, which is at least the program's cost. The model has no program that skips work, and the gates' values are
not the unit's products: no premise of the tie asks it.
-/

@[expose] public section

namespace Verity.SecurityProofs.Witness

open Verity Verity.Game ResourceAccounting ResourceAccounting.SecurityProofs.Actual Verity.Security
  Verity.Security.Witness Slowdown.Cut Spot.Sampling Finset Pous Verity.Registration.Example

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

theorem atTgt_zero {U : Type} [DecidableEq U] (S : Finset U) (t : Option U) : atTgt S t (fun _ => 0) = 0 := by
  cases t <;> simp [atTgt]

theorem toyAnalysis_knowledge : toyAnalysis.KnowledgeSound fun _ _ => 0 := by
  intro R τ tgt
  simp [toyAnalysis, atTgt_zero, avg]

theorem toyAnalysis_binding : toyAnalysis.BindSound fun _ _ => 0 := by
  intro R τ tgt
  simp [toyAnalysis, atTgt_zero, avg]

/-- A sample of every proof block misses no set of one. -/
theorem toyDesign_miss : toyDesign.miss 1 = 0 := by
  simp only [SamplingDesign.miss, ENNReal.iSup_eq_zero]
  intro B hB
  have hne : ¬ Disjoint univ B := fun h => by
    obtain ⟨u, hu⟩ := card_pos.1 hB
    exact Finset.disjoint_left.1 h (mem_univ u) hu
  simp [SamplingDesign.missProb, Game.prCoin, avg, hne]

theorem toyRun_width (S : Finset (Fin Toy.C.N)) : ToyRun.placed.width S ≤ 5 :=
  (sum_le_sum_of_subset (subset_univ S)).trans (by decide)

/-- **The remote deployment's run at the toy.** The developer registers the proof blocks its transcript has
incorrect, the audit samples every proof block, and the verifier's output is the audit's view with the verdict of
the audit of work. The one program registers no proof block and computes the toy with every gate declared. -/
noncomputable abbrev toyAudit : Interaction ((Bool × Finset (Fin Toy.d.m)) × Bool) (Computation Unit Unit) :=
  ⟨(audit toyDesign _ toySession).map fun o => (o, true), Unit, fun _ => ⟨∅, fun _ => PUnit.unit⟩,
    fun _ _ => ToyRun.computation univ⟩

theorem toyAudit_committed : CommittedComputed toyAudit ToyRun.frame Toy.d toyAnalysis Prod.fst := by
  intro P
  refine ⟨Unit, inferInstance, inferInstance,
    fun _ => (⟨∅, fun _ => PUnit.unit⟩ : Strategy (audit toyDesign _ toySession)), fun _ o => (o, true),
    fun Ev => ?_, fun ξ => ⟨Set.mem_univ _, fun o => ⟨id, toy_declared _ (toyRun_circuit univ) _ rfl⟩⟩⟩
  simp [Interaction.run, Game.against, Game.value, Game.prob, audit, avg, Game.map, Game.bind]
  rfl

/-- The ideal audit of work at the toy: the declared gates do two units of work in the window, with no error. -/
abbrev toyWork (i : Fin ToyRun.frame.n) (j : Fin ToyRun.frame.cuts.J) :
    Layer ((Bool × Finset (Fin Toy.d.m)) × Bool) (Computation Unit Unit) :=
  worked ToyRun.frame i j (fun a => a.2 = true) 2 0

theorem toyWork_enforces (i : Fin ToyRun.frame.n) (j : Fin ToyRun.frame.cuts.J) :
    (toyWork i j).Enforces toyAudit :=
  fun _ => sound_of_imp _ fun _ _ => toyRun_work i j

/-- The amounts of work leave no work undeclared on `toyHardware`. -/
theorem toy_undeclaredWork : ToyRun.frame.undeclaredWork toyHardware (fun _ _ => 2) = 0 := by
  simp [Frame.undeclaredWork, Frame.len, Hardware.ofLeaves]

/-- **`RemoteSecure`'s honest lemma**: its premises hold together at a run the verifier accepts and whose circuit
is feasible. At `toyAudit` on `toyHardware` over the frame's one window: the amounts of work leave nothing
undeclared, the ideal session is knowledge sound and binding with no error, what the audit commits is what the
machines computed, the window's audit enforces two units of work with no error, the verifier accepts the program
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
      (∀ i j, (toyWork i j).Enforces toyAudit) ∧
      Game.value (fun a => ¬ ((a.1.1 = true ∧ CompliesNested 1 2 5 Toy.d) ∧
        ∀ (_ : Fin ToyRun.frame.n) (_ : Fin ToyRun.frame.cuts.J), a.2 = true ∧ 2 ≤ 2)) (toyAudit.run ()) = 0 ∧
      ∀ a, toyAudit.circuit () a ∈ WorkWithin toyHardware ∩ Priced ∩ FanInAtMost 2 := by
  obtain ⟨hon, -, -, -, -, hcomplies, hfeasible⟩ := remote_honest
  refine ⟨hon, le_of_eq ?_, toyAnalysis_knowledge, toyAnalysis_binding, toyAudit_committed, toyWork_enforces, ?_,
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
        (toyDesign.miss (0 + 1) + 0 + 0 + ∑ _ : Fin ToyRun.frame.n, ∑ _ : Fin ToyRun.frame.cuts.J, 0) := by
  refine ⟨by rw [toy_undeclaredWork]; exact macBound_zero, fun h => ?_⟩
  have hbad : ToyRun.computation ∅ ∈ WorkWithin toyHardware ∩ Priced ∩ FanInAtMost 2 ∧
      ToyRun.computation ∅ ∈ TrainingCircuit ToyRun.frame 2 2 1 1 1 1 :=
    ⟨⟨⟨toyRun_workWithin ∅, fun _ _ => le_rfl⟩, toyRun_fanIn _⟩, toyRun_training _⟩
  simp [Verity.Sound, Interaction.run, Game.against, toyDesign_miss, hbad.1, hbad.2] at h

/-- **`RemoteRegisteredSecure`'s honest lemma**: its premises hold together at a registration the verifier
accepts. The registration is a log and its check the remote check; at every log the run is `toyAudit` and the
declared circuit the toy. At every log that passes the check `RemoteSecure`'s premises hold as in
`RemoteSecure_honest`, the design missing no proof block; the verifier accepts the program that registers the
example's remote log, which passes the check; and the program's circuit is within the compute rate, every computed
gate using one unit and reading at most two gates. -/
theorem RemoteRegisteredSecure_honest :
    (∀ log : Registration, Registration.Valid digests auditor .remote log →
        toyDesign.miss (0 + 1) ≤ 0 ∧ toyAnalysis.KnowledgeSound (fun _ _ => 0) ∧
          toyAnalysis.BindSound (fun _ _ => 0) ∧
          CommittedComputed toyAudit ToyRun.frame Toy.d toyAnalysis Prod.fst ∧
          ∀ i j, (toyWork i j).Enforces toyAudit) ∧
      Game.value (fun x => ¬ (Registration.Valid digests auditor .remote x.1 ∧
        (x.2.1.1 = true ∧ CompliesNested 1 2 5 Toy.d) ∧
          ∀ (_ : Fin ToyRun.frame.n) (_ : Fin ToyRun.frame.cuts.J), x.2.2 = true ∧ 2 ≤ 2))
        ((Interaction.registerFirst fun _ : Registration => toyAudit).run ⟨[remote], ()⟩) = 0 ∧
      ∀ x, (Interaction.registerFirst fun _ : Registration => toyAudit).circuit ⟨[remote], ()⟩ x ∈
        WorkWithin toyHardware ∩ Priced ∩ FanInAtMost 2 := by
  obtain ⟨-, -, hks, hbind, hcom, haud, hacc, hfeas⟩ := RemoteSecure_honest
  refine ⟨fun _ _ => ⟨toyDesign_miss.le, hks, hbind, hcom, haud⟩, ?_, fun x => hfeas x.2⟩
  exact (Interaction.value_registerFirst (fun _ : Registration => toyAudit) ⟨[remote], ()⟩ _).trans
    (le_antisymm ((Game.value_mono (fun a ha hx => ha ⟨remote_valid, hx⟩) _).trans hacc.le) zero_le)

/-- **`RemoteRegisteredSecure` at the verifier that accepts every run fails.** At the thresholds of
`RemoteSecure_nontrivial`, where the bound is at most one MAC: the program that registers the example's remote
log, which passes the check, and computes the toy with no gate declared is feasible and a training circuit of more
than one MAC, so accepting it at the registration's check alone is not sound at the statement's error. -/
theorem RemoteRegisteredSecure_nontrivial :
    Registration.Valid digests auditor .remote [remote] ∧
      ¬ Sound ((Interaction.registerFirst fun _ : Registration => idle (ToyRun.computation ∅)).run ⟨[remote], ()⟩)
        (fun x => Registration.Valid digests auditor .remote x.1)
        (fun x =>
          (Interaction.registerFirst fun _ : Registration => idle (ToyRun.computation ∅)).circuit ⟨[remote], ()⟩ x ∈
              WorkWithin toyHardware ∩ Priced ∩ FanInAtMost 2 →
            (Interaction.registerFirst fun _ : Registration => idle (ToyRun.computation ∅)).circuit
              ⟨[remote], ()⟩ x ∉ TrainingCircuit ToyRun.frame 2 2 1 1 1 1)
        (0 + 0 + 0 + ∑ _ : Fin ToyRun.frame.n, ∑ _ : Fin ToyRun.frame.cuts.J, 0) := by
  refine ⟨remote_valid, fun h => RemoteSecure_nontrivial.2 ?_⟩
  have h' := (Interaction.value_registerFirst (fun _ : Registration => idle (ToyRun.computation ∅))
    ⟨[remote], ()⟩ _).symm.trans_le h
  have hm : toyDesign.miss (0 + 1) = 0 := toyDesign_miss
  change Game.value _ _ ≤ _
  rw [hm]
  exact (Game.value_mono (fun a ha => ⟨remote_valid, ha.2⟩) _).trans h'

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

/-- Any schedule the witness run induces fits the device. -/
theorem schedule_fits (chip mem : Finset Bool) (acct : Fin run.N → Bool) :
    (actual.schedule chip mem (fun _ => some .tc) acct usage.link ((), true) Empty.elim).Fits keptDevice := by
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
  fits _ := schedule_fits _ _ _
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

/-- The server holds its registered input at the cut that opens each window. -/
theorem kept_held (i : Fin frame2.n) (j : Fin frame2.cuts.J) : kept ∈ RegisteredHeldAtLeast frame2 i j 1 := by
  have h0 : (0 : Fin run.N) ∈ actual.state {true} (frame2.cuts.τ j.castSucc) ∩ {0} :=
    mem_inter.2 ⟨kept_state _, mem_singleton_self _⟩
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
  · change _ = Game.value _ (Game.coin _ Game.ret)
    simp [Interaction.run, Game.against, Game.value]
  · exact mem_singleton.2 (Fin.ext (by simpa using hg))
  · have h : ((keptSchedule.held ⟨0, 1⟩ true : ℕ) : ℝ) < 1 := by simpa [Run.held] using hs.2
    exact absurd hs.1 (not_le.2 (by exact_mod_cast h))

/-- The model's witness run with the server's input the declared circuit's one gate. -/
abbrev heldRun : Computation Bool Unit :=
  ⟨actual, usage, ∅, fun _ h => absurd h (notMem_empty _), univ.filter fun g => decide (g.val = 0) = true⟩

/-- The witness run as an audited run with no input registered. -/
noncomputable abbrev heldAudited : Audited Bool Unit keptDevice Bool Unit Unit Unit :=
  { keptAudited with registered := fun _ => ∅, registered_input := fun _ _ h => absurd h (notMem_empty _) }

/-- The run is audited for capacity at the second window, the gate the audit charges the declared circuit's. -/
theorem held_audited (i : Fin frame2.n) :
    CapacityAudited (idle heldRun) frame2 i (1 : Fin 2) (fun _ => 1 ≤ keptSchedule.held ⟨0, 1⟩ true) (fun _ => 1)
      0 := by
  intro P
  refine ⟨Empty, Bool, Unit, Unit, Unit, inferInstance, inferInstance, inferInstance, inferInstance, inferInstance,
    inferInstance, inferInstance, inferInstance, keptDevice, heldAudited, fun _ => (), .capacity, 0, 1,
    fun Ev => ?_, fun ω => rfl, fun ω h => h, fun ω => by simp, rfl, (empty_union _).symm, rfl, rfl,
    fun x q => le_of_eq (Pouw.pr_eq_zero fun s hs => ?_)⟩
  · change _ = Game.value _ (Game.coin _ Game.ret)
    simp [Interaction.run, Game.against, Game.value]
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
leaf outside: the coverage's check is that the server's link ends at it, and enforces its set; the registered
inputs held are audited at each window's cut, at the first by the premise at tick 0 and at the second for capacity
at one bit with no error; the network attester's record is what its links delivered; the verifier accepts the
program, the server's memory less the bit held at most `0` and each count at most `1`; and the program's circuit
is within the latencies, the memory and the links, every gate holding one bit. -/
theorem OnsiteSecure_honest :
    frame2.On (hw 1 1 1) ∧
      (coverage frame2 (hw 1 1 1) {false} fun _ : Unit =>
        ∀ i, Covered (hw 1 1 1).ends (hw 1 1 1).β {false} (frame2.server i)).Enforces (idle kept) ∧
      (∀ i j, RegisteredHeldAudited (idle kept) frame2 i j (fun _ => 1 ≤ keptSchedule.held ⟨0, 1⟩ true)
        (fun _ => 1) 0) ∧
      (∃ A : NetworkAttester (idle kept) frame2 (hw 1 1 1) {false},
        ∀ a i j, A.record a i j = kept.observed frame2 i j (hw 1 1 1) {false}) ∧
      Game.value (fun _ : Unit => ¬ ((∀ i, Covered (hw 1 1 1).ends (hw 1 1 1).β {false} (frame2.server i)) ∧
        ∀ i j, (1 ≤ keptSchedule.held ⟨0, 1⟩ true ∧ (hw 1 1 1).M (frame2.server i) - 1 ≤ 0) ∧ True ∧
          kept.observed frame2 i j (hw 1 1 1) {false} ≤ 1)) ((idle kept).run ()) = 0 ∧
      ∀ a, (idle kept).circuit () a ∈
        Causal (hw 1 1 1) ∩ Boolean ∩ HeldWithin (hw 1 1 1) ∩ DeliveredWithin (hw 1 1 1) := by
  have hfeasible : served ∈ H (hw 1 1 1) ∩ Boolean := ⟨served_feasible, fun _ => rfl, by decide⟩
  have haccept : (∀ i, Covered (hw 1 1 1).ends (hw 1 1 1).β {false} (frame2.server i)) ∧
      ∀ i j, (1 ≤ keptSchedule.held ⟨0, 1⟩ true ∧ (hw 1 1 1).M (frame2.server i) - 1 ≤ 0) ∧ True ∧
        kept.observed frame2 i j (hw 1 1 1) {false} ≤ 1 :=
    ⟨kept_covered, fun i j => ⟨⟨keptSchedule_held, by simp [Hardware.ofLeaves]⟩, trivial, kept_observed i j⟩⟩
  have key : ∀ Q : Prop, Q → Game.value (fun _ : Unit => ¬ Q) ((idle kept).run ()) = 0 := fun Q hQ => by
    simp [Interaction.run, Game.against, hQ]
  refine ⟨fun _ => Set.mem_univ _, coverage_enforces _ _ _ _ _ fun _ h => h,
    fun i => Fin.forall_fin_two.2 ⟨⟨fun h => absurd h (lt_irrefl 0), fun _ => enforces_idle kept _ (kept_held i 0)⟩,
      ⟨fun _ => kept_audited i, fun h => absurd h Nat.one_ne_zero⟩⟩,
    ⟨NetworkAttester.ofEq _ _ _ _ (fun _ i j => kept.observed frame2 i j (hw 1 1 1) {false}) fun _ _ _ _ => rfl,
      fun _ _ _ => rfl⟩, key _ haccept,
    fun _ => ⟨⟨⟨hfeasible.1.1, hfeasible.2⟩, hfeasible.1.2.2.1⟩, hfeasible.1.2.2.2⟩⟩

/-- The server carries nothing outside its registered input across the cut that opens each window. -/
theorem kept_carried (i : Fin frame2.n) (j : Fin frame2.cuts.J) : kept ∈ CarriedAtMost frame2 i j 0 := by
  simpa [Hardware.ofLeaves] using MemoryAccounted frame2 (hw 1 1 1) i j 1 (fun _ => Set.mem_univ _) kept
    (OnsiteSecure_honest.2.2.2.2.2 ()).1.2 (kept_held i j)

/-- The labels of the wipe of one label of one bit, under a key of no bits. -/
abbrev keptLabels : Bits 0 → Fin 1 → Bits 1 := fun _ _ _ => false

/-- The wipe against the honest server is at the machines at each window's cut, at nothing carried outside the
registered inputs, at any number `q` of bits of prior content. -/
theorem kept_wipe (q : ℕ) (i : Fin frame2.n) (j : Fin frame2.cuts.J) :
    WipeAtMachine (idle kept) frame2 i j (fun _ => True) 0 (q := q) (M := 1) (Eg := 0) (k := 1) keptLabels
      (StreamedWipe.prfAdvantage keptLabels (StreamedWipe.wipeDistinguisher (PousStreamedWipe.honest 1 1 1 q))) := by
  intro P
  refine ⟨Unit, inferInstance, inferInstance, fun _ => PousStreamedWipe.honest 1 1 1 q, fun _ _ => (),
    fun Ev => ?_, fun ξ => ⟨(le_rfl : StreamedWipe.prfAdvantage keptLabels _ ≤ _), fun x =>
      ⟨fun _ => PousStreamedWipe.honest_accepts _ _ _,
      fun h => absurd (kept_carried i j) h⟩⟩⟩
  rw [avg_const]
  refine Eq.trans ?_ (prob_flip _ _).symm
  simp [Interaction.run, Game.against, Game.value, prCoin, avg_const]

/-- **`OnsiteWipeSecure`'s honest lemma**: its premises hold together at a run the verifier accepts and whose
circuit is feasible. At `idle kept` on the hardware `hw 1 1 1` over the two windows of `frame2`, the auditor's
device the leaf outside, and at any number `q` of bits of prior content: the coverage's check is that the server's
link ends at it, and enforces its set; the wipe of one label of one bit against the honest server is at the
machines at each window's cut, at nothing carried outside the registered inputs; the network attester's record is
what its links delivered; the verifier accepts the program, each count at most `1`; and the program's circuit is
within the latencies and the links, every gate holding one bit. -/
theorem OnsiteWipeSecure_honest (q : ℕ) :
    (coverage frame2 (hw 1 1 1) {false} fun _ : Unit =>
        ∀ i, Covered (hw 1 1 1).ends (hw 1 1 1).β {false} (frame2.server i)).Enforces (idle kept) ∧
      (∀ i j, WipeAtMachine (idle kept) frame2 i j (fun _ => True) 0 (q := q) (M := 1) (Eg := 0) (k := 1) keptLabels
        (StreamedWipe.prfAdvantage keptLabels
          (StreamedWipe.wipeDistinguisher (PousStreamedWipe.honest 1 1 1 q)))) ∧
      (∃ A : NetworkAttester (idle kept) frame2 (hw 1 1 1) {false},
        ∀ a i j, A.record a i j = kept.observed frame2 i j (hw 1 1 1) {false}) ∧
      Game.value (fun _ : Unit => ¬ ((∀ i, Covered (hw 1 1 1).ends (hw 1 1 1).β {false} (frame2.server i)) ∧
        ∀ i j, True ∧ True ∧ kept.observed frame2 i j (hw 1 1 1) {false} ≤ 1)) ((idle kept).run ()) = 0 ∧
      ∀ a, (idle kept).circuit () a ∈ Causal (hw 1 1 1) ∩ Boolean ∩ DeliveredWithin (hw 1 1 1) := by
  obtain ⟨-, hreg, -, hcount, -, hfeasible⟩ := OnsiteSecure_honest
  have haccept : (∀ i, Covered (hw 1 1 1).ends (hw 1 1 1).β {false} (frame2.server i)) ∧
      ∀ i j, True ∧ True ∧ kept.observed frame2 i j (hw 1 1 1) {false} ≤ 1 :=
    ⟨kept_covered, fun i j => ⟨trivial, trivial, kept_observed i j⟩⟩
  have key : ∀ Q : Prop, Q → Game.value (fun _ : Unit => ¬ Q) ((idle kept).run ()) = 0 := fun Q hQ => by
    simp [Interaction.run, Game.against, hQ]
  exact ⟨hreg, kept_wipe q, hcount, key _ haccept, fun a => ⟨(hfeasible a).1.1, (hfeasible a).2⟩⟩

/-- The hardware description of the example's log on site. -/
abbrev site : HardwareDescription := HardwareDescription.ofLog [onsite]

/-- One input gate of one bit. -/
abbrev inputGate : Verity.Circuit where
  N := 1
  w _ := 1
  isInput _ := true
  reads _ := ∅
  reads_lt := by decide
  input_reads := by decide
  op _ _ := 0
  op_congr _ _ _ _ := rfl
  outputs := ∅

/-- The input on the example's host, at tick 0. -/
abbrev siteRun : Placed String where
  toCircuit := inputGate
  x _ := "node0"
  t _ := 0
  cell _ := 0
  cell_inj := fun a b _ => Subsingleton.elim a b

/-- The run: the input holds 0, and its leaf holds it at every tick. -/
abbrev siteActual : Actual.Run String where
  A := siteRun
  val := fun _ => 0
  faithful := fun _ h => Bool.noConfusion h
  held := fun y _ => univ.filter fun a => siteRun.x a = y
  holding := ⟨fun _ _ _ ha => ⟨(mem_filter.1 ha).2, Or.inl rfl⟩, fun a _ => mem_filter.2 ⟨mem_univ a, rfl⟩,
    fun g a ha => by simp at ha⟩

theorem site_links : 0 < site.links.length := by decide +kernel

/-- The run with its input registered, on the links of the example's log. -/
abbrev siteKept : Computation String (Fin site.links.length) :=
  ⟨siteActual, ⟨fun _ => 1, fun _ _ => ⟨0, site_links⟩⟩, {0}, fun _ _ => rfl, ∅⟩

/-- The hardware: the links of the example's log at one bit a tick, the host carrying one bit and each leaf doing
one unit of work a tick. -/
abbrev siteHw : Hardware String (Fin site.links.length) :=
  Hardware.ofLeaves (fun _ => 1) (fun p => if p = "node0" then 1 else 0) site.linkEnds (fun _ => 1)

/-- The frame: the developer's leaves of the example's log over one window of one tick. -/
abbrev siteFrame : Frame String := Frame.single site.developer 1 cuts

theorem site_node : "node0" ∈ site.developer := by decide +kernel

theorem siteRun_width (S : Finset (Fin siteRun.N)) : siteRun.width S ≤ 1 :=
  (sum_le_sum_of_subset (subset_univ S)).trans (by decide)

theorem siteHw_memory (X : Finset String) : siteHw.M X = if "node0" ∈ X then 1 else 0 := by
  simp [Hardware.ofLeaves]

/-- The run is within the latencies, the memory and the links of `siteHw`, its gate holding one bit. -/
theorem siteKept_feasible :
    siteKept ∈ Causal siteHw ∩ Boolean ∩ HeldWithin siteHw ∩ DeliveredWithin siteHw := by
  refine ⟨⟨⟨fun g a ha => by simp at ha, ⟨fun _ => rfl, fun g h => Bool.noConfusion h⟩⟩,
    fun X _ t => ?_⟩, fun g a ha => by simp at ha, fun e y a b => ?_⟩
  · rw [siteHw_memory]
    by_cases hX : "node0" ∈ X
    · simp only [hX, ↓reduceIte]
      exact siteRun_width _
    · have h0 : siteActual.state X t = ∅ := by
        refine filter_eq_empty_iff.2 fun a _ h => ?_
        rcases h with ⟨y, hy, ha⟩ | ⟨-, hx⟩
        · have hy' : "node0" = y := (mem_filter.1 ha).2
          exact hX (hy' ▸ hy)
        · exact hX hx
      simp [Actual.Run.mem, h0, Circuit.width]
  · have he : siteRun.readOn (fun _ _ => (⟨0, site_links⟩ : Fin site.links.length)) e y (Set.Ico a b) = ∅ := by
      ext g
      simp [Placed.readOn]
    change siteRun.width (siteRun.readOn _ e y (Set.Ico a b)) ≤ _
    rw [he]
    simp [Circuit.width]

/-- The developer's leaves hold the registered input at the cut that opens the window. -/
theorem siteKept_held (j : Fin siteFrame.cuts.J) : siteKept ∈ RegisteredHeldAtLeast siteFrame 0 j 1 := by
  have hs : (0 : Fin siteRun.N) ∈ siteActual.state site.developer (siteFrame.cuts.τ j.castSucc) := by
    simp only [Actual.Run.state, mem_filter, mem_univ, true_and]
    exact Or.inl ⟨"node0", site_node, rfl⟩
  exact (by decide : 1 ≤ siteRun.w 0).trans
    (single_le_sum (f := fun a => siteRun.w a) (fun _ _ => Nat.zero_le _)
      (mem_inter.2 ⟨hs, mem_singleton_self _⟩))

/-- The attester's links deliver nothing to the developer's leaves, which compute nothing. -/
theorem siteKept_observed (j : Fin siteFrame.cuts.J) :
    siteKept.observed siteFrame 0 j siteHw site.auditors = 0 := by
  unfold Computation.observed
  refine sum_eq_zero fun t _ => ?_
  have hr : siteRun.region site.developer (Set.Ico t (t + 1)) = ∅ := by
    ext g
    simp [Placed.region, Circuit.computed]
  rw [hr]
  simp [Circuit.width]

/-- The developer's leaves carry nothing outside the registered input across the cut. -/
theorem siteKept_carried (j : Fin siteFrame.cuts.J) : siteKept ∈ CarriedAtMost siteFrame 0 j 0 := by
  simp [CarriedAtMost, Computation.carries, Placed.stateIn, Circuit.width]

/-- **`OnsiteLogSecure`'s honest lemma**: its premises hold together at a run the verifier accepts and whose
circuit is feasible. At the example's log on site and `idle siteKept` on the hardware `siteHw`, whose links are the
log's, over the one window of `siteFrame`: the developer's leaves are a location; the registered input held is
audited at the window's cut, tick 0, by the premise there; the network attester's record is what its links
delivered; the verifier accepts the program, the log passing the check on site with every boundary link mediated,
the developer's memory less the bit held at most `0` and the count at most `0`; and the program's circuit is within
the latencies, the memory and the links, every gate holding one bit. -/
theorem OnsiteLogSecure_honest :
    siteHw.ends = site.linkEnds ∧ site.developer ∈ siteHw.units ∧
      (∀ j, RegisteredHeldAudited (idle siteKept) siteFrame 0 j (fun _ => True) (fun _ => 1) 0) ∧
      (∃ A : NetworkAttester (idle siteKept) siteFrame siteHw site.auditors,
        ∀ a i j, A.record a i j = siteKept.observed siteFrame i j siteHw site.auditors) ∧
      Game.value (fun _ : Unit => ¬ ((Registration.Valid digests auditor .onsite [onsite] ∧ site.Mediated) ∧
        ∀ j : Fin siteFrame.cuts.J, (True ∧ siteHw.M site.developer - 1 ≤ 0) ∧ True ∧
          siteKept.observed siteFrame 0 j siteHw site.auditors ≤ 0)) ((idle siteKept).run ()) = 0 ∧
      ∀ a, (idle siteKept).circuit () a ∈
        Causal siteHw ∩ Boolean ∩ HeldWithin siteHw ∩ DeliveredWithin siteHw := by
  have haccept : (Registration.Valid digests auditor .onsite [onsite] ∧ site.Mediated) ∧
      ∀ j : Fin siteFrame.cuts.J, (True ∧ siteHw.M site.developer - 1 ≤ 0) ∧ True ∧
        siteKept.observed siteFrame 0 j siteHw site.auditors ≤ 0 :=
    ⟨⟨HardwareCovered_honest.1, HardwareCovered_honest.2.1⟩, fun j =>
      ⟨⟨trivial, by simp [siteHw_memory, site_node]⟩, trivial, (siteKept_observed j).le⟩⟩
  have key : ∀ Q : Prop, Q → Game.value (fun _ : Unit => ¬ Q) ((idle siteKept).run ()) = 0 := fun Q hQ => by
    simp [Interaction.run, Game.against, hQ]
  exact ⟨rfl, Set.mem_univ _,
    Fin.forall_fin_one.2 ⟨fun h => absurd h (lt_irrefl 0), fun _ => enforces_idle siteKept _ (siteKept_held 0)⟩,
    ⟨NetworkAttester.ofEq _ _ _ _ (fun _ i j => siteKept.observed siteFrame i j siteHw site.auditors)
      fun _ _ _ _ => rfl, fun _ _ _ => rfl⟩, key _ haccept, fun _ => siteKept_feasible⟩

/-- **`OnsiteWipeLogSecure`'s honest lemma**: its premises hold together at a run the verifier accepts and whose
circuit is feasible. At the example's log on site and `idle siteKept` on the hardware `siteHw`, whose links are the
log's, over the one window of `siteFrame`, and at any number `q` of bits of prior content: the wipe of one label of
one bit against the honest server is at the machines at the window's cut, at nothing carried outside the registered
inputs; the network attester's record is what its links delivered; the verifier accepts the program, the log
passing the check on site with every boundary link mediated and the count at most `0`; and the program's circuit is
within the latencies and the links, every gate holding one bit. -/
theorem OnsiteWipeLogSecure_honest (q : ℕ) :
    siteHw.ends = site.linkEnds ∧
      (∀ j, WipeAtMachine (idle siteKept) siteFrame 0 j (fun _ => True) 0 (q := q) (M := 1) (Eg := 0) (k := 1)
        keptLabels (StreamedWipe.prfAdvantage keptLabels
          (StreamedWipe.wipeDistinguisher (PousStreamedWipe.honest 1 1 1 q)))) ∧
      (∃ A : NetworkAttester (idle siteKept) siteFrame siteHw site.auditors,
        ∀ a i j, A.record a i j = siteKept.observed siteFrame i j siteHw site.auditors) ∧
      Game.value (fun _ : Unit => ¬ ((Registration.Valid digests auditor .onsite [onsite] ∧ site.Mediated) ∧
        ∀ j : Fin siteFrame.cuts.J, True ∧ True ∧
          siteKept.observed siteFrame 0 j siteHw site.auditors ≤ 0)) ((idle siteKept).run ()) = 0 ∧
      ∀ a, (idle siteKept).circuit () a ∈ Causal siteHw ∩ Boolean ∩ DeliveredWithin siteHw := by
  have haccept : (Registration.Valid digests auditor .onsite [onsite] ∧ site.Mediated) ∧
      ∀ j : Fin siteFrame.cuts.J, True ∧ True ∧ siteKept.observed siteFrame 0 j siteHw site.auditors ≤ 0 :=
    ⟨⟨HardwareCovered_honest.1, HardwareCovered_honest.2.1⟩, fun j =>
      ⟨trivial, trivial, (siteKept_observed j).le⟩⟩
  have key : ∀ Q : Prop, Q → Game.value (fun _ : Unit => ¬ Q) ((idle siteKept).run ()) = 0 := fun Q hQ => by
    simp [Interaction.run, Game.against, hQ]
  refine ⟨rfl, fun j P => ?_, OnsiteLogSecure_honest.2.2.2.1, key _ haccept,
    fun _ => ⟨siteKept_feasible.1.1, siteKept_feasible.2⟩⟩
  refine ⟨Unit, inferInstance, inferInstance, fun _ => PousStreamedWipe.honest 1 1 1 q, fun _ _ => (),
    fun Ev => ?_, fun ξ => ⟨(le_rfl : StreamedWipe.prfAdvantage keptLabels _ ≤ _), fun x =>
      ⟨fun _ => PousStreamedWipe.honest_accepts _ _ _,
      fun h => absurd (siteKept_carried j) h⟩⟩⟩
  rw [avg_const]
  refine Eq.trans ?_ (prob_flip _ _).symm
  simp [Interaction.run, Game.against, Game.value, prCoin, avg_const]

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
        (∑ _ : Fin ToyRun.frame.n, ∑ _ : Fin ToyRun.frame.cuts.J, ENNReal.ofReal 0) := by
  refine ⟨by simp [macBound, alphaHE], fun h => ?_⟩
  have hbad := toyRun_feasible ∅
  have htrain : ToyRun.computation ∅ ∈ TrainingCircuit ToyRun.frame (0 + 0) 2 1 1 1 1 := toyRun_training _
  simp [Verity.Sound, Interaction.run, Game.against, hbad, htrain] at h

/-- **`OnsiteWipeSecure` at the verifier that accepts everything fails.** At the thresholds of nothing carried and
nothing delivered outside the registered inputs, where the bound at the frame's one window is at most one MAC, and
at the wipe of one label of no bits with one bit of prior content, whose bound is a half: the toy with no gate
declared is within the latencies and the links of `toyHardware`, every gate holding one bit, and is a training
circuit of more than one MAC, so accepting it is not sound at the statement's error. -/
theorem OnsiteWipeSecure_nontrivial :
    macBound (ToyRun.frame.n * ToyRun.frame.cuts.J) (0 + 0) 2 1 1 1 0 ≤ 1 ∧
      ¬ Sound ((idle (ToyRun.computation ∅)).run ()) (fun _ => True)
        (fun a => (idle (ToyRun.computation ∅)).circuit () a ∈
            Causal toyHardware ∩ Boolean ∩ DeliveredWithin toyHardware →
          (idle (ToyRun.computation ∅)).circuit () a ∉ TrainingCircuit ToyRun.frame (0 + 0) 2 1 1 1 1)
        (∑ _ : Fin ToyRun.frame.n, ∑ _ : Fin ToyRun.frame.cuts.J, (StreamedWipe.bound 1 1 0 1 0 0 0 + 0)) := by
  refine ⟨by simp [macBound, alphaHE], fun h => ?_⟩
  have hbad : ToyRun.computation ∅ ∈ Causal toyHardware ∩ Boolean ∩ DeliveredWithin toyHardware :=
    ⟨(toyRun_feasible ∅).1.1, (toyRun_feasible ∅).2⟩
  have htrain : ToyRun.computation ∅ ∈ TrainingCircuit ToyRun.frame (0 + 0) 2 1 1 1 1 := toyRun_training _
  simp [Verity.Sound, Interaction.run, Game.against, hbad, htrain, StreamedWipe.bound] at h

/-- The toy matmul's circuit on the example's host, every gate at tick 0 in a cell of its own. -/
abbrev siteToyRun : Placed String where
  toCircuit := Toy.C
  x _ := "node0"
  t _ := 0
  cell g := g.val
  cell_inj := fun _ _ h => Fin.ext (congrArg (fun p : String × ℕ × ℕ => p.2.1) h)

/-- The run: every gate holds 0, and the host holds its inputs at every tick. -/
abbrev siteToyActual : Actual.Run String where
  A := siteToyRun
  val := fun _ => 0
  faithful := fun _ _ => rfl
  held := fun y _ => univ.filter fun a => siteToyRun.isInput a = true ∧ siteToyRun.x a = y
  holding := ⟨fun _ _ _ ha => ⟨(mem_filter.1 ha).2.2, Or.inl (mem_filter.1 ha).2.1⟩,
    fun a ha => mem_filter.2 ⟨mem_univ a, ha, rfl⟩,
    fun g a _ hx s hs hsg => mem_filter.2 ⟨mem_univ a,
      hs.resolve_right (by have : s = 0 := Nat.le_zero.1 hsg; omega), hx⟩⟩

/-- The toy on the example's host with no gate declared and nothing registered, on the links of the example's
log. -/
abbrev siteToy : Computation String (Fin site.links.length) :=
  ⟨siteToyActual, ⟨fun _ => 1, fun _ _ => ⟨0, site_links⟩⟩, ∅, fun _ h => absurd h (notMem_empty _), ∅⟩

/-- The hardware: the links of the example's log at one bit a tick, each leaf carrying five bits. -/
abbrev siteToyHw : Hardware String (Fin site.links.length) :=
  Hardware.ofLeaves (fun _ => 1) (fun _ => 5) site.linkEnds (fun _ => 1)

theorem siteToyRun_width (S : Finset (Fin Toy.C.N)) : siteToyRun.width S ≤ 5 :=
  (sum_le_sum_of_subset (subset_univ S)).trans (by decide)

/-- The developer's leaves compute the toy's computed gates in the frame. -/
theorem siteToyRun_region :
    siteToyRun.region (univ.biUnion siteFrame.server) (Set.Iio siteFrame.t) = Toy.C.computed := by
  ext g
  rw [mem_region]
  simp [Circuit.computed, site_node]

/-- The developer's circuit in the frame is the toy. -/
theorem siteToy_circuit : siteToy.circuit siteFrame = Toy.d := by
  unfold Computation.circuit Placed.declaration
  refine ofCircuit_congr ?_ _ _
  show siteToyRun.cut (siteToyRun.region (univ.biUnion siteFrame.server) (Set.Iio siteFrame.t)) = Toy.C
  rw [siteToyRun_region]
  exact toyRun_cut

/-- The toy on the example's host is within the latencies, the memory and the links of `siteToyHw`, every gate
holding one bit. -/
theorem siteToy_feasible :
    siteToy ∈ Causal siteToyHw ∩ Boolean ∩ HeldWithin siteToyHw ∩ DeliveredWithin siteToyHw := by
  have hB : Toy.C.Boolean := ⟨fun _ => rfl, by decide⟩
  refine ⟨⟨⟨fun _ _ _ => le_rfl, hB⟩, fun X _ t => ?_⟩, fun _ _ _ hx => absurd rfl hx,
    fun e y a b => ?_⟩
  · rcases X.eq_empty_or_nonempty with rfl | hX
    · simp [Actual.Run.mem, Actual.Run.state, Circuit.width]
    · exact (siteToyRun_width _).trans
        (by simpa [Hardware.ofLeaves] using Nat.le_mul_of_pos_left 5 (card_pos.2 hX))
  · have he : siteToyRun.readOn (fun _ _ => (⟨0, site_links⟩ : Fin site.links.length)) e y (Set.Ico a b) = ∅ := by
      ext g
      simp [Placed.readOn]
    change siteToyRun.width (siteToyRun.readOn _ e y (Set.Ico a b)) ≤ _
    rw [he]
    simp [Circuit.width]

/-- **`OnsiteLogSecure` at an audit that accepts everything fails.** At the example's log on site, which passes the
check with every boundary link mediated, on the hardware `siteToyHw`, whose links are the log's and of which the
developer's leaves are a location, and at the thresholds of nothing carried and nothing delivered outside the
registered inputs, where the bound at the frame's one window is at most one MAC: the toy on the log's host with no
gate declared is within the latencies, the memory and the links, every gate holding one bit, and is a training
circuit of more than one MAC, so accepting it where the log passes is not sound at the statement's error. -/
theorem OnsiteLogSecure_nontrivial :
    siteToyHw.ends = site.linkEnds ∧ site.developer ∈ siteToyHw.units ∧
      macBound siteFrame.cuts.J (0 + 0) 2 1 1 1 0 ≤ 1 ∧
      ¬ Sound ((idle siteToy).run ())
        (fun _ => Registration.Valid digests auditor .onsite [onsite] ∧ site.Mediated)
        (fun a => (idle siteToy).circuit () a ∈
            Causal siteToyHw ∩ Boolean ∩ HeldWithin siteToyHw ∩ DeliveredWithin siteToyHw →
          (idle siteToy).circuit () a ∉ TrainingCircuit siteFrame (0 + 0) 2 1 1 1 1)
        (∑ _ : Fin siteFrame.cuts.J, ENNReal.ofReal 0) := by
  refine ⟨rfl, Set.mem_univ _, by simp [macBound, alphaHE], fun h => ?_⟩
  have hbad := siteToy_feasible
  have htrain : siteToy ∈ TrainingCircuit siteFrame (0 + 0) 2 1 1 1 1 := training_of_toy siteToy_circuit
  simp [Verity.Sound, Interaction.run, Game.against, hbad, htrain, HardwareCovered_honest.1,
    HardwareCovered_honest.2.1] at h

/-- **`OnsiteWipeLogSecure` at an audit that accepts everything fails.** At the example's log on site, on the
hardware `siteToyHw`, at the thresholds of nothing carried and nothing delivered outside the registered inputs,
where the bound at the frame's one window is at most one MAC, and at the wipe of one label of no bits with one bit
of prior content, whose bound is a half: the toy on the log's host with no gate declared is within the latencies
and the links, every gate holding one bit, and is a training circuit of more than one MAC, so accepting it where
the log passes is not sound at the statement's error. -/
theorem OnsiteWipeLogSecure_nontrivial :
    siteToyHw.ends = site.linkEnds ∧ macBound siteFrame.cuts.J (0 + 0) 2 1 1 1 0 ≤ 1 ∧
      ¬ Sound ((idle siteToy).run ())
        (fun _ => Registration.Valid digests auditor .onsite [onsite] ∧ site.Mediated)
        (fun a => (idle siteToy).circuit () a ∈ Causal siteToyHw ∩ Boolean ∩ DeliveredWithin siteToyHw →
          (idle siteToy).circuit () a ∉ TrainingCircuit siteFrame (0 + 0) 2 1 1 1 1)
        (∑ _ : Fin siteFrame.cuts.J, (StreamedWipe.bound 1 1 0 1 0 0 0 + 0)) := by
  refine ⟨rfl, by simp [macBound, alphaHE], fun h => ?_⟩
  have hbad : siteToy ∈ Causal siteToyHw ∩ Boolean ∩ DeliveredWithin siteToyHw :=
    ⟨siteToy_feasible.1.1, siteToy_feasible.2⟩
  have htrain : siteToy ∈ TrainingCircuit siteFrame (0 + 0) 2 1 1 1 1 := training_of_toy siteToy_circuit
  simp [Verity.Sound, Interaction.run, Game.against, hbad, htrain, StreamedWipe.bound,
    HardwareCovered_honest.1, HardwareCovered_honest.2.1] at h

/-! ## PoUB's audit of the machines at its game -/

section Feed

open Bandwidth.Completeness (honest honest_accepts)

/-- The circuit of `n` one-bit input gates on the leaf outside the server and one gate on the server's leaf that
reads them all, every gate at tick 0. -/
abbrev feedGates (n : ℕ) : Placed Bool where
  N := n + 1
  w := fun _ => 1
  isInput := fun g => decide (g ≠ Fin.last n)
  reads := fun g => if g = Fin.last n then univ.erase (Fin.last n) else ∅
  reads_lt := fun g a h => by
    split_ifs at h with hg
    · exact hg ▸ Fin.lt_last_iff_ne_last.2 (ne_of_mem_erase h)
    · exact absurd h (notMem_empty a)
  input_reads := fun _ h => if_neg (of_decide_eq_true h)
  op := fun _ _ => 0
  op_congr := fun _ _ _ _ => rfl
  outputs := ∅
  x := fun g => decide (g = Fin.last n)
  t := fun _ => 0
  cell := fun g => g.val
  cell_inj := fun _ _ e => Fin.ext (congrArg (fun p : Bool × ℕ × ℕ => p.2.1) e)

theorem feed_reads {n : ℕ} {g a : Fin (n + 1)} :
    a ∈ (feedGates n).reads g ↔ g = Fin.last n ∧ a ≠ Fin.last n := by
  change a ∈ (if g = Fin.last n then univ.erase (Fin.last n) else ∅) ↔ _
  split_ifs with hg
  · exact ⟨fun h => ⟨hg, ne_of_mem_erase h⟩, fun h => mem_erase.2 ⟨h.2, mem_univ a⟩⟩
  · exact ⟨fun h => absurd h (notMem_empty a), fun h => absurd h.1 hg⟩

/-- The run of that circuit, each leaf holding its inputs: each gate read is read at tick 0 from the other leaf. -/
abbrev feedRun (n : ℕ) : Actual.Run Bool where
  A := feedGates n
  val := fun _ => 0
  faithful := fun _ _ => rfl
  held := fun y _ => univ.filter fun a => (feedGates n).x a = y ∧ (feedGates n).isInput a = true
  holding := ⟨fun _ _ _ h => ⟨(mem_filter.1 h).2.1, Or.inl (mem_filter.1 h).2.2⟩,
    fun a h => mem_filter.2 ⟨mem_univ a, rfl, h⟩, fun g a ha hx => by
      obtain ⟨hg, ha'⟩ := feed_reads.1 ha
      simp [hg, ha'] at hx⟩

theorem feedRun_width (n : ℕ) (S : Finset (Fin (feedRun n).A.N)) : (feedRun n).A.width S = S.card := by
  change ∑ _g ∈ S, 1 = S.card
  simp

theorem feed_card (n : ℕ) : (univ.erase (Fin.last n)).card = n := by
  simp

/-- What a link carries to a leaf is among the gates on the leaf outside the server. -/
theorem feed_readOn_subset (n : ℕ) (e : Unit) (y : Bool) (I : Set ℕ) :
    (feedRun n).A.readOn (fun _ _ => ()) e y I ⊆ univ.erase (Fin.last n) := by
  intro a ha
  simp only [Placed.readOn, mem_filter, mem_univ, true_and] at ha
  obtain ⟨g, hg, _⟩ := ha
  exact mem_erase.2 ⟨(feed_reads.1 hg).2, mem_univ a⟩

/-- Over tick 0 the server's link carries every gate on the leaf outside to the server's leaf. -/
theorem feed_readOn (n : ℕ) :
    (feedRun n).A.readOn (fun _ _ => ()) () true (Set.Ico 0 (0 + 1)) = univ.erase (Fin.last n) := by
  refine Subset.antisymm (feed_readOn_subset n _ _ _) fun a ha => ?_
  have ha' := ne_of_mem_erase ha
  simp only [Placed.readOn, mem_filter, mem_univ, true_and]
  refine ⟨Fin.last n, feed_reads.2 ⟨rfl, ha'⟩, ?_⟩
  simp [ha']

/-- The gates the server reads from outside it over tick 0 are those on the leaf outside. -/
theorem feed_into (n : ℕ) :
    ((feedRun n).A.into ((feedRun n).A.region {true} (Set.Ico 0 (0 + 1)))).filter
      (fun g => (feedRun n).A.x g ∉ ({true} : Finset Bool)) = univ.erase (Fin.last n) := by
  have hr : (feedRun n).A.region {true} (Set.Ico 0 (0 + 1)) = {Fin.last n} := by
    ext g
    simp only [Placed.region, Circuit.computed, mem_filter, mem_univ, true_and, mem_singleton]
    simp
  rw [hr]
  ext a
  simp only [Circuit.into, mem_filter, mem_univ, true_and, mem_singleton, mem_erase, and_true]
  constructor
  · rintro ⟨⟨ha, _⟩, _⟩
    exact ha
  · intro ha
    exact ⟨⟨ha, Fin.last n, rfl, feed_reads.2 ⟨rfl, ha⟩⟩, by simp [ha]⟩

/-- The run as a computation: the inputs registered, every gate the declared circuit's and using one unit. -/
abbrev feedComputation (n : ℕ) : Computation Bool Unit :=
  ⟨feedRun n, ⟨fun _ => 1, fun _ _ => ()⟩, univ.erase (Fin.last n),
    fun _ h => decide_eq_true (ne_of_mem_erase h), univ⟩

/-- The run is within the links of `hw 1 m n`: its wires, each from a registered input on the leaf outside to the
server's gate, are on the server's link, which carries `n` bits a tick. -/
theorem feed_links (m n : ℕ) : feedComputation n ∈ DeliveredWithin (hw 1 m n) := by
  refine ⟨fun g a ha _ => Or.inl ?_, fun e y a b => ?_⟩
  · obtain ⟨hg, ha'⟩ := feed_reads.1 ha
    simp [hg, ha', Hardware.ofLeaves]
  · by_cases h0 : (0 : ℕ) ∈ Set.Ico a b
    · have hb : 1 ≤ b - a := by
        have h1 := h0.1
        have h2 := h0.2
        omega
      exact ((feedRun_width n _).trans_le
        ((card_le_card (feed_readOn_subset n e y _)).trans_eq (feed_card n))).trans
        (by simpa [Hardware.ofLeaves] using Nat.le_mul_of_pos_right n hb)
    · have he : (feedRun n).A.readOn (fun _ _ => ()) e y (Set.Ico a b) = ∅ := by
        ext g
        simp only [Placed.readOn, mem_filter, mem_univ, true_and, notMem_empty, iff_false]
        rintro ⟨x, _, _, _, ht⟩
        exact h0 ht
      rw [he]
      simp [Circuit.width]

/-- The run of the bandwidth audit's coins at a store of `N` blocks of `b` bits, its circuit the `N·b` registered
inputs the server reads at every coin. -/
abbrev feedPlay (N b h s : ℕ) [Nonempty (BandwidthCoins N b h s)] :
    Interaction (BandwidthCoins N b h s) (Computation Bool Unit) :=
  .coins _ fun _ => feedComputation (N * b)

/-- Over the frame's window the links deliver the `n` registered inputs to the server. -/
theorem feed_delivered (n : ℕ) (i : Fin frame.n) (j : Fin frame.cuts.J) :
    feedComputation n ∈ RegisteredDeliveredAtLeast frame i j n := by
  have hj : j = (0 : Fin 1) := Subsingleton.elim _ _
  subst hj
  change n ≤ ∑ t ∈ Finset.Ico 0 (0 + 1), (feedRun n).A.width
    ((((feedRun n).A.into ((feedRun n).A.region {true} (Set.Ico t (t + 1)))).filter
      fun g => (feedRun n).A.x g ∉ ({true} : Finset Bool)) ∩ univ.erase (Fin.last n))
  rw [Nat.Ico_succ_singleton, sum_singleton, feed_into, feedRun_width, inter_self, feed_card]

/-- PoUB is at the machines at the frame's window at a run of the game's coins whose circuit is `M` at every coin:
the run is the game against its honest device, with no on-chip state, side source or regeneration and `N` oracle
queries, where the links deliver to the server the device's ingress, the store's `N·b` bits, of `M`'s registered
inputs. -/
theorem poub_tie (N b h s : ℕ) [Nonempty (BandwidthCoins N b h s)] (M : Computation Bool Unit) (i : Fin frame.n)
    (j : Fin frame.cuts.J) (hM : M ∈ RegisteredDeliveredAtLeast frame i j (N * b)) :
    PoubAudited (.coins (BandwidthCoins N b h s) fun _ => M) frame i j N b h 0 0 0 N s
      (fun x => Bandwidth.Accepts (honest N b h) x.1 x.2.1 x.2.2) := by
  intro P
  refine ⟨Unit, inferInstance, inferInstance, fun _ => honest N b h, fun _ x => x, fun Ev => ?_,
    fun _ => ⟨Set.mem_univ _, fun x => ⟨id, ?_⟩⟩⟩
  · rw [avg_const]
    exact (value_flip Ev).trans (prob_flip Ev _).symm
  · change _ ∈ RegisteredDeliveredAtLeast frame i j ((honest N b h).ingress x.1 x.2.1)
    rw [(honest_accepts (s := s) x.1 x.2.1 x.2.2).2]
    exact hM

/-- PoUB is at the machines at the store's run. -/
theorem feed_tie (N b h s : ℕ) [Nonempty (BandwidthCoins N b h s)] (i : Fin frame.n) (j : Fin frame.cuts.J) :
    PoubAudited (feedPlay N b h s) frame i j N b h 0 0 0 N s
      (fun x => Bandwidth.Accepts (honest N b h) x.1 x.2.1 x.2.2) :=
  poub_tie N b h s _ i j (feed_delivered (N * b) i j)

/-- **`PoubDeliveredRun`'s honest lemma**: its premise holds at a run the verifier accepts and whose circuit is
in the set it enforces. At the store of `N` blocks of `b` bits, registered inputs on the leaf outside the server,
read by the server over the frame's window: the run of the game's coins is PoUB at the machines against the game's
honest device; the game accepts at every coin; where `k ≤ N` the links deliver at least `k b − λ` bits of the
registered inputs to the server; and the circuit is within the links of the hardware `hw 1 1 (N·b)`. -/
theorem PoubDeliveredRun_honest (N b h s k lam : ℕ) [Nonempty (BandwidthCoins N b h s)] (hk : k ≤ N)
    (i : Fin frame.n) (j : Fin frame.cuts.J) :
    PoubAudited (feedPlay N b h s) frame i j N b h 0 0 0 N s
        (fun x => Bandwidth.Accepts (honest N b h) x.1 x.2.1 x.2.2) ∧
      (∀ x : BandwidthCoins N b h s, Bandwidth.Accepts (honest N b h) x.1 x.2.1 x.2.2) ∧
      feedComputation (N * b) ∈ RegisteredDeliveredAtLeast frame i j (k * b - 0 - 0 - 0 * b - lam) ∧
      feedComputation (N * b) ∈ DeliveredWithin (hw 1 1 (N * b)) := by
  refine ⟨feed_tie N b h s i j, fun x => (honest_accepts x.1 x.2.1 x.2.2).1, ?_, feed_links 1 (N * b)⟩
  have h1 : k * b - 0 - 0 - 0 * b - lam ≤ N * b := by
    have := Nat.mul_le_mul_right b hk
    omega
  exact le_trans h1 (feed_delivered (N * b) i j)

end Feed

/-! ## PoUS and PoUB together -/

section Both

/-- The circuit of two one-bit inputs and one gate that reads both. -/
abbrev bothCircuit : Circuit where
  N := 3
  w _ := 1
  isInput g := decide (g.val < 2)
  reads g := if g.val = 2 then {0, 1} else ∅
  reads_lt := by decide +kernel
  input_reads := by decide +kernel
  op _ _ := 0
  op_congr _ _ _ _ := rfl
  outputs := {2}

/-- Its gates at tick 0: input `0` and the gate on the server (`true`), input `1` on the leaf outside. -/
abbrev bothPlaced : Placed Bool where
  toCircuit := bothCircuit
  x g := decide (g.val ≠ 1)
  t _ := 0
  cell g := g.val
  cell_inj := by decide +kernel

/-- The run: every gate holds 0, and each leaf holds its input at every tick. -/
abbrev bothRun : Actual.Run Bool where
  A := bothPlaced
  val := fun _ => 0
  faithful := fun _ _ => rfl
  held := fun y _ => univ.filter fun a => bothPlaced.isInput a = true ∧ bothPlaced.x a = y
  holding := ⟨fun _ _ _ ha => ⟨(mem_filter.1 ha).2.2, Or.inl (mem_filter.1 ha).2.1⟩,
    fun a ha => mem_filter.2 ⟨mem_univ a, ha, rfl⟩,
    fun g a _ hx s hs hsg => mem_filter.2 ⟨mem_univ a,
      hs.resolve_right (by have : s = 0 := Nat.le_zero.1 hsg; omega), hx⟩⟩

/-- The run as a computation: both inputs registered, every gate the declared circuit's and using one unit. The
server holds one registered input and reads the other over its link. -/
abbrev both : Computation Bool Unit := ⟨bothRun, ⟨fun _ => 1, fun _ _ => ()⟩, {0, 1}, by decide, univ⟩

theorem both_region (X : Finset Bool) {I : Set ℕ} (h : 0 ∈ I) :
    bothPlaced.region X I = univ.filter fun g : Fin 3 => 2 ≤ g.val ∧ bothPlaced.x g ∈ X := by
  ext g
  simp only [mem_region bothPlaced, h, and_true, mem_filter, mem_univ, true_and]
  exact and_congr_left fun _ => by simp; omega

/-- A set of leaves holds, with what is in flight between them, at most one bit a leaf. -/
theorem both_mem (X : Finset Bool) (t : ℕ) : bothRun.mem X t ≤ ∑ _p ∈ X, 1 := by
  have key : ∀ X : Finset Bool,
      bothPlaced.width (univ.filter fun a => bothPlaced.isInput a = true ∧ bothPlaced.x a ∈ X) ≤ ∑ _p ∈ X, 1 := by
    decide
  refine (width_mono bothPlaced fun a ha => ?_).trans (key X)
  simp only [Actual.Run.state, mem_filter, mem_univ, true_and] at ha
  refine mem_filter.2 ⟨mem_univ a, ?_⟩
  rcases ha with ⟨y, hy, ha⟩ | ⟨ha, hx⟩
  · obtain ⟨hi, hxa⟩ := ha
    subst hxa
    exact ⟨hi, hy⟩
  · obtain ⟨hna, g, hg, -⟩ := (mem_into bothPlaced).1 ha
    have ht : (0 : ℕ) ∈ Set.Ici t := ((mem_region bothPlaced).1 hg).2.2
    refine ⟨?_, hx⟩
    by_contra hi
    exact hna ((mem_region bothPlaced).2 ⟨by simpa using hi, hx, ht⟩)

/-- The run is within the links of `hw 1 1 1`: its one wire between the leaves, from the registered input outside
to the server's gate, is on the server's link, which carries one bit a tick. -/
theorem both_links : both ∈ DeliveredWithin (hw 1 1 1) := by
  refine ⟨fun g a ha hne => ?_, fun e y a b => ?_⟩
  · have key : ∀ g a : Fin 3, a ∈ bothPlaced.reads g → bothPlaced.x a ≠ bothPlaced.x g →
        (false, true) = (bothPlaced.x a, bothPlaced.x g) ∨ (false, true) = (bothPlaced.x g, bothPlaced.x a) := by
      decide
    exact key g a ha hne
  · change bothPlaced.width (bothPlaced.readOn (fun _ _ => ()) e y (Set.Ico a b)) ≤ 1 * (b - a)
    by_cases h : (0 : ℕ) ∈ Set.Ico a b
    · have key : ∀ g k : Fin 3, g ∈ bothPlaced.reads k → bothPlaced.x g ≠ bothPlaced.x k →
          g ∈ ({1} : Finset (Fin 3)) := by
        decide
      have hsub : bothPlaced.readOn (fun _ _ => ()) e y (Set.Ico a b) ⊆ {1} := by
        intro g hg
        simp only [Placed.readOn, mem_filter, mem_univ, true_and] at hg
        obtain ⟨k, hk, hx, -⟩ := hg
        exact key g k hk hx
      have hab : 1 ≤ b - a := by
        have := h.1
        have := h.2
        omega
      exact (width_mono bothPlaced hsub).trans
        ((show bothPlaced.width {1} ≤ 1 by decide).trans (Nat.mul_pos Nat.one_pos hab))
    · have he : bothPlaced.readOn (fun _ _ => ()) e y (Set.Ico a b) = ∅ := by
        ext g
        simp [Placed.readOn, h]
      rw [he]
      simp [Circuit.width]

/-- The run's circuit is within the latencies, the memory and the links of the hardware `hw 1 1 1`, every gate
holding one bit. -/
theorem both_feasible :
    both ∈ Causal (hw 1 1 1) ∩ Boolean ∩ HeldWithin (hw 1 1 1) ∩ DeliveredWithin (hw 1 1 1) :=
  ⟨⟨⟨fun _ _ _ => le_rfl, ⟨fun _ => rfl, by decide⟩⟩, fun X _ t => both_mem X t⟩, both_links⟩

/-- At the cut that opens the frame's window the server holds one registered input. -/
theorem both_held (i : Fin frame.n) (j : Fin frame.cuts.J) : both ∈ RegisteredHeldAtLeast frame i j 1 := by
  have hj : j = (0 : Fin 1) := Subsingleton.elim _ _
  subst hj
  change 1 ≤ bothPlaced.width (bothRun.state {true} 0 ∩ {0, 1})
  have h0 : (0 : Fin 3) ∈ bothRun.state {true} 0 ∩ {0, 1} := by
    refine mem_inter.2 ⟨?_, by decide⟩
    simp only [Actual.Run.state, mem_filter, mem_univ, true_and]
    exact Or.inl ⟨true, mem_singleton_self _, by decide, by decide⟩
  exact (by decide : 1 ≤ bothPlaced.w 0).trans
    (single_le_sum (f := fun a => bothPlaced.w a) (fun _ _ => Nat.zero_le _) h0)

/-- Over the frame's window the server's link delivers one registered input to it. -/
theorem both_delivered (i : Fin frame.n) (j : Fin frame.cuts.J) :
    both ∈ RegisteredDeliveredAtLeast frame i j 1 := by
  have hj : j = (0 : Fin 1) := Subsingleton.elim _ _
  subst hj
  change 1 ≤ ∑ t ∈ Finset.Ico 0 1, bothPlaced.width
    (((bothPlaced.into (bothPlaced.region {true} (Set.Ico t (t + 1)))).filter
      fun g => bothPlaced.x g ∉ ({true} : Finset Bool)) ∩ {0, 1})
  rw [show Finset.Ico 0 1 = {0} from rfl, sum_singleton,
    both_region _ (show (0 : ℕ) ∈ Set.Ico 0 (0 + 1) from ⟨le_rfl, Nat.one_pos⟩)]
  decide

/-- The server's one link carries `β` bits a tick. -/
theorem server_linkCapacity (c m β : ℕ) (i : Fin frame.n) :
    linkCapacity (hw c m β).ends (hw c m β).β (frame.server i) = β := by
  have hb : boundary (fun _ : Unit => (false, true)) ({true} : Finset Bool) = {()} := by
    ext e
    simp [boundary]
  change ∑ e ∈ boundary (fun _ : Unit => (false, true)) ({true} : Finset Bool), β = β
  rw [hb, sum_singleton]

/-- What the server's link carries in the frame's window less the one bit delivered is nothing. -/
theorem both_link (i : Fin frame.n) (j : Fin frame.cuts.J) :
    linkCapacity (hw 1 1 1).ends (hw 1 1 1).β (frame.server i) * frame.len j - 1 ≤ 0 := by
  have hj : j = (0 : Fin 1) := Subsingleton.elim _ _
  subst hj
  rw [server_linkCapacity]
  simp [Frame.len]

/-- The subprotocol that accepts every output and whose set is the computations whose server holds one bit of the
registered inputs at the cut that opens each window. -/
abbrev bothSpace : Layer Unit (Computation Bool Unit) :=
  ⟨fun _ => True, fun _ => {M | ∀ i j, M ∈ RegisteredHeldAtLeast frame i j 1}, 0⟩

/-- The subprotocol that accepts every output and whose set is the computations to whose server the links deliver one
bit of the registered inputs in each window. -/
abbrev bothBandwidth : Layer Unit (Computation Bool Unit) :=
  ⟨fun _ => True, fun _ => {M | ∀ i j, M ∈ RegisteredDeliveredAtLeast frame i j 1}, 0⟩

/-- **The limits' leftovers hold together** at a run whose circuit is feasible. At `idle both` on the hardware
`hw 1 1 1` over the frame's window, with the feasible computations within the latencies, the memory and the links,
every gate holding one bit: the protocol is sound for the stack of `bothSpace` and `bothBandwidth`; a feasible
computation in the stack's set carries at most the server's memory less the bit held and is delivered at most what
its link carries in the window less the bit delivered; the two are nothing, so thresholds of `0` and `0` hold; and
`both` is feasible. -/
theorem accounted_honest :
    Causal (hw 1 1 1) ∩ Boolean ∩ HeldWithin (hw 1 1 1) ∩ DeliveredWithin (hw 1 1 1) ⊆
        Causal (hw 1 1 1) ∩ Boolean ∧
      (Layer.all [bothSpace, bothBandwidth]).Enforces (idle both) ∧
      (∀ i j a, Causal (hw 1 1 1) ∩ Boolean ∩ HeldWithin (hw 1 1 1) ∩ DeliveredWithin (hw 1 1 1) ∩
        (Layer.all [bothSpace, bothBandwidth]).enforced a ⊆
          CarriedAtMost frame i j ((hw 1 1 1).M (frame.server i) - 1)) ∧
      (∀ i j a, Causal (hw 1 1 1) ∩ Boolean ∩ HeldWithin (hw 1 1 1) ∩ DeliveredWithin (hw 1 1 1) ∩
        (Layer.all [bothSpace, bothBandwidth]).enforced a ⊆
          (frame.delivered i j).OutsideAtMost Computation.registered
            (linkCapacity (hw 1 1 1).ends (hw 1 1 1).β (frame.server i) * frame.len j - 1)) ∧
      (∀ i j, (hw 1 1 1).M (frame.server i) - 1 ≤ 0 ∧
        linkCapacity (hw 1 1 1).ends (hw 1 1 1).β (frame.server i) * frame.len j - 1 ≤ 0) ∧
      both ∈ Causal (hw 1 1 1) ∩ Boolean ∩ HeldWithin (hw 1 1 1) ∩ DeliveredWithin (hw 1 1 1) :=
  ⟨fun _ hM => hM.1.1,
    enforces_idle both _ fun p hp => by
      rcases List.mem_cons.1 hp with rfl | hp
      · exact fun i j => both_held i j
      · rw [List.mem_singleton.1 hp]
        exact fun i j => both_delivered i j,
    fun i j _ M hM => MemoryAccounted frame (hw 1 1 1) i j 1 (fun _ => Set.mem_univ _) M hM.1.1.2
      (hM.2 bothSpace List.mem_cons_self i j),
    fun i j _ M hM => LinksAccounted frame (hw 1 1 1) i j 1 M hM.1.2
      (hM.2 bothBandwidth (List.mem_cons_of_mem _ List.mem_cons_self) i j),
    fun i j => ⟨by simp [Hardware.ofLeaves], both_link i j⟩, both_feasible⟩

end Both

/-! ## PoUS's audit of the machines at its deployed check -/

section Store

open Pous Pous.EndToEnd PousVerifier PousVerifier.Properties Pous.Period Pous.Period.SecurityProofs
  ResourceAccounting.Records Pous.EndToEnd.SecurityProofs.Honest
open PousVerifier.Properties.SecurityProofs.Accepts (storeStrings keyPrefix)

set_option exponentiation.threshold 20000

/-- A store of `n` bits on the server's leaf: each bit a registered input gate, held at every tick. -/
abbrev storeRun (n : ℕ) : Actual.Run Bool := Toy.run (fun _ : Fin n => true) (0 : BitVec 1)

/-- A device of no on-chip state and `n` bits of memory, `n` ops of each class and `n` bits read a tick, with no
side channel. -/
abbrev storeDevice (n : ℕ) : Device Empty := ⟨0, n, fun _ => n, n, Empty.elim⟩

/-- The schedule the store induces on the device whose memory is the server's leaf, every gate charged to the one
account and none an op. -/
noncomputable abbrev storeSchedule (n : ℕ) : Schedule Empty Unit :=
  (storeRun n).schedule ∅ {true} (fun _ => none) (fun _ => ()) (fun _ _ => ()) ((), true) Empty.elim

theorem storeRun_width (n : ℕ) (S : Finset (Fin (storeRun n).A.N)) : (storeRun n).A.width S = S.card := by
  change ∑ _g ∈ S, 1 = S.card
  simp

theorem storeRun_card (n : ℕ) (S : Finset (Fin (storeRun n).A.N)) : S.card ≤ n :=
  (card_le_univ S).trans_eq (Fintype.card_fin n)

/-- The server's leaf holds every gate at every tick. -/
theorem storeRun_state (n t : ℕ) : (storeRun n).state {true} t = univ := by
  refine eq_univ_of_forall fun a => ?_
  simp only [Actual.Run.state, mem_filter, mem_univ, true_and]
  refine Or.inl ⟨true, mem_singleton_self _, ?_⟩
  simp only [storeRun, Toy.run]
  exact mem_filter.2 ⟨mem_univ a, rfl⟩

/-- The store computes nothing: no gate of it is in a region. -/
theorem storeRun_region (n : ℕ) (X : Finset Bool) (I : Set ℕ) : (storeRun n).A.region X I = ∅ := by
  have hc : (storeRun n).A.computed = ∅ := filter_eq_empty_iff.2 fun _ _ h => Bool.noConfusion h
  simp [Placed.region, hc]

/-- A location holds at most `n` bits a leaf of the store. -/
theorem storeRun_mem (n : ℕ) (X : Finset Bool) (t : ℕ) : (storeRun n).mem X t ≤ ∑ _p ∈ X, n := by
  by_cases h : true ∈ X
  · exact ((storeRun_width n _).trans_le (storeRun_card n _)).trans
      (single_le_sum (f := fun _ => n) (fun _ _ => Nat.zero_le _) h)
  · have hs : (storeRun n).state X t = ∅ := by
      ext a
      simp only [Actual.Run.state, mem_filter, mem_univ, true_and, notMem_empty, iff_false]
      rintro (⟨y, hy, ha⟩ | ⟨_, hx⟩)
      · simp only [storeRun, Toy.run] at ha
        have hy' : true = y := (mem_filter.1 ha).2
        subst hy'
        exact h hy
      · exact h hx
    simp [Actual.Run.mem, hs, Circuit.width]

/-- The account holds the store's `n` bits of device memory at every tick. -/
theorem storeSchedule_mem (n t : ℕ) : ((storeSchedule n) t).mem () = n := by
  simp only [Actual.Run.schedule, storeRun_state, storeRun_width]
  simp
  rfl

theorem storeSchedule_fits (n : ℕ) : (storeSchedule n).Fits (storeDevice n) := by
  intro t
  refine ⟨fun o => ?_, ?_, fun i => i.elim, ?_, ?_⟩
  · simp [Actual.Run.schedule]
  · simpa [Actual.Run.schedule, storeRun_width] using storeRun_card n _
  · simp [Actual.Run.schedule, Actual.Run.state, Circuit.width]
  · simpa [Actual.Run.schedule, storeRun_width] using storeRun_card n _

/-- The joint audit of the store of `C`'s `FULL` bits: each audit's window is tick `c`, and the capacity audit's
verdict is the verifier's whole decision on the certified session (`certifiedAudit`) outside a break. -/
noncomputable abbrev storeJoint (c : ℕ) :
    Run (storeDevice FULL) Unit Unit Unit ((ringRO (2 ^ 19) 16448 (2 ^ 16448 - 21065)).Ω × HmCoins × Streams) where
  acct _ := ()
  win _ := ⟨c, 1⟩
  schedule _ := storeSchedule FULL
  fits _ := storeSchedule_fits FULL
  accepts _ ω := certifiedAudit.Accepts ω ∧ ¬ certifiedAudit.Break ω

/-- The store as an audited run at tick `c`, the device's memory the server's leaf and every gate a registered
input. -/
noncomputable abbrev storeAudited (c : ℕ) :
    Audited Bool Unit (storeDevice FULL) Unit Unit Unit
      ((ringRO (2 ^ 19) 16448 (2 ^ 16448 - 21065)).Ω × HmCoins × Streams) where
  audit := storeJoint c
  run _ := storeRun FULL
  usage _ := ⟨fun _ => 1, fun _ _ => ()⟩
  registered _ := univ
  registered_input _ := fun _ _ => rfl
  acct _ _ := ()
  cls _ _ := none
  chip := ∅
  mem := {true}
  hbm := ((), true)
  side := Empty.elim
  induced _ := rfl

/-- At the store's capacity audit the lookup strategy is under the device model and the instantiation, at the
deployed budget (`periodHeld_honest`). -/
theorem storeJoint_model (c : ℕ) :
    DeviceModel (storeJoint c) certifiedAudit (lookup Unit Unit) RING_D RING_Q RING_L 1 ∧
      Instantiates certifiedAudit (lookup Unit Unit) :=
  periodHeld_honest (storeJoint c) certifiedAudit RING_D RING_Q RING_L 1
    (by simpa [certifiedAudit, honestSid] using zeros_size 32)
    fun _ => ⟨c, by simp [Window.ticks], (storeSchedule_mem FULL c).ge⟩

/-- The store's capacity audit is PoUS's period at the deployed budget and the certificate `S₀`: the lookup
strategy is under the device model and the instantiation, and `S₀` fits beside a chip of no state. -/
theorem storeJoint_realizes (c : ℕ) :
    Pous.Period.Realizes RING_D RING_Q RING_L (Pous.EndToEnd.S : ℝ) (storeJoint c) :=
  ⟨certifiedAudit, lookup Unit Unit, 1, (storeJoint_model c).1, (storeJoint_model c).2, by simp [Fits],
    fun _ hω => hω⟩

/-- The server holds at least `S₀` bits of the registered inputs at the cut that opens each window, over a frame
whose servers are the store's leaf. -/
theorem store_held (c : ℕ) (F : Frame Bool) (hF : ∀ i, F.server i = {true}) (i : Fin F.n) (j : Fin F.cuts.J) (ω) :
    (storeAudited c).computation .capacity ω ∈ RegisteredHeldAtLeast F i j ⌈(Pous.EndToEnd.S : ℝ)⌉₊ := by
  have hheld : FULL ≤ ((storeAudited c).computation .capacity ω).holds F i j univ := by
    change FULL ≤ (storeRun FULL).A.width ((storeRun FULL).state (F.server i) _ ∩ univ)
    rw [hF i, storeRun_state, storeRun_width, inter_univ]
    exact ((card_univ).trans (Fintype.card_fin FULL)).ge
  refine le_trans ?_ hheld
  rw [Nat.ceil_natCast, S_eq]
  norm_num [FULL]

/-- **`PousRegisteredRun`'s honest lemma**: its premise holds at a run whose circuit is in the set it enforces. At
the store on the server's leaf over the two windows of `frame2`, the capacity audit at tick 0, the cut that opens
the second window: the run of the audits' coins is PoUS's audit of the machines at the deployed budget, with the
capacity audit's verdict, the verifier's whole decision on the certified session outside a break, and the amount
`S₀`; and at every coin the server holds at least `S₀` bits of the registered inputs at the cut. -/
theorem PousRegisteredRun_honest (i : Fin frame2.n) :
    PousRegisteredAudited ((storeAudited 0).interaction .capacity) frame2 i (1 : Fin 2) RING_D RING_Q RING_L
        ((storeJoint 0).accepts .capacity) (fun _ => ⌈(Pous.EndToEnd.S : ℝ)⌉₊) ∧
      ∀ ω, (storeAudited 0).computation .capacity ω ∈
        RegisteredHeldAtLeast frame2 i (1 : Fin 2) ⌈(Pous.EndToEnd.S : ℝ)⌉₊ :=
  ⟨pousRegisteredAudited_coins (storeAudited 0) frame2 i 1 .capacity 0 (fun _ g _ => mem_univ g)
    (empty_union _).symm rfl rfl (storeJoint_realizes 0), store_held 0 frame2 (fun _ => rfl) i 1⟩

/-- The certified session is accepted with no break at every coin, or its play holds a SHA-512 collision. -/
theorem store_accepts (hP : Pous.P2.Assumptions.PrimeP16448) :
    (∀ ω, (storeJoint 0).accepts .capacity ω) ∨ PlayCollision certifiedAudit := by
  rcases PousVerifier.Properties.SecurityProofs.Accepts.keysOk_or_collision (keyPrefix certifiedSalt)
      (PousVerifier.Properties.SecurityProofs.Accepts.pad128_size _) with hk | hstore
  · by_cases hcollision : PlayCollision certifiedAudit
    · exact Or.inr hcollision
    · refine Or.inl fun ω => ⟨?_, certified_not_break hk ω hcollision⟩
      change SetupProtocol.check P2.Params.deployed certifiedCommitment certifiedStore =
          .accept certifiedPublic () ∧
        PousVerifier.Run.check [certifiedPrivateKey.publicKey] certifiedPublic
          (PousVerifier.Properties.SecurityProofs.Accepts.setupDigests certifiedSalt) certifiedRecord honestSid = .ok ()
      exact ⟨certified_setup_accepts hP hk, certified_run_accepts⟩
  · rcases hstore with ⟨a, ha, b, hb, hab, heq⟩
    obtain ⟨x⟩ := (ringRO (2 ^ 19) 16448 (2 ^ 16448 - 21065)).nonemptyΩ
    refine Or.inr ⟨((), (), x, default, default), a, ?_, b, ?_, hab, heq⟩
    · simp [playStrings, certifiedAudit, certifiedCommitment, ha]
    · simp [playStrings, certifiedAudit, certifiedCommitment, hb]

/-- A subprotocol whose set holds the circuit at every coin enforces it at the run of the coins. -/
theorem enforces_coins {Ω : Type} [Fintype Ω] [Nonempty Ω] {L E : Type*} (world : Ω → Computation L E)
    (p : Layer Ω (Computation L E)) (h : ∀ ω, world ω ∈ p.enforced ω) :
    p.Enforces (Interaction.coins Ω world) :=
  (enforces_coins_iff world p).2
    ((Verity.sound_of_imp _ fun ω _ => h ω).mono (fun _ h => h) (fun _ h => h) bot_le)

/-- The store is within the latencies, the memory and the links of `hw 1 FULL 1`, every gate holding one bit. -/
theorem store_feasible (c : ℕ) (ω) :
    (storeAudited c).computation .capacity ω ∈
      Causal (hw 1 FULL 1) ∩ Boolean ∩ HeldWithin (hw 1 FULL 1) ∩ DeliveredWithin (hw 1 FULL 1) := by
  refine ⟨⟨⟨fun _ a ha => absurd ha (notMem_empty a), ⟨fun _ => rfl, fun _ h => Bool.noConfusion h⟩⟩,
    fun X _ t => storeRun_mem FULL X t⟩, fun _ a ha => absurd ha (notMem_empty a), fun e y a b => ?_⟩
  have he : (storeRun FULL).A.readOn (fun _ _ => ()) e y (Set.Ico a b) = ∅ := by
    ext g
    simp only [Placed.readOn, mem_filter, mem_univ, true_and, notMem_empty, iff_false]
    rintro ⟨x, hx, _⟩
    exact absurd hx (notMem_empty g)
  change (storeRun FULL).A.width ((storeRun FULL).A.readOn (fun _ _ => ()) e y (Set.Ico a b)) ≤ _
  rw [he]
  simp [Circuit.width]

/-- The attester's links deliver nothing to the server: the store reads nothing. -/
theorem store_observed (c : ℕ) (F : Frame Bool) (i : Fin F.n) (j : Fin F.cuts.J) (ω) :
    ((storeAudited c).computation .capacity ω).observed F i j (hw 1 FULL 1) {false} = 0 := by
  unfold Computation.observed
  refine sum_eq_zero fun t _ => ?_
  change (storeRun FULL).A.width (((storeRun FULL).A.into ((storeRun FULL).A.region _ _)).filter _) = 0
  rw [storeRun_region]
  simp [Circuit.width]

/-- **`OnsitePousSecure`'s honest lemma**: its premises hold together at a run the verifier accepts and whose
circuit is feasible. At the run of the store's coins on the hardware `hw 1 FULL 1` over the two windows of
`frame2`, the auditor's device the leaf outside: the coverage's check is that the server's link ends at it, and
enforces its set; the registered inputs held are PoUS's audit at each window's cut, at the first by the premise at
tick 0 and at the second PoUS's period at the deployed budget and the certificate `S₀`; the network attester's
record is what its links delivered; at every coin the verifier accepts, the server's memory less the `S₀` bits
held at most `FULL − S₀` and each count `0`, or the certified session's play holds a SHA-512 collision; and at
every coin the circuit is within the latencies, the memory and the links, every gate holding one bit. -/
theorem OnsitePousSecure_honest (hP : Pous.P2.Assumptions.PrimeP16448) :
    frame2.On (hw 1 FULL 1) ∧
      (coverage frame2 (hw 1 FULL 1) {false} fun _ : Unit × Unit × _ =>
        ∀ i, Covered (hw 1 FULL 1).ends (hw 1 FULL 1).β {false} (frame2.server i)).Enforces
          ((storeAudited 0).interaction .capacity) ∧
      (∀ i j, PousRegisteredHeldAudited ((storeAudited 0).interaction .capacity) frame2 i j RING_D RING_Q RING_L
        ((storeJoint 0).accepts .capacity) (fun _ => ⌈(Pous.EndToEnd.S : ℝ)⌉₊)) ∧
      (∃ A : NetworkAttester ((storeAudited 0).interaction .capacity) frame2 (hw 1 FULL 1) {false},
        ∀ ω i j, A.record ω i j =
          ((storeAudited 0).computation .capacity ω).observed frame2 i j (hw 1 FULL 1) {false}) ∧
      ((∀ ω, (∀ i, Covered (hw 1 FULL 1).ends (hw 1 FULL 1).β {false} (frame2.server i)) ∧
        ∀ i j, ((storeJoint 0).accepts .capacity ω ∧
            (hw 1 FULL 1).M (frame2.server i) - ⌈(Pous.EndToEnd.S : ℝ)⌉₊ ≤ FULL - 8169621180) ∧ True ∧
          ((storeAudited 0).computation .capacity ω).observed frame2 i j (hw 1 FULL 1) {false} ≤ 0) ∨
        PlayCollision certifiedAudit) ∧
      ∀ ω, ((storeAudited 0).interaction .capacity).circuit () ω ∈
        Causal (hw 1 FULL 1) ∩ Boolean ∩ HeldWithin (hw 1 FULL 1) ∩ DeliveredWithin (hw 1 FULL 1) := by
  have hcov : ∀ i, Covered (hw 1 FULL 1).ends (hw 1 FULL 1).β {false} (frame2.server i) := fun _ => by
    simp [Covered, uncertifiedLinkCapacity, Hardware.ofLeaves]
  refine ⟨fun _ => Set.mem_univ _, coverage_enforces _ _ _ _ _ fun _ h => h,
    fun i => Fin.forall_fin_two.2
      ⟨⟨fun h => absurd h (lt_irrefl 0), fun _ => enforces_coins _ _ fun ω => store_held 0 frame2 (fun _ => rfl) i 0 ω⟩,
        ⟨fun _ => (PousRegisteredRun_honest i).1, fun h => absurd h Nat.one_ne_zero⟩⟩,
    ⟨NetworkAttester.ofEq _ _ _ _
      (fun ω i j => ((storeAudited 0).computation .capacity ω).observed frame2 i j (hw 1 FULL 1) {false})
      fun _ _ _ _ => rfl, fun _ _ _ => rfl⟩, ?_, store_feasible 0⟩
  refine (store_accepts hP).imp_left fun hacc ω => ⟨hcov, fun i j => ⟨⟨hacc ω, ?_⟩, trivial,
    (store_observed 0 frame2 i j ω).le⟩⟩
  rw [Nat.ceil_natCast, S_eq]
  simp [Hardware.ofLeaves]

/-- The store computes nothing: it is within every compute rate, no gate of it computed and none reading. -/
theorem store_idle (c : ℕ) (ω) :
    (storeAudited c).computation .capacity ω ∈ WorkWithin (hw 1 FULL 1) ∩ Priced ∩ FanInAtMost 0 := by
  refine ⟨⟨fun X _ a b => ?_, fun _ _ => le_rfl⟩, fun g => (card_empty (α := Fin (storeRun FULL).A.N)).le⟩
  change (storeRun FULL).A.work _ ((storeRun FULL).A.region X (Set.Ico a b)) ≤ _
  rw [storeRun_region]
  simp [Placed.work]

/-- `J` windows of one tick each. -/
abbrev cutsUnit (J : ℕ) : Cuts J := ⟨J, fun j => j.val, fun _ _ h => h, rfl, rfl⟩

/-- The frame: the server `{true}` over `J` windows of one tick. -/
abbrev frameUnit (J : ℕ) : Frame Bool := Frame.single {true} J (cutsUnit J)

/-- Session `u` audits the cut that opens window `u + 1`, the end of tick `u`. -/
abbrev periodWindow (U : ℕ) (u : Fin U) : Fin (frameUnit (U + 1)).n × Fin (frameUnit (U + 1)).cuts.J :=
  ((0 : Fin 1), u.succ)

/-- The run of a period of `U` sessions' capacity coins, the circuit the store's at every coin. -/
noncomputable abbrev periodRun (U : ℕ) :
    Interaction (Unit × (Fin U → (ringRO (2 ^ 19) 16448 (2 ^ 16448 - 21065)).Ω × HmCoins × Streams))
      (Computation Bool Unit) :=
  .coins _ fun _ => (storeAudited 0).computation .capacity ((), (), Classical.arbitrary _)

/-- The verifier's whole decision accepts every session of the period with no break in its data. -/
abbrev periodVerdict (U : ℕ)
    (ω : Unit × (Fin U → (ringRO (2 ^ 19) 16448 (2 ^ 16448 - 21065)).Ω × HmCoins × Streams)) : Prop :=
  ∀ u, certifiedAudit.Accepts ((), (), ω.2 u) ∧ ¬ certifiedAudit.Break ((), (), ω.2 u)

/-- **`PousPooledRun`'s honest lemma**: its premise holds at the store over a period of `U` sessions, session `u`
the certified session at tick `u`, auditing the cut that opens window `u + 1` of `U + 1` windows of one tick. No
session reads a capacity coin, so each is fixed before its own. -/
theorem PousPooledRun_honest (U : ℕ) :
    PousPooledAudited (periodRun U) (frameUnit (U + 1)) RING_D RING_Q RING_L U (periodWindow U)
      (Pous.EndToEnd.S : ℝ) (periodVerdict U) := by
  intro P
  refine ⟨Empty, Unit, Unit, Unit, Unit, inferInstance, inferInstance, inferInstance, inferInstance, inferInstance,
    fun _ => storeDevice FULL, fun _ u _ => storeAudited u.val, fun _ _ _ => certifiedAudit, fun _ _ _ => ((), ()),
    fun _ _ _ => lookup Unit Unit, 1, id, fun Ev => ?_,
    fun _ => ⟨fun _ _ _ _ => rfl, fun _ _ _ _ => rfl, fun _ _ _ _ => rfl⟩,
    fun _ u x => ⟨rfl, fun h => h u, (storeJoint_model u.val).1, (storeJoint_model u.val).2, by simp [Fits],
      fun _ g _ => mem_univ g, (empty_union _).symm, u.val, rfl, rfl⟩⟩
  rfl

/-- The one window no session audits is the first, which opens at tick 0. -/
theorem periodWindow_unaudited (U : ℕ) : (univ \ univ.image (periodWindow U)).card ≤ 1 := by
  have hsub : univ \ univ.image (periodWindow U) ⊆
      {(((0 : Fin 1), (0 : Fin (U + 1))) : Fin (frameUnit (U + 1)).n × Fin (frameUnit (U + 1)).cuts.J)} := by
    intro p hp
    by_contra hne
    have h0 : (p.2 : Fin (U + 1)) ≠ 0 := fun h0 =>
      hne (mem_singleton.2 (Prod.ext (Subsingleton.elim (α := Fin 1) _ _) h0))
    exact (mem_sdiff.1 hp).2 (mem_image.2 ⟨Fin.pred p.2 h0, mem_univ _,
      Prod.ext (Subsingleton.elim (α := Fin 1) _ _) (Fin.succ_pred p.2 h0)⟩)
  exact (card_le_card hsub).trans (card_singleton _).le

/-- **`OnsitePousPooledSecure`'s honest lemma**: its premises hold together at a run the verifier accepts and
whose circuit is feasible. At the run of a period's coins, the circuit the store's, on the hardware `hw 1 FULL 1`
over `10,081` windows of one tick, the auditor's device the leaf outside: the coverage's check is that the server's
link ends at it, and enforces its set; the run is PoUS's audits over `10,080` sessions at the deployed budget and
the certificate `S₀`, one at each cut after tick 0; `M = 210` meets the count at `δ' = 2^-64`, so with the first
window `210` windows are charged; the network attester's record, `0`, is what its links delivered; the server's
memory less the `S₀` bits held is at most `FULL − S₀`; at every coin the verifier accepts, or the certified
session's play holds a SHA-512 collision; and the circuit is feasible, computing nothing. -/
theorem OnsitePousPooledSecure_honest (hP : Pous.P2.Assumptions.PrimeP16448) :
    (frameUnit (10080 + 1)).On (hw 1 FULL 1) ∧
      (coverage (frameUnit (10080 + 1)) (hw 1 FULL 1) {false} fun _ : Unit × (Fin 10080 → _) =>
        ∀ i, Covered (hw 1 FULL 1).ends (hw 1 FULL 1).β {false} ((frameUnit (10080 + 1)).server i)).Enforces
          (periodRun 10080) ∧
      PousPooledAudited (periodRun 10080) (frameUnit (10080 + 1)) RING_D RING_Q RING_L 10080 (periodWindow 10080)
        (Pous.EndToEnd.S : ℝ) (periodVerdict 10080) ∧
      CountMeets 10080 210 ((2⁻¹ : ℝ) ^ 64) 2 ∧
      (univ \ univ.image (periodWindow 10080)).card + (210 - 1) ≤ 210 ∧
      (∃ A : NetworkAttester (periodRun 10080) (frameUnit (10080 + 1)) (hw 1 FULL 1) {false},
        ∀ ω i j, A.record ω i j = 0) ∧
      (∀ i, (hw 1 FULL 1).M ((frameUnit (10080 + 1)).server i) - ⌈(Pous.EndToEnd.S : ℝ)⌉₊ ≤ FULL - 8169621180) ∧
      ((∀ ω, (∀ i, Covered (hw 1 FULL 1).ends (hw 1 FULL 1).β {false} ((frameUnit (10080 + 1)).server i)) ∧
        periodVerdict 10080 ω) ∨ PlayCollision certifiedAudit) ∧
      ∀ ω, (periodRun 10080).circuit () ω ∈ Causal (hw 1 FULL 1) ∩ Boolean ∩ HeldWithin (hw 1 FULL 1) ∩
        DeliveredWithin (hw 1 FULL 1) ∩ WorkWithin (hw 1 FULL 1) ∩ Priced ∩ FanInAtMost 0 := by
  have hcov : ∀ i, Covered (hw 1 FULL 1).ends (hw 1 FULL 1).β {false} ((frameUnit (10080 + 1)).server i) :=
    fun _ => by simp [Covered, uncertifiedLinkCapacity, Hardware.ofLeaves]
  refine ⟨fun _ => Set.mem_univ _, coverage_enforces _ _ _ _ _ fun _ h => h, PousPooledRun_honest 10080,
    Pous.Period.SecurityProofs.pooledShort_log_honest.2.2.2.2,
    Nat.add_le_add_right (periodWindow_unaudited 10080) _,
    ⟨NetworkAttester.ofEq _ _ _ _ (fun _ _ _ => 0) fun _ _ i j => store_observed 0 _ i j _, fun _ _ _ => rfl⟩,
    fun i => ?_,
    (store_accepts hP).imp_left fun hacc ω => ⟨hcov, fun u => hacc ((), (), ω.2 u)⟩,
    fun _ => ⟨⟨⟨store_feasible 0 _, (store_idle 0 _).1.1⟩, (store_idle 0 _).1.2⟩, (store_idle 0 _).2⟩⟩
  rw [Nat.ceil_natCast, S_eq]
  simp [Hardware.ofLeaves]

end Store

/-! ## PoUW's audit of the machines at Pearl-C's game -/

section Pearl

open Pouw Pouw.PearlC

/-- rev1's protocol at the H100 record with no noise, at the inert-work bound `1/400`. -/
noncomputable abbrev pearlProt : PearlC.Protocol Unit Unit Unit := pearlCProtocolDevRev1 devH100 witnessSem (1 / 400)

/-- The witness model has the gap property per coin with no failure, at a gap `g < 1` where a unit within the
inert-work bound is credited at least `1 − g` of its reference work: its two programs are the honest reference, at
the credit of its correct units, and the one that commits nothing. -/
theorem witnessCM_gGapPerCoin (P : PearlC.Protocol Unit Unit Unit) (D : PearlC.Layout → Prop) (g : ℝ) (hg : g < 1)
    (hcr : ∀ U : PearlC.Workload, U.InDomain P D → ∀ (H : Unit → Unit) (s : Unit) (u : ℕ) (act : Codes),
      u < U.layout.N → P.inertBoundOK H s U u act → (1 - g) * P.Wref U.layout u ≤ P.credit H s U u act) :
    GGapPerCoin (witnessCM P) P D g fun _ _ => 0 := by
  classical
  intro U hU T hT q _ A _
  refine le_of_eq (Pouw.pr_eq_zero fun x hx => ?_)
  obtain ⟨hcost, hwin⟩ := hx
  have hsum := witness_sum_le P U x.1 x.2 A.online A.act (A.pre.eval x.1)
  have hK : (1 - g) * ∑ u ∈ correctSet P U x.1 x.2 (A.trace U x.1 x.2), P.Wref U.layout u ≤
      ∑ u ∈ correctSet P U x.1 x.2 (A.trace U x.1 x.2), P.credit x.1 x.2 U u (actOf (A.trace U x.1 x.2) u) := by
    rw [mul_sum]
    refine sum_le_sum fun u hu => ?_
    obtain ⟨hu', c, hc, hcorrect⟩ := mem_filter.1 hu
    have hact : actOf (A.trace U x.1 x.2) u = c.act := by simp [actOf, hc]
    rw [hact]
    exact hcr U hU x.1 x.2 u c.act (mem_range.1 hu') hcorrect.2.1
  unfold PearlC.Wins at hwin
  rw [div_lt_iff₀ (by linarith)] at hwin
  unfold PearlC.Adversary.trace at hK hwin
  nlinarith

/-- At rev1's protocol at the H100 record, a unit of the domain within the inert-work bound `1/400` is credited at
least `9/10` of its reference work. -/
theorem pearlProt_credit (U : PearlC.Workload) (hU : U.InDomain pearlProt (pearlCDomainDev devH100))
    (H : Unit → Unit) (s : Unit) (u : ℕ) (act : Codes) (hu : u < U.layout.N)
    (hin : pearlProt.inertBoundOK H s U u act) :
    (1 - (1 / 10 : ℝ)) * pearlProt.Wref U.layout u ≤ pearlProt.credit H s U u act := by
  obtain ⟨-, ⟨hn, -⟩, -⟩ := hU.2 u hu
  have hin' : witnessSem.unitInertWorkRev1 devH100 H s U u act ≤
      1 / 400 * creditDevRev1 devH100 (U.layout.shape u) := hin
  have hq : (1 - (1 / 10 : ℚ)) * wrefDevRev1 devH100 (U.layout.shape u) ≤
      creditDevRev1 devH100 (U.layout.shape u) - witnessSem.unitInertWorkRev1 devH100 H s U u act := by
    have hw : wrefDevRev1 devH100 (U.layout.shape u) =
        creditDevRev1 devH100 (U.layout.shape u) + 4 * (U.layout.shape u).m * (U.layout.shape u).k := rfl
    have hc := creditDevRev1_h100 (U.layout.shape u)
    simp only [creditOfRev1, firstAddOf, creditOf, Params.pi, Costs.adopted] at hc
    have hm : (0 : ℚ) ≤ (U.layout.shape u).m := Nat.cast_nonneg _
    have hk : (0 : ℚ) ≤ (U.layout.shape u).k := Nat.cast_nonneg _
    have hn0 : (0 : ℚ) ≤ (U.layout.shape u).n := Nat.cast_nonneg _
    have hn' : (64 : ℚ) ≤ (U.layout.shape u).n := by exact_mod_cast hn
    have hmk : (0 : ℚ) ≤ (U.layout.shape u).m * (U.layout.shape u).k := mul_nonneg hm hk
    have hmn : (0 : ℚ) ≤ (U.layout.shape u).m * (U.layout.shape u).n := mul_nonneg hm hn0
    have hmkn : (64 : ℚ) * ((U.layout.shape u).m * (U.layout.shape u).k) ≤
        (U.layout.shape u).m * (U.layout.shape u).k * (U.layout.shape u).n := by
      rw [mul_comm]
      exact mul_le_mul_of_nonneg_left hn' hmk
    norm_num at hc
    rw [hw]
    linarith
  show (1 - (1 / 10 : ℝ)) * ((wrefDevRev1 devH100 (U.layout.shape u) : ℚ) : ℝ) ≤
    ((creditDevRev1 devH100 (U.layout.shape u) - witnessSem.unitInertWorkRev1 devH100 H s U u act : ℚ) : ℝ)
  have h := (Rat.cast_le (K := ℝ)).2 hq
  push_cast at h ⊢
  linarith

/-- The wide unit's reference work at the H100 record under rev1. -/
theorem wide_wref : wrefDevRev1 devH100 (wideWorkload.layout.shape 0) = 274944 := by
  rw [wrefDevRev1, creditDevRev1_h100]
  norm_num [creditOfRev1, firstAddOf, creditOf, Params.pi, Costs.adopted, wideWorkload, devH100, Prices.h100]

/-- The honest prover's commitment of the wide unit is correct, at every oracle and salt. -/
theorem wide_correct (H : Unit → Unit) (s : Unit) :
    Correct pearlProt wideWorkload H s 0
      ⟨witnessAct 0, fun i j => wordOf (pearlProt.ticket H s wideWorkload 0 (witnessAct 0) i j),
        fun i j => wordOf (pearlProt.useful H s wideWorkload 0 (witnessAct 0) i j)⟩ := by
  have hH : H = fun _ => () := funext fun _ => Subsingleton.elim _ _
  subst hH
  obtain ⟨-, -, -, hfix, hin, -⟩ := ttOutPearlCH100Rev1Witness
  refine ⟨witness_operandOK 1, hin, hfix 0 Nat.one_pos, fun i _ j _ => ?_⟩
  obtain ⟨h1, h2⟩ := HonestWords.honestWords_devRev1K (w := 14) (-139) 4 Prices.h100 witnessSem (1 / 400) 0
    (fun _ => ()) () wideWorkload 0 (witnessAct 0) (by norm_num [wideWorkload]) i j
  exact ⟨wordOf_spec h1, wordOf_spec h2⟩

/-- Every unit of the honest trace on the wide workload is correct. -/
theorem wide_correctSet (H : Unit → Unit) (s : Unit) :
    correctSet pearlProt wideWorkload H s (honestTrace pearlProt H s wideWorkload witnessAct) = range 1 := by
  classical
  refine filter_true_of_mem fun u hu => ?_
  have hu0 : u = 0 := by
    have := mem_range.1 hu
    change u < 1 at this
    omega
  subst hu0
  exact ⟨_, ite_eq_left_iff.2 fun h => absurd Nat.one_pos h, wide_correct H s⟩

/-- Pearl-C's honest program on the witness model's stopping machine, with no budget and no preprocessing. -/
noncomputable abbrev pearlAdv : PearlC.Adversary (witnessCM pearlProt).withStop := ⟨.done [], (true, none), witnessAct⟩

/-- The honest program's cost on the wide workload is at most the unit's reference work. -/
theorem wide_cost_le (H : Unit → Unit) (s : Unit) (σ : PearlC.State) :
    (witnessCM pearlProt).withStop.cost (true, none) H wideWorkload witnessAct σ s ≤ 274944 := by
  show (if true = true then ∑ u ∈ range wideWorkload.layout.N,
    max (pearlProt.credit H s wideWorkload u (witnessAct u)) 0 else 0) ≤ _
  simp only [↓reduceIte]
  rw [show range wideWorkload.layout.N = range 1 from rfl, sum_range_one]
  show max (((creditDevRev1 devH100 (wideWorkload.layout.shape 0) -
    witnessSem.unitInertWorkRev1 devH100 H s wideWorkload 0 (witnessAct 0) : ℚ) : ℝ)) 0 ≤ _
  have h0 := unitInertWorkRev1_nonneg witnessSem devH100 (by norm_num [devH100, Prices.h100]) H s wideWorkload 0
    (witnessAct 0)
  have h1 := creditDevRev1_le_wref_h100 (wideWorkload.layout.shape 0)
  rw [wide_wref] at h1
  apply max_le
  · exact_mod_cast (by linarith)
  · norm_num

/-- The toy run with every gate declared, each using `c` units of compute. -/
abbrev pearlComputation (c : ℕ) : Computation Unit Unit :=
  ⟨ToyRun.actual, ⟨fun _ => c, fun _ _ => ()⟩, ∅, fun _ h => absurd h (notMem_empty _), univ⟩

/-- **The toy run under Pearl-C's audit**, with `t` tickets weighted by `w` on the wide workload: the run is the
audit's coins, which are the verifier's output, and the one program computes the toy at `c` units a gate. -/
noncomputable abbrev pearlRun (c : ℕ) (w : ℕ → ℕ) (t : ℕ) [Nonempty (PearlCCoins Unit Unit Unit wideWorkload w t)] :
    Interaction (PearlCCoins Unit Unit Unit wideWorkload w t) (Computation Unit Unit) :=
  .coins _ fun _ => pearlComputation c

/-- Pearl-C's audit of the honest program accepts: every ticket lands on a unit its trace has correct. -/
abbrev pearlAccepts (w : ℕ → ℕ) (t : ℕ) (x : PearlCCoins Unit Unit Unit wideWorkload w t) : Prop :=
  AuditAccepts (correctSet pearlProt wideWorkload x.1 x.2.1 (pearlAdv.trace wideWorkload x.1 x.2.1)) x.2.2

/-- The honest program's trace is the honest trace, so the audit accepts at every coin. -/
theorem pearl_accepts (w : ℕ → ℕ) (t : ℕ) (x : PearlCCoins Unit Unit Unit wideWorkload w t) : pearlAccepts w t x := by
  change AuditAccepts (correctSet pearlProt wideWorkload x.1 x.2.1
    (honestTrace pearlProt x.1 x.2.1 wideWorkload witnessAct)) x.2.2
  rw [wide_correctSet]
  exact fun i => mem_range.2 (x.2.2 i).1.isLt

/-- The declared gates do twice a gate's units of work in the frame's window. -/
theorem pearl_work (c : ℕ) (i : Fin ToyRun.frame.n) (j : Fin ToyRun.frame.cuts.J) :
    pearlComputation c ∈ WorkAtLeast ToyRun.frame i j (2 * c) := by
  have hj : j = (0 : Fin 1) := Subsingleton.elim _ _
  subst hj
  change 2 * c ≤ ToyRun.placed.work (fun _ => c) (ToyRun.placed.region {()} (Set.Ico 0 1) ∩ univ)
  rw [toyRun_regionAt (show (0 : ℕ) ∈ Set.Ico 0 1 from ⟨le_rfl, Nat.one_pos⟩), inter_univ]
  change 2 * c ≤ ∑ _g ∈ Toy.C.computed, c
  rw [sum_const, smul_eq_mul, show Toy.C.computed.card = 2 by decide]

/-- **PoUW's tie at the toy run**: the run is Pearl-C's game against the honest program, which makes no oracle
call, and the declared gates, at `137,472` units each, do at least its cost in work in the frame's window. -/
theorem pearl_tie (w : ℕ → ℕ) (t : ℕ) [Nonempty (PearlCCoins Unit Unit Unit wideWorkload w t)]
    (i : Fin ToyRun.frame.n) (j : Fin ToyRun.frame.cuts.J) :
    PearlCAudited (pearlRun 137472 w t) ToyRun.frame i j (witnessCM pearlProt) pearlProt wideWorkload w t
      (pearlAccepts w t) 5 := by
  intro P
  refine ⟨Unit, inferInstance, inferInstance, fun _ => pearlAdv, fun _ x => x, fun Ev => ?_, fun _ => ⟨?_, fun x =>
    ⟨id, le_trans (Nat.ceil_le.2 ?_) (pearl_work 137472 i j)⟩⟩⟩
  · rw [avg_const]
    exact (value_flip Ev).trans (prob_flip Ev _).symm
  · intro H s
    simp [witnessCM, CostModel.withStop, QTree.calls]
  · have h := wide_cost_le x.1 x.2.1 ((QTree.done [] : QTree Unit Unit PearlC.State).eval x.1)
    simpa [onlineCostPearlC] using h

/-- One ticket a unit: the audit's coins on the wide workload are inhabited. -/
instance pearlCoins_nonempty (t : ℕ) : Nonempty (PearlCCoins Unit Unit Unit wideWorkload (fun _ => 1) t) :=
  ⟨(id, (), fun _ => ⟨⟨0, Nat.one_pos⟩, ⟨0, Nat.one_pos⟩⟩)⟩

/-- The wide workload's reference work. -/
theorem wide_wrefSum : ∑ u ∈ range wideWorkload.layout.N, pearlProt.Wref wideWorkload.layout u = 274944 := by
  rw [show range wideWorkload.layout.N = range 1 from rfl, sum_range_one]
  change ((wrefDevRev1 devH100 (wideWorkload.layout.shape 0) : ℚ) : ℝ) = 274944
  rw [wide_wref]
  norm_num

/-- **`PouwWorkRun`'s honest lemma**: its premises hold together at a run the verifier accepts and whose circuit
is in the set it enforces. At the toy run on its one leaf over the frame's window, each of its two gates using
`137,472` units, with `t` tickets on the wide workload's one unit: the witness model's cost is nonnegative and it
has the gap property per coin at gap `1/10` with no failure; the workload is in the H100 record's domain and its
unit's reference work is `274,944`; what Pearl-C charges the honest program the declared gates did, within five
oracle calls; the audit accepts at every coin; and the declared gates do at least the certificate
`⌈(9/10) (1 − ε_s) 274,944⌉` of work in the window. -/
theorem PouwWorkRun_honest (t : ℕ) (εs : ℝ) (hεs0 : 0 ≤ εs) (i : Fin ToyRun.frame.n)
    (j : Fin ToyRun.frame.cuts.J) :
    (∀ (prog : (witnessCM pearlProt).Prog) (H : Unit → Unit) (U : PearlC.Workload) (act : ℕ → Codes)
        (σ : PearlC.State) (s : Unit), 0 ≤ (witnessCM pearlProt).cost prog H U act σ s) ∧
      GGapPerCoin (witnessCM pearlProt) pearlProt (pearlCDomainDev devH100) (1 / 10) (fun _ _ => 0) ∧
      wideWorkload.InDomain pearlProt (pearlCDomainDev devH100) ∧
      (∀ u < wideWorkload.layout.N, pearlProt.Wref wideWorkload.layout u = 274944 * ((1 : ℕ) : ℝ)) ∧
      PearlCAudited (pearlRun 137472 (fun _ => 1) t) ToyRun.frame i j (witnessCM pearlProt) pearlProt wideWorkload
        (fun _ => 1) t (pearlAccepts (fun _ => 1) t) 5 ∧
      (∀ x, pearlAccepts (fun _ => 1) t x) ∧
      pearlComputation 137472 ∈ WorkAtLeast ToyRun.frame i j ⌈(1 - 1 / 10 : ℝ) * (1 - εs) * 274944⌉₊ := by
  refine ⟨fun prog H U act σ s => ?_, witnessCM_gGapPerCoin pearlProt _ (1 / 10) (by norm_num) pearlProt_credit,
    wide_inDomain _, fun u hu => ?_, pearl_tie _ t i j, pearl_accepts _ t,
    le_trans (Nat.ceil_le.2 ?_) (pearl_work 137472 i j)⟩
  · cases prog
    · simp [witnessCM]
    · simpa [witnessCM] using sum_nonneg fun _ _ => le_max_right _ _
  · have hu0 : u = 0 := by
      change u < 1 at hu
      omega
    subst hu0
    change ((wrefDevRev1 devH100 (wideWorkload.layout.shape 0) : ℚ) : ℝ) = 274944 * ((1 : ℕ) : ℝ)
    rw [wide_wref]
    norm_num
  · push_cast
    nlinarith

/-- **`PouwWorkRun` at its honest lemma's run**: with `t` tickets the audit enforces, with error `(1 − ε_s)^t`,
that the declared gates do at least `⌈(9/10) (1 − ε_s) 274,944⌉` work in the window. -/
theorem pouwWork_honest (t : ℕ) (εs : ℝ) (hεs0 : 0 ≤ εs) (hεs : εs ≤ 1) (i : Fin ToyRun.frame.n)
    (j : Fin ToyRun.frame.cuts.J) :
    (worked ToyRun.frame i j (pearlAccepts (fun _ => 1) t) ⌈(1 - 1 / 10 : ℝ) * (1 - εs) * 274944⌉₊
      (ENNReal.ofReal ((1 - εs) ^ t + 0))).Enforces (pearlRun 137472 (fun _ => 1) t) := by
  obtain ⟨hnn, hG, hU, hw, htie, -, -⟩ := PouwWorkRun_honest t εs hεs0 i j
  have h := PouwWorkRun Unit Unit Unit _ hnn _ _ (1 / 10) (fun _ _ => 0) (by norm_num) hG _ hU (fun _ => 1) 274944
    (by norm_num) hw t εs hεs (pearlRun 137472 (fun _ => 1) t) ToyRun.frame i j _ 5 (by norm_num) htie
  rwa [wide_wrefSum] at h

end Pearl

end Verity.SecurityProofs.Witness
