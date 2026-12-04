module

public import Definitions.System.Run
public import Proofs.Model.Argument
public import Proofs.Model.Circuits
public import Proofs.Model.Resources
public import Proofs.Model.Witness
public import Proofs.System.Policy
public import Proofs.System.Proof
public import Proofs.System.Accounting.Compute
public import Proofs.System.Accounting.Memory
public import Proofs.System.Accounting.Network
public import Proofs.System.Accounting.Wipe
public import Proofs.System.Registration

/-!
# A run every subprotocol accepts is not prohibited: the proofs

`RemoteNoTraining` is `Exhausted` at each window's work, with the compute rate its limit (`work_atMost`) and each
window's audit its proof of use (`audit_enforces`); beside them the subprotocol for the declared circuit with the
policy's check as its threshold, whose set gives the inference blocks but for `B c` gates (`PolicyInference`); and
what a training circuit needs is `TrainingNeedsWork`.

`OnsiteNoTraining` is the argument at each window's two subprotocols at their thresholds, each threshold's set the
feasible computations' bound, with what a training circuit needs outside the registered inputs as its exclusion
(`TrainingNeedsReads`).

`RemoteSecure` is `RemoteNoTraining` at the proof layer's narrowing (`ProofsDeclared`) and PoUW's at each window
(`ComputeWorkRun`), and `RemoteReleaseSecure` the same at the proof layer's narrowing behind the release
(`ReleaseDeclared`); `RemoteFlockSecure` is that at Flock's session, whose knowledge error Flock's own theorem gives
(`flock_batched_knowledgeSound`).

`OnsiteSecure` is `OnsiteNoTraining` at PoUS's at each window (`MemoryRegisteredRun`), which with the hardware's
memory bounds what the server carries (`MemoryAccounted`), and at registration with the attester's count on its
links (`attested`), whose sets together bound what entered (`attested_delivered`). `OnsiteWipeSecure` is
`OnsiteNoTraining` at the wipe's narrowing at each window (`WipeCarried`), whose set is the bound itself, and the
same registration and count. `OnsiteLogSecure` and `OnsiteWipeLogSecure` are those two at the frame of one server,
with registration's narrowing the log's (`RegistrationEnters`).

`OnsiteNoTraining`'s premises hold together at the model's witness run (`OnsiteNoTraining_honest`): the server's
memory bounds what it carries (`MemoryAccounted`) and its link what is delivered (`Limits`).
-/

@[expose] public section

namespace Slowdown.SecurityProofs

open Verity Slowdown.Security

universe v

theorem RemoteNoTraining : Guarantees.RemoteNoTraining := by
  classical
  intro L E _ α I F hw c k n f ω B x_w q b o Y declared proofs audit amount hOn hω hq hb ho hY hproofs htie haud hsub
    P
  let pol : Narrowing α (Computation L E) :=
    proofs.threshold (fun a => (declared a).n ≤ n ∧ (declared a).𝓘.IsCK (declared a) c k)
      (Inference F c k n (B * c))
  have hpol : pol.Enforces I := Verity.SecurityProofs.Thresholded I proofs _ _ hproofs fun a ha M hM =>
    PolicyInference F c k n B (declared a) M ha.1 ha.2 (htie a hM)
  have hlim : ∀ (a : α) (w : Fin F.n × Fin F.cuts.J),
      (WorkWithin hw ∩ Priced ∩ FanInAtMost f) ∩ (Narrowing.all [pol]).enforced a ⊆
        (F.work w.1 w.2).AtMost (hw.compute (F.server w.1) * F.len w.2) := fun a w M hM =>
    work_atMost hw (hOn w.1) (F.cuts.τ w.2.castSucc) (F.cuts.τ w.2.succ) hM.1.1.1
  have hneed : ∀ a, Needs (fun w : Fin F.n × Fin F.cuts.J => F.work w.1 w.2) (fun _ => Computation.declared)
      (fun w => hw.compute (F.server w.1) * F.len w.2 - x_w w.1 w.2)
      ((WorkWithin hw ∩ Priced ∩ FanInAtMost f) ∩ (Narrowing.all [pol]).enforced a)
      (TrainingCircuit F k ω q b o Y) := fun a =>
    Needs.mono (TrainingNeedsWork F c k n f ω (B * c) (fun i j => hw.compute (F.server i) * F.len j - x_w i j) q b
      o Y hω hq hb ho hY) (fun _ => le_rfl) fun M hM => ⟨⟨hM.1.1.2, hM.1.2⟩, hM.2 pol List.mem_cons_self⟩
  have herr : ([pol].map (·.error)).sum + ∑ w : Fin F.n × Fin F.cuts.J, (audit w.1 w.2).error =
      proofs.error + ∑ i, ∑ j, (audit i j).error := by
    rw [Fintype.sum_prod_type]
    simp [pol, Narrowing.threshold]
  refine (Exhausted I [pol] (fun w : Fin F.n × Fin F.cuts.J => F.work w.1 w.2) (fun _ => Computation.declared)
    (fun w => (audit w.1 w.2).verdict) (fun w => amount w.1 w.2) (fun w => (audit w.1 w.2).error)
    (fun w => hw.compute (F.server w.1) * F.len w.2) (fun w => x_w w.1 w.2)
    (WorkWithin hw ∩ Priced ∩ FanInAtMost f) (fun _ => TrainingCircuit F k ω q b o Y) hlim
    (fun p hp => by rw [List.mem_singleton.1 hp]; exact hpol)
    (fun w => audit_enforces I (audit w.1 w.2) (F.work w.1 w.2) Computation.declared (amount w.1 w.2)
      (haud w.1 w.2) fun a => (hsub w.1 w.2 a).trans (workAtLeast_eq F w.1 w.2 _).subset)
    hneed P).mono (fun a ha => ⟨fun p hp => ?_, fun w => ha.2 w.1 w.2⟩) (fun _ h => h) herr.le
  rw [List.mem_singleton.1 hp]
  exact ha.1

theorem OnsiteNoTraining : Guarantees.OnsiteNoTraining := by
  classical
  intro L E _ α I F hw H ω s y q b o Y memory network kept count hω hq hb ho hY hH hmem hmsub hnet hnsub P
  let tm : Fin F.n × Fin F.cuts.J → Narrowing α (Computation L E) := fun w =>
    (memory w.1 w.2).threshold (fun a => kept w.1 w.2 a ≤ s) {M | M ∈ H → M ∈ CarriedAtMost F w.1 w.2 s}
  let tn : Fin F.n × Fin F.cuts.J → Narrowing α (Computation L E) := fun w =>
    (network w.1 w.2).threshold (fun a => count w.1 w.2 a ≤ y)
      {M | M ∈ H → M ∈ (F.delivered w.1 w.2).OutsideAtMost Computation.registered y}
  let ps : List (Narrowing α (Computation L E)) := Finset.univ.toList.map tm ++ Finset.univ.toList.map tn
  have htm : ∀ w, tm w ∈ ps := fun w =>
    List.mem_append_left _ (List.mem_map.2 ⟨w, Finset.mem_toList.2 (Finset.mem_univ w), rfl⟩)
  have htn : ∀ w, tn w ∈ ps := fun w =>
    List.mem_append_right _ (List.mem_map.2 ⟨w, Finset.mem_toList.2 (Finset.mem_univ w), rfl⟩)
  have henf : ∀ p ∈ ps, p.Enforces I := by
    intro p hp
    rcases List.mem_append.1 hp with hp | hp
    · obtain ⟨w, -, rfl⟩ := List.mem_map.1 hp
      exact Verity.SecurityProofs.Thresholded I (memory w.1 w.2) _ _ (hmem w.1 w.2) fun a ha M hM hM' =>
        (hmsub w.1 w.2 a ⟨hM', hM⟩).trans ha
    · obtain ⟨w, -, rfl⟩ := List.mem_map.1 hp
      exact Verity.SecurityProofs.Thresholded I (network w.1 w.2) _ _ (hnet w.1 w.2) fun a ha M hM hM' =>
        (hnsub w.1 w.2 a ⟨hM', hM⟩).trans ha
  have herr : (Narrowing.all ps).error = ∑ i, ∑ j, ((memory i j).error + (network i j).error) := by
    change ((Finset.univ.toList.map tm ++ Finset.univ.toList.map tn).map (·.error)).sum = _
    rw [List.map_append, List.sum_append, List.map_map, List.map_map, Finset.sum_map_toList,
      Finset.sum_map_toList, ← Finset.sum_add_distrib, Fintype.sum_prod_type]
    simp [tm, tn, Narrowing.threshold]
  have hex : ∀ a, ∀ M ∈ (Narrowing.all ps).enforced a, M ∈ H → M ∉ TrainingCircuit F (s + y) ω q b o Y :=
    fun a M hM hM' hT => by
    obtain ⟨k, hk⟩ := TrainingNeedsReads F hw ω s y q b o Y hω hq hb ho hY M ⟨hH hM', hT⟩
    rcases k with w | w
    · exact hk ((carriedAtMost_eq F w.1 w.2 s).subset (hM _ (htm w) hM'))
    · exact hk (hM _ (htn w) hM')
  refine (Verity.SecurityProofs.Argument I (Narrowing.all ps) H
    (fun _ => TrainingCircuit F (s + y) ω q b o Y) (Verity.SecurityProofs.Composed I ps henf) hex P).mono
    (fun a ha p hp => ?_) (fun _ h => h) herr.le
  rcases List.mem_append.1 hp with hp | hp
  · obtain ⟨w, -, rfl⟩ := List.mem_map.1 hp
    exact (ha w.1 w.2).1
  · obtain ⟨w, -, rfl⟩ := List.mem_map.1 hp
    exact (ha w.1 w.2).2

theorem RemoteSecure : Guarantees.RemoteSecure := by
  intro L E _ α I F hw d D Reg session A view c k n f ω B x_w q b o Y εks εbind work amount ε hOn hω hq hb ho hY hks
    hbind htie haud P
  exact RemoteNoTraining I F hw c k n f ω B x_w q b o Y (fun _ => d) (proofs F d D view B εks εbind)
    (fun i j => ⟨work i j, fun a => WorkAtLeast F i j (amount i j a), ENNReal.ofReal (ε i j)⟩) amount hOn hω hq hb
    ho hY (ProofsDeclared I F d D Reg session A view B εks εbind hks hbind htie) (fun _ => subset_rfl)
    (fun i j => ComputeWorkRun I F i j (work i j) (amount i j) (ε i j) (haud i j)) (fun _ _ _ => subset_rfl) P

theorem RemoteReleaseSecure : Guarantees.RemoteReleaseSecure := by
  intro L E _ α I F hw d D Reg session A view c k n f ω B x_w q b o Y εks εbind κ release work amount ε hOn hω hq hb
    ho hY hks hbind htie hrel haud P
  exact RemoteNoTraining I F hw c k n f ω B x_w q b o Y (fun _ => d)
    ((proofs F d D view B εks εbind).behind release κ)
    (fun i j => ⟨work i j, fun a => WorkAtLeast F i j (amount i j a), ENNReal.ofReal (ε i j)⟩) amount hOn hω hq hb
    ho hY (ReleaseDeclared I F d D view B εks εbind κ release hrel
      (ProofsDeclared I F d D Reg session A view B εks εbind hks hbind htie)) (fun _ => subset_rfl)
    (fun i j => ComputeWorkRun I F i j (work i j) (amount i j) (ε i j) (haud i j)) (fun _ _ _ => subset_rfl) P

open Spot.Sampling Spot.Sampling.Partition FlockSoundness InferenceOnly in
/-- **The remote deployment at Flock, behind a release: an accepted run is no training circuit.**
`RemoteReleaseSecure` at Flock's audit (`FlockDeclared`): the sample is proved in one Flock session of the tables
`plan` gives, and Flock's own theorem gives the knowledge error. Where Flock's knowledge term over `Kr` reruns is at
most `εks` and the binding error at most `εbind`, from every state of the developer, what the audit commits is what
the machines computed (`CommittedComputed`), `release` is sound for the audit's verdict with error `κ`, and each
window is audited for work (`ComputeAudited`), for every program the verifier accepts at `release` while the
program's circuit is feasible and a training circuit of more than `Y` MACs with probability at most
`κ + miss(B + 1) + εks + εbind + ∑ ε i j`. -/
theorem RemoteFlockSecure {L : Type*} {E : Type} [DecidableEq L] {α : Type}
    (I : Interaction.{_, v} α (Computation L E)) (F : Frame L) (hw : ResourceAccounting.Hardware L E)
    (d : RegisteredCircuit) {C : Verity.Boolean.Circuit} (P : Partition C d.m) {Reg Dg : Type} [Inhabited Dg]
    (H : List UInt8 → Dg) (enc : Merkle.Enc (List FlockLevel3.GF128) Dg) {mPts : ℕ}
    (plan : Finset (Fin d.m) → Reg → List (TabSpec mPts))
    (tab : (S : Finset (Fin d.m)) → (R : Reg) → Fin d.m → Fin (plan S R).length) (D : SamplingDesign d.m)
    (decode : DecoderB (C := C) (Reg := Reg) plan tab)
    (Xc : (R : Reg) → Cont D Reg (batchedSession H enc plan) R → (Fin C.N → Bool)) {Kr : ℕ} (hK : 1 ≤ Kr)
    (hlow : P.LoweringSoundB plan tab decode) (view : α → Bool × Finset (Fin d.m)) (c k n f ω B : ℕ)
    (x_w : Fin F.n → Fin F.cuts.J → ℕ) (q b o Y : ℝ) (εks εbind κ : ENNReal) (release : α → Prop)
    (work : Fin F.n → Fin F.cuts.J → α → Prop) (amount : Fin F.n → Fin F.cuts.J → α → ℕ)
    (ε : Fin F.n → Fin F.cuts.J → ℝ) (hOn : F.On hw) (hω : 0 < ω) (hq : 0 < q) (hb : 0 < b) (ho : 0 ≤ o)
    (hY : macBound n k ω q b o (unaccountedMacs n k f (F.undeclaredWork hw x_w + B * c) ω q b) ≤ Y)
    (hks : ∀ R τ, ksAvgB (L := D) H enc plan Kr R τ ≤ εks)
    (hbind : (P.analysisB H enc plan tab decode Xc Kr hlow).BindSound fun _ _ => εbind)
    (htie : CommittedComputed I F d (P.analysisB H enc plan tab decode Xc Kr hlow) view)
    (hrel : ∀ Q, Sound (I.run Q) release (fun a => (view a).1 = true) κ)
    (haud : ∀ i j, ComputeAudited I F i j (work i j) (amount i j) (ε i j)) (Q : I.Program) :
    Sound (I.run Q)
      (fun a => (release a ∧ d.n ≤ n ∧ d.𝓘.IsCK d c k) ∧ ∀ i j, work i j a ∧ x_w i j ≤ amount i j a)
      (fun a => I.circuit Q a ∈ WorkWithin hw ∩ Priced ∩ FanInAtMost f →
        I.circuit Q a ∉ TrainingCircuit F k ω q b o Y)
      (κ + (D.miss (B + 1) + εks + εbind) + ∑ i, ∑ j, ENNReal.ofReal (ε i j)) :=
  RemoteReleaseSecure I F hw d D Reg _ _ view c k n f ω B x_w q b o Y εks εbind κ release work amount ε hOn hω hq hb
    ho hY (fun R τ tgt => (P.flock_batched_knowledgeSound H enc plan tab decode Xc hK hlow R τ tgt).trans (hks R τ))
    hbind htie hrel haud Q

/-- Registration and the attester's count at window `(i, j)`, run together. -/
noncomputable abbrev attested {L E : Type*} [DecidableEq L] {α : Type} (F : Frame L) (i : Fin F.n)
    (j : Fin F.cuts.J) (hw : ResourceAccounting.Hardware L E) (cert : Finset L) (registered accept : α → Prop)
    (y : α → ℕ) (δ : ENNReal) : Narrowing α (Computation L E) :=
  Narrowing.all [registration F hw cert registered, countOn F i j hw cert accept y δ]

/-- A computation within the links, in registration's set and the count's, is delivered at most the record. -/
theorem attested_delivered {L E : Type*} [DecidableEq L] {α : Type} (F : Frame L) (i : Fin F.n) (j : Fin F.cuts.J)
    (hw : ResourceAccounting.Hardware L E) (cert : Finset L) (registered accept : α → Prop) (y : α → ℕ)
    (δ : ENNReal) (a : α) {M : Computation L E} (hM : M ∈ DeliveredWithin hw)
    (h : M ∈ (attested F i j hw cert registered accept y δ).enforced a) :
    M ∈ (F.delivered i j).OutsideAtMost Computation.registered (y a) :=
  atMost_subset_outsideAtMost _ _ _ ((deliveredAtMost_eq F i j (y a)).subset
    ((h _ List.mem_cons_self hM i j).trans (le_of_eq (h _ (List.mem_cons_of_mem _ List.mem_cons_self)))))

theorem attested_error {L E : Type*} [DecidableEq L] {α : Type} (F : Frame L) (i : Fin F.n) (j : Fin F.cuts.J)
    (hw : ResourceAccounting.Hardware L E) (cert : Finset L) (registered accept : α → Prop) (y : α → ℕ)
    (δ : ENNReal) : (attested F i j hw cert registered accept y δ).error = δ := by
  simp [attested, Narrowing.all, registration, countOn, Narrowing.attester]

theorem attested_verdict {L E : Type*} [DecidableEq L] {α : Type} (F : Frame L) (i : Fin F.n) (j : Fin F.cuts.J)
    (hw : ResourceAccounting.Hardware L E) (cert : Finset L) (registered accept : α → Prop) (y : α → ℕ)
    (δ : ENNReal) (a : α) (hr : registered a) (ha : accept a) :
    (attested F i j hw cert registered accept y δ).verdict a := fun p hp => by
  rcases List.mem_cons.1 hp with rfl | hp
  · exact hr
  · rw [List.mem_singleton.1 hp]
    exact ha

theorem OnsiteSecure : Guarantees.OnsiteSecure := by
  intro L E _ _ α I F hw cert ω s y q b o Y registered memory network held count ε δ hOn hω hq hb ho hY hreg hmem
    hnet P
  refine (OnsiteNoTraining I F hw (Causal hw ∩ Boolean ∩ HeldWithin hw ∩ DeliveredWithin hw) ω s y q b o Y
    (fun i j => ⟨memory i j, fun a => RegisteredHeldAtLeast F i j (held i j a), ENNReal.ofReal (ε i j)⟩)
    (fun i j => attested F i j hw cert registered (network i j) (count i j) (δ i j))
    (fun i j a => hw.M (F.server i) - held i j a) count hω hq hb ho hY (fun _ hM => hM.1.1)
    (fun i j => MemoryRegisteredRun I F i j (memory i j) (held i j) (ε i j) (hmem i j))
    (fun i j a M hM => MemoryAccounted F hw i j (held i j a) hOn M hM.1.1.2 hM.2)
    (fun i j => Verity.SecurityProofs.Composed I _ fun p hp => by
      rcases List.mem_cons.1 hp with rfl | hp
      · exact hreg
      · rw [List.mem_singleton.1 hp]
        exact hnet i j)
    (fun i j a M hM => attested_delivered F i j hw cert registered (network i j) (count i j) (δ i j) a hM.1.2
      hM.2) P).mono
    (fun a ha i j => ⟨(ha.2 i j).1, attested_verdict F i j hw cert registered (network i j) (count i j) (δ i j) a
      ha.1 (ha.2 i j).2.1, (ha.2 i j).2.2⟩) (fun _ h => h)
    (le_of_eq (Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by rw [attested_error]))

theorem OnsiteWipeSecure : Guarantees.OnsiteWipeSecure := by
  intro L E _ _ α I F hw cert ω s y q b o Y registered memory network count N kc bl qp M Eg κ g prf adv δ hω hq hb
    ho hY hreg hwipe hnet P
  refine (OnsiteNoTraining I F hw (Causal hw ∩ Boolean ∩ DeliveredWithin hw) ω s y q b o Y
    (fun i j => wipe F i j (memory i j) s (Pous.StreamedWipe.bound N kc bl qp M Eg g + adv))
    (fun i j => attested F i j hw cert registered (network i j) (count i j) (δ i j)) (fun _ _ _ => s) count hω hq
    hb ho hY (fun _ hM => hM.1)
    (fun i j => WipeCarried I F i j (memory i j) s N kc bl qp M Eg κ g prf adv (hwipe i j))
    (fun _ _ _ _ hM => hM.2)
    (fun i j => Verity.SecurityProofs.Composed I _ fun p hp => by
      rcases List.mem_cons.1 hp with rfl | hp
      · exact hreg
      · rw [List.mem_singleton.1 hp]
        exact hnet i j)
    (fun i j a M hM => attested_delivered F i j hw cert registered (network i j) (count i j) (δ i j) a hM.1.2
      hM.2) P).mono
    (fun a ha i j => ⟨⟨(ha.2 i j).1, le_rfl⟩, attested_verdict F i j hw cert registered (network i j) (count i j)
      (δ i j) a ha.1 (ha.2 i j).2.1, (ha.2 i j).2.2⟩) (fun _ h => h)
    (le_of_eq (Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by
      rw [attested_error]
      rfl))

theorem OnsiteLogSecure : Guarantees.OnsiteLogSecure := by
  intro α D A log t cuts I hw ω s y q b o Y memory network held count ε δ hends hunit hω hq hb ho hY hmem hnet P
  refine (OnsiteSecure I (Frame.single (Site.ofLog log).developer t cuts) hw (Site.ofLog log).auditors ω s y q b o
    Y _ (fun _ => memory) (fun _ => network) (fun _ => held) (fun _ => count) (fun _ => ε) (fun _ => δ)
    (fun _ => hunit) hω hq hb ho (by rwa [one_mul]) (RegistrationEnters D A log t cuts I hw hends)
    (fun i j => by rw [Fin.eq_zero i]; exact hmem j) (fun i j => by rw [Fin.eq_zero i]; exact hnet j) P).mono
    (fun a ha => ⟨ha.1, fun _ j => ha.2 j⟩) (fun _ h => h) (le_of_eq (Fin.sum_univ_one _))

theorem OnsiteWipeLogSecure : Guarantees.OnsiteWipeLogSecure := by
  intro α D A log t cuts I hw ω s y q b o Y memory network count N kc bl qp M Eg κ g prf adv δ hends hω hq hb ho hY
    hwipe hnet P
  refine (OnsiteWipeSecure I (Frame.single (Site.ofLog log).developer t cuts) hw (Site.ofLog log).auditors ω s y q
    b o Y _ (fun _ => memory) (fun _ => network) (fun _ => count) N kc bl qp M Eg κ g prf adv (fun _ => δ) hω hq hb
    ho (by rwa [one_mul]) (RegistrationEnters D A log t cuts I hw hends)
    (fun i j => by rw [Fin.eq_zero i]; exact hwipe j) (fun i j => by rw [Fin.eq_zero i]; exact hnet j) P).mono
    (fun a ha => ⟨ha.1, fun _ j => ha.2 j⟩) (fun _ h => h) (le_of_eq (Fin.sum_univ_one _))

end Slowdown.SecurityProofs

namespace Slowdown.SecurityProofs.Witness

open Verity ResourceAccounting Slowdown.Security Slowdown.Security.Witness

/-- The run of no coin and no message whose one program computes `served`. -/
abbrev idle : Interaction Unit (Computation Bool Unit) := ⟨.ret (), Unit, fun _ => PUnit.unit, fun _ _ => served⟩

/-- A subprotocol whose set holds `served` enforces it at `idle`. -/
theorem enforces_idle (p : Narrowing Unit (Computation Bool Unit)) (h : served ∈ p.enforced ()) :
    p.Enforces idle := by
  intro P
  simp [Verity.Sound, Interaction.run, Game.against, h]

/-- The subprotocol that accepts every output and whose set is the computations carrying at most the server's
memory across the cut that opens the window. -/
abbrev memoryLimit (i : Fin frame.n) (j : Fin frame.cuts.J) : Narrowing Unit (Computation Bool Unit) :=
  ⟨fun _ => True, fun _ => CarriedAtMost frame i j ((hw 1 1 1).M (frame.server i)), 0⟩

/-- The subprotocol that accepts every output and whose set is the computations delivered at most what the server's
links carry in the window. -/
abbrev linkLimit (i : Fin frame.n) (j : Fin frame.cuts.J) : Narrowing Unit (Computation Bool Unit) :=
  ⟨fun _ => True, fun _ => (frame.delivered i j).OutsideAtMost Computation.registered
    (linkCapacity (hw 1 1 1).ends (hw 1 1 1).β (frame.server i) * frame.len j), 0⟩

/-- **`OnsiteNoTraining`'s honest lemma**: its premises hold together at a run whose circuit is feasible. At
`idle`, on the hardware `hw 1 1 1` over the frame's one window, with the feasible computations `H (hw 1 1 1)` with
every gate holding one bit, `memoryLimit` and `linkLimit` each enforce their set with no error, the amounts
being the server's memory and what its links carry, and `served` is feasible. -/
theorem OnsiteNoTraining_honest :
    H (hw 1 1 1) ∩ Boolean ⊆ Causal (hw 1 1 1) ∩ Boolean ∧
      (∀ i j, (memoryLimit i j).Enforces idle) ∧
      (∀ i j a, H (hw 1 1 1) ∩ Boolean ∩ (memoryLimit i j).enforced a ⊆
        CarriedAtMost frame i j ((hw 1 1 1).M (frame.server i))) ∧
      (∀ i j, (linkLimit i j).Enforces idle) ∧
      (∀ i j a, H (hw 1 1 1) ∩ Boolean ∩ (linkLimit i j).enforced a ⊆
        (frame.delivered i j).OutsideAtMost Computation.registered
          (linkCapacity (hw 1 1 1).ends (hw 1 1 1).β (frame.server i) * frame.len j)) ∧
      served ∈ H (hw 1 1 1) ∩ Boolean := by
  refine ⟨fun M hM => ⟨hM.1.1, hM.2⟩, fun i j => enforces_idle _ ?_, fun _ _ _ _ hM => hM.2,
    fun i j => enforces_idle _ ?_, fun _ _ _ _ hM => hM.2, served_feasible, fun _ => rfl, by decide⟩
  · have h := MemoryAccounted frame (hw 1 1 1) i j 0 (fun _ => Set.mem_univ _) served served_feasible.2.2.1
      (Nat.zero_le _)
    simpa using h
  · exact atMost_subset_outsideAtMost _ _ _ ((Limits (hw 1 1 1) (frame.server i) _ _).2.2 served_feasible.2.2.2)

end Slowdown.SecurityProofs.Witness
