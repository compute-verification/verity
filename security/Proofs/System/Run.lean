module

public import Definitions.System.Run
public import Proofs.Model.Argument
public import Proofs.Model.Circuits
public import Proofs.Model.Resources
public import Proofs.Model.Witness
public import Proofs.System.Proof.Spot
public import Proofs.System.Proof.Recursion
public import Proofs.System.Proof.Flock
public import Proofs.System.Accounting.Network.Count
public import Proofs.System.Accounting.Network.Coverage
public import Proofs.System.Accounting.Compute.Pouw
public import Proofs.System.Accounting.Memory.Pous
public import Proofs.System.Accounting.Memory.Poub
public import Proofs.System.Accounting.Memory.Wipe
public import Proofs.System.Policy.InferenceOnly
public import Proofs.System.Registration

/-!
# A run every subprotocol accepts is not prohibited: the proofs

`RemoteNoTraining` is `Exhausted` at each window's work, with the compute rate its limit (`work_atMost`) and each
window's audit its proof of use (`audit_enforces`); beneath them the stack of the layer for the declared circuit
and the policy on it (`PolicySound`), whose set is the inference blocks but for `B c` gates; and what a training
circuit needs is `TrainingNeedsWork`.

`OnsiteNoTraining` is the argument at each window's two subprotocols at their thresholds, each threshold's set the
feasible computations' bound, with what a training circuit needs outside the registered inputs as its exclusion
(`TrainingNeedsReads`). `OnsitePooledNoTraining` is the argument at memory's one subprotocol and each window's
count: the windows it accounts for are blocks (`ReadsAccountedBut`), the gates of the others, each at most what its
server computes in the window (`window_card_le`), are in none, and `BlocksBounded` excludes the training circuit.

`RemoteSecure` is `RemoteNoTraining` at the proof layer (`ProofsDeclared`) and each window's audit of
work, and `RemoteReleaseSecure` the same at the proof layer behind the release (`ReleaseDeclared`).
`RemoteFlockSecure` is `RemoteSecure` at Flock's session, whose knowledge error Flock's own theorem gives
(`flock_batched_knowledgeSound`), and `RemoteFlockPearlCSecure` that with each window's audit PoUW's at Pearl-C
(`PouwWorkRun`), the threshold its certificate. `RemoteRegisteredSecure` is `RegisteredFirst` at `RemoteSecure` at
each registration.

`OnsiteSecure` is `OnsiteNoTraining` at PoUS's at each window (`registeredHeld`: `MemoryRegisteredRun` where a tick
of the run comes before the window's cut, the premise at a cut at tick 0), which with the hardware's memory bounds
what the server carries (`MemoryAccounted`), and at the attesters' coverage with the attester's count on its links
(`attested`), whose sets together bound what entered (`attested_delivered`). `OnsitePousSecure` is `OnsiteSecure`
with each window's capacity audit PoUS's period, whose error PoUS's own theorem gives under P2's security in the
ring model (`registeredAudited_of_pous`). `OnsitePousPooledSecure` is `OnsitePooledNoTraining` at PoUS's audits
over a period (`PousPooledRun`), whose error is one for the period, and the same coverage and count.
`MemoryNoTraining` is `OnsiteNoTraining` at the two proofs of use, each with its limit: the server's memory
(`MemoryAccounted`) and its links' capacity over the window (`LinksAccounted`). `PoubSecure` is it with no audit
of space, the layer that accepts everything and holds no bit, and each window's audit of bandwidth PoUB's
(`PoubDeliveredRun`).
`OnsiteWipeSecure` is `OnsiteNoTraining` at the wipe's layer at each window (`WipeCarried`), whose set is the
bound itself, and the same coverage and count. `OnsiteLogSecure` and `OnsiteWipeLogSecure` are `OnsiteSecure` and
`OnsiteWipeSecure` at the frame of one server, with the coverage's layer the log's (`CoverageEnters`).

The premises of each hold together at a run of no coin whose circuit is feasible: `RemoteNoTraining`'s at the toy
matmul's run, declared and computed gate for gate (`RemoteNoTraining_honest`), and `OnsiteNoTraining`'s at the
model's witness run (`OnsiteNoTraining_honest`), where the server's memory bounds what it carries
(`MemoryAccounted`) and its link what is delivered (`Limits`). The two deployments' own witnesses are
`Proofs.System.Run.Witness`.
-/

@[expose] public section

namespace Verity.SecurityProofs

open Verity Verity.Security

universe v

theorem RemoteNoTraining : Guarantees.RemoteNoTraining := by
  classical
  intro L E _ α I F hw c k n f ω B x_w q b o Y declared proofs audit amount hOn hω hq hb ho hY hproofs htie haud hsub
    P
  let pol : Layer α (Computation L E) := policy F c k n B declared
  have hstack : (Layer.all [proofs, pol]).Enforces I :=
    (PolicySound I F c k n B declared proofs htie).snoc
      (Verity.SecurityProofs.enforces_all I [proofs] fun p hp => by rw [List.mem_singleton.1 hp]; exact hproofs)
  have hpol : pol ∈ [proofs, pol] := List.mem_cons_of_mem _ List.mem_cons_self
  have hlim : ∀ (a : α) (w : Fin F.n × Fin F.cuts.J),
      (WorkWithin hw ∩ Priced ∩ FanInAtMost f) ∩ (Layer.all [proofs, pol]).enforced a ⊆
        (F.work w.1 w.2).AtMost (hw.compute (F.server w.1) * F.len w.2) := fun a w M hM =>
    work_atMost hw (hOn w.1) (F.cuts.τ w.2.castSucc) (F.cuts.τ w.2.succ) hM.1.1.1
  have hneed : ∀ a, Needs (fun w : Fin F.n × Fin F.cuts.J => F.work w.1 w.2) (fun _ => Computation.declared)
      (fun w => hw.compute (F.server w.1) * F.len w.2 - x_w w.1 w.2)
      ((WorkWithin hw ∩ Priced ∩ FanInAtMost f) ∩ (Layer.all [proofs, pol]).enforced a)
      (TrainingCircuit F k ω q b o Y) := fun a =>
    Needs.mono (TrainingNeedsWork F c k n f ω (B * c) (fun i j => hw.compute (F.server i) * F.len j - x_w i j) q b
      o Y hω hq hb ho hY) (fun _ => le_rfl) fun M hM => ⟨⟨hM.1.1.2, hM.1.2⟩, hM.2 pol hpol⟩
  have herr : ([proofs, pol].map (·.error)).sum + ∑ w : Fin F.n × Fin F.cuts.J, (audit w.1 w.2).error =
      proofs.error + ∑ i, ∑ j, (audit i j).error := by
    rw [Fintype.sum_prod_type]
    simp [pol, policy]
  refine (Exhausted I [proofs, pol] (fun w : Fin F.n × Fin F.cuts.J => F.work w.1 w.2)
    (fun _ => Computation.declared) (fun w => (audit w.1 w.2).verdict) (fun w => amount w.1 w.2)
    (fun w => (audit w.1 w.2).error) (fun w => hw.compute (F.server w.1) * F.len w.2) (fun w => x_w w.1 w.2)
    (WorkWithin hw ∩ Priced ∩ FanInAtMost f) (fun _ => TrainingCircuit F k ω q b o Y) hlim hstack
    (fun w => audit_enforces I (audit w.1 w.2) (F.work w.1 w.2) Computation.declared (amount w.1 w.2)
      (haud w.1 w.2) fun a => (hsub w.1 w.2 a).trans (workAtLeast_eq F w.1 w.2 _).subset)
    hneed P).mono (fun a ha => ⟨fun p hp => ?_, fun w => ha.2 w.1 w.2⟩) (fun _ h => h) herr.le
  rcases List.mem_cons.1 hp with rfl | hp
  · exact ha.1.1
  · rw [List.mem_singleton.1 hp]
    exact ha.1.2

theorem OnsiteNoTraining : Guarantees.OnsiteNoTraining := by
  classical
  intro L E _ α I F hw H ω s y q b o Y memory network kept count hω hq hb ho hY hH hmem hmsub hnet hnsub P
  let tm : Fin F.n × Fin F.cuts.J → Layer α (Computation L E) := fun w =>
    (memory w.1 w.2).threshold (fun a => kept w.1 w.2 a ≤ s) {M | M ∈ H → M ∈ CarriedAtMost F w.1 w.2 s}
  let tn : Fin F.n × Fin F.cuts.J → Layer α (Computation L E) := fun w =>
    (network w.1 w.2).threshold (fun a => count w.1 w.2 a ≤ y)
      {M | M ∈ H → M ∈ (F.delivered w.1 w.2).OutsideAtMost Computation.registered y}
  let ps : List (Layer α (Computation L E)) := Finset.univ.toList.map tm ++ Finset.univ.toList.map tn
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
  have herr : (Layer.all ps).error = ∑ i, ∑ j, ((memory i j).error + (network i j).error) := by
    change ((Finset.univ.toList.map tm ++ Finset.univ.toList.map tn).map (·.error)).sum = _
    rw [List.map_append, List.sum_append, List.map_map, List.map_map, Finset.sum_map_toList,
      Finset.sum_map_toList, ← Finset.sum_add_distrib, Fintype.sum_prod_type]
    simp [tm, tn, Layer.threshold]
  have hex : ∀ a, ∀ M ∈ (Layer.all ps).enforced a, M ∈ H → M ∉ TrainingCircuit F (s + y) ω q b o Y :=
    fun a M hM hM' hT => by
    obtain ⟨k, hk⟩ := TrainingNeedsReads F hw ω s y q b o Y hω hq hb ho hY M ⟨hH hM', hT⟩
    rcases k with w | w
    · exact hk ((carriedAtMost_eq F w.1 w.2 s).subset (hM _ (htm w) hM'))
    · exact hk (hM _ (htn w) hM')
  refine (Verity.SecurityProofs.Argument I (Layer.all ps) H
    (fun _ => TrainingCircuit F (s + y) ω q b o Y) (Verity.SecurityProofs.enforces_all I ps henf) hex P).mono
    (fun a ha p hp => ?_) (fun _ h => h) herr.le
  rcases List.mem_append.1 hp with hp | hp
  · obtain ⟨w, -, rfl⟩ := List.mem_map.1 hp
    exact (ha w.1 w.2).1
  · obtain ⟨w, -, rfl⟩ := List.mem_map.1 hp
    exact (ha w.1 w.2).2

theorem OnsitePooledNoTraining : Guarantees.OnsitePooledNoTraining := by
  classical
  intro L E _ α I F hw H f ω s y m W q b o Y memory network count hOn hω hq hb ho hW hY hH hmem hmsub hnet hnsub P
  let tn : Fin F.n × Fin F.cuts.J → Layer α (Computation L E) := fun w =>
    (network w.1 w.2).threshold (fun a => count w.1 w.2 a ≤ y)
      {M | M ∈ H → M ∈ (F.delivered w.1 w.2).OutsideAtMost Computation.registered y}
  let ps : List (Layer α (Computation L E)) := memory :: Finset.univ.toList.map tn
  have htn : ∀ w, tn w ∈ ps := fun w =>
    List.mem_cons_of_mem _ (List.mem_map.2 ⟨w, Finset.mem_toList.2 (Finset.mem_univ w), rfl⟩)
  have henf : ∀ p ∈ ps, p.Enforces I := by
    intro p hp
    rcases List.mem_cons.1 hp with rfl | hp
    · exact hmem
    · obtain ⟨w, -, rfl⟩ := List.mem_map.1 hp
      exact Verity.SecurityProofs.Thresholded I (network w.1 w.2) _ _ (hnet w.1 w.2) fun a ha M hM hM' =>
        (hnsub w.1 w.2 a ⟨hM', hM⟩).trans ha
  have herr : (Layer.all ps).error = memory.error + ∑ i, ∑ j, (network i j).error := by
    change ((memory :: Finset.univ.toList.map tn).map (·.error)).sum = _
    rw [List.map_cons, List.sum_cons, List.map_map, Finset.sum_map_toList, Fintype.sum_prod_type]
    simp [tn, Layer.threshold]
  have hex : ∀ a, ∀ M ∈ (Layer.all ps).enforced a, M ∈ H → M ∉ TrainingCircuit F (s + y) ω q b o Y :=
    fun a M hM hM' hT => by
    obtain ⟨⟨⟨⟨hC, hB⟩, hWk⟩, hPr⟩, hf⟩ := hH hM'
    obtain ⟨bad, hbad, hc⟩ := hmsub a ⟨hM', hM memory List.mem_cons_self⟩
    exact BlocksBounded F _ _ f (m * W) ω q b o Y hω hq hb ho hY M
      (inBlocks_mono F (Nat.mul_le_mul_right W hbad) (ReadsAccountedBut F hw s y W bad M hC hB hc
        (fun i j _ => hM _ (htn (i, j)) hM') fun i j _ => (window_card_le F hw hOn hWk hPr i j).trans (hW i j)))
      hf hT
  refine (Verity.SecurityProofs.Argument I (Layer.all ps) H
    (fun _ => TrainingCircuit F (s + y) ω q b o Y) (Verity.SecurityProofs.enforces_all I ps henf) hex P).mono
    (fun a ha p hp => ?_) (fun _ h => h) herr.le
  rcases List.mem_cons.1 hp with rfl | hp
  · exact ha.1
  · obtain ⟨w, -, rfl⟩ := List.mem_map.1 hp
    exact ha.2 w.1 w.2

theorem MemoryNoTraining : Guarantees.MemoryNoTraining := by
  intro L E _ _ α I F hw ω s y q b o Y space bandwidth held read hOn hω hq hb ho hY hspace hheld hband hread P
  exact OnsiteNoTraining I F hw (Causal hw ∩ Boolean ∩ HeldWithin hw ∩ DeliveredWithin hw) ω s y q b o Y space
    bandwidth (fun i j a => hw.M (F.server i) - held i j a)
    (fun i j a => ResourceAccounting.linkCapacity hw.ends hw.β (F.server i) * F.len j - read i j a) hω hq hb ho hY
    (fun _ hM => hM.1.1) hspace
    (fun i j a M hM => MemoryAccounted F hw i j (held i j a) hOn M hM.1.1.2 (hheld i j a hM.2)) hband
    (fun i j a M hM => LinksAccounted F hw i j (read i j a) M hM.1.2 (hread i j a hM.2)) P

theorem RemoteSecure : Guarantees.RemoteSecure := by
  intro L E _ α I F hw d D Reg session A view c k n f ω B x_w q b o Y εks εbind audit amount hOn hω hq hb ho hY hks
    hbind htie haud hsub P
  exact RemoteNoTraining I F hw c k n f ω B x_w q b o Y (fun _ => d) (proofs F d D view B εks εbind) audit amount
    hOn hω hq hb ho hY (ProofsDeclared I F d D Reg session A view B εks εbind hks hbind htie) (fun _ => subset_rfl)
    haud hsub P

theorem RemoteRegisteredSecure : Guarantees.RemoteRegisteredSecure := by
  intro L E _ α Θ I ok F hw d D Reg session A view c k n f ω B x_w q b o Y μ εks εbind audit amount hOn hω hq hb ho
    hY h hsub
  exact Verity.SecurityProofs.RegisteredFirst I ok
    (fun θ => ⟨fun a => ((view θ a).1 = true ∧ CompliesNested c k n (d θ)) ∧
        ∀ i j, (audit i j).verdict a ∧ x_w i j ≤ amount i j a,
      fun _ => {M | M ∈ WorkWithin hw ∩ Priced ∩ FanInAtMost f → M ∉ TrainingCircuit F k ω q b o Y},
      (D θ).miss (B + 1) + εks + εbind + ∑ i, ∑ j, (audit i j).error⟩) _
    (fun θ hθ => RemoteSecure (I θ) F hw (d θ) (D θ) (Reg θ) (session θ) (A θ) (view θ) c k n f ω B x_w q b o Y εks
      εbind audit amount hOn hω hq hb ho hY (h θ hθ).2.1 (h θ hθ).2.2.1 (h θ hθ).2.2.2.1 (h θ hθ).2.2.2.2 hsub)
    (fun θ hθ => add_le_add_left (add_le_add_left (add_le_add_left (h θ hθ).1 _) _) _)

theorem RemoteReleaseSecure : Guarantees.RemoteReleaseSecure := by
  intro L E _ α I F hw d D Reg session A view c k n f ω B x_w q b o Y εks εbind κ release audit amount hOn hω hq hb
    ho hY hks hbind htie hrel haud hsub P
  exact RemoteNoTraining I F hw c k n f ω B x_w q b o Y (fun _ => d)
    ((proofs F d D view B εks εbind).behind release κ) audit amount hOn hω hq hb ho hY
    (ReleaseDeclared I F d D view B εks εbind κ release hrel
      (ProofsDeclared I F d D Reg session A view B εks εbind hks hbind htie)) (fun _ => subset_rfl) haud hsub P

open Spot.Sampling Spot.Sampling.Partition FlockSoundness InferenceOnly in
/-- **The remote deployment at Flock: an accepted run is no training circuit.** `RemoteSecure` at Flock's audit
(`FlockDeclared`): the sample is proved in one Flock session of the tables `plan` gives, and Flock's own theorem
gives the knowledge error. Where Flock's knowledge term over `Kr` reruns is at most `εks` and the binding error at
most `εbind`, from every state of the developer, what the audit commits is what the machines computed
(`CommittedComputed`), and each window's audit enforces the work its amount reads, for every program the verifier
accepts while the program's circuit is feasible and a training circuit of more than `Y` MACs with probability at
most `miss(B + 1) + εks + εbind` and the audits' errors added. -/
theorem RemoteFlockSecure {L : Type*} {E : Type} [DecidableEq L] {α : Type}
    (I : Interaction.{_, v} α (Computation L E)) (F : Frame L) (hw : ResourceAccounting.Hardware L E)
    (d : RegisteredCircuit) {C : Verity.Boolean.Circuit} (P : Spot.Sampling.Partition C d.m) {Reg Dg : Type}
    [Inhabited Dg] (H : List UInt8 → Dg) (enc : Merkle.Enc (List FlockLevel3.GF128) Dg) {mPts : ℕ}
    (plan : Finset (Fin d.m) → Reg → List (TabSpec mPts))
    (tab : (S : Finset (Fin d.m)) → (R : Reg) → Fin d.m → Fin (plan S R).length) (D : Spot.Sampling.SamplingDesign d.m)
    (decode : DecoderB (C := C) (Reg := Reg) plan tab)
    (Xc : (R : Reg) → Cont D Reg (batchedSession H enc plan) R → (Fin C.N → Bool)) {Kr : ℕ} (hK : 1 ≤ Kr)
    (hlow : P.LoweringSoundB plan tab decode) (view : α → Bool × Finset (Fin d.m)) (c k n f ω B : ℕ)
    (x_w : Fin F.n → Fin F.cuts.J → ℕ) (q b o Y : ℝ) (εks εbind : ENNReal)
    (audit : Fin F.n → Fin F.cuts.J → Layer α (Computation L E)) (amount : Fin F.n → Fin F.cuts.J → α → ℕ)
    (hOn : F.On hw) (hω : 0 < ω) (hq : 0 < q) (hb : 0 < b) (ho : 0 ≤ o)
    (hY : macBound n k ω q b o (unaccountedMacs n k f (F.undeclaredWork hw x_w + B * c) ω q b) ≤ Y)
    (hks : ∀ R τ, ksAvgB (L := D) H enc plan Kr R τ ≤ εks)
    (hbind : (P.analysisB H enc plan tab decode Xc Kr hlow).BindSound fun _ _ => εbind)
    (htie : CommittedComputed I F d (P.analysisB H enc plan tab decode Xc Kr hlow) view)
    (haud : ∀ i j, (audit i j).Enforces I)
    (hsub : ∀ i j a, (audit i j).enforced a ⊆ WorkAtLeast F i j (amount i j a)) (Q : I.Program) :
    Sound (I.run Q)
      (fun a => ((view a).1 = true ∧ CompliesNested c k n d) ∧
        ∀ i j, (audit i j).verdict a ∧ x_w i j ≤ amount i j a)
      (fun a => I.circuit Q a ∈ WorkWithin hw ∩ Priced ∩ FanInAtMost f →
        I.circuit Q a ∉ TrainingCircuit F k ω q b o Y)
      (D.miss (B + 1) + εks + εbind + ∑ i, ∑ j, (audit i j).error) :=
  RemoteSecure I F hw d D Reg _ _ view c k n f ω B x_w q b o Y εks εbind audit amount hOn hω hq hb ho hY
    (fun R τ tgt => (P.flock_batched_knowledgeSound H enc plan tab decode Xc hK hlow R τ tgt).trans (hks R τ))
    hbind htie haud hsub Q

open Spot.Sampling Spot.Sampling.Partition FlockSoundness InferenceOnly ResourceAccounting in
/-- **The remote deployment at Flock and Pearl-C: an accepted run is no training circuit.**
`RemoteFlockSecure` with each window's audit Pearl-C's (`PouwWorkRun`): on a cost model `CM` of nonnegative cost
with the gap property per coin at gap `g` and failure `δ`, window `(i, j)`'s audit has `t i j` tickets weighted by
`w i j` on a workload `U i j` in the domain whose reference work is `κw (w i j)`, and what Pearl-C charges the
declared gates did at the window (`PearlCAudited`), within `qo i j` oracle calls, at most `2^64`. The threshold at
a window is Pearl-C's certificate there, `⌈(1 − g) (1 − ε_s) ∑ W_ref⌉`, and each audit's error is Pearl-C's own:
for every program the verifier accepts at the audit's verdict and at each window's verdict `work i j`, while the
program's circuit is feasible and a training circuit of more than `Y` MACs, with probability at most
`miss(B + 1) + εks + εbind + ∑ ((1 − ε_s)^t + δ(qo, N))`. -/
theorem RemoteFlockPearlCSecure {L : Type*} {E : Type} [DecidableEq L] {α : Type}
    (I : Interaction.{_, v} α (Computation L E)) (F : Frame L) (hw : ResourceAccounting.Hardware L E)
    (d : RegisteredCircuit) {C : Verity.Boolean.Circuit} (P : Spot.Sampling.Partition C d.m) {Reg Dg : Type}
    [Inhabited Dg] (H : List UInt8 → Dg) (enc : Merkle.Enc (List FlockLevel3.GF128) Dg) {mPts : ℕ}
    (plan : Finset (Fin d.m) → Reg → List (TabSpec mPts))
    (tab : (S : Finset (Fin d.m)) → (R : Reg) → Fin d.m → Fin (plan S R).length) (D : Spot.Sampling.SamplingDesign d.m)
    (decode : DecoderB (C := C) (Reg := Reg) plan tab)
    (Xc : (R : Reg) → Cont D Reg (batchedSession H enc plan) R → (Fin C.N → Bool)) {Kr : ℕ} (hK : 1 ≤ Kr)
    (hlow : P.LoweringSoundB plan tab decode) (view : α → Bool × Finset (Fin d.m)) (c k n f ω B : ℕ)
    (q b o Y : ℝ) (εks εbind : ENNReal) (work : Fin F.n → Fin F.cuts.J → α → Prop)
    {Qo Ro So : Type} [Fintype Qo] [DecidableEq Qo] [Fintype Ro] [Fintype So]
    (CM : Pouw.PearlC.CostModel Qo Ro So)
    (hnn : ∀ (prog : CM.Prog) (Ho : Qo → Ro) (U : Pouw.PearlC.Workload) (act : ℕ → Pouw.PearlC.Codes)
      (σ : Pouw.PearlC.State) (s : So), 0 ≤ CM.cost prog Ho U act σ s)
    (prot : Pouw.PearlC.Protocol Qo Ro So) (Dom : Pouw.PearlC.Layout → Prop) (g : ℝ) (δ : ℕ → ℕ → ℝ) (hg : g < 1)
    (hG : Pouw.PearlC.GGapPerCoin CM prot Dom g δ) (U : Fin F.n → Fin F.cuts.J → Pouw.PearlC.Workload)
    (hU : ∀ i j, (U i j).InDomain prot Dom) (w : Fin F.n → Fin F.cuts.J → ℕ → ℕ) (κw : ℝ) (hκ : 0 ≤ κw)
    (hw' : ∀ i j, ∀ u < (U i j).layout.N, prot.Wref (U i j).layout u = κw * w i j u)
    (t : Fin F.n → Fin F.cuts.J → ℕ) (εs : ℝ) (hεs : εs ≤ 1)
    [∀ i j, Nonempty (PearlCCoins Qo Ro So (U i j) (w i j) (t i j))] (qo : Fin F.n → Fin F.cuts.J → ℕ)
    (hqo : ∀ i j, qo i j ≤ 2 ^ 64) (hOn : F.On hw) (hω : 0 < ω) (hq : 0 < q) (hb : 0 < b) (ho : 0 ≤ o)
    (hY : macBound n k ω q b o (unaccountedMacs n k f (F.undeclaredWork hw (fun i j =>
      ⌈(1 - g) * (1 - εs) * ∑ u ∈ Finset.range (U i j).layout.N, prot.Wref (U i j).layout u⌉₊) + B * c) ω q b) ≤ Y)
    (hks : ∀ R τ, ksAvgB (L := D) H enc plan Kr R τ ≤ εks)
    (hbind : (P.analysisB H enc plan tab decode Xc Kr hlow).BindSound fun _ _ => εbind)
    (htie : CommittedComputed I F d (P.analysisB H enc plan tab decode Xc Kr hlow) view)
    (haud : ∀ i j, PearlCAudited I F i j CM prot (U i j) (w i j) (t i j) (work i j) (qo i j)) (Q : I.Program) :
    Sound (I.run Q) (fun a => ((view a).1 = true ∧ CompliesNested c k n d) ∧ ∀ i j, work i j a)
      (fun a => I.circuit Q a ∈ WorkWithin hw ∩ Priced ∩ FanInAtMost f →
        I.circuit Q a ∉ TrainingCircuit F k ω q b o Y)
      (D.miss (B + 1) + εks + εbind +
        ∑ i, ∑ j, ENNReal.ofReal ((1 - εs) ^ t i j + δ (qo i j) (U i j).layout.N)) :=
  (RemoteFlockSecure I F hw d P H enc plan tab D decode Xc hK hlow view c k n f ω B _ q b o Y εks εbind
    (fun i j => worked F i j (work i j)
      ⌈(1 - g) * (1 - εs) * ∑ u ∈ Finset.range (U i j).layout.N, prot.Wref (U i j).layout u⌉₊
      (ENNReal.ofReal ((1 - εs) ^ t i j + δ (qo i j) (U i j).layout.N)))
    (fun i j _ => ⌈(1 - g) * (1 - εs) * ∑ u ∈ Finset.range (U i j).layout.N, prot.Wref (U i j).layout u⌉₊)
    hOn hω hq hb ho hY hks hbind htie
    (fun i j => PouwWorkRun Qo Ro So CM hnn prot Dom g δ hg hG (U i j) (hU i j) (w i j) κw hκ (hw' i j) (t i j) εs
      hεs I F i j (work i j) (qo i j) (hqo i j) (haud i j)) (fun _ _ _ => subset_rfl) Q).mono
    (fun _ h => ⟨h.1, fun i j => ⟨h.2 i j, le_rfl⟩⟩) (fun _ h => h) le_rfl

/-- The attesters' coverage and the attester's count at window `(i, j)`, run together. -/
noncomputable abbrev attested {L E : Type*} [DecidableEq L] {α : Type} (F : Frame L) (i : Fin F.n)
    (j : Fin F.cuts.J) (hw : ResourceAccounting.Hardware L E) (cert : Finset L) (covered accept : α → Prop)
    (y : α → ℕ) (δ : ENNReal) : Layer α (Computation L E) :=
  Layer.all [coverage F hw cert covered, countOn F i j hw cert accept y δ]

/-- A computation within the links, in the coverage's set and the count's, is delivered at most the record. -/
theorem attested_delivered {L E : Type*} [DecidableEq L] {α : Type} (F : Frame L) (i : Fin F.n) (j : Fin F.cuts.J)
    (hw : ResourceAccounting.Hardware L E) (cert : Finset L) (covered accept : α → Prop) (y : α → ℕ)
    (δ : ENNReal) (a : α) {M : Computation L E} (hM : M ∈ DeliveredWithin hw)
    (h : M ∈ (attested F i j hw cert covered accept y δ).enforced a) :
    M ∈ (F.delivered i j).OutsideAtMost Computation.registered (y a) :=
  atMost_subset_outsideAtMost _ _ _ ((deliveredAtMost_eq F i j (y a)).subset
    ((h _ List.mem_cons_self hM i j).trans (le_of_eq (h _ (List.mem_cons_of_mem _ List.mem_cons_self)))))

theorem attested_error {L E : Type*} [DecidableEq L] {α : Type} (F : Frame L) (i : Fin F.n) (j : Fin F.cuts.J)
    (hw : ResourceAccounting.Hardware L E) (cert : Finset L) (covered accept : α → Prop) (y : α → ℕ)
    (δ : ENNReal) : (attested F i j hw cert covered accept y δ).error = δ := by
  simp [attested, Layer.all, coverage, countOn, Layer.attester]

theorem attested_verdict {L E : Type*} [DecidableEq L] {α : Type} (F : Frame L) (i : Fin F.n) (j : Fin F.cuts.J)
    (hw : ResourceAccounting.Hardware L E) (cert : Finset L) (covered accept : α → Prop) (y : α → ℕ)
    (δ : ENNReal) (a : α) (hr : covered a) (ha : accept a) :
    (attested F i j hw cert covered accept y δ).verdict a := fun p hp => by
  rcases List.mem_cons.1 hp with rfl | hp
  · exact hr
  · rw [List.mem_singleton.1 hp]
    exact ha

theorem OnsiteSecure : Guarantees.OnsiteSecure := by
  intro L E _ _ α I F hw cert ω s y q b o Y covered memory network held count ε δ hOn hω hq hb ho hY hreg hmem
    hnet P
  refine (OnsiteNoTraining I F hw (Causal hw ∩ Boolean ∩ HeldWithin hw ∩ DeliveredWithin hw) ω s y q b o Y
    (fun i j => registeredHeld F i j (memory i j) (held i j) (ENNReal.ofReal (ε i j)))
    (fun i j => attested F i j hw cert covered (network i j) (count i j) (δ i j))
    (fun i j a => hw.M (F.server i) - held i j a) count hω hq hb ho hY (fun _ hM => hM.1.1)
    (fun i j => (Nat.eq_zero_or_pos (F.cuts.τ j.castSucc)).elim (hmem i j).2 fun h =>
      MemoryRegisteredRun I F i j (memory i j) (held i j) (ε i j) ((hmem i j).1 h))
    (fun i j a M hM => MemoryAccounted F hw i j (held i j a) hOn M hM.1.1.2 hM.2)
    (fun i j => Verity.SecurityProofs.enforces_all I _ fun p hp => by
      rcases List.mem_cons.1 hp with rfl | hp
      · exact hreg
      · rw [List.mem_singleton.1 hp]
        exact hnet i j)
    (fun i j a M hM => attested_delivered F i j hw cert covered (network i j) (count i j) (δ i j) a hM.1.2
      hM.2) P).mono
    (fun a ha i j => ⟨(ha.2 i j).1, attested_verdict F i j hw cert covered (network i j) (count i j) (δ i j) a
      ha.1 (ha.2 i j).2.1, (ha.2 i j).2.2⟩) (fun _ h => h)
    (le_of_eq (Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by
      rw [attested_error]
      rfl))

open scoped ENNReal in
/-- **The on-site deployment at PoUS: an accepted run is no training circuit.** `OnsiteSecure` with each window's
audit PoUS's period: under P2's security in the ring model at `(D, K, R)`, at the cut that opens each window the
registered inputs held are PoUS's audit of the machines (`PousRegisteredHeldAudited`). Each audit's error is PoUS's
own, in place of a per-run guarantee taken as a premise: for every program the verifier accepts while the program's
circuit is feasible and a `(s + y, q, ω, b)`-training circuit of more than `Y` MACs with probability at most
`∑ (δ_PoUS + ε_max + δ i j)`. -/
theorem OnsitePousSecure {L : Type*} {E : Type} [Fintype E] [DecidableEq L] {α : Type}
    (I : Interaction.{_, v} α (Computation L E)) (F : Frame L) (hw : ResourceAccounting.Hardware L E)
    (cert : Finset L) (ω s y : ℕ) (q b o Y : ℝ) (covered : α → Prop)
    (memory network : Fin F.n → Fin F.cuts.J → α → Prop) (held count : Fin F.n → Fin F.cuts.J → α → ℕ)
    (δ : Fin F.n → Fin F.cuts.J → ℝ≥0∞) (D K R : ℕ) (hP : Pous.P2.Assumptions.P2RingAuditSecure D K R)
    (hOn : F.On hw) (hω : 0 < ω) (hq : 0 < q) (hb : 0 < b) (ho : 0 ≤ o)
    (hY : macBound (F.n * F.cuts.J) (s + y) ω q b o 0 ≤ Y) (hreg : (coverage F hw cert covered).Enforces I)
    (hmem : ∀ i j, PousRegisteredHeldAudited I F i j D K R (memory i j) (held i j))
    (hnet : ∀ i j, (countOn F i j hw cert (network i j) (count i j) (δ i j)).Enforces I) (P : I.Program) :
    Sound (I.run P)
      (fun a => covered a ∧
        ∀ i j, (memory i j a ∧ hw.M (F.server i) - held i j a ≤ s) ∧ network i j a ∧ count i j a ≤ y)
      (fun a => I.circuit P a ∈ Causal hw ∩ Boolean ∩ HeldWithin hw ∩ DeliveredWithin hw →
        I.circuit P a ∉ TrainingCircuit F (s + y) ω q b o Y)
      (∑ i, ∑ j, (ENNReal.ofReal ((Pous.Params.δ : ℝ) + Pous.Params.εMax.toReal) + δ i j)) :=
  OnsiteSecure I F hw cert ω s y q b o Y covered memory network held count
    (fun _ _ => (Pous.Params.δ : ℝ) + Pous.Params.εMax.toReal) δ hOn hω hq hb ho hY hreg
    (fun i j => ⟨fun h => registeredAudited_of_pous hP ((hmem i j).1 h), (hmem i j).2⟩) hnet P

open scoped ENNReal in
/-- **The on-site deployment at PoUS over a period: an accepted run is no training circuit.** The subprotocols
are PoUS's audits over a period of `U` sessions (`PousPooledAudited`), session `u` at the cut that opens window
`w u`, and at each window the network attester, with the attesters' coverage of the wires. Under P2's security in
the ring model at `(D, K, R)`, with `M` meeting the count at `δ'` (`CountMeets`), the server's memory less the
certificate at most `s` and each window's gates at most `W`: for every program the verifier accepts, each count at
most `y`, while the program's circuit is feasible, within the compute rate, every computed gate using a unit and
reading at most `f` gates, and is a `(s + y, q, ω, b)`-training circuit of more than `Y` MACs, with probability at
most `δ' + ∑ δ i j`. PoUS's error is `δ'`, once for the period; the windows no session audits and `M − 1` more are
charged whole, `W` gates each, in `Y`. -/
theorem OnsitePousPooledSecure {L : Type*} {E : Type} [Fintype E] [DecidableEq L] {α : Type}
    (I : Interaction.{_, v} α (Computation L E)) (F : Frame L) (hw : ResourceAccounting.Hardware L E)
    (cert : Finset L) (f ω s y W : ℕ) (q b o Y : ℝ) (covered memory : α → Prop)
    (network : Fin F.n → Fin F.cuts.J → α → Prop) (count : Fin F.n → Fin F.cuts.J → α → ℕ)
    (δ : Fin F.n → Fin F.cuts.J → ℝ≥0∞) (D K R U M : ℕ) (w : Fin U → Fin F.n × Fin F.cuts.J) (S δ' z : ℝ)
    (hP : Pous.P2.Assumptions.P2RingAuditSecure D K R) (hOn : F.On hw) (hω : 0 < ω) (hq : 0 < q) (hb : 0 < b)
    (ho : 0 ≤ o) (hW : ∀ i j, hw.compute (F.server i) * F.len j ≤ W) (hs : ∀ i, hw.M (F.server i) - ⌈S⌉₊ ≤ s)
    (hz : 1 < z) (hδ' : 0 < δ') (hM : Pous.Period.CountMeets U M δ' z)
    (hY : macBound (F.n * F.cuts.J) (s + y) ω q b o (unaccountedMacs (F.n * F.cuts.J) (s + y) f
      (((Finset.univ \ Finset.univ.image w).card + (M - 1)) * W) ω q b) ≤ Y)
    (hreg : (coverage F hw cert covered).Enforces I) (hmem : PousPooledAudited I F D K R U w S memory)
    (hnet : ∀ i j, (countOn F i j hw cert (network i j) (count i j) (δ i j)).Enforces I) (P : I.Program) :
    Sound (I.run P) (fun a => covered a ∧ memory a ∧ ∀ i j, network i j a ∧ count i j a ≤ y)
      (fun a => I.circuit P a ∈ Causal hw ∩ Boolean ∩ HeldWithin hw ∩ DeliveredWithin hw ∩ WorkWithin hw ∩ Priced ∩
          FanInAtMost f → I.circuit P a ∉ TrainingCircuit F (s + y) ω q b o Y)
      (ENNReal.ofReal δ' + ∑ i, ∑ j, δ i j) := by
  refine (OnsitePooledNoTraining I F hw
    (Causal hw ∩ Boolean ∩ HeldWithin hw ∩ DeliveredWithin hw ∩ WorkWithin hw ∩ Priced ∩ FanInAtMost f) f ω s y _ W
    q b o Y ⟨memory, fun _ => RegisteredHeldAtLeastBut F ⌈S⌉₊ _, ENNReal.ofReal δ'⟩
    (fun i j => attested F i j hw cert covered (network i j) (count i j) (δ i j)) count hOn hω hq hb ho hW hY
    (fun _ hM => ⟨⟨⟨hM.1.1.1.1.1, hM.1.1.2⟩, hM.1.2⟩, hM.2⟩)
    (PousPooledRun I F D K R U M w S δ' z memory hP hz hδ' hM hmem) (fun a M hM => ?_)
    (fun i j => Verity.SecurityProofs.enforces_all I _ fun p hp => by
      rcases List.mem_cons.1 hp with rfl | hp
      · exact hreg
      · rw [List.mem_singleton.1 hp]
        exact hnet i j)
    (fun i j a M hM => attested_delivered F i j hw cert covered (network i j) (count i j) (δ i j) a
      hM.1.1.1.1.2 hM.2) P).mono
    (fun a ha => ⟨ha.2.1, fun i j => ⟨attested_verdict F i j hw cert covered (network i j) (count i j) (δ i j) a
      ha.1 (ha.2.2 i j).1, (ha.2.2 i j).2⟩⟩) (fun _ h => h) (le_of_eq (by simp only [attested_error]))
  obtain ⟨bad, hbad, hheld⟩ := hM.2
  exact ⟨bad, hbad, fun i j hij =>
    (show M.carries F i j M.registeredᶜ ≤ _ from MemoryAccounted F hw i j ⌈S⌉₊ hOn M hM.1.1.1.1.1.2
      (hheld i j hij)).trans (hs i)⟩

open scoped ENNReal in
theorem PoubSecure : Guarantees.PoubSecure := by
  intro L E _ _ α I F hw ω s y q b o Y bandwidth N bl h St c G qo t kb lam _ hOn hω hq hb ho hY hs hy htie P
  exact (MemoryNoTraining I F hw ω s y q b o Y (fun _ _ => ⟨fun _ => True, fun _ => Set.univ, 0⟩)
    (fun i j => delivered F i j (bandwidth i j) (kb * bl - St - c - G * bl - lam)
      ((((kb - 1 : ℕ) : ℝ≥0∞) / N) ^ t + (t : ℝ≥0∞) / 2 ^ h + (qo.choose kb : ℝ≥0∞) / 2 ^ lam))
    (fun _ _ _ => 0) (fun _ _ _ => kb * bl - St - c - G * bl - lam) hOn hω hq hb ho hY
    (fun _ _ _ => Verity.sound_of_imp _ fun _ _ => Set.mem_univ _)
    (fun i j _ M _ => Nat.zero_le (M.holds F i j M.registered))
    (fun i j => PoubDeliveredRun N bl h St c G qo t kb lam I F i j (bandwidth i j) (htie i j))
    (fun _ _ _ => subset_rfl) P).mono
    (fun a ha i j => ⟨⟨trivial, (Nat.sub_le _ _).trans (hs i)⟩, ha i j, hy i j⟩) (fun _ h => h)
    (le_of_eq (by simp [delivered]))

theorem OnsiteWipeSecure : Guarantees.OnsiteWipeSecure := by
  intro L E _ _ α I F hw cert ω s y q b o Y covered memory network count N kc bl qp M Eg κ g _ prf adv δ hω hq hb
    ho hY hreg hwipe hnet P
  refine (OnsiteNoTraining I F hw (Causal hw ∩ Boolean ∩ DeliveredWithin hw) ω s y q b o Y
    (fun i j => wipe F i j (memory i j) s (Pous.StreamedWipe.bound N kc bl qp M Eg g + adv))
    (fun i j => attested F i j hw cert covered (network i j) (count i j) (δ i j)) (fun _ _ _ => s) count hω hq
    hb ho hY (fun _ hM => hM.1)
    (fun i j => WipeCarried I F i j (memory i j) s N kc bl qp M Eg κ g prf adv (hwipe i j))
    (fun _ _ _ _ hM => hM.2)
    (fun i j => Verity.SecurityProofs.enforces_all I _ fun p hp => by
      rcases List.mem_cons.1 hp with rfl | hp
      · exact hreg
      · rw [List.mem_singleton.1 hp]
        exact hnet i j)
    (fun i j a M hM => attested_delivered F i j hw cert covered (network i j) (count i j) (δ i j) a hM.1.2
      hM.2) P).mono
    (fun a ha i j => ⟨⟨(ha.2 i j).1, le_rfl⟩, attested_verdict F i j hw cert covered (network i j) (count i j)
      (δ i j) a ha.1 (ha.2 i j).2.1, (ha.2 i j).2.2⟩) (fun _ h => h)
    (le_of_eq (Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by
      rw [attested_error]
      rfl))

theorem OnsiteLogSecure : Guarantees.OnsiteLogSecure := by
  intro α D A log t cuts I hw ω s y q b o Y memory network held count ε δ hends hunit hω hq hb ho hY hmem hnet P
  refine (OnsiteSecure I (Frame.single (Site.ofLog log).developer t cuts) hw (Site.ofLog log).auditors ω s y q b o
    Y _ (fun _ => memory) (fun _ => network) (fun _ => held) (fun _ => count) (fun _ => ε) (fun _ => δ)
    (fun _ => hunit) hω hq hb ho (by rwa [one_mul]) (CoverageEnters D A log t cuts I hw hends)
    (fun i j => by rw [Fin.eq_zero i]; exact hmem j) (fun i j => by rw [Fin.eq_zero i]; exact hnet j) P).mono
    (fun a ha => ⟨ha.1, fun _ j => ha.2 j⟩) (fun _ h => h) (le_of_eq (Fin.sum_univ_one _))

theorem OnsiteWipeLogSecure : Guarantees.OnsiteWipeLogSecure := by
  intro α D A log t cuts I hw ω s y q b o Y memory network count N kc bl qp M Eg κ g _ prf adv δ hends hω hq hb ho
    hY hwipe hnet P
  refine (OnsiteWipeSecure I (Frame.single (Site.ofLog log).developer t cuts) hw (Site.ofLog log).auditors ω s y q
    b o Y _ (fun _ => memory) (fun _ => network) (fun _ => count) N kc bl qp M Eg κ g prf adv (fun _ => δ) hω hq hb
    ho (by rwa [one_mul]) (CoverageEnters D A log t cuts I hw hends)
    (fun i j => by rw [Fin.eq_zero i]; exact hwipe j) (fun i j => by rw [Fin.eq_zero i]; exact hnet j) P).mono
    (fun a ha => ⟨ha.1, fun _ j => ha.2 j⟩) (fun _ h => h) (le_of_eq (Fin.sum_univ_one _))

end Verity.SecurityProofs

namespace Verity.SecurityProofs.Witness

open Verity ResourceAccounting Verity.Security Verity.Security.Witness Slowdown.Cut Finset

/-- The run of no coin and no message whose one program computes `M`. -/
abbrev idle {L E : Type*} (M : Computation L E) : Interaction Unit (Computation L E) :=
  ⟨.ret (), Unit, fun _ => PUnit.unit, fun _ _ => M⟩

/-- A subprotocol whose set holds `M` enforces it at `idle M`. -/
theorem enforces_idle {L E : Type*} (M : Computation L E) (p : Layer Unit (Computation L E))
    (h : M ∈ p.enforced ()) : p.Enforces (idle M) := by
  intro P
  simp [Verity.Sound, Interaction.run, Game.against, h]

theorem toy_declared (d' : RegisteredCircuit) (h : d' = Toy.d) (dec : Finset (Fin d'.D.N)) (hdec : dec = univ) :
    ∃ gate : Fin Toy.d.D.N → Fin d'.D.N,
      (∀ g ∈ Toy.d.θ, gate g ∈ d'.θ) ∧ d'.D.computed ∩ dec ⊆ Toy.d.D.computed.image gate ∧
      (∀ g h u v, Toy.d.P.unit g = some u → Toy.d.P.unit h = some v → u ∉ (∅ : Finset (Fin Toy.d.m)) →
        v ∉ (∅ : Finset (Fin Toy.d.m)) → gate g = gate h → g = h) ∧
      ∀ g u, Toy.d.P.unit g = some u → u ∉ (∅ : Finset (Fin Toy.d.m)) →
        gate g ∈ d'.D.computed ∩ dec ∧ d'.D.reads (gate g) ⊆ (Toy.d.D.reads g).image gate := by
  subst h hdec
  refine ⟨id, fun g hg => hg, by simp, fun g h u v _ _ _ _ hgh => hgh, fun g u hu _ => ⟨?_, by simp⟩⟩
  have hg : Toy.d.D.isInput g = false := by
    by_contra h
    rw [(Toy.d.P.input_iff g).2 (by simpa using h)] at hu
    cases hu
  simpa [Circuit.computed] using hg

/-- The toy run with every gate declared is the toy, computed as the toy has it at every proof block. -/
theorem toyRun_declared : ToyRun.computation univ ∈ DeclaredBut ToyRun.frame Toy.d 0 :=
  ⟨∅, le_rfl, toy_declared _ (toyRun_circuit univ) _ rfl⟩

open ResourceAccounting.SecurityProofs.Actual in
theorem toyRun_regionAt {I : Set ℕ} (h : 0 ∈ I) : ToyRun.placed.region {()} I = Toy.C.computed := by
  ext g
  rw [mem_region]
  simp [Circuit.computed, h]

open ResourceAccounting.SecurityProofs.Actual in
theorem toyRun_regionOff {I : Set ℕ} (h : 0 ∉ I) : ToyRun.placed.region {()} I = ∅ := by
  ext g
  rw [mem_region]
  simp [h]

/-- The toy run's declared gates do two units of work in the frame's window. -/
theorem toyRun_work (i : Fin ToyRun.frame.n) (j : Fin ToyRun.frame.cuts.J) :
    ToyRun.computation univ ∈ WorkAtLeast ToyRun.frame i j 2 := by
  have hj : j = (0 : Fin 1) := Subsingleton.elim _ _
  subst hj
  change 2 ≤ ToyRun.placed.work (fun _ => 1) (ToyRun.placed.region {()} (Set.Ico 0 1) ∩ univ)
  rw [toyRun_regionAt (show (0 : ℕ) ∈ Set.Ico 0 1 from ⟨le_rfl, Nat.one_pos⟩)]
  decide

/-- The hardware of one leaf that does two units of work a tick. -/
abbrev toyHardware : Hardware Unit Unit :=
  Hardware.ofLeaves (fun _ => 2) (fun _ => 5) (fun _ => ((), ())) (fun _ => 0)

theorem toyRun_workWithin (S : Finset (Fin Toy.C.N)) : ToyRun.computation S ∈ WorkWithin toyHardware := by
  refine ResourceAccounting.SecurityProofs.Actual.computeRate_of_leaves ToyRun.placed fun p a b => ?_
  by_cases h : (0 : ℕ) ∈ Set.Ico a b
  · rw [toyRun_regionAt h]
    have hab : 1 ≤ b - a := by
      have := h.1
      have := h.2
      omega
    exact (show ToyRun.placed.work (fun _ => 1) Toy.C.computed ≤ 2 by decide).trans (Nat.le_mul_of_pos_right _ hab)
  · rw [toyRun_regionOff h]
    simp [Placed.work]

/-- The subprotocol that accepts every output and whose set is the computations whose declared gates are the toy,
computed as the toy has it at every proof block. -/
abbrev toyDeclared : Layer Unit (Computation Unit Unit) :=
  ⟨fun _ => True, fun _ => DeclaredBut ToyRun.frame Toy.d 0, 0⟩

/-- The subprotocol that accepts every output and whose set is the computations whose declared gates do at least two
units of work in the window. -/
abbrev toyWorked (i : Fin ToyRun.frame.n) (j : Fin ToyRun.frame.cuts.J) : Layer Unit (Computation Unit Unit) :=
  ⟨fun _ => True, fun _ => WorkAtLeast ToyRun.frame i j 2, 0⟩

/-- **`RemoteNoTraining`'s honest lemma**: its premises hold together at a run whose circuit is feasible, with no
proof block excepted and no work left undeclared. At `idle` of the toy run with every gate declared, on
`toyHardware` over the frame's one window, `toyDeclared` and `toyWorked` each enforce their set with no error, the
toy passes the policy's check at its inference blocks (at most `5`, each of at most one gate reading at most two
gates outside the registered inputs), and the run is within the compute rate, every computed gate using one unit
and reading at most two gates. -/
theorem RemoteNoTraining_honest :
    ToyRun.frame.On toyHardware ∧ toyDeclared.Enforces (idle (ToyRun.computation univ)) ∧
      (∀ a, toyDeclared.enforced a ⊆ DeclaredBut ToyRun.frame Toy.d 0) ∧
      (∀ i j, (toyWorked i j).Enforces (idle (ToyRun.computation univ))) ∧
      (∀ i j a, (toyWorked i j).enforced a ⊆ WorkAtLeast ToyRun.frame i j 2) ∧
      CompliesNested 1 2 5 Toy.d ∧
      ToyRun.computation univ ∈ WorkWithin toyHardware ∩ Priced ∩ FanInAtMost 2 := by
  refine ⟨fun _ => Set.mem_univ _, enforces_idle _ _ toyRun_declared, fun _ _ h => h,
    fun i j => enforces_idle _ _ (toyRun_work i j), fun _ _ _ _ h => h, compliesNested_of_blocks ?_ ?_,
    ⟨toyRun_workWithin _, fun _ _ => le_rfl⟩, toyRun_fanIn _⟩
  · decide
  · exact ⟨⟨by decide, by decide⟩, by decide, by decide⟩

/-- The subprotocol that accepts every output and whose set is the computations carrying at most the server's
memory across the cut that opens the window. -/
abbrev memoryLimit (i : Fin frame.n) (j : Fin frame.cuts.J) : Layer Unit (Computation Bool Unit) :=
  ⟨fun _ => True, fun _ => CarriedAtMost frame i j ((hw 1 1 1).M (frame.server i)), 0⟩

/-- The subprotocol that accepts every output and whose set is the computations delivered at most what the server's
links carry in the window. -/
abbrev linkLimit (i : Fin frame.n) (j : Fin frame.cuts.J) : Layer Unit (Computation Bool Unit) :=
  ⟨fun _ => True, fun _ => (frame.delivered i j).OutsideAtMost Computation.registered
    (linkCapacity (hw 1 1 1).ends (hw 1 1 1).β (frame.server i) * frame.len j), 0⟩

/-- **`OnsiteNoTraining`'s honest lemma**: its premises hold together at a run whose circuit is feasible. At
`idle served`, on the hardware `hw 1 1 1` over the frame's one window, with the feasible computations
`H (hw 1 1 1)` with every gate holding one bit, `memoryLimit` and `linkLimit` each enforce their set with no error,
the amounts being the server's memory and what its links carry, and `served` is feasible. -/
theorem OnsiteNoTraining_honest :
    H (hw 1 1 1) ∩ Boolean ⊆ Causal (hw 1 1 1) ∩ Boolean ∧
      (∀ i j, (memoryLimit i j).Enforces (idle served)) ∧
      (∀ i j a, H (hw 1 1 1) ∩ Boolean ∩ (memoryLimit i j).enforced a ⊆
        CarriedAtMost frame i j ((hw 1 1 1).M (frame.server i))) ∧
      (∀ i j, (linkLimit i j).Enforces (idle served)) ∧
      (∀ i j a, H (hw 1 1 1) ∩ Boolean ∩ (linkLimit i j).enforced a ⊆
        (frame.delivered i j).OutsideAtMost Computation.registered
          (linkCapacity (hw 1 1 1).ends (hw 1 1 1).β (frame.server i) * frame.len j)) ∧
      served ∈ H (hw 1 1 1) ∩ Boolean := by
  refine ⟨fun M hM => ⟨hM.1.1, hM.2⟩, fun i j => enforces_idle _ _ ?_, fun _ _ _ _ hM => hM.2,
    fun i j => enforces_idle _ _ ?_, fun _ _ _ _ hM => hM.2, served_feasible, fun _ => rfl, by decide⟩
  · have h := MemoryAccounted frame (hw 1 1 1) i j 0 (fun _ => Set.mem_univ _) served served_feasible.2.2.1
      (Nat.zero_le _)
    simpa using h
  · exact atMost_subset_outsideAtMost _ _ _ ((Limits (hw 1 1 1) (frame.server i) _ _).2.2 served_feasible.2.2.2)

end Verity.SecurityProofs.Witness
