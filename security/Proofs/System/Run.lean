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
# An accepted run is not prohibited: the proofs

Each statement is `Secure` at its configuration: the enabled subprotocols are a stack of sound layers, and no
feasible computation in all their sets is prohibited.

`remote`'s subprotocols are sound each on the ones before it (`remote_soundIn`): the proof layer alone, the policy
on it (`PolicySound`), and each window's audit alone. Its fact about sets is `remote_excludes`, the argument over the
resources (`Exhausted`) at each window's work: the compute rate limits it (`work_atMost`), the audit's amount is at
least the threshold, and a training circuit needs more outside the declared circuit than is left
(`TrainingNeedsWork`).

`onsite`'s subprotocols are each sound alone (`onsite_soundIn`). Its fact about sets is `onsite_excludes`, where
the subprotocol of memory bounds what each server carries across each cut: the coverage's set and the count's
bound what entered (`observed_delivered`), and a training circuit needs more of one of the two
(`TrainingNeedsReads`). `onsite_excludes_pooled` is it where memory accounts for all but `m` windows: the windows it
accounts for are blocks (`ReadsAccountedBut`), the gates of the others, each at most what its server computes in
the window (`window_card_le`), are in none, and `BlocksBounded` excludes the training circuit.

`RemoteSecure` is `remote` at the proof layer (`ProofsDeclared`), `RemoteReleaseSecure` at the proof layer behind
the release (`ReleaseDeclared`), and `RemoteRegisteredSecure` is `RegisteredFirst` at `RemoteSecure` at each
registration. `RemoteFlockSecure` is `RemoteSecure` at Flock's session, whose knowledge error Flock's own theorem
gives (`flock_batched_knowledgeSound`), and `RemoteFlockPearlCSecure` that with each window's audit PoUW's at
Pearl-C (`PouwWorkRun`), the threshold its certificate.

`OnsiteSecure` is `onsite` at PoUS's at each window (`MemoryRegisteredRun` where a tick of the run comes before the
window's cut, the premise at a cut at tick 0), which with the hardware's memory bounds what the server carries
(`MemoryAccounted`). `OnsitePousSecure` is it with each window's capacity audit PoUS's period, whose error PoUS's
own theorem gives under P2's security in the ring model (`registeredAudited_of_pous`). `OnsitePousPooledSecure` is
`onsite` at PoUS's audits over a period (`PousPooledRun`), whose error is one for the period. `OnsiteWipeSecure` is
`onsite` at the wipe's layer at each window (`WipeCarried`), whose set is the bound itself. `OnsiteLogSecure` and
`OnsiteWipeLogSecure` are `OnsiteSecure` and `OnsiteWipeSecure` at the frame of one server, with the coverage's
layer the log's (`CoverageEnters`).

`remote`'s premises hold together at a run of no coin whose circuit is feasible, the toy matmul's run, declared
and computed gate for gate (`remote_honest`). The configurations' own witnesses are `Proofs.System.Run.Witness`.
-/

@[expose] public section

namespace Verity.SecurityProofs

open Verity Verity.Security

universe v

section Remote

variable {L E : Type*} [DecidableEq L] {α : Type} (F : Frame L) (hw : ResourceAccounting.Hardware L E)
  (d : RegisteredCircuit) (c k n f ω B : ℕ) (x_w : Fin F.n → Fin F.cuts.J → ℕ) (q b o Y : ℝ)
  (proof : Layer α (Computation L E)) (audit : Fin F.n → Fin F.cuts.J → Layer α (Computation L E))
  (amount : Fin F.n → Fin F.cuts.J → α → ℕ)

/-- **`remote`'s subprotocols are a stack of sound layers**, where the protocol is sound for the proof layer's
set, which is within the computations whose declared gates are `d` but for `B` proof blocks, and for each audit's
set. -/
theorem remote_soundIn (I : Interaction.{_, v} α (Computation L E)) (hproof : proof.Enforces I)
    (htie : ∀ a, proof.enforced a ⊆ DeclaredBut F d B) (haud : ∀ i j, (audit i j).Enforces I) :
    Layer.SoundIn (remote F hw d c k n f ω B x_w q b o Y proof audit amount).enabled I := by
  have h1 : Layer.SoundIn [proof] I :=
    Layer.soundIn_of_enforces fun p hp => by rw [List.mem_singleton.1 hp]; exact hproof
  have h2 := h1.snoc (PolicySound I F c k n B (fun _ => d) proof htie)
  exact h2.append
    (qs := [Layer.over fun w : Fin F.n × Fin F.cuts.J =>
      (audit w.1 w.2).check fun a => x_w w.1 w.2 ≤ amount w.1 w.2 a])
    fun p hp => by
      rw [List.mem_singleton.1 hp]
      exact enforces_over I _ fun w => (haud w.1 w.2).check _

/-- **`remote`'s fact about sets**: no computation within the compute rate, priced and of fan-in `f`, that is the
policy's inference blocks and does each window's amount of work in the declared circuit, is a training circuit. -/
theorem remote_excludes (hOn : F.On hw) (hω : 0 < ω) (hq : 0 < q) (hb : 0 < b) (ho : 0 ≤ o)
    (hY : macBound n k ω q b o (unaccountedMacs n k f (F.undeclaredWork hw x_w + B * c) ω q b) ≤ Y)
    (hsub : ∀ i j a, (audit i j).enforced a ⊆ WorkAtLeast F i j (amount i j a)) :
    (remote F hw d c k n f ω B x_w q b o Y proof audit amount).Excludes := by
  intro a hv M hM hH hT
  have hH' : M ∈ WorkWithin hw ∩ Priced ∩ FanInAtMost f := hH
  have hpol : M ∈ Inference F c k n (B * c) :=
    hM (policy F c k n B fun _ => d) (List.mem_cons_of_mem _ List.mem_cons_self)
  have hset : ∀ w : Fin F.n × Fin F.cuts.J, M ∈ (audit w.1 w.2).enforced a :=
    hM _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self))
  have hver : ∀ w : Fin F.n × Fin F.cuts.J, (audit w.1 w.2).verdict a ∧ x_w w.1 w.2 ≤ amount w.1 w.2 a :=
    hv _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self))
  exact Exhausted (fun w : Fin F.n × Fin F.cuts.J => F.work w.1 w.2) (fun _ => Computation.declared)
    (fun w => hw.compute (F.server w.1) * F.len w.2) (fun w => x_w w.1 w.2)
    (WorkWithin hw ∩ (Priced ∩ FanInAtMost f ∩ Inference F c k n (B * c))) _
    (fun w _ hD => work_atMost hw (hOn w.1) (F.cuts.τ w.2.castSucc) (F.cuts.τ w.2.succ) hD.1)
    (Needs.mono (TrainingNeedsWork F c k n f ω (B * c) (fun i j => hw.compute (F.server i) * F.len j - x_w i j) q b
      o Y hω hq hb ho hY) (fun _ => le_rfl) Set.inter_subset_right)
    M ⟨hH'.1.1, ⟨hH'.1.2, hH'.2⟩, hpol⟩
    (fun w => le_trans (hver w).2 ((workAtLeast_eq F w.1 w.2 _).subset (hsub w.1 w.2 a (hset w)))) hT

/-- `remote`'s error is the proof layer's and the audits' added. -/
theorem remote_error :
    (remote F hw d c k n f ω B x_w q b o Y proof audit amount).security.error =
      proof.error + ∑ i, ∑ j, (audit i j).error := by
  simp [remote, Parameters.security, Parameters.protocol, Layer.all, policy, Layer.over, Layer.check,
    Fintype.sum_prod_type]

end Remote

theorem RemoteSecure : Guarantees.RemoteSecure := by
  intro L E _ α I F hw d D Reg session A view c k n f ω B x_w q b o Y εks εbind audit amount hOn hω hq hb ho hY hks
    hbind htie haud hsub
  exact Secure I _
    (remote_soundIn F hw d c k n f ω B x_w q b o Y _ audit amount I
      (ProofsDeclared I F d D Reg session A view B εks εbind hks hbind htie) (fun _ => subset_rfl) haud)
    (remote_excludes F hw d c k n f ω B x_w q b o Y _ audit amount hOn hω hq hb ho hY hsub)

theorem RemoteRegisteredSecure : Guarantees.RemoteRegisteredSecure := by
  intro L E _ α Θ I ok F hw d D Reg session A view c k n f ω B x_w q b o Y μ εks εbind audit amount hOn hω hq hb ho
    hY h hsub
  refine RegisteredFirst I ok _ _
    (fun θ hθ => RemoteSecure (I θ) F hw (d θ) (D θ) (Reg θ) (session θ) (A θ) (view θ) c k n f ω B x_w q b o Y εks
      εbind audit amount hOn hω hq hb ho hY (h θ hθ).2.1 (h θ hθ).2.2.1 (h θ hθ).2.2.2.1 (h θ hθ).2.2.2.2 hsub)
    (fun θ hθ => ?_)
  rw [remote_error]
  exact add_le_add_left (add_le_add_left (add_le_add_left (h θ hθ).1 _) _) _

theorem RemoteReleaseSecure : Guarantees.RemoteReleaseSecure := by
  intro L E _ α I F hw d D Reg session A view c k n f ω B x_w q b o Y εks εbind κ release audit amount hOn hω hq hb
    ho hY hks hbind htie hrel haud hsub
  exact Secure I _
    (remote_soundIn F hw d c k n f ω B x_w q b o Y _ audit amount I
      (ReleaseDeclared I F d D view B εks εbind κ release hrel
        (ProofsDeclared I F d D Reg session A view B εks εbind hks hbind htie)) (fun _ => subset_rfl) haud)
    (remote_excludes F hw d c k n f ω B x_w q b o Y _ audit amount hOn hω hq hb ho hY hsub)

open Spot.Sampling Spot.Sampling.Partition FlockSoundness InferenceOnly in
/-- **The remote configuration at Flock: an accepted run is no training circuit.** `RemoteSecure` at Flock's audit
(`FlockDeclared`): the sample is proved in one Flock session of the tables `plan` gives, and Flock's own theorem
gives the knowledge error. Where Flock's knowledge term over `Kr` reruns is at most `εks` and the binding error at
most `εbind`, from every state of the developer, what the audit commits is what the machines computed
(`CommittedComputed`), and each window's audit enforces the work its amount reads, the protocol is secure, with
error `miss(B + 1) + εks + εbind` and the audits' errors added. -/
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
    (hsub : ∀ i j a, (audit i j).enforced a ⊆ WorkAtLeast F i j (amount i j a)) :
    (remote F hw d c k n f ω B x_w q b o Y (proofs F d D view B εks εbind) audit amount).Secure I :=
  RemoteSecure I F hw d D Reg _ _ view c k n f ω B x_w q b o Y εks εbind audit amount hOn hω hq hb ho hY
    (fun R τ tgt => (P.flock_batched_knowledgeSound H enc plan tab decode Xc hK hlow R τ tgt).trans (hks R τ))
    hbind htie haud hsub

open Spot.Sampling Spot.Sampling.Partition FlockSoundness InferenceOnly ResourceAccounting in
/-- **The remote configuration at Flock and Pearl-C: an accepted run is no training circuit.**
`RemoteFlockSecure` with each window's audit Pearl-C's (`PouwWorkRun`): on a cost model `CM` of nonnegative cost
with the gap property per coin at gap `g` and failure `δ`, window `(i, j)`'s audit has `t i j` tickets weighted by
`w i j` on a workload `U i j` in the domain whose reference work is `κw (w i j)`, and what Pearl-C charges the
declared gates did at the window (`PearlCAudited`), within `qo i j` oracle calls, at most `2^64`. The threshold at
a window is Pearl-C's certificate there, `⌈(1 − g) (1 − ε_s) ∑ W_ref⌉`, and each audit's error is Pearl-C's own:
the protocol is secure, with error `miss(B + 1) + εks + εbind + ∑ ((1 − ε_s)^t + δ(qo, N))`. -/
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
    (haud : ∀ i j, PearlCAudited I F i j CM prot (U i j) (w i j) (t i j) (work i j) (qo i j)) :
    (remote F hw d c k n f ω B
      (fun i j => ⌈(1 - g) * (1 - εs) * ∑ u ∈ Finset.range (U i j).layout.N, prot.Wref (U i j).layout u⌉₊) q b o Y
      (proofs F d D view B εks εbind)
      (fun i j => worked F i j (work i j)
        ⌈(1 - g) * (1 - εs) * ∑ u ∈ Finset.range (U i j).layout.N, prot.Wref (U i j).layout u⌉₊
        (ENNReal.ofReal ((1 - εs) ^ t i j + δ (qo i j) (U i j).layout.N)))
      (fun i j _ =>
        ⌈(1 - g) * (1 - εs) * ∑ u ∈ Finset.range (U i j).layout.N, prot.Wref (U i j).layout u⌉₊)).Secure I :=
  RemoteFlockSecure I F hw d P H enc plan tab D decode Xc hK hlow view c k n f ω B _ q b o Y εks εbind _ _
    hOn hω hq hb ho hY hks hbind htie
    (fun i j => PouwWorkRun Qo Ro So CM hnn prot Dom g δ hg hG (U i j) (hU i j) (w i j) κw hκ (hw' i j) (t i j) εs
      hεs I F i j (work i j) (qo i j) (hqo i j) (haud i j)) (fun _ _ _ => subset_rfl)

section Onsite

variable {L E : Type*} [DecidableEq L] {α : Type} (F : Frame L) (hw : ResourceAccounting.Hardware L E)
  (cert : Finset L) (ω s y : ℕ) (q b o Y : ℝ) (H : Set (Computation L E)) (covered : α → Prop)
  (memory : Layer α (Computation L E)) (network : Fin F.n → Fin F.cuts.J → α → Prop)
  (count : Fin F.n → Fin F.cuts.J → α → ℕ) (δ : Fin F.n → Fin F.cuts.J → ENNReal)

/-- A computation within the links, in the coverage's set, of which the attester's record at a window is `n`, is
delivered at most `n` bits in the window. -/
theorem observed_delivered (i : Fin F.n) (j : Fin F.cuts.J) {M : Computation L E} (n : ℕ)
    (hD : M ∈ DeliveredWithin hw) (hcov : M ∈ EntersAttested F hw cert) (hobs : M.observed F i j hw cert = n) :
    M ∈ (F.delivered i j).OutsideAtMost Computation.registered n :=
  atMost_subset_outsideAtMost _ _ _ ((deliveredAtMost_eq F i j n).subset ((hcov hD i j).trans (le_of_eq hobs)))

/-- **`onsite`'s subprotocols are a stack of sound layers**, where the protocol is sound for each one's set. -/
theorem onsite_soundIn (I : Interaction.{_, v} α (Computation L E))
    (hreg : (coverage F hw cert covered).Enforces I) (hmem : memory.Enforces I)
    (hnet : ∀ i j, (countOn F i j hw cert (network i j) (count i j) (δ i j)).Enforces I) :
    Layer.SoundIn (onsite F hw cert ω s y q b o Y H covered memory network count δ).enabled I :=
  Layer.soundIn_of_enforces fun p hp => by
    rcases List.mem_cons.1 hp with rfl | hp
    · exact hreg
    rcases List.mem_cons.1 hp with rfl | hp
    · exact hmem
    rw [List.mem_singleton.1 hp]
    exact enforces_over I _ fun w => (hnet w.1 w.2).check _

/-- What `onsite`'s enabled subprotocols give of a feasible computation at an accepted transcript: it is in
memory's set, which accepts, and at each window it is delivered at most `y` bits outside the registered inputs. -/
theorem onsite_reads (hH : H ⊆ DeliveredWithin hw) {a : α} {M : Computation L E}
    (hv : (onsite F hw cert ω s y q b o Y H covered memory network count δ).protocol.verdict a)
    (hM : M ∈ (onsite F hw cert ω s y q b o Y H covered memory network count δ).protocol.enforced a)
    (hF : M ∈ H) :
    memory.verdict a ∧ M ∈ memory.enforced a ∧
      ∀ i j, M ∈ (F.delivered i j).OutsideAtMost Computation.registered y := by
  have hcov : M ∈ EntersAttested F hw cert := hM (coverage F hw cert covered) List.mem_cons_self
  have hcnt : ∀ w : Fin F.n × Fin F.cuts.J, M.observed F w.1 w.2 hw cert = count w.1 w.2 a :=
    hM _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self))
  have hy : ∀ w : Fin F.n × Fin F.cuts.J, network w.1 w.2 a ∧ count w.1 w.2 a ≤ y :=
    hv _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self))
  exact ⟨hv memory (List.mem_cons_of_mem _ List.mem_cons_self),
    hM memory (List.mem_cons_of_mem _ List.mem_cons_self), fun i j =>
      (observed_delivered F hw cert i j _ (hH hF) hcov (hcnt (i, j))).trans (hy (i, j)).2⟩

/-- **`onsite`'s fact about sets**, where memory's set bounds what each server carries across each cut: no
computation within the latencies and the links, every gate holding one bit, that carries at most `s` bits outside
the registered inputs across each cut and is delivered at most `y` outside them in each window, is a training
circuit. -/
theorem onsite_excludes (hω : 0 < ω) (hq : 0 < q) (hb : 0 < b) (ho : 0 ≤ o)
    (hY : macBound (F.n * F.cuts.J) (s + y) ω q b o 0 ≤ Y) (hH : H ⊆ Causal hw ∩ Boolean ∩ DeliveredWithin hw)
    (hmem : ∀ a, memory.verdict a → ∀ i j, H ∩ memory.enforced a ⊆ CarriedAtMost F i j s) :
    (onsite F hw cert ω s y q b o Y H covered memory network count δ).Excludes := by
  intro a hv M hM hF hT
  obtain ⟨hmv, hmM, hdel⟩ :=
    onsite_reads F hw cert ω s y q b o Y H covered memory network count δ (fun _ h => (hH h).2) hv hM hF
  obtain ⟨k, hk⟩ := TrainingNeedsReads F hw ω s y q b o Y hω hq hb ho hY M ⟨(hH hF).1, hT⟩
  rcases k with w | w
  · exact hk ((carriedAtMost_eq F w.1 w.2 s).subset (hmem a hmv w.1 w.2 ⟨hF, hmM⟩))
  · exact hk (hdel w.1 w.2)

/-- **`onsite`'s fact about sets**, where memory's set bounds what the servers carry in at all but `m` windows. A
window that is not accounted for is charged whole: its gates, at most its server's compute over its ticks and so
at most `W`, are in no block, so `Y` is at least `macBound` at `m W` gates more. -/
theorem onsite_excludes_pooled (f m W : ℕ) (hOn : F.On hw) (hω : 0 < ω) (hq : 0 < q) (hb : 0 < b) (ho : 0 ≤ o)
    (hW : ∀ i j, hw.compute (F.server i) * F.len j ≤ W)
    (hY : macBound (F.n * F.cuts.J) (s + y) ω q b o
      (unaccountedMacs (F.n * F.cuts.J) (s + y) f (m * W) ω q b) ≤ Y)
    (hH : H ⊆ Causal hw ∩ Boolean ∩ WorkWithin hw ∩ Priced ∩ FanInAtMost f) (hHd : H ⊆ DeliveredWithin hw)
    (hmem : ∀ a, memory.verdict a → H ∩ memory.enforced a ⊆ CarriedAtMostBut F s m) :
    (onsite F hw cert ω s y q b o Y H covered memory network count δ).Excludes := by
  intro a hv M hM hF hT
  obtain ⟨hmv, hmM, hdel⟩ := onsite_reads F hw cert ω s y q b o Y H covered memory network count δ hHd hv hM hF
  obtain ⟨⟨⟨⟨hC, hB⟩, hWk⟩, hPr⟩, hf⟩ := hH hF
  obtain ⟨bad, hbad, hc⟩ := hmem a hmv ⟨hF, hmM⟩
  exact BlocksBounded F _ _ f (m * W) ω q b o Y hω hq hb ho hY M
    (inBlocks_mono F (Nat.mul_le_mul_right W hbad) (ReadsAccountedBut F hw s y W bad M hC hB hc
      (fun i j _ => hdel i j) fun i j _ => (window_card_le F hw hOn hWk hPr i j).trans (hW i j)))
    hf hT

end Onsite

theorem OnsiteSecure : Guarantees.OnsiteSecure := by
  intro L E _ _ α I F hw cert ω s y q b o Y covered memory network held count ε δ hOn hω hq hb ho hY hreg hmem
    hnet
  have hm : ∀ i j, (registeredHeld F i j (memory i j) (held i j) (ENNReal.ofReal (ε i j))).Enforces I := fun i j =>
    (Nat.eq_zero_or_pos (F.cuts.τ j.castSucc)).elim (hmem i j).2 fun h =>
      MemoryRegisteredRun I F i j (memory i j) (held i j) (ε i j) ((hmem i j).1 h)
  exact Secure I _
    (onsite_soundIn F hw cert ω s y q b o Y _ covered _ network count δ I hreg
      (enforces_over I _ fun w => (hm w.1 w.2).check _) hnet)
    (onsite_excludes F hw cert ω s y q b o Y _ covered _ network count δ hω hq hb ho hY
      (fun _ hM => ⟨hM.1.1, hM.2⟩) fun a hv i j M hM =>
        (MemoryAccounted F hw i j (held i j a) hOn M hM.1.1.2 (hM.2 (i, j))).trans (hv (i, j)).2)

open scoped ENNReal in
/-- **The on-site configuration at PoUS: an accepted run is no training circuit.** `OnsiteSecure` with each
window's audit PoUS's period: under P2's security in the ring model at `(D, K, R)`, at the cut that opens each
window the registered inputs held are PoUS's audit of the machines (`PousRegisteredHeldAudited`). Each audit's
error is PoUS's own, in place of a per-run guarantee taken as a premise: the protocol is secure, with error
`∑ (δ_PoUS + ε_max + δ i j)`. -/
theorem OnsitePousSecure {L : Type*} {E : Type} [Fintype E] [DecidableEq L] {α : Type}
    (I : Interaction.{_, v} α (Computation L E)) (F : Frame L) (hw : ResourceAccounting.Hardware L E)
    (cert : Finset L) (ω s y : ℕ) (q b o Y : ℝ) (covered : α → Prop)
    (memory network : Fin F.n → Fin F.cuts.J → α → Prop) (held count : Fin F.n → Fin F.cuts.J → α → ℕ)
    (δ : Fin F.n → Fin F.cuts.J → ℝ≥0∞) (D K R : ℕ) (hP : Pous.P2.Assumptions.P2RingAuditSecure D K R)
    (hOn : F.On hw) (hω : 0 < ω) (hq : 0 < q) (hb : 0 < b) (ho : 0 ≤ o)
    (hY : macBound (F.n * F.cuts.J) (s + y) ω q b o 0 ≤ Y) (hreg : (coverage F hw cert covered).Enforces I)
    (hmem : ∀ i j, PousRegisteredHeldAudited I F i j D K R (memory i j) (held i j))
    (hnet : ∀ i j, (countOn F i j hw cert (network i j) (count i j) (δ i j)).Enforces I) :
    (onsite F hw cert ω s y q b o Y (Causal hw ∩ Boolean ∩ HeldWithin hw ∩ DeliveredWithin hw) covered
      (Layer.over fun w : Fin F.n × Fin F.cuts.J =>
        (registeredHeld F w.1 w.2 (memory w.1 w.2) (held w.1 w.2)
          (ENNReal.ofReal ((Pous.Params.δ : ℝ) + Pous.Params.εMax.toReal))).check fun a =>
            hw.M (F.server w.1) - held w.1 w.2 a ≤ s)
      network count δ).Secure I :=
  OnsiteSecure I F hw cert ω s y q b o Y covered memory network held count
    (fun _ _ => (Pous.Params.δ : ℝ) + Pous.Params.εMax.toReal) δ hOn hω hq hb ho hY hreg
    (fun i j => ⟨fun h => registeredAudited_of_pous hP ((hmem i j).1 h), (hmem i j).2⟩) hnet

open scoped ENNReal in
/-- **The on-site configuration at PoUS over a period: an accepted run is no training circuit.** `onsite` at
PoUS's audits over a period of `U` sessions (`PousPooledAudited`), session `u` at the cut that opens window `w u`.
Under P2's security in the ring model at `(D, K, R)`, with `M` meeting the count at `δ'` (`CountMeets`), the
server's memory less the certificate at most `s` and each window's gates at most `W`: the protocol is secure, the
feasible computations also within the compute rate, every computed gate using a unit and reading at most `f`
gates, with error `δ' + ∑ δ i j`. PoUS's error is `δ'`, once for the period; the windows no session audits and
`M − 1` more are charged whole, `W` gates each, in `Y`. -/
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
    (hnet : ∀ i j, (countOn F i j hw cert (network i j) (count i j) (δ i j)).Enforces I) :
    (onsite F hw cert ω s y q b o Y
      (Causal hw ∩ Boolean ∩ HeldWithin hw ∩ DeliveredWithin hw ∩ WorkWithin hw ∩ Priced ∩ FanInAtMost f) covered
      ⟨memory, fun _ => RegisteredHeldAtLeastBut F ⌈S⌉₊ ((Finset.univ \ Finset.univ.image w).card + (M - 1)),
        ENNReal.ofReal δ'⟩
      network count δ).Secure I := by
  refine Secure I _
    (onsite_soundIn F hw cert ω s y q b o Y _ covered _ network count δ I hreg
      (PousPooledRun I F D K R U M w S δ' z memory hP hz hδ' hM hmem) hnet)
    (onsite_excludes_pooled F hw cert ω s y q b o Y _ covered _ network count δ f _ W hOn hω hq hb ho hW hY
      (fun _ hM => ⟨⟨⟨hM.1.1.1.1.1, hM.1.1.2⟩, hM.1.2⟩, hM.2⟩) (fun _ hM => hM.1.1.1.2) fun a _ M hM => ?_)
  obtain ⟨bad, hbad, hheld⟩ := hM.2
  exact ⟨bad, hbad, fun i j hij =>
    (show M.carries F i j M.registeredᶜ ≤ _ from MemoryAccounted F hw i j ⌈S⌉₊ hOn M hM.1.1.1.1.1.2
      (hheld i j hij)).trans (hs i)⟩

theorem OnsiteWipeSecure : Guarantees.OnsiteWipeSecure := by
  intro L E _ _ α I F hw cert ω s y q b o Y covered memory network count N kc bl qp M Eg κ g _ prf adv δ hω hq hb
    ho hY hreg hwipe hnet
  exact Secure I _
    (onsite_soundIn F hw cert ω s y q b o Y _ covered _ network count δ I hreg
      (enforces_over I _ fun w =>
        WipeCarried I F w.1 w.2 (memory w.1 w.2) s N kc bl qp M Eg κ g prf adv (hwipe w.1 w.2)) hnet)
    (onsite_excludes F hw cert ω s y q b o Y _ covered _ network count δ hω hq hb ho hY (fun _ hM => hM)
      fun _ _ i j _ hM => hM.2 (i, j))

theorem OnsiteLogSecure : Guarantees.OnsiteLogSecure := by
  intro α D A log t cuts I hw ω s y q b o Y memory network held count ε δ hends hunit hω hq hb ho hY hmem hnet
  exact OnsiteSecure I (Frame.single (Site.ofLog log).developer t cuts) hw (Site.ofLog log).auditors ω s y q b o
    Y _ (fun _ => memory) (fun _ => network) (fun _ => held) (fun _ => count) (fun _ => ε) (fun _ => δ)
    (fun _ => hunit) hω hq hb ho (by rwa [one_mul]) (CoverageEnters D A log t cuts I hw hends)
    (fun i j => by rw [Fin.eq_zero i]; exact hmem j) (fun i j => by rw [Fin.eq_zero i]; exact hnet j)

theorem OnsiteWipeLogSecure : Guarantees.OnsiteWipeLogSecure := by
  intro α D A log t cuts I hw ω s y q b o Y memory network count N kc bl qp M Eg κ g _ prf adv δ hends hω hq hb ho
    hY hwipe hnet
  exact OnsiteWipeSecure I (Frame.single (Site.ofLog log).developer t cuts) hw (Site.ofLog log).auditors ω s y q
    b o Y _ (fun _ => memory) (fun _ => network) (fun _ => count) N kc bl qp M Eg κ g prf adv (fun _ => δ) hω hq hb
    ho (by rwa [one_mul]) (CoverageEnters D A log t cuts I hw hends)
    (fun i j => by rw [Fin.eq_zero i]; exact hwipe j) (fun i j => by rw [Fin.eq_zero i]; exact hnet j)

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

/-- **`remote`'s honest lemma**: its subprotocols' premises hold together at a run whose circuit is feasible, with no
proof block excepted and no work left undeclared. At `idle` of the toy run with every gate declared, on
`toyHardware` over the frame's one window, `toyDeclared` and `toyWorked` each enforce their set with no error, the
toy passes the policy's check at its inference blocks (at most `5`, each of at most one gate reading at most two
gates outside the registered inputs), and the run is within the compute rate, every computed gate using one unit
and reading at most two gates. -/
theorem remote_honest :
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

end Verity.SecurityProofs.Witness
