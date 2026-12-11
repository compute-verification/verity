module

public import Properties.Remote.Joined
public import Proofs.Properties.Spec.AlsoHeld
public import Proofs.Properties.Remote.PolicyList
public import Proofs.Properties.Remote.SampledRemote

/-!
# What remote's entries tie: the proofs

An entry's last round holds, beside its own spec's check, the case its run makes to the statement's value at each of
its readers (`Core.Composition.entry`), so where it accepts, that holds at what the verifier holds at the last round
(`Core.Spec.alsoHeld`): each reader reads a value off the case, and each value it reads is the statement's (`named_ok`).
The policy's readers are its record's digest, twice, and the record it is chained after (`readers_policy`), Pearl+'s
the record its commitment names and its window record's digest (`readers_work`), SPOT's its record's digest
(`readers_sampled`). The case's commitment is the message the verifier holds at the commitment's place
(`Core.Spec.lastHeld_read`, `Core.Spec.lastHeld_bytes`), the same of the run's log (`message_held`). That is
`policyTied_of_readers`, `workTied_of_readers` and `sampledTied_of_readers`, in any list whose readers of the entry are
remote's, and `policyTied_of_accepted`, `workTied_of_accepted` and `sampledTied_of_accepted` in remote's; then as for
each entry's run, the entry as such a list holds it (`policyTied_listed`, `workTied_listed`, `sampledTied_listed`),
remote's list and remote's spec are sound for it (`Properties.Remote.listedSound`,
`Core.Spec.AllWith.allSoundWith`, `Properties.Remote.remoteSound`), and remote's spec for the three together
(`Core.Spec.soundForAnd`), on the one statement the verifier holds at place 0 (`tiesHold`).
-/

@[expose] public section

namespace Properties.Remote.Joined

open Core Core.Spec Properties.Spec.Loop
open Lean (Json)

/-- **Where the readers' check accepts a case, each reader reads values off it, each the statement's value.** -/
theorem named_ok {readers : List Core.Composition.Reader} {values : List (String × ByteArray)}
    {k : Core.Composition.Case}
    (h : Core.Composition.named readers values k = .ok ()) :
    ∀ r ∈ readers, ∃ v, values.lookup r.1 = some v ∧ ∃ got, r.2 k = some got ∧ ∀ g ∈ got, g = v := by
  induction readers with
  | nil => intro r hr; cases hr
  | cons a rest ih =>
    obtain ⟨what, read⟩ := a
    unfold Core.Composition.named at h
    simp only [List.forM] at h
    cases hv : values.lookup what with
    | none => simp [hv, bind, Except.bind, throw, throwThe, MonadExceptOf.throw] at h
    | some v =>
      cases hg : read k with
      | none => simp [hv, hg, bind, Except.bind, throw, throwThe, MonadExceptOf.throw] at h
      | some got =>
        by_cases hany : got.any (· != v) = true
        · simp [hv, hg, hany, bind, Except.bind, throw, throwThe, MonadExceptOf.throw] at h
        · simp only [hv, hg, hany, bind, Except.bind, Bool.false_eq_true, ite_false, pure, Except.pure] at h
          intro r hr
          rcases List.mem_cons.mp hr with rfl | hr
          · refine ⟨v, hv, got, hg, fun g hgot => ?_⟩
            have hne : (g != v) = false := by
              cases hb : (g != v)
              · rfl
              · exact absurd (List.any_eq_true.mpr ⟨g, hgot, hb⟩) hany
            have hgv : (g == v) = true := by simpa [bne] using hne
            exact ByteArray.ext (beq_iff_eq.1 hgv)
          · exact ih h r hr

/-- A reader that reads one value per case, where the readers' check accepts. -/
theorem named_one {readers : List Core.Composition.Reader} {values : List (String × ByteArray)}
    {k : Core.Composition.Case}
    (h : Core.Composition.named readers values k = .ok ()) {what : String}
    {read : Core.Composition.Case → Option (List ByteArray)} (hr : (what, read) ∈ readers) {d : ByteArray}
    (hd : read k = some [d]) : values.lookup what = some d := by
  obtain ⟨v, hv, got, hg, hall⟩ := named_ok h _ hr
  simp only at hv hg
  rw [hd] at hg
  cases hg
  rw [hall d (List.mem_singleton_self d)]
  exact hv

theorem readers_policy : Core.Composition.readers Remote.V1.tied Remote.V1.ties
    (InferenceOnlyVerifier.Protocol.protocol : BlobProtocol).toProtocol =
    [(Core.Composition.RECORD, fun k => (InferenceOnlyVerifier.Protocol.commitmentOf k.commitment).toOption.map
        fun c => [c.digest]),
      (Core.Composition.RECORD, Remote.policyRecord), (Remote.V1.executionPhase.what, Remote.V1.policyPrevious)] := by
  rfl

theorem readers_work : Core.Composition.readers Remote.V1.tied Remote.V1.ties
    PouwVerifier.PearlPlus.Protocol.protocol.toProtocol =
    [(Core.Composition.RECORD, Remote.V1.runRecord), (Remote.V1.executionPhase.what, Remote.V1.runExecutionPhase)] := by
  rfl

theorem readers_sampled : Core.Composition.readers Remote.V1.tied Remote.V1.ties
    VStar.Recursive.Sampled.protocol.toProtocol =
    [(Core.Composition.RECORD, fun k =>
      (Spot.OneStage.commitmentOf k.commitment).toOption.map fun c => [c.digest])] := by
  rfl

/-- **An accepting last move of a subprotocol's spec in a list holds its readers' check**, at what the verifier holds
at the last round of the subprotocol's own spec on the outputs the list's statement gives it. -/
theorem entry_held (S : Spec) (outputs : Json → S.Statement) (case : S.Params → Held → Flock.V Core.Composition.Case)
    (readers : List Core.Composition.Reader) (pp : S.Params) (x : Core.Composition.Stated) (log : Log)
    (h : Accepted (Core.Composition.entry S outputs case readers) pp x log) :
    ∃ (held : Log) (d : Capabilities) (τ : Entry → Nat) (h' : Held),
      held = (log.of .verifier).pop.map (fun e => { e with time := τ e }) ∧
      LastHeld d (S.order pp (outputs x.outputs)) S.id S.parties held #[] none h' ∧
      (case pp h' >>= Core.Composition.named readers x.values) = .ok () :=
  alsoHeld (S.on S.id fun x : Core.Composition.Stated => outputs x.outputs) _ pp x log h

/-- The held at a walk's last round, past a first round the verifier holds and reads: its bytes at place 0 are the
log's message there. -/
theorem lastHeld_first {d : Capabilities} {W : Type} {m : Message W} {next : Option ByteArray → Order W} {id : String}
    {parties : List Party} {M : Log} {h' : Held} (hl : LastHeld d (.round m next) id parties M #[] none h')
    (hm : m.holds .verifier = true) (hread : m.read parties = true) :
    ∃ e, M.message 0 = some e ∧ h'.bytes 0 = e.bytes := by
  obtain ⟨e, he, hl⟩ := lastHeld_read hl hm hread
  refine ⟨e, he, ?_⟩
  rw [lastHeld_bytes d _ _ _ _ _ _ _ hl 0 (by simp)]
  simp [Held.bytes]

/-- **An accepting last move of the policy's entry ties the policy's run** to the statement's values, in a list whose
subprotocols `same` commit to one record and which `ties` tie as remote's list does the policy. -/
theorem policyTied_of_readers {same : List String} {ties : List Core.Composition.Tie}
    (hr : Core.Composition.readers same ties (InferenceOnlyVerifier.Protocol.protocol : BlobProtocol).toProtocol =
      Core.Composition.readers Remote.V1.tied Remote.V1.ties
        (InferenceOnlyVerifier.Protocol.protocol : BlobProtocol).toProtocol)
    {q : ByteArray} {x : Core.Composition.Stated} {log : Log}
    (hA : Accepted (Remote.V1.policyOf same ties).hosted.spec q x (resultOf log).log) :
    PolicyTied x.values (resultOf log) := by
  simp only [Remote.V1.policyOf, Core.Composition.Entry.ofCheck] at hA
  obtain ⟨held, d, τ, h', rfl, hl, hx⟩ := entry_held Policy.spec _root_.id _ _ q x _ hA
  obtain ⟨c, hc, hb⟩ := lastHeld_first hl rfl rfl
  obtain ⟨c', hc', hcb⟩ := message_held hc
  simp only [bind, Except.bind, pure, Except.pure] at hx
  rw [hr, readers_policy] at hx
  cases hcc : InferenceOnlyVerifier.Protocol.commitmentOf c.bytes with
  | error why =>
    obtain ⟨v, -, got, hg, -⟩ := named_ok hx _ (List.mem_cons_self ..)
    simp [Except.toOption, hb, hcc] at hg
  | ok cc =>
    refine ⟨c', hc', cc, hcb ▸ hcc, ?_, ?_⟩
    · exact named_one hx (List.mem_cons_self ..) (by simp [Except.toOption, hb, hcc])
    · exact named_one hx (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_cons_self ..)))
        (by simp [Except.toOption, Remote.V1.policyPrevious, hb, hcc])

/-- **An accepting last move of the policy's entry ties the policy's run** to the statement's values. -/
theorem policyTied_of_accepted {q : ByteArray} {x : Core.Composition.Stated} {log : Log}
    (hA : Accepted Policy.policy.hosted.spec q x (resultOf log).log) : PolicyTied x.values (resultOf log) :=
  policyTied_of_readers rfl hA

theorem case_commitment {pp : PouwVerifier.PearlPlus.RunSpec.After} {held : Held} {a b c : ByteArray}
    (h : PouwVerifier.PearlPlus.RunSpec.case pp held = .ok (a, b, c)) :
    b = held.bytes PouwVerifier.PearlPlus.RunSpec.RUN := by
  unfold PouwVerifier.PearlPlus.RunSpec.case at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  repeat' split at h
  all_goals (try cases h)
  all_goals simp_all

/-- **An accepting last move of Pearl+'s entry ties Pearl+'s run** to the statement's values, in a list whose
subprotocols `same` commit to one record and which `ties` tie as remote's list does Pearl+. -/
theorem workTied_of_readers {same : List String} {ties : List Core.Composition.Tie}
    (hr : Core.Composition.readers same ties PouwVerifier.PearlPlus.Protocol.protocol.toProtocol =
      Core.Composition.readers Remote.V1.tied Remote.V1.ties PouwVerifier.PearlPlus.Protocol.protocol.toProtocol)
    {q : PouwVerifier.PearlPlus.RunSpec.After} {x : Core.Composition.Stated} {log : Log}
    (hA : Accepted (Remote.V1.workOf same ties).hosted.spec q x (resultOf log).log) :
    WorkTied x.values (resultOf log) := by
  simp only [Remote.V1.workOf, Core.Composition.Entry.ofRun] at hA
  obtain ⟨held, d, τ, h', rfl, hl, hx⟩ := entry_held Work.spec _root_.id _ _ q x _ hA
  obtain ⟨k, hk, hl⟩ := lastHeld_read hl rfl rfl
  simp only [Option.getD_some] at hl
  cases hs : PouwVerifier.PearlPlus.RunSpec.commitmentOf k.bytes with
  | error why => rw [hs] at hl; exact absurd hl not_lastHeld_throw
  | ok salt =>
  rw [hs] at hl
  obtain ⟨c, hc, hl⟩ := lastHeld_read hl rfl rfl
  have hb := lastHeld_bytes d _ _ _ _ _ _ _ hl PouwVerifier.PearlPlus.RunSpec.RUN
    (by simp [PouwVerifier.PearlPlus.RunSpec.RUN])
  simp only [Array.size_push, List.size_toArray, List.length_nil] at hc
  simp (disch := decide) only [message_without_ne] at hc
  obtain ⟨c', hc', hcb⟩ := message_held hc
  cases hcase : PouwVerifier.PearlPlus.RunSpec.case q h' with
  | error why => simp [hcase, bind, Except.bind] at hx
  | ok abc =>
  obtain ⟨a₁, a₂, a₃⟩ := abc
  have h2 := case_commitment hcase
  simp only [hcase, bind, Except.bind, pure, Except.pure] at hx
  rw [hr, readers_work] at hx
  have hcb2 : a₂ = c.bytes := by
    rw [h2, hb]
    simp [Held.bytes, PouwVerifier.PearlPlus.RunSpec.RUN]
  cases hcc : PouwVerifier.PearlPlus.Protocol.commitmentOf c.bytes with
  | error why =>
    obtain ⟨v, -, got, hg, -⟩ := named_ok hx _ (List.mem_cons_self ..)
    simp [Except.toOption, Remote.V1.runRecord, hcb2, hcc] at hg
  | ok cc =>
    refine ⟨c', hc', cc, hcb ▸ hcc, ?_, ?_⟩
    · exact named_one hx (List.mem_cons_self ..) (by simp [Except.toOption, Remote.V1.runRecord, hcb2, hcc])
    · exact named_one hx (List.mem_cons_of_mem _ (List.mem_cons_self ..))
        (by simp [Except.toOption, Remote.V1.runExecutionPhase, hcb2, hcc])

/-- **An accepting last move of Pearl+'s entry ties Pearl+'s run** to the statement's values. -/
theorem workTied_of_accepted {q : PouwVerifier.PearlPlus.RunSpec.After} {x : Core.Composition.Stated} {log : Log}
    (hA : Accepted Work.work.hosted.spec q x (resultOf log).log) : WorkTied x.values (resultOf log) :=
  workTied_of_readers rfl hA

/-- **An accepting last move of SPOT's entry ties SPOT's run** to the statement's values, in a list whose
subprotocols `same` commit to one record and which `ties` tie as remote's list does SPOT. -/
theorem sampledTied_of_readers {same : List String} {ties : List Core.Composition.Tie}
    (hs : Core.Composition.readers same ties VStar.Recursive.Sampled.protocol.toProtocol =
      Core.Composition.readers Remote.V1.tied Remote.V1.ties VStar.Recursive.Sampled.protocol.toProtocol)
    {q : ByteArray} {x : Core.Composition.Stated} {log : Log}
    (hA : Accepted (Remote.V1.sampledOf same ties).hosted.spec q x (resultOf log).log) :
    SampledTied x.values (resultOf log) := by
  simp only [Remote.V1.sampledOf, Core.Composition.Entry.ofRun] at hA
  obtain ⟨held, d, τ, h', rfl, hl, hx⟩ := entry_held VStar.Recursive.SampledRun.spec _root_.id _ _ q x _ hA
  obtain ⟨r, hr, hb⟩ := lastHeld_first hl rfl rfl
  obtain ⟨r', hr', hrb⟩ := message_held hr
  simp only [VStar.Recursive.SampledRun.case, bind, Except.bind, pure, Except.pure] at hx
  rw [hs, readers_sampled] at hx
  cases hcc : Spot.OneStage.commitmentOf r.bytes with
  | error why =>
    obtain ⟨v, -, got, hg, -⟩ := named_ok hx _ (List.mem_cons_self ..)
    simp [Except.toOption, VStar.Recursive.SampledRun.RECORD, hb, hcc] at hg
  | ok cc =>
    exact ⟨r', hr', cc, hrb ▸ hcc,
      named_one hx (List.mem_cons_self ..) (by simp [Except.toOption, VStar.Recursive.SampledRun.RECORD, hb, hcc])⟩

/-- **An accepting last move of SPOT's entry ties SPOT's run** to the statement's values. -/
theorem sampledTied_of_accepted {q : ByteArray} {x : Core.Composition.Stated} {log : Log}
    (hA : Accepted Sampled.sampled.hosted.spec q x (resultOf log).log) : SampledTied x.values (resultOf log) :=
  sampledTied_of_readers rfl hA

/-! ## In a list, in remote's list, and remote's spec -/

/-- **The policy's entry, as a list that ties it as remote's does holds it, is sound at 0** for `PolicyTied` of its
run up to its bit, at the parameters it takes from the statement. -/
theorem policyTied_listed {same : List String} {ties : List Core.Composition.Tie}
    (hr : Core.Composition.readers same ties (InferenceOnlyVerifier.Protocol.protocol : BlobProtocol).toProtocol =
      Core.Composition.readers Remote.V1.tied Remote.V1.ties
        (InferenceOnlyVerifier.Protocol.protocol : BlobProtocol).toProtocol)
    (pp : Json) (x : Core.Composition.Stated) (device : Party → Nat → Capabilities) (fuel : Nat) :
    (Remote.V1.policyOf same ties).listed.spec.SoundFor pp x device fuel
      (fun run => ∃ q, (Remote.V1.policyOf same ties).paramsIn pp x = .ok q ∧ PolicyTied x.values (resultOf run.log))
      0 :=
  listedSound (Remote.V1.policyOf same ties) (fun _ x R => PolicyTied x.values R)
    (fun q x => soundOfAccepted (Remote.V1.policyOf same ties).hosted.spec q x (PolicyTied x.values) fun _ hA =>
      policyTied_of_readers hr hA) pp x device fuel

/-- **Pearl+'s entry, as a list that ties it as remote's does holds it, is sound at 0** for `WorkTied` of its run up
to its bit, at the parameters it takes from the statement. -/
theorem workTied_listed {same : List String} {ties : List Core.Composition.Tie}
    (hr : Core.Composition.readers same ties PouwVerifier.PearlPlus.Protocol.protocol.toProtocol =
      Core.Composition.readers Remote.V1.tied Remote.V1.ties PouwVerifier.PearlPlus.Protocol.protocol.toProtocol)
    (pp : Json) (x : Core.Composition.Stated) (device : Party → Nat → Capabilities) (fuel : Nat) :
    (Remote.V1.workOf same ties).listed.spec.SoundFor pp x device fuel
      (fun run => ∃ q, (Remote.V1.workOf same ties).paramsIn pp x = .ok q ∧ WorkTied x.values (resultOf run.log)) 0 :=
  listedSound (Remote.V1.workOf same ties) (fun _ x R => WorkTied x.values R)
    (fun q x => soundOfAccepted (Remote.V1.workOf same ties).hosted.spec q x (WorkTied x.values) fun _ hA =>
      workTied_of_readers hr hA) pp x device fuel

/-- **SPOT's entry, as a list that ties it as remote's does holds it, is sound at 0** for `SampledTied` of its run up
to its bit, at the parameters it takes from the statement. -/
theorem sampledTied_listed {same : List String} {ties : List Core.Composition.Tie}
    (hs : Core.Composition.readers same ties VStar.Recursive.Sampled.protocol.toProtocol =
      Core.Composition.readers Remote.V1.tied Remote.V1.ties VStar.Recursive.Sampled.protocol.toProtocol)
    (pp : Json) (x : Core.Composition.Stated) (device : Party → Nat → Capabilities) (fuel : Nat) :
    (Remote.V1.sampledOf same ties).listed.spec.SoundFor pp x device fuel
      (fun run => ∃ q, (Remote.V1.sampledOf same ties).paramsIn pp x = .ok q ∧
        SampledTied x.values (resultOf run.log)) 0 :=
  listedSound (Remote.V1.sampledOf same ties) (fun _ x R => SampledTied x.values R)
    (fun q x => soundOfAccepted (Remote.V1.sampledOf same ties).hosted.spec q x (SampledTied x.values) fun _ hA =>
      sampledTied_of_readers hs hA) pp x device fuel

theorem policyTied_prefix {values : List (String × ByteArray)} {X Y : Log}
    (h : ∃ C, X.of .verifier ++ C = Y.of .verifier) (hX : PolicyTied values { log := X }) :
    PolicyTied values { log := Y } := by
  obtain ⟨e, he, rest⟩ := hX
  exact ⟨e, message_prefix h he, rest⟩

theorem workTied_prefix {values : List (String × ByteArray)} {X Y : Log}
    (h : ∃ C, X.of .verifier ++ C = Y.of .verifier) (hX : WorkTied values { log := X }) :
    WorkTied values { log := Y } := by
  obtain ⟨e, he, rest⟩ := hX
  exact ⟨e, message_prefix h he, rest⟩

theorem sampledTied_prefix {values : List (String × ByteArray)} {X Y : Log}
    (h : ∃ C, X.of .verifier ++ C = Y.of .verifier) (hX : SampledTied values { log := X }) :
    SampledTied values { log := Y } := by
  obtain ⟨e, he, rest⟩ := hX
  exact ⟨e, message_prefix h he, rest⟩

theorem policyListHolds (pp : (Spec.all Policy.specs).Params) (x : (Spec.all Policy.specs).Statement)
    (device : Party → Nat → Capabilities) (fuel : Nat) :
    (Spec.all Policy.specs).SoundFor pp x device fuel
      (fun run => ∃ q, Policy.policy.paramsIn pp.1 x.1 = .ok q ∧ PolicyTied x.1.values (resultOf (run.log.inside 0)))
      0 := by
  obtain ⟨p0, p1, p2, ⟨⟩⟩ := pp
  obtain ⟨x0, x1, x2, ⟨⟩⟩ := x
  have h := AllWith.allSoundWith Policy.specs (p0, p1, p2, ()) (x0, x1, x2, ()) 0
    (fun R => ∃ q, Policy.policy.paramsIn p0 x0 = .ok q ∧ PolicyTied x0.values R) 0
  exact h.1 rfl (by decide) (fun device fuel => policyTied_listed rfl p0 x0 device fuel)
    ⟨fun h => absurd rfl h, fun _ _ hi hp => policy_apart_work hp hi,
      fun _ _ hi hp => policy_apart_sampled hp hi, trivial⟩ device fuel

theorem workListHolds (pp : (Spec.all Policy.specs).Params) (x : (Spec.all Policy.specs).Statement)
    (device : Party → Nat → Capabilities) (fuel : Nat) :
    (Spec.all Policy.specs).SoundFor pp x device fuel
      (fun run => ∃ q, Work.work.paramsIn pp.2.1 x.2.1 = .ok q ∧
        WorkTied x.2.1.values (resultOf (run.log.inside 1))) 0 := by
  obtain ⟨p0, p1, p2, ⟨⟩⟩ := pp
  obtain ⟨x0, x1, x2, ⟨⟩⟩ := x
  have h := AllWith.allSoundWith Policy.specs (p0, p1, p2, ()) (x0, x1, x2, ()) 1
    (fun R => ∃ q, Work.work.paramsIn p1 x1 = .ok q ∧ WorkTied x1.values R) 0
  exact h.2.1 rfl (by decide) (fun device fuel => workTied_listed rfl p1 x1 device fuel)
    ⟨fun _ _ hi hp => policy_apart_work hi hp, fun h => absurd rfl h, fun _ _ hi hp => work_apart_sampled hp hi,
      trivial⟩ device fuel

theorem sampledListHolds (pp : (Spec.all Policy.specs).Params) (x : (Spec.all Policy.specs).Statement)
    (device : Party → Nat → Capabilities) (fuel : Nat) :
    (Spec.all Policy.specs).SoundFor pp x device fuel
      (fun run => ∃ q, Sampled.sampled.paramsIn pp.2.2.1 x.2.2.1 = .ok q ∧
        SampledTied x.2.2.1.values (resultOf (run.log.inside 2))) 0 := by
  obtain ⟨p0, p1, p2, ⟨⟩⟩ := pp
  obtain ⟨x0, x1, x2, ⟨⟩⟩ := x
  have h := AllWith.allSoundWith Policy.specs (p0, p1, p2, ()) (x0, x1, x2, ()) 2
    (fun R => ∃ q, Sampled.sampled.paramsIn p2 x2 = .ok q ∧ SampledTied x2.values R) 0
  exact h.2.2.1 rfl (by decide) (fun device fuel => sampledTied_listed rfl p2 x2 device fuel)
    ⟨fun _ _ hi hp => policy_apart_sampled hi hp, fun _ _ hi hp => work_apart_sampled hi hp, fun h => absurd rfl h,
      trivial⟩ device fuel

/-- The run inside remote's that `k` names, on the statement the verifier read. -/
abbrev AdaptiveAt (P : Core.Composition.ListStatement → Run → Prop) (k : Nat) (run : Run) : Prop :=
  ∃ e, (run.log.of .verifier).message 0 = some e ∧ ∃ x, Core.Composition.ListStatement.read e.bytes = .ok x ∧
    P x { log := (run.log.inside 1).inside k }

theorem tiedRemote (k : Nat) (T : List (String × ByteArray) → Run → Prop)
    (hT : ∀ values (R : Run) (Y : Log), (∃ C, R.log.of .verifier ++ C = Y.of .verifier) → T values R →
      T values { log := Y })
    (I : (Spec.all Policy.specs).Params → Core.Composition.ListStatement → Prop)
    (hL : ∀ pp (x : Core.Composition.ListStatement) device fuel, (Spec.all Policy.specs).SoundFor pp
      (Core.Composition.statements x Remote.V1.entries) device fuel
      (fun run => I pp x ∧ T x.values (resultOf (run.log.inside k))) 0)
    (pp : Policy.remote.Params) (x : Policy.remote.Statement) (device : Party → Nat → Capabilities) (fuel : Nat) :
    Policy.remote.SoundFor pp x device fuel (AdaptiveAt (fun x R => T x.values R) k) 0 := by
  have h := remoteSound k (fun pp x R => I pp x ∧ T x.values R) (fun _ _ _ _ h ⟨hi, hR⟩ => ⟨hi, hT _ _ _ h hR⟩)
    hL pp x device fuel
  exact soundForMono Policy.remote pp x device fuel _ _ 0 0
    (fun _ ⟨e, he, x, hx, _, hR⟩ => ⟨e, he, x, hx, hR⟩) le_rfl h

theorem tiesHold : TiesHold := by
  intro pp x device fuel
  have hP := tiedRemote 0 PolicyTied (fun _ _ _ h hX => policyTied_prefix h hX)
    (fun pp x => ∃ q, Policy.policy.paramsIn pp.1 (x.stated Policy.policy.hosted.spec.id) = .ok q)
    (fun pp x device fuel => soundForMono _ pp _ device fuel _ _ 0 0 (fun _ ⟨q, hq, hR⟩ => ⟨⟨q, hq⟩, hR⟩) le_rfl
      (policyListHolds pp _ device fuel)) pp x device fuel
  have hW := tiedRemote 1 WorkTied (fun _ _ _ h hX => workTied_prefix h hX)
    (fun pp x => ∃ q, Work.work.paramsIn pp.2.1 (x.stated Work.work.hosted.spec.id) = .ok q)
    (fun pp x device fuel => soundForMono _ pp _ device fuel _ _ 0 0 (fun _ ⟨q, hq, hR⟩ => ⟨⟨q, hq⟩, hR⟩) le_rfl
      (workListHolds pp _ device fuel)) pp x device fuel
  have hS := tiedRemote 2 SampledTied (fun _ _ _ h hX => sampledTied_prefix h hX)
    (fun pp x => ∃ q, Sampled.sampled.paramsIn pp.2.2.1 (x.stated Sampled.sampled.hosted.spec.id) = .ok q)
    (fun pp x device fuel => soundForMono _ pp _ device fuel _ _ 0 0 (fun _ ⟨q, hq, hR⟩ => ⟨⟨q, hq⟩, hR⟩) le_rfl
      (sampledListHolds pp _ device fuel)) pp x device fuel
  have h := soundForAnd Policy.remote pp x device fuel _ _ 0 _ hP
    (soundForAnd Policy.remote pp x device fuel _ _ 0 0 hW hS)
  refine soundForMono Policy.remote pp x device fuel _ _ _ 0 ?_ (by simp) h
  rintro run ⟨⟨e, he, y, hy, hp⟩, ⟨e', he', y', hy', hw⟩, ⟨e'', he'', y'', hy'', hs⟩⟩
  obtain rfl : e' = e := Option.some.inj (he'.symm.trans he)
  obtain rfl : e'' = e' := Option.some.inj (he''.symm.trans he')
  obtain rfl : y' = y := Except.ok.inj (hy'.symm.trans hy)
  obtain rfl : y'' = y' := Except.ok.inj (hy''.symm.trans hy')
  exact ⟨e'', he'', y'', hy'', hp, hw, hs⟩

end Properties.Remote.Joined
