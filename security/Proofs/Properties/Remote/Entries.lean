module

public import Proofs.Properties.Remote.Policy
public import Proofs.Properties.Spec.AdaptiveAll

/-!
# Remote's entries, as its list holds them: what each uses, and what its soundness gives

Each entry as the list holds it takes its parameters and its statement from the list's (`Core.Spec.taking`), so it uses
only what its own spec uses at some parameters and statement (`uses_taking`), and an entry of a subprotocol's own rounds
its run's id or what that run's order names (`uses_ofRun`). The policy's entry uses its own id alone
(`uses_policy`); Pearl+'s uses its own, that of `forEach(matmul)` and that of one matrix multiplication (`uses_work`), and
SPOT's its own (`uses_sampled`), so no two of them use one id, in any lists (`policy_apart_work`,
`policy_apart_sampled`, `work_apart_sampled`). An entry is sound at the parameters it takes where its spec is sound at every
parameters (`listedSound`, by `Core.Spec.takingSound`, or `Core.Spec.takingRefused` where it takes none). What the
verifier holds of an entry's run up to its bit inside a list's run up to its bit, it holds of the beginning of the
entry's run inside the list's run (`held_inside`), and a message of a log is the same of every log it begins
(`message_prefix`), so remote's spec is sound for what the list is sound for of an entry's run, where what is said of
it holds of every longer run (`remoteSound`, by `Core.Spec.adaptiveAllSound`).
-/

@[expose] public section

namespace Properties.Remote

open Core Core.Spec
open Lean (Json)

theorem names_round {i : String} {W : Type} {m : Message W} {next : Option ByteArray → Order W}
    (h : Names i (Order.round m next)) : ∃ r, Names i (next r) := by
  cases h
  exact ⟨_, ‹_›⟩

theorem not_names_last {i : String} {W : Type} {check : View Unit → Flock.V Unit} :
    ¬ Names i (Order.last check : Order W) := by
  intro h
  cases h

theorem names_run {i : String} {W W' : Type} {id : String} {input : W → Held → W'} {parties : List Party}
    {inner : Order W'} {next : Order W} (h : Names i (Order.run id input parties inner next)) :
    i = id ∨ Names i inner ∨ Names i next := by
  cases h
  · exact .inl rfl
  · exact .inr (.inl ‹_›)
  · exact .inr (.inr ‹_›)

theorem names_also {i : String} {W : Type} (extra : View Unit → Flock.V Unit) (O : Order W) :
    Names i (O.also extra) → Names i O := by
  induction O with
  | round m next ih =>
    intro h
    rw [Order.also] at h
    obtain ⟨r, h⟩ := names_round h
    exact .round m next r (ih r h)
  | run id input parties inner next _ ihn =>
    intro h
    rw [Order.also] at h
    rcases names_run h with rfl | h | h
    · exact .here input parties inner next
    · exact .inner id input parties inner next h
    · exact .next id input parties inner next (ihn h)
  | last check =>
    intro h
    rw [Order.also] at h
    exact absurd h not_names_last

/-- A run of `S` for each member names `S`'s id, an id that `S`'s order names, or one that `next` names. -/
theorem names_each {i : String} (S : Spec) (pp : S.Params) {W : Type} (input : W → Nat → S.Input) (next : Order W)
    (L : List (S.Statement × Nat)) :
    Names i (L.foldr (fun (x, k) rest => S.run pp x (fun w => input w k) rest) next) →
      i = S.id ∨ (∃ x, Names i (S.order pp x)) ∨ Names i next := by
  induction L with
  | nil => exact fun h => .inr (.inr h)
  | cons a L ih =>
    intro h
    rcases names_run h with h | h | h
    · exact .inl h
    · exact .inr (.inl ⟨_, h⟩)
    · exact ih h

/-- What a spec taking its parameters and its statement from others uses, its own spec uses at some of them. -/
theorem uses_taking {S : Spec} {P X : Type} {each : P → X → Flock.V (S.Params × S.Statement)} {pp : P} {x : X}
    {i : String} (h : Uses (S.taking S.id each) pp x i) : i = S.id ∨ ∃ pp' x', Names i (S.order pp' x') := by
  rcases h with h | h
  · exact .inl h
  · simp only [Spec.taking] at h
    split at h
    · exact .inr ⟨_, _, h⟩
    · exact absurd h not_names_last

/-- An entry as its list holds it uses its own id, or what its spec's order names at some parameters and statement. -/
theorem uses_listed {e : Composition.Entry} {pp : Json} {x : Composition.Stated} {i : String}
    (h : Uses e.listed.spec pp x i) : i = e.hosted.spec.id ∨ ∃ pp' x', Uses e.hosted.spec pp' x' i := by
  rcases uses_taking h with h | ⟨pp', x', h⟩
  · exact .inl h
  · exact .inr ⟨pp', x', .inr h⟩

/-- The entry of a subprotocol's own rounds uses its run's id, or what its run's order names at some parameters and
statement. -/
theorem uses_ofRun {same : List String} {ties : List Composition.Tie} {P : Protocol} {h : Hosted}
    {outputs : Json → h.spec.Statement}
    {case : h.spec.Params → Held → Flock.V (ByteArray × ByteArray × ByteArray)}
    {pp : (Composition.Entry.ofRun same ties P h outputs case).hosted.spec.Params}
    {x : (Composition.Entry.ofRun same ties P h outputs case).hosted.spec.Statement} {i : String}
    (hu : Uses (Composition.Entry.ofRun same ties P h outputs case).hosted.spec pp x i) :
    i = h.spec.id ∨ ∃ pp' x', Names i (h.spec.order pp' x') := by
  rcases hu with hu | hu
  · exact .inl hu
  · exact .inr ⟨_, _, names_also _ _ hu⟩

theorem uses_entry {same : List String} {ties : List Composition.Tie}
    {pp : (Composition.Entry.ofCheck same ties InferenceOnlyVerifier.Protocol.protocol).hosted.spec.Params}
    {x : (Composition.Entry.ofCheck same ties InferenceOnlyVerifier.Protocol.protocol).hosted.spec.Statement}
    {i : String}
    (h : Uses (Composition.Entry.ofCheck same ties InferenceOnlyVerifier.Protocol.protocol).hosted.spec pp x i) :
    i = InferenceOnlyVerifier.Protocol.protocolId := by
  rcases h with h | h
  · exact h
  · exfalso
    have h := names_also _ _ h
    obtain ⟨_, h⟩ := names_round h
    obtain ⟨_, h⟩ := names_round h
    simp only [Protocol.ending, ite_true] at h
    obtain ⟨_, h⟩ := names_round h
    exact not_names_last h

theorem uses_policy {same : List String} {ties : List Composition.Tie} {pp : Json} {x : Composition.Stated}
    {i : String} (h : Uses (Remote.V1.policyOf same ties).listed.spec pp x i) :
    i = InferenceOnlyVerifier.Protocol.protocolId := by
  rcases uses_listed h with h | ⟨_, _, h⟩
  · exact h
  · exact uses_entry h

theorem uses_spec_work {same : List String} {ties : List Composition.Tie}
    {pp : (Remote.V1.workOf same ties).hosted.spec.Params}
    {x : (Remote.V1.workOf same ties).hosted.spec.Statement} {i : String}
    (h : Uses (Remote.V1.workOf same ties).hosted.spec pp x i) :
    i = PouwVerifier.PearlPlus.Protocol.protocolId ∨ i = PouwVerifier.PearlPlus.MatmulSpec.forEach.id ∨
      i = PouwVerifier.PearlPlus.MatmulSpec.ID := by
  rcases h with h | h
  · exact .inl h
  · have h := names_also _ _ h
    simp only [PouwVerifier.PearlPlus.RunSpec.afterServingHosted, PouwVerifier.PearlPlus.RunSpec.afterServing] at h
    obtain ⟨_, h⟩ := names_round h
    split at h
    · exact absurd h not_names_last
    obtain ⟨_, h⟩ := names_round h
    obtain ⟨_, h⟩ := names_round h
    obtain ⟨_, h⟩ := names_round h
    obtain ⟨_, h⟩ := names_round h
    split at h
    · exact absurd h not_names_last
    obtain ⟨_, h⟩ := names_round h
    split at h
    · exact absurd h not_names_last
    rcases names_run h with h | h | h
    · exact .inr (.inl h)
    · rcases names_each _ _ _ _ _ h with h | ⟨_, h⟩ | h
      · exact .inr (.inr h)
      · obtain ⟨_, h⟩ := names_round h
        exact absurd h not_names_last
      · exact absurd h not_names_last
    · exact absurd h not_names_last

theorem uses_work {same : List String} {ties : List Composition.Tie}
    {pp : Json} {x : Composition.Stated} {i : String}
    (h : Uses (Remote.V1.workOf same ties).listed.spec pp x i) :
    i = PouwVerifier.PearlPlus.Protocol.protocolId ∨ i = PouwVerifier.PearlPlus.MatmulSpec.forEach.id ∨
      i = PouwVerifier.PearlPlus.MatmulSpec.ID := by
  rcases uses_listed h with h | ⟨_, _, h⟩
  · exact .inl h
  · exact uses_spec_work h

theorem uses_spec_sampled {same : List String} {ties : List Composition.Tie}
    {pp : (Remote.V1.sampledOf same ties).hosted.spec.Params}
    {x : (Remote.V1.sampledOf same ties).hosted.spec.Statement} {i : String}
    (h : Uses (Remote.V1.sampledOf same ties).hosted.spec pp x i) :
    i = VStar.Recursive.Sampled.PROTOCOL := by
  rcases h with h | h
  · exact h
  · exfalso
    have h := names_also _ _ h
    simp only [VStar.Recursive.SampledRun.hosted, VStar.Recursive.SampledRun.spec] at h
    obtain ⟨_, h⟩ := names_round h
    split at h
    · exact not_names_last h
    obtain ⟨_, h⟩ := names_round h
    obtain ⟨_, h⟩ := names_round h
    obtain ⟨_, h⟩ := names_round h
    exact not_names_last h

theorem uses_sampled {same : List String} {ties : List Composition.Tie}
    {pp : Json} {x : Composition.Stated} {i : String}
    (h : Uses (Remote.V1.sampledOf same ties).listed.spec pp x i) :
    i = VStar.Recursive.Sampled.PROTOCOL := by
  rcases uses_listed h with h | ⟨_, _, h⟩
  · exact h
  · exact uses_spec_sampled h

theorem policy_apart_work {same same' : List String} {ties ties' : List Composition.Tie} {pp pp' : Json}
    {x x' : Composition.Stated} {i : String}
    (h : Uses (Remote.V1.policyOf same ties).listed.spec pp x i)
    (h' : Uses (Remote.V1.workOf same' ties').listed.spec pp' x' i) : False := by
  rw [uses_policy h] at h'
  rcases uses_work h' with h | h | h <;> exact absurd h (by decide)

theorem policy_apart_sampled {same same' : List String} {ties ties' : List Composition.Tie} {pp pp' : Json}
    {x x' : Composition.Stated} {i : String}
    (h : Uses (Remote.V1.policyOf same ties).listed.spec pp x i)
    (h' : Uses (Remote.V1.sampledOf same' ties').listed.spec pp' x' i) : False := by
  rw [uses_policy h] at h'
  exact absurd (uses_sampled h') (by decide)

theorem work_apart_sampled {same same' : List String} {ties ties' : List Composition.Tie} {pp pp' : Json}
    {x x' : Composition.Stated} {i : String}
    (h : Uses (Remote.V1.workOf same ties).listed.spec pp x i)
    (h' : Uses (Remote.V1.sampledOf same' ties').listed.spec pp' x' i) : False := by
  rw [uses_sampled h'] at h
  rcases uses_work h with h | h | h <;> exact absurd h (by decide)

/-- **An entry, as its list holds it, is sound at 0** for `G` of its run up to its bit at the parameters it takes from
the statement, where its spec is sound at 0 for `G` at every parameters, on the statement the entry gives. -/
theorem listedSound (e : Composition.Entry) (G : e.hosted.spec.Params → Composition.Stated → Run → Prop)
    (hS : ∀ q x device fuel,
      e.hosted.spec.SoundFor q (e.stated x) device fuel (fun run => G q x (resultOf run.log)) 0)
    (pp : Json) (x : Composition.Stated) (device : Party → Nat → Capabilities) (fuel : Nat) :
    e.listed.spec.SoundFor pp x device fuel (fun run => ∃ q, e.paramsIn pp x = .ok q ∧ G q x (resultOf run.log)) 0 := by
  obtain ⟨q, hq⟩ | ⟨why, hq⟩ : (∃ q, e.paramsIn pp x = .ok q) ∨ ∃ why, e.paramsIn pp x = .error why := by
    cases e.paramsIn pp x
    · exact .inr ⟨_, rfl⟩
    · exact .inl ⟨_, rfl⟩
  · have he : (fun pp x => do pure (← e.paramsIn pp x, e.stated x) : Json → Composition.Stated → Flock.V _) pp x =
        .ok (q, e.stated x) := by simp only [hq]; rfl
    have h1 := takingSound e.hosted.spec (fun pp x => do pure (← e.paramsIn pp x, e.stated x)) pp x q (e.stated x)
      device fuel (fun run => G q x (resultOf run.log)) 0 he (hS q x device fuel)
    have h2 := soundForMono (e.hosted.spec.taking e.hosted.spec.id
      (fun pp x => do pure (← e.paramsIn pp x, e.stated x))) pp x device fuel (fun run => G q x (resultOf run.log))
      (fun run => ∃ q, e.paramsIn pp x = .ok q ∧ G q x (resultOf run.log)) 0 0 (fun _ h => ⟨q, hq, h⟩) le_rfl h1
    exact h2
  · have he : (fun pp x => do pure (← e.paramsIn pp x, e.stated x) : Json → Composition.Stated → Flock.V _) pp x =
        .error why := by simp only [hq]; rfl
    exact takingRefused e.hosted.spec e.hosted.spec.id (fun pp x => do pure (← e.paramsIn pp x, e.stated x)) pp x why
      device fuel _ he

/-- The list of remote's entries on the statement its text gives. -/
abbrev allOn : Hosted :=
  (Hosted.all (Remote.V1.entries.map Composition.Entry.listed)).on
    (Hosted.all (Remote.V1.entries.map Composition.Entry.listed)).spec.id Composition.ListStatement.ofJson
    fun x => Composition.statements x Remote.V1.entries

/-- How remote's spec reads the statement the prover says. -/
abbrev readOf (bytes : ByteArray) : Flock.V allOn.spec.Statement := do
  allOn.statement (← Flock.JsonParse.parse ((String.fromUTF8? bytes).getD ""))

theorem remote_parties : (allOn.spec.parties ++ [Party.prover, Party.verifier]).eraseDups.length ≤ 2 := by decide

theorem toBit_prefix (L : Log) : ∃ C, toBit L ++ C = L := by
  unfold toBit
  split
  · rename_i j _
    refine ⟨L.extract (L.size - j) L.size, ?_⟩
    rw [Array.extract_append_extract, Nat.zero_min, Nat.max_eq_right (Nat.sub_le _ _)]
    simp
  · exact ⟨L, by simp⟩

/-- A message of a log is the same message of every log it begins. -/
theorem message_prefix {X Y : Log} (h : ∃ C, X ++ C = Y) {k : Nat} {e : Entry} (hk : X.message k = some e) :
    Y.message k = some e := by
  obtain ⟨C, rfl⟩ := h
  rw [message_append_of C (by simp [hk])]
  exact hk

/-- What the verifier holds of entry `k`'s run up to its bit, inside a list's run up to its bit, begins what it holds
of entry `k`'s run inside the list's run. -/
theorem held_inside (L : Log) (k : Nat) :
    ∃ C, (resultOf ((resultOf L).log.inside k)).log.of .verifier ++ C = (L.inside k).of .verifier := by
  obtain ⟨C₁, h₁⟩ := toBit_prefix (shared L)
  obtain ⟨C₂, h₂⟩ := toBit_prefix (shared ((resultOf L).log.inside k))
  refine ⟨C₂.of .verifier ++ (C₁.inside k).of .verifier, ?_⟩
  have hL : (((resultOf L).log.inside k).of .verifier) ++ (C₁.inside k).of .verifier = (L.inside k).of .verifier := by
    rw [← of_append, ← inside_append, show (resultOf L).log = toBit (shared L) from rfl, h₁, ← AllSim.of_inside,
      of_shared, AllSim.of_inside]
  rw [← hL, ← Array.append_assoc, ← of_append]
  change (toBit (shared ((resultOf L).log.inside k)) ++ C₂).of _ ++ _ = _
  rw [h₂, of_shared]

/-- **Remote's spec is sound at 0 for what its list is sound at 0 for, of entry `k`'s run**, on the statement the
verifier read, where what is said of that run holds of every run of which the verifier holds more. -/
theorem remoteSound (k : Nat) (P : (Spec.all Policy.specs).Params → Composition.ListStatement → Run → Prop)
    (hP : ∀ pp x (R : Run) (Y : Log), (∃ C, R.log.of .verifier ++ C = Y.of .verifier) → P pp x R →
      P pp x { log := Y })
    (hL : ∀ pp (x : Composition.ListStatement) device fuel, (Spec.all Policy.specs).SoundFor pp
      (Composition.statements x Remote.V1.entries) device fuel (fun run => P pp x (resultOf (run.log.inside k))) 0)
    (pp : Policy.remote.Params) (x : Policy.remote.Statement) (device : Party → Nat → Capabilities) (fuel : Nat) :
    Policy.remote.SoundFor pp x device fuel (fun run => ∃ e, (run.log.of .verifier).message 0 = some e ∧
      ∃ x, Composition.ListStatement.read e.bytes = .ok x ∧ P pp x { log := (run.log.inside 1).inside k }) 0 := by
  have h := adaptiveAllSound Policy.specs _ (fun x => Composition.statements x Remote.V1.entries) "verity/remote/v1"
    (fun _ => Core.Hosted.MESSAGE) readOf pp k (P pp) 0 rfl remote_parties (by decide) (hL pp) device fuel
  refine soundForMono Policy.remote pp x device fuel _ _ 0 0 ?_ le_rfl h
  rintro run ⟨e, he, x, hx, hR⟩
  exact ⟨e, he, x, hx, hP pp x _ _ (held_inside (run.log.inside 1) k) hR⟩

end Properties.Remote
