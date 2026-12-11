module

public import Properties.Verity.Game
public import Proofs.Properties.Verity.PearlPlusTiles

/-!
# A composite read off its list

A composite is the list of its subprotocols' ids (`Verity.Registration.Composite`), and what the game reads of one is
a function of that list (`Properties.Verity.Game`): its subprotocols, each one's compiled check, the ties between them
and its verifier. These are the facts about those functions, at every list and at the two that have names.

* **At every list.** A subprotocol is one of a composite's exactly when the composite lists its id there
  (`mem_subprotocols`), and its compiled check there is its own (`component_eq_some`), one of the composite's components
  (`component_mem`, `mem_componentsOf`). PoUW's is Pearl+'s run verdict on each pass's or each tile's files where the
  list names Pearl+'s id and H1's period credit elsewhere (`Subprotocol.protocolAt`). At every list the subprotocols' ids are distinct
  (`Subprotocol.id_injective`), so a composite names each of its components' ids once (`ids_nodup`) and a component is
  the check of the one subprotocol with its id (`component_of_id`, `component_of_onBlobs` on the blobs sent).
* **At onsite and remote.** The code verifier is the code's: `Core.Onsite.protocol` and `Core.Remote.V1.protocol`
  (`codeVerifier_onsite`, `codeVerifier_remote`), the composite the code builds from the list (`ofIds_onsite`,
  `ofIds_remote`) and lists beside it (`verifier_mem`), with the code's components (`codeComponentsOf_onsite`,
  `codeComponentsOf_remote`) and ties (`ties_onsite`, `ties_remote`). What the code's composite accepts, the game's
  verifier accepts, on the same bytes (`verifier_onsite`, `verifier_remote`). The spec's two lists are the code's components' ids (`ids_onsite`,
  `ids_remote`).
* **At remote's plain sibling.** Its subprotocols are remote's with the rows check in v0's place
  (`componentsOf_plain`), and the code builds no verifier from its list: `Core.Composites.ofIds` refuses it by name
  (`ofIds_plain`).
-/

@[expose] public section

namespace Verity

open Core

namespace Subprotocol

theorem mem_all (a : Subprotocol) : a ∈ Subprotocol.all := by cases a <;> decide

/-- At every composite, the subprotocols' ids are distinct. -/
theorem ids_nodup (k : Verity.Registration.Composite) : (Subprotocol.all.map (·.idAt k)).Nodup := by
  by_cases h : PouwVerifier.PearlPlus.Protocol.protocolId ∈ k <;> by_cases hr : rowsId ∈ k <;>
    simp only [Subprotocol.all, List.map_cons, List.map_nil, idAt, protocolAt, h, hr, ↓reduceIte, rowsCheck] <;>
    decide

/-- At every composite, a protocol id names at most one subprotocol. -/
theorem id_injective {k : Verity.Registration.Composite} {a b : Subprotocol} (h : a.idAt k = b.idAt k) : a = b := by
  exact List.inj_on_of_nodup_map (ids_nodup k) (mem_all a) (mem_all b) h

end Subprotocol

variable {k : Verity.Registration.Composite} {a : Subprotocol} {P : BlobProtocol}

/-- **Composite `k`'s compiled check for subprotocol `a` is `a`'s own there**, where `k` lists its id. -/
theorem component_eq_some : component k a = some P ↔ a.idAt k ∈ k ∧ P = a.protocolAt k := by
  unfold component
  split
  next h => exact ⟨fun e => ⟨h, (Option.some.inj e).symm⟩, fun e => congrArg some e.2.symm⟩
  next h => exact ⟨fun e => (by cases e), fun e => absurd e.1 h⟩

/-- **A composite's subprotocols are the ones whose ids it lists.** -/
theorem mem_subprotocols : a ∈ subprotocols k ↔ a.idAt k ∈ k := by
  unfold subprotocols component
  by_cases h : a.idAt k ∈ k <;> simp [h]

theorem component_of_mem (h : a ∈ subprotocols k) : component k a = some (a.protocolAt k) :=
  component_eq_some.2 ⟨mem_subprotocols.1 h, rfl⟩

theorem component_mem (h : component k a = some P) : P ∈ componentsOf k := by
  obtain ⟨hm, rfl⟩ := component_eq_some.1 h
  exact List.mem_map.2 ⟨a, List.mem_filter.2 ⟨a.mem_all, decide_eq_true hm⟩, rfl⟩

/-- Each of a composite's components is the compiled check of one of its subprotocols. -/
theorem mem_componentsOf (h : P ∈ componentsOf k) : ∃ a, component k a = some P := by
  obtain ⟨a, ha, rfl⟩ := List.mem_map.1 h
  exact ⟨a, component_eq_some.2 ⟨of_decide_eq_true (List.mem_filter.1 ha).2, rfl⟩⟩

/-- Each composite names each of its components' ids once. -/
theorem ids_nodup (k : Verity.Registration.Composite) : ((componentsOf k).map (·.id)).Nodup := by
  unfold componentsOf
  rw [List.map_map]
  exact (Subprotocol.ids_nodup k).sublist (List.filter_sublist.map _)

/-- **A component with subprotocol `a`'s id is `a`'s compiled check.** -/
theorem component_of_id (hP : P ∈ componentsOf k) (hid : P.id = a.idAt k) : component k a = some P := by
  obtain ⟨b, hb⟩ := mem_componentsOf hP
  obtain ⟨-, rfl⟩ := component_eq_some.1 hb
  obtain rfl : b = a := Subprotocol.id_injective hid
  exact hb

/-- **A case at subprotocol `a`'s compiled check is `a`'s**: where one of composite `k`'s components on the blobs sent
is `a`'s compiled check there on them, `a` is one of `k`'s subprotocols. -/
theorem component_of_onBlobs {s : Sent} {Q : Protocol} (hQ : Q ∈ s.components k)
    (h : Q = (a.protocolAt k).onBlobs (Blobs.ofArray s.blobs)) : component k a = some (a.protocolAt k) := by
  obtain ⟨P, hP, rfl⟩ := List.mem_map.1 hQ
  have hc : component k a = some P := component_of_id hP (congrArg (·.id) h)
  exact hc.trans (congrArg some (component_eq_some.1 hc).2)

/-! ## Onsite and remote -/

theorem codeComponentsOf_onsite : codeComponentsOf .onsite = Onsite.components := rfl

theorem codeComponentsOf_remote : codeComponentsOf .remote = Remote.V1.components := rfl

/-- Onsite's list is its components' ids, in the code's order. -/
theorem ids_onsite : Onsite.components.map (·.id) = Verity.Registration.Composite.onsite := by decide

/-- Remote's list is its components' ids, in the code's order. -/
theorem ids_remote : Remote.V1.components.map (·.id) = Verity.Registration.Composite.remote := by decide

theorem tied_onsite : tied .onsite = Onsite.tied := rfl

theorem tied_remote : tied .remote = Remote.V1.tied := rfl

/-- Onsite's ties are the code's: PoUS and PoUB-P2 on one store, and remote's, Pearl+'s run on the policy's record and
its window record the one the policy's record is chained after. -/
theorem ties_onsite : ties .onsite = Onsite.ties := rfl

/-- Remote's ties are the code's: Pearl+'s run on the policy's record, and its window record the one the policy's
record is chained after. -/
theorem ties_remote : ties .remote = Remote.V1.ties := rfl

/-- **Onsite's code verifier is the code's**, `Core.Onsite.protocol`. -/
theorem codeVerifier_onsite : codeVerifier .onsite = Onsite.protocol := rfl

/-- **Remote's code verifier is the code's**, `Core.Remote.V1.protocol`. -/
theorem codeVerifier_remote : codeVerifier .remote = Remote.V1.protocol := rfl

/-- **What `Core.Onsite.protocol` accepts, onsite's verifier in the game accepts**, on the same bytes. -/
theorem verifier_onsite (s : Sent)
    (h : (Onsite.protocol.answer s.params s.commitment s.evidence s.blobs).verdict = .accept) : Accepts .onsite s :=
  PearlPlusTiles.accepts_of_codeAccepts h

/-- **What `Core.Remote.V1.protocol` accepts, remote's verifier in the game accepts**, on the same bytes. -/
theorem verifier_remote (s : Sent)
    (h : (Remote.V1.protocol.answer s.params s.commitment s.evidence s.blobs).verdict = .accept) : Accepts .remote s :=
  PearlPlusTiles.accepts_of_codeAccepts h

/-- **The code builds onsite's code verifier from onsite's list.** -/
theorem ofIds_onsite : Composites.ofIds Verity.Registration.Composite.onsite = .ok (codeVerifier .onsite) := rfl

/-- **The code builds remote's code verifier from remote's list.** -/
theorem ofIds_remote : Composites.ofIds Verity.Registration.Composite.remote = .ok (codeVerifier .remote) := rfl

/-- **Onsite's and remote's code verifiers are the ones the composites' table lists**, each beside its list. -/
theorem verifier_mem (hk : k = .onsite ∨ k = .remote) : (codeVerifier k, k) ∈ Composites.composites := by
  rcases hk with rfl | rfl
  · exact List.mem_cons.2 (Or.inl rfl)
  · exact List.mem_cons.2 (Or.inr (List.mem_cons.2 (Or.inl rfl)))

/-! ## Remote's plain sibling -/

/-- **The plain sibling's subprotocols** are remote's but for the inference-only policy's check: the rows check in v0's
place. -/
theorem componentsOf_plain :
    componentsOf .plain = [rowsCheck, PearlPlusTiles.protocol, VStar.Recursive.Sampled.protocol] := rfl

/-- **The code refuses the plain sibling's list**, by name: no verifier the code builds is the plain sibling's. -/
theorem ofIds_plain : Composites.ofIds Verity.Registration.Composite.plain = .error Composites.plainRefusal := rfl

end Verity
