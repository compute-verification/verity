module

public import CoreOnsite
public import Proofs.Properties.Remote.Entries
public import Proofs.Properties.Spec.Rounds

/-!
# On site's entries, as its list holds them: what each uses

The orders of communication's, space's, bandwidth's and the wipe's runs are folds of rounds, which name no run inside
(`Core.Spec.names_foldr`), so each of those entries uses its own id alone (`uses_communication`, `uses_space`,
`uses_bandwidth`, `uses_wiped`, by `Properties.Remote.uses_ofRun`). The policy's, Pearl+'s and SPOT's entries use what
they use in remote's list (`Properties.Remote.uses_policy`, `uses_work`, `uses_sampled`), at on site's ties. So no
other entry uses an id the wipe's uses (`communication_apart_wiped` and the five beside it), nor one space's uses
(`communication_apart_space` and the four beside it, with `space_apart_wiped`), and communication's uses none
bandwidth's uses (`communication_apart_bandwidth`).
-/

@[expose] public section

namespace Properties.Onsite

open Core Core.Spec Properties.Remote
open Lean (Json)

theorem names_wipe {P : Protocol} {pp : MemoryAttester.WipeSpec.Params} {x : Json} {i : String} :
    ¬ Names i (MemoryAttester.WipeSpec.order P pp x) := by
  intro h
  rw [MemoryAttester.WipeSpec.order] at h
  replace h := names_round_next (names_round_next h)
  replace h := names_foldr (MemoryAttester.WipeSpec.fillChunk pp) (fun _ _ h => names_round_next h) _ _ h
  replace h := names_round_next (names_round_next (names_round_next h))
  replace h := names_foldr (MemoryAttester.WipeSpec.read pp) (fun _ _ h => names_round_next (names_round_next h)) _ _ h
  exact not_names_last (names_round_next (names_round_next (names_round_next (names_round_next h))))

theorem names_communication {pp : NetworkVerifier.RunSpec.Params} {x : Json} {i : String} :
    ¬ Names i (NetworkVerifier.RunSpec.order pp x) := by
  intro h
  rw [NetworkVerifier.RunSpec.order] at h
  replace h := names_foldr (NetworkVerifier.RunSpec.epoch pp) (fun _ _ h => by
    rw [NetworkVerifier.RunSpec.epoch] at h
    exact names_foldr (fun (m : Message Unit) (rest : Order Unit) => Order.round m fun _ => rest)
      (fun _ _ h => names_round_next h) _ _ h) _ _ (names_round_next h)
  exact not_names_last (names_round_next (names_round_next h))

theorem names_exchanges {pp : PousVerifier.RunSpec.Params} {count : Nat} {index : Nat → Held → ByteArray}
    {next : Order Unit} {i : String}
    (h : Names i (PousVerifier.RunSpec.exchanges pp count index next)) : Names i next := by
  rw [PousVerifier.RunSpec.exchanges] at h
  exact names_foldr _ (fun _ _ h => by
    rw [PousVerifier.RunSpec.exchange] at h
    exact names_round_next (names_round_next h)) _ _ h

theorem names_space {P : Protocol} {pp : PousVerifier.RunSpec.Params} {x : Json} {i : String} :
    ¬ Names i (PousVerifier.RunSpec.order P pp x) := by
  intro h
  rw [PousVerifier.RunSpec.order] at h
  replace h := names_exchanges (names_exchanges (names_round_next (names_round_next (names_round_next h))))
  exact not_names_last (names_round_next (names_round_next (names_round_next h)))

theorem names_bandwidth {P : Protocol} {pp : Poub.P2RunSpec.Params} {x : Json} {i : String} :
    ¬ Names i (Poub.P2RunSpec.order P pp x) := by
  intro h
  rw [Poub.P2RunSpec.order, ← Array.foldr_toList] at h
  exact not_names_last (names_foldr _ (fun _ _ h => names_round_next h) _ _ h)

theorem uses_communication {pp : Json} {x : Composition.Stated} {i : String}
    (h : Uses Core.Onsite.communication.listed.spec pp x i) : i = Core.Onsite.communication.hosted.spec.id := by
  rcases uses_listed h with h | ⟨_, _, h⟩
  · exact h
  · rcases uses_ofRun h with h | ⟨_, _, h⟩
    · exact h
    · exact absurd h names_communication

theorem uses_space {pp : Json} {x : Composition.Stated} {i : String}
    (h : Uses Core.Onsite.space.listed.spec pp x i) : i = Core.Onsite.space.hosted.spec.id := by
  rcases uses_listed h with h | ⟨_, _, h⟩
  · exact h
  · rcases uses_ofRun h with h | ⟨_, _, h⟩
    · exact h
    · exact absurd h names_space

theorem uses_bandwidth {pp : Json} {x : Composition.Stated} {i : String}
    (h : Uses Core.Onsite.bandwidth.listed.spec pp x i) : i = Core.Onsite.bandwidth.hosted.spec.id := by
  rcases uses_listed h with h | ⟨_, _, h⟩
  · exact h
  · rcases uses_ofRun h with h | ⟨_, _, h⟩
    · exact h
    · exact absurd h names_bandwidth

theorem uses_wiped {pp : Json} {x : Composition.Stated} {i : String}
    (h : Uses Core.Onsite.wiped.listed.spec pp x i) : i = MemoryAttester.WipeProtocol.ID := by
  rcases uses_listed h with h | ⟨_, _, h⟩
  · exact h
  · rcases uses_ofRun h with h | ⟨_, _, h⟩
    · exact h
    · exact absurd h names_wipe

theorem communication_apart_wiped {pp pp' : Json} {x x' : Composition.Stated} {i : String}
    (h : Uses Core.Onsite.communication.listed.spec pp x i) (h' : Uses Core.Onsite.wiped.listed.spec pp' x' i) :
    False := by
  rw [uses_wiped h'] at h
  exact absurd (uses_communication h) (by decide)

theorem policy_apart_wiped {pp pp' : Json} {x x' : Composition.Stated} {i : String}
    (h : Uses (Remote.V1.policyOf Core.Onsite.tied Core.Onsite.ties).listed.spec pp x i)
    (h' : Uses Core.Onsite.wiped.listed.spec pp' x' i) : False := by
  rw [uses_wiped h'] at h
  exact absurd (uses_policy h) (by decide)

theorem space_apart_wiped {pp pp' : Json} {x x' : Composition.Stated} {i : String}
    (h : Uses Core.Onsite.space.listed.spec pp x i) (h' : Uses Core.Onsite.wiped.listed.spec pp' x' i) : False := by
  rw [uses_wiped h'] at h
  exact absurd (uses_space h) (by decide)

theorem work_apart_wiped {pp pp' : Json} {x x' : Composition.Stated} {i : String}
    (h : Uses (Remote.V1.workOf Core.Onsite.tied Core.Onsite.ties).listed.spec pp x i)
    (h' : Uses Core.Onsite.wiped.listed.spec pp' x' i) : False := by
  rw [uses_wiped h'] at h
  rcases uses_work h with h | h | h <;> exact absurd h (by decide)

theorem bandwidth_apart_wiped {pp pp' : Json} {x x' : Composition.Stated} {i : String}
    (h : Uses Core.Onsite.bandwidth.listed.spec pp x i) (h' : Uses Core.Onsite.wiped.listed.spec pp' x' i) : False := by
  rw [uses_wiped h'] at h
  exact absurd (uses_bandwidth h) (by decide)

theorem sampled_apart_wiped {pp pp' : Json} {x x' : Composition.Stated} {i : String}
    (h : Uses (Remote.V1.sampledOf Core.Onsite.tied Core.Onsite.ties).listed.spec pp x i)
    (h' : Uses Core.Onsite.wiped.listed.spec pp' x' i) : False := by
  rw [uses_wiped h'] at h
  exact absurd (uses_sampled h) (by decide)

theorem communication_apart_space {pp pp' : Json} {x x' : Composition.Stated} {i : String}
    (h : Uses Core.Onsite.communication.listed.spec pp x i) (h' : Uses Core.Onsite.space.listed.spec pp' x' i) :
    False := by
  rw [uses_space h'] at h
  exact absurd (uses_communication h) (by decide)

theorem policy_apart_space {pp pp' : Json} {x x' : Composition.Stated} {i : String}
    (h : Uses (Remote.V1.policyOf Core.Onsite.tied Core.Onsite.ties).listed.spec pp x i)
    (h' : Uses Core.Onsite.space.listed.spec pp' x' i) : False := by
  rw [uses_space h'] at h
  exact absurd (uses_policy h) (by decide)

theorem work_apart_space {pp pp' : Json} {x x' : Composition.Stated} {i : String}
    (h : Uses (Remote.V1.workOf Core.Onsite.tied Core.Onsite.ties).listed.spec pp x i)
    (h' : Uses Core.Onsite.space.listed.spec pp' x' i) : False := by
  rw [uses_space h'] at h
  rcases uses_work h with h | h | h <;> exact absurd h (by decide)

theorem bandwidth_apart_space {pp pp' : Json} {x x' : Composition.Stated} {i : String}
    (h : Uses Core.Onsite.bandwidth.listed.spec pp x i) (h' : Uses Core.Onsite.space.listed.spec pp' x' i) : False := by
  rw [uses_space h'] at h
  exact absurd (uses_bandwidth h) (by decide)

theorem communication_apart_bandwidth {pp pp' : Json} {x x' : Composition.Stated} {i : String}
    (h : Uses Core.Onsite.communication.listed.spec pp x i) (h' : Uses Core.Onsite.bandwidth.listed.spec pp' x' i) :
    False := by
  rw [uses_bandwidth h'] at h
  exact absurd (uses_communication h) (by decide)

theorem sampled_apart_space {pp pp' : Json} {x x' : Composition.Stated} {i : String}
    (h : Uses (Remote.V1.sampledOf Core.Onsite.tied Core.Onsite.ties).listed.spec pp x i)
    (h' : Uses Core.Onsite.space.listed.spec pp' x' i) : False := by
  rw [uses_space h'] at h
  exact absurd (uses_sampled h) (by decide)

end Properties.Onsite
