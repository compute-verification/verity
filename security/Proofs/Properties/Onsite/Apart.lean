module

public import Proofs.Properties.Onsite.Entries

/-!
# On site's entries apart from the policy's, Pearl+'s and SPOT's

Communication's, space's and bandwidth's entries use their own ids alone (`Properties.Onsite.uses_communication`,
`uses_space`, `uses_bandwidth`), and the policy's, Pearl+'s and SPOT's what they use in any list
(`Properties.Remote.uses_policy`, `uses_work`, `uses_sampled`), so none of the first three uses an id one of the last
three uses (`communication_apart_policy` and the eight beside it). The last three are apart from one another in any
list (`Properties.Remote.policy_apart_work`, `policy_apart_sampled`, `work_apart_sampled`) and from the wipe's
(`Properties.Onsite.policy_apart_wiped`, `work_apart_wiped`, `sampled_apart_wiped`).
-/

@[expose] public section

namespace Properties.Onsite

open Core Core.Spec Properties.Remote
open Lean (Json)

theorem communication_apart_policy {pp pp' : Json} {x x' : Composition.Stated} {i : String}
    (h : Uses Core.Onsite.communication.listed.spec pp x i)
    (h' : Uses (Remote.V1.policyOf Core.Onsite.tied Core.Onsite.ties).listed.spec pp' x' i) : False := by
  rw [uses_policy h'] at h
  exact absurd (uses_communication h) (by decide)

theorem policy_apart_space {pp pp' : Json} {x x' : Composition.Stated} {i : String}
    (h : Uses (Remote.V1.policyOf Core.Onsite.tied Core.Onsite.ties).listed.spec pp x i)
    (h' : Uses Core.Onsite.space.listed.spec pp' x' i) : False := by
  rw [uses_policy h] at h'
  exact absurd (uses_space h') (by decide)

theorem policy_apart_bandwidth {pp pp' : Json} {x x' : Composition.Stated} {i : String}
    (h : Uses (Remote.V1.policyOf Core.Onsite.tied Core.Onsite.ties).listed.spec pp x i)
    (h' : Uses Core.Onsite.bandwidth.listed.spec pp' x' i) : False := by
  rw [uses_policy h] at h'
  exact absurd (uses_bandwidth h') (by decide)

theorem communication_apart_work {pp pp' : Json} {x x' : Composition.Stated} {i : String}
    (h : Uses Core.Onsite.communication.listed.spec pp x i)
    (h' : Uses (Remote.V1.workOf Core.Onsite.tied Core.Onsite.ties).listed.spec pp' x' i) : False := by
  rw [uses_communication h] at h'
  rcases uses_work h' with h | h | h <;> exact absurd h (by decide)

theorem space_apart_work {pp pp' : Json} {x x' : Composition.Stated} {i : String}
    (h : Uses Core.Onsite.space.listed.spec pp x i)
    (h' : Uses (Remote.V1.workOf Core.Onsite.tied Core.Onsite.ties).listed.spec pp' x' i) : False := by
  rw [uses_space h] at h'
  rcases uses_work h' with h | h | h <;> exact absurd h (by decide)

theorem work_apart_bandwidth {pp pp' : Json} {x x' : Composition.Stated} {i : String}
    (h : Uses (Remote.V1.workOf Core.Onsite.tied Core.Onsite.ties).listed.spec pp x i)
    (h' : Uses Core.Onsite.bandwidth.listed.spec pp' x' i) : False := by
  rw [uses_bandwidth h'] at h
  rcases uses_work h with h | h | h <;> exact absurd h (by decide)

theorem communication_apart_sampled {pp pp' : Json} {x x' : Composition.Stated} {i : String}
    (h : Uses Core.Onsite.communication.listed.spec pp x i)
    (h' : Uses (Remote.V1.sampledOf Core.Onsite.tied Core.Onsite.ties).listed.spec pp' x' i) : False := by
  rw [uses_sampled h'] at h
  exact absurd (uses_communication h) (by decide)

theorem space_apart_sampled {pp pp' : Json} {x x' : Composition.Stated} {i : String}
    (h : Uses Core.Onsite.space.listed.spec pp x i)
    (h' : Uses (Remote.V1.sampledOf Core.Onsite.tied Core.Onsite.ties).listed.spec pp' x' i) : False := by
  rw [uses_sampled h'] at h
  exact absurd (uses_space h) (by decide)

theorem bandwidth_apart_sampled {pp pp' : Json} {x x' : Composition.Stated} {i : String}
    (h : Uses Core.Onsite.bandwidth.listed.spec pp x i)
    (h' : Uses (Remote.V1.sampledOf Core.Onsite.tied Core.Onsite.ties).listed.spec pp' x' i) : False := by
  rw [uses_sampled h'] at h
  exact absurd (uses_bandwidth h) (by decide)

end Properties.Onsite
