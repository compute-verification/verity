module

public import Proofs.Constructions.Flock.Statement.Flock
public import constructions.Flock.Session

/-!
# What the executable accepted of a setting

`Premises` holds the accepts every statement about a setting's run starts from: `Plain.setup`'s, `table`'s and
`Table.ports`'.
-/

@[expose] public section

namespace FlockArgument

open Verity Verity.Flock.Argument FlockSoundness FlockSoundness.Refine FlockSoundness.Model
open _root_.Flock (Tags)

/-- The tag class of the circuit profile: an untyped, flat statement with hidden outputs, `hm96` rows under
`hm96-sha512/v1` leaves, whose session retains its rounds. `Tags.circuit` is one. -/
structure FlockTags (tags : Tags) : Prop where
  hidden : tags.hiddenOutputs = true
  hm96 : tags.hm96Rows = true
  leaf : tags.merkleLeaf = "hm96-sha512/v1"
  untyped : tags.typed = false
  flat : tags.isTmpl = false
  retain : tags.retainRounds = true

instance instDecidableFlockTags (tags : Tags) : Decidable (FlockTags tags) :=
  decidable_of_iff (_ ∧ _ ∧ _ ∧ _ ∧ _ ∧ _) ⟨fun ⟨a, b, c, d, e, f⟩ => ⟨a, b, c, d, e, f⟩,
    fun ⟨a, b, c, d, e, f⟩ => ⟨a, b, c, d, e, f⟩⟩

/-- What the executable accepted of a setting, with its session's two points and width, and the statement's `fast100`
schedule with its levels named. -/
structure Premises (s : Setting) (t : _root_.Flock.Stmt) (tb : Table) (l : Security.Ports tb.circuit.Gate 1024)
    (sch : _root_.Flock.Schedule) (m k0 : ℕ) (l₀ l₁ : Accounting.Level) (rest : List Accounting.Level) (ext : ℕ) :
    Prop where
  tags : FlockTags s.profile.files.tags
  count : s.profile.files.count ≤ 1
  setup : Verity.Flock.Plain.setup s.profile s.sample = .ok (s.spec, t)
  points : s.schedule.points = 2
  width : s.schedule.mPts = s.spec.mPts
  schedule : _root_.Flock.fast100 t.m = some sch
  levels : schedOf sch = ⟨m, k0, l₀ :: l₁ :: rest, ext⟩
  table : table t = .ok tb
  ports : tb.ports = .ok l

end FlockArgument
