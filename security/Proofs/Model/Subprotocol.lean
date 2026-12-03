module

public import Definitions.Model.Subprotocol
public import Proofs.Core.Game
public import Proofs.Core.Game.Draw

/-!
# Subprotocols run together enforce every one's property

`Composed` proves `Guarantees.Composed` by induction on the list, with `SoundAnd` at each step.
-/

@[expose] public section

namespace Verity.SecurityProofs

open scoped ENNReal

theorem Composed : Guarantees.Composed := by
  intro α C g world ps
  induction ps with
  | nil => exact fun _ => sound_of_imp g fun _ _ _ hp => absurd hp List.not_mem_nil
  | cons p ps ih =>
    intro h
    have h1 : Sound g (Subprotocol.all (p :: ps)).accept (fun a => world a ∈ p.property a) p.error :=
      (h p List.mem_cons_self).mono (fun a ha => ha p List.mem_cons_self) (fun _ ha => ha) le_rfl
    have h2 : Sound g (Subprotocol.all (p :: ps)).accept (fun a => world a ∈ (Subprotocol.all ps).property a)
        (Subprotocol.all ps).error :=
      (ih fun q hq => h q (List.mem_cons_of_mem _ hq)).mono (fun a ha q hq => ha q (List.mem_cons_of_mem _ hq))
        (fun _ ha => ha) le_rfl
    refine (SoundAnd g _ _ _ _ _ h1 h2).mono (fun _ ha => ha) (fun a ha q hq => ?_) (le_of_eq ?_)
    · rcases List.mem_cons.1 hq with rfl | hq
      · exact ha.1
      · exact ha.2 q hq
    · simp [Subprotocol.all]

end Verity.SecurityProofs
