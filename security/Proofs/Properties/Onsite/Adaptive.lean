module

public import CoreOnsite
public import Properties.Onsite.Wipe
public import Proofs.Properties.Remote.Entries
public import Proofs.Properties.Spec.AdaptiveAllMany

/-!
# Onsite's spec is sound for what its list is sound for of one entry's run

Onsite's list has the attesters besides the prover and the verifier (`onsite_parties`), so its spec, which says the
statement and relays it to every party, is sound for what the list of its entries is sound for of entry `k`'s run, at
the list's run at place 2, where what is said of that run holds of every run of which the verifier holds more
(`onsiteSound`, by `Core.Spec.adaptiveAllSoundMany`).
-/

@[expose] public section

namespace Properties.Onsite

open Core Core.Spec

/-- The list of onsite's entries on the statement its text gives. -/
abbrev allOn : Hosted :=
  (Hosted.all (Onsite.entries.map Composition.Entry.listed)).on
    (Hosted.all (Onsite.entries.map Composition.Entry.listed)).spec.id Composition.ListStatement.ofJson
    fun x => Composition.statements x Onsite.entries

/-- How onsite's spec reads the statement the prover says. -/
abbrev readOf (bytes : ByteArray) : Flock.V allOn.spec.Statement := do
  allOn.statement (← Flock.JsonParse.parse ((String.fromUTF8? bytes).getD ""))

theorem onsite_parties : 2 < (allOn.spec.parties ++ [Party.prover, Party.verifier]).eraseDups.length := by decide

/-- **Onsite's spec is sound at 0 for what its list is sound at 0 for, of entry `k`'s run**, on the statement the
verifier read, where what is said of that run holds of every run of which the verifier holds more. -/
theorem onsiteSound (k : Nat) (P : (Spec.all specs).Params → Composition.ListStatement → Run → Prop)
    (hP : ∀ pp x (R : Run) (Y : Log), (∃ C, R.log.of .verifier ++ C = Y.of .verifier) → P pp x R →
      P pp x { log := Y })
    (hL : ∀ pp (x : Composition.ListStatement) device fuel, (Spec.all specs).SoundFor pp
      (Composition.statements x Onsite.entries) device fuel (fun run => P pp x (resultOf (run.log.inside k))) 0)
    (pp : Onsite.list.spec.Params) (x : Onsite.list.spec.Statement) (device : Party → Nat → Capabilities) (fuel : Nat) :
    Onsite.list.spec.SoundFor pp x device fuel (fun run => ∃ e, (run.log.of .verifier).message 0 = some e ∧
      ∃ x, Composition.ListStatement.read e.bytes = .ok x ∧ P pp x { log := (run.log.inside 2).inside k }) 0 := by
  have h := adaptiveAllSoundMany specs _ (fun x => Composition.statements x Onsite.entries) "verity/onsite/v1"
    (fun _ => Core.Hosted.MESSAGE) readOf pp k (P pp) 0 rfl onsite_parties (by decide) (hL pp) device fuel
  refine soundForMono Onsite.list.spec pp x device fuel _ _ 0 0 ?_ le_rfl h
  rintro run ⟨e, he, x, hx, hR⟩
  exact ⟨e, he, x, hx, hP pp x _ _ (Remote.held_inside (run.log.inside 2) k) hR⟩

end Properties.Onsite
