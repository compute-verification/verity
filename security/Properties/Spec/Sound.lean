module

public import Properties.Spec.Game

/-!
# A spec's soundness over its game

`Spec.SoundFor`: a spec is sound for a property `G` of runs at the error `δ` where, against every prover (`Prover`), the
probability over the game's coins that the run's bit is 1 while `G` fails of the run is at most `δ`; it is the one
form `Verity.Sound`, at the game against the prover's strategy (`Spec.play`).

* `SoundEnforces`: a spec sound for `G`, where `G` of a run puts every prover's computation in the enforced set, is
  sound for that set at its layer (`Spec.layer`), which is `SecureAt`'s hypothesis.
* `ListSoundFor`: in a list of specs whose every entry is among the prover and the verifier, an entry whose parties are
  the two, each once, and that is sound for `G` makes the list sound for `G` of that entry's run inside the list's run (`Spec.resultOf` of `Log.inside`), at the
  same error. The entry's run is read up to the verifier's bit of it: after that bit the prover can still send
  messages labelled inside it.
* `ListSoundWith`: `ListSoundFor` where entries may have attesters, entry `k`'s parties the verifier, the prover and
  any attesters, none twice.
-/

@[expose] public section

namespace Core.Spec

open Verity (Game)
open scoped ENNReal

/-- **`S` is sound for `G` at `δ`**, at `pp`, on the statement `x`, on the devices `device` and for at most `fuel`
steps: against every prover, the run's bit is 1 while `G` fails of the run with probability at most `δ`. -/
def SoundFor (S : Spec) (pp : S.Params) (x : S.Statement) (device : Party → Nat → Device) (fuel : Nat)
    (G : Run → Prop) (δ : ℝ≥0∞) : Prop :=
  ∀ P : Prover, Verity.Sound ((S.game pp x device fuel).against (S.play pp x device fuel P)) (fun run => run.bit = true)
    G δ

/-- **A sound spec enforces its layer's set**: where `S` is sound for `G` at `δ`, and `G` of a run puts every prover's
computation at that run in `enforced`, the protocol whose one subprotocol is `S` is sound for `enforced` at its layer
with the error `δ`. -/
def SoundEnforces : Prop :=
  ∀ (S : Spec) (pp : S.Params) (x : S.Statement) (device : Party → Nat → Device) (fuel : Nat) {C : Type}
    (circuit : Prover → Run → C) (enforced : Run → Set C) (G : Run → Prop) (δ : ℝ≥0∞),
    S.SoundFor pp x device fuel G δ → (∀ P run, G run → circuit P run ∈ enforced run) →
      (Spec.layer enforced δ).Enforces (S.interactionOf pp x device fuel circuit)

/-- The entries of a log that a party besides the prover sends or receives. -/
def shared (log : Log) : Log := log.filter fun e => e.sender != .prover || e.receivers.any (· != .prover)

/-- A log up to its last entry that the verifier sends to no one in the run itself, the run's bit where the run has
one; empty where it has no such entry. -/
def toBit (log : Log) : Log :=
  match log.toList.reverse.findIdx? fun e => e.run.isEmpty && e.sender == .verifier && e.receivers.isEmpty with
  | some j => log.extract 0 (log.size - j)
  | none => #[]

/-- **The run a log holds, up to its bit**: the entries a party besides the prover holds, up to the verifier's bit,
and that bit. -/
def resultOf (log : Log) : Run :=
  let upTo := toBit (shared log)
  { bit := upTo.back?.map (·.bytes) == some ACCEPT, log := upTo }

/-- **The id `i` names a spec that `O` runs**, in some branch of its order. A device stores a kept message under the id
of the spec whose round it is (`Move.send`), and has its programs under it. -/
inductive Names (i : String) : {W : Type} → Order W → Prop where
  | round {W : Type} (m : Message W) (next : Option ByteArray → Order W) (read : Option ByteArray) :
      Names i (next read) → Names i (Order.round m next)
  | here {W W' : Type} (input : W → Held → W') (parties : List Party) (inner : Order W') (next : Order W) :
      Names i (Order.run i input parties inner next)
  | inner {W W' : Type} (id : String) (input : W → Held → W') (parties : List Party) (inner : Order W')
      (next : Order W) : Names i inner → Names i (Order.run id input parties inner next)
  | next {W W' : Type} (id : String) (input : W → Held → W') (parties : List Party) (inner : Order W')
      (next : Order W) : Names i next → Names i (Order.run id input parties inner next)

/-- The ids under which a run of `S` at `pp` on `x` stores what a device keeps: `S`'s own and every one its order
names. -/
def Uses (S : Spec) (pp : S.Params) (x : S.Statement) (i : String) : Prop := i = S.id ∨ Names i (S.order pp x)

/-- **A list is sound for what an entry is sound for.** For a list of specs whose every entry's parties are among the
prover and the verifier, and an entry `k` with spec `S` at its parameters and statement in the list whose parties are
the verifier and the prover, each once: where `S` is sound for `G` of the run up to its bit (`resultOf`) at `δ` on every device family and for every fuel, and no other entry
uses an id that `S` uses (`Uses`), the list is sound at `δ` for `G` of entry `k`'s run inside the list's run, up to
the verifier's bit of it, on every device family and for every fuel. -/
def ListSoundFor : Prop :=
  ∀ (specs : List Spec) (pp : (Spec.list specs).Params) (x : (Spec.list specs).Statement) (k : Nat) (G : Run → Prop)
    (δ : ℝ≥0∞),
    (∀ S ∈ specs, ∀ p ∈ S.parties, p = .prover ∨ p = .verifier) →
      Specs.All (fun S ppS xS j => j = k → S.parties.Perm [.verifier, .prover] →
        (∀ device fuel, S.SoundFor ppS xS device fuel (fun run => G (resultOf run.log)) δ) →
        Specs.All (fun S' pp' x' j' => j' ≠ k → ∀ i, Uses S' pp' x' i → ¬ Uses S ppS xS i) specs pp x 0 →
        ∀ device fuel, (Spec.list specs).SoundFor pp x device fuel (fun run => G (resultOf (run.log.inside k))) δ)
        specs pp x 0

/-- **A list is sound for what an entry is sound for, where entries have attesters.** `ListSoundFor` without its
hypothesis on the other entries' parties: entry `k`'s parties have no duplicate and hold the verifier and the prover,
with any attesters, in any order, and every other entry may have any parties. -/
def ListSoundWith : Prop :=
  ∀ (specs : List Spec) (pp : (Spec.list specs).Params) (x : (Spec.list specs).Statement) (k : Nat) (G : Run → Prop)
    (δ : ℝ≥0∞),
    Specs.All (fun S ppS xS j => j = k → S.parties.Nodup → .verifier ∈ S.parties → .prover ∈ S.parties →
      (∀ device fuel, S.SoundFor ppS xS device fuel (fun run => G (resultOf run.log)) δ) →
      Specs.All (fun S' pp' x' j' => j' ≠ k → ∀ i, Uses S' pp' x' i → ¬ Uses S ppS xS i) specs pp x 0 →
      ∀ device fuel, (Spec.list specs).SoundFor pp x device fuel (fun run => G (resultOf (run.log.inside k))) δ)
      specs pp x 0

end Core.Spec
