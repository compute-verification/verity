import Proofs.Constructions.Pouw.Tiles
import Properties.Pouw.PearlPlus.Witnesses
import security.Properties.Execution

/-!
# PoUW, an honest run of the graph

The test instance's run (`testRun`: one pass, one call, one tile, k = 128, one sample) played through the graph by Core's
interpreter, and accepted. The check is by evaluation (`#guard`), not by the kernel: the kernel's proof of the same accept
is `Properties.Pouw.PearlPlus.acceptMeans_drawn`. A test instance credits nothing, so the published number is 0.

The salt, the ticket and the sample cross the deployed boundary as bytes; the openings do not: they are the test
instance's opener. The test instance's manifest is a constant: its salt, its records' root and its tile's openings are
those of one salt, so of one first challenge, `coins` (the salt coin 0x11…11, the sampling coin 0x22…22, every hiding byte
zero). The run is accepted from that challenge, and from no other but for a collision; an accepted run from an arbitrary
challenge needs a prover that computes its manifest from the challenge.
-/

set_option autoImplicit false

namespace Verity.Constructions.Pouw.Example

open Rounds Rounds.Execution
open Properties.Pouw.PearlPlus PouwVerifier.PearlPlus

inductive Ask : Party → Type → Type
  | salt : Ask "verifier" Message
  | sample : Ask "verifier" Message
  | witness : Ask "prover" Unit

def bits (b : ByteArray) : Message := List.ofFn (Verity.bitsOfBytes b)

def boundary : Boundary := { Boundary.bytes with opener := fun _ => some fun _ _ => testOpener }

/-- The first challenge that yields the test instance's coins. -/
def coins : ByteArray :=
  ⟨Array.replicate 32 0x11 ++ Array.replicate 192 0 ++ Array.replicate 32 0x22 ++ Array.replicate 192 0⟩
def salt : Message := bits coins

def ticket : Message := ((Flock.canon (.arr #[testManifest])).toOption.map fun s => bits s.toUTF8).getD []
def sample : Message := bits honestSource
def params : Params := { draws := 1, testInstance := true }

def graph : Graph Ask 1 :=
  pearl boundary params (fun _ => some {}) "prover" "verifier" .witness (.salt, salt.length) (.sample, sample.length)
    (fun _ _ => some ticket) (fun _ _ _ => some [])

def provider : Provider Ask Id := fun q =>
  match q with
  | .salt => some salt
  | .sample => some sample
  | .witness => some ()

/-- The honest prover: the ticket at its first turn, the openings at its second. -/
def honest : Rounds.Execution.Answers Ask := ⟨"prover", fun _ => provider, fun j => if j = 0 then some ticket else some []⟩

-- The graph's run is accepted.
#guard ((play honest graph fun _ => some []).run []).1 () == some [true]

-- The test's own reading: the deployed check accepts the four messages, at one pass of one call, crediting 0.
#guard boundary.accepts params {} [salt, ticket, sample, []]

-- The challenge's commitment is the test instance's, by the deployed tree's own root, and its opening is accepted.
#guard (Coins.ofBytes? coins).any fun k => (k.commitment 0).root == honestCoins.root &&
  (PouwCommit.coinDomain 0).root #[(PouwCommit.coinDomain 0).leaf 0 PouwCommit.SCHEME
    (PouwCommit.leafValue k.salt k.saltHiding), k.sibling 0] == some honestCoins.root &&
  (PouwCommit.coinReason (k.commitment 0) (k.opening 0 testWeightsRoot) "salt" testWeightsRoot matches .ok none)
#guard (plan testRun).toOption.map (fun pl => pl.passes.map (·.records.length)) == some [1]
#guard (check testRun testOpener).work.map (·.credited) == some 0

/-- **The hypotheses of `sound_credit_of_ticketFirst` hold together** of any accepted run of one pass of one call, such
as the one above: taken alone it is a prover's whole set of runs, and its one fixed operand is one. -/
theorem sound_hypotheses {B : Boundary} {P : Params} {select : Message → Option Declaration}
    (r₀ : AcceptedRun B P select) {p : Pass}
    {u : UnitRecord} (hp : r₀.passes = [p]) (hu : p.records = [u]) :
    TicketFirst (· = r₀) ∧ (· = r₀) r₀ ∧ OneOperand r₀.passes := by
  refine ⟨fun r r' hr hr' => by subst hr hr'; exact ⟨rfl, rfl, rfl⟩, rfl, ?_⟩
  rw [hp]
  intro p₁ h₁ p₂ h₂ r₁ hr₁ r₂ hr₂ _
  obtain rfl := List.mem_singleton.1 h₁
  obtain rfl := List.mem_singleton.1 h₂
  rw [hu] at hr₁ hr₂
  obtain rfl := List.mem_singleton.1 hr₁
  obtain rfl := List.mem_singleton.1 hr₂
  exact ⟨rfl, rfl⟩

end Verity.Constructions.Pouw.Example
