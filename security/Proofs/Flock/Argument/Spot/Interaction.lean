import evidence.Constructions.Flock.Rounds

/-!
# Flock as a base argument of Core's SPOT

Core's two-stage SPOT takes its base argument as an `Rounds.Interaction` from one request message to one verdict
(`experimental/verity/protocols/proof/SPOT.lean`). `moves` is Flock's session in that form: the same turns in the same
order as `graphOf`, with the request on wire `0`, each of the prover's replies held to a public width in bits, and the
verdict a public computation on the request and every message. The statement is whatever `check` reads off the
request; the turns and the widths are fixed for every request.
-/

set_option autoImplicit false

namespace Verity.Flock.Argument

open Rounds

/-- Flock's turns from position `i` in a scope whose wires `w` names: the request, then the `i` earlier messages. A
reply reads all of them and is `widths i` bits; coins are their turn's width; the verdict is `check` on the request
followed by every message. -/
def movesWired (widths : Nat → Nat) (check : List Rounds.Message → Bool) :
    (i : Nat) → {S : Type} → (Fin (1 + i) → S) → List Turn → Interaction Ask "prover" "verifier" S (Fin 1)
  | _, _, w, [] => .apply (.compute fun xs => [check (List.ofFn xs)]) w (.ret fun _ => .inr ())
  | i, _, w, .reply :: ts =>
    .apply (.reply (widths i) (.reply i) fun m _ => some m) w (movesWired widths check (i + 1) (wired w) ts)
  | i, _, w, .coins bits :: ts =>
    .apply (n := 0) (.challenge (.coins i, bits)) (fun j => j.elim0) (movesWired widths check (i + 1) (wired w) ts)

/-- **Flock's session as an interaction from one request to one verdict.** -/
def moves (widths : Nat → Nat) (turns : List Turn) (check : List Rounds.Message → Bool) :
    Interaction Ask "prover" "verifier" (Fin 1) (Fin 1) :=
  movesWired widths check 0 (fun j => j) turns

end Verity.Flock.Argument
