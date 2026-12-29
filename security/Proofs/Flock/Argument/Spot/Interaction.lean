import evidence.Constructions.Flock.Rounds

/-!
# Flock as a base argument of Core's SPOT

`moves` is Flock's session as the `Rounds.Interaction` SPOT takes, from one request on wire `0` to one verdict:
`graphOf`'s turns in order, each reply of a public width, and the verdict a public computation on the request and every
message, which reads the statement off the request.
-/

set_option autoImplicit false

namespace Verity.Flock.Argument

open Rounds

/-- Flock's turns from position `i`, the wires `w` naming the request and the `i` earlier messages: a reply reads them
all and is `widths i` bits, coins their turn's width, and the verdict is `check` on all of them. -/
def movesWired (widths : Nat → Nat) (check : List Rounds.Message → Bool) :
    (i : Nat) → {S : Type} → (Fin (1 + i) → S) → List Turn → Interaction Ask "prover" "verifier" S (Fin 1)
  | _, _, w, [] => .letOp (.action (.compute fun xs => [check (List.ofFn xs)])) w (.ret fun _ => .inr ())
  | i, _, w, .reply :: ts =>
    .letOp (.action (.reply (widths i) (.reply i) fun m _ => some m)) w (movesWired widths check (i + 1) (wired w) ts)
  | i, _, w, .coins bits :: ts =>
    .letOp (.action (n := 0) (.challenge (.coins i, bits))) (fun j => j.elim0) (movesWired widths check (i + 1) (wired w) ts)

/-- **Flock's session as an interaction from one request to one verdict.** -/
def moves (widths : Nat → Nat) (turns : List Turn) (check : List Rounds.Message → Bool) :
    Interaction Ask "prover" "verifier" (Fin 1) (Fin 1) :=
  movesWired widths check 0 (fun j => j) turns

end Verity.Flock.Argument
