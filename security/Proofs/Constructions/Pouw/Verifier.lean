module

public import Proofs.Constructions.Pouw.Relation
public import Proofs.Properties.Pouw.PearlPlus.Sample

/-!
# PoUW, the verifier: the deployed check as a plain function

`check` is the executable verdict on a served run (`PouwVerifier.PearlPlus.check`, one tile by `checkTile`). The
verdict of the older scheme H1 (`PouwVerifier`'s other modules) isn't served and isn't treated here.
-/

@[expose] public section

namespace Verity.Constructions.Pouw

open _root_.Pouw (Ticket)
open PouwVerifier.PearlPlus Properties.Pouw.PearlPlus

export PouwVerifier.PearlPlus (check)

/-- `check` accepts the run `i` with the plan `pl`, publishing `n` multiply-accumulates. -/
def Publishes (i : Input) (opener : ℕ → ℕ → Except String TileOpening) (pl : Plan) (n : ℕ) : Prop :=
  (check i opener).accept = true ∧ (check i opener).plan = some pl ∧
    ∃ w, (check i opener).work = some w ∧ w.credited = n

/-- `t` tickets of a run: each a tile, by its credited work, and one of that tile's tickets. -/
abbrev Sample (passes : List Pass) (t : ℕ) : Type := Fin t → Ticket (weightsOf (tickets passes)) (tickets passes).length

/-- The plan's sampled tiles are those the tickets `c` name. -/
def Drew (pl : Plan) {t : ℕ} (c : Sample pl.passes t) : Prop :=
  pl.picks = List.ofFn fun j => tileOf (tickets pl.passes) (c j)

end Verity.Constructions.Pouw
