module

public import verity.protocols.Message

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

/- A rank-one Pearl+ tile with arithmetic modulo 256 and unit scales.
   Salt bits choose small factors directly. No FP8 or device cost model. -/
namespace Verity.Pearl

/-- Two rows of A followed by two columns of B, two bytes each. -/
abbrev Inputs := Fin 8 → UInt8
abbrev Output := UInt8 × UInt8

/-- A row and B column of the tile, enumerating tiles in row-major order. -/
def inputs (t : Fin 4) : Fin 4 → Fin 8
  | 0 => ⟨2 * (t.val / 2), by omega⟩
  | 1 => ⟨2 * (t.val / 2) + 1, by omega⟩
  | 2 => ⟨4 + 2 * (t.val % 2), by omega⟩
  | _ => ⟨5 + 2 * (t.val % 2), by omega⟩

abbrev Line := UInt8 × UInt8

def dot (a b : Line) := a.1 * b.1 + a.2 * b.2

private def form (a : Line) (e : UInt8) (f : Line) : Line :=
  (a.1 + e * f.1, a.2 + e * f.2)

/-- The two checked words are the formed dot product and the result after peeling. -/
def compute (a b : Line) (ea eb : UInt8) (fa fb : Line) : Output :=
  let a' := form a ea fa
  let b' := form b eb fb
  let c := dot a' b'
  let pa := (ea, dot a' fb)
  let pb := (eb * dot fb fa - dot b' fa, -eb)
  (c, c + dot pa pb)

theorem peel (a b : Line) (ea eb : UInt8) (fa fb : Line) :
    (compute a b ea eb fa fb).2 = dot a b := by
  simp only [compute, form, dot]
  grind

def tile (salt : Bits 8) (t : Fin 4) (v : Fin 4 → UInt8) : Output :=
  let factor := fun i => if salt i then (2 : UInt8) else 1
  compute (v 0, v 1) (v 2, v 3)
    (factor ⟨t.val / 2, by omega⟩) (factor ⟨2 + t.val % 2, by omega⟩)
    (factor 4, factor 5) (factor 6, factor 7)

def honest (salt : Bits 8) (x : Inputs) (t : Fin 4) : Output :=
  tile salt t (x ∘ inputs t)

def check (salt : Bits 8) (x : Inputs) (t : Fin 4) (y : Output) : Bool :=
  decide (y = honest salt x t)

def checkTile (salt : Bits 8) (t : Fin 4) (v : Fin 6 → UInt8) : Bool :=
  decide ((v 4, v 5) = tile salt t (fun i => v (i.castAdd 2)))

theorem check_honest (salt : Bits 8) (x : Inputs) (t : Fin 4) :
    check salt x t (honest salt x t) = true := by simp [check]

theorem checkTile_correct {salt : Bits 8} {t : Fin 4} {v : Fin 6 → UInt8}
    (ok : checkTile salt t v = true) : v 5 = dot (v 0, v 1) (v 2, v 3) := by
  have h := congrArg Prod.snd (of_decide_eq_true ok)
  exact h.trans (peel ..)

private def sample : Inputs := fun i => UInt8.ofNat (i.val + 1)

example : check (fun _ => false) sample 1 (43, 23) = true := by decide
example : check (fun i => i == 3) sample 1 (43, 23) = false := by decide
example : check (fun _ => false) sample 1 (43, 24) = false := by decide

end Verity.Pearl
