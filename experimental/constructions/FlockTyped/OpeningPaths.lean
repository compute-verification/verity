module

public import constructions.FlockTyped.OpeningSchedule
public import constructions.FlockTyped.Values

/-! The opening's Merkle paths: a query's row and salt hash to a leaf that climbs to its entry of the level's cap
(`opens`), for every query of a level (`paths`) and of every level (`opened`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped

section paths
variable {Digest : Type} (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : Nat)

/-- The digest a path climbs to from `acc` at index `idx`, leaf side first. -/
def climb : Digest → Nat → List Digest → Digest
  | acc, _, [] => acc
  | acc, idx, s :: rest => climb (if idx % 2 = 0 then node acc s else node s acc) (idx / 2) rest

/-- A query at `pos` opens: its row has `lanes` words, its salt `saltBits` bits, and its leaf climbs its d − c siblings to
    its entry of the cap. -/
def opens [DecidableEq Digest] (cap : List Digest) (c d lanes pos : Nat) (row : List Word) (salt : List Bool) (path : List Digest) : Bool :=
  row.length == lanes && path.length == d - c && salt.length == saltBits &&
    match cap[pos >>> (d - c)]? with
    | some e => decide (climb node (leaf row salt) pos path = e)
    | none => false

/-- **The paths of a level**, its rows `width` words: the cap has 2^c entries, and every query opens to it; salted
    schemes only. -/
def pathsAt [DecidableEq Digest] (width : Nat) (lv : Level) (cap : List Digest) (pos : List Nat) (o : Queried Digest) :
    Bool :=
  cap.length == 2 ^ lv.cap && o.rows.length == pos.length && o.salts.length == pos.length &&
    o.paths.length == pos.length &&
    ((pos.zip (o.rows.zip (o.salts.zip o.paths))).all fun (p, row, salt, path) =>
      opens node leaf saltBits cap lv.cap lv.d width p row salt path)

/-- The paths of a level whose rows are its 2^lanes lanes. -/
def paths [DecidableEq Digest] (lv : Level) (cap : List Digest) (pos : List Nat) (o : Queried Digest) : Bool :=
  pathsAt node leaf saltBits (2 ^ lv.lanes) lv cap pos o

/-- **Every level's paths**, level l's rows `width l lv` words, from each level's cap and positions. -/
def opened [DecidableEq Digest] (width : Nat → Level → Nat) (levels : List (Level × List Digest × List Nat))
    (o : Openings Digest) : Bool :=
  levels.zipIdx.all fun ((lv, cp, ps), l) => pathsAt node leaf saltBits (width l lv) lv cp ps (o.getD l ⟨[], [], []⟩)
end paths

end Constructions.FlockTyped
