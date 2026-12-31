module

public import constructions.Common.Merkle
public import constructions.FlockTyped.OpeningSchedule
public import constructions.FlockTyped.Values

/-! The opening's Merkle paths: a query's row and salt hash to a leaf that climbs to its entry of the level's cap
(`opens`), for every query of a level (`paths`) and of every level (`opened`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped

export Common.Merkle (climb)

/-- A cap, cap height, tree depth, row width, address and the received opening. -/
abbrev CheckPath (D : Type) :=
  List D → Nat → Nat → Nat → Nat → List Word → List Bool → List D → Bool

section paths
variable {Digest : Type} (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : Nat)

/-- A query at `pos` opens: its row has `lanes` words, its salt `saltBits` bits, and its leaf climbs its d − c siblings to
    its entry of the cap. -/
def opens [DecidableEq Digest] (cap : List Digest) (c d lanes pos : Nat) (row : List Word) (salt : List Bool) (path : List Digest) : Bool :=
  row.length == lanes && path.length == d - c && salt.length == saltBits &&
    match cap[pos >>> (d - c)]? with
    | some e => decide (climb node (leaf row salt) pos path = e)
    | none => false

/-- Split the Flock format checks from authentication of the leaf digest. -/
theorem opens_eq [DecidableEq Digest] (cap : List Digest) (c d lanes pos : Nat) (row : List Word)
    (salt : List Bool) (path : List Digest) :
    opens node leaf saltBits cap c d lanes pos row salt path =
      (row.length == lanes && salt.length == saltBits &&
        Common.Merkle.opensAt node cap (d-c) pos (leaf row salt) path) := by
  apply Bool.eq_iff_iff.mpr
  unfold opens Common.Merkle.opensAt
  cases cap[pos >>> (d-c)]? <;> simp <;> grind

/-- **The paths of a level**, its rows `width` words: the cap has 2^c entries, and every query opens to it; salted
    schemes only. -/
def pathsAt [DecidableEq Digest] (width : Nat) (lv : Level) (cap : List Digest) (pos : List Nat) (o : Queried Digest)
    (authenticate : CheckPath Digest := opens node leaf saltBits) : Bool :=
  cap.length == 2 ^ lv.cap && o.rows.length == pos.length && o.salts.length == pos.length &&
    o.paths.length == pos.length &&
    ((pos.zip (o.rows.zip (o.salts.zip o.paths))).all fun (p, row, salt, path) =>
      authenticate cap lv.cap lv.d width p row salt path)

/-- The paths of a level whose rows are its 2^lanes lanes. -/
def paths [DecidableEq Digest] (lv : Level) (cap : List Digest) (pos : List Nat) (o : Queried Digest) : Bool :=
  pathsAt node leaf saltBits (2 ^ lv.lanes) lv cap pos o

/-- **Every level's paths**, level l's rows `width l lv` words, from each level's cap and positions. -/
def opened [DecidableEq Digest] (width : Nat → Level → Nat) (levels : List (Level × List Digest × List Nat))
    (o : Openings Digest)
    (authenticate : CheckPath Digest := opens node leaf saltBits) : Bool :=
  levels.zipIdx.all fun ((lv, cp, ps), l) => pathsAt node leaf saltBits (width l lv) lv cp ps (o.getD l ⟨[], [], []⟩) authenticate

/-- Only cap sizes actually inspected by the verifier matter. Every other
argument, including the address and all received lists, is unrestricted. -/
def CheckPath.Agrees [DecidableEq Digest] (check : CheckPath Digest) : Prop :=
  ∀ (cap : List Digest) (c : Nat), cap.length = 2^c → check cap c = opens node leaf saltBits cap c

theorem opened_eq [DecidableEq Digest] {check : CheckPath Digest}
    (h : CheckPath.Agrees node leaf saltBits check) (width levels o) :
    opened node leaf saltBits width levels o check = opened node leaf saltBits width levels o := by
  have same (w lv cap ps q) :
      pathsAt node leaf saltBits w lv cap ps q check = pathsAt node leaf saltBits w lv cap ps q := by
    by_cases size : cap.length = 2^lv.cap
    · unfold pathsAt
      rw [h cap lv.cap size]
    · apply Bool.eq_iff_iff.mpr
      simp [pathsAt, size]
  simp only [opened, same]

end paths

end Constructions.FlockTyped
