module

public import Definitions.Core.HardwareDescription
public import Mathlib.Data.Finset.Dedup
public import Mathlib.Data.Fintype.Sets
public import Mathlib.Logic.Relation

/-!
# A subtree of the hardware description, its places and its links as a table

A **subtree** of the hardware description is a registered location with every location registered under it (`HardwareDescription.under`). At a site
location it is that site's registered hardware, the auditor's devices at it among them. It is the definitions' twin
of the code's `Core.HardwareDescription.within`, whose locations are those of `Core.HardwareDescription.part`. A **place** is a registered location
or the outside (`HardwareDescription.places`).

The hardware model (`ResourceAccounting.Placed`, `ResourceAccounting.linkCapacity`) takes its leaves as a type and its links as a
table of ends and capacities. Here the hardware description is read as that: its places are the model's leaves (`HardwareDescription.Place`,
`HardwareDescription.place`, `HardwareDescription.placesIn`), so a gate of the actual circuit is placed at one, a device or a memory leaf as much as
a host; and its links are the table, each at its position in the hardware description (`HardwareDescription.placeEnds`, `HardwareDescription.linkβ`), so a bound of
the model at these is a bound read off the registration.

A registered link ends at a host, a certifier, a challenger or the outside, never at a device, a memory leaf or a site
(`HardwareDescription.Kind.links`). So a wire between two places is held to the links through the place a link may end at for each
(`HardwareDescription.linkEnd`): its host for a device and a memory leaf, and each other place for itself. A subtree that holds
each host with all its locations or not at all (`HardwareDescription.HostsWhole`) is one whose egress the links bound.

* `HardwareDescription.Child`: the tree's parent relation, which the hardware description holds as each location's `parent`.
* `HardwareDescription.places`, `HardwareDescription.under`: the places, and the subtree at a place.
* `HardwareDescription.Place`, `HardwareDescription.place`, `HardwareDescription.placesIn`: the places as a type, the place an id names, and the places whose id
  is in a set.
* `HardwareDescription.placeEnds`, `HardwareDescription.linkβ`: the registered links as the model's, a link's rate `none` where none is registered.
* `HardwareDescription.RatedOn`: a model's rates are the registered ones on a set of links, each of which has one.
* `HardwareDescription.linkEnd`, `HardwareDescription.linkPlace`: the place a link may end at for a place, read through the hardware description's own `host?`.
* `HardwareDescription.HostsWhole`: a subtree holds each host whole.
* `HardwareDescription.proverUnder`, `HardwareDescription.certifiersOf`, `HardwareDescription.challengersOf`, `HardwareDescription.auditorsOf`: a subtree's prover places, and the
  auditor's devices at it, read off the links' far ends (`HardwareDescription.far`).
* `HardwareDescription.Within`, `HardwareDescription.sharedOf`: a place linked only into a subtree, and the memory challengers of a subtree that are
  not.

A far end of a place's links leaves the place itself out, on any hardware description. A valid log's hardware description has no link from a place to
itself, and there the far ends of a place are the other ends of the registered links that end at it.
-/

@[expose] public section

namespace Verity.HardwareDescription

variable (S : HardwareDescription)

/-- `j` is registered directly under `i`: a location of id `j` names `i` as its parent. -/
def Child (i j : String) : Prop := ∃ x ∈ S.locs, x.id = j ∧ x.parent = some i

instance instDecidableChild (i j : String) : Decidable (S.Child i j) := by unfold Child; infer_instance

/-- **The places** of the hardware description: every registered location and the outside, the ids the hardware description knows (`Known`) as a
finite set. A gate of the actual circuit is placed at one, whatever its kind. -/
def places : Finset String := insert outside (S.locs.map (·.id)).toFinset

open Classical in
/-- **The subtree at `i`**: the places at or under `i` in the tree of locations. At a site location it is that site's
registered hardware, the auditor's devices at it among them. The definitions' twin of the code's `Core.HardwareDescription.within`,
which follows parents upward from a location, a bounded number of them; this is the same relation from `i` downward,
as a set. -/
noncomputable def under (i : String) : Finset String :=
  S.places.filter fun j => Relation.ReflTransGen S.Child i j

/-- A place of the hardware description as a leaf of the hardware model, whose leaves are a type. -/
abbrev Place : Type := {j : String // j ∈ S.places}

/-- The place an id names; the outside where it names none. -/
def place (i : String) : S.Place :=
  if h : i ∈ S.places then ⟨i, h⟩ else ⟨outside, Finset.mem_insert_self outside _⟩

/-- The places whose id is in `X`: a set of ids as a location of the hardware model. -/
def placesIn (X : Finset String) : Finset S.Place := Finset.univ.filter fun p => p.1 ∈ X

/-- The registered links as the model's, each at its position in the hardware description: link `e`'s two ends, as places. -/
def placeEnds (e : Fin S.links.length) : S.Place × S.Place :=
  (S.place (S.links.get e).ends.1, S.place (S.links.get e).ends.2)

/-- The registered links as the model's: link `e`'s capacity each way, in bits a tick, and `none` where the hardware description
registers no rate for it. -/
def linkβ (e : Fin S.links.length) : Option ℕ := (S.links.get e).β

/-- **`β` is the registered rate of each link in `E`**: every link of `E` is registered with a rate, and it is `β e`.
A statement that sums the links' capacities takes it at the links it sums: a link with no rate is one the hardware description
registers no capacity for, so no limit is stated across it, and none is read as `0`. -/
def RatedOn (β : Fin S.links.length → ℕ) (E : Set (Fin S.links.length)) : Prop :=
  ∀ e ∈ E, S.linkβ e = some (β e)

/-- **The place a link may end at** for the place `i`: the host the location `i` is in, as the hardware description reads it off the
location's parent (`host?`: the parent when that is a host, else the parent's parent), and `i` itself where that
names none or `i` names no location. On a valid registration's hardware description that is its host for a device and for a memory
leaf, and itself for a host, a site, a certifier, a challenger and the outside. -/
def linkEnd (i : String) : String := ((S.loc? i).bind S.host?).getD i

/-- The place a link may end at for a leaf of the model. -/
def linkPlace (p : S.Place) : S.Place := S.place (S.linkEnd p.1)

/-- **The subtree at `i` holds each host whole**: a place is in it exactly when the place a link may end at for it
is. A subtree at a device or at a memory leaf does not: its host is outside it, and no registered link says what
passes between the two. -/
def HostsWhole (i : String) : Prop := ∀ p : S.Place, p.1 ∈ S.under i ↔ (S.linkPlace p).1 ∈ S.under i

open Classical in
/-- **The prover's places of the subtree at `i`**: the subtree less the auditor's devices (`Kind.auditor`). -/
noncomputable def proverUnder (i : String) : Finset String :=
  (S.under i).filter fun j => ∀ k ∈ S.kind? j, k.auditor = false

open Classical in
/-- **The certifiers of the subtree at `i`**: the registered certifiers at the far end (`far`) of a link of one of the
subtree's prover places. On any hardware description, valid or not, a far end of `x` is the other end of a registered link that ends
at `x`, `x` itself left out. Where no link joins a place to itself, as on a valid log's hardware description, that is every registered
certifier a registered link joins to one of those places. -/
noncomputable def certifiersOf (i : String) : Finset String :=
  S.places.filter fun y => S.kind? y = some .certifier ∧ ∃ x ∈ S.proverUnder i, y ∈ S.far x

open Classical in
/-- **The memory challengers of the subtree at `i`**, under the pins `pinned`: the registered memory challengers among
`pinned` at the far end (`far`) of a link of one of the subtree's prover places. `pinned` holds the ids of the
challengers whose key and session the auditor's pins hold, a parameter. A challenger that is not pinned, and a device
at a link's end that is not registered as a challenger, is not among them. On any hardware description, valid or not, a far end of `x`
is the other end of a registered link that ends at `x`, `x` itself left out. Where no link joins a place to itself, as
on a valid log's hardware description, that is every pinned registered challenger a registered link joins to one of those places. -/
noncomputable def challengersOf (pinned : Finset String) (i : String) : Finset String :=
  S.places.filter fun y => S.kind? y = some .challenger ∧ y ∈ pinned ∧ ∃ x ∈ S.proverUnder i, y ∈ S.far x

/-- **The auditor's devices at the subtree at `i`**: its certifiers and its memory challengers. -/
noncomputable def auditorsOf (pinned : Finset String) (i : String) : Finset String :=
  S.certifiersOf i ∪ S.challengersOf pinned i

/-- **`y` is linked only into the subtree at `i`**: the far end (`far`) of each of `y`'s links is in the subtree. On
any hardware description, valid or not, a link from `y` to `y` gives `y` no far end and so is not asked about. Where no link joins a
place to itself, as on a valid log's hardware description, it is every registered link that ends at `y` having its other end in the
subtree. -/
def Within (i y : String) : Prop := ∀ z ∈ S.far y, z ∈ S.under i

open Classical in
/-- **The shared memory challengers of the subtree at `i`**: its memory challengers with a link whose far end is
outside the subtree. On the hardware description's link kinds (`Kind.links`) that is a challenger linked to a host of the subtree and to
a host outside it. -/
noncomputable def sharedOf (pinned : Finset String) (i : String) : Finset String :=
  (S.challengersOf pinned i).filter fun y => ¬ S.Within i y

end Verity.HardwareDescription
