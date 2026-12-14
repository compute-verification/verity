module

public import Definitions.Registration.Physical
public import Definitions.ResourceAccounting.Records
public import Definitions.Core.HardwareSubtree
public import Mathlib.Data.String.Basic

/-!
# A subtree's limits, read off the registration (trusted)

Stated in the actual-circuit model, the first and third at the hardware description's own places and links; not proved here.

* `Placed.onto`: an actual circuit's image under a map of leaves, as `Annotation.map` is an annotation's.
* `AtLinkEnds`: a strategy whose gates are all at places a link may end at, a host one leaf.
* `EgressRegistered`: what leaves a subtree of the hardware description over any ticks is at most the capacity of the registered links
  with exactly one end in the subtree, a tick. The limit is the model's `β_X` (`linkCapacity`) at the hardware description's links
  (`HardwareDescription.placeEnds`, `HardwareDescription.linkβ`) and the subtree's places (`HardwareDescription.under`), so the boundary has one definition.
* `LeakParts`: in the model, what the outside of a location can be seen to do over a window is at most 2 to the power
  of the sum of its trusted devices' record limits, a jitter share for each, and the window's length times the capacity
  of the links no such device is on. A memory challenger is a sealed sink, which adds nothing, or a trusted device,
  which adds its record limit and a jitter share.
* `LeakPartsRegistered`: the same at a subtree of a valid registration's hardware description, where the sealing of the sinks is
  concluded from the registration, for a strategy placed at the places a link may end at.
-/

@[expose] public section

namespace ResourceAccounting

/-- **An actual circuit's image under a map of leaves**: the same circuit at the same ticks, each gate at the leaf
`f` sends its own to. Each gate takes a cell of its own: two leaves that `f` sends to one may each hold a gate in the
same cell at the same tick, and a cell takes one gate a tick. Wires, widths, ticks, and so `egress` and `Links`, read
no cell. -/
def Placed.onto {L L' : Type*} (A : Placed L) (f : L → L') : Placed L' :=
  { A.toCircuit with
    x := fun g => f (A.x g)
    t := A.t
    cell := fun g => g.val
    cell_inj := fun g h e => by
      simp only [Prod.mk.injEq] at e
      exact Fin.ext e.2.1 }

/-- **A strategy placed at the places a link may end at**: in every run, every gate is at a place that is the one a
link may end at for itself (`HardwareDescription.linkPlace`). On a valid registration's hardware description that is a host, a certifier, a
challenger, a site or the outside, and never a device or a memory leaf: a host with everything in it is one leaf of
the model, and a run with a gate at a device or at a memory leaf is not placed so. -/
def AtLinkEnds (S : Verity.HardwareDescription) {Ω : Type*} (R : Ω → Actual.Run S.Place) : Prop :=
  ∀ r g, S.linkPlace ((R r).A.x g) = (R r).A.x g

end ResourceAccounting

namespace ResourceAccounting.Guarantees

/-- **A subtree's egress limit, read off the registered links.** For a hardware description `S` and the subtree at `i`
(`HardwareDescription.under`), with the hardware description's places as the model's leaves and its links as the model's table, and an actual
circuit `A` placed on the hardware description's places, a device or a memory leaf as much as a host:

* **The links it sums have registered rates** (`HardwareDescription.RatedOn`): each link with exactly one end in the subtree is
  registered with a rate, `β e`. A subtree with a link across its boundary that has no rate has no limit stated here:
  the hardware description registers no capacity for that link. The registration's check does not discharge this: it asks a rate only
  of a link with no `unmediated` (stated beside `Properties.Core.HardwareDescription`, not proved), the network check's `registered`
  holds only the one certifier link it is named to a rate (`Properties.Certifier.Registered.RegisteredLinkRated`), and
  an unmediated link may be unrated, onsite a boundary link among them (it may be unmediated instead of certified),
  and then no limit is stated across it.
* **The wires run on the registered links** (`Placed.Links` at the hardware description's links and `β`, the one physical premise). It is
  taken of `A`'s image under `HardwareDescription.linkPlace`, which sends each device and each memory leaf to its host (the hardware description's
  own `host?`) and every other place to itself, since a registered link ends at a host, a certifier, a challenger or
  the outside: a wire between two places of one host needs no link, and every other wire between two places runs on
  a registered link between the places a link may end at for them, within the link's capacity.
* **The subtree holds each host whole** (`HardwareDescription.HostsWhole`), so that what leaves it crosses a link. A subtree at a
  device or a memory leaf does not, and the statement says nothing of it.
* **The bound.** The subtree's egress during `[a, b)` (`Placed.egress`, of `A` as placed: the width of its gates that
  a gate outside it reads in those ticks) is at most `β (b − a)`, with `β` the summed capacity of the registered
  links with exactly one end in the subtree (`linkCapacity`). A link between two places of the subtree is not
  counted. On a hardware description with no registered link the bound is stated of the empty circuit only.

The limit is read off the hardware description: it has no parameter but the hardware description and the place. Where a network attester stands in
front of a host without splitting its interface, the registration holds the host's own links to the outside and,
beside them, the host's link to the certifier and the certifier's to the outside, each at the interfaces' rates
summed. The limit of that host's subtree, and of its site's, then counts the interfaces' rates twice, and the bound
is loose there by up to a factor of two. -/
def EgressRegistered : Prop :=
  ∀ (S : Verity.HardwareDescription) (i : String) (A : Placed S.Place) (link : Fin A.N → Fin A.N → Fin S.links.length)
    (β : Fin S.links.length → ℕ),
    S.RatedOn β ↑(boundary S.placeEnds (S.placesIn (S.under i))) →
    (A.onto S.linkPlace).Links S.placeEnds β link → S.HostsWhole i → ∀ a b : ℕ,
      A.egress (S.placesIn (S.under i)) (Set.Ico a b) ≤
        linkCapacity S.placeEnds β (S.placesIn (S.under i)) * (b - a)

/-- **The leak limit as a sum over the trusted devices.** In the model: the certifiers `cert`; the memory challengers
`chal` that are trusted devices, apart from the certifiers; the location `X`; and the sinks `sink`, apart from `X`,
sealed: the links with exactly one end among the sinks and no end at a certifier, at a challenger of `chal` or in `X`
have no capacity (`Covered` at the sinks). Under `B4`'s premises at the trusted devices `cert ∪ chal` and the location
`X ∪ sink`, with each certifier's record over `[a, b)` within `K` and each challenger's of `chal` within `c`
(`RecordsWithin`), what the outside of `X`, the sinks and the trusted devices does during `[a, b)` takes at most
`2 ^ (∑ K + jitter · buckets · #cert + β° (b − a) + challengerTerm)` values, with `β°` the capacity of the links across
`X`'s boundary with no certifier, challenger or sink at an end (`uncertifiedLinkCapacity`).

A sink adds nothing, and nothing is asked of what it does, only of its links. What the sinks do is not on the left
side: this says nothing of what a sink learns. A challenger of `chal` is asked what a certifier is (`TrustedUnits`),
and its whole cost is the last summand (`challengerTerm`), which is `0` when `chal` is empty. `K` and `c` are
parameters: this gives no device's record limit a value. -/
def LeakParts : Prop :=
  ∀ {L E Ω : Type*} [LinearOrder L] [Fintype L] [Fintype E] (S : Ω → Actual.Run L) (ℓ : L → L → ℕ)
    (ends : E → L × L) (β : E → ℕ) (link : ∀ r, Fin (S r).A.N → Fin (S r).A.N → E)
    (𝒱 cert chal X sink : Finset L) (spec : ∀ r, (S r).A.Spec) (record : L → Set ℕ) (bucket : ℕ → ℕ)
    (jitter a b : ℕ) (K c : L → ℕ),
    CausalStrategy S ℓ → DeclaredLinks S ends β link → Disjoint cert chal →
    TrustedUnits S 𝒱 (cert ∪ chal) spec record bucket jitter → Disjoint X sink →
    Secrets S (cert ∪ chal) (X ∪ sink) a → Covered ends β (cert ∪ chal ∪ X) sink →
    RecordsWithin S cert record a b K → RecordsWithin S chal record a b c →
    (Set.range fun r => (S r).acts (X ∪ sink ∪ (cert ∪ chal))ᶜ (Set.Ico a b)).encard ≤
      ((2 ^ ((∑ y ∈ cert, K y) + jitter * ((Finset.Ico a b).image bucket).card * cert.card +
        uncertifiedLinkCapacity ends β (cert ∪ chal ∪ sink) X * (b - a) +
        challengerTerm chal c jitter ((Finset.Ico a b).image bucket).card) : ℕ) : ℕ∞)

/-- **The leak limit at a subtree of a valid registration's hardware description.** For a valid registration log `l`
(`Registration.Valid`) with HardwareDescription `S`, the subtree at `i`, the pins `pinned` and a set `units` of the subtree's memory
challengers (`HardwareDescription.challengersOf`) that holds every shared one (`HardwareDescription.sharedOf`): the trusted devices are the
subtree's certifiers with `units`; the location is the subtree's prover places with the other challengers, each a
sink. Under `B4`'s premises there, with each trusted device's record over `[a, b)` within `K` (`RecordsWithin`), what
the outside does during `[a, b)` takes at most `2 ^ (∑ K + jitter · buckets · # + β° (b − a))` values, the sum and the
count over the certifiers and `units`, with `β°` the capacity of the registered links with exactly one end among the
subtree's prover places and none of the subtree's auditor's devices at either end (`uncertifiedLinkCapacity` at the
hardware description's links).

That the sinks are sealed is no premise: a valid log's links join kinds a link may join and end at registered
places, so a challenger outside `units`, linked only into the subtree, is linked only to the subtree's hosts. A
challenger outside `units` adds nothing and nothing is asked of what it does; one of `units` adds its record limit and
a jitter share. `pinned`, `units` above the shared challengers, and `K` are parameters: this gives no device's record
limit a value, and reads no protocol's check or output.

**The links it sums have registered rates** (`HardwareDescription.RatedOn`): each link `β°` sums, with exactly one end among the
subtree's prover places and neither end among its auditor's devices, is registered with a rate, `β e`. Elsewhere `β`
is only what the links premise holds the runs to, and the limit does not read it. A subtree with such a link that has
no rate has no leak limit stated here. The registration's check does not discharge this: it asks a rate only of a
link with no `unmediated` (stated beside `Properties.Core.HardwareDescription`, not proved), the network check's `registered` holds
only the one certifier link it is named to a rate (`Properties.Certifier.Registered.RegisteredLinkRated`), and an
unmediated link may be unrated, and then no limit is stated across it.

**A host is one leaf.** The strategy is placed at the places a link may end at (`AtLinkEnds`): a host's own work, its
devices' and its memory leaves' are all gates at the host. The links premise (`DeclaredLinks`) asks a registered link
between the two leaves of every wire, and a registered link ends at a host, a certifier, a challenger or the
outside, so a run with a wire into or out of a device's own leaf meets it at no valid hardware description. A run with a gate at a
device or at a memory leaf is outside this statement: the leak limit is not stated of it. -/
def LeakPartsRegistered : Prop :=
  ∀ (D : Verity.Registration.Digests) (A : Verity.Registration.Auditor) (c : Verity.Registration.Composite)
    (l : Verity.Registration),
    let S := Verity.HardwareDescription.ofLog l
    ∀ {Ω : Type*} (pinned units : Finset String) (i : String) (R : Ω → Actual.Run S.Place)
      (ℓ : S.Place → S.Place → ℕ) (link : ∀ r, Fin (R r).A.N → Fin (R r).A.N → Fin S.links.length)
      (β : Fin S.links.length → ℕ) (𝒱 : Finset S.Place) (spec : ∀ r, (R r).A.Spec) (record : S.Place → Set ℕ) (bucket : ℕ → ℕ)
      (jitter a b : ℕ) (K : S.Place → ℕ),
      Verity.Registration.Valid D A c l → AtLinkEnds S R →
      units ⊆ S.challengersOf pinned i → S.sharedOf pinned i ⊆ units →
      S.RatedOn β ↑((boundary S.placeEnds (S.placesIn (S.proverUnder i))).filter fun e =>
        (S.placeEnds e).1 ∉ S.placesIn (S.auditorsOf pinned i) ∧
          (S.placeEnds e).2 ∉ S.placesIn (S.auditorsOf pinned i)) →
      CausalStrategy R ℓ → DeclaredLinks R S.placeEnds β link →
      TrustedUnits R 𝒱 (S.placesIn (S.certifiersOf i ∪ units)) spec record bucket jitter →
      Secrets R (S.placesIn (S.certifiersOf i ∪ units))
        (S.placesIn (S.proverUnder i ∪ (S.challengersOf pinned i \ units))) a →
      RecordsWithin R (S.placesIn (S.certifiersOf i ∪ units)) record a b K →
      (Set.range fun r => (R r).acts (S.placesIn (S.proverUnder i ∪ (S.challengersOf pinned i \ units)) ∪
          S.placesIn (S.certifiersOf i ∪ units))ᶜ (Set.Ico a b)).encard ≤
        ((2 ^ ((∑ y ∈ S.placesIn (S.certifiersOf i ∪ units), K y) +
          jitter * ((Finset.Ico a b).image bucket).card * (S.placesIn (S.certifiersOf i ∪ units)).card +
          uncertifiedLinkCapacity S.placeEnds β (S.placesIn (S.auditorsOf pinned i))
            (S.placesIn (S.proverUnder i)) * (b - a)) : ℕ) : ℕ∞)

end ResourceAccounting.Guarantees
