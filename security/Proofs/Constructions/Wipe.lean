import Proofs.Constructions.Wipe.Relation
import Proofs.Constructions.Wipe.Codec
import Proofs.Constructions.Wipe.Verifier
import Proofs.Constructions.Wipe.Sound
import Proofs.Constructions.Wipe.Complete
import Proofs.Constructions.Wipe.Adapter

/-!
# The wipe

## Reader's map

Memory accounting by overwriting. The memory attester streams `n` labels of 64 bytes into a server's memory, then asks
for `k` of them, at random, one at a time, each due within a deadline, and signs the session. A server that kept much of
what it held before cannot hold all the labels, so it misses a read. The wipe is onsite's `wiped` entry
(`verity/wipe/v0`).

* `Relation.lean`: what an accept establishes: a session of the verifier's own wipe under a trusted key (`Relation`), its
  coins opened (`Opened`), run by the attester with every read answered and in time (`Ran`); and `Break`.
* `Codec.lean`: the decoders read back what the rounds write, from the bytes.
* `Verifier.lean`: `verify`, the last round of the wipe's run **as the list runs it** (`Core.listed`), and `verify_iff`.
* `Sound.lean`, `Complete.lean`: the theorems below. `Adapter.lean`: the only file of the list's wipe that reads Core.

**A second verifier, the counted wipe** (`verity/wipe/counted/v0`), is the form that can certify, reading an egress count from
the network attester. Only the development composite `onsite-counted` runs it. This file does not import it, because with the
network's span check it passes the limit on mappings; `Proofs.Constructions.Wipe.CountedComplete` and
`Proofs.Constructions.Wipe.Composite` build by name:

* `Counted.lean`: its accept, its certified bound, and what the published number says.
* `CountedComplete.lean`: the bound's premises hold together with both accepts. `SpanRows.lean`: the rows its span needs.
* `Composite.lean`: what an accept of `onsite-counted` gives it, from the bytes, and its place in Core's period.

Headlines:

* `relation_or_break` (**unconditional**): where the last round accepts, the relation holds on every model of the memory
  attesters, or the run's data holds a SHA-512 collision or an LMS signature the attester never made.
* `erasure` (**conditional**): over uniform prior content, reads and key, the server passes with no break and still
  recovers its `q` bits of prior content with probability at most `2^-128` plus the labels' PRF advantage, once
  `q ≥ foreignBits + E`. It bounds what survives; it does not say the memory is empty, and it is one wipe's, not a period's.
* `attester_is_run`: the attester the list runs, whose rounds are Lean, is the device model's, and signs its message.
* `complete`: the last round accepts every honest case, from its bytes. `premises_hold`: one such wipe meets
  `erasure`'s premises on every coin, under the deployed signature scheme.
* `Core.sound_of_run`: `relation_or_break` for an accepted run of Core's period with this check as an accounting child.

Headlines of the counted wipe:

* `counted_accepts_iff` (**unconditional**): it accepts exactly what `check` accepts with a count and a 64-byte start mark, and
  publishes `certify` at that count.
* `counted_session_or_break` (**unconditional**): the session, or a break; `Session` is the part of `Relation` it shares.
* `counted_erasure` (**conditional** on `Model`): over uniform prior content, reads and key, the probability that it and the
  span check accept, tied, certify at most `foreignBits + E` and show no break, while the server recovers `q ≥ foreignBits + E`
  bits of prior content, is at most `2^-128` plus the labels' PRF advantage. At `E` the published egress that sum is
  the published `foreign_bits`.
* `model_holds`: its premises hold together with both accepts, on every coin, with no premise left.
* `Composite.composite_accepts` (**unconditional**): `onsite-counted`'s accept gives both accepts and all of `Tied`, and one
  registered link on the wiped host besides the memory attesters'. `Composite.sound_of_run`: the same in Core's period.
* `list_says_nothing`, `measured_bound`, `smallest_informative`: at the list's toy parameters a certified bound is 8,390,279 bits
  of a memory of 2,048; at the default schedule a wipe of 1 GiB certifies about 8% of it, and one of under 39,470,400 bytes,
  at 2,152 reads, nothing.

Imported from the deployed tree: `WipeSpec`, `WipeProtocol`; `wipeSigned`, `accepted_of`, `measured_accepts`
(`Proofs/Properties/Pous/WipeSigned.lean`); `streamed_wipe_le_of_reads` (`Proofs/Pous/StreamedWipe/Family.lean`);
`ratio_samples`; `canonicalJson_of_canon`. `Proofs/Properties/Onsite/Wipe.lean` proves the walk from an accepted run of the
list to its last round (`entryHolds`, `onsiteHolds`); it is cited, not imported, since it needs
`Proofs.Properties.Pous.Component`, which `Pous.lean` records as too large for a 15 GB machine.

## Assumptions

| Name | Taken by | Status |
|---|---|---|
| no SHA-512 collision, no LMS forgery | nothing | proved: a break is an explicit witness (`Break`) |
| `Faithful`: the attester uses the coins' key and reads; the answers are a function of `M` bits held, `E` bits sent and the reads so far | `erasure` | conditional: the device model. `premises_hold` is an instance at an honest device, and shows it of no deployed attester. It carries every tier counted (`M`), all egress counted (`E`), no side channel and the key's secrecy |
| the key and the reads are uniform and independent | `erasure` | conditional, in its space. The code derives both from fresh bytes by SHA-512 (`WipeSpec.key`, `coinIndex`); that step is priced nowhere |
| the labels' PRF advantage is small | nothing: it is a term of `erasure`'s bound | open: a computational assumption (`prf/sha-512`). `erasure_needs_prf` shows the term cannot be dropped |
| `E`, the server's egress during the wipe | `erasure` | conditional: a parameter **nothing in the list measures** for the wipe, so the list's accept alone gives no erasure bound. The deployed route to it is `wipeCountTied` (`Proofs/Properties/Pous/WipeCount.lean`) with `CountRan` and `SentWithinCapacity`, for the counted wipe (`checkCounted`, `verity/wipe/counted/v0`), which only `onsite-counted` runs |
| `foreignBits + E ≤ q` | `erasure` | arithmetic |

The counted wipe's, each a field of `Model` or `Counter` that `counted_erasure` takes on every coin, with the PRF advantage as
above. No check enforces any of them:

| Name | Says | Status |
|---|---|---|
| `Agrees`, `intact` (`DeviceIntact`) | the network attester runs the check's schedule, and stamps a mark with its code's phase | conditional (`trusted-device`) |
| `SentWithinCapacity` | it sends at most the link's capacity a phase | conditional; it cannot be dropped (`Network.count_is_capacity`) |
| `MarksOnce` | it marks a message once | conditional |
| `started` | the start mark the session signs is the hash of a certificate that attester gave | conditional. A real gap, though only of bytes: `started_unchecked` is an accepted run, nothing forged, where it fails |
| `uses` | the memory attester uses the coins' key and reads | conditional, with their uniformity in the space |
| `onlyWayOut` | where the link sent at most `E` bits between the session's marks, the server's answers are a function of `M` bits held, `E` bits and the reads so far | conditional: the bridge from bits sent to bits held outside. The composite checks one **registered** link (`OneLink`); an unregistered one, the memory attesters' own links, content already outside, and that the fill follows the start mark are here |

How `erasure`'s egress relates to the deployed counted theorem's: `wipeCountTied` bounds the bits a link sent between two
marks, where `erasure` takes what the outside holds as a string of `E` bits. Going from the first to the second needs that
link to be the only way out, which `Faithful` carries. `WipeSurvivorBound` instead allows any set of `2^E` egress strings
and pays `δ_net` for the rest.

`Opened` is in the list's `Relation` and not in what the counted wipe gives, since the composite runs the wipe as a check of a
case and never sees the coins' openings. No theorem here uses it: both bounds take the reads as uniform and used.

## For Core

What looks wrong (recorded, not fixed; the first three are theorems), of the list's wipe:

* **An accepted wipe certifies nothing** (`certifies_nothing`): it publishes `certified` false, error 0 and all of memory as
  what may survive, since no attester signs the egress. `uncounted_eq` is the whole of what it publishes.
* **So the deployed `WipeSurvivorBound` is vacuous for this check** (`survivorBound_vacuous`): it assumes a certified accept.
* **The list's parameters bound little** (`list_threshold`): at 4 labels and 3 reads, 1,671 of 2,048 bits may survive.
* **The openings tie to nothing the relation uses.** They show the attester committed to its reads before asking them, but
  the check does not compare them with the signed session, whose digests hide the indices.
* **Core has no rounds for this.** `sound_of_run` reads one report of one party, while the wipe's messages come from three.

Of the counted wipe:

* **A certificate can bound nothing** (`list_says_nothing`, `short_wipe_says_nothing`): `certified` is true with `foreign_bits` more
  than `memory_bits`, and no gap is named. `informative_iff` is the condition under which it says something.
* **The deployed theorems on the count miss it.** `wipeCountTied` takes an accept of `check`, whose egress is always the
  saturated one, so its bound in bits says nothing (`egress_saturated`); `counted_span` has it at the count. `WipeSurvivorBound`
  takes a certified accept of `check`, which there is none of (`survivorBound_misses_counted`).
* **The wipe's size is held to nothing** (`memory_unheld`): labels, reads and tiers come from the case, under the attester's
  signature. `checkServed`'s fill floor is not in the composite, so an auditor must read `k` and `memory_bits` itself.
* **The registered site is not held to an accepted log**: the span's parameters are taken as the verifier's.
-/
