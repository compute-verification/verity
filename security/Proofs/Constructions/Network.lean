module

public import Proofs.Constructions.Network.SpanSound

/-!
# Network accounting: what ties the deployed checks to the library

The protocol, its headline and its hypotheses are stated in `experimental/constructions/Network.lean`. This folder
holds what reads the deployed checks:

* `Refines.lean` (a root of its own): the deployed period check in the rows form refines the library's (`refines`), the
  rows' commitment any function. It reads `Verifier`,
  the four deployed checks and what an accept of the period's says.
* Checks of other deployed executables, which the library does not state: `Relation`, `Sound` (the records check),
  `Rows`, `RowsComplete` (the rows check, which the relay launches), `Span`, `SpanRows`, `SpanSound` (the span check,
  whose count the counted wipe reads: `Wipe/Counted.lean`, `Wipe/CountedComplete.lean`). `sound`, `rows_sound` and
  `span_sound` take trust in the attester, that it signs what it saw. Otherwise the run holds a break: two of its strings
  collide under SHA-512 (`Collides`), or a certificate it shows verifies on that certificate's own message, which the
  attester did not sign (`Attester.Forged`). Each break is a proposition that one exists among this run's own strings or
  certificates, not a finder's output as in the libraries, so nothing here counts how often one occurs. `sound` also takes
  every published record certified (`AllCertified`); `span_sound`, more trust, that the attester certifies
  only complete records (`SpanAttester.Honest`), and two size bounds: the commitment's fields (`Sized`), and a span and
  tail within the windows the attester saw.

What the deployed check does not establish:

* `content_free`: the records check's accept bounds no content; any `8B` bits can cross a link in a unit it accepts.
* `unsigned_any_key`: where no published record is certified, the records check accepts under any key.
* `rows_not_relation`: no opening named before a run gives the records check's `Relation` on every accept of the rows check;
  `rows_explained`: at an honest attester, some opening read off the run's traffic does.
* `jitter_unread`: the period check's verdict does not read the jitter bound, from which `K` takes a term.
* `answersVerified_vacuous`: the period check does not verify the answers it reads; the deployed premise that it does
  holds only if no accepted period has an answer.
* `long_link_refused`: a link whose marks name is too long for a certificate has no accepted span.
-/

@[expose] public section
