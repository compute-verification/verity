import constructions.PoUS.Open

/-! # Proof of useful space

A prover declares a payload W by its commitment, picks a salt and holds the ENCODED MEMORY M: n words, word
i decoding under the salt to W's word i. Setup: it sends the salt and M, and the verifier decodes M against
the declaration. An audit is k probes one after another: the attester draws an address, the prover replies
with a word, the attester reads its clock and tests the reply against the digest of M's word there. The
verifier accepts when every test passed. Order: Protocol, Honest, Sound, Count, Audit, Headline, Numbers, Open.

The graph (`graph`) keeps that order, every turn reading all the earlier messages. Core lacks time only: the
clock is the attester's private input, a trusted device's reading. Core's `Rounds.pous` is the probes
without the setup, each reply reading its address alone (`coreProbes`; same verdicts by evaluation). Changed
against the deployed protocol, each a wire mechanism the refinement holds: the attester's bit is a party's
message (deployed: a signed record the prover relays); the commitment to M is each word's digest (deployed:
their Merkle root); the attester draws each address at its probe (deployed: it commits to all by a coin tree).

## (i) What is fixed before what

- ONE prover as the attester's inputs vary, no assumption: the salt and the memory are its reply to the
  declaration alone, fixed before every address and clock reading (`setup_fixed`, `accepted`); reply j is
  fixed by what it was delivered up to address j (`Rounds.Execution.Strategy.fixed`). After each address it
  still chooses its reply, by any function of all it has seen.
- A payload and a salt have ONE encoded memory (`one_memory`, the encoder's law).
- Fixed by nothing a run shows: what the prover RETAINS of M between setup and a probe.

## (ii) What acceptance establishes: three separate things

1. THE CHECK PASSED. ONE execution, any prover (`accepted`, `checks_sound`). No assumption; a break
   returned: a collision of the digest. The prover's first message is a salt and n words that decode to a
   payload the declaration opens to, and each probe's reply is that memory's word at the address, read
   within `limit` on the attester's clock. Trust in a named device, the attester: its addresses are fresh and
   its clock is right. Nothing follows about what the prover retained, computed or received.
2. THE BOUND HOLDS WITH THE ENCODING IDEALIZED. THE HEADLINE (`headline`), a COUNT over (memory, sequence of
   k addresses): the memories of a family, each once; the addresses fresh and uniform. The payload and the
   salt are fixed and may be known to the device. Before each probe the device retains S bits, any function
   of the memory and the addresses so far; between the address and the deadline it obtains at most g bits,
   any function of the memory and the addresses; it replies by any function. Against a family of at least
   2^(S + n·g + e·c + 2·a·k + s) memories (n·q + 1 ≤ 2^c, n + 1 ≤ 2^a), the pairs on which the attester's
   test passes all k probes with no collision of the digest are at most a share
   (1 − (e+1)/n)^k + 2^-s/n^k. One fresh address is k = 1. By kind:
   - idealized primitive, the codec at each address a uniform permutation of the q words: as it varies, the
     memory of the fixed payload is each of the q^n words equally often (argued, not in Lean), the family. The
     count reads this one point of each permutation. Its error term is the count's 2^-s/n^k; nothing is
     charged for the idealization itself, which P2 is not known to meet (3);
   - hardware, a stated bound: S bits at each probe, and at most g bits that vary with the memory between
     an address and the deadline: bits received, and decode tests at one bit each (their true price is
     open, `SharpTests`). It excludes evaluating the encoder in that interval, which returns the word: P2's
     encoder is slow by design, and the deadline is set against it. Not derived from any machine;
   - no assumption: the count (`audit`, on Core's `Storage.space`); a break returned: the collision.
   `valley`, its value at the deployed shape (2^19 words of 16,448 bits, 105 probes, g = 128): a device
   retaining 8,101,957,840 bits, 93.95% of the memory, passes on a share under 1% + 2^-128.
   `list_point`, at the deployed list's 9 words and 8 probes: over 38%, for a device short of one word.
3. THE BOUND APPLIES TO THIS IMPLEMENTATION AND PARAMETER CHOICE. Not established, at any point. With the
   deployed encoding a function, the family is one memory and the headline's `large` fails. What is needed
   is `Applies`: for the one memory, no device a stated machine can be within the deadline answers all but
   e addresses. It restricts the adversary's computation and is in no headline; `applies` is its caller.
   At the deployed list's point the deployed check itself publishes no certificate.

## (iii) How Verity uses it

Memory accounting would credit S bits held through an audit that accepts. The first missing hypothesis of
Core's storage theorem (`Verity.Storage.space`): a family `worlds` of memories, duplicate-free and of at
least 2^(S + …) members, on which the prover's replies are a function of its retained state and what it
obtains. Acceptance supplies the replies (1); the family exists only under the idealization (2). Open:
1. `Applies` for P2 on a stated machine. 2. `SharpTests`: T decode tests at about 2·log2(T+1) bits an
address in place of T. 3. The join to runs: the count reads the attester's test (`tested`); that the run of
`graph` against the strategy a device induces passes it at every probe is `accepted` at that strategy, not
yet one theorem. 4. The converse of the refinement (`Verity.Constructions.Pous.refines`: the deployed check's
accept is `checks`' accept under the deployed primitives, or a break).
The served run summary's `certified: true`, published beside an `experimental` caveat, can mean (1) only. -/
