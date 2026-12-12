# PoUS

PoUS, proof of useful space, establishes that the hardware's memory held at least a stated number of bits of the
registered values through a session. It establishes it from a commitment to those values made before the memory
attester's salt, the store `C*` encoded under that salt, and the memory attester's timed openings of sampled blocks.

The guarantee: `Pous.Guarantees.P2SlackFamilyUncond` (`security/Definitions/Pous/Guarantees/P2.lean`).

Not yet: setup's check runs on the developer's node, PoUS starts after the serve and loads the weights again, and no field of the policy reads what it gives. The served session is `attester/challenger_party.py`'s and not the run's spec, which runs at a small point. The served wipe is `attester/wipe_challenger.py`'s and not the wipe's spec, which runs at a small fill: its fill is one message, which every party holds whole; its record has no start mark, since no network attester takes part.

The memory wipe is a protocol of its own (`wipe`) whose files share this directory: `*/wipe_*` and `WIPE` in `scheme.py`.

## Pieces

| piece | what it is | where |
| --- | --- | --- |
| the declaration | `POUS`: the name `pous`, the option `pous:p2-16448/v4`, its hooks, parties and settings | `scheme.py` |
| the prover | commits the registered values, encodes `C*` on the card, decodes each due block's weight from `C*`, answers the timed reads | `prover/served.py`, `prover/weight_store.py`, `prover/period_prover.py` |
| the Lean verifier | `pous-run-protocol`: setup's decode of `C*` against the commitment, then the signed session at its point | `verifier/check/` |
| the setup's spec | the commitment to `W`, the salt, `C*` a segment a message, and what setup's check publishes, kept by the verifier, the run's `setup` | `verifier/check/PousVerifier/SetupSpec.lean`; devices `setup_programs`, `weight_store.Setup`; run by `benchmarks/runs/pous_setup.toml` |
| the run's spec | `PousVerifier.RunSpec`: on what a setup before the run published, the memory attester's challenge phase message by message, and the verifier's last round, that check. The attester's messages are Lean's; the devices give the store's functions and the signature (`programs`) | `verifier/check/PousVerifier/RunSpec.lean`, `prover/period_prover.py`, `attester/memory_attester.py` |
| the wipe's spec | `MemoryAttester.WipeSpec`: the verifier's session id, the memory attester's private coins, its fill, the prover's ack, each read timed on the attester's clock, the record and its signature, the prover's relayed evidence, and the verifier's last round, `wipe-protocol`'s check. The attester's messages are Lean's; the devices give the fill's keeping, each label and the signature (`programs`) | `attester/lean/MemoryAttester/WipeSpec.lean`, `prover/wipe_prover.py`, `attester/memory_attester.py` |
| the auditor's device | the memory attester: the salt, a coin tree committed before the session, each answer timed on its clock, the session signed | `attester/challenger_session.py`, `attester/memory_attester.py`, `attester/lean/` |
| the reference | the codecs behind one API, setup, the timed audit and the period's answer, in Python | `verifier/` |
| its circuits | `PousP2SetupCheck_v2`, one unit a store block; the session's, decode's, answer's and verdict's circuit templates | `prover/setup_circuit.py`, `prover/*_circuit.py` |
| its device code | P2's encode and decode on the GPU (`libp2v1.so`) | `prover/p2/p2_store/`, `prover/p2/p2_gpu/` |

## What varies

| implementation | codec | GPU encode and decode | store tree | the memory attester's session | Lean verifier |
| --- | --- | --- | --- | --- | --- |
| P2 v4, `p2-16448/v4` | served | served | served | served | served |
| P2 v2, `p2-16448/v2` | exists | exists | exists | exists | never written |
| band chain, `band-chain/d12/v1` | exists | exists | exists | never written | never written |
| dense chain, `dense-chain/v1` | exists | exists | exists | never written | never written |
| P3, `p3/v1` | exists | never written | exists | never written | never written |

The codecs are `verifier/schemes/`' registry; the band and dense GPU code is the benchmark's (`benchmarks/pous/band_gpu/`).
P2 v2 keys its blocks with ChaCha8, which the spec does not allow; no declaration names it, and the GPU store refuses it.

A new implementation supplies: a codec (`verifier/codec.py`'s `Codec`: one segment encoded and decoded) with its certificate at its parameters, its GPU encode and decode, and a Lean verifier at its point.
Fixed for every implementation: the commitment before the salt, the store tree over each block's `sha512/row/v2` digest (`verifier/verifier.py`), the memory attester's coin tree and clock, and the hooks it attaches through.

## Interfaces

- From the workload, through `verity/hooks.py`: `RegisteredValues` (the registered values once resident, and which block
  reads each as its weight) and `BlockDue` (a block about to be computed); it answers `ReleaseValue` (each weight freed,
  restored decoded from `C*`) and `ComputeBlockWith` (its kernel decodes the due block's weight from `C*`).
- From onsite's list: its run is the entry `space`, tied to PoUB's on one store (`Core.Onsite.store`). The served run
  takes nothing from it: the adapter's launcher starts it after the serve (`benchmarks/pous/served_piece.py`), which
  loads the weights onto the card again; its salt and coins are the memory attester's own.
- It gives: the bits held (`s_bits`) and their error (`eps`), certified or not, to accounting's record (`space`); the
  bandwidth audit reads its store `C*` (`../poub/`); today no field of the policy reads it.

## Try it

~~~sh
uv run tools/check/suites.py verity/protocols/accounting/memory/pous/verifier/check
~~~

It builds the Lean verifier and holds each executable to the Python on the CPU: setup, the timed audit's wire on the
spec's vectors, a recorded run's verdict and the verdict unit against its circuit template. It ends `1 suites: 1 passed`.
