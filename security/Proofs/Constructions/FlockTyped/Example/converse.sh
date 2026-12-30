#!/usr/bin/env bash
# Replay the honest session's messages for the seven-gate statement through the library's `conversation`
# (`Example.converse 22 1536`), with the prover's modules compiled; exit non-zero unless it accepts.
set -euo pipefail
source "$(dirname "$0")/native.sh"
evaluate <<'LEAN'
import Proofs.Constructions.FlockTyped.Example.Converse
#eval do
  IO.println "the honest session's messages, replayed turn by turn through `conversation` at the deployed codecs; \
    by `Example.replay_honest` this is the honest prover's run"
  let accepted ← Constructions.FlockTyped.Example.converse 22 1536
  IO.println s!"conversation accepts: {accepted}"
  unless accepted do throw (IO.userError "conversation refused the honest session's messages")
LEAN
