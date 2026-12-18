"""zk-drivers: the proof system's benchmark drivers as one `proof_drivers.ProofDrivers`, which network attestation's
prover takes (`verity/protocols/accounting/network/prover/`). This builds it from SPOT's template audit, challenger session and development challenger
(`a0`, `a5_coins`, `local_challenger`),
`benchmarks/one_stage/` (`a7`, `a8`, `prove_subprotocol`), Flock's distribution (`verity_flock.circuit`,
`verity_flock.class_statement`), Flock's proof-format reader (`redigest`) and the chain's reader (`network_attester_chain`),
and installs it (`install`), which `leak_scan` reads its proof-format reader from.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]


def proof_drivers() -> SimpleNamespace:
    raise SystemExit('prove_subprotocol is deleted with the old vLLM adapter')


def install() -> None:
    from verity.protocols.accounting.network.prover import proof_drivers as PD

    PD.install(proof_drivers())
