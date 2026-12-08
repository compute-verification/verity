# The outer prover

The outer prover is the developer's only path from its inner prover to the auditor, trusted by the developer and by no
one else: it commits every message the inner prover sends before the last coin (its proofs, after it, are its own
witness), masks, checks or fixes everything else, and releases Π_out's
zero-knowledge proofs that V_in accepts, on a fixed schedule. Flock's live protocol (`verity/protocols/proof/flock/prover/live/PROTOCOL.md`, §10) says what
it computes. Its Lean is two packages: `Flock.ZkServer` in Flock's Lean verifier (`flock-zk-server`: the session loop,
each rep's frame, the tap and the coin check), and this one, `core_zk_server`, the release side (§10.5: the record
`firewall/v0`, one Π_out session's decision over `Flock.ZkServer.Contract`, and `core-zk-server session`).

The reference deployment: the inner prover on the developer's GPU servers; one data diode from it to the outer prover,
on CPU servers of its own from another vendor; the verifier's challenger sending each live coin to both directly; the
outer prover the only exit, running only the compiled Lean, mixing the operating system's entropy with a hardware
generator's, never sending to the inner prover, and releasing fixed-size messages on a fixed schedule; optionally a
release gate and a framing filter. None of its elements is in place yet: the outer prover runs on the inner prover's
machines, relays the coins to it and serves its reads from its tape. The statements the elements realize:
`Flock.zk_server_blind`, `Flock.Guarantees.RecursiveZK`, `Flock.Guarantees.SessionLoopZKAnyDeployed`,
`Flock.ZkServer.Contract.ZkServerComputes` and `Flock.zk_server_lean_loop`.

~~~sh
uv run pytest tests/verity/protocols/proof/flock/prover/test_honest_reqs.py tests/verity/protocols/proof/flock/prover/test_honest_session.py
~~~
