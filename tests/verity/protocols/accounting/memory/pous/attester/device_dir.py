"""A memory attester's device directory as `onsite.device_key` leaves it, at S1's deployed parameters, without the
2^20-leaf keygen: its tree file holds the root and zeros (a sparse file), the root the one leaf 0's path of zero siblings
gives, so it signs at leaf 0 and at no other. The binding data `loop_device.device` reads beside it."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

from verity.commitments.crypto import lms
from verity.protocols.accounting.memory.pous.attester import onsite

ATTESTER = "memory"


class _Zeros:
    """A deployed key's tree whose every node but the root is zero."""

    def __init__(self, ident: bytes, seed: bytes) -> None:
        self.root = b""
        probe = lms.sign_at(lms.PrivateKey(lms.DEPLOYED, ident, seed, self), 0, b"probe")  # type: ignore[arg-type]
        self.root = lms.root_of(lms.DEPLOYED, ident, b"probe", probe)

    def __getitem__(self, r: int) -> bytes:
        return self.root if r == 1 else bytes(lms.DEPLOYED.N)


def made(directory: Path, label: bytes = b"loop-device-test") -> bytes:
    """`directory` holding a key's seed, tree and leaf state, every leaf unused -> its public key."""
    p = lms.DEPLOYED
    seed = hashlib.sha512(label).digest()[:p.N]
    ident = hashlib.sha512(b"verity/lms/v0/I" + seed).digest()[:16]
    root = _Zeros(ident, seed).root
    directory.mkdir(parents=True)
    (directory / "seed").write_bytes(seed)
    with open(directory / "tree.bin", "wb") as f:
        f.write(root)
        f.truncate(p.N * (2 ** (p.H + 1) - 1))
    lms.LeafState.create(directory / onsite.KEY_STATE, ident + root, p.H)
    return ident + root


def data(path: Path, state: str, specs: Sequence[str], public: bytes | None, party: str = ATTESTER) -> Path:
    """The device's data at `path`: its directory `state` (from `path`'s), the specs it signs in, and a pin of
    `public` for `party` in each (none where `public` is None)."""
    pins = "".join(f'\n[[pin]]\nparty = "{party}"\nprotocol = "{s}"\nkey-sha512 = "{hashlib.sha512(public).hexdigest()}"\n'
                   for s in specs if public is not None)
    path.write_text(f'state = "{state}"\nspecs = [{", ".join(f"{s!r}" for s in specs)}]\n{pins}')
    return path
