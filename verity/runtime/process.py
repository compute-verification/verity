"""A party in a process of its own: spawned on this machine by a run over TCP to it, or started alone.

`spawn(spec)` starts `python -m verity.runtime.process` and writes `spec` to its stdin as JSON; `python -m
verity.runtime.process SPEC.json` reads it from that file. Either way the process calls `runner.run` for its parties
and prints the run's summary (`RunResult.summary`) as its last line of stdout. The runtime imports no protocol, so the
spec names the code the process loads, each as `module:attr`:

- `protocol`: a callable that gives the configuration's `ProtocolDef` (`protocol(config)`), or `protocols`:
  `{id: "module:attr"}`, each a `ProtocolDef`;
- `keys`: a callable that gives a party's key (`keys(party)`, or `keys(party, key)` where the spec has `key`: data the
  key is read from), and `verify`, the peer-key check;
- `capabilities`: a callable that gives what a party's device gives it (`capabilities(party)`, or
  `capabilities(party, device)` where the spec has `device`: data the device starts from);
- `path`: directories to put on `sys.path` first (a protocol defined in a test suite, say);

and the run's own fields: `config` (the configuration, as data or as `module:attr`), `parties_here`, `mode`,
`state_dir`, `seed` (hex, or null), `clock_step_ns`, `authenticate`, `dial` (`{peer: "HOST:PORT"}`, where a peer
listens whatever the configuration says; a spawned process's are the parties of the run that spawned it), and
`listen_fd` (`{party: FD}`, the listening socket its starter bound at the party's address and handed down, which the
party listens on: so the address may be port 0, its configuration stating the bound one). A party
started alone from the configuration, its name, its key and its device meets its peers at the configuration's
addresses (`runner.dials`). The process exits 0 when its run concluded, refused or not, and nonzero when it couldn't
run; the spawning run counts either way (`runner.run`).
"""

from __future__ import annotations

import json
import socket
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from verity.protocol import ProtocolDef
from verity.runtime.runner import _load, run


def spawn(spec: Mapping[str, Any]) -> subprocess.Popen[bytes]:
    """The child process running `spec`, its stdout a pipe for the summary."""
    child = subprocess.Popen([sys.executable, "-m", "verity.runtime.process"], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE)
    assert child.stdin is not None
    child.stdin.write(json.dumps(dict(spec)).encode())
    child.stdin.close()
    return child


def protocols(spec: Mapping[str, Any], config: Mapping[str, Any]) -> dict[str, ProtocolDef]:
    if spec.get("protocol"):
        protocol = _load(spec["protocol"])(config)
        return {protocol.manifest.protocol: protocol}
    return {pid: _load(ref) for pid, ref in spec["protocols"].items()}


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    spec = json.loads(Path(argv[0]).read_text() if argv else sys.stdin.read())
    sys.path[:0] = list(spec.get("path", ()))
    config = _load(spec["config"]) if isinstance(spec["config"], str) else spec["config"]
    here = spec["parties_here"]
    keys = _load(spec["keys"]) if spec.get("keys") else None
    key = (spec["key"],) if "key" in spec else ()
    seed = spec.get("seed")
    capabilities = _load(spec["capabilities"]) if spec.get("capabilities") else None
    device = (spec["device"],) if "device" in spec else ()
    result = run(config, here, spec["mode"], spec.get("state_dir"), protocols=protocols(spec, config),
                 keys=None if keys is None else {p: keys(p, *key) for p in here},
                 verify=_load(spec["verify"]) if spec.get("verify") else None,
                 seed=None if seed is None else bytes.fromhex(seed), clock_step_ns=spec.get("clock_step_ns", 0),
                 dial_to=spec.get("dial", {}), authenticate=spec.get("authenticate", True),
                 capabilities=None if capabilities is None else {p: capabilities(p, *device) for p in here},
                 listen={p: socket.socket(fileno=fd) for p, fd in spec.get("listen_fd", {}).items()})
    sys.stdout.write(json.dumps(result.summary(), sort_keys=True) + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
