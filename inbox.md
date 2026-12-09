[2026-12-09T14:32Z] d7816269f738
From the circuits lead: a tip from the all-reduce worker: root test test_no_new_dead_modules is marked slow, so a --quick run of the root suite SKIPS it; run it without --quick (or by name) before you mark. Also the ratchet gate with --every-rule and tools added_lines.py caught new "# noqa" lines and the retired term "cap" there; check yours.

