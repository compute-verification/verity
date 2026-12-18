"""The options vocabulary of every ``verity-vllm`` subcommand: one frozen dataclass whose fields are declared with :func:`option`,
which ``pipeline/cli.py``, the only parser, reads.  A subcommand refuses a command line by raising :class:`UsageError`, and what
needs the team's run store refuses the same way on a tree without it (:func:`run_store`)."""
from __future__ import annotations

import copy
import importlib
from dataclasses import field
from types import ModuleType
from typing import Any


class UsageError(ValueError):
    """A command line the subcommand refuses; ``pipeline/cli.py`` reports it as a usage error (exit 2)."""


def run_store(module: str, entry: str) -> ModuleType:
    """``module``, the team's run and store tool (``research``) or a module that runs it, loaded by name when ``entry`` needs it,
    so nothing needs it at import time.  Where the tree leaves ``module`` out, ``entry`` is refused by name (:class:`UsageError`),
    never skipped; a module missing from inside ``module`` is a broken environment and raises as itself."""
    try:
        return importlib.import_module(module)
    except ModuleNotFoundError as e:
        if not f"{module}.".startswith(f"{e.name}."):
            raise
        raise UsageError(f"{entry} is refused: {module} is not on this tree. It needs the run store (`research`), the tool that "
                         "records the source identity and runs a row's stages as Attempts: put tools/research/src on PYTHONPATH "
                         "(verity-vllm row exports it)") from e


def option(*flags: str, env: str | None = None, env_empty: bool = False, **kw: Any) -> Any:
    """One command-line option of a subcommand's options dataclass.

    ``flags`` and ``kw`` are ``argparse`` ``add_argument`` arguments, applied by ``pipeline/cli.py``, which also takes
    ``action="boolean_optional"`` (``argparse.BooleanOptionalAction``: ``--flag`` / ``--no-flag``).  ``kw["default"]``
    is also the field's default; a field without one is required (a required flag, or a positional).  ``env`` names the
    environment variable whose value the CLI takes as the default, converted by ``type`` like a flag value; an empty
    variable counts as unset unless ``env_empty``.
    """
    md = {"flags": flags, "kw": kw, "env": env, "env_empty": env_empty}
    if "default" not in kw:
        return field(metadata=md)
    d = kw["default"]
    if isinstance(d, (list, dict, set)):
        return field(default_factory=lambda: copy.copy(d), metadata=md)
    return field(default=d, metadata=md)


def group(cls: type) -> Any:
    """A nested options dataclass whose options join the subcommand's own (``verity-vllm row``'s stage configs)."""
    return field(default_factory=cls, metadata={"group": cls})


def environ_snapshot() -> Any:
    """The environment the CLI was started with, as a field: filled by ``pipeline/cli.py``, never by a flag."""
    return field(default_factory=dict, metadata={"environ": True})
