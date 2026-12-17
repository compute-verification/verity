"""A field a record leaves out, for the readers' tests: absent, null and empty read alike."""
from __future__ import annotations

from typing import Any

import pytest

ABSENT = object()   # a field its record leaves out, beside the null and the empty one


def put(record: dict[str, Any], path: tuple[str, ...], value: Any) -> dict[str, Any]:
    """`record` with `value` at `path`, or without the field where `value` is ABSENT."""
    at = record
    for key in path[:-1]:
        at = at[key]
    if value is ABSENT:
        at.pop(path[-1], None)
    else:
        at[path[-1]] = value
    return record


#: every value that tests false: each is nothing stated to a reader that takes a value by its truth
NOTHING: tuple[Any, ...] = (None, {}, [], 0, "", False)


def left_out(empty: Any) -> pytest.MarkDecorator:
    """A field absent, null and empty (`empty`: the empty value of its kind), and every other value that tests false.  The readers
    take a field by its truth: one that took only an absent or a null field as nothing stated would answer the others differently."""
    others = {"zero": 0, "no-text": "", "false": False, "no-item": [], "no-key": {}}
    names = [name for name, value in others.items() if type(value) is not type(empty)]
    return pytest.mark.parametrize("stated", [ABSENT, None, empty, *(others[name] for name in names)], ids=["absent", "null", "empty", *names])
