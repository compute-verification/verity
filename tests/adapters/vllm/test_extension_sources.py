"""A configuration's build names the sources of each extension built for it by the name of the pin that arms it, so a
pin of a new built extension needs no new field; a pin whose sources the build does not name is refused."""

from __future__ import annotations

import dataclasses
import tomllib
from pathlib import Path

import pytest

from verity_vllm import configuration as C
from verity_vllm.errors import Refused
from verity_vllm.recorder import arming as P

NAME = next(iter(tomllib.loads(C.SUPPORTED.read_text())))


def test_a_build_names_the_sources_of_any_pins_extension(tmp_path: Path) -> None:
    supported = tmp_path / "supported.toml"
    supported.write_text(C.SUPPORTED.read_text().replace(f"[{NAME}.build.extensions]\n",
                                                         f"[{NAME}.build.extensions]\ntoy-selector = \"{'ab' * 64}\"\n"))
    extensions = C.read(NAME, supported, C.CARDS).build.extensions
    assert extensions["toy-selector"] == "ab" * 64 and set(extensions) == {"toy-selector", "canonical-dsa-topk"}


def test_a_pin_whose_extension_the_build_does_not_name_is_refused() -> None:
    c = C.load(NAME)
    c = dataclasses.replace(c, build=dataclasses.replace(c.build, extensions={}))
    with pytest.raises(Refused, match="pin-missing: canonical-dsa-topk: the configuration's build.extensions names no"):
        P.canonical_dsa_topk(c)
