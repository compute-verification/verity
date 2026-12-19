"""The one door through which entries from outside the package reach it: `Adapter` takes an `Extensions`, `DEFAULT` the
package's own."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .compiler.plan import BlockKind, Dispatch, Drafter, Program
from .compiler.programs import BLOCKS, DRAFTERS, PROGRAMS
from .configuration import Configuration
from .kernels.dispatch import CHOICES, Choice
from .model.architectures import ARCHITECTURES, Architecture
from .model.describe import describe
from .pins import PINS, Pin
from .recorder.api import VllmApi
from .recorder.builds import BUILDS
from .recorder.hooks import SITES, HookSite
from .recorder.arming import Serving


@dataclass(frozen=True, kw_only=True)
class Extensions:
    """Every registry the package reads: dispatch choices, programs by name, drafters by drafting method, block kinds
    (each its description, program and regions) by kind, architectures by model type, hook sites, engine pins and the vLLM API of each
    build. One choice an architecture, mode and run, site a build and role, pin a name."""

    choices: tuple[Choice, ...]
    programs: Mapping[str, Program]
    drafters: Mapping[str, Drafter]
    blocks: Mapping[str, BlockKind]
    architectures: Mapping[str, Architecture]
    sites: tuple[HookSite, ...]
    pins: tuple[Pin, ...]
    builds: Mapping[str, VllmApi]

    def with_(self, *, choices: Sequence[Choice] = (), programs: Mapping[str, Program] | None = None,
              drafters: Mapping[str, Drafter] | None = None, blocks: Mapping[str, BlockKind] | None = None,
              architectures: Mapping[str, Architecture] | None = None, sites: Sequence[HookSite] = (),
              pins: Sequence[Pin] = (), builds: Mapping[str, VllmApi] | None = None) -> Extensions:
        """These entries added, each replacing the one of its key."""
        return Extensions(
            choices=tuple({(c.architecture, c.mode, c.ops): c for c in (*self.choices, *choices)}.values()),
            programs={**self.programs, **(programs or {})}, drafters={**self.drafters, **(drafters or {})},
            blocks={**self.blocks, **(blocks or {})}, architectures={**self.architectures, **(architectures or {})},
            sites=tuple({(s.build, s.role): s for s in (*self.sites, *sites)}.values()),
            pins=tuple({p.name: p for p in (*self.pins, *pins)}.values()),
            builds={**self.builds, **(builds or {})})

    def resolve(self, configuration: Configuration, config_json: bytes) -> Dispatch:
        """``configuration`` with the model ``config_json`` describes at each rank, resolved against these entries
        (`Dispatch.of`)."""
        describers = {kind: b.describe for kind, b in self.blocks.items()}
        models = [describe(config_json, configuration.checkpoint, configuration.world, rank, self.architectures, describers)
                  for rank in range(configuration.world)]
        return Dispatch.resolve(configuration, models, choices=self.choices, programs=self.programs, drafters=self.drafters,
                           blocks=self.blocks)

    def serving(self, build: str) -> Serving:
        """vLLM at ``build`` with these entries (`Serving.at`)."""
        return Serving.at(build, self.builds, self.pins, self.sites)


DEFAULT = Extensions(choices=CHOICES, programs=PROGRAMS, drafters=DRAFTERS, blocks=BLOCKS, architectures=ARCHITECTURES,
                     sites=SITES, pins=PINS, builds=BUILDS)
