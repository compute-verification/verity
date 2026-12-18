"""The one door through which entries from outside the package reach it: `Adapter` takes an `Extensions`, `DEFAULT` the
package's own."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .compiler.plan import Dispatch, Drafter, Program
from .compiler.programs import DRAFTERS, PROGRAMS
from .configuration import Configuration
from .kernels.dispatch import CHOICES, Choice
from .model.architectures import ARCHITECTURES, Architecture
from .model.describe import describe
from .model.weights import WALKERS, Walker
from .pins import PINS, Pin
from .recorder import api
from .recorder.api import VllmApi
from .recorder.builds import BUILDS
from .recorder.hooks import SITES, HookSite


@dataclass(frozen=True, kw_only=True)
class Extensions:
    """Every registry the package reads: dispatch choices, programs by pass and block kind, drafters by drafting
    method, region walkers by block kind, architectures by model type, hook sites, engine pins and the vLLM API of each
    build. One choice an architecture, mode and run, site a build and role, pin a name."""

    choices: tuple[Choice, ...]
    programs: Mapping[str, Program]
    drafters: Mapping[str, Drafter]
    walkers: Mapping[str, Walker]
    architectures: Mapping[str, Architecture]
    sites: tuple[HookSite, ...]
    pins: tuple[Pin, ...]
    builds: Mapping[str, VllmApi]

    def with_(self, *, choices: Sequence[Choice] = (), programs: Mapping[str, Program] | None = None,
              drafters: Mapping[str, Drafter] | None = None, walkers: Mapping[str, Walker] | None = None,
              architectures: Mapping[str, Architecture] | None = None, sites: Sequence[HookSite] = (),
              pins: Sequence[Pin] = (), builds: Mapping[str, VllmApi] | None = None) -> Extensions:
        """These entries added, each replacing the one of its key."""
        return Extensions(
            choices=tuple({(c.architecture, c.mode, c.ops): c for c in (*self.choices, *choices)}.values()),
            programs={**self.programs, **(programs or {})}, drafters={**self.drafters, **(drafters or {})},
            walkers={**self.walkers, **(walkers or {})}, architectures={**self.architectures, **(architectures or {})},
            sites=tuple({(s.build, s.role): s for s in (*self.sites, *sites)}.values()),
            pins=tuple({p.name: p for p in (*self.pins, *pins)}.values()),
            builds={**self.builds, **(builds or {})})

    def resolve(self, configuration: Configuration, config_json: bytes) -> Dispatch:
        """``configuration`` with the model ``config_json`` describes at each rank, resolved against these entries
        (`Dispatch.of`)."""
        models = [describe(config_json, configuration.checkpoint, configuration.world, rank, self.architectures)
                  for rank in range(configuration.world)]
        return Dispatch.of(configuration, models, choices=self.choices, programs=self.programs, drafters=self.drafters,
                           walkers=self.walkers)

    def api(self, build: str) -> VllmApi:
        """Refused ``hook-site-missing`` for a build with none."""
        return api.of(build, self.builds)

    def sites_at(self, build: str) -> tuple[HookSite, ...]:
        return tuple(s for s in self.sites if s.build == build)


DEFAULT = Extensions(choices=CHOICES, programs=PROGRAMS, drafters=DRAFTERS, walkers=WALKERS, architectures=ARCHITECTURES,
                     sites=SITES, pins=PINS, builds=BUILDS)
