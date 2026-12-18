"""The one door through which entries from outside the package reach it: `Adapter` takes an `Extensions`, `DEFAULT` the
package's own."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .kernels.dispatch import CHOICES, Choice
from .model.architectures import ARCHITECTURES, Architecture
from .pins import PINS, Pin
from .recorder import api
from .recorder.api import VllmApi
from .recorder.builds import BUILDS
from .recorder.hooks import SITES, HookSite


@dataclass(frozen=True, kw_only=True)
class Extensions:
    """Every registry the package reads: dispatch choices, architectures by model type, hook sites, engine pins and the
    vLLM API of each build. One choice a key, site a build and role, pin a name."""

    choices: tuple[Choice, ...]
    architectures: Mapping[str, Architecture]
    sites: tuple[HookSite, ...]
    pins: tuple[Pin, ...]
    builds: Mapping[str, VllmApi]

    def with_(self, *, choices: Sequence[Choice] = (), architectures: Mapping[str, Architecture] | None = None,
              sites: Sequence[HookSite] = (), pins: Sequence[Pin] = (),
              builds: Mapping[str, VllmApi] | None = None) -> Extensions:
        """These entries added, each replacing the one of its key."""
        return Extensions(
            choices=tuple({(c.architecture, c.mode, c.operation, c.format): c for c in (*self.choices, *choices)}.values()),
            architectures={**self.architectures, **(architectures or {})},
            sites=tuple({(s.build, s.role): s for s in (*self.sites, *sites)}.values()),
            pins=tuple({p.name: p for p in (*self.pins, *pins)}.values()),
            builds={**self.builds, **(builds or {})})

    def api(self, build: str) -> VllmApi:
        """Refused ``hook-site-missing`` for a build with none."""
        return api.of(build, self.builds)

    def sites_at(self, build: str) -> tuple[HookSite, ...]:
        return tuple(s for s in self.sites if s.build == build)


DEFAULT = Extensions(choices=CHOICES, architectures=ARCHITECTURES, sites=SITES, pins=PINS, builds=BUILDS)
