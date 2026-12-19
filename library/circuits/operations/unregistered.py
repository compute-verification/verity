"""`verity.circuits.defs`' `primitive`, `composite` and `PrimitiveDefinition`, unregistered: for a Definition whose id
`op_circuits` registers too. A module that imports them from here imports them from `verity.circuits.defs` once
`op_circuits` is gone."""
from __future__ import annotations

from verity.circuits import defs

__all__ = ["PrimitiveDefinition", "composite", "primitive"]


def PrimitiveDefinition(*args, **kw) -> defs.PrimitiveDefinition:
    return defs.PrimitiveDefinition(*args, register=False, **kw)


def primitive(name, version, params, ret, doc="", conformance="not-yet-established", tables=(), ports=None):
    def deco(fn):
        return PrimitiveDefinition(name, version, tuple(params), ret, fn, doc=doc or (fn.__doc__ or ""),
                                   conformance=conformance, tables=tuple(tables), ports=ports)
    return deco


def composite(name, version, statics, signature, doc="", conformance="not-yet-established", refuse=None, ports=None):
    def deco(fn):
        return defs.CompositeDefinition(name, version, tuple(statics), signature, fn, doc=doc or (fn.__doc__ or ""),
                                        conformance=conformance, register=False, refuse=refuse, ports=ports)
    return deco
