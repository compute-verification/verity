"""Data: the dispatcher ops that compute nothing, by kind, by name without overload: the only observed operations
alignment skips, each kind as alignment reads it."""

from __future__ import annotations

from collections.abc import Mapping

VIEWS = frozenset({
    "aten.view", "aten._unsafe_view", "aten.reshape", "aten.t", "aten.transpose", "aten.permute", "aten.split",
    "aten.split_with_sizes", "aten.slice", "aten.select", "aten.unsqueeze", "aten.squeeze", "aten.expand",
    "aten.expand_as", "aten.alias", "aten.detach", "aten.detach_", "aten.narrow", "aten.as_strided", "aten.unbind", "aten.view_as",
    "aten.flatten", "aten.unflatten", "aten.resolve_conj", "aten.resolve_neg", "aten.movedim", "aten.chunk",
    "aten.numpy_T",
})
"""Aliases: the result lies in an argument's allocation. Where one returns a fresh allocation instead (a reshape of a
view no strides express), it is a copy from ``self``."""
ALLOCATIONS = frozenset({"aten.empty", "aten.empty_like", "aten.empty_strided", "aten.empty_permuted", "aten.new_empty",
                         "aten.new_empty_strided"})
FILLS = frozenset({
    "aten.zeros", "aten.zeros_like", "aten.ones", "aten.ones_like", "aten.full", "aten.full_like", "aten.new_zeros",
    "aten.new_ones", "aten.new_full", "aten.zero_", "aten.fill_",
})
"""Constant writes: what they write reaches a call only as a `Constant` the plan states."""
COPIES: Mapping[str, tuple[str, str]] = {
    "aten.copy_": ("src", "self"), "aten.clone": ("self", "return"), "aten.contiguous": ("self", "return"),
    "aten.to": ("self", "return"), "aten._to_copy": ("self", "return"),
}
"""Copies, as (source, destination): one that changes the dtype computes, and is a launch the plan names."""
METADATA = frozenset({"aten._local_scalar_dense", "aten.item", "aten.sym_size", "aten.sym_numel", "aten.record_stream"})
