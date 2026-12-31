module

public import Mathlib.Tactic.Attr.Register

@[expose] public section

/-- The lemmas that unfold a phase to its turns, its messages and its draws, each a list. -/
register_simp_attr phase
