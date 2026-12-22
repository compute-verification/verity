import security.Definitions.Protocols.Circuit

/-!
# One circuit statement read inside another

A statement `s` about a circuit `D` is embedded in a statement `s'` about a circuit `D'` when `D`'s gates
are gates of `D'`, every gate `s` claims follows in any trace of `D'` whose claimed gates follow, and the
two statements list the same ports in the same order: the same slot, the same gates under the map, the
same commitment. `Embedding.holds`: a witness of `s'` read through the map is a witness of `s`.

This is how a statement about the circuit an argument's caller selects (a block of a larger circuit, under
a native commitment) meets the statement a construction proves (its lowered circuit, which may hold more
gates, such as the gates that compute the commitments). It reads no construction.
-/

set_option autoImplicit false

namespace Verity.Security

variable {Op Op' : Nat → Type} {Blind : Type} {width : Nat}
variable {D : CircuitDescription Op} {D' : CircuitDescription Op'} {commit : Commitment Blind width}

/-- **`s` is read inside `s'`.** -/
structure Embedding (s : CircuitStatement D commit) (s' : CircuitStatement D' commit)
    (eval : ∀ {n}, Op n → Bits n → Bool) (eval' : ∀ {n}, Op' n → Bits n → Bool) where
  gate : D.Gate → D'.Gate
  correct : ∀ τ : D'.Trace, (∀ g, s'.inside g → D'.correctAt eval' τ g) →
    ∀ g, s.inside g → D.correctAt eval (fun x => τ (gate x)) g
  length : s.ports.length = s'.ports.length
  slot : ∀ i : Fin s.ports.length, (s.ports.get i).1.slot = (s'.ports.get (i.cast length)).1.slot
  gates : ∀ i : Fin s.ports.length, (s.ports.get i).1.gates.map gate = (s'.ports.get (i.cast length)).1.gates
  value : ∀ i : Fin s.ports.length, (s.ports.get i).2 = (s'.ports.get (i.cast length)).2

namespace Embedding

variable {s : CircuitStatement D commit} {s' : CircuitStatement D' commit}
  {eval : ∀ {n}, Op n → Bits n → Bool} {eval' : ∀ {n}, Op' n → Bits n → Bool}

/-- A witness of `s'` read through the map. -/
def witness (e : Embedding s s' eval eval') (w : s'.Witness) : s.Witness :=
  ⟨fun x => w.trace (e.gate x), fun i => w.blind (i.cast e.length)⟩

theorem commit_cast (slot : Nat) (b : Blind) : ∀ {n m : Nat} (h : n = m) (x : Bits n) (y : Bits m),
    (∀ k, x k = y (k.cast h)) → commit slot x b = commit slot y b := by
  intro n m h x y hxy
  subst h
  congr 1
  funext k
  exact hxy k

theorem commit_map {G G' : Type} (slot : Nat) (b : Blind) (f : G → G') (τ : G' → Bool) (l : List G) (l' : List G')
    (h : l.map f = l') :
    commit slot (fun i : Fin l.length => τ (f (l.get i))) b = commit slot (fun i : Fin l'.length => τ (l'.get i)) b := by
  subst h
  exact commit_cast slot b (List.length_map f).symm _ _ fun k => by simp [List.get_eq_getElem]

/-- **A witness of `s'` read through the map is a witness of `s`.** -/
theorem holds (e : Embedding s s' eval eval') {w : s'.Witness} (h : s'.Holds eval' w) : s.Holds eval (e.witness w) := by
  refine ⟨e.correct w.trace h.1, fun i => ?_⟩
  rw [e.value i, ← h.2 (i.cast e.length), e.slot i]
  exact commit_map _ _ e.gate w.trace _ _ (e.gates i)

/-- A statement with no witness embeds only in statements with no witness. -/
theorem no_witness (e : Embedding s s' eval eval') (h : ¬∃ w, s.Holds eval w) : ¬∃ w, s'.Holds eval' w :=
  fun ⟨w, hw⟩ => h ⟨e.witness w, e.holds hw⟩

end Embedding

end Verity.Security
