import verity.Semantics.Parties
import verity.Message.Words
namespace Verity

/-- The prover owns the value and the private randomness used to commit it. -/
structure Opening (r : Nat) where
  value : Bool
  blind : Bits r

abbrev Commit (r k : Nat) := Opening r → Vector Bool k

namespace Opening
variable {n r k : Nat}

/-- A root with no opening satisfies this implication for either bit. -/
def fixes (commit : Commit r k) (root : Bits k) (bit : Bool) : Prop :=
  ∀ u, (commit u).get = root → u.value = bit

theorem agree {commit : Commit r k} {c : Bits k} {x y : Bool}
    (left : fixes commit c x) (right : fixes commit c y)
    (u : Opening r) (opens : (commit u).get = c) : x = y :=
  (left u opens).symm.trans (right u opens)

/-- Check a predicate on the values bound to the expected roots. -/
def check (commit : Commit r k) (expected : Fin n → Bits k) (predicate : Bits n → Bool)
    (v : Fin n → Opening r) : Bool :=
  ((List.finRange n).all fun i => (commit (v i)).toList == List.ofFn (expected i)) &&
    predicate (Opening.value ∘ v)

theorem checked {commit : Commit r k} {expected : Fin n → Bits k} {predicate : Bits n → Bool}
    {v : Fin n → Opening r} (ok : check commit expected predicate v = true) :
    (∀ i, (commit (v i)).get = expected i) ∧ predicate (Opening.value ∘ v) = true := by
  obtain ⟨roots,yes⟩ := Bool.and_eq_true_iff.mp ok
  refine ⟨fun i => ?_,yes⟩
  have eq := eq_of_beq (List.all_eq_true.mp roots i (List.mem_finRange i))
  funext j
  simpa [List.getElem?_ofFn, Vector.getElem?_eq_getElem j.isLt, Vector.get, j.isLt]
    using congrArg (fun t : List Bool => t[j.val]?) eq

section
variable {I G : Type} {arity : I → Nat}

/-- A trace exists exactly when observations agree on overlaps, including
    repeated gates within a single query. Unseen gates are unconstrained. -/
theorem trace_iff (gate : (i : I) → Fin (arity i) → G) (bits : (i : I) → Bits (arity i)) :
    (∃ τ : G → Bool, ∀ i, τ ∘ gate i = bits i) ↔
    ∀ i a j b, gate i a = gate j b → bits i a = bits j b := by
  constructor
  · rintro ⟨τ,h⟩ i a j b same
    rw [← h i, ← h j]
    exact congrArg τ same
  · intro agree
    classical
    let seen (g : G) := ∃ i a, gate i a = g ∧ bits i a = true
    refine ⟨fun g => decide (seen g),fun i => ?_⟩
    funext a
    change decide (seen (gate i a)) = bits i a
    apply Bool.eq_iff_iff.mpr
    rw [decide_eq_true_eq]
    constructor
    · rintro ⟨j,b,same,yes⟩
      exact (agree i a j b same.symm).trans yes
    · exact fun yes => ⟨i,a,rfl,yes⟩

/-- Only the used roots must bind. This trace explains these observations,
    without asserting a choice before sampling. -/
theorem joint {commit : Commit r k} (root : G → Bits k)
    (gate : (i : I) → Fin (arity i) → G) (test : (i : I) → Bits (arity i) → Bool)
    (v : (i : I) → Fin (arity i) → Opening r)
    (binding : ∀ i a, ∃ bit, fixes commit (root (gate i a)) bit)
    (ok : ∀ i, check commit (root ∘ gate i) (test i) (v i) = true) :
    ∃ τ : G → Bool, ∀ i, τ ∘ gate i = value ∘ v i ∧ test i (τ ∘ gate i) = true := by
  have consistent : ∃ τ : G → Bool, ∀ i, τ ∘ gate i = value ∘ v i := by
    apply (trace_iff gate (fun i => value ∘ v i)).mpr
    intro i a j b same
    obtain ⟨_,fixed⟩ := binding i a
    have other : (commit (v j b)).get = root (gate i a) := by
      rw [same]; exact (checked (ok j)).1 b
    exact (fixed _ ((checked (ok i)).1 a)).trans (fixed _ other).symm
  obtain ⟨τ,h⟩ := consistent
  exact ⟨τ,fun i => ⟨h i,by rw [h i]; exact (checked (ok i)).2⟩⟩
end

/-- Wire format for direct disclosure. Other proofs can use different encodings. -/
def encode (v : Opening r) : Vector Bool (r+1) := Vector.ofFn (Fin.cases v.value v.blind)
def decode (bits : Bits (r+1)) : Opening r := ⟨bits 0, fun i => bits i.succ⟩

@[simp] theorem roundtrip (v : Opening r) : decode (encode v).get = v := by
  cases v
  simp [decode,encode,get_ofFn]

/-- Each string has an opening under the transparent encoding. -/
theorem fixes_encode (root : Bits (r+1)) (b : Bool) : fixes encode root b ↔ root 0 = b := by
  refine ⟨fun f => f (decode root) ?_, fun h u eq => ?_⟩
  · simp only [decode,encode,get_ofFn]
    funext i
    cases i using Fin.cases <;> rfl
  · exact (congrArg value (roundtrip u)).symm.trans ((congrFun eq 0).trans h)

/-- A transparent argument for any predicate on a fixed number of openings. -/
def disclose {O : Inputs} {S : Type} (relation : S → (Fin n → Opening r) → Bool) :
    Protocol O (Parties S (Fin n → Opening r)) Done :=
  (Parties.publish (n*(r+1)) (fun _ v => pack (encode ∘ v))).conclude
    fun (m,s) => relation s (decode ∘ word m)

theorem disclose_correct {O : Inputs} {S : Type}
    (relation : S → (Fin n → Opening r) → Bool) (s : S) (v : Fin n → Opening r)
    (t : (disclose (O := O) relation).order.Tape O) :
    let p := disclose (O := O) relation
    p.run (Parties.inputs s v) t = relation s v := by
  change relation s (decode ∘ word (pack (encode ∘ v)).get) = relation s v
  apply congrArg (relation s)
  funext i
  simp [Function.comp]

theorem disclose_establishes {O : Inputs} {S : Type}
    (relation : S → (Fin n → Opening r) → Bool) (claim : Option S)
    (h : (disclose (O := O) relation).order.Seen .verifier) :
    establishes (disclose (O := O) relation).verify (hasWitness relation) claim h := by
  intro s _ ok
  change (true && relation s (decode ∘ word h)) = true at ok
  exact ⟨decode ∘ word h,(Bool.and_eq_true_iff.mp ok).2⟩
end Opening
end Verity
