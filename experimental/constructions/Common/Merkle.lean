module

/-! A full binary tree, stopped after k pairings. Its last layer (the cap)
is public. The prover keeps all layers for repeated queries. Leaf hashing,
padding and the encoding of paths belong to callers. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.Common.Merkle

variable {Digest : Type} (node : Digest → Digest → Digest)

/-- The digest a path climbs to from `acc` at index `idx`, leaf side first. -/
def climb : Digest → Nat → List Digest → Digest
  | acc, _, [] => acc
  | acc, idx, s :: rest => climb (if idx % 2 = 0 then node acc s else node s acc) (idx / 2) rest

/-- Verify one leaf in a cap. Callers fix the cap length once per batch. -/
def opensAt [DecidableEq Digest] (cap : List Digest) (k i : Nat) (x : Digest) (path : List Digest) : Bool :=
  path.length == k && cap[i >>> k]? == some (climb node x i path)

variable [Inhabited Digest]

/-- The layer above: node i of the pair 2i, 2i + 1. -/
def above (layer : List Digest) : List Digest :=
  let a := layer.toArray
  (List.range (layer.length / 2)).map fun i => node (a.getD (2 * i) default) (a.getD (2 * i + 1) default)

/-- The layers from `bottom`, k above it. -/
def layersUp : Nat → List Digest → List (List Digest)
  | 0, bottom => [bottom]
  | k + 1, bottom => bottom :: layersUp k (above node bottom)

/-- The siblings of position p, from the leaves up, `k` of them. -/
def siblings (layers : List (List Digest)) (k p : Nat) : List Digest :=
  (List.range k).map fun h =>
    let i := p >>> h
    (layers.getD h []).getD (if i % 2 = 0 then i + 1 else i - 1) default

theorem siblings_length (layers : List (List Digest)) (k i : Nat) :
    (siblings layers k i).length = k := by simp [siblings]

private theorem last_succ (k : Nat) (b : List Digest) :
    (layersUp node (k+1) b).getLastD [] = (layersUp node k (above node b)).getLastD [] := by
  cases k <;> rfl

private theorem step_length {d : Nat} {b : List Digest} (hb : b.length = 2^(d+1)) :
    (above node b).length = 2^d := by simp [above,hb,Nat.pow_succ]

theorem cap_length {d k : Nat} (hk : k ≤ d) {b : List Digest} (hb : b.length = 2^d) :
    ((layersUp node k b).getLastD []).length = 2^(d-k) := by
  induction k generalizing b d with
  | zero => exact hb
  | succ k ih =>
    cases d with
    | zero => omega
    | succ d => rw [last_succ,Nat.succ_sub_succ_eq_sub]; exact ih (by omega : k ≤ d) (step_length node hb)

private theorem siblings_cons (k i : Nat) (b : List Digest) (ls : List (List Digest)) :
    siblings (b :: ls) (k+1) i =
      b.getD (if i % 2 = 0 then i+1 else i-1) default :: siblings ls k (i/2) := by
  simp [siblings,List.range_succ_eq_map,List.map_map,Function.comp_def,Nat.shiftRight_succ_inside]

/-- A path of k siblings opens to the cap entry selected by the remaining bits. -/
theorem climb_siblings {d k : Nat} (hk : k ≤ d) {b : List Digest} (hb : b.length = 2^d)
    {i : Nat} (hi : i < 2^d) :
    ((layersUp node k b).getLastD [])[i >>> k]? =
      some (climb node (b.getD i default) i (siblings (layersUp node k b) k i)) := by
  induction k generalizing d b i with
  | zero =>
    change b[i]? = some (b.getD i default)
    rw [List.getD_eq_getElem?_getD,List.getElem?_eq_getElem (by omega : i < b.length)]
    rfl
  | succ k ih =>
    cases d with
    | zero => omega
    | succ d =>
      have lt : i/2 < 2^d := by rw [Nat.pow_succ] at hi; omega
      rw [last_succ,Nat.shiftRight_succ_inside,ih (by omega : k ≤ d) (step_length node hb) lt,
        layersUp.eq_2,siblings_cons,climb]
      have e : (above node b).getD (i/2) default =
          node (b.getD (2*(i/2)) default) (b.getD (2*(i/2)+1) default) := by
        have hl : i/2 < b.length / 2 := by simp [hb,Nat.pow_succ,lt]
        simp [above,Array.getD_eq_getD_getElem?,List.getD_eq_getElem?_getD,hl]
      rw [e]
      split
      · rw [show 2*(i/2) = i by omega]
      · rw [show 2*(i/2) = i-1 by omega,show i-1+1 = i by omega]

theorem opensAt_siblings [DecidableEq Digest] {d k : Nat} (hk : k ≤ d) {b : List Digest}
    (hb : b.length = 2^d) {i : Nat} (hi : i < 2^d) :
    let layers := layersUp node k b
    opensAt node (layers.getLastD []) k i (b.getD i default) (siblings layers k i) = true := by
  simp only [opensAt,siblings_length,climb_siblings node hk hb hi,beq_self_eq_true,Bool.and_self]

end Constructions.Common.Merkle
