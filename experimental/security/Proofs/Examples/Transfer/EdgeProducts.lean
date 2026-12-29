import security.Proofs.Transfer.DenseProducts
import security.Proofs.Transfer.Bound
import security.Proofs.Examples.Transfer.Honest
import security.Proofs.Examples.Transfer.Correspondence

/-! One mask per operand. Check only positive products along the
    edges of a simple graph. Each product costs two NANDs in the
    reference circuit. Neither of the two inputs nor the intermediate
    negated product is included in the checked vector. -/
set_option autoImplicit false
namespace Verity.Transfer.EdgeProducts
open Verity Program InputComplexity FullHash Parents Classical
variable {V J : Type} {n d Δ g K h q s num den : Nat}

abbrev Draw (V : Type) (n : Nat) := Bits n × (V → Bool)
abbrev Ports (V : Type) (n : Nat) := (Fin n ⊕ Bool) ⊕ V

def X (w : Draw V n) := Sum.elim (raw w.1) w.2
variable (port : V → Fin n ⊕ Bool) (left right : J → V)

def mask (x : Bits n) (r : V → Bool) (v : V) := raw x (port v) ^^ r v
def T (w : Draw V n) (j : J) :=
  mask port w.1 w.2 (left j) && mask port w.1 w.2 (right j)

/-- Algebraic de-masking is distinct from the cost of the checked products. -/
theorem unmask : ∀ a b r s : Bool,
    (((a ^^ r) && (b ^^ s)) ^^ (a && s) ^^ (r && b) ^^ (r && s)) = (a && b) := by decide

private theorem cancel (x : Bits n) (r : V → Bool) :
    mask port x (mask port x r) = r := by
  funext v
  simp [mask]

variable [Listed V] [Listed J]

/-- Cost of the checked computation alone. This omits de-masking and
    any separate work by the verifier or the commitment scheme. -/
theorem honest : (@X V n) ⟶[BitOp.eval,fun _ => True,4*width V+2*width J] T port left right := by
  let a (v : V) : Ports V n := .inl (port v)
  let b (v : V) : Ports V n := .inr v
  let ix (v : V) : (V × Fin 4) ⊕ Ports V n := .inl (v,3)
  have operands := xorLayer X a b
  have first := Complexity.compose_direct BitOp.eval _ operands
    (parallel _ (ix ∘ left) (ix ∘ right))
  let neg (j : J) : J ⊕ (V × Fin 4) ⊕ Ports V n := .inl j
  have last := Complexity.compose_direct BitOp.eval _ first (parallel _ neg neg)
  obtain ⟨C,size,f,r,ok⟩ := select last Sum.inl
  refine ⟨C,by omega,f,r,?_⟩
  intro w _
  rw [ok w trivial]
  funext j
  simp [appendNand,neg,ix,stages,xor_last,a,b,X,T,nand,mask]

variable {xs : List (Bits n)} {rs : List (V → Bool)} {b : Cost}

omit [Listed J] in
/-- Fix the effective operands. The entire checked vector is then
    constant. Re-create the original masks using at most one NAND per vertex. -/
theorem simple {c k : Nat} (data : 0 < xs.length) (coins : Uniform rs)
    (hc : 1 ≤ c) (hk : 2 ≤ k) :
    InformationalSimplicity (pairs xs rs) Prod.fst xs raw ⟨c,k,width V,2*width V⟩
      (fun _ => True) (Complexity.joint X (T port left right)) := by
  let draw (r : V → Bool) (x : Bits n) := (x,mask port x r)
  have pos := List.length_pos_of_mem (coins.full (fun _ => false))
  refine ⟨_,rs,draw,by rw [pairs_length]; exact Nat.mul_pos pos data,?_,?_⟩
  · intro E
    rw [swap rs xs,count_rows,count_rows,pairs_length,pairs_length,Nat.mul_comm rs.length]
    have eq : (fun x => hits rs (fun r => E (draw r x))) = fun x => hits rs (fun r => E (x,r)) :=
      funext fun x => permute (coins.perm (mask port x) (cancel port x)) (fun r => E (x,r))
    exact congrArg (fun l => xs.length * rs.length * (xs.map l).sum) eq
  · intro r
    refine ⟨fun _ => rfl,(Low.of_gates hc hk ?_).reproducible _⟩
    let pick : Ports V n ⊕ J → V ⊕ (Fin n ⊕ Bool)
      | .inl (.inl i) => .inr i
      | .inl (.inr v) => if r v then .inl v else .inr (port v)
      | .inr j => .inr (.inr (r (left j) && r (right j)))
    have eq : (fun x => appendNand raw port port x ∘ pick) =
        Complexity.joint X (T port left right) ∘ draw r := by
      funext x i
      rcases i with (i|v)|j
      · rfl
      · cases z : r v <;> simp [pick,draw,X,mask,Complexity.joint,z,appendNand,nand]
      · simp [pick,draw,Complexity.joint,T,cancel,appendNand,raw]
    rw [← eq]
    exact select (parallel raw port port) pick

private noncomputable def toggle (v : V) (r : V → Bool) (i : V) := if i = v then !(r i) else r i

omit [Listed V] in
/-- Find a high-density fiber at a single task input. This is used only
    to constrain the fixed wiring, never to condition the task bound. -/
private theorem fiber {E : Draw V n → Prop}
    (large : den * hits (pairs xs rs) E > num * (pairs xs rs).length) :
    ∃ x, den * hits rs (fun r => E (x,r)) > num * rs.length := by
  apply byContradiction
  intro no
  have bnd := bound_rows xs rs E (fun _ => True) den (num*rs.length)
    (fun x _ => by rw [ite_true]; exact Nat.le_of_not_gt (fun h => no ⟨x,h⟩))
  apply Nat.not_le_of_gt large
  simpa [hits,Nat.mul_left_comm] using bnd

variable (apart : ∀ i, left i ≠ right i)
  (distinct : ∀ i j, (left j = left i ∨ left j = right i) →
      (right j = left i ∨ right j = right i) → j = i)
  (incident : V → List J) (degree : ∀ v, (incident v).length ≤ Δ)
  (covers : ∀ j v, left j = v ∨ right j = v → j ∈ incident v)
  (js : List J) (nd : js.Nodup)
include apart distinct degree covers nd

omit [Listed V] [Listed J] in
/-- Concentrate on one task input for the tests. The same pins must work
    for every task input on the original event. -/
theorem probes {E : Draw V n → Prop} (coins : Uniform rs)
    (tail : den * 31^(d+1) ≤ num * 32^(d+1))
    (large : num * (pairs xs rs).length < den * hits (pairs xs rs) E) :
    ∃ (l : List J) (F : Draw V n → Prop), l.Nodup ∧ js.length ≤ l.length+5*d*Δ ∧
      (∀ w, F w → E w) ∧ Probes X (fun w (j : {j // j ∈ l}) => T port left right w j.val) F := by
  obtain ⟨x,high⟩ := fiber large
  let restrict (w : Draw V n) := E w ∧ w.1 = x
  let ws := rs.map (Prod.mk x)
  let flip (v : V) (w : Draw V n) : Draw V n := (w.1,toggle v w.2)
  have law (v) : (ws.map (flip v)).Perm ws := by
    have h := coins.perm (toggle v)
      (fun r => funext fun i => by by_cases e : i=v <;> simp [toggle,e])
    simpa [ws,flip,Function.comp_def] using h.map (Prod.mk x)
  have large' : 31^(d+1) * ws.length < 32^(d+1) * hits ws restrict := by
    have eq : hits ws restrict = hits rs (fun r => E (x,r)) := by
      simp [ws,hits,List.countP_map,restrict,Function.comp_def]
    rw [eq,show ws.length = rs.length from List.length_map _]
    have h := Nat.mul_lt_mul_of_pos_left high (Nat.pow_pos (by decide : 0 < 32) (n := d+1))
    rw [← Nat.mul_assoc, Nat.mul_comm _ num,Nat.mul_left_comm _ den] at h
    have less := Nat.lt_of_le_of_lt (Nat.mul_le_mul_right rs.length tail) h
    rw [Nat.mul_assoc] at less
    exact Nat.lt_of_mul_lt_mul_left less
  let u (w : Draw V n) := mask port w.1 w.2
  have change (v : V) (w : Draw V n) (i : V) :
      u (flip v w) i = if i = v then !(u w i) else u w i := by
    by_cases e : i = v <;> simp [u,mask,flip,toggle,e]
  have dep : ∀ _i : J, ∀ k, ∃ v, ∀ w z, restrict w → restrict z → u w v = u z v → X w k = X z k := by
    rintro i (a|v)
    · exact ⟨left i, fun w z hw hz _ => by simp [X,hw.2,hz.2]⟩
    · refine ⟨v,?_⟩
      intro w z hw hz eq
      simp [u,mask,hw.2,hz.2] at eq
      exact eq
  obtain ⟨l,F,uniq,count,sub,tests⟩ := dense_products (T := T port left right) (X := X)
    (d := d) u flip law change left right apart distinct (fun _ _ _ => rfl) dep
    incident degree covers js nd large'
  exact ⟨l,F,uniq,count,fun w hw => (sub w hw).1,tests⟩

omit [Listed V] [Listed J] in
/-- A lower bound on computing the declared vector at the specified success rate. -/
theorem hard (coins : Uniform rs)
    (tail : den * 31^(d+1) ≤ num * 32^(d+1)) :
    ComputationalHardness (pairs xs rs) X (T port left right)
      (2*(js.length - 5*d*Δ)) num den := by
  apply hardness_of_subsets
  intro E large
  obtain ⟨l,F,uniq,count,sub,tests⟩ :=
    probes port left right apart distinct incident degree covers js nd coins tail large
  exact ⟨l,F,uniq,by omega,sub,tests.toTests⟩

variable {C : CircuitDescription BitOp}

omit [Listed J] in
/-- Transfer to any q designated wires of the actual circuit, including
    private outputs. No knowledge of their use by the prover is required. -/
theorem transfer {E : Draw V n → Prop} {feed : C.Gate → Ports V n}
    (coins : Uniform rs) (data : 0 < xs.length)
    (tail : den * 31^(d+1) ≤ num * 32^(d+1))
    (agree : Matches E (trace C feed X) (T port left right) (fun _ => True) (fun _ => True))
    (large : num * (pairs xs rs).length < den * hits (pairs xs rs) E)
    (room : C.computedGates.length ≤ 2*(js.length-5*d*Δ)+s)
    (hc : 1 ≤ b.cLoc) (hk : 2 ≤ b.kLoc)
    (work : width V+(4*s+q) ≤ b.cTot) (bits : 2*width V+2*(4*s+q) ≤ b.kTot)
    (read : Fin q → C.Gate) :
    InformationalSimplicity (pairs xs rs) Prod.fst xs raw b E
      (fun w => trace C feed X w ∘ read) := by
  obtain ⟨l,F,uniq,count,sub,tests⟩ :=
    probes port left right apart distinct incident degree covers js nd coins tail large
  exact tests.subset_transfer (C := C) (feed := feed) (T := T port left right) (s := s)
    sub uniq agree (by omega) (simple port left right data coins hc hk) hc hk work bits read

omit [Listed J] in
/-- A single ideal vector query before its uniformly random answer.
    All computations, including the private output, use a fixed circuit
    once that answer is fixed. -/
theorem security (coins : Uniform rs) (data : 0 < xs.length)
    (tail : den * 31^(d+1) ≤ num * 32^(d+1))
    (room : C.computedGates.length ≤ 2*(js.length-5*d*Δ)+s)
    (hc : 1 ≤ b.cLoc) (hk : 2 ≤ b.kLoc)
    (work : width V+(4*s+q) ≤ b.cTot) (bits : 2*width V+2*(4*s+q) ≤ b.kTot)
    {Q : Bits n → Bits q → Prop} (ban : Task.Hard xs (Within raw · b) Q num den)
    {hs : List ((J → Bool) → Bits h)} (tables : Uniform hs)
    (feed : Bits h → C.Gate → Ports V n) (pin : Bits h → J → C.Gate)
    (output : Bits h → Fin q → C.Gate) (query : Draw V n → J → Bool)
    (before : ∀ z w, trace C (feed z) X w ∘ pin z = query w)
    (reply : Draw V n → Bits h → Bits h) :
    Task.Joint (pairs (pairs xs rs) hs) (fun p => p.1.1)
      (fun p => reply p.1 (p.2 (query p.1)) = p.2 (T port left right p.1))
      (fun p => let z := p.2 (query p.1)
                trace C (feed z) X p.1 ∘ output z)
      Q (num*2^h+den) (den*2^h) := by
  have corr := vector_correspondence (C := C) (pairs xs rs) X (T port left right)
    tables query reply feed pin before
  have answer := corr.joint (α := num) (task := Prod.fst) output ban (fun z agree large =>
    transfer port left right apart distinct incident degree covers js nd
      (C := C) (feed := feed z) coins data tail agree large room hc hk work bits (output z))
  rwa [Nat.max_self,Nat.one_mul] at answer

end Verity.Transfer.EdgeProducts
