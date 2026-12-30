module

public import security.Proofs.Transfer.DenseProducts
public import security.Proofs.Transfer.Bound
public import security.Proofs.Examples.Transfer.Honest
public import security.Proofs.Examples.Transfer.Correspondence

/-! One mask per operand. Check only positive products along the
    edges of a simple graph. Each product costs two NANDs in the
    reference circuit. Neither of the two inputs nor the intermediate
    negated product is included in the checked vector. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Verity.Transfer.EdgeProducts
open Verity Program InputComplexity FullHash Parents Classical
variable {V J : Type} {n d maxDegree g K h q s num den : Nat}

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

theorem cancel (x : Bits n) (r : V → Bool) :
    mask port x (mask port x r) = r := by
  funext v
  simp [mask]

variable [Listed V] [Listed J]

/-- Cost of the checked computation alone. This omits de-masking and
    any separate work by the verifier or the commitment scheme. -/
theorem negative : (@X V n) ⟶[BitOp.eval,fun _ => True,4*width V+width J]
      (fun w j => !(T port left right w j)) := by
  let a (v : V) : Ports V n := .inl (port v)
  let b (v : V) : Ports V n := .inr v
  let ix (v : V) : (V × Fin 4) ⊕ Ports V n := .inl (v,3)
  have operands := xorLayer X a b
  have first := Complexity.compose_direct BitOp.eval _ operands
    (parallel _ (ix ∘ left) (ix ∘ right))
  obtain ⟨C,size,f,r,ok⟩ := select first Sum.inl
  refine ⟨C,size,f,r,?_⟩
  intro w _
  rw [ok w trivial]
  funext j
  simp [appendNand,ix,stages,xor_last,a,b,X,T,nand,mask]

theorem honest : (@X V n) ⟶[BitOp.eval,fun _ => True,4*width V+2*width J] T port left right := by
  have last := Complexity.compose_direct BitOp.eval _ (negative port left right)
    (parallel _ (id : J → J) id)
  obtain ⟨C,size,f,r,ok⟩ := select last Sum.inl
  refine ⟨C,by omega,f,r,?_⟩
  intro w _
  rw [ok w trivial]
  funext j
  simp [appendNand,nand]

variable {xs : List (Bits n)} {rs : List (V → Bool)} {b : Cost}

def draw (port : V → Fin n ⊕ Bool) (r : V → Bool) (x : Bits n) := (x,mask port x r)

omit [Listed J] [Listed V] in
theorem draw_law (coins : Uniform rs) (E : Draw V n → Prop) :
    (pairs xs rs).length * hits (pairs rs xs) (fun p => E (draw port p.1 p.2)) =
      (pairs rs xs).length * hits (pairs xs rs) E := by
  rw [swap rs xs,count_rows,count_rows,pairs_length,pairs_length,Nat.mul_comm rs.length]
  have eq : (fun x => hits rs (fun r => E (draw port r x))) = fun x => hits rs (fun r => E (x,r)) :=
    funext fun x => permute (coins.perm (mask port x) (cancel port x)) (fun r => E (x,r))
  exact congrArg (fun l => xs.length * rs.length * (xs.map l).sum) eq

omit [Listed J] in
theorem seed {c k : Nat} (hc : 1 ≤ c) (hk : 2 ≤ k) (r : V → Bool) :
    Low c k raw (fun x => Sum.elim (X (draw port r x)) (id : Bool → Bool))
      (width V) (2*width V) := by
  let pick : Ports V n ⊕ Bool → V ⊕ (Fin n ⊕ Bool)
    | .inl (.inl i) => .inr i
    | .inl (.inr v) => if r v then .inl v else .inr (port v)
    | .inr b => .inr (.inr b)
  have eq : (fun x => appendNand raw port port x ∘ pick) =
      (fun x => Sum.elim (X (draw port r x)) (id : Bool → Bool)) := by
    funext x i
    rcases i with (i|v)|j
    · rfl
    · cases z : r v <;> simp [pick,draw,X,mask,z,appendNand,nand]
    · rfl
  rw [← eq]
  exact Low.of_gates hc hk (select (parallel raw port port) pick)

omit [Listed J] in
/-- Fix the effective operands. The entire checked vector is then
    constant. Re-create the original masks using at most one NAND per vertex. -/
theorem simple {c k : Nat} (data : 0 < xs.length) (coins : Uniform rs)
    (hc : 1 ≤ c) (hk : 2 ≤ k) :
    DistributionalComm (pairs xs rs) Prod.fst xs raw ⟨c,k,width V,2*width V⟩
      (fun _ => True) (Complexity.joint X (T port left right)) := by
  have pos := List.length_pos_of_mem (coins.full (fun _ => false))
  refine ⟨_,rs,draw port,by rw [pairs_length]; exact Nat.mul_pos pos data,draw_law port coins,?_⟩
  intro r
  let pick : Ports V n ⊕ J → Ports V n ⊕ Bool :=
    Sum.map id (fun j => r (left j) && r (right j))
  refine ⟨fun _ => rfl,_,⟨_,_,Nat.le_refl _,Nat.le_refl _,(seed port hc hk r).select pick⟩,?_⟩
  intro x _
  funext p
  cases p with
  | inl => rfl
  | inr => simp [pick,draw,Complexity.joint,T,cancel]

private noncomputable def toggle (v : V) (r : V → Bool) (i : V) := if i = v then !(r i) else r i

omit [Listed V] [Listed J] in
theorem flips (x : Bits n) (coins : Uniform rs) :
    ∃ flip : V → Draw V n → Draw V n,
      (∀ v, ((rs.map (Prod.mk x)).map (flip v)).Perm (rs.map (Prod.mk x))) ∧
      ∀ v w i, mask port (flip v w).1 (flip v w).2 i =
        if i = v then !(mask port w.1 w.2 i) else mask port w.1 w.2 i := by
  refine ⟨fun v w => (w.1,toggle v w.2),?_,?_⟩
  · intro v
    have h := coins.perm (toggle v)
      (fun r => funext fun i => by by_cases e : i=v <;> simp [toggle,e])
    simpa [Function.comp_def] using h.map (Prod.mk x)
  · intro v w i
    by_cases e : i = v <;> simp [mask,toggle,e]

omit [Listed J] [Listed V] in
/-- When no checked value is needed, the original challenge serves
    as seed. At each seed all the inputs are projections or constants. -/
theorem inputs {c k : Nat} (data : 0 < xs.length) (coins : 0 < rs.length)
    (hc : 1 ≤ c) (hk : 2 ≤ k) :
    DistributionalComm (pairs xs rs) Prod.fst xs raw ⟨c,k,0,0⟩ (fun _ => True) X := by
  refine ⟨_,rs,fun r x => (x,r),by rw [pairs_length]; exact Nat.mul_pos coins data,?_,?_⟩
  · intro E
    rw [swap rs xs _]
    simp [Nat.mul_comm]
  · intro r
    have h := make (n := 0) Fin.elim0 Fin.elim0 (@raw n) Listed.items Listed.all
    let pick : Ports V n → Fin 0 ⊕ (Fin n ⊕ Bool) := Sum.elim Sum.inr (fun v => .inr (.inr (r v)))
    have eq : (fun x => layer Fin.elim0 Fin.elim0 (@raw n) x ∘ pick) =
        (X ∘ fun x => (x,r)) := by
      funext x i
      cases i <;> rfl
    have chosen := select h pick
    rw [eq] at chosen
    exact ⟨fun _ => rfl,(Low.of_gates hc hk chosen).reproducible _⟩

variable (apart : ∀ i, left i ≠ right i)
  (distinct : ∀ i j, (left j = left i ∨ left j = right i) →
      (right j = left i ∨ right j = right i) → j = i)
  (incident : V → List J) (degree : ∀ v, (incident v).length ≤ maxDegree)
  (covers : ∀ j v, left j = v ∨ right j = v → j ∈ incident v)
  (js : List J) (nd : js.Nodup)
include apart distinct degree covers nd

omit [Listed V] [Listed J] in
/-- Concentrate on one task input for the tests. The same pins must work
    for every task input on the original event. -/
theorem probes {E : Draw V n → Prop} (coins : Uniform rs)
    (tail : den * 31^(d+1) ≤ num * 32^(d+1))
    (large : num * (pairs xs rs).length < den * hits (pairs xs rs) E) :
    ∃ (l : List J) (F : Draw V n → Prop), l.Nodup ∧ l ⊆ js ∧ js.length ≤ l.length+5*d*maxDegree ∧
      (∀ w, F w → E w) ∧ (∀ w z, F w → F z → w.1 = z.1) ∧
      Probes X (fun w (j : {j // j ∈ l}) => T port left right w j.val) F := by
  obtain ⟨x,high⟩ := large_fiber (Nat.pow_pos (by decide : 0 < 32)) tail large
  let restrict (w : Draw V n) := E w ∧ w.1 = x
  obtain ⟨flip,law,change⟩ := flips port x coins
  let u (w : Draw V n) := mask port w.1 w.2
  have dep : ∀ _i : J, ∀ k, ∃ v, ∀ w z, restrict w → restrict z → u w v = u z v → X w k = X z k := by
    rintro i (a|v)
    · exact ⟨left i, fun w z hw hz _ => by simp [X,hw.2,hz.2]⟩
    · refine ⟨v,?_⟩
      intro w z hw hz eq
      simp [u,mask,hw.2,hz.2] at eq
      exact eq
  obtain ⟨l,F,uniq,stay,count,sub,tests⟩ := dense_products (T := T port left right) (X := X)
    (d := d) u flip law change left right apart distinct (fun _ _ _ => rfl) dep
    incident degree covers js nd high
  exact ⟨l,F,uniq,stay,count,fun w hw => (sub w hw).1,
    fun w z hw hz => (sub w hw).2.trans (sub z hz).2.symm,tests⟩

omit [Listed V] [Listed J] in
/-- A lower bound on computing the declared vector at the specified success rate. -/
theorem hard (coins : Uniform rs)
    (tail : den * 31^(d+1) ≤ num * 32^(d+1)) :
    SizeLowerBound (pairs xs rs) X (T port left right)
      (2*(js.length - 5*d*maxDegree)) num den := by
  apply hardness_of_subsets
  intro E large
  obtain ⟨l,F,uniq,_,count,sub,_,tests⟩ :=
    probes port left right apart distinct incident degree covers js nd coins tail large
  exact ⟨l,F,uniq,by omega,sub,tests.toTests⟩

variable {C : CircuitDescription BitOp}

omit [Listed J] in
/-- Transfer to any q designated wires of the actual circuit, including
    private outputs. Only the fixed collection js must match on E. -/
theorem transfer {E : Draw V n → Prop} {feed : C.Gate → Ports V n}
    (coins : Uniform rs) (data : 0 < xs.length)
    (tail : den * 31^(d+1) ≤ num * 32^(d+1))
    (agree : Matches E (trace C feed X) (T port left right) (fun _ => True) (fun j => j ∈ js))
    (large : num * (pairs xs rs).length < den * hits (pairs xs rs) E)
    (room : C.computedGates.length ≤ 2*(js.length-5*d*maxDegree)+s)
    (hc : 1 ≤ b.cLoc) (hk : 2 ≤ b.kLoc)
    (work : width V+(4*s+q) ≤ b.cTot) (bits : 2*width V+2*(4*s+q) ≤ b.kTot)
    (read : Fin q → C.Gate) :
    DistributionalComm (pairs xs rs) Prod.fst xs raw b E
      (fun w => trace C feed X w ∘ read) := by
  obtain ⟨l,F,uniq,stay,count,sub,_,tests⟩ :=
    probes port left right apart distinct incident degree covers js nd coins tail large
  exact tests.subset_transfer (C := C) (feed := feed) (T := T port left right) (s := s)
    sub uniq (fun j hj => agree j (stay hj)) (by omega) (simple port left right data coins hc hk) hc hk work bits read

omit [Listed J] in
/-- A single ideal vector query before its uniformly random answer.
    All computations, including the private output, use a fixed circuit
    once that answer is fixed. -/
theorem security (coins : Uniform rs) (data : 0 < xs.length)
    (tail : den * 31^(d+1) ≤ num * 32^(d+1))
    (room : C.computedGates.length ≤ 2*(js.length-5*d*maxDegree)+s)
    (hc : 1 ≤ b.cLoc) (hk : 2 ≤ b.kLoc)
    (work : width V+(4*s+q) ≤ b.cTot) (bits : 2*width V+2*(4*s+q) ≤ b.kTot)
    {Q : Bits n → Bits q → Prop} (ban : Task.Hard xs (Comm raw · b) Q num den)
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
      (C := C) (feed := feed z) coins data tail
      (fun j _ => agree j trivial) large room hc hk work bits (output z))
  rwa [Nat.max_self,Nat.one_mul] at answer

end Verity.Transfer.EdgeProducts
