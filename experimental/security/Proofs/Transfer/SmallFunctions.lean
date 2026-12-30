module

public import security.Proofs.Transfer.Varying
public import security.Proofs.Transfer.Sources
public import security.Proofs.Transfer.DenseProducts
public import security.Proofs.Transfer.Robust
public import security.Proofs.Transfer.FixedGates

/-! A general transfer for many small Boolean functions. Each must
    use at least two operands, and outputs must differ even up to
    negation. Small sets of operands must have enough randomness.
    The incorrect positions can change on every draw. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program Classical
variable {W V I J : Type} {C : CircuitDescription BitOp}
    {feed : C.Gate → I} {X : W → I → Bool} {ws : List W}
    {u : W → V → Bool} {k d maxDegree rate e factor : Nat}

/-- Two counts on the same set of functions. They must use this
    many distinct computed output wires, and at least this many
    gates with two varying parents. Those sets can differ. -/
private theorem both [Nonempty I] (ids : List J) (nd : ids.Nodup) (pin : J → C.Gate)
    (fresh : ∀ i ∈ ids, ∀ p (f : Bool → Bool),
      ¬∀ z, trace C feed X z (pin i) = f (X z p))
    (distinct : ∀ i ∈ ids, ∀ j ∈ ids, ∀ b : Bool,
      (∀ z, trace C feed X z (pin i) = (trace C feed X z (pin j) ^^ b)) → i = j) :
    ids.length ≤ min (varying C feed X).length (used C pin).length := by
  refine Nat.le_min.mpr ⟨varying.count ids nd pin fresh distinct,?_⟩
  exact count_sources (E := fun _ => True) (F := fun _ => True)
    (C := C) (feed := feed) (X := X) (T := fun w => trace C feed X w ∘ pin)
    (fun _ _ => rfl) (fun _ => id) ids nd
    (fun i hi j hj eq => distinct _ hi _ hj false (fun z => by simpa using eq z trivial))
    (fun i hi p eq => fresh i hi p id (fun z => eq z trivial))

/-- A structural lower bound that also excludes any direct use of
    fixed inputs at the counted gates. Each raw input is a function
    of at most one operand. This includes arbitrary constants. -/
theorem varying.small_functions [Nonempty I] (T : (V → Bool) → J → Bool)
    (ids : List J) (nd : ids.Nodup)
    (args : J → List V) (size : ∀ i, (args i).length ≤ k) (pos : 1 ≤ k)
    (uses : ∀ i, ∃ v, v ∈ args i)
    (locality : ∀ i a b, (∀ v ∈ args i, a v = b v) → T a i = T b i)
    (fresh : ∀ i v, ∃ a b, a v = b v ∧ T a i ≠ T b i)
    (different : ∀ i j, i ≠ j → ∀ pol : Bool, ∃ a, T a i ≠ (T a j ^^ pol))
    (incident : V → List J) (degree : ∀ v, (incident v).length ≤ maxDegree)
    (covers : ∀ i v, v ∈ args i → i ∈ incident v)
    (raw : ∀ p, ∃ v, ∀ w z, u w v = u z v → X w p = X z p)
    (bound : PatternBound ws u (2*k*(d+1)) factor)
    (pin : J → C.Gate)
    (large : ((2^(2*k)-1)*rate)^(d+1)*(factor*ws.length) <
      (2^(2*k)*(rate-1))^(d+1)*hits ws (fun w =>
        ids.countP (fun i => decide (trace C feed X w (pin i) ≠ T (u w) i)) ≤ e)) :
    ids.length ≤ min (varying C feed X).length (used C pin).length + 2*k*d*maxDegree + 2*rate*e := by
  let wrong w i := decide (trace C feed X w (pin i) ≠ T (u w) i)
  let E w := ids.countP (wrong w) ≤ e
  obtain ⟨bad,keep,F,len,distinct,_,kept,_,fixed,rich⟩ :=
    clean_patterns (d := d) (k := 2*k) (j := 2) (E := E) (rate := rate)
      bound ids nd wrong (e := e) (fun _ h => h) (by decide) large
  obtain ⟨l,uniq,stay,count,live⟩ := Parents.remove_incident keep distinct bad incident degree
  have free i (hi : i ∈ l) v (hv : v ∈ args i) : v ∉ bad :=
    fun mem => live i hi v mem (covers i v hv)
  have eval (w) (i) (ok : wrong w i ≠ true) (a)
      (agree : ∀ v ∈ args i, u w v = a v) : trace C feed X w (pin i) = T a i := by
    have yes : trace C feed X w (pin i) = T (u w) i := by simpa [wrong] using ok
    exact yes.trans (locality i _ _ agree)
  suffices n : l.length ≤ min (varying C feed X).length (used C pin).length by
    have := Nat.mul_le_mul_right maxDegree len
    omega
  apply both _ uniq pin
  · intro i hi p f eq
    obtain ⟨v,one⟩ := raw p
    have exists' : ∃ t, t ∉ bad ∧ ∀ w z, F w → F z → u w t = u z t → X w p = X z p := by
      by_cases b : v ∈ bad
      · obtain ⟨t,ht⟩ := uses i
        exact ⟨t,free _ hi t ht,fun w z h j _ => one _ _ (fixed v b w z h j)⟩
      exact ⟨v,b,fun w z _ _ => one w z⟩
    obtain ⟨t,good,same⟩ := exists'
    have obtainValue (a : V → Bool) :
        ∃ w, F w ∧ u w t = a t ∧ trace C feed X w (pin i) = T a i := by
      obtain ⟨w,h,values,ok⟩ := rich (t :: args i)
        (by have := size i; rw [List.length_cons]; omega)
        (by simp [good]; exact free i hi) [i,i] rfl (by simp [stay hi]) a
      exact ⟨w,h,values _ (by simp),eval w i (ok _ (by simp)) a
        (fun v hv => values v (List.mem_cons_of_mem _ hv))⟩
    obtain ⟨a,b,bit,ne⟩ := fresh i t
    obtain ⟨w,hw,left,first⟩ := obtainValue a
    obtain ⟨z,hz,right,second⟩ := obtainValue b
    apply ne
    rw [← first,← second,eq,eq,same w z hw hz (left.trans (bit.trans right.symm))]
  intro i hi j hj pol eq
  apply byContradiction
  intro no
  obtain ⟨a,ne⟩ := different i j no pol
  obtain ⟨w,_,values,ok⟩ := rich (args i ++ args j)
    (by rw [List.length_append,Nat.two_mul]; exact Nat.add_le_add (size i) (size j))
    (fun v h => (List.mem_append.mp h).elim (free i hi v) (free j hj v))
    [i,j] rfl (by simp [stay hi,stay hj]) a
  apply ne
  rw [← eval w i (ok _ (by simp)) a (fun v hv => values v (List.mem_append_left _ hv)),
    ← eval w j (ok _ (by simp)) a (fun v hv => values v (List.mem_append_right _ hv)),eq]

/-- A test on one task input gives a bound on the task input wires
    feeding actual gates on *every* input. Feed this list directly
    to FixedGates.whole to obtain a one-block comparison. -/
theorem FixedGates.support {A D : Type} {s : Nat}
    {src : C.Gate → (D ⊕ Bool) ⊕ I} {data : A → D → Bool} {coins : W → I → Bool}
    (x : A) (room : C.computedGates.length ≤
      (varying C src (fun w => FixedGates.inputs data coins (x,w))).length + s) :
    ∃ vs : List D, vs.length ≤ 2*s ∧
      ∀ i ∈ C.computedGates, ∀ p ∈ C.sources i, C.computed p = false →
        ∀ v, src p = .inl (.inl v) → v ∈ vs := by
  obtain ⟨gates,len,cover⟩ := varying.support room
  let task := fun p => match src p with
    | .inl (.inl i) => some i
    | _ => none
  refine ⟨gates.filterMap task,Nat.le_trans (List.length_filterMap_le _ _) len,?_⟩
  intro i hi p edge raw v port
  have mem := cover i hi p edge raw (by simp [port,FixedGates.inputs])
  exact List.mem_filterMap.mpr ⟨p,mem,by simp [task,port]⟩

end Verity.Transfer
