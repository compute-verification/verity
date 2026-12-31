module

public import security.Proofs.Complexity
public import security.Proofs.Finite

/-! A fixed circuit with extra bits chosen before one or more inputs arrive. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Complexity.Prepared

variable {Op : Nat → Type} {R H I J : Type}
  {eval : ∀ {k}, Op k → Bits k → Bool} {E : R → Prop}
  {prior : R → H} {X : R → I → Bool} {Y : R → J → Bool} {w b : Nat}

/-- The same function f' works for every history. Its value on unused
    inputs can be chosen freely, but its circuit must fit the budget. -/
theorem iff_function :
    Prepared eval E prior X Y w b ↔
      ∃ f' : (Fin b ⊕ I → Bool) → J → Bool,
        fits eval (fun _ => True) id f' w ∧
        ∀ h, ∃ z : Bits b, ∀ r, E r → prior r = h → f' (Sum.elim z (X r)) = Y r := by
  constructor
  · rintro ⟨save,C,cost,feed,read,ok⟩
    refine ⟨fun x => C.evaluate eval (x ∘ feed) ∘ read,
      ⟨C,cost,feed,read,fun _ _ => rfl⟩,fun h => ⟨save h,?_⟩⟩
    rintro r hr rfl
    exact ok r hr
  · rintro ⟨f',⟨C,cost,feed,read,ok⟩,existsZ⟩
    refine ⟨fun h => (existsZ h).choose,C,cost,feed,read,fun r hr => ?_⟩
    exact (ok _ trivial).trans ((existsZ (prior r)).choose_spec r hr rfl)

/-- With no auxiliary bits, timing disappears. -/
theorem no_bits : Prepared eval E prior X Y w 0 ↔ X ⟶[eval,E,w] Y := by
  constructor
  · rintro ⟨_,run⟩
    apply route eval E run (Sum.elim Fin.elim0 id)
    intro r _
    funext i
    cases i with
    | inl j => exact Fin.elim0 j
    | inr => rfl
  · intro run
    exact ⟨fun _ => Fin.elim0,route eval E run Sum.inr (fun _ _ => rfl)⟩

/-- Keep a fixed selection of outputs. The same string and circuit suffice. -/
theorem project {K : Type} (run : Prepared eval E prior X Y w b) (pick : K → J) :
    Prepared eval E prior X (fun r => Y r ∘ pick) w b := by
  obtain ⟨save,fit⟩ := run
  exact ⟨save,fit.readout pick (Nat.le_refl _) (fun _ _ => rfl)⟩

/-- A fixed history gives only literal bits on a challenge slice. -/
theorem fixed (run : Prepared eval E prior X Y w b) (h : H)
    (same : ∀ r, E r → prior r = h)
    (lit : Bool → I) (law : ∀ r v, X r (lit v) = v) :
    X ⟶[eval,E,w] Y := by
  obtain ⟨z,ok⟩ := run
  apply route eval E ok (Sum.elim (lit ∘ z h) id)
  intro r hr
  funext i
  cases i with
  | inl j => simp [joint,same r hr,law]
  | inr i => rfl

theorem relax {u k : Nat} (run : Prepared eval E prior X Y w b)
    (hw : w ≤ u) (hb : b ≤ k) : Prepared eval E prior X Y u k := by
  obtain ⟨save,C,cost,feed,read,ok⟩ := run
  let pad (x : H) (j : Fin k) := if h : j.val < b then save x ⟨j.val,h⟩ else false
  refine ⟨pad,route eval E (c := u) (X := joint (save ∘ prior) X)
    ⟨C,Nat.le_trans cost hw,feed,read,ok⟩ (Sum.map (Fin.castLE hb) id) ?_⟩
  intro r _
  funext i
  cases i with
  | inl j => simp [joint,pad,j.isLt]
  | inr j => rfl

/-- A change of variables must also preserve what is known when z is chosen. -/
theorem pullback {S K : Type} {F : S → Prop} {early : S → K}
    (run : Prepared eval E prior X Y w b) (map : S → R) (known : K → H)
    (domain : ∀ s, F s → E (map s))
    (timing : ∀ s, F s → prior (map s) = known (early s)) :
    Prepared eval F early (X ∘ map) (Y ∘ map) w b := by
  obtain ⟨save,C,cost,feed,read,ok⟩ := run
  refine ⟨save ∘ known,C,cost,feed,read,fun s hs => ?_⟩
  simpa only [joint,Function.comp_apply,timing s hs] using ok (map s) (domain s hs)

/-- A surjection on early inputs preserves the budgets if we transport
    both the public wires and the required outputs along it. -/
theorem reindex {K S : Type} (publicBits : H × S → I → Bool) (f : H × S → J → Bool)
    (enc : K → H) (dec : H → K) (onto : ∀ h, enc (dec h) = h) :
    Prepared eval (fun _ => True) Prod.fst
      (fun x : K × S => publicBits (enc x.1,x.2)) (fun x : K × S => f (enc x.1, x.2)) w b ↔
    Prepared eval (fun _ => True) Prod.fst publicBits f w b := by
  constructor
  · intro run
    have back := run.pullback (early := Prod.fst) (F := fun _ => True)
      (fun x : H × S => (dec x.1,x.2)) dec (fun _ _ => trivial) (fun _ _ => rfl)
    simpa only [Function.comp_def,onto] using back
  · intro run
    exact run.pullback (fun x : K × S => (enc x.1,x.2)) enc (fun _ _ => trivial) (fun _ _ => rfl)

theorem restrict {F : R → Prop} (run : Prepared eval E prior X Y w b)
    (sub : ∀ r, F r → E r) : Prepared eval F prior X Y w b :=
  run.pullback id id sub (fun _ _ => rfl)

theorem later {K : Type} {more : R → K} (run : Prepared eval E prior X Y w b)
    (forget : K → H) (law : ∀ r, E r → prior r = forget (more r)) :
    Prepared eval E more X Y w b :=
  run.pullback id forget (fun _ h => h) law

/-- If the entire run is known, the unrestricted recovery arrow suffices. -/
theorem unrestricted :
    Prepared eval E id X Y w b ↔ X ⟶[eval,E,w,b] Y := by
  constructor
  · rintro ⟨z,run⟩
    exact ⟨z,route eval E run Sum.swap (fun _ _ => funext fun i => by cases i <;> rfl)⟩
  · rintro ⟨z,run⟩
    exact ⟨z,route eval E run Sum.swap (fun _ _ => funext fun i => by cases i <;> rfl)⟩

/-- Once the whole run is known, one bit can replace each computed gate.
    The new string includes the original b bits. It need not be available early. -/
theorem to_wires (run : Prepared eval E prior X Y w b) :
    X ⟶[eval,E,0,w+b] Y := by
  obtain ⟨save,C,cost,feed,read,ok⟩ := run
  let A : CircuitDescription Op :=
    {size := C.size, gate := fun _ => .input, outputCount := 0, output := Fin.elim0}
  let tr (r : R) := C.evaluate eval (joint (save ∘ prior) X r ∘ feed)
  let msg (r : R) : Bits (C.computedGates.length+b) :=
    Fin.addCases (tr r ∘ C.computedGates.get) (save (prior r))
  let pin (i : C.Gate) : I ⊕ Fin (C.computedGates.length+b) :=
    if h : i ∈ C.computedGates then .inr ((List.get_of_mem h).choose.castAdd b)
    else (feed i).elim (Sum.inr ∘ Fin.natAdd C.computedGates.length) Sum.inl
  apply Complexity.relax eval E (k := C.computedGates.length+b) _ (Nat.le_refl _)
    (Nat.add_le_add_right cost b)
  refine ⟨msg,A,by simp [A,CircuitDescription.computedGates,CircuitDescription.computed],
    pin,read,fun r hr => ?_⟩
  suffices A.evaluate eval (joint X msg r ∘ pin) = tr r by rw [this]; exact ok r hr
  funext i
  rw [A.evaluate_input _ _ _ rfl,Function.comp_apply]
  by_cases h : i ∈ C.computedGates
  · simp [pin,h,joint,msg]
    exact congrArg (tr r) (List.get_of_mem h).choose_spec
  · have raw : C.computed i = false := Bool.eq_false_iff.mpr fun yes =>
      h (List.mem_filter.mpr ⟨List.mem_finRange _,yes⟩)
    unfold tr
    rw [C.evaluate_input _ _ _ raw,Function.comp_apply]
    cases e : feed i <;> simp [pin,h,e,joint,msg]

/-- A lower bound on work plus unrestricted bits is exactly a lower
    bound on the number of extra wires needed with no computation. -/
theorem total_iff {L : Nat} :
    (∀ c k, Prepared eval E id X Y c k → L ≤ c+k) ↔
      ∀ k, (X ⟶[eval,E,0,k] Y) → L ≤ k := by
  constructor
  · intro lower k run
    simpa using lower 0 k (unrestricted.mpr run)
  · exact fun lower _ _ run => lower _ run.to_wires

/-- At fixed public inputs, count whole response functions of the challenge.
    One challenge distinguishing two histories forces different saved strings. -/
theorem profiles {A S : Type} {valid : A → Prop}
    (run : Prepared eval E prior X Y w b) (sample : A → S → R)
    (history : A → H) (visible : S → I → Bool)
    (domain : ∀ a s, valid a → E (sample a s))
    (early : ∀ a s, valid a → prior (sample a s) = history a)
    (fixed : ∀ a s, valid a → X (sample a s) = visible s) :
    Accounting.possibilities valid (fun a s => Y (sample a s)) (2^b) := by
  obtain ⟨save,C,_,feed,read,ok⟩ := run
  apply (Accounting.bits valid (save ∘ history)).map
    (fun z s => C.evaluate eval (Sum.elim z (visible s) ∘ feed) ∘ read)
  intro a ha
  funext s
  simpa only [joint,Function.comp_apply,early a s ha,fixed a s ha] using
    (ok (sample a s) (domain a s ha)).symm

/-- A decoder working on E defines a candidate on every input. Conversely
    the agreement event of a total candidate is itself an allowed E. -/
theorem agreement_iff (ws : List R) (num den : Nat) :
    (∀ E : R → Prop, Prepared eval E prior X Y w b →
      hits ws E * den ≤ num * ws.length) ↔
    (∀ y : R → J → Bool, Prepared eval (fun _ => True) prior X y w b →
      hits ws (fun w => y w = Y w) * den ≤ num * ws.length) := by
  constructor
  · rintro bound y ⟨save,C,cost,feed,read,ok⟩
    exact bound _ ⟨save,C,cost,feed,read,fun w eq => (ok w trivial).trans eq⟩
  · rintro bound E ⟨save,C,cost,feed,read,ok⟩
    let y := fun w => C.evaluate eval (joint (save ∘ prior) X w ∘ feed) ∘ read
    exact Nat.le_trans (Nat.mul_le_mul_right _ (hits.mono ws ok))
      (bound y ⟨save,C,cost,feed,read,fun _ _ => rfl⟩)

end Verity.Complexity.Prepared
