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

end Verity.Complexity.Prepared
