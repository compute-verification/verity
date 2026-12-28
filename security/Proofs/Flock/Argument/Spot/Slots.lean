import Proofs.Flock.Argument.Spot.Shape
import verity.protocols.proof.Normalize

/-!
# The slots Core's `normalize` reserves, fragment by fragment

Statements about Core's `normalize` alone: no run, no party, nothing about Flock or SPOT. `normalize` folds a source
interaction in the `Build` monad and reserves one slot for each reply and each challenge. `Reserves` says what one
fragment of that fold adds: its result, and for each slot it reserves, in order, the slot's coins and when it is
active (`view`). It composes along every constructor of the source (`reserves_apply`, `reserves_cond`, `reserves_loop`,
`reserves_plug`, `reserves_rewire`), through Core's `Move.enabled` and `Move.map` (`reserves_enabled`, `reserves_map`), and
`project` reads only the views (`project_view`).
-/

set_option autoImplicit false

namespace FlockArgument.Spot

open Verity Rounds Rounds.Normalize Rounds.Normalized

universe u w

section Fold

variable {Op : Nat → Type u} {W : Nat → Type → Type} {A B C V : Type} {m : Type → Type w} [Monad m] [LawfulMonad m]
  (perform : ∀ {n}, Op n → (Fin n → V) → m V)
  (compute : ∀ {n k}, W n k → (Fin n → V) → m (Thunk (k → V)))
  (choose : ∀ {k : Nat}, (Unit → List (Σ n, Op n)) →
    V → (Unit → m (Fin k → V)) → (Unit → m (Fin k → V)) → m (Fin k → V))

omit [LawfulMonad m] in
/-- Core's `Dataflow.foldM_rewire`, for a monad in any universe. -/
theorem foldM_rewire (g : Dataflow Op W A C) (f : A → B) (x : B → V) :
    (g.rewire f).foldM perform compute choose x = g.foldM perform compute choose (x ∘ f) := by
  induction g generalizing B with
  | ret refs => rfl
  | apply op args rest ih | letMany op args rest ih =>
    simp only [Dataflow.rewire, Dataflow.foldM, ih]
    congr 1
    funext r
    congr 1
    funext i
    cases i <;> rfl
  | cond b t e rest it ie ih =>
    simp only [Dataflow.rewire, Dataflow.foldM, operations_rewire, it, ie, ih]
    congr 1
    funext r
    congr 1
    funext i
    cases i <;> rfl
  | loop _ _ _ _ ih =>
    simp only [Dataflow.rewire, Dataflow.foldM, ih]
    congr 1
    funext r
    congr 1
    funext i
    cases i <;> rfl

/-- Core's `Dataflow.foldM_plug`, for a monad in any universe. -/
theorem foldM_plug (g : Dataflow Op W A B) (k : Dataflow Op W (A ⊕ B) C) (x : A → V) :
    (g.plug k).foldM perform compute choose x =
      (g.foldM perform compute choose x >>= fun y => k.foldM perform compute choose (Sum.elim x y)) := by
  induction g with
  | ret refs =>
    simp only [Dataflow.plug, foldM_rewire, Dataflow.foldM, pure_bind]
    congr 1
    funext i
    cases i <;> rfl
  | apply op args rest ih | letMany op args rest ih =>
    simp only [Dataflow.plug, Dataflow.foldM, ih, foldM_rewire, bind_assoc]
    congr 1
    funext r
    congr 1
    funext y
    congr 1
    funext i
    cases i <;> rfl
  | cond b t e rest _ _ ih =>
    simp only [Dataflow.plug, Dataflow.foldM, ih, foldM_rewire, bind_assoc]
    congr 1
    funext r
    congr 1
    funext y
    congr 1
    funext i
    cases i <;> rfl
  | loop _ _ _ _ ih =>
    simp only [Dataflow.plug, Dataflow.foldM, ih, foldM_rewire, bind_assoc]
    congr 1
    funext r
    congr 1
    funext y
    congr 1
    funext i
    cases i <;> rfl

end Fold

variable {I : Inputs} {p v : Party}

/-- `Build` is a state monad over the layout that also reads when the fragment is active. -/
instance buildLawful : LawfulMonad (Build I p v) :=
  LawfulMonad.mk' _ (id_map := fun _ => rfl) (pure_bind := fun _ _ => rfl) (bind_assoc := fun _ _ _ => rfl)

/-- What `project` reads of a slot: its coins and when it is active. -/
abbrev View (I : Inputs) (v : Party) := Option (I v Message × Nat) × (List Message → Bool)

def view (s : Slot I p v) : View I v := (s.coins, s.active)

/-- **What one fragment of the fold adds**, from any layout whose next position is `k`, while `active` holds: its
result `out`, and the slots it reserves, whose views are `ev` in order. -/
def Reserves {α : Type} (f : Build I p v α) (active : List Message → Bool) (k : Nat) (out : α)
    (ev : List (View I v)) : Prop :=
  ∀ a : Layout I p v, a.next = k →
    (f active a).1 = out ∧ (f active a).2.slots.map view = ev.reverse ++ a.slots.map view ∧
      (f active a).2.next = k + ev.length

section Reserves

variable {α β : Type} {active : List Message → Bool} {k : Nat}

theorem Reserves.pure (x : α) : Reserves (Pure.pure x : Build I p v α) active k x [] :=
  fun a h => ⟨rfl, by simp [Pure.pure], by simpa [Pure.pure] using h⟩

theorem Reserves.bind {f : Build I p v α} {g : α → Build I p v β} {o₁ : α} {o₂ : β} {e₁ e₂ : List (View I v)}
    (hf : Reserves f active k o₁ e₁) (hg : Reserves (g o₁) active (k + e₁.length) o₂ e₂) :
    Reserves (f >>= g) active k o₂ (e₁ ++ e₂) := by
  intro a h
  obtain ⟨h1, h2, h3⟩ := hf a h
  have step : (f >>= g) active a = g (f active a).1 active (f active a).2 := rfl
  rw [step, h1]
  obtain ⟨g1, g2, g3⟩ := hg (f active a).2 h3
  exact ⟨g1, by rw [g2, h2]; simp, by rw [g3]; simp; omega⟩

theorem Reserves.of_eq {f : Build I p v α} {o : α} {e e' : List (View I v)} (h : Reserves f active k o e)
    (eq : e = e') : Reserves f active k o e' := eq ▸ h

theorem Reserves.map {f : Build I p v α} {o : α} {e : List (View I v)} (hf : Reserves f active k o e) (g : α → β) :
    Reserves (f >>= fun y => Pure.pure (g y)) active k (g o) e := by
  have := Reserves.bind (g := fun y => Pure.pure (g y)) hf
    (Reserves.pure (I := I) (p := p) (v := v) (active := active) (k := k + e.length) (g o))
  rwa [List.append_nil] at this

variable {n : Nat} (input : Option (List Message))

theorem reserves_challenge (slot : I v Message × Nat) (args : Fin n → Wire) :
    Reserves (perform (p := p) input (.challenge slot) args) active k (fun xs => xs[k]?.getD [])
      [(some slot, active)] := by
  intro a h
  subst h
  exact ⟨rfl, rfl, rfl⟩

theorem reserves_reply {γ : Type} (width : Nat) (req : I p γ) (f : γ → (Fin n → Message) → Option Message)
    (args : Fin n → Wire) :
    Reserves (perform (v := v) input (.reply width req f) args) active k (fun xs => xs[k]?.getD [])
      [(none, active)] := by
  intro a h
  subst h
  exact ⟨rfl, rfl, rfl⟩

theorem reserves_compute (f : (Fin n → Message) → Message) (args : Fin n → Wire) :
    Reserves (perform (I := I) (p := p) (v := v) input (.compute f) args) active k
      ((share k input (single f) args).get ()) [] := by
  intro a h
  subst h
  exact ⟨rfl, rfl, rfl⟩

theorem reserves_share {K : Type} (f : WireFn n K) (args : Fin n → Wire) :
    Reserves (compute (I := I) (p := p) (v := v) input f args) active k (share k input f args) [] := by
  intro a h
  subst h
  exact ⟨rfl, rfl, rfl⟩

theorem reserves_choose (b : Wire) {yes no : Unit → Build I p v (Fin n → Wire)} {t f : Fin n → Wire}
    {e₁ e₂ : List (View I v)}
    (hy : Reserves (yes ()) (fun xs => active xs && b xs == [true]) k t e₁)
    (hn : Reserves (no ()) (fun xs => active xs && b xs == [false]) (k + e₁.length) f e₂) :
    Reserves (choose b yes no) active k (fun i xs => if b xs == [true] then t i xs else f i xs) (e₁ ++ e₂) := by
  intro a h
  obtain ⟨y1, y2, y3⟩ := hy {a with valid := fun xs => a.valid xs && (!active xs || (b xs).length == 1)} h
  obtain ⟨n1, n2, n3⟩ := hn _ y3
  refine ⟨?_, ?_, ?_⟩
  · show (fun i xs => if b xs == [true] then _ else _) = _
    rw [← y1, ← n1]
  · show List.map view (no () _ _).2.slots = _
    rw [n2, y2]; simp
  · show (no () _ _).2.next = _
    rw [n3]; simp; omega

/-- **A loop's slots are its copies' in order**, where each copy's views depend neither on the carry nor on the
position. -/
theorem reserves_iterate {S X Y : Type} : ∀ {n : Nat} (f : Fin n → (S ⊕ X → Wire) → Build I p v (S ⊕ Y → Wire))
    (x : Dataflow.Batch S n X → Wire) (E : Fin n → List (View I v)),
    (∀ (i : Fin n) (c : S → Wire) (k : Nat),
      ∃ out, Reserves (f i (Sum.elim c fun a => x (.inr (i, a)))) active k out (E i)) →
    ∀ k : Nat, ∃ out, Reserves (Dataflow.iterateM f x) active k out ((List.finRange n).flatMap E)
  | 0, f, x, E, _, k => ⟨_, Reserves.pure _⟩
  | n + 1, f, x, E, h, k => by
    obtain ⟨o₁, h₁⟩ := h 0 (fun s => x (.inl s)) k
    obtain ⟨o₂, h₂⟩ := reserves_iterate (fun i => f i.succ)
      (Sum.elim (fun s => o₁ (.inl s)) fun (i, a) => x (.inr (i.succ, a))) (fun i => E i.succ)
      (fun i c k => h i.succ c k) (k + (E 0).length)
    rw [List.finRange_succ, List.flatMap_cons, List.flatMap_map]
    exact ⟨_, Reserves.bind h₁ (Reserves.map h₂ _)⟩

end Reserves

/-! ## Along the constructors of a source interaction -/

section Source

variable {X Y Z : Type} {active : List Message → Bool} {k : Nat} (input : Option (List Message))

/-- The fold of `normalize` on a fragment of the source. -/
abbrev fold (g : Interaction I p v X Y) (x : X → Wire) : Build I p v (Y → Wire) :=
  g.foldM (m := Build I p v) (perform input) (compute input) (fun _ => choose) x

theorem reserves_ret (refs : Y → X) (x : X → Wire) :
    Reserves (fold (I := I) (p := p) (v := v) input (.ret refs) x) active k (x ∘ refs) [] :=
  Reserves.pure _

theorem reserves_apply {n : Nat} {op : Move I p v n} {args : Fin n → X} {rest : Interaction I p v (X ⊕ Unit) Y}
    {x : X → Wire} {o : Wire} {out : Y → Wire} {e₁ e₂ : List (View I v)}
    (first : Reserves (perform input op (x ∘ args)) active k o e₁)
    (then_ : Reserves (fold input rest (Sum.elim x fun _ => o)) active (k + e₁.length) out e₂) :
    Reserves (fold input (.apply op args rest) x) active k out (e₁ ++ e₂) :=
  Reserves.bind first then_

theorem reserves_letMany {n : Nat} {K : Type} (f : WireFn n K) (args : Fin n → X)
    {rest : Interaction I p v (X ⊕ K) Y} {x : X → Wire} {out : Y → Wire} {e : List (View I v)}
    (then_ : Reserves (fold input rest (Sum.elim x (share k input f (x ∘ args)).get)) active k out e) :
    Reserves (fold input (.letMany f args rest) x) active k out e :=
  Reserves.bind (reserves_share input f (x ∘ args)) then_

theorem reserves_cond {n : Nat} {b : X} {yes no : Interaction I p v X (Fin n)}
    {rest : Interaction I p v (X ⊕ Fin n) Y} {x : X → Wire} {t f : Fin n → Wire} {out : Y → Wire}
    {e₁ e₂ e₃ : List (View I v)}
    (hy : Reserves (fold input yes x) (fun xs => active xs && x b xs == [true]) k t e₁)
    (hn : Reserves (fold input no x) (fun xs => active xs && x b xs == [false]) (k + e₁.length) f e₂)
    (then_ : Reserves (fold input rest (Sum.elim x fun i xs => if x b xs == [true] then t i xs else f i xs)) active
      (k + (e₁ ++ e₂).length) out e₃) :
    Reserves (fold input (.cond b yes no rest) x) active k out (e₁ ++ e₂ ++ e₃) :=
  Reserves.bind (reserves_choose (x b) hy hn) then_

theorem reserves_loop {S A B : Type} {n : Nat} {body : Fin n → Interaction I p v (S ⊕ A) (S ⊕ B)}
    {args : Dataflow.Batch S n A → X} {rest : Interaction I p v (X ⊕ Dataflow.Batch S n B) Y} {x : X → Wire}
    (E : Fin n → List (View I v)) {e : List (View I v)}
    (each : ∀ (i : Fin n) (c : S → Wire) (k : Nat),
      ∃ out, Reserves (fold input (body i) (Sum.elim c fun a => x (args (.inr (i, a))))) active k out (E i))
    (then_ : ∀ (value : Dataflow.Batch S n B → Wire) (k : Nat),
      ∃ out, Reserves (fold input rest (Sum.elim x value)) active k out e) (k : Nat) :
    ∃ out, Reserves (fold input (.loop body args rest) x) active k out ((List.finRange n).flatMap E ++ e) := by
  obtain ⟨o₁, h₁⟩ := reserves_iterate (fun i => fold input (body i)) (x ∘ args) E each k
  obtain ⟨o₂, h₂⟩ := then_ o₁ (k + ((List.finRange n).flatMap E).length)
  exact ⟨o₂, Reserves.bind h₁ h₂⟩

theorem reserves_rewire {g : Interaction I p v X Y} {f : X → Z} {x : Z → Wire} {out : Y → Wire} {e : List (View I v)}
    (h : Reserves (fold input g (x ∘ f)) active k out e) : Reserves (fold input (g.rewire f) x) active k out e := by
  unfold fold at h ⊢
  rwa [foldM_rewire]

theorem reserves_plug {g : Interaction I p v X Y} {q : Interaction I p v (X ⊕ Y) Z} {x : X → Wire} {o : Y → Wire}
    {out : Z → Wire} {e₁ e₂ : List (View I v)}
    (first : Reserves (fold input g x) active k o e₁)
    (then_ : Reserves (fold input q (Sum.elim x o)) active (k + e₁.length) out e₂) :
    Reserves (fold input (g.plug q) x) active k out (e₁ ++ e₂) := by
  unfold fold at first then_ ⊢
  rw [foldM_plug]
  exact Reserves.bind first then_

/-- **The slots of Core's `Move.enabled`**: each copy's, active while the fragment is, the loop's validity bit is
one and the copy's enable bit is one. Each copy's views `E i` depend on when it is active alone. -/
theorem reserves_enabled {s capacity : Nat} {J : Type} (use : Option (Fin capacity) → X) (initial : Fin s → X)
    (items : Fin capacity → J → X) (body : Fin capacity → Interaction I p v (Fin s ⊕ J) (Fin (s + 1)))
    (idle : Message) (E : Fin capacity → (List Message → Bool) → List (View I v))
    (each : ∀ (i : Fin capacity) (y : Fin s ⊕ J → Wire) (act : List Message → Bool) (k : Nat),
      ∃ out, Reserves (fold input (body i) y) act k out (E i act))
    (x : X → Wire) (active : List Message → Bool) (k : Nat) :
    ∃ out, Reserves (fold input (Move.enabled capacity use initial items body idle) x) active k out
      ((List.finRange capacity).flatMap fun i => E i fun xs =>
        (active xs && x (use none) xs == [true]) && x (use (some i)) xs == [true]) := by
  have copy : ∀ (i : Fin capacity) (c : Fin s → Wire) (k : Nat), ∃ out,
      Reserves (fold input
          (Dataflow.cond (.inr (.inl ())) ((body i).rewire (Sum.map id Sum.inr))
            (.apply (n := 0) (.compute fun _ => idle) Fin.elim0 <|
              .ret (Fin.addCases (fun i => .inl (.inl i)) (fun _ => .inr ())))
            (.ret (O := Fin s ⊕ Unit) fun y => .inr (Sum.elim Fin.castSucc (fun _ => Fin.last s) y)))
          (Sum.elim c fun a : Unit ⊕ J => Sum.elim (fun _ => x (use (some i))) (fun j => x (items i j)) a))
        (fun xs => active xs && x (use none) xs == [true]) k out
        (E i fun xs => (active xs && x (use none) xs == [true]) && x (use (some i)) xs == [true]) := by
    intro i c k
    obtain ⟨o, h⟩ := each i
      ((Sum.elim c fun a : Unit ⊕ J => Sum.elim (fun _ => x (use (some i))) (fun j => x (items i j)) a) ∘
        Sum.map id Sum.inr)
      (fun xs => (active xs && x (use none) xs == [true]) && x (use (some i)) xs == [true]) k
    exact ⟨_, Reserves.of_eq (reserves_cond input (reserves_rewire input h)
      (reserves_apply input (reserves_compute input _ _) (reserves_ret input _ _)) (reserves_ret input _ _))
      (by simp)⟩
  obtain ⟨o, h⟩ := reserves_loop (I := I) (p := p) (v := v) (X := Fin s ⊕ (Fin capacity × (Unit ⊕ J))) input
    (active := fun xs => active xs && x (use none) xs == [true])
    (body := fun i : Fin capacity =>
      Dataflow.cond (.inr (.inl ())) ((body i).rewire (Sum.map id Sum.inr))
        (.apply (n := 0) (.compute fun _ => idle) Fin.elim0 <|
          .ret (Fin.addCases (fun i => .inl (.inl i)) (fun _ => .inr ())))
        (.ret (O := Fin s ⊕ Unit) fun y => .inr (Sum.elim Fin.castSucc (fun _ => Fin.last s) y)))
    (args := id) (rest := .ret Sum.inr)
    (x := x ∘ Sum.elim initial
      (fun ((i, j) : Fin capacity × (Unit ⊕ J)) => Sum.elim (fun _ => use (some i)) (items i) j))
    (fun i => E i fun xs => (active xs && x (use none) xs == [true]) && x (use (some i)) xs == [true]) (e := [])
    (fun i c k => by
      obtain ⟨o, h⟩ := copy i c k
      refine ⟨o, ?_⟩
      have same : (Sum.elim c fun a : Unit ⊕ J =>
          (x ∘ Sum.elim initial (fun ((i, j) : Fin capacity × (Unit ⊕ J)) =>
            Sum.elim (fun _ => use (some i)) (items i) j)) (id (.inr (i, a)))) =
          Sum.elim c fun a : Unit ⊕ J => Sum.elim (fun _ => x (use (some i))) (fun j => x (items i j)) a := by
        funext z
        rcases z with z | z | z <;> rfl
      rw [same]
      exact h)
    (fun value k => ⟨_, reserves_ret input _ _⟩) k
  rw [List.append_nil] at h
  exact ⟨_, Reserves.of_eq (reserves_cond input (b := use none) (x := x)
    (reserves_plug input (reserves_rewire input h) (reserves_ret input _ _))
    (reserves_ret input (fun _ => use none) x) (reserves_ret input Sum.inr _)) (by simp)⟩

/-- **The slots of Core's `Move.map`**: each copy's, active while the fragment is, the prepared list fits the
capacity and the copy's index is below the list's length. The list is prepared from the source wires as they stand
at the fragment's first position `k`. -/
theorem reserves_map {n capacity : Nat} (source : Fin n → X) (prepare : (Fin n → Message) → Option (List Message))
    (body : Fin capacity → Interaction I p v (Fin 1) (Fin 1)) (idle : Message)
    (E : Fin capacity → (List Message → Bool) → List (View I v))
    (each : ∀ (i : Fin capacity) (y : Fin 1 → Wire) (act : List Message → Bool) (k : Nat),
      ∃ out, Reserves (fold input (body i) y) act k out (E i act))
    (x : X → Wire) (active : List Message → Bool) (k : Nat) :
    ∃ out, Reserves (fold input (Move.map capacity source prepare body idle) x) active k out
      ((List.finRange capacity).flatMap fun i => E i fun xs =>
        (active xs &&
          Move.controls capacity ((prepare fun j => x (source j) (xs.take k)).map List.length) none == [true]) &&
          Move.controls capacity ((prepare fun j => x (source j) (xs.take k)).map List.length) (some i) ==
            [true]) := by
  obtain ⟨o, h⟩ := reserves_enabled input (s := 0) (Sum.inr ∘ Sum.inl) Fin.elim0
    (fun (i : Fin capacity) (_ : Fin 1) => (Sum.inr (Sum.inr i) : X ⊕ (Option (Fin capacity) ⊕ Fin capacity)))
    (fun i => (body i).rewire Sum.inr) idle E
    (fun i y act k => by
      obtain ⟨o, h⟩ := each i (y ∘ Sum.inr) act k
      exact ⟨o, reserves_rewire input h⟩)
    (Sum.elim x (share k input (fun x => Move.inputs capacity (prepare x)) (x ∘ source)).get) active k
  exact ⟨_, Reserves.of_eq (reserves_letMany input (fun x => Move.inputs capacity (prepare x)) source
    (reserves_plug input h (reserves_ret input _ _))) (by rw [List.append_nil]; rfl)⟩

end Source

/-! ## What `project` reads -/

/-- `Normalize.project` on the views. -/
def projectViews (start : Nat) (vs : List (View I v)) (xs : List Message) : Transcript I v :=
  (vs.zipIdx start).filterMap fun (s, i) => if s.2 (xs.take i) then xs[i]?.map (s.1, ·) else none

theorem project_view (xs : List Message) : ∀ (slots : List (Slot I p v)) (start : Nat),
    Normalize.project start slots xs = projectViews start (slots.map view) xs
  | [], _ => rfl
  | s :: slots, start => by
    have ih := project_view xs slots (start + 1)
    simp only [Normalize.project, projectViews, List.map_cons, List.zipIdx_cons, List.filterMap_cons] at ih ⊢
    rw [ih]
    rfl

theorem projectViews_append (xs : List Message) : ∀ (a b : List (View I v)) (start : Nat),
    projectViews start (a ++ b) xs = projectViews start a xs ++ projectViews (start + a.length) b xs
  | [], b, start => by simp [projectViews]
  | s :: a, b, start => by
    have ih := projectViews_append xs a b (start + 1)
    simp only [projectViews, List.cons_append, List.zipIdx_cons, List.filterMap_cons, List.length_cons] at ih ⊢
    rw [ih, show start + (a.length + 1) = start + 1 + a.length by omega]
    split <;> rfl

/-- Slots that are inactive from their first position on project nothing. -/
theorem projectViews_idle (xs : List Message) : ∀ (vs : List (View I v)) (start : Nat),
    (∀ s ∈ vs, ∀ i, start ≤ i → s.2 (xs.take i) = false) → projectViews start vs xs = []
  | [], _, _ => rfl
  | s :: vs, start, h => by
    have ih := projectViews_idle xs vs (start + 1) fun s' mem i le => h s' (by simp [mem]) i (by omega)
    simp only [projectViews, List.zipIdx_cons, List.filterMap_cons] at ih ⊢
    rw [h s (by simp) start (Nat.le_refl _)]
    exact ih

/-- The slots of the normalized source, as `project` reads them. -/
theorem slots_view {n : Nat} (g : Interaction I p v (Fin n) Unit) {out : Unit → Wire} {ev : List (View I v)}
    (h : Reserves (fold none g fun i xs => xs[i.val]?.getD []) (fun _ => true) n out ev) :
    (normalize g).slots.map view = ev := by
  obtain ⟨-, slots, -⟩ := h {next := n} rfl
  show List.map view (List.reverse _) = _
  rw [List.map_reverse, slots]
  simp

theorem project_of_views {n : Nat} (N : Normalized I p v n) {ev : List (View I v)} (views : N.slots.map view = ev)
    (xs : List Message) : N.project xs = projectViews n ev xs := by
  rw [← views]
  exact project_view xs N.slots n

theorem length_of_canonical {n : Nat} (N : Normalized I p v n) {ev : List (View I v)}
    (views : N.slots.map view = ev) {xs : List Message} (canonical : N.canonical xs = true) :
    xs.length = n + ev.length := by
  rw [← views, List.length_map]
  unfold Normalized.canonical Normalized.canonicalSlots at canonical
  exact eq_of_beq (Bool.and_eq_true_iff.mp canonical).1

end FlockArgument.Spot
