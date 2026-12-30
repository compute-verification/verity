module

public import security.Proofs.Examples.Program
public import security.Proofs.Accounting.Capacity

/-! The same branching program with two proposed accounts of its inputs.
The selector controls AND versus XOR. Both operations read [true,true]. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Verity.Example.Programs
open Program Accounting

inductive Device | sender | chip deriving DecidableEq
private def chip : Device → Prop := (· = .chip)
private abbrev actual (b : Bool) := (unroll (path b)).circuit
private def source (b : Bool) : (actual b).Gate := ⟨0,by cases b <;> decide⟩
private def placed (b : Bool) : Placement (actual b) Device where
  device g := if g.val = 0 then .sender else .chip
  tick g := if g.val = 0 then 0 else 1
  forward := by intro g h; revert g h; cases b <;> decide

/-- At tick zero optionally send the selector and retain it for tick one. -/
private def copies (send b : Bool) : Pebbling (placed b) where
  held t := if send && t == 1 then [(.chip,source b)] else []
  moves t := if send && t == 0 then [⟨.sender,.chip,source b⟩] else []

theorem legal (send b : Bool) : (copies send b).Legal := by
  constructor
  · simp [copies]
  · intro t d m
    cases send <;> cases t <;> simp [copies] at m
    subst d
    exact ⟨by change Device.sender ≠ Device.chip; decide,.inr ⟨rfl,rfl⟩⟩
  · intro t x g h
    cases send <;> cases t <;> simp [copies] at h
    obtain ⟨rfl,rfl⟩ := h
    exact .inr ⟨_,List.mem_singleton.mpr rfl,rfl,rfl⟩
  · intro h g use
    apply Or.inl
    apply Or.inr
    revert use g h
    cases b <;> decide

private def trace (b : Bool) : (actual b).Trace := (path b).history.value
private def emitted (b : Bool) (i : Fin 2) : List Bool :=
  if i = 0 then [] else [trace b ⟨2,by cases b <;> decide⟩]

/-- Empty storage, no transfers, identical local operands. Legal wiring
    alone permits distinct outputs through unreported control. -/
theorem missing_selector :
    (∀ b, (copies false b).Legal) ∧
    (∀ b t, (copies false b).stored chip t (trace b) = [] ∧
      (copies false b).incoming chip t = []) ∧
    operands false = operands true ∧ emitted false 1 ≠ emitted true 1 := by
  refine ⟨legal false,?_,rfl,by decide⟩
  intro b t
  simp [Pebbling.stored,Pebbling.resident,Pebbling.incoming,copies]

/-- Supplying the selector pays for the control decision. Both runs now
    obey one rule. At tick zero retain the bit, at tick one emit it. -/
theorem with_selector (u v : Bool)
    (same : ∀ i : Fin 2,
      ((copies true u).incoming chip i.val).map (trace u) =
      ((copies true v).incoming chip i.val).map (trace v)) :
    emitted u = emitted v := by
  have step (b : Bool) (_ : True) (i : Fin 2) :
      ((copies true b).stored chip (0+i.val+1) (trace b),emitted b i) =
      (((copies true b).incoming chip (0+i.val)).map (trace b),
       (copies true b).stored chip (0+i.val) (trace b)) := by
    match i with
    | ⟨0,_⟩ | ⟨1,_⟩ =>
      cases b <;>
        simp [Pebbling.stored,Pebbling.resident,Pebbling.incoming,chip,copies,emitted] <;> rfl
  have h := by_tick (p := placed) chip 0 (copies true) trace (fun _ _ => ()) emitted
    (fun _ held arrived _ => (arrived,held)) (E := fun _ => True) step
    (u := u) (v := v) trivial trivial (k := 2) (by decide) rfl
    (fun i _ => by simpa using same i) (fun _ _ => rfl)
  exact funext fun i => h.2 i i.isLt

private def rate (x y : Device) := if x = .sender ∧ y = .chip then 1 else 0

private theorem fits (send b : Bool) : (copies send b).Fits (fun _ => 1) rate := by
  constructor
  · intro t x
    cases x <;> simp only [copies] <;> split <;> simp
  · intro t x y
    simp only [copies,Pebbling.link]
    split
    · cases x <;> cases y <;> simp [rate]
    · simp

private theorem mediated : Mediated chip rate .sender .chip := by
  refine ⟨by change Device.sender ≠ Device.chip; decide,rfl,?_⟩
  intro x y
  cases x <;> cases y <;> simp [chip]

private def optional (w : Option Bool) := copies w.isSome (w.getD false)

private noncomputable def kept (w : Option Bool) :=
  (optional w).stored chip 1 (trace (w.getD false))

private theorem contents (w : Option Bool) : kept w = w.toList := by
  match w with
  | none | some false | some true =>
    simp [kept,optional,Pebbling.stored,Pebbling.resident,copies,chip] <;> rfl

/-- One common receiver, no other inputs, one link of capacity one.
    Three possible states really are attainable after one tick. -/
theorem silence :
    (∀ w, (optional w).Legal) ∧ possibilities (fun _ => True) kept 3 ∧
      ¬ possibilities (fun _ => True) kept 2 := by
  refine ⟨fun _ => legal _ _,?_,?_⟩
  · have traffic := arrivals_bound (p := fun w : Option Bool => placed (w.getD false))
      (E := fun _ => True) 0 1 optional (fun w => trace (w.getD false))
      (fun _ _ => fits _ _) mediated
    have h := observations (p := fun w : Option Bool => placed (w.getD false))
      chip 0 optional (fun w => trace (w.getD false)) (fun _ _ => ()) (fun _ _ => ())
      (fun _ _ packet _ => (packet,())) (n := 1) (K := 1) (E := fun _ => True)
      (by
        intro w _ i
        match i with
        | ⟨0,_⟩ =>
          cases w <;> simp [Pebbling.stored,Pebbling.arrived,Pebbling.incoming,
            Pebbling.resident,optional,copies,chip])
      ⟨[([],fun _ => ())],Nat.le_refl _,by
        intro w _
        cases w <;> simp [Pebbling.stored,Pebbling.resident,optional,copies]⟩ traffic
    exact h.map Prod.snd (fun _ _ => rfl)
  · intro cap
    have h := cap.count [none,some false,some true] (by decide) (by
      intro u v _ _ eq
      rw [contents,contents] at eq
      cases u <;> cases v <;> simp_all)
    simp [hits] at h

/-- Each fixed branch emits a constant. Taking the maximum of those
    two counts would miss the selector. Both outputs are attainable. -/
theorem branches :
    possibilities (fun _ => True) emitted 2 ∧ ¬ possibilities (fun _ => True) emitted 1 := by
  have each (i : Bool) : possibilities (fun w => True ∧ w = i) emitted 1 :=
    ⟨[emitted i],Nat.le_refl _,fun w h => List.mem_singleton.mpr (congrArg emitted h.2)⟩
  have labels : possibilities (fun _ => True) (fun i : Bool => i) 2 :=
    ⟨[false,true],by decide,fun w _ => by cases w <;> simp⟩
  refine ⟨labels.by_choice (M := 1) (fun i _ => each i),?_⟩
  intro h
  have count := h.count [false,true] (by decide) (by
    intro u v _ _ eq
    have last := congrFun eq 1
    revert last
    cases u <;> cases v <;> decide)
  simp [hits] at count

end Verity.Example.Programs
