module

public import security.Proofs.Protocols.Leakage

/-! Small separations between the hypotheses. Every example has two
    supported secrets and uses all tape outcomes. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Verity.Security.Leakage.Examples

private theorem only_outcome {α : Type} {x y : α} (h : [x].Perm [y]) : x = y :=
  List.mem_singleton.mp (h.subset (by simp))

private def allBits (_ : Bool) := True
private def bits := [false,true]

-- A fair first challenge conceals the marginal length but the auditor
-- knows which challenge it chose. Testing each script detects this.
private def stopAfter (b : Bool) : Dialogue Unit Bool Unit :=
  if b then .ask () (fun _ => .stop ()) else .stop ()

private def correlated : Inner Bool Unit Unit Bool Unit := fun x _ =>
  .ask () (fun c => stopAfter (x ^^ c))

private def lengths (x : Bool) :=
  bits.map fun c => (play (fixed (fun _ => c)) (correlated x ())).1.length

theorem marginal_insufficient :
    (lengths false).Perm (lengths true) ∧ ¬ RoundPrivate correlated [()] allBits := by
  refine ⟨List.Perm.swap _ _ [],?_⟩
  intro h
  have eq := h (fun _ => false) false trivial true trivial
  exact (by decide : ¬ [1].Perm [2]) eq

-- Even per-script lengths lose visible branch tags or endings.
private def tag : Inner Bool Unit Bool Unit Unit := fun x _ => .ask x fun _ => .stop ()
private def ending : Inner Bool Unit Unit Unit Bool := fun x _ => .stop x

theorem tag_leaks : RoundPrivate tag [()] allBits ∧ ¬ ScriptPrivate tag [()] allBits := by
  refine ⟨fun _ _ _ _ _ => .refl [1],?_⟩
  intro h
  have eq := only_outcome (h (fun _ => ()) false trivial true trivial)
  contradiction

theorem ending_leaks : RoundPrivate ending [()] allBits ∧ ¬ ScriptPrivate ending [()] allBits := by
  refine ⟨fun _ _ _ _ _ => .refl [0],?_⟩
  intro h
  have eq := only_outcome (h (fun _ => ()) false trivial true trivial)
  contradiction

-- Erasing private control can make the interface completely fixed.
private def branch : Control Bool Unit Bool Bool := fun _ x _ => x
private def erased : Inner Bool Unit Unit Bool Unit := fun _ _ => .stop ()

theorem internal_choice :
    FixedSchedule erased [()] allBits ∧ Determines branch erased [()] allBits ∧
    ¬ ControlPrivate branch [()] allBits := by
  refine ⟨⟨([],()),fun _ _ _ _ _ => rfl⟩,fun _ => ⟨fun _ => ([],()),fun _ _ _ _ => rfl⟩,?_⟩
  intro h
  have eq := only_outcome (h (fun _ => false) false trivial true trivial)
  contradiction

-- Control has a public distribution even though neither secret nor
-- challenge history predicts this run's choice.
private def randomBit : Control Bool Bool Bool Bool := fun _ x r => x ^^ r
private def randomStop : Inner Bool Bool Unit Bool Unit := fun x r => stopAfter (x ^^ r)

theorem random_control : ControlPrivate randomBit bits allBits ∧
    ¬ Public randomBit bits allBits ∧ ScriptPrivate randomStop bits allBits := by
  have law : ControlPrivate randomBit bits allBits := by
    intro cs x _ y _
    cases x <;> cases y
    · exact .refl _
    · exact List.Perm.swap _ _ []
    · exact List.Perm.swap _ _ []
    · exact .refl _
  refine ⟨law,?_,of_control ?_ law⟩
  · intro h
    obtain ⟨_,eq⟩ := h (fun _ => false)
    have bad := (eq false trivial false (by decide)).trans (eq false trivial true (by decide)).symm
    contradiction
  · exact fun cs => ⟨fun b => play (fixed cs) (stopAfter b),fun _ _ _ _ => rfl⟩

private def live : Inner Bool Unit Unit Bool Unit := fun _ _ =>
  .ask () fun c => stopAfter c

theorem public_but_variable :
    Public (fun cs x r => play (fixed cs) (live x r)) [()] allBits ∧
    ¬ FixedSchedule live [()] allBits := by
  refine ⟨fun cs => ⟨play (fixed cs) (live false ()),fun _ _ _ _ => rfl⟩,?_⟩
  rintro ⟨_,eq⟩
  have bad := (eq (fun _ => false) false trivial () (by simp)).trans
    (eq (fun _ => true) false trivial () (by simp)).symm
  contradiction

-- Each fixed guess succeeds on one of two tapes. Reading the tag first
-- makes both guesses right. The exact fiber lemma preserves no uniform
-- approximate error bound across the union of different traces.
private def guess : Inner Bool Bool Bool Bool Bool := fun x r =>
  .ask r fun c => .stop (x && c == r)

private def hits (p : Policy Bool Bool) (x : Bool) :=
  (traces guess bits p x).countP Prod.snd

theorem adaptive_gap :
    (∀ cs, hits (fixed cs) true = 1 ∧ hits (fixed cs) false = 0) ∧
    ∃ p, hits p true = 2 ∧ hits p false = 0 := by
  refine ⟨fun cs => ?_,⟨fun es => es.headD false,rfl,rfl⟩⟩
  change ([([false],true && cs 1 == false),([true],true && cs 1 == true)]).countP Prod.snd = 1 ∧ _
  cases cs 1 <;> exact ⟨rfl,rfl⟩

-- Every run terminates. A public request can still choose an arbitrarily
-- large number of additional turns, beyond a fixed layout's capacity.
private def more : Nat → Dialogue Unit Nat Unit
  | 0 => .stop ()
  | n+1 => .ask () fun _ => more n

private def requested : Inner Bool Unit Unit Nat Unit := fun _ _ => .ask () more

private theorem count_more (n : Nat) (p : Policy Unit Nat) :
    (play p (more n)).1.length = n := by
  induction n generalizing p with
  | zero => rfl
  | succ n ih => simp only [more,play,List.length_cons,ih]

theorem no_uniform_bound :
    ScriptPrivate requested [()] allBits ∧
    ∀ d : Nat, ∃ cs, d < (play (fixed cs) (requested false ())).1.length := by
  refine ⟨fun _ _ _ _ _ => .refl _,?_⟩
  intro d
  refine ⟨fun _ => d,?_⟩
  simp only [requested,play,List.length_cons,count_more,fixed,Nat.lt_succ_self]

end Verity.Security.Leakage.Examples
