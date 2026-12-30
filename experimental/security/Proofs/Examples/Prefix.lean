module

public import verity.circuits.Growth
public import security.Proofs.Examples.Salted

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

namespace Verity.Example.Chain
open Salted

private theorem input (j : Fin 1) : circuit.gate (j.castLE (by decide)) = .input := by
  obtain rfl : j = 0 := Subsingleton.elim ..
  rfl

private def build := circuit.unroll (fun j (_ : Fin 1) => resultGate j) (by decide) input

def diagram (links : List (Fin 4)) := (build links).1
def last (links : List (Fin 4)) : circuit.Gate → (diagram links).Gate := (build links).2

/-- Locate a gate of any period in the growing circuit. The last period's
    gate zero can be the same gate as an earlier output. -/
def atPeriod : (links : List (Fin 4)) → Fin (links.length+1) → circuit.Gate → (diagram links).Gate
  | [], _ => id
  | j::past, i => Fin.lastCases (motive := fun _ => circuit.Gate → (diagram (j::past)).Gate)
      (last (j::past)) (fun a => (diagram past).earlier circuit 1 ∘ atPeriod past a) i

private theorem current (links : List (Fin 4)) :
    atPeriod links (Fin.last links.length) = last links := by
  cases links with
  | nil => rfl
  | cons j past => erw [atPeriod,Fin.lastCases_last]

private theorem prior (j : Fin 4) (past : List (Fin 4)) (i : Fin (past.length+1)) :
    atPeriod (j::past) i.castSucc = (diagram past).earlier circuit 1 ∘ atPeriod past i := by
  erw [atPeriod,Fin.lastCases_castSucc]; rfl

/-- Exactly the initial input is exempt in the whole-circuit policy. -/
theorem initial (links : List (Fin 4)) (g : (diagram links).Gate) :
    (g.val == 0) = true ↔ g = atPeriod links 0 (0 : Fin 19) := by
  have start : (atPeriod links 0 (0 : Fin 19)).val = 0 := by
    clear g
    induction links with
    | nil => rfl
    | cons j past ih =>
      change (atPeriod (j::past) (Fin.castSucc (0 : Fin (past.length+1))) (0 : Fin 19)).val = 0
      erw [prior]
      exact ih
  rw [beq_iff_eq]
  exact ⟨fun h => Fin.ext (h.trans start.symm), fun h => (congrArg Fin.val h).trans start⟩

/-- The reused value is literally one gate, even when its equation fails. -/
theorem wire (links : List (Fin 4)) (i : Fin links.length) (j : Fin 4)
    (hit : links.reverse[i.val]? = some j) :
    atPeriod links i.succ (0 : Fin 19) = atPeriod links i.castSucc (resultGate j) := by
  induction links with
  | nil => exact Fin.elim0 i
  | cons link past ih =>
    change Fin (past.length+1) at i
    cases i using Fin.lastCases with
    | last =>
      have eq : link = j := by simpa using hit
      subst j
      erw [prior,current]
      erw [current]
      rfl
    | cast i =>
      have earlier : i.val < past.reverse.length := by simp
      have ok : past.reverse[i.val]? = some j := by
        simpa only [List.reverse_cons, Fin.val_castSucc, List.getElem?_append_left earlier] using hit
      change atPeriod (link::past) i.succ.castSucc (0 : Fin 19) = _
      erw [prior,prior]
      exact congrArg ((diagram past).earlier circuit 1) (ih i ok)

theorem grows (link : Fin 4) (past : List (Fin 4)) :
    (diagram past).grows (diagram (link::past)) :=
  (diagram past).grows_append circuit (fun _ : Fin 1 => last past (resultGate link)) (by decide) input

theorem grows_append (past : List (Fin 4)) (link : Fin 4) (later : List (Fin 4)) :
    (diagram past).grows (diagram (later ++ link::past)) := by
  induction later with
  | nil => exact grows link past
  | cons j rest ih => exact CircuitDescription.grows.trans ih (grows j _)

variable (series : Nat → Fin 19 → Bool)

/-- The series is chronological. Every period sees the same bits on
    shared gates, even when some gate equations are incorrect. -/
def restricts (links : List (Fin 4)) (ρ : (diagram links).Trace) : Prop :=
  ∀ i : Fin (links.length+1), ρ ∘ atPeriod links i = series i.val

/-- A reused input may be a computed gate with its own earlier equation.
    Every new gate has the same equation in the whole circuit. -/
theorem atPeriod_correct (links : List (Fin 4)) (ρ : (diagram links).Trace)
    (i : Fin (links.length+1)) (g : circuit.Gate) (fresh : 1 ≤ g.val) :
    (diagram links).correctAt Binary.eval ρ (atPeriod links i g) ↔
      circuit.correctAt Binary.eval (ρ ∘ atPeriod links i) g := by
  induction links with
  | nil => rfl
  | cons j past ih =>
    let old := diagram past
    let pins := fun _ : Fin 1 => last past (resultGate j)
    change Fin (past.length+1+1) at i
    cases i using Fin.lastCases with
    | last =>
      erw [current]
      exact old.correct_later circuit pins (by decide) input Binary.eval ρ g fresh
    | cast i =>
      erw [prior]
      exact (old.correct_earlier circuit pins (by decide) input Binary.eval ρ _).trans
        (ih (ρ ∘ old.earlier circuit 1) i)

theorem product_iff (links : List (Fin 4)) (ρ : (diagram links).Trace)
    (h : restricts series links ρ) (i : Fin (links.length+1)) (j : Fin 4) :
    onProduct ((diagram links).correctAt Binary.eval ρ ∘ atPeriod links i) j ↔
      correct (series i.val) j := by
  rw [← h i]
  have eq := atPeriod_correct links ρ i
  exact and_congr (eq noisy (by decide))
    (and_congr (eq (witness j) (by simp [witness]; omega))
      (and_congr (eq (mask j) (by simp [mask]; omega)) (eq (resultGate j) (by simp [resultGate]; omega))))

theorem sharedValue (links : List (Fin 4)) (ρ : (diagram links).Trace) (h : restricts series links ρ)
    (i : Nat) (j : Fin 4) (hit : links.reverse[i]? = some j) :
    series (i+1) 0 = series i (resultGate j) := by
  have lt := (List.getElem?_eq_some_iff.mp hit).choose
  rw [List.length_reverse] at lt
  let p : Fin links.length := ⟨i,lt⟩
  exact (congrFun (h p.succ) (0 : Fin 19)).symm.trans
    ((congrArg ρ (wire links p j hit)).trans (congrFun (h p.castSucc) (resultGate j)))

theorem extend (link : Fin 4) (past : List (Fin 4)) (ρ : (diagram past).Trace)
    (h : restricts series past ρ)
    (same : series (past.length+1) 0 = series past.length (resultGate link)) :
    ∃ τ, restricts series (link::past) τ := by
  let pins := fun _ : Fin 1 => last past (resultGate link)
  obtain ⟨τ,old,new⟩ := ((diagram past).trace_iff circuit pins (by decide) ρ
      (series (past.length+1))).mpr (by
    intro i
    obtain rfl : i = 0 := Subsingleton.elim ..
    have prev := h (Fin.last past.length)
    rw [current] at prev
    exact same.trans (congrFun prev (resultGate link)).symm)
  refine ⟨τ,?_⟩
  intro i
  change Fin (past.length+1+1) at i
  cases i using Fin.lastCases with
  | last => erw [current]; exact new
  | cast i =>
    erw [prior]
    exact (congrArg (· ∘ atPeriod past i) old).trans (h i)

/-- Matching every selected output with its next input is sufficient
    for a single assignment of bits to all gates. -/
theorem combine (links : List (Fin 4))
    (same : ∀ i j, links.reverse[i]? = some j →
        series (i+1) 0 = series i (resultGate j)) :
    ∃ τ, restricts series links τ := by
  induction links with
  | nil =>
    refine ⟨series 0,fun i => ?_⟩
    change Fin 1 at i
    obtain rfl : i = 0 := Subsingleton.elim ..
    rfl
  | cons j past ih =>
    obtain ⟨ρ,old⟩ := ih (by
      intro i a hit
      have h := (List.getElem?_eq_some_iff.mp hit).choose
      apply same
      rw [List.reverse_cons,List.getElem?_append_left h,hit])
    exact extend series j past ρ old (same _ j (by simp))

end Verity.Example.Chain
