import security.Properties.Interaction
import security.Proofs.Finite

/-! Laws of Core's runtime on one trial. They say what each occurrence of a
    request is answered, that a deviation is a valid protocol whose
    strategy reads its own run, and that honest play changes nothing. -/
set_option autoImplicit false
namespace Rounds
variable {I : Inputs}

/-! ## One round -/

/-- The counts after r is reached. Only a request takes an occurrence. -/
def Round.count (r : Round I) (s : Counts) : Counts :=
  match r with
  | ⟨_,_,.none,_,_⟩ => s
  | ⟨p,_,.ask _,_,_⟩ => s.next p

private theorem Round.count_other (r : Round I) (s : Counts) {q : Party} (ne : q ≠ r.party) :
    r.count s q = s q := by
  obtain ⟨_,_,x,_,_⟩ := r
  cases x <;> simp_all [count, Counts.next]

private theorem Round.count_congr (r : Round I) {s t : Counts} {q : Party} (same : s q = t q) :
    r.count s q = r.count t q := by
  obtain ⟨_,_,x,_,_⟩ := r
  cases x
  · exact same
  · simp only [count, Counts.next, same]

/-- The history and the counts after one more round. -/
def Round.step (r : Round I) (supply : Supply I) (w : History × Counts) : History × Counts :=
  match r.dependencies.mapM fun i => w.1[i]?.join with
  | none => (w.1.push none, w.2)
  | some xs => (w.1.push (r.reply supply (w.2 r.party) xs), r.count w.2)

theorem Round.run_step (r : Round I) (supply : Supply I) (w : History × Counts) :
    ((r.run supply.provider fun i => w.1[i]?.join).run w.2) =
      Except.ok (((r.step supply w).1.back?.join), (r.step supply w).2) := by
  obtain ⟨p,ds,q,f,o⟩ := r
  simp only [Round.run, Round.step]
  cases ds.mapM fun i => w.1[i]?.join with
  | none => simp; rfl
  | some xs => cases q <;> simp [Round.reply, Round.count] <;> rfl

/-- An absent dependency leaves the message absent and asks for nothing. -/
theorem Round.step_absent (r : Round I) (supply : Supply I) (h : History) (s : Counts)
    (absent : (r.dependencies.mapM fun i => h[i]?.join) = none) :
    r.step supply (h,s) = (h.push none, s) := by
  simp [Round.step, absent]

/-- A reached request takes the party's next occurrence, whether or not
    its answer is available. -/
theorem Round.step_ask {p : Party} {α : Type} (ds : List Nat) (request : I p α)
    (f : α → List Message → Option Message) (o : Bool) (supply : Supply I) (h : History)
    (s : Counts) {xs : List Message} (present : (ds.mapM fun i => h[i]?.join) = some xs) :
    (⟨p, ds, .ask request, f, o⟩ : Round I).step supply (h,s) =
      (h.push ((supply request (s p)).bind fun x => f x xs), s.next p) := by
  simp [Round.step, present, Round.reply, Round.count]

theorem Round.step_push (r : Round I) (supply : Supply I) (w : History × Counts) :
    (r.step supply w).1 = w.1.push (r.step supply w).1.back?.join := by
  unfold Round.step
  split <;> simp

namespace Protocol

/-- Core's runtime on a trial, as a fold. -/
def steps (g : Protocol I) (supply : Supply I) : History × Counts :=
  g.foldl (fun w r => r.step supply w) (#[], fun _ => 0)

theorem steps_snoc (g : Protocol I) (r : Round I) (supply : Supply I) :
    steps (g ++ [r]) supply = r.step supply (g.steps supply) := by
  simp [steps]

theorem run_steps (g : Protocol I) (valid : g.valid = true) (supply : Supply I) :
    (g.run supply.provider).run (fun _ => 0) = Except.ok (g.steps supply) := by
  have loop : ∀ (g : Protocol I) (w : History × Counts),
      (forIn (m := StateT Counts (Except String)) g w.1 fun r h => do
        let msg ← r.run supply.provider fun i => h[i]?.join
        pure (ForInStep.yield (h.push msg))).run w.2 =
      Except.ok (g.foldl (fun w r => r.step supply w) w) := by
    intro g
    induction g with
    | nil => intro w; rfl
    | cons r g ih =>
      intro w
      have one := r.run_step supply w
      have next := ih (r.step supply w)
      rw [r.step_push supply w] at next
      simp only [List.forIn_cons, StateT.run_bind, List.foldl_cons, bind_assoc, one]
      exact next
  have all := loop g (#[], fun _ => 0)
  simp only [Protocol.run, valid]
  simpa [steps] using all

theorem trial_steps {g : Protocol I} (valid : g.valid = true) (supply : Supply I) :
    g.trial supply = some (g.steps supply).1 := by
  simp [trial, run_steps g valid, Except.toOption]

theorem steps_size (g : Protocol I) (supply : Supply I) : (g.steps supply).1.size = g.length := by
  rw [← g.reverse_reverse]
  induction g.reverse with
  | nil => rfl
  | cons r g ih =>
    rw [List.reverse_cons, steps_snoc, r.step_push]
    simp [ih]

/-! ## Deviations -/

theorem valid_snoc (g : Protocol I) (r : Round I) :
    valid (g ++ [r]) = (g.valid && r.dependencies.all (· < g.length)) := by
  simp [valid, List.zipIdx_append]

/-- The deviation of `g`'s first rounds inside a longer protocol G. -/
private def build (G : Protocol I) (p : Party) (A : Strategy) (supply : Supply I)
    (g : Protocol I) : Protocol I :=
  g.zipIdx.foldl (fun built (r,i) => built ++ [G.replace p A supply built r i]) []

private theorem build_snoc (G : Protocol I) (p : Party) (A : Strategy) (supply : Supply I)
    (g : Protocol I) (r : Round I) :
    build G p A supply (g ++ [r]) = build G p A supply g ++
      [G.replace p A supply (build G p A supply g) r g.length] := by
  simp [build, List.zipIdx_append]

private theorem snoc_induction {P : Protocol I → Prop} (nil : P [])
    (snoc : ∀ g r, P g → P (g ++ [r])) (g : Protocol I) : P g := by
  rw [← g.reverse_reverse]
  induction g.reverse with
  | nil => exact nil
  | cons r g ih => rw [List.reverse_cons]; exact snoc _ _ ih

theorem replace_dependencies (G : Protocol I) (p : Party) (A : Strategy) (supply : Supply I)
    (built : Protocol I) (r : Round I) (i : Nat) :
    (G.replace p A supply built r i).dependencies = r.dependencies := by
  unfold replace; split <;> rfl

private theorem build_length (G : Protocol I) (p : Party) (A : Strategy) (supply : Supply I)
    (g : Protocol I) : (build G p A supply g).length = g.length := by
  induction g using snoc_induction with
  | nil => rfl
  | snoc g r ih => simp [build_snoc, ih]

private theorem build_valid (G : Protocol I) (p : Party) (A : Strategy) (supply : Supply I)
    (g : Protocol I) : (build G p A supply g).valid = g.valid := by
  induction g using snoc_induction with
  | nil => rfl
  | snoc g r ih => rw [build_snoc, valid_snoc, valid_snoc, ih, build_length, replace_dependencies]

/-- Core accepts a deviation exactly when it accepts the protocol. -/
theorem deviate_valid (g : Protocol I) (p : Party) (A : Strategy) (supply : Supply I) :
    (g.deviate p A supply).valid = g.valid := build_valid g p A supply g

/-- Every trial of a valid protocol has a history, whatever p does. Aborts
    are absent messages in it. -/
theorem played_isSome {g : Protocol I} (valid : g.valid = true) (p : Party) (A : Strategy)
    (supply : Supply I) : ∃ h, g.played p A supply = some h ∧ h.size = g.length := by
  refine ⟨_, trial_steps ((deviate_valid g p A supply).trans valid) supply, ?_⟩
  rw [steps_size]
  exact build_length g p A supply g

/-- What p sends at each of its rounds, in terms of the finished run. The
    strategy gets the inputs that round requires and what p remembers of
    this same history, and the round is skipped only if a required input
    is absent. -/
theorem played_message {g : Protocol I} (valid : g.valid = true) {p : Party} {A : Strategy}
    {supply : Supply I} {h : History} (run : g.played p A supply = some h)
    {i : Nat} {r : Round I} (at_i : g[i]? = some r) (mine : r.party = p) :
    h[i]? = some ((r.dependencies.mapM fun j => h[j]?.join).bind fun xs =>
      A i xs (g.remembered p i h)) := by
  have fixed : ∀ (f : Protocol I), f.valid = true → ∀ (i : Nat) (r : Round I), f[i]? = some r → r.party = p →
      ((build g p A supply f).steps supply).1[i]? =
        some ((r.dependencies.mapM fun j => ((build g p A supply f).steps supply).1[j]?.join).bind
          fun xs => A i xs (g.remembered p i ((build g p A supply f).steps supply).1)) := by
    intro f
    induction f using snoc_induction with
    | nil => intro _ i r e; simp at e
    | snoc f s ih =>
      intro ok i r e mine
      rw [valid_snoc, Bool.and_eq_true] at ok
      have size := (steps_size (build g p A supply f) supply).trans (build_length g p A supply f)
      have ran := trial_steps ((build_valid g p A supply f).trans ok.1) supply
      rw [build_snoc, steps_snoc, Round.step_push]
      generalize e' : Option.join (Array.back? _) = m
      generalize ((build g p A supply f).steps supply) = w at *
      -- Reading before the end of the longer history reads the shorter one.
      have old : ∀ j, j < f.length → (w.1.push m)[j]? = w.1[j]? := fun j lt => by
        rw [Array.getElem?_push, ite_eq_right (by omega)]
      have mem (k) (le : k ≤ f.length) : g.remembered p k (w.1.push m) = g.remembered p k w.1 := by
        funext j
        unfold remembered
        split
        next known => rw [old j (Nat.lt_of_lt_of_le (known_lt valid known) le)]
        next => rfl
      by_cases last : i = f.length
      · subst last
        simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self,
          List.getElem?_cons_zero, Option.some.injEq] at e
        subst e
        rw [mem _ (Nat.le_refl _), Array.getElem?_push, ite_eq_left size.symm]
        have reads := s.read_eq (f := fun j => (w.1.push m)[j]?.join) (g := fun j => w.1[j]?.join)
          fun j hj => by rw [old j (by simpa using List.all_eq_true.mp ok.2 j hj)]
        rw [reads, ← e']
        simp only [replace, mine, ran, Option.getD_some, ite_true, Round.step]
        cases s.dependencies.mapM fun j => w.1[j]?.join <;> simp [Round.reply]
      · have lt : i < f.length := by
          have := (List.getElem?_eq_some_iff.mp e).1
          simp at this; omega
        rw [List.getElem?_append_left lt] at e
        have reads := r.read_eq (f := fun j => (w.1.push m)[j]?.join) (g := fun j => w.1[j]?.join)
          fun j hj => by
            have : j < i := by
              simpa using List.all_eq_true.mp (List.all_eq_true.mp ok.1 (r,i)
                (List.mem_zipIdx_iff_getElem?.mpr e)) j hj
            rw [old j (by omega)]
        rw [mem i (by omega), old i lt, reads]
        exact ih ok.1 i r e mine
  have same := trial_steps ((deviate_valid g p A supply).trans valid) supply
  rw [played, same, Option.some.injEq] at run
  subst run
  exact fixed g valid i r at_i mine

/-- **Honest play changes nothing.** A strategy that reads only the inputs
    each round requires, and sends what the round sends, reproduces Core's
    history, absent messages included. -/
theorem Follows.implements {g : Protocol I} (valid : g.valid = true) {p : Party} {A : Strategy}
    {supply : Supply I} (follows : g.Follows p A supply) : g.Implements p A supply := by
  have same : ∀ (f : Protocol I), (∀ (i : Nat) (r : Round I), f[i]? = some r → g[i]? = some r) →
      ((build g p A supply f).steps supply).1 = (f.steps supply).1 ∧
      ∀ q, q ≠ p → ((build g p A supply f).steps supply).2 q = (f.steps supply).2 q := by
    intro f
    induction f using snoc_induction with
    | nil => intro _; exact ⟨rfl, fun _ _ => rfl⟩
    | snoc f r ih =>
      intro part
      obtain ⟨hist, counts⟩ := ih fun i r' e => part i r' (by
        rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp e).1]; exact e)
      have here := part f.length r (by simp)
      rw [build_snoc, steps_snoc, steps_snoc]
      by_cases mine : r.party = p
      · have reply := follows _ _ here mine
        simp only [replace, mine, ite_true, Round.step, hist]
        cases r.dependencies.mapM fun i => (f.steps supply).1[i]?.join with
        | none => exact ⟨rfl, counts⟩
        | some xs =>
          refine ⟨?_, fun q ne => ?_⟩
          · simp only [Round.reply]
            rw [reply]; rfl
          · exact (counts q ne).trans (r.count_other _ (mine ▸ ne)).symm
      · simp only [replace, mine, ite_false, Round.step, hist]
        cases r.dependencies.mapM fun i => (f.steps supply).1[i]?.join with
        | none => exact ⟨rfl, counts⟩
        | some xs => exact ⟨by rw [counts _ mine], fun q ne => r.count_congr (counts q ne)⟩
  unfold Implements played
  rw [trial_steps ((deviate_valid g p A supply).trans valid), trial_steps valid]
  exact congrArg some (same g fun _ _ e => e).1

/-- An honest implementation exists for every party whose rounds reuse
    their answers, such as a prover that keeps its witness. -/
theorem honest_implements {g : Protocol I} (valid : g.valid = true) {p : Party} {supply : Supply I}
    (retained : ∀ (i : Nat) r, g[i]? = some r → r.party = p → ∀ n xs,
      r.reply supply n xs = r.reply supply 0 xs) :
    g.Implements p (g.honest supply) supply := by
  apply Follows.implements valid
  intro i r e mine n xs _
  simp only [honest, e, Option.bind_some]
  exact (retained i r e mine n xs).symm

/-- A verdict that is absent rejects. -/
theorem not_accepted_absent {g : Protocol I} {p v : Party} {A : Strategy} {supply : Supply I}
    {h : History} (run : g.played p A supply = some h) {i : Nat} (output : i ∈ g.outputs)
    (own : g[i]?.any (·.party == v) = true) (absent : h[i]?.join = none) :
    ¬g.Accepted p v A supply := by
  rintro ⟨h', run', _, all⟩
  rw [run, Option.some.injEq] at run'
  subst run'
  simpa [absent] using all i (List.mem_filter.mpr ⟨output, own⟩)
end Protocol

/-! ## Experiments -/

section
variable {Oracle Trial Usage : Type} {p v : Party}

/-- Requests of the measured party and of the verifier get the experiment's
    own answers, whatever program runs. -/
theorem Measurement.supply_fixed (S : Measurement I p v Trial Usage) (E : Experiment I Trial)
    (t : Trial) (u : Usage) {q : Party} {α : Type} (r : I q α) (role : q = p ∨ q = v) (n : Nat) :
    S.supply E t u r n = E.answer t r n := by
  unfold supply
  rw [ite_eq_right]
  intro measured
  obtain ⟨a,b⟩ := S.attested r measured
  exact role.elim a b

/-- With nothing measured, every answer is the experiment's. -/
theorem Measurement.none_supply (E : Experiment I Trial) (t : Trial) (u : Usage)
    {q : Party} {α : Type} (r : I q α) (n : Nat) :
    (Measurement.none : Measurement I p v Trial Usage).supply E t u r n = E.answer t r n := rfl

/-- An experiment has positive total mass. -/
theorem Experiment.positive (E : Experiment I Trial) : 0 < E.trials.length :=
  List.length_pos_iff.mpr E.uniform.1

/-- So a certain event has no bound below one. -/
theorem Experiment.certain (E : Experiment I Trial) {ε : Rat} {event : Trial → Prop}
    (always : ∀ t, event t) (bound : E.atMost ε event) : 1 ≤ ε := by
  have all : Verity.hits E.trials event = E.trials.length := by
    rw [Verity.hits.count E.trials (fun _ => true) (by simpa using always)]
    simp
  have mass : (0 : Rat) < E.trials.length := by exact_mod_cast E.positive
  unfold atMost Verity.atMost at bound
  rw [all] at bound
  exact Rat.le_of_mul_le_mul_right (by simpa using bound) mass
end

end Rounds

/-- Every run counts once: those where the event holds and those where it
    fails, aborts among them, make up the denominator. -/
theorem Verity.hits.total {Run : Type} (runs : List Run) (event : Run → Prop) :
    hits runs event + hits runs (fun r => ¬event r) = runs.length := by
  unfold hits
  induction runs with
  | nil => rfl
  | cons r runs ih =>
    by_cases h : event r <;> simp [h] at ih ⊢ <;> omega
