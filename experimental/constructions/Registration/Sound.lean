import constructions.Registration.Protocol
import security.Proofs.Protocols.Registration
import security.Proofs.Protocols.Strategy

/-! What an accepted run of the registration log check establishes, for any prover. ONE execution,
    no coin, error 0; the only break is a collision of the hash, which `head_binds` returns. -/
set_option autoImplicit false
namespace Constructions.Registration
open Verity Rounds Rounds.Execution
variable {E S T H : Type} [DecidableEq H] {R : Scheme E S T H}

/-- **The relation.** A log with a last entry folds exactly when the entries before it fold, the
    last names their head, and its rule admits it after them; the new head is its digest. -/
theorem fold_concat {p : List E} {e : E} {x : H × S} : fold R (p ++ [e]) = some x ↔
    ∃ h s t, fold R p = some (h, s) ∧ R.previous e = h ∧ R.admit s e = some t ∧
      x = (R.hash (R.text e), t) := by
  unfold fold
  rw [List.foldlM_append]
  cases List.foldlM (step R) (R.hash R.genesis, R.start) p with
  | none => simp
  | some y =>
    obtain ⟨h, s⟩ := y
    have one : ∀ z : Option (H × S), (z.bind fun y => pure y) = z := fun z => by cases z <;> rfl
    simp only [List.foldlM_cons, List.foldlM_nil, Option.bind_eq_bind, Option.bind_some, one, step]
    constructor
    · intro run
      split at run
      · rename_i c
        obtain ⟨t, a, eq⟩ := Option.map_eq_some_iff.mp run
        exact ⟨h, s, t, rfl, c, a, eq.symm⟩
      · cases run
    · rintro ⟨_, _, t, same, prev, a, rfl⟩
      cases same
      simp [prev, a]

theorem fold_nil : fold R [] = some (R.hash R.genesis, R.start) := rfl

/-- An accepted log folds, and the folded log is complete. -/
theorem accepts_iff {log : List E} {x : H × S} :
    accepts R log = some x ↔ fold R log = some x ∧ R.complete x.2 = true := by
  simp [accepts, Option.filter_eq_some_iff]

/-- The texts a log's digests hash: the genesis's and its entries'. -/
def hashed (R : Scheme E S T H) (log : List E) : List T := R.genesis :: log.map R.text

/-- A collision of the hash between the texts of two logs. -/
def Collides (R : Scheme E S T H) (log log' : List E) : Prop :=
  ∃ x ∈ hashed R log, ∃ y ∈ hashed R log', x ≠ y ∧ R.hash x = R.hash y

private theorem last (l : List E) : l = [] ∨ ∃ p e, l = p ++ [e] := by
  cases l with
  | nil => exact .inl rfl
  | cons a t => exact .inr ⟨_, _, (List.dropLast_concat_getLast (List.cons_ne_nil a t)).symm⟩

omit [DecidableEq H] in
private theorem Collides.grow {p p' : List E} (e e' : E) (h : Collides R p p') :
    Collides R (p ++ [e]) (p' ++ [e']) := by
  obtain ⟨x, hx, y, hy, ne, eq⟩ := h
  exact ⟨x, by simp [hashed] at hx ⊢; rcases hx with h | h <;> simp [h],
    y, by simp [hashed] at hy ⊢; rcases hy with h | h <;> simp [h], ne, eq⟩

/-- **A head names one log.** Two logs that fold to one head are the same log, or two different
    texts they hash have one digest: an explicit break, returned. -/
theorem head_binds {log log' : List E} {h : H} {s s' : S}
    (ok : fold R log = some (h, s)) (ok' : fold R log' = some (h, s')) :
    log = log' ∨ Collides R log log' := by
  induction n : log.length generalizing log log' h s s' with
  | zero =>
    obtain rfl := List.eq_nil_of_length_eq_zero n
    obtain rfl : h = R.hash R.genesis := by cases ok; rfl
    rcases last log' with rfl | ⟨p', e', rfl⟩
    · exact .inl rfl
    · obtain ⟨_, _, _, _, _, _, eq⟩ := fold_concat.mp ok'
      exact .inr ⟨R.genesis, by simp [hashed], R.text e', by simp [hashed], R.genesis_ne e',
        congrArg Prod.fst eq⟩
  | succ m ih =>
    obtain ⟨p, e, rfl⟩ := (last log).resolve_left fun e => by simp [e] at n
    obtain ⟨h₀, s₀, t, okp, prev, _, eq⟩ := fold_concat.mp ok
    obtain rfl : h = R.hash (R.text e) := congrArg Prod.fst eq
    rcases last log' with rfl | ⟨p', e', rfl⟩
    · exact .inr ⟨R.text e, by simp [hashed], R.genesis, by simp [hashed], (R.genesis_ne e).symm,
        congrArg Prod.fst (Option.some.inj ok'.symm)⟩
    · obtain ⟨h₁, s₁, t', okp', prev', _, eq'⟩ := fold_concat.mp ok'
      by_cases same : R.text e = R.text e'
      · obtain rfl := R.text_inj _ _ same
        obtain rfl : h₀ = h₁ := prev.symm.trans prev'
        exact (ih okp okp' (by simpa using n)).imp (fun eq => by rw [eq]) (Collides.grow e e)
      · exact .inr ⟨R.text e, by simp [hashed], R.text e', by simp [hashed], same,
          congrArg Prod.fst eq'⟩

variable {I : Inputs}

/-- **What an accepted execution establishes, for any prover.** The log's message spells a log that
    folds to a head and a state and is complete, and the declaration cites only what that state
    registers. -/
theorem accepted (σ : Strategy) {prover v : Party} (hv : v ≠ prover) {input : Nat → Provider I Id}
    {log declaration : Message}
    (yes : ((σ.play prover input (graph R v) fun i => some (if i = 0 then log else declaration)).run []).1 () =
      some [true]) :
    ∃ es h s, R.read log = some es ∧ fold R es = some (h, s) ∧ R.complete s = true ∧
      view R log = some (h, s) ∧ R.cited s declaration = true := by
  have hvb : (v == prover) = false := beq_eq_false_iff_ne.mpr hv
  have ran : ((σ.play prover input (graph R v) fun i => some (if i = 0 then log else declaration)).run []).1 () =
      some [check R log declaration] := by
    simp [Strategy.play, graph, interactFlow, Dataflow.foldM, Strategy.record, Action.test,
      Action.respond, PrivateInput.respond, hvb, StateT.run, bind, StateT.bind, pure, StateT.pure,
      List.ofFn, Fin.foldr_succ]
  rw [ran] at yes
  have pass : check R log declaration = true := by simpa using yes
  obtain ⟨⟨h, s⟩, seen, cited⟩ := (Option.any_eq_true ..).mp pass
  obtain ⟨es, read, ok⟩ := Option.bind_eq_some_iff.mp seen
  exact ⟨es, h, s, read, (accepts_iff.mp ok).1, (accepts_iff.mp ok).2, seen, cited⟩

/-! ## Core's hypothesis -/

section Setup
open Verity.Security
variable {W X V : Type} {Gate : W → Type} {one : W → Prop} {ref : ∀ w, Gate w → Option X}
  {values : ∀ w, Gate w → V}

/-- **Core's `RegisteredAtSetup`, with the log's message as setup.** Over any family of runs, the
    table of registered values read off the log's message is fixed by that message, the graph's
    first input. No assumption but `reads`: each run's registered gates hold their entries. -/
theorem registeredAtSetup_of_message (table : Option (H × S) → X → V) (log : W → Message)
    (reads : ∀ w, one w → Registered (table (view R (log w))) (ref w) (values w)) :
    RegisteredAtSetup log (fun w => table (view R (log w))) one ref values :=
  ⟨fun u v same => by simp only [show log u = log v from same], reads⟩

/-- **Core's `RegisteredAtSetup`, with the log's head as setup.** Over a family of runs whose logs
    fold, the table read off the folded state is fixed by the head. Hypotheses: `clean`, that the
    break `head_binds` returns is absent between runs that share a head; and `reads`. -/
theorem registeredAtSetup (table : S → X → V) {log : W → List E} {head : W → H} {state : W → S}
    (ok : ∀ w, fold R (log w) = some (head w, state w))
    (clean : ∀ u v, head u = head v → ¬Collides R (log u) (log v))
    (reads : ∀ w, one w → Registered (table (state w)) (ref w) (values w)) :
    RegisteredAtSetup head (fun w => table (state w)) one ref values := by
  refine ⟨fun u v same => ?_, reads⟩
  have same : head u = head v := same
  have logs : log u = log v := (head_binds (ok u) (same ▸ ok v)).resolve_right (clean u v same)
  have : state u = state v := congrArg Prod.snd (Option.some.inj ((ok u).symm.trans (logs ▸ ok v)))
  simp only [this]

/-- **Core's `RegisteredAtSetup.agree` applied**: two references to one entry, in two runs whose
    logs fold to one head, read one value. -/
theorem agree (table : S → X → V) {log : W → List E} {head : W → H} {state : W → S}
    (ok : ∀ w, fold R (log w) = some (head w, state w))
    (clean : ∀ u v, head u = head v → ¬Collides R (log u) (log v))
    (reads : ∀ w, one w → Registered (table (state w)) (ref w) (values w))
    {u v : W} (same : head u = head v) (hu : one u) (hv : one v) {g : Gate u} {h : Gate v} {i : X}
    (a : ref u g = some i) (b : ref v h = some i) : values u g = values v h :=
  (registeredAtSetup table ok clean reads).agree same hu hv a b

end Setup
end Constructions.Registration
