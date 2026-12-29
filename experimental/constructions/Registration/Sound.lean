import constructions.Registration.Protocol
import constructions.Common.Break
import security.Proofs.Protocols.Registration
import security.Proofs.Protocols.Strategy

/-! What an accepted run of the registration log check establishes, for any prover. ONE execution,
    no coin, error 0; the only break is a collision of the hash, which `head_binds` returns. -/
set_option autoImplicit false
namespace Constructions.Registration
open Verity Rounds Rounds.Execution Constructions.Common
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
theorem folded_iff {log : List E} {x : H × S} :
    folded R log = some x ↔ fold R log = some x ∧ R.complete x.2 = true := by
  simp [folded, Option.filter_eq_some_iff]

/-- The texts a log's digests hash: the genesis's and its entries'. -/
def hashed (R : Scheme E S T H) (log : List E) : List T := R.genesis :: log.map R.text

section Finder
variable [DecidableEq T]

/-- **The finder of the log's break**: the first text of one log and text of the other that differ and
    have one digest, as a collision of the hash, or none. -/
def collision (R : Scheme E S T H) (log log' : List E) : Option (HashCollision R.hash) :=
  (hashed R log).findSome? fun x => (hashed R log').findSome? fun y =>
    if h : x ≠ y ∧ R.hash x = R.hash y then some (HashCollision.mk x y h.1 h.2) else none

/-- Two texts of the two logs that differ and have one digest make the finder return a break. -/
theorem collision_isSome {log log' : List E} {x y : T} (hx : x ∈ hashed R log) (hy : y ∈ hashed R log')
    (ne : x ≠ y) (eq : R.hash x = R.hash y) : (collision R log log').isSome = true := by
  unfold collision
  refine List.findSome?_isSome_iff.mpr ⟨x, hx, List.findSome?_isSome_iff.mpr ⟨y, hy, ?_⟩⟩
  simp [ne, eq]

/-- The break the finder returns is of a text of each log. -/
theorem collision_mem {log log' : List E} {c : HashCollision R.hash} (h : collision R log log' = some c) :
    c.left ∈ hashed R log ∧ c.right ∈ hashed R log' := by
  obtain ⟨x, hx, inner⟩ := List.exists_of_findSome?_eq_some h
  obtain ⟨y, hy, found⟩ := List.exists_of_findSome?_eq_some inner
  split at found
  · cases found
    exact ⟨hx, hy⟩
  · cases found

private theorem last (l : List E) : l = [] ∨ ∃ p e, l = p ++ [e] := by
  cases l with
  | nil => exact .inl rfl
  | cons a t => exact .inr ⟨_, _, (List.dropLast_concat_getLast (List.cons_ne_nil a t)).symm⟩

private theorem collision_grow {p p' : List E} (e e' : E) (h : (collision R p p').isSome = true) :
    (collision R (p ++ [e]) (p' ++ [e'])).isSome = true := by
  obtain ⟨c, hc⟩ := Option.isSome_iff_exists.mp h
  obtain ⟨hl, hr⟩ := collision_mem hc
  exact collision_isSome (by simp [hashed] at hl ⊢; rcases hl with h | h <;> simp [h])
    (by simp [hashed] at hr ⊢; rcases hr with h | h <;> simp [h]) c.differ c.same

/-- **A head names one log.** ONE pair of logs, no assumption: two logs that fold to one head are the
    same log, or the finder `collision` returns two different texts they hash with one digest. -/
theorem head_binds {log log' : List E} {h : H} {s s' : S}
    (ok : fold R log = some (h, s)) (ok' : fold R log' = some (h, s')) :
    log = log' ∨ (collision R log log').isSome = true := by
  induction n : log.length generalizing log log' h s s' with
  | zero =>
    obtain rfl := List.eq_nil_of_length_eq_zero n
    obtain rfl : h = R.hash R.genesis := by cases ok; rfl
    rcases last log' with rfl | ⟨p', e', rfl⟩
    · exact .inl rfl
    · obtain ⟨_, _, _, _, _, _, eq⟩ := fold_concat.mp ok'
      exact .inr (collision_isSome (by simp [hashed]) (by simp [hashed]) (R.genesis_ne e')
        (congrArg Prod.fst eq))
  | succ m ih =>
    obtain ⟨p, e, rfl⟩ := (last log).resolve_left fun e => by simp [e] at n
    obtain ⟨h₀, s₀, t, okp, prev, _, eq⟩ := fold_concat.mp ok
    obtain rfl : h = R.hash (R.text e) := congrArg Prod.fst eq
    rcases last log' with rfl | ⟨p', e', rfl⟩
    · exact .inr (collision_isSome (by simp [hashed]) (by simp [hashed]) (R.genesis_ne e).symm
        (congrArg Prod.fst (Option.some.inj ok'.symm)))
    · obtain ⟨h₁, s₁, t', okp', prev', _, eq'⟩ := fold_concat.mp ok'
      by_cases same : R.text e = R.text e'
      · obtain rfl := R.text_inj _ _ same
        obtain rfl : h₀ = h₁ := prev.symm.trans prev'
        exact (ih okp okp' (by simpa using n)).imp (fun eq => by rw [eq]) (collision_grow e e)
      · exact .inr (collision_isSome (by simp [hashed]) (by simp [hashed]) same
          (congrArg Prod.fst eq'))

end Finder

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
      some [accepts R log declaration] := by
    simp [Strategy.play, graph, interactFlow, Dataflow.foldM, Strategy.record, Action.test,
      Action.respond, PrivateInput.respond, hvb, StateT.run, bind, StateT.bind, pure, StateT.pure,
      List.ofFn, Fin.foldr_succ]
  rw [ran] at yes
  have pass : accepts R log declaration = true := by simpa using yes
  obtain ⟨⟨h, s⟩, seen, cited⟩ := (Option.any_eq_true ..).mp pass
  obtain ⟨es, read, ok⟩ := Option.bind_eq_some_iff.mp seen
  exact ⟨es, h, s, read, (folded_iff.mp ok).1, (folded_iff.mp ok).2, seen, cited⟩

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
    finder `collision` returns no break between runs that share a head; and `reads`. -/
theorem registeredAtSetup [DecidableEq T] (table : S → X → V) {log : W → List E} {head : W → H} {state : W → S}
    (ok : ∀ w, fold R (log w) = some (head w, state w))
    (clean : ∀ u v, head u = head v → collision R (log u) (log v) = none)
    (reads : ∀ w, one w → Registered (table (state w)) (ref w) (values w)) :
    RegisteredAtSetup head (fun w => table (state w)) one ref values := by
  refine ⟨fun u v same => ?_, reads⟩
  have same : head u = head v := same
  have logs : log u = log v := (head_binds (ok u) (same ▸ ok v)).resolve_right (by simp [clean u v same])
  have : state u = state v := congrArg Prod.snd (Option.some.inj ((ok u).symm.trans (logs ▸ ok v)))
  simp only [this]

/-- **Core's `RegisteredAtSetup.agree` applied**: two references to one entry, in two runs whose
    logs fold to one head, read one value. -/
theorem agree [DecidableEq T] (table : S → X → V) {log : W → List E} {head : W → H} {state : W → S}
    (ok : ∀ w, fold R (log w) = some (head w, state w))
    (clean : ∀ u v, head u = head v → collision R (log u) (log v) = none)
    (reads : ∀ w, one w → Registered (table (state w)) (ref w) (values w))
    {u v : W} (same : head u = head v) (hu : one u) (hv : one v) {g : Gate u} {h : Gate v} {i : X}
    (a : ref u g = some i) (b : ref v h = some i) : values u g = values v h :=
  (registeredAtSetup table ok clean reads).agree same hu hv a b

end Setup
end Constructions.Registration
