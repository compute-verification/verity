import Proofs.Constructions.Registration.Encode
import constructions.Registration.Sound

/-!
# Registration: the deployed check refines the library's

`deployed` is the library's `Scheme` at the deployed primitives: SHA-512 in hexadecimal over an entry's canonical text,
the deployed fold of an entry and the Site's completeness. `refines_iff`: the deployed check accepts a log exactly when
the library's does, with the same state and head. The deployed check reads the log alone: what a declaration cites
(`cited`) and how a message spells a log (`read`) stay parameters, and no deployed check computes `cited`.
-/

set_option autoImplicit false

namespace Verity.Constructions.Registration

open Core.Registration (Log State)
open Core.Site.Registration (sha512)
open Properties.NetworkRecords.Bytes (hexOf_inj)
open _root_.Constructions.Registration (fold fold_concat fold_nil folded_iff)

attribute [local irreducible] Flock.Sha512.hash

variable (A : Core.Site.Registration.Auditor) (c : Core.Site.Registration.Composite)
  (cited : State → Rounds.Message → Bool) (read : Rounds.Message → Option Log)

/-- **The library's scheme at the deployed primitives.** Its two laws are `encodes`. -/
def deployed : _root_.Constructions.Registration.Scheme Core.Registration.Entry State ByteArray String where
  hash t := Flock.hexOf (Flock.Sha512.hash t)
  genesis := genesisMessage c
  text := message
  previous := Core.Registration.Entry.previous
  start := State.empty c
  admit s e := match e.refusal A c s with
    | some _ => none
    | none => some (s.add e)
  complete s := decide (Core.Site.Registration.Complete sha512 A s.site)
  cited := cited
  read := read
  text_inj := encodes.1
  genesis_ne := encodes.2 c

variable {A c cited read}

theorem ran_concat {p : Log} {e : Core.Registration.Entry} {t : State} (h : Ran A c p t)
    (pass : e.refusal A c t = none) : Ran A c (p ++ [e]) (t.add e) := by
  unfold Ran at *
  simp [List.foldlM_append, h, pass, bind, Except.bind, pure, Except.pure]

theorem add_head (t : State) (e : Core.Registration.Entry) : (t.add e).head = e.digest := by
  cases e <;> simp only [State.add]

/-- **The library's fold is the deployed fold**, and its head the deployed state's. -/
theorem fold_iff {log : Log} {h : String} {s : State} :
    fold (deployed A c cited read) log = some (h, s) ↔ Ran A c log s ∧ h = s.head := by
  induction log using List.reverseRecOn generalizing h s with
  | nil =>
    rw [fold_nil]
    constructor
    · intro eq
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj eq)
      exact ⟨rfl, rfl⟩
    · rintro ⟨ran, rfl⟩
      obtain rfl : State.empty c = s := Except.ok.inj ran
      rfl
  | append_singleton p e ih =>
    rw [fold_concat]
    constructor
    · rintro ⟨h₀, t, s', okp, -, admit, eq⟩
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj eq
      obtain ⟨ran, -⟩ := ih.1 okp
      cases pass : e.refusal A c t with
      | some r => simp [deployed, pass] at admit
      | none =>
        obtain rfl : t.add e = s := by simpa [deployed, pass] using admit
        exact ⟨ran_concat ran pass, (add_head t e).symm ▸ digest_eq e⟩
    · rintro ⟨ran, rfl⟩
      obtain ⟨t, ht, pass, rfl⟩ := ran_snoc ran
      refine ⟨t.head, t, t.add e, ih.2 ⟨ht, rfl⟩, previous_of_pass pass, by simp [deployed, pass], ?_⟩
      exact congrArg (·, t.add e) ((add_head t e).trans (digest_eq e))

/-- **The refinement, both ways**: the deployed check accepts a log with state `s` exactly when the library's check,
at the deployed primitives, accepts it with head `s.head` and state `s`. Error 0. -/
theorem refines_iff {log : Log} {s : State} :
    accepted A c log = some s ↔
      _root_.Constructions.Registration.folded (deployed A c cited read) log = some (s.head, s) := by
  rw [folded_iff, fold_iff]
  constructor
  · intro ok
    obtain ⟨ran, full⟩ := ran_of_accepted ok
    exact ⟨⟨ran, rfl⟩, decide_eq_true full⟩
  · rintro ⟨⟨ran, -⟩, full⟩
    have run : Core.Registration.check A c log = (Except.ok s >>= fun s =>
        if Core.Site.Registration.Complete sha512 A s.site then pure s else .error (s.entries, .site .inventory)) :=
      congrArg (· >>= _) ran
    rw [accepted, run]
    simp [of_decide_eq_true full, bind, Except.bind, pure, Except.pure, Except.toOption]

/-- A log the library accepts at the deployed primitives is one the deployed check accepts, whatever head it reports. -/
theorem refines_of {log : Log} {x : String × State}
    (ok : _root_.Constructions.Registration.folded (deployed A c cited read) log = some x) :
    accepted A c log = some x.2 := by
  obtain ⟨h, s⟩ := x
  obtain ⟨⟨-, rfl⟩, -⟩ := (folded_iff.1 ok).imp_left fold_iff.1
  exact refines_iff.2 ok

/-- The library's break at the deployed primitives is a SHA-512 collision among the strings the two logs hash. -/
theorem collides_of {log log' : Log} {b : _root_.Constructions.Common.HashCollision (deployed A c cited read).hash}
    (h : _root_.Constructions.Registration.collision (deployed A c cited read) log log' = some b) :
    Collides (hashed c log) (hashed c log') := by
  obtain ⟨hx, hy⟩ := _root_.Constructions.Registration.collision_mem h
  exact ⟨b.left, b.right, hx, hy, b.differ, hexOf_inj b.same⟩

theorem fold_of_accepted {log : Log} {s : State} (ok : accepted A c log = some s) :
    fold (deployed A c cited read) log = some (s.head, s) :=
  (folded_iff.1 (refines_iff.1 ok)).1

/-- **A head names one log**, from the library's `head_binds`: two logs one auditor accepts with one head are one log,
or two different strings they hash have one SHA-512 digest. -/
theorem head_binds_of_library {log log' : Log} {s s' : State} (ok : accepted A c log = some s)
    (ok' : accepted A c log' = some s') (heads : s.head = s'.head) :
    log = log' ∨ Collides (hashed c log) (hashed c log') :=
  (_root_.Constructions.Registration.head_binds (R := deployed A c (fun _ _ => true) fun _ => none)
    (fold_of_accepted ok) (heads ▸ fold_of_accepted ok')).imp_right fun found =>
    collides_of (Option.isSome_iff_exists.mp found).choose_spec

/-- **Core's `RegisteredAtSetup` for accepted logs, with the head as setup**, from the library's `registeredAtSetup`. -/
theorem registeredAtSetup_of_library {W : Type} {Gate : W → Type} {log : W → Log} {s : W → State} {one : W → Prop}
    {ref : ∀ w, Gate w → Option String} {values : ∀ w, Gate w → Option Core.Registration.Theta}
    (ok : ∀ w, accepted A c (log w) = some (s w))
    (clean : ∀ u v, (s u).head = (s v).head → ¬ Collides (hashed c (log u)) (hashed c (log v)))
    (reads : ∀ w, one w → Security.Registered (s w).view.value? (ref w) (values w)) :
    Security.RegisteredAtSetup (fun w => (s w).head) (fun w => (s w).view.value?) one ref values :=
  _root_.Constructions.Registration.registeredAtSetup (R := deployed A c (fun _ _ => true) fun _ => none)
    (fun s : State => s.view.value?) (fun w => fold_of_accepted (ok w))
    (fun u v same => Option.eq_none_iff_forall_ne_some.mpr fun b h => clean u v same (collides_of h)) reads

/-! ## What a declaration cites -/

/-- A declaration cites values by name and root, and each is one of the log's θ entries. -/
def citedIn (cites : Rounds.Message → List (String × String)) (s : State) (d : Rounds.Message) : Bool :=
  (cites d).all fun k => s.view.theta.any fun t => t.value == k.1 && t.root == k.2

/-- **`DocketLogged` is the library's `cited`**, where `cites` lists what the docket's first record registers (`lists`).
No deployed function computes such a list, so no deployed check establishes `DocketLogged`. -/
theorem docketLogged {cites : Rounds.Message → List (String × String)} {s : State} {d : Rounds.Message}
    {docket : Array Lean.Json} (lists : ∀ V R, Policy.Registers docket[0]! V R → (V, R) ∈ cites d)
    (ok : citedIn cites s d = true) : DocketLogged docket s.view := by
  intro V R reg
  obtain ⟨t, ht, eq⟩ := List.any_eq_true.1 (List.all_eq_true.1 ok _ (lists V R reg))
  exact ⟨t, ht, by simpa using eq⟩

/-- **An accepted execution of the library's graph at the deployed primitives**, against any prover: the first input
spells a log the deployed check accepts, and the declaration cites only what its state registers. -/
theorem play_refines (σ : Rounds.Execution.Strategy) {I : Rounds.Inputs} {prover v : Rounds.Party} (hv : v ≠ prover)
    {input : Nat → Rounds.Provider I Id} {m d : Rounds.Message}
    (yes : ((σ.play prover input (_root_.Constructions.Registration.graph (deployed A c cited read) v)
      fun i => some (if i = 0 then m else d)).run []).1 () = some [true]) :
    ∃ log s, read m = some log ∧ accepted A c log = some s ∧ cited s d = true := by
  obtain ⟨log, h, s, spelled, ok, full, -, yes⟩ := _root_.Constructions.Registration.accepted σ hv yes
  exact ⟨log, s, spelled, refines_of (x := (h, s)) (folded_iff.2 ⟨ok, full⟩), yes⟩

end Verity.Constructions.Registration
