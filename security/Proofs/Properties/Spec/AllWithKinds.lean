module

public import Proofs.Properties.Spec.AllWithMoves

/-!
# A list's soundness from an entry's where entries have attesters: the steps of the two games

How the prover against entry `k` spends a turn (`kind_forward`, `kind_junk`, `kind_low`), the list's step and the
simulation's as moves of the honest parties and the prover (`all_step`, `allStep_eq`), and where no honest party
moves before entry `k`, every honest party's move in the list standing for its move in entry `k` (`lifts_all`).
-/

@[expose] public section

namespace Core.Spec.AllWith

open Verity AllSim Properties.Spec.Loop

section Kinds

variable (specs : List Spec) (pp : (Spec.all specs).Params) (x : (Spec.all specs).Statement) (k : Nat)
  (device : Party → Nat → Capabilities) (P : Prover)

/-- Some honest party moves in an entry before `k` at `σ`, where an attester observes `o`. -/
def early (σ : State) (o : String → ByteArray) : Bool := (honest specs).any fun q => belowOf specs pp x k device q σ o

theorem plan_kind (σ : State) : (plan specs pp x k device P σ).kind =
    let turn := P (seenAt device σ :: σ.seen)
    let m := turn.move
    let e := early specs pp x k device σ turn.observed
    if real m && inEntry k m && (turn.first || !e) then Kind.forward
    else if e || (real m && (turn.first || beats k m)) then Kind.junk
    else Kind.low := rfl

theorem plan_turn (σ : State) : (plan specs pp x k device P σ).turn = P (seenAt device σ :: σ.seen) := rfl

theorem kind_forward (σ : State) (hpk : (plan specs pp x k device P σ).kind = .forward) :
    real (plan specs pp x k device P σ).turn.move = true ∧ inEntry k (plan specs pp x k device P σ).turn.move = true ∧
      ((plan specs pp x k device P σ).turn.first = true ∨
        early specs pp x k device σ (plan specs pp x k device P σ).turn.observed = false) := by
  rw [plan_kind] at hpk
  rw [plan_turn]
  simp only at hpk ⊢
  split at hpk
  · rename_i hc; simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true'] at hc; exact ⟨hc.1.1, hc.1.2, hc.2⟩
  · split at hpk <;> cases hpk

theorem kind_junk (σ : State) (hpk : (plan specs pp x k device P σ).kind = .junk) :
    ¬ (real (plan specs pp x k device P σ).turn.move = true ∧ inEntry k (plan specs pp x k device P σ).turn.move = true ∧
      ((plan specs pp x k device P σ).turn.first = true ∨
        early specs pp x k device σ (plan specs pp x k device P σ).turn.observed = false)) ∧
    (early specs pp x k device σ (plan specs pp x k device P σ).turn.observed = true ∨
      (real (plan specs pp x k device P σ).turn.move = true ∧
        ((plan specs pp x k device P σ).turn.first = true ∨ beats k (plan specs pp x k device P σ).turn.move = true))) := by
  rw [plan_kind] at hpk
  rw [plan_turn]
  simp only at hpk ⊢
  split at hpk
  · cases hpk
  · rename_i hc
    split at hpk
    · rename_i hc'
      simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true'] at hc hc'
      exact ⟨fun ⟨a, b, c⟩ => hc ⟨⟨a, b⟩, c⟩, hc'⟩
    · cases hpk

theorem kind_low (σ : State) (hpk : (plan specs pp x k device P σ).kind = .low) :
    early specs pp x k device σ (plan specs pp x k device P σ).turn.observed = false ∧
      (real (plan specs pp x k device P σ).turn.move = true →
        inEntry k (plan specs pp x k device P σ).turn.move = false ∧ (plan specs pp x k device P σ).turn.first = false ∧
          beats k (plan specs pp x k device P σ).turn.move = false) := by
  rw [plan_kind] at hpk
  rw [plan_turn]
  simp only at hpk ⊢
  split at hpk
  · cases hpk
  · rename_i hc
    split at hpk
    · cases hpk
    · rename_i hc'
      simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', not_or, not_and] at hc hc'
      refine ⟨by simpa using hc'.1, fun hr => ?_⟩
      have h1 := hc'.2 hr
      simp only [Bool.not_eq_true] at h1
      refine ⟨?_, h1.1, h1.2⟩
      by_contra hin
      simp only [Bool.not_eq_false] at hin
      exact (hc ⟨hr, hin⟩).2 (by simpa using hc'.1)

theorem early_false {σ : State} {o : String → ByteArray} (h : early specs pp x k device σ o = false) :
    ∀ q ∈ honest specs, belowOf specs pp x k device q σ o = false := by
  intro q hq
  unfold early at h
  simp only [List.any_eq_false] at h
  cases hb : belowOf specs pp x k device q σ o
  · rfl
  · exact absurd hb (h q hq)

theorem early_true {σ : State} {o : String → ByteArray} (h : early specs pp x k device σ o = true) :
    ∃ q ∈ honest specs, belowOf specs pp x k device q σ o = true := by
  unfold early at h
  simpa [List.any_eq_true] using h

end Kinds

theorem mem_honest {specs : List Spec} {q : Party} : q ∈ honest specs ↔ q ∈ (Spec.all specs).parties ∧ q ≠ .prover := by
  simp [honest]

theorem prover_not_honest (specs : List Spec) : Party.prover ∉ honest specs := by
  simp [honest]

section Steps

variable (specs : List Spec) (pp : (Spec.all specs).Params) (x : (Spec.all specs).Statement) (k : Nat)
  (device : Party → Nat → Capabilities)

/-- **The list's step as moves of its honest parties and the prover**, where the prover is among them. -/
theorem all_step (hP : Party.prover ∈ (Spec.all specs).parties) (g : Party → Move)
    (send : Party → String → Option String → ByteArray → Flock.V ByteArray) (f : Bool) (run : Run) :
    step send f ((Spec.all specs).parties.map fun p => (p, g p)) run =
      step send f (movesBy (honest specs) g (g .prover)) run := by
  refine step_congr_done (distinct_map _ _) (distinct_map _ _) (fun y _ => ?_) send f run
  change y ∈ (Spec.all specs).parties.map (fun p => (p, g p)) ↔ y ∈ movesBy _ _ _
  rw [mem_movesBy]
  rcases y with ⟨p, mv⟩
  simp only [List.mem_map, Prod.mk.injEq, mem_honest]
  constructor
  · rintro ⟨p', hp', rfl, rfl⟩
    by_cases hpp : p' = .prover
    · subst hpp; exact ⟨.inr rfl, by simp⟩
    · exact ⟨.inl ⟨hp', hpp⟩, by simp [hpp]⟩
  · rintro ⟨hp1, hp2⟩
    by_cases hpp : p = .prover
    · subst hpp; simp only [ite_true] at hp2; exact ⟨_, hP, rfl, hp2.symm⟩
    · simp only [hpp, ite_false] at hp2
      exact ⟨p, (hp1.resolve_right hpp).1, rfl, hp2.symm⟩

theorem allStep_eq (σ : State) (turn : Turn) (r : Party → Nat → Option ByteArray) :
    allStep specs pp x k device σ turn r =
      step (sendAt device σ turn) turn.first
        (movesBy (honest specs) (fun q => partyMove specs pp x k device q σ turn.observed (r q) (.wait none []))
          turn.move) σ.run := by
  unfold allStep movesBy
  congr 1
  rw [List.map_append]
  congr 1
  · refine List.map_congr_left fun q hq => ?_
    have : q ≠ .prover := fun h => prover_not_honest specs (h ▸ hq)
    simp [this]

end Steps

section Lifts

variable {specs : List Spec} {pp : (Spec.all specs).Params} {x : (Spec.all specs).Statement} {k : Nat}
  {device : Party → Nat → Capabilities} {S : Spec} {ppS : S.Params} {xS : S.Statement}
  (hk : (entries specs pp x)[k]? = some ⟨S, ppS, xS⟩) {σL σS : State}
  (hsh : shared σS.run.log = shared (σL.run.log.inside k))
  (hcount : σS.run.log.size + σS.run.waits = σL.run.log.size + σL.run.waits)
  (hkept : ∀ q ∈ S.parties, q ≠ .prover → ∀ id, Uses S ppS xS id → lookup σS.run.kept q id = lookup σL.run.kept q id)
  (har : ∀ q ∈ S.parties, q ≠ .prover → ∀ t, σS.arrival t q = σL.arrival t q)

include hk in
theorem k_lt_of : k < (entries specs pp x).length := by
  by_contra hc
  rw [List.getElem?_eq_none (by omega)] at hk
  cases hk

include hk in
theorem entries_k : (entries specs pp x)[k]'(k_lt_of hk) = ⟨S, ppS, xS⟩ := by
  have := hk
  rw [List.getElem?_eq_some_iff] at this
  exact this.2

/-- Party `q`'s move in entry `k`'s game at `σS`, with the randomness `r`, as the list's honest parties have it: none
where `q` is no party of entry `k`. -/
def entryAt (S : Spec) (ppS : S.Params) (xS : S.Statement) (device : Party → Nat → Capabilities) (σS : State) (turn : Turn)
    (r : Nat → Option ByteArray) (q : Party) : Move :=
  if S.parties.contains q then moveAt (fun p g => build S ppS p xS g) device σS turn r q else .done none

include hk hsh hcount hkept har in
/-- Entry `k`'s move of party `q` in the list's game is its move in the entry's game. -/
theorem entryK_eq {q : Party} (hq : q ≠ .prover) (turn : Turn) (r : Nat → Option ByteArray) :
    entryK specs pp x k device q σL turn (k_lt_of hk) r = entryAt S ppS xS device σS turn r q := by
  unfold entryK entryAt
  have he := entries_k hk
  simp only [he]
  by_cases hc : S.parties.contains q = true
  · have hm := List.contains_iff_mem.mp hc
    exact (entry_move_of device S ppS xS k σL σS hq hsh (har q hm hq) hcount (hkept q hm hq) r turn).trans
      (by simp [hm])
  · have hm : q ∉ S.parties := fun h => hc (List.contains_iff_mem.mpr h)
    unfold entryMoveOf
    simp [hm]

include hk hsh hcount hkept har in
/-- **Where no honest party moves before entry `k`**, each one's move in the list stands for its move in the entry's
game, where the entry's randomness is the list's for each party that flips in entry `k`, and the list's has the bytes
each party flips. -/
theorem lifts_all (turn : Turn) (hb : early specs pp x k device σL turn.observed = false)
    (ρL ρS : Party → Nat → Option ByteArray)
    (hρL : ∀ q ∈ honest specs, ∀ n, allMove specs pp x device q σL turn (fun _ => none) = .flip n → (ρL q n).isSome)
    (hρ : ∀ q ∈ honest specs, ∀ n, entryAt S ppS xS device σS turn (fun _ => none) q = .flip n → ρS q = ρL q) :
    ∀ q ∈ honest specs, Lifts k (entryAt S ppS xS device σS turn (ρS q) q)
      (allMove specs pp x device q σL turn (ρL q)) := by
  intro q hq
  have hqp : q ≠ .prover := fun h => prover_not_honest specs (h ▸ hq)
  have hbq := early_false specs pp x k device hb q hq
  have hkl := k_lt_of hk
  have hE := fun r => entryK_eq (device := device) hk hsh hcount hkept har hqp turn r
  have hr : ∀ n, entryK specs pp x k device q σL turn hkl (fun _ => none) = .flip n → (ρL q n).isSome := by
    intro n hn
    refine hρL q hq n ?_
    have LM := allMove_of specs pp x k device q hqp σL turn hkl (fun _ => none)
    refine LM.1 (.flip n) ?_
    rw [ahead, firstAt_k_of specs pp x k device q turn.observed σL hbq hkl (fun _ => none)
      (entryK specs pp x k device q σL turn hkl fun _ => none) (by rw [hn]; rfl)]
    simp [hn, Move.under]
  have hL := party_lift specs pp x k device q hqp σL turn hkl hbq (ρL q) hr
  rw [hE] at hL
  by_cases hf : ∃ n, entryAt S ppS xS device σS turn (fun _ => none) q = .flip n
  · obtain ⟨n, hn⟩ := hf
    rw [hρ q hq n hn]
    exact hL
  · push_neg at hf
    have hfK : ∀ n, entryK specs pp x k device q σL turn hkl (fun _ => none) ≠ .flip n :=
      fun n hn => hf n (by rw [← hE]; exact hn)
    have e1 : entryK specs pp x k device q σL turn hkl (ρS q) = entryK specs pp x k device q σL turn hkl (fun _ => none) :=
      entryMoveOf_at_rand device q turn.observed σL (ρS q) _ k hfK
    have e2 : entryK specs pp x k device q σL turn hkl (ρL q) = entryK specs pp x k device q σL turn hkl (fun _ => none) :=
      entryMoveOf_at_rand device q turn.observed σL (ρL q) _ k hfK
    rw [hE, hE] at e1 e2
    rw [e1, ← e2]
    exact hL

end Lifts

end Core.Spec.AllWith
