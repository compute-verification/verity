module

public import Proofs.Properties.Spec.Also
public import Proofs.Properties.Spec.Stated

/-!
# A stated spec's soundness from its spec's, at any error

Two games coupled by a relation of their states (`prob_couple`): where related states step on one randomness to
related states, or the first ends with the event only where the second does, the first has the event with
probability at most the second's.
-/

@[expose] public section

namespace Core.Spec

open Verity ListSim ListWith Properties.Spec.Loop
open scoped ENNReal

section Couple

/-- The step of the game of `alg` among `l` at `st` against `P`, with the randomness `r`. -/
abbrev stepOf {W : Type} (l : List Party) (alg : (p : Party) → p.Reads W → Algorithm) (device : Party → Nat → Device)
    (P : Prover) (st : State) (r : Party → Nat → Option ByteArray) : Run ⊕ Run :=
  step (sendAt device st (P.turn device st)) (P.turn device st).first
    (l.map fun p => (p, moveAt alg device st (P.turn device st) (r p) p)) st.run

theorem avg_flip_le {n₁ n₂ : Nat} (h : n₁ = n₂) (f g : ByteArray → ℝ≥0∞) (hfg : ∀ b, f b ≤ g b) :
    Game.avg (fun c : Flip n₁ => f c.bytes) ≤ Game.avg (fun c : Flip n₂ => g c.bytes) := by
  subst h
  exact Game.avg_mono fun c => hfg c.bytes

variable {W₁ W₂ : Type} (l : List Party) (alg₁ : (p : Party) → p.Reads W₁ → Algorithm)
  (alg₂ : (p : Party) → p.Reads W₂ → Algorithm) (device : Party → Nat → Device) (P₁ P₂ : Prover)
  (Ev₁ Ev₂ : Run → Prop) (J : State → State → Prop)

/-- **Two games coupled by a relation of their states**: where at related states the honest parties of the two flip as
many bytes and so do the two provers, and on every randomness the first's step ends with the event only where the
second's does, and goes on only where the second's goes on to related states, the first game has the event with
probability at most the second has it. -/
theorem prob_couple
    (hret : ∀ σ₁ σ₂, J σ₁ σ₂ → ¬ Ev₁ σ₁.run)
    (hflip : ∀ σ₁ σ₂, J σ₁ σ₂ → ∀ p, flipSize (moveAt alg₁ device σ₁ (P₁.turn device σ₁) (fun _ => none) p) =
      flipSize (moveAt alg₂ device σ₂ (P₂.turn device σ₂) (fun _ => none) p))
    (hcoin : ∀ σ₁ σ₂, J σ₁ σ₂ → (P₁.turn device σ₁).flip = (P₂.turn device σ₂).flip)
    (hend : ∀ σ₁ σ₂, J σ₁ σ₂ → ∀ r R₁, stepOf l alg₁ device P₁ σ₁ r = .inl R₁ → Ev₁ R₁ →
      ∃ R₂, stepOf l alg₂ device P₂ σ₂ r = .inl R₂ ∧ Ev₂ R₂)
    (hgo : ∀ σ₁ σ₂, J σ₁ σ₂ → ∀ r R₁, stepOf l alg₁ device P₁ σ₁ r = .inr R₁ →
      ∃ R₂, stepOf l alg₂ device P₂ σ₂ r = .inr R₂ ∧
        ∀ c, J (nextOf device σ₁ (P₁.turn device σ₁) R₁ c) (nextOf device σ₂ (P₂.turn device σ₂) R₂ c)) :
    ∀ fuel σ₁ σ₂, J σ₁ σ₂ → Game.prob Ev₁ (gameOf l alg₁ device fuel σ₁) (playOf l alg₁ device P₁ fuel σ₁) ≤
      Game.prob Ev₂ (gameOf l alg₂ device fuel σ₂) (playOf l alg₂ device P₂ fuel σ₂)
  | 0, σ₁, σ₂, hJ => by simp [gameOf, playOf, Game.prob, hret σ₁ σ₂ hJ]
  | fuel + 1, σ₁, σ₂, hJ => by
    rw [prob_step, prob_step, flipsAvg_sizes, flipsAvg_sizes]
    have hsz : (fun p => flipSize (moveAt alg₁ device σ₁ (P₁.turn device σ₁) (fun _ => none) p)) =
        fun p => flipSize (moveAt alg₂ device σ₂ (P₂.turn device σ₂) (fun _ => none) p) :=
      funext (hflip σ₁ σ₂ hJ)
    rw [hsz]
    refine sizesAvg_mono _ _ _ _ _ fun r => ?_
    have hl := hend σ₁ σ₂ hJ r
    have hr := hgo σ₁ σ₂ hJ r
    simp only [stepOf] at hl hr
    generalize step (sendAt device σ₁ (P₁.turn device σ₁)) (P₁.turn device σ₁).first
      (l.map fun p => (p, moveAt alg₁ device σ₁ (P₁.turn device σ₁) (r p) p)) σ₁.run = o₁ at hl hr
    cases o₁ with
    | inl R₁ =>
      by_cases hE : Ev₁ R₁
      · obtain ⟨R₂, h2, hE2⟩ := hl R₁ rfl hE
        rw [h2]
        simp [afterVal, Game.prob, hE, hE2]
      · simp [afterVal, Game.prob, hE]
    | inr R₁ =>
      obtain ⟨R₂, h2, hJ'⟩ := hr R₁ rfl
      rw [h2]
      simp only [afterVal]
      exact avg_flip_le (hcoin σ₁ σ₂ hJ)
        (fun b => Game.prob Ev₁ (gameOf l alg₁ device fuel (nextOf device σ₁ (P₁.turn device σ₁) R₁ b))
          (playOf l alg₁ device P₁ fuel (nextOf device σ₁ (P₁.turn device σ₁) R₁ b)))
        (fun b => Game.prob Ev₂ (gameOf l alg₂ device fuel (nextOf device σ₂ (P₂.turn device σ₂) R₂ b))
          (playOf l alg₂ device P₂ fuel (nextOf device σ₂ (P₂.turn device σ₂) R₂ b)))
        fun b => prob_couple hret hflip hcoin hend hgo fuel _ _ (hJ' b)

end Couple

section Swap

/-- A path with the runs at places 0 and 1 swapped: the run of `S` at place 1 of the stated spec's order is the run at
place 0 of the list's. -/
def sw : Path → Path
  | 0 :: r => 1 :: r
  | 1 :: r => 0 :: r
  | r => r

/-- An entry with its path swapped. -/
abbrev swE (e : Entry) : Entry := { e with run := sw e.run }

/-- A move with its path swapped. -/
def swM : Move → Move
  | .send r place receivers bytes spec program kept => .send (sw r) place receivers bytes spec program kept
  | .output r place result => .output (sw r) place result
  | .abort r place reason => .abort (sw r) place reason
  | m => m

theorem sw_sw (r : Path) : sw (sw r) = r := by
  rcases r with _ | ⟨_ | _ | a, r⟩ <;> rfl

theorem swE_swE (e : Entry) : swE (swE e) = e := by
  simp [swE, sw_sw]

theorem sw_nil {r : Path} : sw r = [] ↔ r = [] := by
  rcases r with _ | ⟨_ | _ | a, r⟩ <;> simp [sw]

theorem into_sw0 (e : Entry) :
    (match (swE e).run with
      | first :: rest => if first == 0 then some { swE e with run := rest } else none
      | [] => none) =
    (match e.run with
      | first :: rest => if first == 1 then some { e with run := rest } else none
      | [] => none) := by
  obtain ⟨r, _, _, _, _, _⟩ := e
  rcases r with _ | ⟨_ | _ | a, r⟩ <;> simp [sw]

theorem inside_sw (M : Log) : Log.inside (M.map swE) 0 = M.inside 1 := by
  apply Array.ext'
  simp only [Log.inside, Array.toList_filterMap, Array.toList_map, List.filterMap_map]
  exact List.filterMap_congr fun e _ => into_sw0 e

theorem outside_sw (M : Log) : Log.outside (M.map swE) 0 = (M.outside 1).map swE := by
  apply Array.ext'
  simp only [Log.outside, Array.toList_filter, Array.toList_map, List.filter_map]
  congr 1
  apply List.filter_congr
  intro e _
  obtain ⟨r, _, _, _, _, _⟩ := e
  rcases r with _ | ⟨_ | _ | a, r⟩ <;> simp [sw, bne] <;> omega

theorem of_sw (M : Log) (q : Party) : Log.of (M.map swE) q = (M.of q).map swE := by
  apply Array.ext'
  simp only [Log.of, Array.toList_filter, Array.toList_map, List.filter_map]
  rfl

theorem find_sw (M : Log) (p : Entry → Bool) (hp : ∀ e, p (swE e) = p e) :
    (M.map swE).find? p = (M.find? p).map swE := by
  rw [Array.find?_map, show p ∘ swE = p from funext hp]

theorem real_swM (m : Move) : real (swM m) = real m := by
  cases m <;> rfl

theorem swM_under0 (m : Move) : swM (m.under 0) = m.under 1 := by
  cases m <;> rfl

end Swap

section Verifier

/-- **The verifier's last move in the stated spec beside the list's**: both its output at the round after the run of
`S`, the stated spec's result accepting only where the list's does. -/
def LastRel (a b : Move) : Prop :=
  ∃ r r' : Flock.V Unit, a = .output [] 2 r' ∧ b = .output [] 1 r ∧ (r' = .ok () → r = .ok ())

/-- The verifier's moves in the two games: one move of the run of `S`, at place 1 and at place 0, or its last move
(`LastRel`). -/
def VRel (a b : Move) : Prop := (∃ i : Move, a = i.under 1 ∧ b = i.under 0) ∨ LastRel a b

theorem extract_one (h : Held) (hs : h.size = 1) (b : Option Stamped) :
    (h.push b).extract 1 (h.push b).size = #[].push b := by
  apply Array.ext'
  simp [Array.toList_extract, hs]

theorem lastMove_rel (d : Device) (id lid : String) (M : Log) (h : Held) (hs : h.size = 1) (b : Option Stamped)
    (hno : ∀ e ∈ M, e.run = [] → e.sender ≠ .verifier) :
    LastRel (lastMove .verifier d id (checkAt 1) M (h.push b))
      (lastMove .verifier d lid (fun view => if view.held.accepts then pure () else throw LIST) (M.map swE)
        (#[].push b)) := by
  have hn1 : M.find? (fun e => e.run.isEmpty && e.place == (h.push b).size && e.sender == .verifier &&
      e.receivers.isEmpty) = none := by
    rw [Array.find?_eq_none]
    intro e he
    have := hno e he
    cases hr : e.run.isEmpty
    · simp
    · have : e.sender ≠ .verifier := hno e he (List.isEmpty_iff.mp hr)
      simp [this]
  have hn2 : (M.map swE).find? (fun e => e.run.isEmpty && e.place == (#[].push b : Held).size &&
      e.sender == .verifier && e.receivers.isEmpty) = none := by
    rw [Array.find?_eq_none]
    intro e he
    obtain ⟨e', he', rfl⟩ := Array.mem_map.mp he
    cases hr : e'.run.isEmpty
    · have hr' : (sw e'.run).isEmpty = false := by
        cases h0 : sw e'.run with
        | nil => rw [sw_nil.mp h0] at hr; cases hr
        | cons _ _ => rfl
      simp [hr']
    · have : e'.sender ≠ .verifier := hno e' he' (List.isEmpty_iff.mp hr)
      simp [this]
  have hstray := find_sw M (fun e => e.sender != .verifier) (fun _ => rfl)
  unfold lastMove
  simp only [bne_self_eq_false, Bool.false_eq_true, ite_false, hn1, hn2, hstray]
  have hsz : (h.push b).size = 2 := by simp [hs]
  refine ⟨_, _, by rw [hsz], rfl, fun hok => ?_⟩
  cases hf : M.find? (fun e => e.sender != .verifier) with
  | some stray => simp [hf, throw, throwThe, MonadExceptOf.throw] at hok
  | none =>
    simp only [hf, Option.map_none] at hok ⊢
    simp only [checkAt, extract_one h hs b] at hok
    split at hok
    · simp [throw, throwThe, MonadExceptOf.throw] at hok
    · split at hok
      · next hacc =>
        rw [hacc]
        rfl
      · simp [throw, throwThe, MonadExceptOf.throw] at hok

/-- The list's check of its last round. -/
abbrev listCheck : View Unit → Flock.V Unit := fun view => if view.held.accepts then pure () else throw LIST

theorem list_one_walk (S : Spec) (pp : S.Params) (x : S.Statement) (M : Log) (d : Device) :
    build (Spec.list [S]) ((pp, ()) : (Spec.list [S]).Params) .verifier ((x, ()) : (Spec.list [S]).Statement) () M d =
      match innerOf d S.id S.parties (S.order pp x) (M.inside 0) with
      | .done bit => lastMove .verifier d (Spec.list [S]).id listCheck (M.outside 0) (#[].push bit)
      | .wait wake senders => .wait wake senders
      | move => move.under 0 := by
  simp only [build, Spec.list, Specs.runs, Spec.run]
  rw [walk_run]
  simp only [Array.size_empty]
  generalize innerOf d S.id S.parties (S.order pp x) (M.inside 0) = m
  cases m <;> simp only [walk_last] <;> rfl

theorem stated_one_walk (S : Spec) (id : String) (pp : S.Params) (x : S.Statement) (L : Log) (h : Held) (d : Device)
    (hs : h.size = 1) :
    runAt S id pp d x 1 L h =
      match innerOf d S.id S.parties (S.order pp x) (L.inside 1) with
      | .done bit => lastMove .verifier d id (checkAt 1) (L.outside 1) (h.push bit)
      | .wait wake senders => .wait wake senders
      | move => move.under 1 := by
  simp only [runAt, Spec.run]
  rw [walk_run, hs]
  generalize innerOf d S.id S.parties (S.order pp x) (L.inside 1) = m
  cases m <;> simp only [walk_last] <;> rfl

/-- **The stated verifier's move in the run of `S` beside the list's**, where the list's verifier holds what the
stated one has left after the first message, with its paths swapped, and holds no entry of the run itself of its own. -/
theorem verifier_rel (S : Spec) (id : String) (pp : S.Params) (x : S.Statement) (L : Log) (h : Held) (d : Device)
    (hs : h.size = 1) (hno : ∀ e ∈ L, e.run = [] → e.sender ≠ .verifier) :
    VRel (runAt S id pp d x 1 L h)
      (build (Spec.list [S]) ((pp, ()) : (Spec.list [S]).Params) .verifier ((x, ()) : (Spec.list [S]).Statement) ()
        (L.map swE) d) := by
  rw [stated_one_walk S id pp x L h d hs, list_one_walk, inside_sw, outside_sw]
  generalize innerOf d S.id S.parties (S.order pp x) (L.inside 1) = m
  cases m with
  | done bit =>
    exact Or.inr (lastMove_rel d id _ (L.outside 1) h hs bit fun e he => hno e (Array.mem_filter.mp he).1)
  | wait w s => exact Or.inl ⟨.wait w s, rfl, rfl⟩
  | flip => exact Or.inl ⟨_, rfl, rfl⟩
  | send => exact Or.inl ⟨_, rfl, rfl⟩
  | output => exact Or.inl ⟨_, rfl, rfl⟩
  | abort => exact Or.inl ⟨_, rfl, rfl⟩

end Verifier

section Pick

/-- The move a step of the verifier and the prover makes, where the verifier moves `a`, the prover `m`, and the prover
asks to move first where `f`. -/
def pick2 (f : Bool) (a m : Move) : Option (Party × Move) :=
  if f && real m then some (.prover, m)
  else if real a && real m then (if m.position < a.position then some (.prover, m) else some (.verifier, a))
  else if real a then some (.verifier, a)
  else if real m then some (.prover, m)
  else none

theorem pickOf_two (f : Bool) (a m : Move) : pickOf f [(.verifier, a), (.prover, m)] = pick2 f a m := by
  cases f <;> cases a <;> cases m <;>
    simp [pickOf, firstMove, pickNext, pick2, real, Party.ahead]

/-- The positions before every move of the run of `S` at place 1 and every last move: inside the run at place 0, or
the run itself's message at place 1. -/
def lpos : List Nat → Bool
  | 0 :: _ => true
  | [1] => true
  | _ => false

/-- A real move the prover makes at a position `lpos` takes. -/
def least (m : Move) : Bool := real m && lpos m.position

/-- A position with its path swapped. -/
def swP : List Nat → List Nat
  | [a] => [a]
  | p => sw p

theorem position_swM (m : Move) : (swM m).position = swP m.position := by
  rcases m with ⟨_ | ⟨_ | _ | j, run⟩, place⟩ | ⟨_ | ⟨_ | _ | j, run⟩, place⟩ | ⟨_ | ⟨_ | _ | j, run⟩, place⟩ | _ | _ | _ <;>
    simp [swM, sw, swP, Move.position]

/-- **A prover's move that is not `least` keeps its order against the run of `S` once its path is swapped.** -/
theorem lt_inner_iff {m i : Move} (hm : real m = true) (hl : least m = false) (hi : real i = true) :
    m.position < (i.under 1).position ↔ (swM m).position < (i.under 0).position := by
  rw [position_under i 1 hi, position_under i 0 hi, position_swM]
  have hne := position_ne_nil i hi
  have hne' := position_ne_nil m hm
  generalize i.position = q at hne ⊢
  have hl' : lpos m.position = false := by simpa [least, hm] using hl
  generalize m.position = p at hl' hne' ⊢
  rcases p with _ | ⟨_ | _ | j, r⟩
  · exact absurd rfl hne'
  · simp [lpos] at hl'
  · rcases r with _ | ⟨c, r⟩
    · simp [lpos] at hl'
    · simp [swP, sw, List.cons_lt_cons_iff]
  · rcases r with _ | ⟨c, r⟩ <;> simp [swP, sw, List.cons_lt_cons_iff]

theorem lt_last_iff {m : Move} (hm : real m = true) (hl : least m = false) :
    m.position < [2] ↔ (swM m).position < [1] := by
  rw [position_swM]
  have hl' : lpos m.position = false := by simpa [least, hm] using hl
  have hne := position_ne_nil m hm
  generalize m.position = p at hl' hne ⊢
  rcases p with _ | ⟨_ | _ | j, r⟩
  · exact absurd rfl hne
  · simp [lpos] at hl'
  · rcases r with _ | ⟨c, r⟩
    · simp [lpos] at hl'
    · simp [swP, sw, List.cons_lt_cons_iff]
  · rcases r with _ | ⟨c, r⟩ <;> simp [swP, sw, List.cons_lt_cons_iff] <;> omega

theorem least_lt_inner {m i : Move} (hl : least m = true) (hi : real i = true) :
    m.position < (i.under 1).position := by
  rw [position_under i 1 hi]
  have hne := position_ne_nil i hi
  generalize i.position = q at hne ⊢
  have hl' : lpos m.position = true := by
    simp only [least, Bool.and_eq_true] at hl
    exact hl.2
  generalize m.position = p at hl'
  rcases p with _ | ⟨_ | _ | j, r⟩
  · simp [lpos] at hl'
  · simp [List.cons_lt_cons_iff]
  · rcases r with _ | ⟨c, r⟩
    · rcases q with _ | ⟨c, q⟩
      · exact absurd rfl hne
      · simp [List.cons_lt_cons_iff]
    · simp [lpos] at hl'
  · simp [lpos] at hl'

theorem least_lt_last {m : Move} (hl : least m = true) : m.position < [2] := by
  have hl' : lpos m.position = true := by
    simp only [least, Bool.and_eq_true] at hl
    exact hl.2
  generalize m.position = p at hl'
  rcases p with _ | ⟨_ | _ | j, r⟩
  · simp [lpos] at hl'
  · simp [List.cons_lt_cons_iff]
  · rcases r with _ | ⟨c, r⟩
    · decide
    · simp [lpos] at hl'
  · simp [lpos] at hl'

end Pick

section Step

/-- A step of the stated spec's run beside the list's that goes on: both push one entry, the list's with its path
swapped, and store the same, or both wait. -/
def Next (runT runL RT RL : Run) : Prop :=
  RT.bit = runT.bit ∧ RL.bit = runL.bit ∧
  ((∃ e t, RT.log = runT.log.push e ∧ RL.log = runL.log.push (swE e) ∧ RT.waits = runT.waits ∧
      RL.waits = runL.waits ∧ RT.kept = t ++ runT.kept ∧ RL.kept = t ++ runL.kept ∧
      (e.run = [] → e.sender = .prover)) ∨
    (RT.log = runT.log ∧ RL.log = runL.log ∧ RT.waits = runT.waits + 1 ∧ RL.waits = runL.waits + 1 ∧
      RT.kept = runT.kept ∧ RL.kept = runL.kept))

/-- **The two steps**: where the stated spec's goes on, the list's goes on beside it (`Next`); where it ends with bit
1, the list's ends with bit 1, each pushing an entry of the run itself. -/
def Out (runT runL : Run) (oT oL : Run ⊕ Run) : Prop :=
  (∀ RT, oT = .inr RT → ∃ RL, oL = .inr RL ∧ Next runT runL RT RL) ∧
  (∀ RT, oT = .inl RT → RT.bit = true → ∃ RL, oL = .inl RL ∧ RL.bit = true ∧
    ∃ eT eL, RT.log = runT.log.push eT ∧ RL.log = runL.log.push eL ∧ eT.run = [] ∧ eL.run = [])

theorem kept_cons (kept : Bool) (x : Party × String × ByteArray) (l : List (Party × String × ByteArray)) :
    (if kept then x :: l else l) = (if kept then [x] else []) ++ l := by
  cases kept <;> rfl

variable (send : Party → String → Option String → ByteArray → Flock.V ByteArray) (runT runL : Run)
  (hc : runT.log.size + runT.waits = runL.log.size + runL.waits) (hbit : runT.bit = false)
include hc hbit

theorem out_prover {fT fL : Bool} {LT LL : List (Party × Move)} {pm : Move} (hr : real pm = true)
    (hT : pickOf fT LT = some (.prover, pm)) (hL : pickOf fL LL = some (.prover, swM pm)) :
    Out runT runL (step send fT LT runT) (step send fL LL runL) := by
  unfold step Out
  rw [hT, hL]
  rcases pm with ⟨r, place, rc, bytes, spec, pg, kept⟩ | ⟨r, place, res⟩ | ⟨r, place, why⟩ | _ | _ | _
  · simp only [swM]
    cases hs : send .prover spec pg bytes with
    | ok sent =>
      refine ⟨fun RT h => ?_, fun RT h _ => (by cases h)⟩
      cases h
      refine ⟨_, rfl, rfl, rfl, Or.inl ⟨⟨r, place, .prover, rc, sent, runT.log.size + runT.waits⟩,
        if kept then [(.prover, spec, sent)] else [], rfl, ?_, rfl, rfl, kept_cons _ _ _, kept_cons _ _ _,
        fun _ => rfl⟩⟩
      simp only [hc]
    | error why =>
      exact ⟨fun RT h => (by cases h), fun RT h hb => (by cases h; simp [hbit] at hb)⟩
  · exact ⟨fun RT h => (by cases h), fun RT h hb => (by cases h; simp [hbit] at hb)⟩
  · exact ⟨fun RT h => (by cases h), fun RT h hb => (by cases h; simp [hbit] at hb)⟩
  all_goals simp [real] at hr

theorem out_inner {fT fL : Bool} {LT LL : List (Party × Move)} {i : Move} (hr : real i = true)
    (hT : pickOf fT LT = some (.verifier, i.under 1)) (hL : pickOf fL LL = some (.verifier, i.under 0)) :
    Out runT runL (step send fT LT runT) (step send fL LL runL) := by
  unfold step Out
  rw [hT, hL]
  rcases i with ⟨r, place, rc, bytes, spec, pg, kept⟩ | ⟨r, place, res⟩ | ⟨r, place, why⟩ | _ | _ | _
  · simp only [Move.under]
    cases hs : send .verifier spec pg bytes with
    | ok sent =>
      refine ⟨fun RT h => ?_, fun RT h _ => (by cases h)⟩
      cases h
      refine ⟨_, rfl, rfl, rfl, Or.inl ⟨⟨1 :: r, place, .verifier, rc, sent, runT.log.size + runT.waits⟩,
        if kept then [(.verifier, spec, sent)] else [], rfl, ?_, rfl, rfl, kept_cons _ _ _, kept_cons _ _ _,
        fun h => by cases h⟩⟩
      simp only [hc, swE, sw]
    | error why =>
      exact ⟨fun RT h => (by cases h), fun RT h hb => (by cases h; simp [hbit] at hb)⟩
  · simp only [Move.under, List.isEmpty_cons, Bool.false_eq_true, ite_false]
    refine ⟨fun RT h => ?_, fun RT h _ => (by cases h)⟩
    cases h
    refine ⟨_, rfl, rfl, rfl, Or.inl ⟨⟨1 :: r, place, .verifier, [], if res.isOk then ACCEPT else REJECT,
      runT.log.size + runT.waits⟩, [], rfl, ?_, rfl, rfl, rfl, rfl, fun h => by cases h⟩⟩
    simp only [hc, swE, sw]
  · exact ⟨fun RT h => (by cases h), fun RT h hb => (by cases h; simp [hbit] at hb)⟩
  all_goals simp [real] at hr

theorem out_last {fT fL : Bool} {LT LL : List (Party × Move)} {r r' : Flock.V Unit} (hok : r' = .ok () → r = .ok ())
    (hT : pickOf fT LT = some (.verifier, .output [] 2 r')) (hL : pickOf fL LL = some (.verifier, .output [] 1 r)) :
    Out runT runL (step send fT LT runT) (step send fL LL runL) := by
  unfold step Out
  rw [hT, hL]
  simp only [List.isEmpty_nil, ite_true]
  refine ⟨fun RT h => (by cases h), fun RT h hb => ?_⟩
  cases h
  have hr' : r' = .ok () := by
    cases r' with
    | ok u => rfl
    | error e => simp [Except.isOk, Except.toBool] at hb
  refine ⟨_, rfl, by simp [hok hr', Except.isOk, Except.toBool], _, _, rfl, rfl, rfl, rfl⟩

theorem out_none {fT fL : Bool} {L : List (Party × Move)} (hT : pickOf fT L = none) (hL : pickOf fL L = none) :
    Out runT runL (step send fT L runT) (step send fL L runL) := by
  unfold step Out
  rw [hT, hL]
  simp only
  split
  · refine ⟨fun RT h => ?_, fun RT h _ => (by cases h)⟩
    cases h
    exact ⟨_, rfl, rfl, rfl, Or.inr ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩⟩
  · exact ⟨fun RT h => (by cases h), fun RT h hb => (by cases h; simp [hbit] at hb)⟩

omit hc hbit

theorem under_not_real {m : Move} (h : real m = false) (k : Nat) : m.under k = m := by
  cases m <;> simp_all [real, Move.under]

theorem swM_not_real {m : Move} (h : real m = false) : swM m = m := by
  cases m <;> simp_all [real, swM]

theorem pick2_first {f : Bool} {a m : Move} (h : (f && real m) = true) : pick2 f a m = some (.prover, m) := by
  simp [pick2, h]

theorem pick2_rest {f : Bool} {a m : Move} (h : (f && real m) = false) :
    pick2 f a m = if real a && real m then (if m.position < a.position then some (.prover, m) else some (.verifier, a))
      else if real a then some (.verifier, a) else if real m then some (.prover, m) else none := by
  simp [pick2, h]

include hc hbit

/-- **A step of the verifier and the prover in the stated spec's run, beside the list's**: where the verifier's moves
are related (`VRel`), and the list prover's move is the stated one's with its path swapped, first where the stated one
asks to be or its move is `least`. -/
theorem step_two (f : Bool) (a b pm : Move) (hab : VRel a b) :
    Out runT runL (step send f [(.verifier, a), (.prover, pm)] runT)
      (step send (f || least pm) [(.verifier, b), (.prover, swM pm)] runL) := by
  have hT := pickOf_two f a pm
  have hL := pickOf_two (f || least pm) b (swM pm)
  have hrs := real_swM pm
  by_cases hpf : (f && real pm) = true
  · have hpf' : ((f || least pm) && real (swM pm)) = true := by
      simp only [Bool.and_eq_true, Bool.or_eq_true] at hpf ⊢
      exact ⟨Or.inl hpf.1, hrs.trans hpf.2⟩
    rw [pick2_first hpf] at hT
    rw [pick2_first hpf'] at hL
    exact out_prover send runT runL hc hbit (by simp_all) hT hL
  · have hpf0 : (f && real pm) = false := by simpa using hpf
    rw [pick2_rest hpf0] at hT
    rcases hab with ⟨i, rfl, rfl⟩ | ⟨r, r', rfl, rfl, hok⟩
    · cases hri : real i <;> cases hrp : real pm
      · simp only [real_under, hri, hrp, Bool.and_false, ite_false, Bool.false_eq_true] at hT
        rw [swM_not_real hrp, under_not_real hri] at hL ⊢
        rw [under_not_real hri] at hT ⊢
        have hL' : pickOf (f || least pm) [(.verifier, i), (.prover, pm)] = none := by
          rw [hL]
          simp [pick2, hri, hrp]
        exact out_none send runT runL hc hbit hT hL'
      · simp only [real_under, hri, hrp, Bool.and_true, Bool.false_and, ite_false, Bool.false_eq_true, ite_true] at hT
        have hL' : pick2 (f || least pm) (i.under 0) (swM pm) = some (.prover, swM pm) := by
          simp [pick2, real_under, hri, hrs, hrp]
        rw [hL'] at hL
        exact out_prover send runT runL hc hbit hrp hT hL
      · simp only [real_under, hri, hrp, Bool.and_false, ite_false, Bool.false_eq_true, ite_true] at hT
        have hL' : pick2 (f || least pm) (i.under 0) (swM pm) = some (.verifier, i.under 0) := by
          simp [pick2, real_under, hri, hrs, hrp]
        rw [hL'] at hL
        exact out_inner send runT runL hc hbit hri hT hL
      · simp only [real_under, hri, hrp, Bool.and_self, ite_true] at hT
        by_cases hlt : pm.position < (i.under 1).position
        · rw [ite_cond_eq_true _ _ (eq_true hlt)] at hT
          have hL' : pick2 (f || least pm) (i.under 0) (swM pm) = some (.prover, swM pm) := by
            cases hle : least pm
            · have : (swM pm).position < (i.under 0).position := (lt_inner_iff hrp hle hri).mp hlt
              simp [pick2, real_under, hri, hrs, hrp, this]
            · simp [pick2, hrs, hrp, hle]
          rw [hL'] at hL
          exact out_prover send runT runL hc hbit hrp hT hL
        · rw [ite_cond_eq_false _ _ (eq_false hlt)] at hT
          have hle : least pm = false := by
            cases hle : least pm
            · rfl
            · exact absurd (least_lt_inner hle hri) hlt
          have : ¬ (swM pm).position < (i.under 0).position := fun h => hlt ((lt_inner_iff hrp hle hri).mpr h)
          have hL' : pick2 (f || least pm) (i.under 0) (swM pm) = some (.verifier, i.under 0) := by
            have hf : f = false := by simpa [hrp] using hpf0
            simp [pick2, real_under, hri, hrs, hrp, hle, hf, this]
          rw [hL'] at hL
          exact out_inner send runT runL hc hbit hri hT hL
    · have hra : real (Move.output [] 2 r') = true := rfl
      have hrb : real (Move.output [] 1 r) = true := rfl
      cases hrp : real pm
      · simp only [hra, hrp, Bool.and_false, ite_false, Bool.false_eq_true, ite_true] at hT
        have hL' : pick2 (f || least pm) (.output [] 1 r) (swM pm) = some (.verifier, .output [] 1 r) := by
          simp [pick2, hrb, hrs, hrp]
        rw [hL'] at hL
        exact out_last send runT runL hc hbit hok hT hL
      · simp only [hra, hrp, Bool.and_self, ite_true] at hT
        have hp2 : (Move.output [] 2 r').position = [2] := rfl
        have hp1 : (Move.output [] 1 r).position = [1] := rfl
        by_cases hlt : pm.position < [2]
        · rw [hp2, ite_cond_eq_true _ _ (eq_true hlt)] at hT
          have hL' : pick2 (f || least pm) (.output [] 1 r) (swM pm) = some (.prover, swM pm) := by
            cases hle : least pm
            · have : (swM pm).position < [1] := (lt_last_iff hrp hle).mp hlt
              simp [pick2, hrs, hrp, hp1, this]
            · simp [pick2, hrs, hrp, hle]
          rw [hL'] at hL
          exact out_prover send runT runL hc hbit hrp hT hL
        · rw [hp2, ite_cond_eq_false _ _ (eq_false hlt)] at hT
          have hle : least pm = false := by
            cases hle : least pm
            · rfl
            · exact absurd (least_lt_last hle) hlt
          have : ¬ (swM pm).position < [1] := fun h => hlt ((lt_last_iff hrp hle).mpr h)
          have hL' : pick2 (f || least pm) (.output [] 1 r) (swM pm) = some (.verifier, .output [] 1 r) := by
            have hf : f = false := by simpa [hrp] using hpf0
            simp [pick2, hrs, hrp, hle, hf, hp1, this, hrb]
          rw [hL'] at hL
          exact out_last send runT runL hc hbit hok hT hL

end Step

end Core.Spec
