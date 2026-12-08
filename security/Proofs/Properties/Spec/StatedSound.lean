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

theorem sizesAvg_congr (sz₁ sz₂ : Party → Option Nat) :
    ∀ (ps : List Party), (∀ p ∈ ps, sz₁ p = sz₂ p) → ∀ r F, sizesAvg sz₁ ps r F = sizesAvg sz₂ ps r F
  | [], _, _, _ => rfl
  | p :: ps, h, r, F => by
    simp only [sizesAvg, h p (by simp)]
    split
    · exact congrArg Game.avg (funext fun c => sizesAvg_congr sz₁ sz₂ ps (fun q hq => h q (by simp [hq])) _ F)
    · exact sizesAvg_congr sz₁ sz₂ ps (fun q hq => h q (by simp [hq])) _ F

variable {W₁ W₂ : Type} (l : List Party) (alg₁ : (p : Party) → p.Reads W₁ → Algorithm)
  (alg₂ : (p : Party) → p.Reads W₂ → Algorithm) (device : Party → Nat → Device) (P₁ P₂ : Prover)
  (Ev₁ Ev₂ : Run → Prop) (J : State → State → Prop)

/-- **Two games coupled by a relation of their states**: where at related states the honest parties of the two flip as
many bytes and so do the two provers, and on every randomness the first's step ends with the event only where the
second's does, and goes on only where the second's goes on to related states, the first game has the event with
probability at most the second has it. -/
theorem prob_couple
    (hret : ∀ σ₁ σ₂, J σ₁ σ₂ → ¬ Ev₁ σ₁.run)
    (hflip : ∀ σ₁ σ₂, J σ₁ σ₂ → ∀ p ∈ l, flipSize (moveAt alg₁ device σ₁ (P₁.turn device σ₁) (fun _ => none) p) =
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
    rw [sizesAvg_congr _ (fun p => flipSize (moveAt alg₂ device σ₂ (P₂.turn device σ₂) (fun _ => none) p)) _
      (fun p hp => hflip σ₁ σ₂ hJ p (List.mem_of_mem_filter hp |> List.mem_eraseDups.mp))]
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

theorem flipsAvg_le (move : Party → (Nat → Option ByteArray) → Move) (ps : List Party) (r : Party → Nat → Option ByteArray)
    (F : (Party → Nat → Option ByteArray) → ℝ≥0∞) (δ : ℝ≥0∞) (h : ∀ ρ, F ρ ≤ δ) : flipsAvg move ps r F ≤ δ := by
  rw [flipsAvg_sizes]
  exact (sizesAvg_mono _ ps r F (fun _ => δ) h).trans (sizesAvg_const _ ps r δ).le

variable {W : Type} (alg : (p : Party) → p.Reads W → Algorithm)

/-- **The game conditioned on the first state at which `stop` holds, along an invariant**: `prob_gameOf_le` where
the hypotheses need hold only at states of the invariant `Inv`, which every step that goes on before `stop` keeps. -/
theorem prob_gameOf_le_inv (P : Prover) (Inv stop : State → Prop) (Ev : Run → Prop) (δ : ℝ≥0∞)
    (hstop : ∀ fuel st, Inv st → stop st →
      Game.prob Ev (gameOf l alg device fuel st) (playOf l alg device P fuel st) ≤ δ)
    (hrun : ∀ st, Inv st → ¬ stop st → ¬ Ev st.run)
    (hend : ∀ st r R, Inv st → ¬ stop st → stepOf l alg device P st r = .inl R → ¬ Ev R)
    (hgo : ∀ st r R, Inv st → ¬ stop st → stepOf l alg device P st r = .inr R →
      ∀ c, Inv (nextOf device st (P.turn device st) R c)) :
    ∀ fuel st, Inv st → Game.prob Ev (gameOf l alg device fuel st) (playOf l alg device P fuel st) ≤ δ
  | 0, st, hI => by
    by_cases hs : stop st
    · exact hstop 0 st hI hs
    · simp [gameOf, playOf, Game.prob, hrun st hI hs]
  | fuel + 1, st, hI => by
    by_cases hs : stop st
    · exact hstop _ st hI hs
    rw [prob_step]
    refine flipsAvg_le _ _ _ _ δ fun r => ?_
    have hl := hend st r
    have hr := hgo st r
    simp only [stepOf] at hl hr
    generalize step (sendAt device st (P.turn device st)) (P.turn device st).first
      (l.map fun p => (p, moveAt alg device st (P.turn device st) (r p) p)) st.run = o at hl hr
    cases o with
    | inl R => simp [afterVal, Game.prob, hl R hI hs rfl]
    | inr R =>
      simp only [afterVal]
      exact (Game.avg_mono fun (c : Flip (P.turn device st).flip) => prob_gameOf_le_inv P Inv stop Ev δ hstop hrun hend hgo fuel _
        (hr R hI hs rfl c.bytes)).trans (Game.avg_const δ).le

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

section Logs

theorem log_push_ind {C : Log → Prop} (empty : C #[]) (push : ∀ L a, C L → C (L.push a)) : ∀ L, C L := by
  intro L
  rcases L with ⟨l⟩
  induction l using List.reverseRecOn with
  | nil => exact empty
  | append_singleton l a ih => simpa using push l.toArray a ih

theorem message_map (L : Log) (f : Entry → Entry) (hf : ∀ e, (f e).run = e.run ∧ (f e).place = e.place) (p : Nat) :
    Log.message (L.map f) p = (L.message p).map f := by
  simp only [Log.message_eq, Array.find?_map]
  rw [show Log.At p ∘ f = Log.At p from funext fun e => by simp [Log.At, (hf e).1, (hf e).2]]

theorem without_map (f : Entry → Entry) (hf : ∀ e, (f e).run = e.run ∧ (f e).place = e.place) (p : Nat) :
    ∀ L : Log, Log.without (L.map f) p = (L.without p).map f := by
  intro L
  induction L using log_push_ind with
  | empty => simp [Log.without_eq]
  | push L a ih =>
    have hat : Log.At p (f a) = Log.At p a := by simp [Log.At, (hf a).1, (hf a).2]
    rw [Array.map_push]
    cases hm : L.message p with
    | some e =>
      have hs : (L.message p).isSome := by simp [hm]
      have hs' : (Log.message (L.map f) p).isSome := by simp [message_map L f hf, hm]
      rw [Log.without_push_of _ hs, Log.without_push_of _ hs', ih, Array.map_push]
    | none =>
      have hm' : Log.message (L.map f) p = none := by simp [message_map L f hf, hm]
      cases ha : Log.At p a with
      | true =>
        rw [Log.without_push_none _ hm ha, Log.without_push_none _ hm' (hat.trans ha)]
      | false =>
        rw [Log.without_push_ne _ ha, Log.without_push_ne _ (hat.trans ha), ih, Array.map_push]

theorem message_append_of {A : Log} {p : Nat} (B : Log) (h : (A.message p).isSome) :
    Log.message (A ++ B) p = A.message p := by
  simp only [Log.message_eq, Array.find?_append] at *
  cases hf : A.find? (Log.At p) <;> simp_all

theorem without_append_of {A : Log} {p : Nat} (h : (A.message p).isSome) :
    ∀ B : Log, Log.without (A ++ B) p = A.without p ++ B := by
  intro B
  induction B using log_push_ind with
  | empty => simp
  | push B b ih =>
    rw [← Array.push_append, ← Array.push_append, Log.without_push_of _ (by rw [message_append_of B h]; exact h), ih]

theorem of_append (A B : Log) (q : Party) : Log.of (A ++ B) q = A.of q ++ B.of q := by
  simp [Log.of, Array.filter_append]

theorem inside_append (A B : Log) (k : Nat) : Log.inside (A ++ B) k = A.inside k ++ B.inside k := by
  simp [Log.inside, Array.filterMap_append]

theorem stamp_swE (device : Party → Nat → Device) (arrival : Nat → Party → Nat) (p : Party) (e : Entry) :
    stamp device arrival p (swE e) = swE (stamp device arrival p e) := rfl

end Logs

section Said

variable {S : Spec} {id : String} {most : S.Params → Nat} {read : ByteArray → Flock.V S.Statement} {pp : S.Params}

theorem said0_step (d : Device) (hpv : ∀ q ∈ statedParties S, q = .prover ∨ q = .verifier) {L : Log} {e : Entry}
    (hm : L.message 0 = some e) (hs : e.sender = .prover) (hf : e.bytes.size ≤ most pp) :
    (said0 S most pp).step .verifier d id (statedParties S) () L #[] =
      .on (some e.bytes) (L.without 0) (#[].push (some ⟨e.bytes, e.time⟩)) := by
  have hread : (said0 S most pp).read (statedParties S) = true := by
    simp only [Message.read, Bool.and_eq_true, List.all_eq_true]
    refine ⟨fun q hq => ?_, by simp⟩
    rcases hpv q hq with rfl | rfl <;> simp [Message.holds]
  unfold Message.step
  simp only [Array.size_empty, hm, hs, bne_self_eq_false, Bool.false_eq_true,
    ite_false, Message.fits, hread, ite_true]
  simp [hf]

/-- **The stated verifier's move once it holds the statement**: the walk of the run of `S` on it, at place 1. -/
theorem stated_verifier (d : Device) (hlen : (statedParties S).length ≤ 2)
    (hpv : ∀ q ∈ statedParties S, q = .prover ∨ q = .verifier) {L : Log} {e : Entry} {x : S.Statement}
    (hm : L.message 0 = some e) (hs : e.sender = .prover) (hf : e.bytes.size ≤ most pp) (hr : read e.bytes = .ok x) :
    build (S.stated id most read) pp .verifier () () L d =
      runAt S id pp d x 1 (L.without 0) (#[].push (some ⟨e.bytes, e.time⟩)) :=
  stated_two_ok hlen (said0_step d hpv hm hs hf) hr

end Said

section Prover

variable (device : Party → Nat → Device) (P : Prover) (st₀ : State) (t₀ : Nat)

/-- The messages and waits of the stated spec's run when its statement is fixed. -/
abbrev count₀ : Nat := st₀.run.log.size + st₀.run.waits

/-- The entry the list's replay of the log `L` pushes at its step `j`: `L`'s message at time `j`, with its path
swapped, to no one where it is the statement (the run itself's message at time `t₀`), and else a message to no
one. -/
def preEntry (L : Log) (t₀ j : Nat) : Entry :=
  match L.toList.find? (·.time == j) with
  | some e => ⟨sw e.run, e.place, .prover, if e.time = t₀ ∧ e.run = [] then [] else e.receivers, e.bytes, j⟩
  | none => ⟨[], 0, .prover, [], .empty, j⟩

/-- The list's replay of the log `L` over `c` steps. -/
def replay (L : Log) (c t₀ : Nat) : Log := ((List.range c).map (preEntry L t₀)).toArray

def preMove (j : Nat) : Move :=
  let e := preEntry st₀.run.log t₀ j
  .send e.run e.place e.receivers e.bytes "" none false

def preTurn (j : Nat) : Turn where
  move := preMove st₀ t₀ j
  first := true
  flip := 0
  arrival := st₀.arrival j
  observed := fun _ => .empty
  program := fun _ _ bytes => pure bytes

/-- What the stated prover has of its run where the list prover has `s`. -/
def trS (s : Seen) : Seen :=
  if s.messages + s.waits = count₀ st₀ then seenAt device st₀
  else
    { held := (seenAt device st₀).held ++ (s.held.extract (count₀ st₀) s.held.size).map swE
      messages := s.messages - count₀ st₀ + st₀.run.log.size
      waits := s.waits + st₀.run.waits
      kept := fun id => (s.kept id).or ((seenAt device st₀).kept id)
      coins := s.coins }

/-- What the stated prover has had of its run where the list prover has had `l`. -/
def trList (l : List Seen) : List Seen :=
  (l.filter fun s => count₀ st₀ ≤ s.messages + s.waits).map (trS device st₀) ++ st₀.seen

/-- The list prover's turn for the stated prover's: its move with its path swapped, first where it is `least`. -/
def mainTurn (t : Turn) : Turn := { t with move := swM t.move, first := t.first || least t.move }

/-- **The list prover** for the stated prover `P` from the stated run's state `st₀`: it replays `st₀`'s run, and then
plays `P` on what `P` would have of the stated run. -/
def listProver : Prover := fun l =>
  let s := l.headD ⟨#[], 0, 0, fun _ => none, .empty⟩
  if s.messages + s.waits < count₀ st₀ then preTurn st₀ t₀ (s.messages + s.waits)
  else mainTurn (P (trList device st₀ l))

end Prover

section Rel

variable (device : Party → Nat → Device) (st₀ : State) (preL : Log) (e₀ : Entry)

/-- **The stated run's state `σT` beside the list's `σL`**, the stated run having been at `st₀` where the list's had
replayed it as `preL`: since then both pushed the same entries, the list's with their paths swapped, and stored the
same, and the stated prover has what the list prover's turn reads of the run (`trList`). -/
structure Rel (σT σL : State) : Prop where
  log : ∃ sfx : Log, σT.run.log = st₀.run.log ++ sfx ∧ σL.run.log = preL ++ sfx.map swE ∧
    ∀ e ∈ sfx, e.run = [] → e.sender = .prover
  waits : σT.run.waits = σL.run.waits + st₀.run.waits
  kept : σT.run.kept = σL.run.kept ++ st₀.run.kept
  arr : σT.arrival = σL.arrival
  bitT : σT.run.bit = false
  bitL : σL.run.bit = false
  seen : trList device st₀ (seenAt device σL :: σL.seen) = seenAt device σT :: σT.seen
  ge : count₀ st₀ ≤ σL.run.log.size + σL.run.waits

/-- What the stated run at `st₀` and the list's replay `preL` of it share: every message is the prover's, the
verifier holds `e₀` as its first message, and the replay holds what the stated run does, its paths swapped, but for
`e₀`. -/
structure Start : Prop where
  senders : ∀ e ∈ st₀.run.log, e.sender = .prover
  psenders : ∀ e ∈ preL, e.sender = .prover
  kept : ∀ k ∈ st₀.run.kept, k.1 = .prover
  size : preL.size = count₀ st₀
  ofv : Log.of preL .verifier = ((st₀.run.log.of .verifier).without 0).map swE
  inside : preL.inside 0 = st₀.run.log.inside 1
  msg : (st₀.run.log.of .verifier).message 0 = some e₀

variable {device st₀ preL e₀}

theorem stamp_run (arrival : Nat → Party → Nat) (p : Party) :
    ∀ e, (stamp device arrival p e).run = e.run ∧ (stamp device arrival p e).place = e.place := fun _ => ⟨rfl, rfl⟩

theorem Rel.count {σT σL : State} (hst : Start st₀ preL e₀) (h : Rel device st₀ preL σT σL) :
    σT.run.log.size + σT.run.waits = σL.run.log.size + σL.run.waits := by
  obtain ⟨sfx, h1, h2, -⟩ := h.log
  rw [h1, h2, h.waits]
  simp only [Array.size_append, Array.size_map, hst.size, count₀]
  omega

theorem Rel.msgV {σT σL : State} (hst : Start st₀ preL e₀) (h : Rel device st₀ preL σT σL) :
    (holdsAt device σT .verifier).message 0 = some (stamp device σT.arrival .verifier e₀) := by
  obtain ⟨sfx, h1, -, -⟩ := h.log
  rw [holdsAt_eq, h1, of_append, Array.map_append, message_append_of _ (by rw [message_map _ _ (stamp_run _ _), hst.msg]; rfl),
    message_map _ _ (stamp_run _ _), hst.msg]
  rfl

theorem Rel.holdsV {σT σL : State} (hst : Start st₀ preL e₀) (h : Rel device st₀ preL σT σL) :
    holdsAt device σL .verifier = ((holdsAt device σT .verifier).without 0).map swE := by
  obtain ⟨sfx, h1, h2, -⟩ := h.log
  rw [holdsAt_eq, holdsAt_eq, h1, h2, of_append, of_append, hst.ofv, of_sw, Array.map_append, Array.map_append,
    without_append_of (by rw [message_map _ _ (stamp_run _ _), hst.msg]; rfl), without_map _ (stamp_run _ _),
    Array.map_append, h.arr, Array.map_map, Array.map_map, Array.map_map, Array.map_map]
  rfl

theorem Rel.deviceV {σT σL : State} (hst : Start st₀ preL e₀) (h : Rel device st₀ preL σT σL)
    (r : Nat → Option ByteArray) : deviceAt device σT .verifier r = deviceAt device σL .verifier r := by
  unfold deviceAt
  simp only [h.count hst, h.kept, List.find?_append]
  congr 3
  funext id
  rw [show st₀.run.kept.find? (fun k => k.1 == Party.verifier && k.2.1 == id) = none from by
    rw [List.find?_eq_none]
    intro k hk
    simp [hst.kept k hk]]
  simp

theorem find_append_or {α β : Type} (A B : List α) (q : α → Bool) (g : α → β) :
    ((A ++ B).find? q).map g = ((A.find? q).map g).or ((B.find? q).map g) := by
  rw [List.find?_append]
  cases A.find? q <;> rfl

/-- **What the list prover's turn reads is the stated prover's**, past the replay. -/
theorem trS_seenAt {σT σL : State} (hst : Start st₀ preL e₀)
    (hlog : ∃ sfx : Log, σT.run.log = st₀.run.log ++ sfx ∧ σL.run.log = preL ++ sfx.map swE)
    (hw : σT.run.waits = σL.run.waits + st₀.run.waits) (hk : σT.run.kept = σL.run.kept ++ st₀.run.kept)
    (hc : σT.coins = σL.coins) (hne : σL.run.log.size + σL.run.waits ≠ count₀ st₀) :
    trS device st₀ (seenAt device σL) = seenAt device σT := by
  obtain ⟨sfx, h1, h2⟩ := hlog
  have hp : Log.of preL .prover = preL := by
    unfold Log.of
    rw [Array.filter_eq_self]
    intro e he
    simp [hst.psenders e he]
  unfold trS
  rw [if_neg (show (seenAt device σL).messages + (seenAt device σL).waits ≠ count₀ st₀ from hne)]
  simp only [seenAt, interaction.holds, h1, h2, hw, hk, hc, of_append, Array.map_append, hp, of_sw]
  congr 1
  · rw [Array.extract_append, Array.extract_eq_empty_of_le (by simp [hst.size, count₀]), Array.empty_append,
      Array.size_map, hst.size, Nat.sub_self]
    simp [Function.comp_def, swE, sw_sw, hst.size]
    congr 1
    rw [← Array.size_map (f := fun e : Entry => ({ e with time := (device Party.prover e.time).now } : Entry))
      (xs := sfx.of .prover)]
    exact Array.extract_size
  all_goals first
    | (simp only [Array.size_append, Array.size_map, hst.size, count₀]; omega)
    | (funext id; rw [find_append_or])

theorem Rel.vrel {S : Spec} {id : String} {most : S.Params → Nat} {read : ByteArray → Flock.V S.Statement}
    {pp : S.Params} {x₀ : S.Statement} {σT σL : State} (hst : Start st₀ preL e₀) (h : Rel device st₀ preL σT σL)
    (hlen : (statedParties S).length ≤ 2) (hpv : ∀ q ∈ statedParties S, q = .prover ∨ q = .verifier)
    (hfit : e₀.bytes.size ≤ most pp) (hr : read e₀.bytes = .ok x₀) (r : Nat → Option ByteArray) :
    VRel (build (S.stated id most read) pp .verifier () () (holdsAt device σT .verifier) (deviceAt device σT .verifier r))
      (build (Spec.list [S]) ((pp, ()) : (Spec.list [S]).Params) .verifier ((x₀, ()) : (Spec.list [S]).Statement) ()
        (holdsAt device σL .verifier) (deviceAt device σL .verifier r)) := by
  have he₀ := hst.senders e₀ (Array.mem_filter.mp (Log.message_mem hst.msg).1).1
  rw [stated_verifier _ hlen hpv (h.msgV hst) he₀ hfit hr, h.holdsV hst, ← h.deviceV hst r]
  refine verifier_rel S id pp x₀ _ _ _ (by simp) fun e he hrun => ?_
  obtain ⟨sfx, h1, -, hsfx⟩ := h.log
  rw [holdsAt_eq, h1] at he
  obtain ⟨e', he', rfl⟩ := Array.mem_map.mp (Log.mem_without he)
  have hm := (Array.mem_filter.mp he').1
  rcases Array.mem_append.mp hm with hm | hm
  · simp [stamp, hst.senders e' hm]
  · simp [stamp, hsfx e' hm hrun]

theorem Rel.turn {σT σL : State} (P : Prover) (t₀ : Nat) (h : Rel device st₀ preL σT σL) :
    (listProver device P st₀ t₀).turn device σL = mainTurn (P.turn device σT) := by
  unfold Prover.turn listProver
  show (if (seenAt device σL).messages + (seenAt device σL).waits < count₀ st₀ then _ else _) = _
  split
  · rename_i hlt
    exact absurd hlt (Nat.not_lt.mpr h.ge)
  · rw [h.seen]

theorem sendAt_main {σT σL : State} (hc : σT.run.log.size + σT.run.waits = σL.run.log.size + σL.run.waits)
    (t : Turn) : sendAt device σL (mainTurn t) = sendAt device σT t := by
  rw [sendAt_count device σL σT hc.symm]
  rfl

theorem flipSize_under (m : Move) (k : Nat) : flipSize (m.under k) = flipSize m := by
  cases m <;> rfl

theorem flipSize_swM (m : Move) : flipSize (swM m) = flipSize m := by
  cases m <;> rfl

theorem VRel.flipSize {a b : Move} (h : VRel a b) : flipSize a = flipSize b := by
  rcases h with ⟨i, rfl, rfl⟩ | ⟨r, r', rfl, rfl, -⟩
  · rw [flipSize_under, flipSize_under]
  · rfl

theorem trList_cons {s : Seen} (l : List Seen) (h : count₀ st₀ ≤ s.messages + s.waits) :
    trList device st₀ (s :: l) = trS device st₀ s :: trList device st₀ l := by
  simp [trList, List.filter_cons, h]

/-- **Related states step to related states**: where the stated run goes on beside the list's (`Next`), on the same
coins of the two provers. -/
theorem Rel.next {σT σL : State} {RT RL : Run} (hst : Start st₀ preL e₀) (h : Rel device st₀ preL σT σL)
    (hn : Next σT.run σL.run RT RL) (t : Turn) (c : ByteArray) :
    Rel device st₀ preL (nextOf device σT t RT c) (nextOf device σL (mainTurn t) RL c) := by
  obtain ⟨sfx, h1, h2, hsfx⟩ := h.log
  have hc := h.count hst
  obtain ⟨hbT, hbL, hn⟩ := hn
  have hlog : ∃ sfx : Log, RT.log = st₀.run.log ++ sfx ∧ RL.log = preL ++ sfx.map swE ∧
      ∀ e ∈ sfx, e.run = [] → e.sender = .prover := by
    rcases hn with ⟨e, -, hT, hL, -, -, -, -, he⟩ | ⟨hT, hL, -⟩
    · refine ⟨sfx.push e, by rw [hT, h1, Array.append_push], by rw [hL, h2, Array.map_push, Array.append_push],
        fun e' he' => ?_⟩
      rcases Array.mem_push.mp he' with he' | rfl
      · exact hsfx e' he'
      · exact he
    · exact ⟨sfx, by rw [hT, h1], by rw [hL, h2], hsfx⟩
  have hw : RT.waits = RL.waits + st₀.run.waits := by
    rcases hn with ⟨-, -, -, -, hT, hL, -⟩ | ⟨-, -, hT, hL, -⟩ <;> rw [hT, hL, h.waits] <;> omega
  have hk : RT.kept = RL.kept ++ st₀.run.kept := by
    rcases hn with ⟨-, t', -, -, -, -, hT, hL, -⟩ | ⟨-, -, -, -, hT, hL⟩ <;> rw [hT, hL, h.kept]
    exact (List.append_assoc _ _ _).symm
  have hcnt : RL.log.size + RL.waits = σL.run.log.size + σL.run.waits + 1 := by
    rcases hn with ⟨e, -, -, hL, -, hLw, -⟩ | ⟨-, hL, -, hLw, -⟩ <;> rw [hL, hLw] <;> (try simp only [Array.size_push]) <;> omega
  have hge := h.ge
  refine ⟨hlog, hw, hk, ?_, by rw [← h.bitT]; exact hbT, by rw [← h.bitL]; exact hbL, ?_, ?_⟩
  · funext u q
    simp only [nextOf, hc, h.arr]
    rfl
  · show trList device st₀ (seenAt device (nextOf device σL (mainTurn t) RL c) :: seenAt device σL :: σL.seen) =
      seenAt device (nextOf device σT t RT c) :: seenAt device σT :: σT.seen
    rw [trList_cons _ (by simp only [seenAt, nextOf]; omega),
      trS_seenAt (σT := nextOf device σT t RT c) (σL := nextOf device σL (mainTurn t) RL c) hst
        (by obtain ⟨s, a, b, -⟩ := hlog; exact ⟨s, a, b⟩) hw hk rfl (by simp only [nextOf]; omega)]
    exact congrArg _ h.seen
  · show count₀ st₀ ≤ RL.log.size + RL.waits
    omega

end Rel

section Coupled

variable {S : Spec} (id : String) (most : S.Params → Nat) (read : ByteArray → Flock.V S.Statement) (pp : S.Params)
  (G : S.Statement → Run → Prop)

/-- The stated spec's accepted runs where the first message the verifier holds reads to no statement whose `G` holds of
the run of `S` inside. -/
def StatedBad (R : Run) : Prop :=
  R.bit = true ∧ ¬ ∃ e, (R.log.of .verifier).message 0 = some e ∧ ∃ x, read e.bytes = .ok x ∧ G x (resultOf (R.log.inside 1))

abbrev algT : (p : Party) → p.Reads (S.stated id most read).Input → Algorithm :=
  fun p given => build (S.stated id most read) pp p () given

abbrev algL (x₀ : S.Statement) : (p : Party) → p.Reads (Spec.list [S]).Input → Algorithm :=
  fun p given => build (Spec.list [S]) ((pp, ()) : (Spec.list [S]).Params) p ((x₀, ()) : (Spec.list [S]).Statement) given

theorem inside_push_nil (L : Log) (e : Entry) (he : e.run = []) (k : Nat) : Log.inside (L.push e) k = L.inside k := by
  simp [Log.inside, Array.filterMap_push, he]

variable {device : Party → Nat → Device} {st₀ : State} {preL : Log} {e₀ : Entry} {x₀ : S.Statement}

theorem bad_of_bad {σT σL : State} {RT RL : Run} (hst : Start st₀ preL e₀) (h : Rel device st₀ preL σT σL)
    (hr : read e₀.bytes = .ok x₀) {eT eL : Entry} (hT : RT.log = σT.run.log.push eT) (hL : RL.log = σL.run.log.push eL)
    (heT : eT.run = []) (heL : eL.run = []) (hbit : RL.bit = true) (hbad : StatedBad read G RT) :
    RL.bit = true ∧ ¬ G x₀ (resultOf (RL.log.inside 0)) := by
  obtain ⟨sfx, h1, h2, -⟩ := h.log
  refine ⟨hbit, fun hG => hbad.2 ⟨e₀, ?_, x₀, hr, ?_⟩⟩
  · rw [hT, h1, ← Array.append_push, of_append, message_append_of _ (by rw [hst.msg]; rfl), hst.msg]
  · rw [hT, h1, ← Array.append_push, inside_append, inside_push_nil _ _ heT, ← hst.inside, ← inside_sw,
      ← inside_append, ← h2, ← inside_push_nil _ _ heL, ← hL]
    exact hG

/-- **The stated run from related states is accepted badly no more often than the list's**, against the list prover
that plays the stated prover `P`. -/
theorem stated_le_list (P : Prover) (t₀ : Nat) (hst : Start st₀ preL e₀) (hlen : (statedParties S).length ≤ 2)
    (hpv : ∀ q ∈ statedParties S, q = .prover ∨ q = .verifier) (hfit : e₀.bytes.size ≤ most pp)
    (hr : read e₀.bytes = .ok x₀) :
    ∀ fuel σT σL, Rel device st₀ preL σT σL →
      Game.prob (StatedBad read G) (gameOf [.verifier, .prover] (algT id most read pp) device fuel σT)
          (playOf [.verifier, .prover] (algT id most read pp) device P fuel σT) ≤
        Game.prob (fun R => R.bit = true ∧ ¬ G x₀ (resultOf (R.log.inside 0)))
          (gameOf [.verifier, .prover] (algL pp x₀) device fuel σL)
          (playOf [.verifier, .prover] (algL pp x₀) device (listProver device P st₀ t₀) fuel σL) := by
  have e2 : ∀ σT σL r, Rel device st₀ preL σT σL →
      stepOf [.verifier, .prover] (algL pp x₀) device (listProver device P st₀ t₀) σL r =
        step (sendAt device σT (P.turn device σT)) ((P.turn device σT).first || least (P.turn device σT).move)
          [(.verifier, moveAt (algL pp x₀) device σL (mainTurn (P.turn device σT)) (r .verifier) .verifier),
            (.prover, swM (P.turn device σT).move)] σL.run := by
    intro σT σL r h
    unfold stepOf
    rw [h.turn P t₀, sendAt_main (h.count hst)]
    rfl
  have key := fun σT σL (h : Rel device st₀ preL σT σL) (r : Party → Nat → Option ByteArray) =>
    step_two (sendAt device σT (P.turn device σT)) σT.run σL.run (h.count hst) h.bitT (P.turn device σT).first _ _
      (P.turn device σT).move (h.vrel (id := id) hst hlen hpv hfit hr (r .verifier))
  refine prob_couple [.verifier, .prover] (algT id most read pp) (algL pp x₀) device P (listProver device P st₀ t₀) _ _
    (Rel device st₀ preL) (fun σT σL h hb => by simp [StatedBad, h.bitT] at hb) ?_ ?_ ?_ ?_
  · intro σT σL h p hp
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
    rcases hp with rfl | rfl
    · exact (h.vrel (id := id) hst hlen hpv hfit hr (fun _ => none)).flipSize
    · show flipSize (P.turn device σT).move = flipSize ((listProver device P st₀ t₀).turn device σL).move
      rw [h.turn P t₀]
      exact (flipSize_swM _).symm
  · intro σT σL h
    rw [h.turn P t₀]
    rfl
  · intro σT σL h r RT hstep hbad
    obtain ⟨RL, hRL, hbit, eT, eL, hT, hL, heT, heL⟩ := (key σT σL h r).2 RT hstep hbad.1
    exact ⟨RL, (e2 σT σL r h).trans (by rw [← h.turn P t₀]; exact hRL), bad_of_bad read G hst h hr hT hL heT heL hbit hbad⟩
  · intro σT σL h r RT hstep
    obtain ⟨RL, hRL, hn⟩ := (key σT σL h r).1 RT hstep
    refine ⟨RL, (e2 σT σL r h).trans (by rw [← h.turn P t₀]; exact hRL), fun c => ?_⟩
    rw [h.turn P t₀]
    exact h.next hst hn _ c

end Coupled

section Replay

theorem find_push_lt {L : Log} {c j : Nat} (hL : ∀ e ∈ L, e.time < c) (e : Entry) (he : e.time = c) (hj : j < c) :
    (L.push e).toList.find? (·.time == j) = L.toList.find? (·.time == j) := by
  rw [Array.toList_push, List.find?_append]
  cases L.toList.find? (·.time == j) <;> simp [he, Nat.ne_of_gt hj]

theorem find_none {L : Log} {c : Nat} (hL : ∀ e ∈ L, e.time < c) : L.toList.find? (·.time == c) = none := by
  rw [List.find?_eq_none]
  intro e he
  simpa using Nat.ne_of_lt (hL e (Array.mem_toList_iff.mp he))

theorem replay_congr {L L' : Log} {c : Nat} (t : Nat) (h : ∀ j < c, L.toList.find? (·.time == j) = L'.toList.find? (·.time == j)) :
    replay L c t = replay L' c t := by
  unfold replay
  congr 1
  refine List.map_congr_left fun j hj => ?_
  unfold preEntry
  rw [h j (List.mem_range.mp hj)]

theorem replay_push {L : Log} {c : Nat} (hL : ∀ e ∈ L, e.time < c) (e : Entry) (he : e.time = c) (t : Nat) :
    replay (L.push e) (c + 1) t =
      (replay L c t).push ⟨sw e.run, e.place, .prover, if e.time = t ∧ e.run = [] then [] else e.receivers, e.bytes, c⟩ := by
  have h := replay_congr t fun j hj => find_push_lt hL e he hj
  unfold replay at h ⊢
  rw [List.range_succ, List.map_append, ← List.toArray_appendList, h]
  simp only [List.map_cons, List.map_nil, List.toArray_appendList]
  unfold preEntry
  rw [Array.toList_push, List.find?_append, find_none hL]
  simp [he]

theorem replay_wait {L : Log} {c : Nat} (hL : ∀ e ∈ L, e.time < c) (t : Nat) :
    replay L (c + 1) t = (replay L c t).push ⟨[], 0, .prover, [], .empty, c⟩ := by
  unfold replay
  rw [List.range_succ, List.map_append]
  simp only [List.map_cons, List.map_nil]
  unfold preEntry
  rw [find_none hL]
  simp

theorem size_replay (L : Log) (c t : Nat) : (replay L c t).size = c := by
  simp [replay]

theorem replay_senders (L : Log) (c t : Nat) : ∀ e ∈ replay L c t, e.sender = .prover := by
  intro e he
  simp only [replay, List.mem_toArray, List.mem_map] at he
  obtain ⟨j, -, rfl⟩ := he
  unfold preEntry
  split <;> rfl

end Replay

section Pre

variable {S : Spec} (most : S.Params → Nat) (read : ByteArray → Flock.V S.Statement) (pp : S.Params)

/-- The stated run's state where the verifier holds its first message, which fits and reads to a statement. -/
def Stop (st : State) : Prop :=
  ∃ e x, (st.run.log.of .verifier).message 0 = some e ∧ e.bytes.size ≤ most pp ∧ read e.bytes = .ok x

/-- What the list's replay of the stated run's log holds of the verifier's. -/
def OfV (st : State) : Prop :=
  match (st.run.log.of .verifier).message 0 with
  | none => ∀ t, st.run.log.size + st.run.waits ≤ t →
      (replay st.run.log (st.run.log.size + st.run.waits) t).of .verifier = (st.run.log.of .verifier).map swE
  | some e => (replay st.run.log (st.run.log.size + st.run.waits) e.time).of .verifier =
      ((st.run.log.of .verifier).without 0).map swE

/-- **The stated run before the verifier holds its statement**: no bit, every message and stored value the prover's,
each at a time before now, no arrival set from now on, and the list's replay holding what the stated run does. -/
structure Pre (st : State) : Prop where
  bit : st.run.bit = false
  senders : ∀ e ∈ st.run.log, e.sender = .prover
  kept : ∀ k ∈ st.run.kept, k.1 = .prover
  times : ∀ e ∈ st.run.log, e.time < st.run.log.size + st.run.waits
  arr : ∀ t, st.run.log.size + st.run.waits ≤ t → st.arrival t = fun _ => 0
  inside : ∀ t, (replay st.run.log (st.run.log.size + st.run.waits) t).inside 0 = st.run.log.inside 1
  ofv : OfV st

/-- A step that pushes a message of the prover's, or waits. -/
def PushOrWait (run R : Run) : Prop :=
  (∃ e t, R.log = run.log.push e ∧ e.sender = .prover ∧ e.time = run.log.size + run.waits ∧ R.waits = run.waits ∧
    R.kept = t ++ run.kept ∧ (∀ k ∈ t, k.1 = .prover) ∧ R.bit = run.bit) ∨
  (R.log = run.log ∧ R.waits = run.waits + 1 ∧ R.kept = run.kept ∧ R.bit = run.bit)

theorem pre_empty : Pre ({} : State) := by
  refine ⟨rfl, by simp, by simp, by simp, fun _ _ => rfl, fun t => by simp [replay, Log.inside], ?_⟩
  simp [OfV, Log.of, Log.message, replay]

theorem of_push (L : Log) (e : Entry) (q : Party) :
    Log.of (L.push e) q = if (e.sender == q || e.receivers.contains q) then (L.of q).push e else L.of q := by
  simp only [Log.of, Array.filter_push]

theorem inside_push (L : Log) (e : Entry) (k : Nat) :
    Log.inside (L.push e) k = match e.run with
      | first :: rest => if first == k then (L.inside k).push { e with run := rest } else L.inside k
      | [] => L.inside k := by
  unfold Log.inside
  rcases e with ⟨_ | ⟨a, r⟩, _, _, _, _, _⟩
  · exact Array.filterMap_push_none rfl (by simp)
  · by_cases h : a = k
    · subst h
      simp only [beq_self_eq_true, ite_true]
      exact Array.filterMap_push_some (by simp) (by simp)
    · have hb : (a == k) = false := by simpa using h
      simp only [hb, Bool.false_eq_true, ite_false]
      exact Array.filterMap_push_none (by simp [hb]) (by simp)

theorem of_push_not {L : Log} {e : Entry} {q : Party} (h : (e.sender == q || e.receivers.contains q) = false) :
    Log.of (L.push e) q = L.of q := by
  rw [of_push, h]
  rfl

theorem of_push_to {L : Log} {e : Entry} {q : Party} (h : (e.sender == q || e.receivers.contains q) = true) :
    Log.of (L.push e) q = (L.of q).push e := by
  rw [of_push, h]
  rfl

theorem rep_swE {e : Entry} {t c : Nat} (hs : e.sender = .prover) (ht : e.time = c) (hne : ¬(e.time = t ∧ e.run = [])) :
    (⟨sw e.run, e.place, .prover, if e.time = t ∧ e.run = [] then [] else e.receivers, e.bytes, c⟩ : Entry) = swE e := by
  rw [if_neg hne]
  rcases e with ⟨r, pl, s, rc, b, tm⟩
  simp only at hs ht
  subst hs ht
  rfl

variable (device : Party → Nat → Device)

theorem Pre.next {st : State} {R : Run} (h : Pre st) (hp : PushOrWait st.run R) (turn : Turn) (c : ByteArray) :
    Pre (nextOf device st turn R c) := by
  have hR : (nextOf device st turn R c).run = R := rfl
  have hv : ∀ e : Entry, e.sender = .prover → (e.sender == Party.verifier) = false := fun e he => by rw [he]; rfl
  have harr : ∀ u, R.log.size + R.waits = st.run.log.size + st.run.waits + 1 →
      R.log.size + R.waits ≤ u → (nextOf device st turn R c).arrival u = fun _ => 0 := by
    intro u hc hu
    funext q
    simp only [nextOf, if_neg (show u ≠ st.run.log.size + st.run.waits by omega)]
    rw [h.arr u (by omega)]
  rcases hp with ⟨e, t, hL, hs, ht, hw, hk, htk, hb⟩ | ⟨hL, hw, hk, hb⟩
  · have hc : R.log.size + R.waits = st.run.log.size + st.run.waits + 1 := by rw [hL, hw]; simp; omega
    have hrep := replay_push h.times e ht
    refine ⟨hb.trans h.bit, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro e' he'
      rw [hR, hL] at he'
      rcases Array.mem_push.mp he' with he' | rfl
      · exact h.senders e' he'
      · exact hs
    · intro k hk'
      rw [hR, hk] at hk'
      rcases List.mem_append.mp hk' with hk' | hk'
      · exact htk k hk'
      · exact h.kept k hk'
    · intro e' he'
      rw [hR, hL] at he'
      rw [hR, hc]
      rcases Array.mem_push.mp he' with he' | rfl
      · exact Nat.lt_succ_of_lt (h.times e' he')
      · omega
    · intro u hu
      exact harr u hc hu
    · intro u
      rw [hR, hc, hL, hrep u, inside_push, inside_push, ← h.inside u]
      rcases e with ⟨_ | ⟨_ | _ | a, r⟩, pl, sd, rc, b, tm⟩
      · rfl
      · simp [sw]
      · simp only at hs ht
        subst hs ht
        simp [sw]
      · simp [sw]
    · unfold OfV
      rw [hR, hc, hL]
      have hO := h.ofv
      unfold OfV at hO
      have hsv := hv e hs
      cases hto : e.receivers.contains .verifier with
      | false =>
        have hnotin : Party.verifier ∉ e.receivers := by simpa using hto
        have hn : (e.sender == Party.verifier || e.receivers.contains .verifier) = false := by
          simpa [hsv] using hnotin
        rw [of_push_not hn]
        revert hO
        cases hm : (st.run.log.of .verifier).message 0 with
        | none =>
          intro hO u hu
          rw [replay_push h.times e ht, of_push_not (by split <;> simp [hnotin]), hO u (by omega)]
        | some e₀ =>
          intro hO
          dsimp only
          rw [replay_push h.times e ht, of_push_not (by split <;> simp [hnotin]), hO]
      | true =>
        have hin : Party.verifier ∈ e.receivers := by simpa using hto
        have hn : (e.sender == Party.verifier || e.receivers.contains .verifier) = true := by simp [hin]
        rw [of_push_to hn]
        revert hO
        cases hm : (st.run.log.of .verifier).message 0 with
        | none =>
          intro hO
          cases hat : Log.At 0 e with
          | true =>
            rw [Log.message_push_none e hm hat]
            have he0 : e.run = [] := by simp [Log.At] at hat; exact hat.1
            dsimp only
            rw [replay_push h.times e ht, of_push_not (by simp [ht, he0]), ht, hO _ (le_refl _),
              Log.without_push_none e hm hat]
          | false =>
            rw [Log.message_push_ne e hat, hm]
            intro u hu
            have hne : ¬(e.time = u ∧ e.run = []) := fun h' => by omega
            rw [replay_push h.times e ht, rep_swE hs ht hne, of_push_to (by simp [hin]), hO u (by omega),
              Array.map_push]
        | some e₀ =>
          intro hO
          have hsm : ((st.run.log.of .verifier).message 0).isSome := by rw [hm]; rfl
          rw [Log.message_push_of e hsm, hm]
          dsimp only
          have hlt : e₀.time < st.run.log.size + st.run.waits :=
            h.times e₀ (Array.mem_filter.mp (Log.message_mem hm).1).1
          have hne : ¬(e.time = e₀.time ∧ e.run = []) := fun h' => by omega
          rw [replay_push h.times e ht, rep_swE hs ht hne, of_push_to (by simp [hin]), hO,
            Log.without_push_of e hsm, Array.map_push]
  · have hc : R.log.size + R.waits = st.run.log.size + st.run.waits + 1 := by rw [hL, hw]; omega
    have hrep := replay_wait h.times
    refine ⟨hb.trans h.bit, by rw [hR, hL]; exact h.senders, by rw [hR, hk]; exact h.kept, ?_, ?_, ?_, ?_⟩
    · intro e' he'
      rw [hR, hL] at he'
      rw [hR, hc]
      exact Nat.lt_succ_of_lt (h.times e' he')
    · intro u hu
      exact harr u hc hu
    · intro u
      rw [hR, hc, hL, hrep u, inside_push, ← h.inside u]
    · unfold OfV
      rw [hR, hc, hL]
      have hO := h.ofv
      unfold OfV at hO
      revert hO
      cases (st.run.log.of .verifier).message 0 with
      | none =>
        intro hO u hu
        rw [replay_wait h.times, of_push_not (by rfl), hO u (by omega)]
      | some e₀ =>
        intro hO
        dsimp only
        rw [replay_wait h.times, of_push_not (by rfl), hO]

variable {id : String}

section Prefix

variable (st₀ : State) (t₀ : Nat)

/-- The list game's state after `j` steps of the replay. -/
def preState : Nat → State
  | 0 => {}
  | j + 1 => nextOf device (preState j) (preTurn st₀ t₀ j)
      { (preState j).run with log := (preState j).run.log.push (preEntry st₀.run.log t₀ j) } ByteArray.empty

theorem replay_succ (L : Log) (c t : Nat) : replay L (c + 1) t = (replay L c t).push (preEntry L t c) := by
  simp [replay, List.range_succ]

theorem preState_facts : ∀ j, (preState device st₀ t₀ j).run.log = replay st₀.run.log j t₀ ∧
    (preState device st₀ t₀ j).run.waits = 0 ∧ (preState device st₀ t₀ j).run.kept = [] ∧
    (preState device st₀ t₀ j).run.bit = false ∧
    (∀ t, (preState device st₀ t₀ j).arrival t = if t < j then st₀.arrival t else fun _ => 0) ∧
    ∀ s ∈ (preState device st₀ t₀ j).seen, s.messages + s.waits < j
  | 0 => by
    refine ⟨by simp [preState, replay], rfl, rfl, rfl, fun t => ?_, by simp [preState]⟩
    simp only [Nat.not_lt_zero, ite_false]
    rfl
  | j + 1 => by
    obtain ⟨hl, hw, hk, hb, ha, hs⟩ := preState_facts j
    have hc : (preState device st₀ t₀ j).run.log.size + (preState device st₀ t₀ j).run.waits = j := by
      simp [hl, hw, size_replay]
    refine ⟨by simp only [preState, nextOf]; rw [hl, replay_succ], hw, hk, hb, fun t => ?_, ?_⟩
    · funext q
      simp only [preState, nextOf, hc, ha]
      by_cases h1 : t = j
      · subst h1
        simp [preTurn]
      · by_cases h2 : t < j
        · simp [h1, h2, show t < j + 1 by omega]
        · simp [h1, h2, show ¬ t < j + 1 by omega]
    · intro s hs'
      simp only [preState, nextOf, List.mem_cons] at hs'
      rcases hs' with rfl | hs'
      · simp only [seenAt]
        omega
      · exact Nat.lt_succ_of_lt (hs s hs')

theorem preState_count (j : Nat) :
    (preState device st₀ t₀ j).run.log.size + (preState device st₀ t₀ j).run.waits = j := by
  obtain ⟨hl, hw, -⟩ := preState_facts device st₀ t₀ j
  simp [hl, hw, size_replay]

theorem preEntry_eta (L : Log) (t j : Nat) :
    (⟨(preEntry L t j).run, (preEntry L t j).place, .prover, (preEntry L t j).receivers, (preEntry L t j).bytes, j⟩ :
      Entry) = preEntry L t j := by
  unfold preEntry
  split <;> rfl

theorem flip_zero_bytes {n : Nat} (hn : n = 0) (c : Flip n) : c.bytes = ByteArray.empty := by
  subst hn
  unfold Flip.bytes
  rw [Array.ofFn_zero]
  rfl

variable (P : Prover) (x₀ : S.Statement)

theorem listProver_pre {j : Nat} (hj : j < count₀ st₀) :
    (listProver device P st₀ t₀).turn device (preState device st₀ t₀ j) = preTurn st₀ t₀ j := by
  unfold Prover.turn listProver
  show (if (seenAt device (preState device st₀ t₀ j)).messages + (seenAt device (preState device st₀ t₀ j)).waits <
    count₀ st₀ then _ else _) = _
  have hc := preState_count device st₀ t₀ j
  split
  · show preTurn st₀ t₀ ((preState device st₀ t₀ j).run.log.size + (preState device st₀ t₀ j).run.waits) = _
    rw [hc]
  · rename_i h
    exact absurd (by simp only [seenAt]; omega) h

/-- **A step of the replay is fixed**: whatever the list's verifier flips, the list prover's message is the step's. -/
theorem pre_step {j : Nat} (hj : j < count₀ st₀) (Ev : Run → Prop) (f : Nat) :
    Game.prob Ev (gameOf [.verifier, .prover] (algL pp x₀) device (f + 1) (preState device st₀ t₀ j))
        (playOf [.verifier, .prover] (algL pp x₀) device (listProver device P st₀ t₀) (f + 1) (preState device st₀ t₀ j)) =
      Game.prob Ev (gameOf [.verifier, .prover] (algL pp x₀) device f (preState device st₀ t₀ (j + 1)))
        (playOf [.verifier, .prover] (algL pp x₀) device (listProver device P st₀ t₀) f (preState device st₀ t₀ (j + 1))) := by
  rw [prob_step, listProver_pre device st₀ t₀ P hj, flipsAvg_sizes]
  have hc := preState_count device st₀ t₀ j
  have hstep : ∀ r : Party → Nat → Option ByteArray,
      step (sendAt device (preState device st₀ t₀ j) (preTurn st₀ t₀ j)) (preTurn st₀ t₀ j).first
        ([Party.verifier, .prover].map fun p => (p, moveAt (algL pp x₀) device (preState device st₀ t₀ j)
          (preTurn st₀ t₀ j) (r p) p)) (preState device st₀ t₀ j).run =
      .inr { (preState device st₀ t₀ j).run with
        log := (preState device st₀ t₀ j).run.log.push (preEntry st₀.run.log t₀ j) } := by
    intro r
    unfold step
    simp only [List.map_cons, List.map_nil]
    rw [pickOf_two, pick2_first (by rfl)]
    simp only [moveAt, preTurn, preMove, sendAt]
    show Sum.inr _ = _
    rw [hc, preEntry_eta]
    rfl
  simp only [hstep, afterVal]
  rw [sizesAvg_const]
  calc _ = Game.avg (fun _ : Flip (preTurn st₀ t₀ j).flip =>
        Game.prob Ev (gameOf [.verifier, .prover] (algL pp x₀) device f (preState device st₀ t₀ (j + 1)))
          (playOf [.verifier, .prover] (algL pp x₀) device (listProver device P st₀ t₀) f
            (preState device st₀ t₀ (j + 1)))) :=
        congrArg Game.avg (funext fun c => by rw [flip_zero_bytes (n := (preTurn st₀ t₀ j).flip) rfl c]; rfl)
    _ = _ := Game.avg_const _

theorem pre_iter (Ev : Run → Prop) : ∀ j, j ≤ count₀ st₀ → ∀ f,
    Game.prob Ev (gameOf [.verifier, .prover] (algL pp x₀) device (j + f) {})
        (playOf [.verifier, .prover] (algL pp x₀) device (listProver device P st₀ t₀) (j + f) {}) =
      Game.prob Ev (gameOf [.verifier, .prover] (algL pp x₀) device f (preState device st₀ t₀ j))
        (playOf [.verifier, .prover] (algL pp x₀) device (listProver device P st₀ t₀) f (preState device st₀ t₀ j))
  | 0, _, f => by rw [Nat.zero_add]; rfl
  | j + 1, hj, f => by
    rw [show j + 1 + f = j + (f + 1) by omega, pre_iter Ev j (by omega) (f + 1),
      pre_step pp device st₀ t₀ P x₀ (by omega) Ev f]

end Prefix

theorem said0_cases (d : Device) (L : Log) :
    ((said0 S most pp).step .verifier d id (statedParties S) () L #[] = .move (.wait none [.prover])) ∨
    (∃ r pl why, (said0 S most pp).step .verifier d id (statedParties S) () L #[] = .move (.abort r pl why)) ∨
    ∃ e r h', L.message 0 = some e ∧ e.bytes.size ≤ most pp ∧ (r = none ∨ r = some e.bytes) ∧
      (said0 S most pp).step .verifier d id (statedParties S) () L #[] = .on r (L.without 0) h' := by
  cases hm : L.message 0 with
  | none => exact .inl (by simp [Message.step, hm])
  | some e =>
    by_cases hs : e.sender = .prover
    · by_cases hf : e.bytes.size ≤ most pp
      · refine .inr (.inr ⟨e, if (said0 S most pp).read (statedParties S) then some e.bytes else none,
          #[].push (some ⟨e.bytes, e.time⟩), rfl, hf, by split <;> simp, ?_⟩)
        simp [Message.step, hm, hs, hf, Message.fits]
      · exact .inr (.inl ⟨[], 0, sizeRefusal 0 e.bytes.size (most pp), by simp [Message.step, hm, hs, hf, Message.fits]⟩)
    · exact .inr (.inl ⟨[], 0, senderRefusal 0, by simp [Message.step, hm, hs]⟩)

/-- **The stated verifier before its statement**: it waits for the prover's first message, or refuses. -/
theorem verifier_pre (hlen : (statedParties S).length ≤ 2) {L : Log} (hL : ∀ e ∈ L, e.sender = .prover)
    (hns : ¬ ∃ e x, L.message 0 = some e ∧ e.bytes.size ≤ most pp ∧ read e.bytes = .ok x) (d : Device) :
    build (S.stated id most read) pp .verifier () () L d = .wait none [.prover] ∨
      (∃ r pl why, build (S.stated id most read) pp .verifier () () L d = .abort r pl why) ∨
      ∃ pl why, build (S.stated id most read) pp .verifier () () L d = .output [] pl (.error why) := by
  rcases said0_cases most pp (id := id) d L with hs | ⟨r, pl, why, hs⟩ | ⟨e, r, h', hm, hf, hr, hs⟩
  · exact .inl (stated_move hs)
  · exact .inr (.inl ⟨r, pl, why, stated_move hs⟩)
  · rcases stated_two (read := read) hlen hs with ⟨b, x, rfl, hread, -⟩ | ⟨why, hb⟩
    · rcases hr with hr | hr
      · cases hr
      · cases hr
        exact absurd ⟨e, x, hm, hf, hread⟩ hns
    · have hn : (L.without 0).find? (fun e => e.run.isEmpty && e.place == h'.size && e.sender == .verifier &&
          e.receivers.isEmpty) = none := by
        rw [Array.find?_eq_none]
        intro e he
        simp [hL e (Log.mem_without he)]
      refine .inr (.inr ⟨h'.size, ?_⟩)
      rw [hb]
      unfold lastMove
      simp only [bne_self_eq_false, Bool.false_eq_true, ite_false, hn]
      cases (L.without 0).find? (·.sender != .verifier) with
      | some stray => exact ⟨_, rfl⟩
      | none => exact ⟨_, rfl⟩

/-- The stated verifier's moves before its statement. -/
def Waiting (a : Move) : Prop :=
  a = .wait none [.prover] ∨ (∃ r pl why, a = .abort r pl why) ∨ ∃ pl why, a = .output [] pl (.error why)

theorem pick2_cases (f : Bool) (a m : Move) :
    pick2 f a m = some (.prover, m) ∨ pick2 f a m = some (.verifier, a) ∨ pick2 f a m = none := by
  unfold pick2
  split_ifs <;> simp

theorem step_wait_cases {send : Party → String → Option String → ByteArray → Flock.V ByteArray}
    {ms : List (Party × Move)} {run R : Run}
    (h : (if waiting ms then (.inr { run with waits := run.waits + 1 } : Run ⊕ Run)
      else .inl { run with refusals := run.refusals.push ⟨[], .verifier, STOPPED⟩ }) = .inr R) :
    PushOrWait run R := by
  split at h
  · cases h
    exact .inr ⟨rfl, rfl, rfl, rfl⟩
  · cases h

/-- **A step of the stated run before its statement goes on only where the prover sends, or where it waits.** -/
theorem step_pre {send : Party → String → Option String → ByteArray → Flock.V ByteArray} {f : Bool} {a pm : Move}
    {run R : Run} (ha : Waiting a) (h : step send f [(.verifier, a), (.prover, pm)] run = .inr R) :
    PushOrWait run R := by
  unfold step at h
  rw [pickOf_two] at h
  rcases pick2_cases f a pm with hp | hp | hp <;> rw [hp] at h
  · cases pm with
    | send path place receivers bytes spec program kept =>
      simp only at h
      cases hs : send .prover spec program bytes with
      | ok sent =>
        rw [hs] at h
        cases h
        refine .inl ⟨_, if kept then [(.prover, spec, sent)] else [], rfl, rfl, rfl, rfl, kept_cons _ _ _, ?_, rfl⟩
        cases kept <;> simp
      | error => rw [hs] at h; cases h
    | output => cases h
    | abort => cases h
    | flip => exact step_wait_cases (send := send) h
    | wait => exact step_wait_cases (send := send) h
    | done => exact step_wait_cases (send := send) h
  · rcases ha with rfl | ⟨r, pl, why, rfl⟩ | ⟨pl, why, rfl⟩
    · exact step_wait_cases (send := send) h
    · cases h
    · simp at h
  · exact step_wait_cases (send := send) h

theorem step_pre_inl {send : Party → String → Option String → ByteArray → Flock.V ByteArray} {f : Bool} {a pm : Move}
    {run R : Run} (ha : Waiting a) (hb : run.bit = false) (h : step send f [(.verifier, a), (.prover, pm)] run = .inl R) :
    R.bit = false := by
  unfold step at h
  rw [pickOf_two] at h
  rcases pick2_cases f a pm with hp | hp | hp <;> rw [hp] at h
  · cases pm with
    | send path place receivers bytes spec program kept =>
      simp only at h
      cases hs : send .prover spec program bytes with
      | ok sent => rw [hs] at h; cases h
      | error => rw [hs] at h; cases h; exact hb
    | output => cases h; exact hb
    | abort => cases h; exact hb
    | _ => simp only at h; split at h <;> cases h; exact hb
  · rcases ha with rfl | ⟨r, pl, why, rfl⟩ | ⟨pl, why, rfl⟩
    · simp only at h; split at h <;> cases h; exact hb
    · cases h; exact hb
    · simp at h; cases h; rfl
  · simp only at h; split at h <;> cases h; exact hb

end Pre


section Two

theorem parties_two {S : Spec} (hlen : (statedParties S).length ≤ 2) :
    ∀ q ∈ statedParties S, q = .prover ∨ q = .verifier := by
  intro q hq
  by_contra hne
  push_neg at hne
  have hsub : [Party.prover, .verifier, q] ⊆ statedParties S := by
    intro a ha
    simp only [List.mem_cons, List.not_mem_nil, or_false] at ha
    rcases ha with rfl | rfl | rfl
    · simp [statedParties, List.mem_eraseDups]
    · simp [statedParties, List.mem_eraseDups]
    · exact hq
  have hnd : [Party.prover, .verifier, q].Nodup := by
    refine List.nodup_cons.mpr ⟨fun h => ?_, List.nodup_cons.mpr ⟨fun h => ?_, List.nodup_singleton q⟩⟩
    · simp only [List.mem_cons, List.not_mem_nil, or_false] at h
      rcases h with h | h
      · cases h
      · exact hne.1 h.symm
    · simp only [List.mem_cons, List.not_mem_nil, or_false] at h
      exact hne.2 h.symm
  have := hnd.length_le_of_subset hsub
  simp at this
  omega

variable {S : Spec} (id : String) (most : S.Params → Nat) (read : ByteArray → Flock.V S.Statement) (pp : S.Params)
  (G : S.Statement → Run → Prop) (δ : ℝ≥0∞) (device : Party → Nat → Device)

theorem start_rel {st₀ : State} {e₀ : Entry} (hpre : Pre st₀) :
    Rel device st₀ (replay st₀.run.log (count₀ st₀) e₀.time) st₀ (preState device st₀ e₀.time (count₀ st₀)) := by
  obtain ⟨hl, hw, hk, hb, ha, hs⟩ := preState_facts device st₀ e₀.time (count₀ st₀)
  have hc := preState_count device st₀ e₀.time (count₀ st₀)
  refine ⟨⟨#[], by simp, by simp [hl], by simp⟩, by rw [hw]; omega, by rw [hk]; rfl, ?_, hpre.bit, hb, ?_, by omega⟩
  · funext t
    rw [ha t]
    split
    · rfl
    · exact hpre.arr t (by unfold count₀ at *; omega)
  · rw [trList_cons _ (by simp only [seenAt]; omega)]
    have h1 : trS device st₀ (seenAt device (preState device st₀ e₀.time (count₀ st₀))) = seenAt device st₀ := by
      unfold trS
      rw [if_pos (by simp only [seenAt]; omega)]
    have h2 : trList device st₀ (preState device st₀ e₀.time (count₀ st₀)).seen = st₀.seen := by
      unfold trList
      rw [List.filter_eq_nil_iff.mpr (fun s hs' => by have := hs s hs'; simp; omega)]
      rfl
    rw [h1, h2]

/-- **At the state where the verifier holds its statement, the stated run is accepted badly with probability at most
`δ`**: as often as the list of `S` alone is, against the list prover that replays the stated run so far. -/
theorem stop_le (hlen : (statedParties S).length ≤ 2) (hprov : .prover ∈ S.parties)
    (hS : ∀ x device fuel, S.SoundFor pp x device fuel (fun run => G x (resultOf run.log)) δ) (P : Prover)
    (fuel : Nat) {st₀ : State} (hpre : Pre st₀) (hstop : Stop most read pp st₀) :
    Game.prob (StatedBad read G) (gameOf [.verifier, .prover] (algT id most read pp) device fuel st₀)
      (playOf [.verifier, .prover] (algT id most read pp) device P fuel st₀) ≤ δ := by
  obtain ⟨e₀, x₀, hm, hf, hr⟩ := hstop
  have hO := hpre.ofv
  unfold OfV at hO
  rw [hm] at hO
  have hst : Start st₀ (replay st₀.run.log (count₀ st₀) e₀.time) e₀ :=
    ⟨hpre.senders, replay_senders _ _ _, hpre.kept, size_replay _ _ _, hO, hpre.inside _, hm⟩
  refine (stated_le_list id most read pp G P e₀.time hst hlen (parties_two hlen) hf hr fuel st₀ _
    (start_rel device hpre)).trans ?_
  rw [← pre_iter pp device st₀ e₀.time P x₀ _ (count₀ st₀) le_rfl fuel]
  have hL := (ListWith.listSoundWith [S] ((pp, ()) : (Spec.list [S]).Params) ((x₀, ()) : (Spec.list [S]).Statement) 0
    (G x₀) δ).1 rfl hprov (fun device fuel => hS x₀ device fuel) ⟨fun h => absurd rfl h, trivial⟩ device
    (count₀ st₀ + fuel)
  refine le_of_eq_of_le ?_ ((soundFor_iff _ _ _ _ _ _ _).mp hL (listProver device P st₀ e₀.time))
  refine (prob_same _ _ ?_ _ _ _ _).symm
  intro q
  have hpv := parties_two hlen
  simp only [Spec.list, List.mem_eraseDups, List.mem_cons, List.flatMap_cons, List.flatMap_nil, List.append_nil,
    List.not_mem_nil, or_false]
  constructor
  · rintro (rfl | hq)
    · exact .inl rfl
    · exact hpv q (by simp [statedParties, List.mem_eraseDups, hq]) |>.elim (fun h => .inr h) (fun h => .inl h)
  · rintro (rfl | rfl)
    · exact .inl rfl
    · exact .inr hprov

theorem waiting_at {st : State} (hlen : (statedParties S).length ≤ 2) (hI : Pre st) (hns : ¬ Stop most read pp st)
    (r : Nat → Option ByteArray) :
    Waiting (build (S.stated id most read) pp .verifier () () (holdsAt device st .verifier)
      (deviceAt device st .verifier r)) := by
  refine verifier_pre most read pp hlen (fun e he => ?_) (fun ⟨e, x, hm, hf, hr⟩ => ?_) _
  · rw [holdsAt_eq] at he
    obtain ⟨e', he', rfl⟩ := Array.mem_map.mp he
    exact hI.senders e' (Array.mem_filter.mp he').1
  · rw [holdsAt_eq, message_map _ _ (stamp_run _ _)] at hm
    cases hm' : (st.run.log.of .verifier).message 0 with
    | none => rw [hm'] at hm; cases hm
    | some e' =>
      rw [hm'] at hm
      cases hm
      exact hns ⟨e', x, hm', hf, hr⟩

end Two

/-- **A stated spec with two parties is sound for its spec's property of the run inside**: where `S`'s parties are
among the prover and the verifier and hold the prover, and `S` is sound at `δ` for `G x` on every statement `x`, on
every device family and fuel, the stated spec is sound at `δ` for: the verifier's first message reads to a statement
`x`, and `G x` holds of the run of `S` inside. -/
def StatedSoundTwo : Prop :=
  ∀ (S : Spec) (id : String) (most : S.Params → Nat) (read : ByteArray → Flock.V S.Statement) (pp : S.Params)
    (G : S.Statement → Run → Prop) (δ : ℝ≥0∞),
    (S.parties ++ [Party.prover, .verifier]).eraseDups.length ≤ 2 → .prover ∈ S.parties →
    (∀ x device fuel, S.SoundFor pp x device fuel (fun run => G x (resultOf run.log)) δ) →
    ∀ device fuel, (S.stated id most read).SoundFor pp () device fuel
      (fun run => ∃ e, (run.log.of .verifier).message 0 = some e ∧ ∃ x, read e.bytes = .ok x ∧
        G x (resultOf (run.log.inside 1))) δ

theorem statedSoundTwo : StatedSoundTwo := by
  intro S id most read pp G δ hlen hprov hS device fuel
  refine (soundFor_iff _ _ _ _ _ _ _).mpr fun P => ?_
  have hpv := parties_two hlen
  refine le_of_eq_of_le (prob_same _ _ (l' := [.verifier, .prover]) (fun q => ?_) _ _ _ _) ?_
  · show q ∈ statedParties S ↔ _
    simp only [List.mem_cons, List.not_mem_nil, or_false]
    constructor
    · intro hq
      exact (hpv q hq).elim .inr .inl
    · rintro (rfl | rfl) <;> simp [statedParties, List.mem_eraseDups]
  refine prob_gameOf_le_inv [.verifier, .prover] device (algT id most read pp) P Pre (Stop most read pp)
    (StatedBad read G) δ (fun fuel st hI hs => stop_le id most read pp G δ device hlen hprov hS P fuel hI hs)
    (fun st hI _ hb => by simp [StatedBad, hI.bit] at hb) (fun st r R hI hns hstep hb => ?_)
    (fun st r R hI hns hstep c => hI.next device (step_pre (waiting_at id most read pp device hlen hI hns _) hstep) _ c)
    fuel {} pre_empty
  have := step_pre_inl (waiting_at id most read pp device hlen hI hns _) hI.bit hstep
  simp [StatedBad, this] at hb

end Core.Spec
