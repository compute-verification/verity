module

public import Proofs.Properties.Spec.Also
public import Proofs.Properties.Spec.Adaptive

/-!
# An adaptive spec's soundness from its spec's, at any error

Two games coupled by a relation of their states (`prob_couple`): where related states step on one randomness to
related states, or the first ends with the event only where the second does, the first has the event with
probability at most the second's.
-/

@[expose] public section

namespace Core.Spec

open Verity AllSim AllWith Properties.Spec.Loop
open scoped ENNReal

section Couple

/-- The step of the game of `alg` among `l` at `st` against `P`, with the randomness `r`. -/
abbrev stepOf {W : Type} (l : List Party) (alg : (p : Party) → p.Reads W → Algorithm) (device : Party → Nat → Capabilities)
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
  (alg₂ : (p : Party) → p.Reads W₂ → Algorithm) (device : Party → Nat → Capabilities) (P₁ P₂ : Prover)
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

variable (K : Nat)

/-- A path with the runs at places 0 and `K` swapped: the run of `S` at place `K` of the adaptive spec's order is the run
at place 0 of the list's. -/
def sw : Path → Path
  | [] => []
  | a :: r => (if a = 0 then K else if a = K then 0 else a) :: r

/-- An entry with its path swapped. -/
abbrev swE (e : Entry) : Entry := { e with run := sw K e.run }

/-- A move with its path swapped. -/
def swM : Move → Move
  | .send r place receivers bytes spec program kept => .send (sw K r) place receivers bytes spec program kept
  | .output r place result => .output (sw K r) place result
  | .abort r place reason => .abort (sw K r) place reason
  | m => m

theorem sw_K (r : Path) : sw K (K :: r) = 0 :: r := by
  simp only [sw]
  split_ifs <;> simp_all

theorem sw_sw (r : Path) : sw K (sw K r) = r := by
  rcases r with _ | ⟨a, r⟩
  · rfl
  · simp only [sw, List.cons.injEq, and_true]
    split_ifs <;> omega

theorem swE_swE (e : Entry) : swE K (swE K e) = e := by
  simp [swE, sw_sw]

theorem sw_nil {r : Path} : sw K r = [] ↔ r = [] := by
  rcases r with _ | ⟨a, r⟩ <;> simp [sw]

theorem into_sw0 (e : Entry) :
    (match (swE K e).run with
      | first :: rest => if first == 0 then some { swE K e with run := rest } else none
      | [] => none) =
    (match e.run with
      | first :: rest => if first == K then some { e with run := rest } else none
      | [] => none) := by
  obtain ⟨r, _, _, _, _, _⟩ := e
  rcases r with _ | ⟨a, r⟩
  · rfl
  · simp only [sw, beq_iff_eq]
    split_ifs <;> first | rfl | omega

theorem inside_sw (M : Log) : Log.inside (M.map (swE K)) 0 = M.inside K := by
  apply Array.ext'
  simp only [Log.inside, Array.toList_filterMap, Array.toList_map, List.filterMap_map]
  exact List.filterMap_congr fun e _ => into_sw0 K e

theorem outside_sw (M : Log) : Log.outside (M.map (swE K)) 0 = (M.outside K).map (swE K) := by
  apply Array.ext'
  simp only [Log.outside, Array.toList_filter, Array.toList_map, List.filter_map]
  congr 1
  apply List.filter_congr
  intro e _
  obtain ⟨r, _, _, _, _, _⟩ := e
  rcases r with _ | ⟨a, r⟩
  · rfl
  · show ((sw K (a :: r)).head? != some 0) = ((a :: r).head? != some K)
    simp only [sw]
    split_ifs <;> simp [bne] <;> omega

theorem of_sw (M : Log) (q : Party) : Log.of (M.map (swE K)) q = (M.of q).map (swE K) := by
  apply Array.ext'
  simp only [Log.of, Array.toList_filter, Array.toList_map, List.filter_map]
  rfl

theorem find_sw (M : Log) (p : Entry → Bool) (hp : ∀ e, p (swE K e) = p e) :
    (M.map (swE K)).find? p = (M.find? p).map (swE K) := by
  rw [Array.find?_map, show p ∘ swE K = p from funext hp]

theorem real_swM (m : Move) : real (swM K m) = real m := by
  cases m <;> rfl

theorem swM_under0 (m : Move) : swM K (m.under 0) = m.under K := by
  cases m <;> simp [swM, Move.under, sw]

end Swap

section Verifier

variable (K : Nat)

/-- **The verifier's last move in the adaptive spec beside the list's**: both its output at the round after the run of
`S`, the adaptive spec's result accepting only where the list's does. -/
def LastRel (a b : Move) : Prop :=
  ∃ r r' : Flock.V Unit, a = .output [] (K + 1) r' ∧ b = .output [] 1 r ∧ (r' = .ok () → r = .ok ())

/-- The verifier's moves in the two games: one move of the run of `S`, at place `K` and at place 0, or its last move
(`LastRel`). -/
def VRel (a b : Move) : Prop := (∃ i : Move, a = i.under K ∧ b = i.under 0) ∨ LastRel K a b

theorem extract_one (h : Held) (hs : h.size = K) (b : Option Stamped) :
    (h.push b).extract K (h.push b).size = #[].push b := by
  apply Array.ext'
  simp [Array.toList_extract, hs]

theorem lastMove_rel (d : Capabilities) (id lid : String) (M : Log) (h : Held) (hs : h.size = K) (b : Option Stamped)
    (hno : ∀ e ∈ M, e.run = [] → e.sender ≠ .verifier) :
    LastRel K (lastMove .verifier d id (checkAt K) M (h.push b))
      (lastMove .verifier d lid (fun view => if view.held.accepts then pure () else throw ALL) (M.map (swE K))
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
  have hn2 : (M.map (swE K)).find? (fun e => e.run.isEmpty && e.place == (#[].push b : Held).size &&
      e.sender == .verifier && e.receivers.isEmpty) = none := by
    rw [Array.find?_eq_none]
    intro e he
    obtain ⟨e', he', rfl⟩ := Array.mem_map.mp he
    cases hr : e'.run.isEmpty
    · have hr' : (sw K e'.run).isEmpty = false := by
        cases h0 : sw K e'.run with
        | nil => rw [(sw_nil K).mp h0] at hr; cases hr
        | cons _ _ => rfl
      simp [hr']
    · have : e'.sender ≠ .verifier := hno e' he' (List.isEmpty_iff.mp hr)
      simp [this]
  have hstray := find_sw K M (fun e => e.sender != .verifier) (fun _ => rfl)
  unfold lastMove
  simp only [bne_self_eq_false, Bool.false_eq_true, ite_false, hn1, hn2, hstray]
  have hsz : (h.push b).size = K + 1 := by simp [hs]
  refine ⟨_, _, by rw [hsz], rfl, fun hok => ?_⟩
  cases hf : M.find? (fun e => e.sender != .verifier) with
  | some stray => simp [hf, throw, throwThe, MonadExceptOf.throw] at hok
  | none =>
    simp only [hf, Option.map_none] at hok ⊢
    simp only [checkAt, extract_one K h hs b] at hok
    split at hok
    · simp [throw, throwThe, MonadExceptOf.throw] at hok
    · split at hok
      · next hacc =>
        rw [hacc]
        rfl
      · simp [throw, throwThe, MonadExceptOf.throw] at hok

/-- The list's check of its last round. -/
abbrev allCheck : View Unit → Flock.V Unit := fun view => if view.held.accepts then pure () else throw ALL

theorem all_one_walk (S : Spec) (pp : S.Params) (x : S.Statement) (M : Log) (d : Capabilities) :
    build (Spec.all [S]) ((pp, ()) : (Spec.all [S]).Params) .verifier ((x, ()) : (Spec.all [S]).Statement) () M d =
      match innerOf d S.id S.parties (S.order pp x) (M.inside 0) with
      | .done bit => lastMove .verifier d (Spec.all [S]).id allCheck (M.outside 0) (#[].push bit)
      | .wait wake senders => .wait wake senders
      | move => move.under 0 := by
  simp only [build, Spec.all, Specs.runs, Spec.run]
  rw [walk_run]
  simp only [Array.size_empty]
  generalize innerOf d S.id S.parties (S.order pp x) (M.inside 0) = m
  cases m <;> simp only [walk_last] <;> rfl

theorem adaptive_one_walk (S : Spec) (id : String) (pp : S.Params) (x : S.Statement) (L : Log) (h : Held) (d : Capabilities)
    (hs : h.size = K) :
    runAt S id pp d x K L h =
      match innerOf d S.id S.parties (S.order pp x) (L.inside K) with
      | .done bit => lastMove .verifier d id (checkAt K) (L.outside K) (h.push bit)
      | .wait wake senders => .wait wake senders
      | move => move.under K := by
  simp only [runAt, Spec.run]
  rw [walk_run, hs]
  generalize innerOf d S.id S.parties (S.order pp x) (L.inside K) = m
  cases m <;> simp only [walk_last] <;> rfl

/-- **The adaptive verifier's move in the run of `S` beside the list's**, where the list's verifier holds what the
adaptive one has left after the messages before the run, with its paths swapped, and holds no entry of the run itself of
its own. -/
theorem verifier_rel (S : Spec) (id : String) (pp : S.Params) (x : S.Statement) (L : Log) (h : Held) (d : Capabilities)
    (hs : h.size = K) (hno : ∀ e ∈ L, e.run = [] → e.sender ≠ .verifier) :
    VRel K (runAt S id pp d x K L h)
      (build (Spec.all [S]) ((pp, ()) : (Spec.all [S]).Params) .verifier ((x, ()) : (Spec.all [S]).Statement) ()
        (L.map (swE K)) d) := by
  rw [adaptive_one_walk K S id pp x L h d hs, all_one_walk, inside_sw, outside_sw]
  generalize innerOf d S.id S.parties (S.order pp x) (L.inside K) = m
  cases m with
  | done bit =>
    exact Or.inr (lastMove_rel K d id _ (L.outside K) h hs bit fun e he => hno e (Array.mem_filter.mp he).1)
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

variable (K : Nat)

/-- The positions before every move of the run of `S` at place `K` and every last move: inside a run at a place before
`K`, or a message at a place before `K`. -/
def lpos : List Nat → Bool
  | [] => false
  | a :: r => decide (a < K) || (a == K && r.isEmpty)

/-- A real move the prover makes at a position `lpos` takes. -/
def least (m : Move) : Bool := real m && lpos K m.position

/-- A position with its path swapped. -/
def swP (p : List Nat) : List Nat := if p.length = 1 then p else sw K p

theorem position_swM (m : Move) : (swM K m).position = swP K m.position := by
  rcases m with ⟨_ | ⟨a, run⟩, place⟩ | ⟨_ | ⟨a, run⟩, place⟩ | ⟨_ | ⟨a, run⟩, place⟩ | _ | _ | _ <;>
    simp [swM, sw, swP, Move.position]

theorem lpos_false {a : Nat} {r : List Nat} (h : lpos K (a :: r) = false) : K ≤ a ∧ (a = K → r ≠ []) := by
  simp only [lpos, Bool.or_eq_false_iff, decide_eq_false_iff_not, Nat.not_lt, Bool.and_eq_false_iff, beq_eq_false_iff_ne,
    ne_eq, List.isEmpty_eq_false_iff] at h
  refine ⟨h.1, fun he => ?_⟩
  rcases h.2 with h | h
  · exact absurd he h
  · exact h

theorem lpos_true {a : Nat} {r : List Nat} (h : lpos K (a :: r) = true) : a < K ∨ (a = K ∧ r = []) := by
  simpa [lpos] using h

theorem swP_inner {a : Nat} {r : List Nat} (hK : 0 < K) (h : lpos K (a :: r) = false) :
    (a = K ∧ r ≠ [] ∧ swP K (a :: r) = 0 :: r) ∨ (K < a ∧ swP K (a :: r) = a :: r) := by
  obtain ⟨h1, h2⟩ := lpos_false K h
  rcases Nat.eq_or_lt_of_le h1 with rfl | hlt
  · have hr := h2 rfl
    refine .inl ⟨rfl, hr, ?_⟩
    rcases r with _ | ⟨c, r⟩
    · exact absurd rfl hr
    · simp [swP, sw, Nat.pos_iff_ne_zero.mp hK]
  · refine .inr ⟨hlt, ?_⟩
    rcases r with _ | ⟨c, r⟩
    · simp [swP]
    · simp [swP, sw, show a ≠ 0 by omega, show a ≠ K by omega]

/-- **A prover's move that is not `least` keeps its order against the run of `S` once its path is swapped.** -/
theorem lt_inner_iff (hK : 0 < K) {m i : Move} (hm : real m = true) (hl : least K m = false) (hi : real i = true) :
    m.position < (i.under K).position ↔ (swM K m).position < (i.under 0).position := by
  rw [position_under i K hi, position_under i 0 hi, position_swM]
  have hne' := position_ne_nil m hm
  generalize i.position = q
  have hl' : lpos K m.position = false := by simpa [least, hm] using hl
  generalize m.position = p at hl' hne' ⊢
  rcases p with _ | ⟨a, r⟩
  · exact absurd rfl hne'
  rcases swP_inner K hK hl' with ⟨rfl, -, hs⟩ | ⟨hlt, hs⟩ <;> rw [hs] <;> simp [List.cons_lt_cons_iff]
  omega

theorem lt_last_iff (hK : 0 < K) {m : Move} (hm : real m = true) (hl : least K m = false) :
    m.position < [K + 1] ↔ (swM K m).position < [1] := by
  rw [position_swM]
  have hl' : lpos K m.position = false := by simpa [least, hm] using hl
  have hne := position_ne_nil m hm
  generalize m.position = p at hl' hne ⊢
  rcases p with _ | ⟨a, r⟩
  · exact absurd rfl hne
  rcases swP_inner K hK hl' with ⟨rfl, -, hs⟩ | ⟨hlt, hs⟩ <;> rw [hs] <;> simp [List.cons_lt_cons_iff]
  omega

theorem least_lt_inner {m i : Move} (hl : least K m = true) (hi : real i = true) :
    m.position < (i.under K).position := by
  rw [position_under i K hi]
  have hne := position_ne_nil i hi
  generalize i.position = q at hne ⊢
  have hl' : lpos K m.position = true := by
    simp only [least, Bool.and_eq_true] at hl
    exact hl.2
  generalize m.position = p at hl'
  rcases p with _ | ⟨a, r⟩
  · simp [lpos] at hl'
  rcases lpos_true K hl' with h | ⟨rfl, rfl⟩
  · simp [List.cons_lt_cons_iff, h]
  · rcases q with _ | ⟨c, q⟩
    · exact absurd rfl hne
    · simp [List.cons_lt_cons_iff]

theorem least_lt_last {m : Move} (hl : least K m = true) : m.position < [K + 1] := by
  have hl' : lpos K m.position = true := by
    simp only [least, Bool.and_eq_true] at hl
    exact hl.2
  generalize m.position = p at hl'
  rcases p with _ | ⟨a, r⟩
  · simp [lpos] at hl'
  rcases lpos_true K hl' with h | ⟨rfl, rfl⟩
  · simp [List.cons_lt_cons_iff]
    omega
  · simp [List.cons_lt_cons_iff]

end Pick

section Step

variable (K : Nat)

/-- A step of the adaptive spec's run beside the list's that goes on: both push one entry, the list's with its path
swapped, and store the same, or both wait. -/
def Next (runT runL RT RL : Run) : Prop :=
  RT.bit = runT.bit ∧ RL.bit = runL.bit ∧
  ((∃ e t, RT.log = runT.log.push e ∧ RL.log = runL.log.push (swE K e) ∧ RT.waits = runT.waits ∧
      RL.waits = runL.waits ∧ RT.kept = t ++ runT.kept ∧ RL.kept = t ++ runL.kept ∧
      (e.run = [] → e.sender = .prover)) ∨
    (RT.log = runT.log ∧ RL.log = runL.log ∧ RT.waits = runT.waits + 1 ∧ RL.waits = runL.waits + 1 ∧
      RT.kept = runT.kept ∧ RL.kept = runL.kept))

/-- **The two steps**: where the adaptive spec's goes on, the list's goes on beside it (`Next`); where it ends with bit
1, the list's ends with bit 1, each pushing an entry of the run itself. -/
def Out (runT runL : Run) (oT oL : Run ⊕ Run) : Prop :=
  (∀ RT, oT = .inr RT → ∃ RL, oL = .inr RL ∧ Next K runT runL RT RL) ∧
  (∀ RT, oT = .inl RT → RT.bit = true → ∃ RL, oL = .inl RL ∧ RL.bit = true ∧
    ∃ eT eL, RT.log = runT.log.push eT ∧ RL.log = runL.log.push eL ∧ eT.run = [] ∧ eL.run = [])

theorem kept_cons (kept : Bool) (x : Party × String × ByteArray) (l : List (Party × String × ByteArray)) :
    (if kept then x :: l else l) = (if kept then [x] else []) ++ l := by
  cases kept <;> rfl

variable (send : Party → String → Option String → ByteArray → Flock.V ByteArray) (runT runL : Run)
  (hc : runT.log.size + runT.waits = runL.log.size + runL.waits) (hbit : runT.bit = false)
include hc hbit

theorem out_prover {fT fL : Bool} {LT LL : List (Party × Move)} {pm : Move} (hr : real pm = true)
    (hT : pickOf fT LT = some (.prover, pm)) (hL : pickOf fL LL = some (.prover, swM K pm)) :
    Out K runT runL (step send fT LT runT) (step send fL LL runL) := by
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

theorem out_inner {fT fL : Bool} {LT LL : List (Party × Move)} {i : Move} {q : Party} (hr : real i = true)
    (hT : pickOf fT LT = some (q, i.under K)) (hL : pickOf fL LL = some (q, i.under 0)) :
    Out K runT runL (step send fT LT runT) (step send fL LL runL) := by
  unfold step Out
  rw [hT, hL]
  rcases i with ⟨r, place, rc, bytes, spec, pg, kept⟩ | ⟨r, place, res⟩ | ⟨r, place, why⟩ | _ | _ | _
  · simp only [Move.under]
    cases hs : send q spec pg bytes with
    | ok sent =>
      refine ⟨fun RT h => ?_, fun RT h _ => (by cases h)⟩
      cases h
      refine ⟨_, rfl, rfl, rfl, Or.inl ⟨⟨K :: r, place, q, rc, sent, runT.log.size + runT.waits⟩,
        if kept then [(q, spec, sent)] else [], rfl, ?_, rfl, rfl, kept_cons _ _ _, kept_cons _ _ _,
        fun h => by cases h⟩⟩
      simp [hc, swE, sw_K]
    | error why =>
      exact ⟨fun RT h => (by cases h), fun RT h hb => (by cases h; simp [hbit] at hb)⟩
  · by_cases hq : q = .verifier
    · subst hq
      simp only [Move.under, List.isEmpty_cons, Bool.false_eq_true, ite_false]
      refine ⟨fun RT h => ?_, fun RT h _ => (by cases h)⟩
      cases h
      refine ⟨_, rfl, rfl, rfl, Or.inl ⟨⟨K :: r, place, .verifier, [], if res.isOk then ACCEPT else REJECT,
        runT.log.size + runT.waits⟩, [], rfl, ?_, rfl, rfl, rfl, rfl, fun h => by cases h⟩⟩
      simp [hc, swE, sw_K]
    · cases q with
      | verifier => exact absurd rfl hq
      | prover => exact ⟨fun RT h => (by cases h), fun RT h hb => (by cases h; simp [hbit] at hb)⟩
      | attester n => exact ⟨fun RT h => (by cases h), fun RT h hb => (by cases h; simp [hbit] at hb)⟩
  · exact ⟨fun RT h => (by cases h), fun RT h hb => (by cases h; simp [hbit] at hb)⟩
  all_goals simp [real] at hr

theorem out_last {fT fL : Bool} {LT LL : List (Party × Move)} {r r' : Flock.V Unit} (hok : r' = .ok () → r = .ok ())
    (hT : pickOf fT LT = some (.verifier, .output [] (K + 1) r'))
    (hL : pickOf fL LL = some (.verifier, .output [] 1 r)) :
    Out K runT runL (step send fT LT runT) (step send fL LL runL) := by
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
    Out K runT runL (step send fT L runT) (step send fL L runL) := by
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

theorem swM_not_real {m : Move} (h : real m = false) : swM K m = m := by
  cases m <;> simp_all [real, swM]

theorem pick2_first {f : Bool} {a m : Move} (h : (f && real m) = true) : pick2 f a m = some (.prover, m) := by
  simp [pick2, h]

theorem pick2_rest {f : Bool} {a m : Move} (h : (f && real m) = false) :
    pick2 f a m = if real a && real m then (if m.position < a.position then some (.prover, m) else some (.verifier, a))
      else if real a then some (.verifier, a) else if real m then some (.prover, m) else none := by
  simp [pick2, h]

include hc hbit

/-- **A step of the verifier and the prover in the adaptive spec's run, beside the list's**: where the verifier's moves
are related (`VRel`), and the list prover's move is the adaptive one's with its path swapped, first where the adaptive one
asks to be or its move is `least`. -/
theorem step_two (f : Bool) (a b pm : Move) (hab : VRel 1 a b) :
    Out 1 runT runL (step send f [(.verifier, a), (.prover, pm)] runT)
      (step send (f || least 1 pm) [(.verifier, b), (.prover, swM 1 pm)] runL) := by
  have hT := pickOf_two f a pm
  have hL := pickOf_two (f || least 1 pm) b (swM 1 pm)
  have hrs := real_swM 1 pm
  by_cases hpf : (f && real pm) = true
  · have hpf' : ((f || least 1 pm) && real (swM 1 pm)) = true := by
      simp only [Bool.and_eq_true, Bool.or_eq_true] at hpf ⊢
      exact ⟨Or.inl hpf.1, hrs.trans hpf.2⟩
    rw [pick2_first hpf] at hT
    rw [pick2_first hpf'] at hL
    exact out_prover 1 send runT runL hc hbit (by simp_all) hT hL
  · have hpf0 : (f && real pm) = false := by simpa using hpf
    rw [pick2_rest hpf0] at hT
    rcases hab with ⟨i, rfl, rfl⟩ | ⟨r, r', rfl, rfl, hok⟩
    · cases hri : real i <;> cases hrp : real pm
      · simp only [real_under, hri, hrp, Bool.and_false, ite_false, Bool.false_eq_true] at hT
        rw [swM_not_real 1 hrp, under_not_real hri] at hL ⊢
        rw [under_not_real hri] at hT ⊢
        have hL' : pickOf (f || least 1 pm) [(.verifier, i), (.prover, pm)] = none := by
          rw [hL]
          simp [pick2, hri, hrp]
        exact out_none 1 send runT runL hc hbit hT hL'
      · simp only [real_under, hri, hrp, Bool.and_true, Bool.false_and, ite_false, Bool.false_eq_true, ite_true] at hT
        have hL' : pick2 (f || least 1 pm) (i.under 0) (swM 1 pm) = some (.prover, swM 1 pm) := by
          simp [pick2, real_under, hri, hrs, hrp]
        rw [hL'] at hL
        exact out_prover 1 send runT runL hc hbit hrp hT hL
      · simp only [real_under, hri, hrp, Bool.and_false, ite_false, Bool.false_eq_true, ite_true] at hT
        have hL' : pick2 (f || least 1 pm) (i.under 0) (swM 1 pm) = some (.verifier, i.under 0) := by
          simp [pick2, real_under, hri, hrs, hrp]
        rw [hL'] at hL
        exact out_inner 1 send runT runL hc hbit hri hT hL
      · simp only [real_under, hri, hrp, Bool.and_self, ite_true] at hT
        by_cases hlt : pm.position < (i.under 1).position
        · rw [ite_cond_eq_true _ _ (eq_true hlt)] at hT
          have hL' : pick2 (f || least 1 pm) (i.under 0) (swM 1 pm) = some (.prover, swM 1 pm) := by
            cases hle : least 1 pm
            · have : (swM 1 pm).position < (i.under 0).position := (lt_inner_iff 1 Nat.one_pos hrp hle hri).mp hlt
              simp [pick2, real_under, hri, hrs, hrp, this]
            · simp [pick2, hrs, hrp, hle]
          rw [hL'] at hL
          exact out_prover 1 send runT runL hc hbit hrp hT hL
        · rw [ite_cond_eq_false _ _ (eq_false hlt)] at hT
          have hle : least 1 pm = false := by
            cases hle : least 1 pm
            · rfl
            · exact absurd (least_lt_inner 1 hle hri) hlt
          have : ¬ (swM 1 pm).position < (i.under 0).position := fun h => hlt ((lt_inner_iff 1 Nat.one_pos hrp hle hri).mpr h)
          have hL' : pick2 (f || least 1 pm) (i.under 0) (swM 1 pm) = some (.verifier, i.under 0) := by
            have hf : f = false := by simpa [hrp] using hpf0
            simp [pick2, real_under, hri, hrs, hrp, hle, hf, this]
          rw [hL'] at hL
          exact out_inner 1 send runT runL hc hbit hri hT hL
    · have hra : real (Move.output [] (1 + 1) r') = true := rfl
      have hrb : real (Move.output [] 1 r) = true := rfl
      cases hrp : real pm
      · simp only [hra, hrp, Bool.and_false, ite_false, Bool.false_eq_true, ite_true] at hT
        have hL' : pick2 (f || least 1 pm) (.output [] 1 r) (swM 1 pm) = some (.verifier, .output [] 1 r) := by
          simp [pick2, hrb, hrs, hrp]
        rw [hL'] at hL
        exact out_last 1 send runT runL hc hbit hok hT hL
      · simp only [hra, hrp, Bool.and_self, ite_true] at hT
        have hp2 : (Move.output [] (1 + 1) r').position = [1 + 1] := rfl
        have hp1 : (Move.output [] 1 r).position = [1] := rfl
        by_cases hlt : pm.position < [1 + 1]
        · rw [hp2, ite_cond_eq_true _ _ (eq_true hlt)] at hT
          have hL' : pick2 (f || least 1 pm) (.output [] 1 r) (swM 1 pm) = some (.prover, swM 1 pm) := by
            cases hle : least 1 pm
            · have : (swM 1 pm).position < [1] := (lt_last_iff 1 Nat.one_pos hrp hle).mp hlt
              simp [pick2, hrs, hrp, hp1, this]
            · simp [pick2, hrs, hrp, hle]
          rw [hL'] at hL
          exact out_prover 1 send runT runL hc hbit hrp hT hL
        · rw [hp2, ite_cond_eq_false _ _ (eq_false hlt)] at hT
          have hle : least 1 pm = false := by
            cases hle : least 1 pm
            · rfl
            · exact absurd (least_lt_last 1 hle) hlt
          have : ¬ (swM 1 pm).position < [1] := fun h => hlt ((lt_last_iff 1 Nat.one_pos hrp hle).mpr h)
          have hL' : pick2 (f || least 1 pm) (.output [] 1 r) (swM 1 pm) = some (.verifier, .output [] 1 r) := by
            have hf : f = false := by simpa [hrp] using hpf0
            simp [pick2, hrs, hrp, hle, hf, hp1, this, hrb]
          rw [hL'] at hL
          exact out_last 1 send runT runL hc hbit hok hT hL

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

theorem stamp_swE (K : Nat) (device : Party → Nat → Capabilities) (arrival : Nat → Party → Nat) (p : Party) (e : Entry) :
    stamp device arrival p (swE K e) = swE K (stamp device arrival p e) := rfl

end Logs

section Said

variable {S : Spec} {id : String} {most : S.Params → Nat} {read : ByteArray → Flock.V S.Statement} {pp : S.Params}

theorem said0_step (d : Capabilities) (hpv : ∀ q ∈ adaptiveParties S, q = .prover ∨ q = .verifier) {L : Log} {e : Entry}
    (hm : L.message 0 = some e) (hs : e.sender = .prover) (hf : e.bytes.size ≤ most pp) :
    (said0 S most pp).step .verifier d id (adaptiveParties S) () L #[] =
      .on (some e.bytes) (L.without 0) (#[].push (some ⟨e.bytes, e.time⟩)) := by
  have hread : (said0 S most pp).read (adaptiveParties S) = true := by
    simp only [Message.read, Bool.and_eq_true, List.all_eq_true]
    refine ⟨fun q hq => ?_, by simp⟩
    rcases hpv q hq with rfl | rfl <;> simp [Message.holds]
  unfold Message.step
  simp only [Array.size_empty, hm, hs, bne_self_eq_false, Bool.false_eq_true,
    ite_false, Message.fits, hread, ite_true]
  simp [hf]

/-- **The adaptive verifier's move once it holds the statement**: the walk of the run of `S` on it, at place 1. -/
theorem adaptive_verifier (d : Capabilities) (hlen : (adaptiveParties S).length ≤ 2)
    (hpv : ∀ q ∈ adaptiveParties S, q = .prover ∨ q = .verifier) {L : Log} {e : Entry} {x : S.Statement}
    (hm : L.message 0 = some e) (hs : e.sender = .prover) (hf : e.bytes.size ≤ most pp) (hr : read e.bytes = .ok x) :
    build (S.adaptive id most read) pp .verifier () () L d =
      runAt S id pp d x 1 (L.without 0) (#[].push (some ⟨e.bytes, e.time⟩)) :=
  adaptive_two_ok hlen (said0_step d hpv hm hs hf) hr

end Said

section Prover

variable (K : Nat) (device : Party → Nat → Capabilities) (P : Prover) (st₀ : State) (t₀ : Nat)

/-- The messages and waits of the adaptive run when its statement is fixed. -/
abbrev count₀ : Nat := st₀.run.log.size + st₀.run.waits

/-- The receivers of the list's replay of the entry `e`: none where another party sent it, and else `e`'s, but for the
verifier where it is the statement (the run itself's message at time `t₀`). -/
def rcM (t₀ : Nat) (e : Entry) : List Party :=
  if e.sender ≠ .prover then [] else if e.time = t₀ ∧ e.run = [] then e.receivers.filter (· != .verifier)
  else e.receivers

/-- The entry the list's replay of the log `L` pushes at its step `j`: `L`'s message at time `j`, with its path
swapped, from the prover to `rcM`, and else a message to no one. -/
def preEntry (L : Log) (t₀ j : Nat) : Entry :=
  match L.toList.find? (·.time == j) with
  | some e => ⟨sw K e.run, e.place, .prover, rcM t₀ e, e.bytes, j⟩
  | none => ⟨[], 0, .prover, [], .empty, j⟩

/-- The list's replay of the log `L` over `c` steps. -/
def replay (L : Log) (c t₀ : Nat) : Log := ((List.range c).map (preEntry K L t₀)).toArray

def preMove (j : Nat) : Move :=
  let e := preEntry K st₀.run.log t₀ j
  .send e.run e.place e.receivers e.bytes "" none false

def preTurn (j : Nat) : Turn where
  move := preMove K st₀ t₀ j
  first := true
  flip := 0
  arrival := st₀.arrival j
  observed := fun _ => .empty
  program := fun _ _ bytes => pure bytes

/-- What the adaptive prover has of its run where the list prover has `s`. -/
def trS (s : Seen) : Seen :=
  if s.messages + s.waits = count₀ st₀ then seenAt device st₀
  else
    { held := (seenAt device st₀).held ++ (s.held.extract (count₀ st₀) s.held.size).map (swE K)
      messages := s.messages - count₀ st₀ + st₀.run.log.size
      waits := s.waits + st₀.run.waits
      kept := fun id => (s.kept id).or ((seenAt device st₀).kept id)
      coins := s.coins }

/-- What the adaptive prover has had of its run where the list prover has had `l`. -/
def trList (l : List Seen) : List Seen :=
  (l.filter fun s => count₀ st₀ ≤ s.messages + s.waits).map (trS K device st₀) ++ st₀.seen

/-- The list prover's turn for the adaptive prover's: its move with its path swapped, first where it is `least`. -/
def mainTurn (t : Turn) : Turn := { t with move := swM K t.move, first := t.first || least K t.move }

/-- **The list prover** for the adaptive prover `P` from the adaptive run's state `st₀`: it replays `st₀`'s run, and then
plays `P` on what `P` would have of the adaptive run. -/
def allProver : Prover := fun l =>
  let s := l.headD ⟨#[], 0, 0, fun _ => none, .empty⟩
  if s.messages + s.waits < count₀ st₀ then preTurn K st₀ t₀ (s.messages + s.waits)
  else mainTurn K (P (trList K device st₀ l))

end Prover

section Rel

variable (K : Nat) (device : Party → Nat → Capabilities) (st₀ : State) (preL : Log) (e₀ : Entry)

/-- **The adaptive run's state `σT` beside the list's `σL`**, the adaptive run having been at `st₀` where the list's had
replayed it as `preL`: since then both pushed the same entries, the list's with their paths swapped, and stored the
same, and the adaptive prover has what the list prover's turn reads of the run (`trList`). -/
structure Rel (σT σL : State) : Prop where
  log : ∃ sfx : Log, σT.run.log = st₀.run.log ++ sfx ∧ σL.run.log = preL ++ sfx.map (swE K) ∧
    ∀ e ∈ sfx, e.run = [] → e.sender = .prover
  waits : σT.run.waits = σL.run.waits + st₀.run.waits
  kept : σT.run.kept = σL.run.kept ++ st₀.run.kept
  arr : σT.arrival = σL.arrival
  bitT : σT.run.bit = false
  bitL : σL.run.bit = false
  seen : trList K device st₀ (seenAt device σL :: σL.seen) = seenAt device σT :: σT.seen
  ge : count₀ st₀ ≤ σL.run.log.size + σL.run.waits

/-- What the adaptive run at `st₀` and the list's replay `preL` of it share: every message is the prover's, the
verifier holds `e₀` as its first message, and the replay holds what the adaptive run does, its paths swapped, but for
`e₀`. -/
structure Start : Prop where
  senders : ∀ e ∈ st₀.run.log, e.sender = .prover
  psenders : ∀ e ∈ preL, e.sender = .prover
  kept : ∀ k ∈ st₀.run.kept, k.1 = .prover
  size : preL.size = count₀ st₀
  ofv : Log.of preL .verifier = ((st₀.run.log.of .verifier).without 0).map (swE K)
  inside : preL.inside 0 = st₀.run.log.inside K
  msg : (st₀.run.log.of .verifier).message 0 = some e₀

variable {K device st₀ preL e₀}

theorem stamp_run (arrival : Nat → Party → Nat) (p : Party) :
    ∀ e, (stamp device arrival p e).run = e.run ∧ (stamp device arrival p e).place = e.place := fun _ => ⟨rfl, rfl⟩

theorem Rel.count {σT σL : State} (hsize : preL.size = count₀ st₀) (h : Rel K device st₀ preL σT σL) :
    σT.run.log.size + σT.run.waits = σL.run.log.size + σL.run.waits := by
  obtain ⟨sfx, h1, h2, -⟩ := h.log
  rw [h1, h2, h.waits]
  simp only [Array.size_append, Array.size_map, hsize, count₀]
  omega

theorem Rel.msgV {σT σL : State} (hst : Start K st₀ preL e₀) (h : Rel K device st₀ preL σT σL) :
    (holdsAt device σT .verifier).message 0 = some (stamp device σT.arrival .verifier e₀) := by
  obtain ⟨sfx, h1, -, -⟩ := h.log
  rw [holdsAt_eq, h1, of_append, Array.map_append, message_append_of _ (by rw [message_map _ _ (stamp_run _ _), hst.msg]; rfl),
    message_map _ _ (stamp_run _ _), hst.msg]
  rfl

theorem Rel.holdsV {σT σL : State} (hst : Start K st₀ preL e₀) (h : Rel K device st₀ preL σT σL) :
    holdsAt device σL .verifier = ((holdsAt device σT .verifier).without 0).map (swE K) := by
  obtain ⟨sfx, h1, h2, -⟩ := h.log
  rw [holdsAt_eq, holdsAt_eq, h1, h2, of_append, of_append, hst.ofv, of_sw, Array.map_append, Array.map_append,
    without_append_of (by rw [message_map _ _ (stamp_run _ _), hst.msg]; rfl), without_map _ (stamp_run _ _),
    Array.map_append, h.arr, Array.map_map, Array.map_map, Array.map_map, Array.map_map]
  rfl

theorem Rel.deviceV {σT σL : State} (hsize : preL.size = count₀ st₀) (hkept : ∀ k ∈ st₀.run.kept, k.1 = .prover)
    (h : Rel K device st₀ preL σT σL) {q : Party} (hq : q ≠ .prover) (r : Nat → Option ByteArray) :
    deviceAt device σT q r = deviceAt device σL q r := by
  unfold deviceAt
  simp only [h.count hsize, h.kept, List.find?_append]
  congr 3
  funext id
  rw [show st₀.run.kept.find? (fun k => k.1 == q && k.2.1 == id) = none from by
    rw [List.find?_eq_none]
    intro k hk
    simp [hkept k hk, Ne.symm hq]]
  simp

theorem find_append_or {α β : Type} (A B : List α) (q : α → Bool) (g : α → β) :
    ((A ++ B).find? q).map g = ((A.find? q).map g).or ((B.find? q).map g) := by
  rw [List.find?_append]
  cases A.find? q <;> rfl

/-- **What the list prover's turn reads is the adaptive prover's**, past the replay. -/
theorem trS_seenAt {σT σL : State} (hps : ∀ e ∈ preL, e.sender = .prover) (hsize : preL.size = count₀ st₀)
    (hlog : ∃ sfx : Log, σT.run.log = st₀.run.log ++ sfx ∧ σL.run.log = preL ++ sfx.map (swE K))
    (hw : σT.run.waits = σL.run.waits + st₀.run.waits) (hk : σT.run.kept = σL.run.kept ++ st₀.run.kept)
    (hc : σT.coins = σL.coins) (hne : σL.run.log.size + σL.run.waits ≠ count₀ st₀) :
    trS K device st₀ (seenAt device σL) = seenAt device σT := by
  obtain ⟨sfx, h1, h2⟩ := hlog
  have hp : Log.of preL .prover = preL := by
    unfold Log.of
    rw [Array.filter_eq_self]
    intro e he
    simp [hps e he]
  unfold trS
  rw [if_neg (show (seenAt device σL).messages + (seenAt device σL).waits ≠ count₀ st₀ from hne)]
  simp only [seenAt, interaction.holds, h1, h2, hw, hk, hc, of_append, Array.map_append, hp, of_sw]
  congr 1
  · rw [Array.extract_append, Array.extract_eq_empty_of_le (by simp [hsize, count₀]), Array.empty_append,
      Array.size_map, hsize, Nat.sub_self]
    simp [Function.comp_def, swE, sw_sw, hsize]
    congr 1
    rw [← Array.size_map (f := fun e : Entry => ({ e with time := (device Party.prover e.time).now } : Entry))
      (xs := sfx.of .prover)]
    exact Array.extract_size
  all_goals first
    | (simp only [Array.size_append, Array.size_map, hsize, count₀]; omega)
    | (funext id; rw [find_append_or])

theorem Rel.vrel {S : Spec} {id : String} {most : S.Params → Nat} {read : ByteArray → Flock.V S.Statement}
    {pp : S.Params} {x₀ : S.Statement} {σT σL : State} (hst : Start 1 st₀ preL e₀) (h : Rel 1 device st₀ preL σT σL)
    (hlen : (adaptiveParties S).length ≤ 2) (hpv : ∀ q ∈ adaptiveParties S, q = .prover ∨ q = .verifier)
    (hfit : e₀.bytes.size ≤ most pp) (hr : read e₀.bytes = .ok x₀) (r : Nat → Option ByteArray) :
    VRel 1 (build (S.adaptive id most read) pp .verifier () () (holdsAt device σT .verifier) (deviceAt device σT .verifier r))
      (build (Spec.all [S]) ((pp, ()) : (Spec.all [S]).Params) .verifier ((x₀, ()) : (Spec.all [S]).Statement) ()
        (holdsAt device σL .verifier) (deviceAt device σL .verifier r)) := by
  have he₀ := hst.senders e₀ (Array.mem_filter.mp (Log.message_mem hst.msg).1).1
  rw [adaptive_verifier _ hlen hpv (h.msgV hst) he₀ hfit hr, h.holdsV hst, ← h.deviceV hst.size hst.kept (by simp) r]
  refine verifier_rel 1 S id pp x₀ _ _ _ (by simp) fun e he hrun => ?_
  obtain ⟨sfx, h1, -, hsfx⟩ := h.log
  rw [holdsAt_eq, h1] at he
  obtain ⟨e', he', rfl⟩ := Array.mem_map.mp (Log.mem_without he)
  have hm := (Array.mem_filter.mp he').1
  rcases Array.mem_append.mp hm with hm | hm
  · simp [stamp, hst.senders e' hm]
  · simp [stamp, hsfx e' hm hrun]

theorem Rel.turn {σT σL : State} (P : Prover) (t₀ : Nat) (h : Rel K device st₀ preL σT σL) :
    (allProver K device P st₀ t₀).turn device σL = mainTurn K (P.turn device σT) := by
  unfold Prover.turn allProver
  show (if (seenAt device σL).messages + (seenAt device σL).waits < count₀ st₀ then _ else _) = _
  split
  · rename_i hlt
    exact absurd hlt (Nat.not_lt.mpr h.ge)
  · rw [h.seen]

theorem sendAt_main {σT σL : State} (hc : σT.run.log.size + σT.run.waits = σL.run.log.size + σL.run.waits)
    (t : Turn) : sendAt device σL (mainTurn K t) = sendAt device σT t := by
  rw [sendAt_count device σL σT hc.symm]
  rfl

theorem flipSize_under (m : Move) (k : Nat) : flipSize (m.under k) = flipSize m := by
  cases m <;> rfl

theorem flipSize_swM (m : Move) : flipSize (swM K m) = flipSize m := by
  cases m <;> rfl

theorem VRel.flipSize {a b : Move} (h : VRel K a b) : flipSize a = flipSize b := by
  rcases h with ⟨i, rfl, rfl⟩ | ⟨r, r', rfl, rfl, -⟩
  · rw [flipSize_under, flipSize_under]
  · rfl

theorem trList_cons {s : Seen} (l : List Seen) (h : count₀ st₀ ≤ s.messages + s.waits) :
    trList K device st₀ (s :: l) = trS K device st₀ s :: trList K device st₀ l := by
  simp [trList, List.filter_cons, h]

/-- **Related states step to related states**: where the adaptive run goes on beside the list's (`Next`), on the same
coins of the two provers. -/
theorem Rel.next {σT σL : State} {RT RL : Run} (hps : ∀ e ∈ preL, e.sender = .prover)
    (hsize : preL.size = count₀ st₀) (h : Rel K device st₀ preL σT σL)
    (hn : Next K σT.run σL.run RT RL) (t : Turn) (c : ByteArray) :
    Rel K device st₀ preL (nextOf device σT t RT c) (nextOf device σL (mainTurn K t) RL c) := by
  obtain ⟨sfx, h1, h2, hsfx⟩ := h.log
  have hc := h.count hsize
  obtain ⟨hbT, hbL, hn⟩ := hn
  have hlog : ∃ sfx : Log, RT.log = st₀.run.log ++ sfx ∧ RL.log = preL ++ sfx.map (swE K) ∧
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
  · show trList K device st₀ (seenAt device (nextOf device σL (mainTurn K t) RL c) :: seenAt device σL :: σL.seen) =
      seenAt device (nextOf device σT t RT c) :: seenAt device σT :: σT.seen
    rw [trList_cons _ (by simp only [seenAt, nextOf]; omega),
      trS_seenAt (σT := nextOf device σT t RT c) (σL := nextOf device σL (mainTurn K t) RL c) hps hsize
        (by obtain ⟨s, a, b, -⟩ := hlog; exact ⟨s, a, b⟩) hw hk rfl (by simp only [nextOf]; omega)]
    exact congrArg _ h.seen
  · show count₀ st₀ ≤ RL.log.size + RL.waits
    omega

end Rel

section Coupled

variable {S : Spec} (id : String) (most : S.Params → Nat) (read : ByteArray → Flock.V S.Statement) (pp : S.Params)
  (G : S.Statement → Run → Prop) (K : Nat)

/-- The adaptive spec's accepted runs where the first message the verifier holds reads to no statement whose `G` holds of
the run of `S` inside, at place `K`. -/
def AdaptiveBad (R : Run) : Prop :=
  R.bit = true ∧ ¬ ∃ e, (R.log.of .verifier).message 0 = some e ∧ ∃ x, read e.bytes = .ok x ∧ G x (resultOf (R.log.inside K))

abbrev algT : (p : Party) → p.Reads (S.adaptive id most read).Input → Algorithm :=
  fun p given => build (S.adaptive id most read) pp p () given

abbrev algL (x₀ : S.Statement) : (p : Party) → p.Reads (Spec.all [S]).Input → Algorithm :=
  fun p given => build (Spec.all [S]) ((pp, ()) : (Spec.all [S]).Params) p ((x₀, ()) : (Spec.all [S]).Statement) given

theorem inside_push_nil (L : Log) (e : Entry) (he : e.run = []) (k : Nat) : Log.inside (L.push e) k = L.inside k := by
  simp [Log.inside, Array.filterMap_push, he]

variable {device : Party → Nat → Capabilities} {st₀ : State} {preL : Log} {e₀ : Entry} {x₀ : S.Statement} {K}

theorem bad_of_bad {σT σL : State} {RT RL : Run} (hmsg : (st₀.run.log.of .verifier).message 0 = some e₀)
    (hins : preL.inside 0 = st₀.run.log.inside K) (h : Rel K device st₀ preL σT σL)
    (hr : read e₀.bytes = .ok x₀) {eT eL : Entry} (hT : RT.log = σT.run.log.push eT) (hL : RL.log = σL.run.log.push eL)
    (heT : eT.run = []) (heL : eL.run = []) (hbit : RL.bit = true) (hbad : AdaptiveBad read G K RT) :
    RL.bit = true ∧ ¬ G x₀ (resultOf (RL.log.inside 0)) := by
  obtain ⟨sfx, h1, h2, -⟩ := h.log
  refine ⟨hbit, fun hG => hbad.2 ⟨e₀, ?_, x₀, hr, ?_⟩⟩
  · rw [hT, h1, ← Array.append_push, of_append, message_append_of _ (by rw [hmsg]; rfl), hmsg]
  · rw [hT, h1, ← Array.append_push, inside_append, inside_push_nil _ _ heT, ← hins, ← inside_sw K,
      ← inside_append, ← h2, ← inside_push_nil _ _ heL, ← hL]
    exact hG

/-- **The adaptive run from related states is accepted badly no more often than the list's**, against the list prover
that plays the adaptive prover `P`. -/
theorem adaptive_le_all (P : Prover) (t₀ : Nat) (hst : Start 1 st₀ preL e₀) (hlen : (adaptiveParties S).length ≤ 2)
    (hpv : ∀ q ∈ adaptiveParties S, q = .prover ∨ q = .verifier) (hfit : e₀.bytes.size ≤ most pp)
    (hr : read e₀.bytes = .ok x₀) :
    ∀ fuel σT σL, Rel 1 device st₀ preL σT σL →
      Game.prob (AdaptiveBad read G 1) (gameOf [.verifier, .prover] (algT id most read pp) device fuel σT)
          (playOf [.verifier, .prover] (algT id most read pp) device P fuel σT) ≤
        Game.prob (fun R => R.bit = true ∧ ¬ G x₀ (resultOf (R.log.inside 0)))
          (gameOf [.verifier, .prover] (algL pp x₀) device fuel σL)
          (playOf [.verifier, .prover] (algL pp x₀) device (allProver 1 device P st₀ t₀) fuel σL) := by
  have e2 : ∀ σT σL r, Rel 1 device st₀ preL σT σL →
      stepOf [.verifier, .prover] (algL pp x₀) device (allProver 1 device P st₀ t₀) σL r =
        step (sendAt device σT (P.turn device σT)) ((P.turn device σT).first || least 1 (P.turn device σT).move)
          [(.verifier, moveAt (algL pp x₀) device σL (mainTurn 1 (P.turn device σT)) (r .verifier) .verifier),
            (.prover, swM 1 (P.turn device σT).move)] σL.run := by
    intro σT σL r h
    unfold stepOf
    rw [h.turn P t₀, sendAt_main (h.count hst.size)]
    rfl
  have key := fun σT σL (h : Rel 1 device st₀ preL σT σL) (r : Party → Nat → Option ByteArray) =>
    step_two (sendAt device σT (P.turn device σT)) σT.run σL.run (h.count hst.size) h.bitT (P.turn device σT).first _ _
      (P.turn device σT).move (h.vrel (id := id) hst hlen hpv hfit hr (r .verifier))
  refine prob_couple [.verifier, .prover] (algT id most read pp) (algL pp x₀) device P (allProver 1 device P st₀ t₀) _ _
    (Rel 1 device st₀ preL) (fun σT σL h hb => by simp [AdaptiveBad, h.bitT] at hb) ?_ ?_ ?_ ?_
  · intro σT σL h p hp
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
    rcases hp with rfl | rfl
    · exact (h.vrel (id := id) hst hlen hpv hfit hr (fun _ => none)).flipSize
    · show flipSize (P.turn device σT).move = flipSize ((allProver 1 device P st₀ t₀).turn device σL).move
      rw [h.turn P t₀]
      exact (flipSize_swM _).symm
  · intro σT σL h
    rw [h.turn P t₀]
    rfl
  · intro σT σL h r RT hstep hbad
    obtain ⟨RL, hRL, hbit, eT, eL, hT, hL, heT, heL⟩ := (key σT σL h r).2 RT hstep hbad.1
    exact ⟨RL, (e2 σT σL r h).trans (by rw [← h.turn P t₀]; exact hRL), bad_of_bad read G hst.msg hst.inside h hr hT hL heT heL hbit hbad⟩
  · intro σT σL h r RT hstep
    obtain ⟨RL, hRL, hn⟩ := (key σT σL h r).1 RT hstep
    refine ⟨RL, (e2 σT σL r h).trans (by rw [← h.turn P t₀]; exact hRL), fun c => ?_⟩
    rw [h.turn P t₀]
    exact h.next hst.psenders hst.size hn _ c

end Coupled

section Replay

variable (K : Nat)

theorem find_push_lt {L : Log} {c j : Nat} (hL : ∀ e ∈ L, e.time < c) (e : Entry) (he : e.time = c) (hj : j < c) :
    (L.push e).toList.find? (·.time == j) = L.toList.find? (·.time == j) := by
  rw [Array.toList_push, List.find?_append]
  cases L.toList.find? (·.time == j) <;> simp [he, Nat.ne_of_gt hj]

theorem find_none {L : Log} {c : Nat} (hL : ∀ e ∈ L, e.time < c) : L.toList.find? (·.time == c) = none := by
  rw [List.find?_eq_none]
  intro e he
  simpa using Nat.ne_of_lt (hL e (Array.mem_toList_iff.mp he))

theorem replay_congr {L L' : Log} {c : Nat} (t : Nat) (h : ∀ j < c, L.toList.find? (·.time == j) = L'.toList.find? (·.time == j)) :
    replay K L c t = replay K L' c t := by
  unfold replay
  congr 1
  refine List.map_congr_left fun j hj => ?_
  unfold preEntry
  rw [h j (List.mem_range.mp hj)]

theorem replay_push {L : Log} {c : Nat} (hL : ∀ e ∈ L, e.time < c) (e : Entry) (he : e.time = c) (t : Nat) :
    replay K (L.push e) (c + 1) t = (replay K L c t).push ⟨sw K e.run, e.place, .prover, rcM t e, e.bytes, c⟩ := by
  have h := replay_congr K t fun j hj => find_push_lt hL e he hj
  unfold replay at h ⊢
  rw [List.range_succ, List.map_append, ← List.toArray_appendList, h]
  simp only [List.map_cons, List.map_nil, List.toArray_appendList]
  unfold preEntry
  rw [Array.toList_push, List.find?_append, find_none hL]
  simp [he]

theorem replay_wait {L : Log} {c : Nat} (hL : ∀ e ∈ L, e.time < c) (t : Nat) :
    replay K L (c + 1) t = (replay K L c t).push ⟨[], 0, .prover, [], .empty, c⟩ := by
  unfold replay
  rw [List.range_succ, List.map_append]
  simp only [List.map_cons, List.map_nil]
  unfold preEntry
  rw [find_none hL]
  simp

theorem size_replay (L : Log) (c t : Nat) : (replay K L c t).size = c := by
  simp [replay]

theorem replay_senders (L : Log) (c t : Nat) : ∀ e ∈ replay K L c t, e.sender = .prover := by
  intro e he
  simp only [replay, List.mem_toArray, List.mem_map] at he
  obtain ⟨j, -, rfl⟩ := he
  unfold preEntry
  split <;> rfl

end Replay

section Pre

variable {S : Spec} (most : S.Params → Nat) (read : ByteArray → Flock.V S.Statement) (pp : S.Params) (K : Nat)

/-- The adaptive run's state where the verifier holds its first message, which fits and reads to a statement. -/
def Stop (st : State) : Prop :=
  ∃ e x, (st.run.log.of .verifier).message 0 = some e ∧ e.bytes.size ≤ most pp ∧ read e.bytes = .ok x

/-- What the list's replay of the adaptive run's log holds of the verifier's. -/
def OfV (st : State) : Prop :=
  match (st.run.log.of .verifier).message 0 with
  | none => ∀ t, st.run.log.size + st.run.waits ≤ t →
      (replay K st.run.log (st.run.log.size + st.run.waits) t).of .verifier = (st.run.log.of .verifier).map (swE K)
  | some e => (replay K st.run.log (st.run.log.size + st.run.waits) e.time).of .verifier =
      ((st.run.log.of .verifier).without 0).map (swE K)

/-- **The adaptive run before the verifier holds its statement**: no bit, every message and stored value the prover's,
each at a time before now, no arrival set from now on, and the list's replay holding what the adaptive run does. -/
structure Pre (st : State) : Prop where
  bit : st.run.bit = false
  senders : ∀ e ∈ st.run.log, e.sender = .prover
  kept : ∀ k ∈ st.run.kept, k.1 = .prover
  times : ∀ e ∈ st.run.log, e.time < st.run.log.size + st.run.waits
  arr : ∀ t, st.run.log.size + st.run.waits ≤ t → st.arrival t = fun _ => 0
  inside : ∀ t, (replay K st.run.log (st.run.log.size + st.run.waits) t).inside 0 = st.run.log.inside K
  ofv : OfV K st

/-- A step that pushes a message of the prover's, or waits. -/
def PushOrWait (run R : Run) : Prop :=
  (∃ e t, R.log = run.log.push e ∧ e.sender = .prover ∧ e.time = run.log.size + run.waits ∧ R.waits = run.waits ∧
    R.kept = t ++ run.kept ∧ (∀ k ∈ t, k.1 = .prover) ∧ R.bit = run.bit) ∨
  (R.log = run.log ∧ R.waits = run.waits + 1 ∧ R.kept = run.kept ∧ R.bit = run.bit)

theorem pre_empty : Pre K ({} : State) := by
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
    (⟨sw K e.run, e.place, .prover, rcM t e, e.bytes, c⟩ : Entry) = swE K e := by
  rcases e with ⟨r, pl, s, rc, b, tm⟩
  simp only at hs ht hne
  subst hs ht
  simp [rcM, hne]

theorem rcM_sub {e : Entry} {q : Party} {t : Nat} (h : q ∈ rcM t e) : q ∈ e.receivers := by
  unfold rcM at h
  split_ifs at h <;> simp_all

theorem rcM_verifier {e : Entry} {t : Nat} (ht : e.time = t) (he : e.run = []) : .verifier ∉ rcM t e := by
  unfold rcM
  split_ifs <;> simp_all

theorem inside_push_rep {e : Entry} {t c : Nat} (hs : e.sender = .prover) (ht : e.time = c) (A B : Log)
    (hAB : A.inside 0 = B.inside K) :
    Log.inside (A.push ⟨sw K e.run, e.place, .prover, rcM t e, e.bytes, c⟩) 0 = Log.inside (B.push e) K := by
  rw [inside_push, inside_push, hAB]
  rcases e with ⟨_ | ⟨a, r⟩, pl, sd, rc, b, tm⟩
  · rfl
  · simp only at hs ht
    subst hs ht
    by_cases ha : a = K
    · subst ha
      simp [sw_K, rcM]
    · have h0 : (sw K (a :: r)).head? ≠ some 0 := by
        simp only [sw, List.head?_cons, ne_eq, Option.some.injEq]
        split_ifs <;> omega
      rcases hsw : sw K (a :: r) with _ | ⟨a', r'⟩
      · simp [sw] at hsw
      · have : a' ≠ 0 := fun h => h0 (by rw [hsw, h]; rfl)
        simp [this, ha]

variable (device : Party → Nat → Capabilities)

theorem Pre.next {st : State} {R : Run} (h : Pre K st) (hp : PushOrWait st.run R) (turn : Turn) (c : ByteArray) :
    Pre K (nextOf device st turn R c) := by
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
    have hrep := replay_push K h.times e ht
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
      rw [hR, hc, hL, hrep u]
      exact inside_push_rep K hs ht _ _ (h.inside u)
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
          rw [replay_push K h.times e ht, of_push_not (by simpa using fun h => hnotin (rcM_sub h)), hO u (by omega)]
        | some e₀ =>
          intro hO
          dsimp only
          rw [replay_push K h.times e ht, of_push_not (by simpa using fun h => hnotin (rcM_sub h)), hO]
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
            rw [replay_push K h.times e ht, of_push_not (by simpa using rcM_verifier rfl he0), ht, hO _ (le_refl _),
              Log.without_push_none e hm hat]
          | false =>
            rw [Log.message_push_ne e hat, hm]
            intro u hu
            have hne : ¬(e.time = u ∧ e.run = []) := fun h' => by omega
            rw [replay_push K h.times e ht, rep_swE K hs ht hne, of_push_to (by simp [hin]), hO u (by omega),
              Array.map_push]
        | some e₀ =>
          intro hO
          have hsm : ((st.run.log.of .verifier).message 0).isSome := by rw [hm]; rfl
          rw [Log.message_push_of e hsm, hm]
          dsimp only
          have hlt : e₀.time < st.run.log.size + st.run.waits :=
            h.times e₀ (Array.mem_filter.mp (Log.message_mem hm).1).1
          have hne : ¬(e.time = e₀.time ∧ e.run = []) := fun h' => by omega
          rw [replay_push K h.times e ht, rep_swE K hs ht hne, of_push_to (by simp [hin]), hO,
            Log.without_push_of e hsm, Array.map_push]
  · have hc : R.log.size + R.waits = st.run.log.size + st.run.waits + 1 := by rw [hL, hw]; omega
    have hrep := replay_wait K h.times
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
        rw [replay_wait K h.times, of_push_not (by rfl), hO u (by omega)]
      | some e₀ =>
        intro hO
        dsimp only
        rw [replay_wait K h.times, of_push_not (by rfl), hO]

variable {id : String}

section Prefix

variable (st₀ : State) (t₀ : Nat)

/-- The list game's state after `j` steps of the replay. -/
def preState : Nat → State
  | 0 => {}
  | j + 1 => nextOf device (preState j) (preTurn K st₀ t₀ j)
      { (preState j).run with log := (preState j).run.log.push (preEntry K st₀.run.log t₀ j) } ByteArray.empty

theorem replay_succ (L : Log) (c t : Nat) : replay K L (c + 1) t = (replay K L c t).push (preEntry K L t c) := by
  simp [replay, List.range_succ]

theorem preState_facts : ∀ j, (preState K device st₀ t₀ j).run.log = replay K st₀.run.log j t₀ ∧
    (preState K device st₀ t₀ j).run.waits = 0 ∧ (preState K device st₀ t₀ j).run.kept = [] ∧
    (preState K device st₀ t₀ j).run.bit = false ∧
    (∀ t, (preState K device st₀ t₀ j).arrival t = if t < j then st₀.arrival t else fun _ => 0) ∧
    ∀ s ∈ (preState K device st₀ t₀ j).seen, s.messages + s.waits < j
  | 0 => by
    refine ⟨by simp [preState, replay], rfl, rfl, rfl, fun t => ?_, by simp [preState]⟩
    simp only [Nat.not_lt_zero, ite_false]
    rfl
  | j + 1 => by
    obtain ⟨hl, hw, hk, hb, ha, hs⟩ := preState_facts j
    have hc : (preState K device st₀ t₀ j).run.log.size + (preState K device st₀ t₀ j).run.waits = j := by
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
    (preState K device st₀ t₀ j).run.log.size + (preState K device st₀ t₀ j).run.waits = j := by
  obtain ⟨hl, hw, -⟩ := preState_facts K device st₀ t₀ j
  simp [hl, hw, size_replay]

theorem preEntry_eta (L : Log) (t j : Nat) :
    (⟨(preEntry K L t j).run, (preEntry K L t j).place, .prover, (preEntry K L t j).receivers, (preEntry K L t j).bytes,
      j⟩ : Entry) = preEntry K L t j := by
  unfold preEntry
  split <;> rfl

theorem flip_zero_bytes {n : Nat} (hn : n = 0) (c : Flip n) : c.bytes = ByteArray.empty := by
  subst hn
  unfold Flip.bytes
  rw [Array.ofFn_zero]
  rfl

variable (P : Prover) (x₀ : S.Statement)

theorem allProver_pre {j : Nat} (hj : j < count₀ st₀) :
    (allProver K device P st₀ t₀).turn device (preState K device st₀ t₀ j) = preTurn K st₀ t₀ j := by
  unfold Prover.turn allProver
  show (if (seenAt device (preState K device st₀ t₀ j)).messages + (seenAt device (preState K device st₀ t₀ j)).waits <
    count₀ st₀ then _ else _) = _
  have hc := preState_count K device st₀ t₀ j
  split
  · show preTurn K st₀ t₀ ((preState K device st₀ t₀ j).run.log.size + (preState K device st₀ t₀ j).run.waits) = _
    rw [hc]
  · rename_i h
    exact absurd (by simp only [seenAt]; omega) h

variable (l : List Party) (hP : .prover ∈ l)
include hP

/-- **A step of the replay is fixed**: whatever the list's honest parties flip, the list prover's message is the
step's. -/
theorem pre_step {j : Nat} (hj : j < count₀ st₀) (Ev : Run → Prop) (f : Nat) :
    Game.prob Ev (gameOf l (algL pp x₀) device (f + 1) (preState K device st₀ t₀ j))
        (playOf l (algL pp x₀) device (allProver K device P st₀ t₀) (f + 1) (preState K device st₀ t₀ j)) =
      Game.prob Ev (gameOf l (algL pp x₀) device f (preState K device st₀ t₀ (j + 1)))
        (playOf l (algL pp x₀) device (allProver K device P st₀ t₀) f (preState K device st₀ t₀ (j + 1))) := by
  rw [prob_step, allProver_pre K device st₀ t₀ P hj, flipsAvg_sizes]
  have hc := preState_count K device st₀ t₀ j
  have hstep : ∀ r : Party → Nat → Option ByteArray,
      step (sendAt device (preState K device st₀ t₀ j) (preTurn K st₀ t₀ j)) (preTurn K st₀ t₀ j).first
        (l.map fun p => (p, moveAt (algL pp x₀) device (preState K device st₀ t₀ j)
          (preTurn K st₀ t₀ j) (r p) p)) (preState K device st₀ t₀ j).run =
      .inr { (preState K device st₀ t₀ j).run with
        log := (preState K device st₀ t₀ j).run.log.push (preEntry K st₀.run.log t₀ j) } := by
    intro r
    unfold step
    have hpick : pickOf (preTurn K st₀ t₀ j).first (l.map fun p => (p, moveAt (algL pp x₀) device
        (preState K device st₀ t₀ j) (preTurn K st₀ t₀ j) (r p) p)) = some (.prover, preMove K st₀ t₀ j) :=
      pickOf_prover (distinct_map l _) (List.mem_map.mpr ⟨.prover, hP, rfl⟩) rfl
    rw [hpick]
    simp only [moveAt, preTurn, preMove, sendAt]
    show Sum.inr _ = _
    rw [hc, preEntry_eta]
    rfl
  simp only [hstep, afterVal]
  rw [sizesAvg_const]
  calc _ = Game.avg (fun _ : Flip (preTurn K st₀ t₀ j).flip =>
        Game.prob Ev (gameOf l (algL pp x₀) device f (preState K device st₀ t₀ (j + 1)))
          (playOf l (algL pp x₀) device (allProver K device P st₀ t₀) f
            (preState K device st₀ t₀ (j + 1)))) :=
        congrArg Game.avg (funext fun c => by rw [flip_zero_bytes (n := (preTurn K st₀ t₀ j).flip) rfl c]; rfl)
    _ = _ := Game.avg_const _

theorem pre_iter (Ev : Run → Prop) : ∀ j, j ≤ count₀ st₀ → ∀ f,
    Game.prob Ev (gameOf l (algL pp x₀) device (j + f) {})
        (playOf l (algL pp x₀) device (allProver K device P st₀ t₀) (j + f) {}) =
      Game.prob Ev (gameOf l (algL pp x₀) device f (preState K device st₀ t₀ j))
        (playOf l (algL pp x₀) device (allProver K device P st₀ t₀) f (preState K device st₀ t₀ j))
  | 0, _, f => by rw [Nat.zero_add]; rfl
  | j + 1, hj, f => by
    rw [show j + 1 + f = j + (f + 1) by omega, pre_iter Ev j (by omega) (f + 1),
      pre_step pp K device st₀ t₀ P x₀ l hP (by omega) Ev f]

end Prefix

theorem said0_cases (d : Capabilities) (L : Log) :
    ((said0 S most pp).step .verifier d id (adaptiveParties S) () L #[] = .move (.wait none [.prover])) ∨
    (∃ r pl why, (said0 S most pp).step .verifier d id (adaptiveParties S) () L #[] = .move (.abort r pl why)) ∨
    ∃ e r h', L.message 0 = some e ∧ e.bytes.size ≤ most pp ∧ (r = none ∨ r = some e.bytes) ∧
      (said0 S most pp).step .verifier d id (adaptiveParties S) () L #[] = .on r (L.without 0) h' := by
  cases hm : L.message 0 with
  | none => exact .inl (by simp [Message.step, hm])
  | some e =>
    by_cases hs : e.sender = .prover
    · by_cases hf : e.bytes.size ≤ most pp
      · refine .inr (.inr ⟨e, if (said0 S most pp).read (adaptiveParties S) then some e.bytes else none,
          #[].push (some ⟨e.bytes, e.time⟩), rfl, hf, by split <;> simp, ?_⟩)
        simp [Message.step, hm, hs, hf, Message.fits]
      · exact .inr (.inl ⟨[], 0, sizeRefusal 0 e.bytes.size (most pp), by simp [Message.step, hm, hs, hf, Message.fits]⟩)
    · exact .inr (.inl ⟨[], 0, senderRefusal 0, by simp [Message.step, hm, hs]⟩)

/-- **The adaptive verifier before its statement**: it waits for the prover's first message, or refuses. -/
theorem verifier_pre (hlen : (adaptiveParties S).length ≤ 2) {L : Log} (hL : ∀ e ∈ L, e.sender = .prover)
    (hns : ¬ ∃ e x, L.message 0 = some e ∧ e.bytes.size ≤ most pp ∧ read e.bytes = .ok x) (d : Capabilities) :
    build (S.adaptive id most read) pp .verifier () () L d = .wait none [.prover] ∨
      (∃ r pl why, build (S.adaptive id most read) pp .verifier () () L d = .abort r pl why) ∨
      ∃ pl why, build (S.adaptive id most read) pp .verifier () () L d = .output [] pl (.error why) := by
  rcases said0_cases most pp (id := id) d L with hs | ⟨r, pl, why, hs⟩ | ⟨e, r, h', hm, hf, hr, hs⟩
  · exact .inl (adaptive_move hs)
  · exact .inr (.inl ⟨r, pl, why, adaptive_move hs⟩)
  · rcases adaptive_two (read := read) hlen hs with ⟨b, x, rfl, hread, -⟩ | ⟨why, hb⟩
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

/-- The adaptive verifier's moves before its statement. -/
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

/-- **A step of the adaptive run before its statement goes on only where the prover sends, or where it waits.** -/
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

theorem parties_two {S : Spec} (hlen : (adaptiveParties S).length ≤ 2) :
    ∀ q ∈ adaptiveParties S, q = .prover ∨ q = .verifier := by
  intro q hq
  by_contra hne
  push_neg at hne
  have hsub : [Party.prover, .verifier, q] ⊆ adaptiveParties S := by
    intro a ha
    simp only [List.mem_cons, List.not_mem_nil, or_false] at ha
    rcases ha with rfl | rfl | rfl
    · simp [adaptiveParties, List.mem_eraseDups]
    · simp [adaptiveParties, List.mem_eraseDups]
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
  (G : S.Statement → Run → Prop) (δ : ℝ≥0∞) (device : Party → Nat → Capabilities)

theorem start_rel (K : Nat) {st₀ : State} (t₀ : Nat) (hbit : st₀.run.bit = false)
    (harr : ∀ t, count₀ st₀ ≤ t → st₀.arrival t = fun _ => 0) :
    Rel K device st₀ (replay K st₀.run.log (count₀ st₀) t₀) st₀ (preState K device st₀ t₀ (count₀ st₀)) := by
  obtain ⟨hl, hw, hk, hb, ha, hs⟩ := preState_facts K device st₀ t₀ (count₀ st₀)
  have hc := preState_count K device st₀ t₀ (count₀ st₀)
  refine ⟨⟨#[], by simp, by simp [hl], by simp⟩, by rw [hw]; omega, by rw [hk]; rfl, ?_, hbit, hb, ?_, by omega⟩
  · funext t
    rw [ha t]
    split
    · rfl
    · exact harr t (by omega)
  · rw [trList_cons _ (by simp only [seenAt]; omega)]
    have h1 : trS K device st₀ (seenAt device (preState K device st₀ t₀ (count₀ st₀))) = seenAt device st₀ := by
      unfold trS
      rw [if_pos (by simp only [seenAt]; omega)]
    have h2 : trList K device st₀ (preState K device st₀ t₀ (count₀ st₀)).seen = st₀.seen := by
      unfold trList
      rw [List.filter_eq_nil_iff.mpr (fun s hs' => by have := hs s hs'; simp; omega)]
      rfl
    rw [h1, h2]

/-- **At the state where the verifier holds its statement, the adaptive run is accepted badly with probability at most
`δ`**: as often as the list of `S` alone is, against the list prover that replays the adaptive run so far. -/
theorem stop_le (hlen : (adaptiveParties S).length ≤ 2) (hprov : .prover ∈ S.parties)
    (hS : ∀ x device fuel, S.SoundFor pp x device fuel (fun run => G x (resultOf run.log)) δ) (P : Prover)
    (fuel : Nat) {st₀ : State} (hpre : Pre 1 st₀) (hstop : Stop most read pp st₀) :
    Game.prob (AdaptiveBad read G 1) (gameOf [.verifier, .prover] (algT id most read pp) device fuel st₀)
      (playOf [.verifier, .prover] (algT id most read pp) device P fuel st₀) ≤ δ := by
  obtain ⟨e₀, x₀, hm, hf, hr⟩ := hstop
  have hO := hpre.ofv
  unfold OfV at hO
  rw [hm] at hO
  have hst : Start 1 st₀ (replay 1 st₀.run.log (count₀ st₀) e₀.time) e₀ :=
    ⟨hpre.senders, replay_senders 1 _ _ _, hpre.kept, size_replay 1 _ _ _, hO, hpre.inside _, hm⟩
  refine (adaptive_le_all id most read pp G P e₀.time hst hlen (parties_two hlen) hf hr fuel st₀ _
    (start_rel device 1 e₀.time hpre.bit fun t ht => hpre.arr t ht)).trans ?_
  rw [← pre_iter pp 1 device st₀ e₀.time P x₀ [.verifier, .prover] (by simp) _ (count₀ st₀) le_rfl fuel]
  have hL := (AllWith.allSoundWith [S] ((pp, ()) : (Spec.all [S]).Params) ((x₀, ()) : (Spec.all [S]).Statement) 0
    (G x₀) δ).1 rfl hprov (fun device fuel => hS x₀ device fuel) ⟨fun h => absurd rfl h, trivial⟩ device
    (count₀ st₀ + fuel)
  refine le_of_eq_of_le ?_ ((soundFor_iff _ _ _ _ _ _ _).mp hL (allProver 1 device P st₀ e₀.time))
  refine (prob_same _ _ ?_ _ _ _ _).symm
  intro q
  have hpv := parties_two hlen
  simp only [Spec.all, List.mem_eraseDups, List.mem_cons, List.flatMap_cons, List.flatMap_nil, List.append_nil,
    List.not_mem_nil, or_false]
  constructor
  · rintro (rfl | hq)
    · exact .inl rfl
    · exact hpv q (by simp [adaptiveParties, List.mem_eraseDups, hq]) |>.elim (fun h => .inr h) (fun h => .inl h)
  · rintro (rfl | rfl)
    · exact .inl rfl
    · exact .inr hprov

theorem waiting_at {st : State} (hlen : (adaptiveParties S).length ≤ 2) (hI : Pre 1 st) (hns : ¬ Stop most read pp st)
    (r : Nat → Option ByteArray) :
    Waiting (build (S.adaptive id most read) pp .verifier () () (holdsAt device st .verifier)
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

/-- **An adaptive spec with two parties is sound for its spec's property of the run inside**: where `S`'s parties are
among the prover and the verifier and hold the prover, and `S` is sound at `δ` for `G x` on every statement `x`, on
every device family and fuel, the adaptive spec is sound at `δ` for: the verifier's first message reads to a statement
`x`, and `G x` holds of the run of `S` inside. -/
def AdaptiveSoundTwo : Prop :=
  ∀ (S : Spec) (id : String) (most : S.Params → Nat) (read : ByteArray → Flock.V S.Statement) (pp : S.Params)
    (G : S.Statement → Run → Prop) (δ : ℝ≥0∞),
    (S.parties ++ [Party.prover, .verifier]).eraseDups.length ≤ 2 → .prover ∈ S.parties →
    (∀ x device fuel, S.SoundFor pp x device fuel (fun run => G x (resultOf run.log)) δ) →
    ∀ device fuel, (S.adaptive id most read).SoundFor pp () device fuel
      (fun run => ∃ e, (run.log.of .verifier).message 0 = some e ∧ ∃ x, read e.bytes = .ok x ∧
        G x (resultOf (run.log.inside 1))) δ

theorem adaptiveSoundTwo : AdaptiveSoundTwo := by
  intro S id most read pp G δ hlen hprov hS device fuel
  refine (soundFor_iff _ _ _ _ _ _ _).mpr fun P => ?_
  have hpv := parties_two hlen
  refine le_of_eq_of_le (prob_same _ _ (l' := [.verifier, .prover]) (fun q => ?_) _ _ _ _) ?_
  · show q ∈ adaptiveParties S ↔ _
    simp only [List.mem_cons, List.not_mem_nil, or_false]
    constructor
    · intro hq
      exact (hpv q hq).elim .inr .inl
    · rintro (rfl | rfl) <;> simp [adaptiveParties, List.mem_eraseDups]
  refine prob_gameOf_le_inv [.verifier, .prover] device (algT id most read pp) P (Pre 1) (Stop most read pp)
    (AdaptiveBad read G 1) δ (fun fuel st hI hs => stop_le id most read pp G δ device hlen hprov hS P fuel hI hs)
    (fun st hI _ hb => by simp [AdaptiveBad, hI.bit] at hb) (fun st r R hI hns hstep hb => ?_)
    (fun st r R hI hns hstep c => hI.next 1 device (step_pre (waiting_at id most read pp device hlen hI hns _) hstep) _ c)
    fuel {} (pre_empty 1)
  have := step_pre_inl (waiting_at id most read pp device hlen hI hns _) hI.bit hstep
  simp [AdaptiveBad, this] at hb

end Core.Spec
