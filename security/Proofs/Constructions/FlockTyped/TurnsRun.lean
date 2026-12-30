import Proofs.Constructions.FlockTyped.TurnsLaw

/-! A conversation's run where every message comes, against draws of the moves' widths: the coins at the end are all
the draws (`talk_question`), and the verdict is the decision on them and the messages (`verdict_true`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds Rounds.Execution

/-- The widths of a move's draws, in order. -/
def Move.widths : Move → List Nat
  | .send => []
  | .draw b => [b]
  | .rounds n b => List.replicate n b

theorem Move.length_widths (t : Move) : t.widths.length = t.draws := by
  cases t <;> simp [Move.widths, Move.draws]

/-- The draws from k on are ds. -/
def DrawnAt (d : List Message) (k : Nat) (ds : List Message) : Prop := ∀ i (h : i < ds.length), d[k + i]? = some ds[i]

theorem DrawnAt.append {d : List Message} {k : Nat} {ds es : List Message} (at_ : DrawnAt d k (ds ++ es)) :
    DrawnAt d k ds ∧ DrawnAt d (k + ds.length) es :=
  ⟨fun i h => by simpa [List.getElem_append_left h] using at_ i (by simp; omega),
   fun i h => by
    have := at_ (ds.length + i) (by simp; omega)
    simpa [Nat.add_assoc, List.getElem_append_right] using this⟩

variable {σ : Strategy} {d : List Message}

theorem loopRun_question (width : Nat) : ∀ (n k : Nat) (ds : List Message) (q₀ : Message) (c : Option Message)
    (h : Log) (check : Fin n → Message → Message → Message → Option Message),
    ds.length = n → (∀ m ∈ ds, m.length = width) → DrawnAt d k ds →
    (∀ j, (loopRun σ prover verifier (coinInput d) width n (fun i => Ask.coins (k + i)) check (some q₀) c h).1.2.2 j ≠
      none) →
    (loopRun σ prover verifier (coinInput d) width n (fun i => Ask.coins (k + i)) check (some q₀) c h).1.1 =
      some (q₀ ++ ds.flatten)
  | 0, _, [], q₀, _, _, _, _, _, _, _ => by simp [loopRun]
  | n + 1, k, m :: ds, q₀, c, h, check, len, widths, at_, came => by
    rw [loopRun_succ]
    dsimp only
    have y : ∃ y, σ (delivered prover h ++ [[q₀]]) = some y := by
      have := came 0
      rw [loopRun_succ] at this
      simp only [Fin.cases_zero, roundRun] at this
      simpa [List.mapM_cons, Option.ne_none_iff_exists'] using this
    obtain ⟨y, hy⟩ := y
    have coin : coinInput d (nextTurn (h ++ [.turn (nextTurn h prover) prover (some [q₀]) (some y)]) verifier)
        (Ask.coins (k + 0)) = some m := by
      simpa [coinInput] using at_ 0 (by simp)
    have first : (roundRun σ prover verifier (coinInput d) (Ask.coins (k + (0 : Fin (n + 1)).val)) width (check 0)
        (some q₀) c h).1.1 = some (q₀ ++ m) := by
      simp only [roundRun, List.mapM_cons, List.mapM_nil, hy]
      simp [coinAction, Local.respond, Local.ofFn, PrivateInput.respond, coin, widths m (by simp)]
    have rest := loopRun_question width n (k + 1) ds (q₀ ++ m)
      (roundRun σ prover verifier (coinInput d) (Ask.coins (k + (0 : Fin (n + 1)).val)) width (check 0) (some q₀) c h).1.2.1
      (roundRun σ prover verifier (coinInput d) (Ask.coins (k + (0 : Fin (n + 1)).val)) width (check 0) (some q₀) c h).2
      (fun i => check i.succ) (by simpa using len) (fun x hx => widths x (by simp [hx]))
      (fun i hi => by simpa [Nat.add_assoc, Nat.add_comm 1] using at_ (i + 1) (by simp; omega))
      (fun j no => came j.succ (by
        rw [loopRun_succ]
        dsimp only
        rw [first] at *
        simpa [Nat.add_assoc, Nat.add_comm 1] using no))
    have shift : (fun i : Fin n => Ask.coins (k + (Fin.succ i).val)) = fun i => Ask.coins (k + 1 + i.val) := by
      funext i; simp [Nat.add_assoc, Nat.add_comm 1]
    rw [first]
    dsimp only
    rw [shift, rest]
    simp

theorem map_length_split {ds : List Message} {as bs : List Nat} (lens : ds.map List.length = as ++ bs) :
    (ds.take as.length).map List.length = as ∧ (ds.drop as.length).map List.length = bs := by
  constructor
  · rw [List.map_take, lens, List.take_left' rfl]
  · rw [List.map_drop, lens, List.drop_left' rfl]

/-- **The coins at the end are every draw**: where every message comes and the draws have the moves' widths, the
coins so far grow by each draw. -/
theorem talk_question : ∀ (ts : List Move) (r k : Nat) (ds : List Message) (q₀ : Message) (c : Option Message) (h : Log),
    ds.map List.length = ts.flatMap Move.widths → DrawnAt d k ds →
    (∀ j, (talkModel σ (coinInput d) ts r k (some q₀) c h).1.2.2 j ≠ none) →
    (talkModel σ (coinInput d) ts r k (some q₀) c h).1.1 = some (q₀ ++ ds.flatten)
  | [], _, _, ds, q₀, _, _, lens, _, _ => by
    have : ds = [] := List.eq_nil_of_length_eq_zero (by simpa using congrArg List.length lens)
    subst this
    simp [talkModel]
  | t :: ts, r, k, ds, q₀, c, h, lens, at_, came => by
    rw [List.flatMap_cons] at lens
    obtain ⟨l₁, l₂⟩ := map_length_split lens
    have split := List.take_append_drop t.widths.length ds
    rw [← split] at at_
    obtain ⟨a₁, a₂⟩ := at_.append
    have len₁ : (ds.take t.widths.length).length = t.draws := by
      rw [← Move.length_widths, ← l₁, List.length_map]
    have came₁ : ∀ j, (moveRun σ (coinInput d) t r k (some q₀) c h).1.2.2 j ≠ none := fun j no => came
      (Fin.castAdd _ j) (by simp only [talkModel, Fin.addCases_left]; exact no)
    have came₂ : ∀ j, (talkModel σ (coinInput d) ts (r + t.sends) (k + t.draws)
        (moveRun σ (coinInput d) t r k (some q₀) c h).1.1 (moveRun σ (coinInput d) t r k (some q₀) c h).1.2.1
        (moveRun σ (coinInput d) t r k (some q₀) c h).2).1.2.2 j ≠ none := fun j no => came
      (Fin.natAdd _ j) (by simp only [talkModel, Fin.addCases_right]; exact no)
    have move : (moveRun σ (coinInput d) t r k (some q₀) c h).1.1 = some (q₀ ++ (ds.take t.widths.length).flatten) := by
      cases t with
      | send =>
        have : ds.take (Move.widths .send).length = [] := by simp [Move.widths]
        rw [this]
        simp [moveRun]
      | draw b =>
        obtain ⟨m, hm⟩ : ∃ m, ds.take (Move.widths (.draw b)).length = [m] := by
          match e : ds.take (Move.widths (.draw b)).length, len₁ with
          | [m], _ => exact ⟨m, rfl⟩
        rw [hm] at l₁ a₁ ⊢
        have coin := a₁ 0 (by simp)
        have hb : m.length = b := by simpa [Move.widths] using l₁
        simp [moveRun, drawAction, Local.respond, Local.ofFn, PrivateInput.respond, coinInput, coin, hb]
      | rounds n b =>
        exact loopRun_question b n k _ q₀ c h _ len₁
          (fun m hm => by
            have : m.length ∈ (ds.take (Move.widths (.rounds n b)).length).map List.length := List.mem_map_of_mem hm
            rw [l₁] at this
            exact List.eq_of_mem_replicate this) a₁ came₁
    have rest := talk_question ts (r + t.sends) (k + t.draws) (ds.drop t.widths.length) _ _ _ l₂
      (by rw [← len₁]; exact a₂) (by rw [move] at came₂; exact came₂)
    simp only [talkModel]
    rw [move] at rest ⊢
    rw [rest, List.append_assoc, ← List.flatten_append, split]

end Constructions.FlockTyped
