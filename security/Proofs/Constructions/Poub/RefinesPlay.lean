import Proofs.Constructions.Poub.Refines

/-!
# PoUB: the library's graph against a program, message by message

The library's `accepted` reads an accepted run's words. The bridge from a deployed prover needs the converse: what the
run against a given program sends (`said_program`), so that words the check accepts are an accepted run
(`verdict_program`). ONE execution each; no assumption but that every word fits its message's width.
-/

set_option autoImplicit false

namespace Verity.Constructions.Poub.Library

open _root_.Constructions _root_.Constructions.PoUB Rounds Rounds.Execution

/-- A program as a strategy of the library's graph: the next message's words from the words of the messages so far. -/
def playing (S : Scheme) (f : List (List ℕ) → Option (List ℕ)) : Strategy :=
  fun d => d.getLast?.bind fun xs => (f (decs S xs.tail)).map (enc (widthAt S xs.tail.length))

theorem enc_length (w : ℕ) (ws : List ℕ) : (enc w ws).length = ws.length * w := by
  induction ws with
  | nil => simp [enc]
  | cons x ws ih => simp only [enc, List.flatMap_cons, List.length_append] at ih ⊢; rw [ih]; simp [word]; ring

/-- Words that fit are read back. -/
theorem dec_enc {w : ℕ} (pos : 0 < w) (ws : List ℕ) (fit : ∀ x ∈ ws, x < 2 ^ w) : dec w (enc w ws) = ws := by
  have key : ∀ (ws : List ℕ) (f : ℕ), ws.length ≤ f → (∀ x ∈ ws, x < 2 ^ w) → decN w f (enc w ws) = ws := by
    intro ws
    induction ws with
    | nil => intro f _ _; cases f <;> rfl
    | cons x ws ih =>
      intro f le fit
      obtain ⟨f, rfl⟩ : ∃ g, f = g + 1 := ⟨f - 1, by simp at le; omega⟩
      have hw : (word w x).length = w := by simp [word]
      have e : enc w (x :: ws) = word w x ++ enc w ws := rfl
      rw [e]
      have ne : word w x ++ enc w ws ≠ [] := by
        intro h
        have := congrArg List.length h
        simp [hw] at this
        omega
      obtain ⟨b, m, hm⟩ := List.exists_cons_of_ne_nil ne
      rw [hm]
      simp only [decN]
      rw [← hm, List.take_left' hw, List.drop_left' hw, unword_word w x (fit x (by simp)),
        ih f (by simpa using le) fun y hy => fit y (by simp [hy])]
  exact key ws _ (by rw [enc_length]; exact Nat.le_mul_of_pos_right _ pos) fit

theorem mapM_some {α β : Type} (g : α → β) : ∀ xs : List α, (xs.map fun a => some (g a)).mapM id = some (xs.map g)
  | [] => rfl
  | a :: xs => by simp [List.mapM_cons, mapM_some g xs]

theorem mapM_none {β : Type} : ∀ xs : List (Option β), none ∈ xs → xs.mapM id = none
  | [], h => by simp at h
  | none :: xs, _ => by simp [List.mapM_cons]
  | some b :: xs, h => by simp [List.mapM_cons, mapM_none xs (by simpa using h)]

section

variable (S : Scheme) (D : PoUB.Session) (f : List (List ℕ) → Option (List ℕ)) (ω : ℕ → ℕ) (E : ℕ → Option (List ℕ))

/-- The words of the first `m` messages the table `E` gives. -/
def firsts (m : ℕ) : List (List ℕ) := (List.range m).map fun i => (E i).getD []

/-- **The table `E` is what the program `f` and the coins `ω` say**, message by message, each word fitting its width. -/
structure Tells : Prop where
  coin : ∀ i < 4 * D.windows + 2, kindAt D.windows i = .coin → E i = some [ω (coinNo i)]
  program : ∀ i < 4 * D.windows + 2, kindAt D.windows i = .prover → (∀ j < i, (E j).isSome) → f (firsts E i) = E i
  close : ∀ i < 4 * D.windows + 2, kindAt D.windows i = .close → (∀ j < i, (E j).isSome) →
    E i = some [S.close (firsts E i)]
  fit : ∀ i < 4 * D.windows + 2, ∀ ws, E i = some ws → ∀ x ∈ ws, x < 2 ^ widthAt S i
  pos : ∀ i, 0 < widthAt S i

variable {S D f ω E}

theorem firsts_length (m : ℕ) : (firsts E m).length = m := by simp [firsts]

theorem decs_firsts (h : Tells S D f ω E) {m : ℕ} (le : m ≤ 4 * D.windows + 2) :
    decs S ((List.range m).map fun i => enc (widthAt S i) ((E i).getD [])) = firsts E m := by
  unfold decs firsts
  refine List.ext_getElem (by simp) fun i h1 h2 => ?_
  have hi : i < m := by simpa using h2
  simp only [List.getElem_mapIdx, List.getElem_map, List.getElem_range]
  refine dec_enc (h.pos i) _ fun x hx => ?_
  cases he : E i with
  | none => rw [he] at hx; simp at hx
  | some ws => rw [he] at hx; exact h.fit i (by omega) ws he x hx

open Classical in
/-- What the run sends at message `i`: the table's words, where no message up to it is an abort. -/
noncomputable def sends (S : Scheme) (E : ℕ → Option (List ℕ)) (i : ℕ) : Option Message :=
  if ∀ j ≤ i, (E j).isSome then some (enc (widthAt S i) ((E i).getD [])) else none

open Classical in
theorem args_program (m : ℕ) : ((some [] : Option Message) :: (List.range m).map (sends S E)).mapM id =
    if ∀ j < m, (E j).isSome then some ([] :: (List.range m).map fun i => enc (widthAt S i) ((E i).getD [])) else none := by
  split
  · rename_i all
    have : (List.range m).map (sends S E) =
        (List.range m).map fun i => some (enc (widthAt S i) ((E i).getD [])) := by
      refine List.map_congr_left fun i hi => ?_
      have hi := List.mem_range.1 hi
      exact ite_eq_left (fun j le => all j (by omega))
    rw [this, List.mapM_cons, mapM_some]
    rfl
  · rename_i no
    push Not at no
    obtain ⟨j, lt, hj⟩ := no
    refine mapM_none _ (List.mem_cons_of_mem _ (List.mem_map.2 ⟨j, List.mem_range.2 lt, ?_⟩))
    exact ite_eq_right fun h => hj (h j le_rfl)

/-- **The run against a program, message by message.** ONE execution. -/
theorem said_program (h : Tells S D f ω E) : ∀ m ≤ 4 * D.windows + 2,
    said (logAt S D (playing S f) ω m) = (List.range m).map (sends S E)
  | 0, _ => rfl
  | m + 1, le => by
    have ih := said_program h m (by omega)
    have kind : (kinds D.windows)[m]? = some (kindAt D.windows m) := by
      unfold kinds; rw [List.getElem?_map, List.getElem?_range (by omega)]; rfl
    have step : logAt S D (playing S f) ω (m + 1) = turn (playing S f) "prover" (coins ω) (logAt S D (playing S f) ω m)
        (Kind.action S "prover" "attester" (kindAt D.windows m)) := by
      unfold logAt moves; rw [List.take_add_one, kind]; simp
    have len := length_logAt S D (playing S f) ω m
    rw [Nat.min_eq_left (by omega)] at len
    rw [step, said_turn, ih, List.range_succ, List.map_append]
    congr 1
    simp only [List.map_cons, List.map_nil, List.cons.injEq, and_true]
    have args := args_program (S := S) (E := E) m
    rw [← ih] at args
    unfold reply
    rw [args]
    by_cases all : ∀ j < m, (E j).isSome
    rotate_left
    · rw [ite_eq_right all]
      show _ = sends S E m
      rw [show sends S E m = none from ite_eq_right fun h => all fun j lt => h j (by omega)]
      rfl
    rw [ite_eq_left all]
    have dc := decs_firsts h (m := m) (by omega)
    cases hk : kindAt D.windows m with
    | coin =>
      have hE := h.coin m (by omega) hk
      have sm : sends S E m = some (word (widthAt S m) (ω (coinNo m))) := by
        unfold sends
        rw [ite_eq_left fun j le => (Nat.lt_or_eq_of_le le).elim (all j) fun e => by rw [e, hE]; rfl, hE]
        simp [enc]
      rw [sm]
      simp [StateT.run, record_fst, Kind.action, Action.respond, PrivateInput.respond, coins, len]
      change Option.bind (some _) _ = _
      simp [word]
    | prover =>
      have hE := h.program m (by omega) hk all
      have : (((playing S f).record "prover" (coins ω) (Kind.action S "prover" "attester" .prover
          ((logAt S D (playing S f) ω m).length + 1)) (some ([] :: (List.range m).map fun i => enc (widthAt S i) ((E i).getD [])))).run
          (logAt S D (playing S f) ω m)).1 = (E m).map (enc (widthAt S m)) := by
        rw [← hE, ← dc]
        simp [StateT.run, record_fst, Kind.action, playing]
      rw [this]
      unfold sends
      cases he : E m with
      | none => rw [ite_eq_right fun h => by have := h m le_rfl; rw [he] at this; cases this]; rfl
      | some ws =>
        rw [ite_eq_left fun j le => (Nat.lt_or_eq_of_le le).elim (all j) fun e => by rw [e, he]; rfl]; rfl
    | close =>
      have hE := h.close m (by omega) hk all
      have wd : widthAt S m = S.width := by
        unfold kindAt at hk
        split at hk
        · subst m; unfold widthAt; exact ite_eq_right (by omega)
        · split at hk <;> cases hk
      have : (((playing S f).record "prover" (coins ω) (Kind.action S "prover" "attester" .close
          ((logAt S D (playing S f) ω m).length + 1)) (some ([] :: (List.range m).map fun i => enc (widthAt S i) ((E i).getD [])))).run
          (logAt S D (playing S f) ω m)).1 = some (enc S.width [S.close (firsts E m)]) := by
        rw [← dc]
        simp [StateT.run, record_fst, Kind.action, Action.respond, PrivateInput.respond]
        rfl
      rw [this]
      unfold sends
      rw [ite_eq_left fun j le => (Nat.lt_or_eq_of_le le).elim (all j) fun e => by rw [e, hE]; rfl, hE, wd]
      rfl

/-- The words of message `i` of the run: the table's, where no message up to it is an abort, else none. -/
theorem words_program (h : Tells S D f ω E) {i : ℕ} (lt : i < 4 * D.windows + 2) :
    (words S D (playing S f) ω).getD i [] = open Classical in if ∀ j ≤ i, (E j).isSome then (E i).getD [] else [] := by
  classical
  have tr : transcript S D (playing S f) ω = (List.range (4 * D.windows + 2)).map (sends S E) := by
    unfold transcript
    rw [show (kinds D.windows).length = 4 * D.windows + 2 by simp [kinds]]
    exact said_program h _ le_rfl
  rw [words_getD, tr, List.getElem?_map, List.getElem?_range lt]
  simp only [Option.map_some, Option.join_some]
  unfold sends
  split
  · rename_i all
    have := all i le_rfl
    obtain ⟨ws, he⟩ := Option.isSome_iff_exists.1 this
    rw [he]
    exact dec_enc (h.pos i) _ (h.fit i lt ws he)
  · simp [dec, decN]

open private play_chain from constructions.PoUB.Run in
/-- **Words the check accepts are an accepted run**: where no message aborts and `accepts` holds of the table's words,
the verdict of the run against the program is yes. ONE execution. -/
theorem verdict_program (h : Tells S D f ω E) (all : ∀ j < 4 * D.windows + 2, (E j).isSome)
    (ok : accepts S D (firsts E (4 * D.windows + 2)) = true) : verdict S D (playing S f) ω = some [true] := by
  unfold verdict graph
  generalize acts : moves S "prover" "attester" (kinds D.windows) = as
  rw [(play_chain (playing S f) "prover" (coins ω) (as ++ [(fun _ => .test "verifier" fun xs =>
    accepts S D (decs S xs.tail) : ∀ n, Action Ask n)]) 0 [] (fun _ => some []) rfl (by simp [said])).2]
  rw [List.foldl_append, List.foldl_cons, List.foldl_nil, said_turn]
  have klen : (kinds D.windows).length = 4 * D.windows + 2 := by simp [kinds]
  have alen : as.length = 4 * D.windows + 2 := by rw [← acts]; simp [moves, klen]
  have hl : as.foldl (turn (playing S f) "prover" (coins ω)) [] = logAt S D (playing S f) ω (4 * D.windows + 2) := by
    unfold logAt; rw [← klen, List.take_length, acts]
  rw [hl]
  have sd := said_program h _ le_rfl
  have args := args_program (S := S) (E := E) (4 * D.windows + 2)
  rw [← sd, ite_eq_left all] at args
  have slen : (said (logAt S D (playing S f) ω (4 * D.windows + 2))).length = 4 * D.windows + 2 := by rw [sd]; simp
  simp only [List.length_nil, Nat.zero_add, List.length_append, List.length_singleton, alen, List.getElem?_cons_succ]
  rw [List.getElem?_append_right (by rw [slen]), slen, Nat.sub_self]
  simp only [List.getElem?_cons_zero, Option.join_some, reply]
  rw [args]
  have dc := decs_firsts h (m := 4 * D.windows + 2) le_rfl
  simp [StateT.run, record_fst, Action.test, Action.respond, PrivateInput.respond, dc, ok]
  rfl

end

end Verity.Constructions.Poub.Library
