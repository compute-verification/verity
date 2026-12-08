module

public import Proofs.Properties.Spec.ListFuel
public import Mathlib.Data.String.Basic

/-!
# A spec's game reads its parties as a set

`prob_same`: against every prover, the game of a party list is the game of any list with the same members, so the
order of the parties and a party listed twice change nothing. A step's coins are one average whatever order its
honest parties flip in (`flipsAvg_perm`), and its move is the real move before every other (`Before`), which
`firstMove` picks whatever the order of the moves (`firstMove_same`).

A list's parties are the verifier and every entry's, none twice (`mem_list_parties`, `nodup_list_parties`), and what
a party besides the prover holds of an entry's run is what it holds of the list's inside that entry
(`holdsAt_entry_of`).
-/

@[expose] public section

namespace Core.Spec.ListSim

open Verity
open scoped ENNReal

section Ahead

theorem ahead_irrefl (p : Party) : p.ahead p = false := by
  cases p <;> simp [Party.ahead]

theorem ahead_asymm {p q : Party} (h : p.ahead q = true) : q.ahead p = false := by
  cases p <;> cases q
  all_goals first
    | (simp only [Party.ahead, decide_eq_true_eq, decide_eq_false_iff_not] at h ⊢; exact lt_asymm h)
    | simp_all [Party.ahead]

theorem ahead_trans {p q r : Party} (h1 : p.ahead q = true) (h2 : q.ahead r = true) : p.ahead r = true := by
  cases p <;> cases q <;> cases r
  all_goals first
    | (simp only [Party.ahead, decide_eq_true_eq] at h1 h2 ⊢; exact lt_trans h1 h2)
    | simp_all [Party.ahead]

theorem ahead_total {p q : Party} (h : p ≠ q) : p.ahead q = true ∨ q.ahead p = true := by
  cases p <;> cases q
  case attester.attester a b =>
    simp only [Party.ahead, decide_eq_true_eq]
    rcases lt_trichotomy a b with h' | h' | h'
    · exact Or.inl h'
    · exact absurd (h' ▸ rfl) h
    · exact Or.inr h'
  all_goals simp_all [Party.ahead]

end Ahead

section First

/-- The move `a` is made before the move `b` where both are real: at an earlier position, or at the same one by a
party `Party.ahead` puts first. -/
def Before (a b : Party × Move) : Prop :=
  a.2.position < b.2.position ∨ (a.2.position = b.2.position ∧ a.1.ahead b.1 = true)

/-- The move a fold of `pickNext` holds after the moves `seen`: none where there were none, and else one of them
before every other. -/
def Best (seen : List (Party × Move)) : Option (Party × Move) → Prop
  | none => seen = []
  | some r => r ∈ seen ∧ ∀ y ∈ seen, y = r ∨ Before r y

theorem best_pickNext (seen : List (Party × Move)) (acc : Option (Party × Move)) (n : Party × Move)
    (hdet : ∀ a ∈ seen ++ [n], ∀ b ∈ seen ++ [n], a.1 = b.1 → a = b) (h : Best seen acc) :
    Best (seen ++ [n]) (pickNext acc n) := by
  cases acc with
  | none =>
    simp only [Best] at h
    subst h
    simp [pickNext, Best]
  | some e =>
    obtain ⟨he, hall⟩ := h
    simp only [pickNext]
    split_ifs with h1 h2 h3
    · refine ⟨by simp, fun y hy => ?_⟩
      rcases List.mem_append.mp hy with hy | hy
      · right
        rcases hall y hy with rfl | hb
        · exact Or.inl h1
        · rcases hb with hb | ⟨hb, _⟩
          · exact Or.inl (List.lt_trans h1 hb)
          · exact Or.inl (hb ▸ h1)
      · left; simpa using hy
    · refine ⟨by simp [he], fun y hy => ?_⟩
      rcases List.mem_append.mp hy with hy | hy
      · exact hall y hy
      · right; simp only [List.mem_singleton] at hy; subst hy; exact Or.inl h2
    · have heq : n.2.position = e.2.position := by
        rcases Std.lt_trichotomy n.2.position e.2.position with h | h | h
        · exact absurd h h1
        · exact h
        · exact absurd h h2
      refine ⟨by simp, fun y hy => ?_⟩
      rcases List.mem_append.mp hy with hy | hy
      · right
        rcases hall y hy with rfl | hb
        · exact Or.inr ⟨heq, h3⟩
        · rcases hb with hb | ⟨hb, ha⟩
          · exact Or.inl (heq ▸ hb)
          · exact Or.inr ⟨heq.trans hb, ahead_trans h3 ha⟩
      · left; simpa using hy
    · have heq : n.2.position = e.2.position := by
        rcases Std.lt_trichotomy n.2.position e.2.position with h | h | h
        · exact absurd h h1
        · exact h
        · exact absurd h h2
      refine ⟨by simp [he], fun y hy => ?_⟩
      rcases List.mem_append.mp hy with hy | hy
      · exact hall y hy
      · simp only [List.mem_singleton] at hy
        subst hy
        by_cases hp : y.1 = e.1
        · left; exact hdet _ (by simp) _ (by simp [he]) hp
        · right
          rcases ahead_total hp with ha | ha
          · exact absurd ha h3
          · exact Or.inr ⟨heq.symm, ha⟩

theorem best_foldl : ∀ (rest seen : List (Party × Move)) (acc : Option (Party × Move)),
    (∀ a ∈ seen ++ rest, ∀ b ∈ seen ++ rest, a.1 = b.1 → a = b) → Best seen acc →
      Best (seen ++ rest) (rest.foldl pickNext acc)
  | [], seen, acc, _, h => by simpa using h
  | n :: rest, seen, acc, hdet, h => by
    have sub : ∀ a ∈ seen ++ [n], a ∈ seen ++ n :: rest := fun a ha => by
      simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at ha ⊢
      tauto
    have h' := best_pickNext seen acc n (fun a ha b hb => hdet a (sub a ha) b (sub b hb)) h
    have := best_foldl rest (seen ++ [n]) (pickNext acc n) (by simpa using hdet) h'
    simpa using this

theorem best_unique {L : List (Party × Move)} {r₁ r₂ : Party × Move} (h₁ : Best L (some r₁))
    (h₂ : Best L (some r₂)) : r₁ = r₂ := by
  rcases h₁.2 r₂ h₂.1 with h | b₁
  · exact h.symm
  rcases h₂.2 r₁ h₁.1 with h | b₂
  · exact h
  exfalso
  rcases b₁ with b₁ | ⟨e₁, a₁⟩ <;> rcases b₂ with b₂ | ⟨e₂, a₂⟩
  · exact List.lt_asymm b₁ b₂
  · exact List.lt_irrefl _ (e₂ ▸ b₁)
  · exact List.lt_irrefl _ (e₁ ▸ b₂)
  · simp [ahead_asymm a₁] at a₂

theorem best_congr {L L' : List (Party × Move)} (hmem : ∀ a, a ∈ L ↔ a ∈ L') :
    ∀ acc, Best L acc → Best L' acc
  | none, h => by
    simp only [Best] at h ⊢
    subst h
    exact List.eq_nil_iff_forall_not_mem.mpr fun a ha => by simpa using (hmem a).mpr ha
  | some r, ⟨hr, hall⟩ => ⟨(hmem r).mp hr, fun y hy => hall y ((hmem y).mpr hy)⟩

theorem fold_same (q : Party × Move → Bool) {L L' : List (Party × Move)} (hmem : ∀ a, a ∈ L ↔ a ∈ L')
    (hdet : ∀ a ∈ L, ∀ b ∈ L, a.1 = b.1 → a = b) :
    (L.filter q).foldl pickNext none = (L'.filter q).foldl pickNext none := by
  have hF : ∀ a, a ∈ L.filter q ↔ a ∈ L'.filter q := fun a => by simp [List.mem_filter, hmem]
  have hd : ∀ a ∈ L.filter q, ∀ b ∈ L.filter q, a.1 = b.1 → a = b := fun a ha b hb =>
    hdet a (List.mem_filter.mp ha).1 b (List.mem_filter.mp hb).1
  have hd' : ∀ a ∈ L'.filter q, ∀ b ∈ L'.filter q, a.1 = b.1 → a = b := fun a ha b hb =>
    hd a ((hF a).mpr ha) b ((hF b).mpr hb)
  have b₁ := best_foldl (L.filter q) [] none (by simpa using hd) rfl
  have b₂ := best_congr (fun a => (hF a).symm) _ (best_foldl (L'.filter q) [] none (by simpa using hd') rfl)
  simp only [List.nil_append] at b₁ b₂
  generalize (L.filter q).foldl pickNext none = o₁ at b₁ ⊢
  generalize (L'.filter q).foldl pickNext none = o₂ at b₂ ⊢
  cases o₁ <;> cases o₂
  · rfl
  · simp only [Best] at b₁; rw [b₁] at b₂; simp [Best] at b₂
  · simp only [Best] at b₂; rw [b₂] at b₁; simp [Best] at b₁
  · rw [best_unique b₁ b₂]

/-- **`firstMove` reads its moves as a set**, where no party has two of them. -/
theorem firstMove_same {L L' : List (Party × Move)} (hmem : ∀ a, a ∈ L ↔ a ∈ L')
    (hdet : ∀ a ∈ L, ∀ b ∈ L, a.1 = b.1 → a = b) : firstMove L = firstMove L' := by
  unfold firstMove
  exact fold_same _ hmem hdet

variable {l l' : List Party} (hl : ∀ p, p ∈ l ↔ p ∈ l')
include hl

theorem map_mem (g : Party → Move) : ∀ a, a ∈ l.map (fun p => (p, g p)) ↔ a ∈ l'.map (fun p => (p, g p)) := by
  intro a; simp [hl]

theorem pickOf_same (first : Bool) (g : Party → Move) :
    pickOf first (l.map fun p => (p, g p)) = pickOf first (l'.map fun p => (p, g p)) := by
  have hdet : ∀ (L : List (Party × Move)), (∀ a ∈ L, a.2 = g a.1) → ∀ a ∈ L, ∀ b ∈ L, a.1 = b.1 → a = b :=
    fun L hL a ha b hb h => Prod.ext h (by rw [hL a ha, hL b hb, h])
  have hg : ∀ a ∈ l.map (fun p => (p, g p)), a.2 = g a.1 := by
    intro a ha; obtain ⟨p, _, rfl⟩ := List.mem_map.mp ha; rfl
  unfold pickOf
  rw [firstMove_same (map_mem hl g) (hdet _ hg)]
  congr 2
  exact firstMove_same (fun a => by simp only [List.mem_filter, map_mem hl g])
    (hdet _ fun a ha => hg a (List.mem_filter.mp ha).1)

theorem step_same (send : Party → String → Option String → ByteArray → Flock.V ByteArray) (first : Bool)
    (g : Party → Move) (run : Run) :
    step send first (l.map fun p => (p, g p)) run = step send first (l'.map fun p => (p, g p)) run := by
  have hw : waiting (l.map fun p => (p, g p)) = waiting (l'.map fun p => (p, g p)) := by
    unfold waiting
    rw [Bool.eq_iff_iff]
    simp only [List.any_eq_true, map_mem hl g]
  unfold step
  rw [pickOf_same hl, hw]

end First

section Flips

/-- The average of `F` over the coins of a step whose honest parties `ps` flip in turn (`flips`). -/
noncomputable def flipsAvg (move : Party → (Nat → Option ByteArray) → Move) :
    List Party → (Party → Nat → Option ByteArray) → ((Party → Nat → Option ByteArray) → ℝ≥0∞) → ℝ≥0∞
  | [], r, F => F r
  | p :: ps, r, F =>
    match move p fun _ => none with
    | .flip n => Game.avg fun c : Flip n => flipsAvg move ps (Function.update r p c.randomness) F
    | _ => flipsAvg move ps r F

variable (move : Party → (Nat → Option ByteArray) → Move)

theorem prob_flips (f : (Party → Nat → Option ByteArray) → Game Run) (t : (r : _) → (f r).Strategy)
    (Ev : Run → Prop) : ∀ (ps : List Party) (r : Party → Nat → Option ByteArray),
    Game.prob Ev ((flips move ps r).bind f) (Game.Strategy.bind _ f (flipsStrategy move ps r) t) =
      flipsAvg move ps r fun r' => Game.prob Ev (f r') (t r')
  | [], _ => rfl
  | p :: ps, r => by
    show Game.prob Ev ((flipThen r p (flips move ps) (move p fun _ => none)).bind f)
        (Game.Strategy.bind _ f (flipThenStrategy r p (flips move ps) (flipsStrategy move ps)
          (move p fun _ => none)) t) = _
    simp only [flipsAvg]
    generalize move p (fun _ => none) = m
    cases m with
    | flip n => exact congrArg Game.avg (funext fun c => prob_flips f t Ev ps _)
    | send => exact prob_flips f t Ev ps r
    | output => exact prob_flips f t Ev ps r
    | abort => exact prob_flips f t Ev ps r
    | wait => exact prob_flips f t Ev ps r
    | done => exact prob_flips f t Ev ps r

theorem flipsAvg_swap {p q : Party} (hpq : p ≠ q) (ps : List Party) (r : Party → Nat → Option ByteArray)
    (F : (Party → Nat → Option ByteArray) → ℝ≥0∞) :
    flipsAvg move (p :: q :: ps) r F = flipsAvg move (q :: p :: ps) r F := by
  simp only [flipsAvg]
  generalize move p (fun _ => none) = a
  generalize move q (fun _ => none) = b
  cases a <;> cases b <;> try rfl
  dsimp only
  rw [Game.avg_comm]
  congr 1; funext d; congr 1; funext c
  rw [Function.update_comm hpq]

theorem flipsAvg_perm {ps ps' : List Party} (h : ps.Perm ps') :
    ps.Nodup → ∀ r F, flipsAvg move ps r F = flipsAvg move ps' r F := by
  induction h with
  | nil => intro _ _ _; rfl
  | cons x _ ih =>
    intro hn r F
    simp only [flipsAvg]
    generalize move x (fun _ => none) = a
    cases a with
    | flip n => exact congrArg Game.avg (funext fun c => ih hn.of_cons _ F)
    | send => exact ih hn.of_cons r F
    | output => exact ih hn.of_cons r F
    | abort => exact ih hn.of_cons r F
    | wait => exact ih hn.of_cons r F
    | done => exact ih hn.of_cons r F
  | swap x y l =>
    intro hn r F
    exact flipsAvg_swap move (fun h => (List.nodup_cons.mp hn).1 (by rw [h]; exact List.mem_cons_self)) l r F
  | trans h₁ _ ih₁ ih₂ => intro hn r F; rw [ih₁ hn, ih₂ (h₁.nodup_iff.mp hn)]

theorem nodup_eraseDups : ∀ (n : Nat) (l : List Party), l.length ≤ n → l.eraseDups.Nodup
  | _, [], _ => by simp [List.eraseDups]
  | 0, _ :: _, h => by simp at h
  | n + 1, a :: as, h => by
    rw [List.eraseDups_cons]
    refine List.nodup_cons.mpr ⟨fun ha => ?_, nodup_eraseDups n _ ?_⟩
    · simp [List.mem_eraseDups, List.mem_filter] at ha
    · exact (List.length_filter_le _ _).trans (by simpa using h)

/-- The honest parties of a party list with the same members flip in a permuted order. -/
theorem honest_perm {l l' : List Party} (hl : ∀ p, p ∈ l ↔ p ∈ l') :
    (l.eraseDups.filter (· != Party.prover)).Perm (l'.eraseDups.filter (· != Party.prover)) :=
  (List.perm_ext_iff_of_nodup ((nodup_eraseDups _ l le_rfl).filter _) ((nodup_eraseDups _ l' le_rfl).filter _)).mpr
    fun p => by simp [List.mem_filter, List.mem_eraseDups, hl]

end Flips

section Game

variable {W : Type} (alg : (p : Party) → p.Reads W → Algorithm) (device : Party → Nat → Device)

/-- **One step of the game of any party list**, against the prover `P`. -/
theorem prob_step (l : List Party) (P : Prover) (Ev : Run → Prop) (fuel : Nat) (st : State) :
    Game.prob Ev (gameOf l alg device (fuel + 1) st) (playOf l alg device P (fuel + 1) st) =
      flipsAvg (fun p r => moveAt alg device st (P.turn device st) r p) (l.eraseDups.filter (· != Party.prover))
        (fun _ _ => none) fun r =>
        afterVal Ev (fun R => Game.avg fun c : Flip (P.turn device st).flip =>
            Game.prob Ev (gameOf l alg device fuel (nextOf device st (P.turn device st) R c.bytes))
              (playOf l alg device P fuel (nextOf device st (P.turn device st) R c.bytes)))
          (step (sendAt device st (P.turn device st)) (P.turn device st).first
            (l.map fun p => (p, moveAt alg device st (P.turn device st) (r p) p)) st.run) := by
  refine (Game.prob_send Ev Turn _ _).trans ?_
  refine (prob_flips _ _ _ Ev _ _).trans ?_
  congr 1
  funext ρ
  dsimp only [playOf]
  erw [prob_after_eq]
  rfl

/-- **The game reads its parties as a set**: against every prover, the games of two party lists with the same members
give every event the same probability. -/
theorem prob_same {l l' : List Party} (hl : ∀ p, p ∈ l ↔ p ∈ l') (P : Prover) (Ev : Run → Prop) :
    ∀ fuel st, Game.prob Ev (gameOf l alg device fuel st) (playOf l alg device P fuel st) =
      Game.prob Ev (gameOf l' alg device fuel st) (playOf l' alg device P fuel st)
  | 0, _ => rfl
  | fuel + 1, st => by
    rw [prob_step, prob_step, flipsAvg_perm _ (honest_perm hl) ((nodup_eraseDups _ l le_rfl).filter _)]
    congr 1
    funext r
    rw [step_same hl]
    congr 1
    funext R
    congr 1
    funext c
    exact prob_same hl P Ev fuel _

/-- **A spec's game is the game of any list of its members.** -/
theorem game_same (S : Spec) (pp : S.Params) (x : S.Statement) {l : List Party} (hl : ∀ p, p ∈ S.parties ↔ p ∈ l)
    (fuel : Nat) (P : Prover) (Ev : Run → Prop) :
    Game.prob Ev (S.game pp x device fuel) (S.play pp x device fuel P) =
      Game.prob Ev (gameOf l (fun p g => build S pp p x g) device fuel {})
        (playOf l (fun p g => build S pp p x g) device P fuel {}) :=
  prob_same _ device hl P Ev fuel {}

end Game

section Parties

theorem mem_list_parties (specs : List Spec) (p : Party) :
    p ∈ (Spec.list specs).parties ↔ p = .verifier ∨ ∃ S ∈ specs, p ∈ S.parties := by
  simp [Spec.list, List.mem_eraseDups, List.mem_flatMap]

theorem nodup_list_parties (specs : List Spec) : (Spec.list specs).parties.Nodup :=
  nodup_eraseDups _ _ le_rfl

/-- What a party besides the prover holds of entry `k`'s run is what it holds of the list's run inside entry `k`,
where the two runs share their entries a party besides the prover holds and its arrival times. -/
theorem holdsAt_entry_of (device : Party → Nat → Device) (σL σS : State) (k : Nat) {q : Party} (hq : q ≠ .prover)
    (hsh : shared σS.run.log = shared (σL.run.log.inside k)) (har : ∀ t, σS.arrival t q = σL.arrival t q) :
    holdsAt device σS q = (holdsAt device σL q).inside k := by
  unfold holdsAt
  have hof : σS.run.log.of q = (σL.run.log.inside k).of q := by
    rw [← shared_of _ _ hq, hsh, shared_of _ _ hq]
  rw [inside_map, of_inside, hof]
  congr 1
  funext e
  simp [har]

end Parties

end Core.Spec.ListSim
