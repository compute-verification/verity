import Proofs.Flock.Argument.Spot.Strategy

/-!
# The played verdict over the challenge messages as drawn

Probabilities over executions. `BoundOn.rate_played` enumerates the blocks and children and writes each challenge as
one message: one filling of the bits the decoders do not read. Core's coin turn draws the whole message. `rate_fillings`
is the average over the fillings, each a `BoundOn` of its own, and `rate_drawn` reads it over the two challenge
messages, each uniform among the lists of its width, where every such list is one block (or child) and one filling.
Nothing is lost: each pair of messages is one block, one child and one pair of fillings.
-/

set_option autoImplicit false

namespace FlockArgument.Spot

open Verity Verity.Flock.Argument Verity.Security Verity.Security.Sampled
open Rounds (Message)
open Rounds.Execution (Strategy)

variable {Q : Type} {F : Q → Argued} {c : Chain} {blocks : ℕ} {r₁ : List ℕ}
  {key : CircuitStatement (c.circuit (2 * blocks)) rowCommitment → Q} [Fintype Q] {reruns : ℕ}
  {P₁ P₂ : Type} [Fintype P₁] [Fintype P₂] [Nonempty P₁] [Nonempty P₂]
  {p : P₁ → P₂ → Prover ByteArray (Fin blocks) ByteArray (Fin 2) (layout c blocks r₁).design.Child (Rounds.Reply Ask)}
  {read : ∀ ρ₁ ρ₂, Reading (layout c blocks r₁).design (c.circuit (2 * blocks)) (layout c blocks r₁).owner
    rowCommitment Op.eval (fun st => Argued.Related F (key st))
    (fun w j => (Verity.Flock.Argument.design (layout c blocks r₁)).statement () (p ρ₁ ρ₂).first w.1
      ((p ρ₁ ρ₂).second w.1) w.2 j)}

open Classical in
/-- **The played verdict, averaged over the fillings.** For each pair of fillings `ρ₁`, `ρ₂` of the bits the decoders
do not read, `h ρ₁ ρ₂` is a `BoundOn` of the event that Core's `play` of the composed graph against `τ` returns the
verdict one on the challenge messages `msg₁ ρ₁ a` and `msg₂ ρ₂ k`. The average over the fillings of the average over
blocks and children of the probability of the verdict one, over the selected instance's live coins, counted where a
block is incorrect at the trace the filling's extractor returns (`(h ρ₁ ρ₂).harm`), is at most `31/32` and the
average over the fillings of the slack (`BoundOn.slack`: knowledge errors and pair term). -/
theorem rate_fillings (g : Rounds.Graph Ask 1) (d : Message) (τ : Strategy) (msg₁ : P₁ → Fin blocks → Message)
    (msg₂ : P₂ → Fin 2 → Message) (sel : P₁ → P₂ → Fin blocks → Fin 2 → Q)
    (h : ∀ ρ₁ ρ₂, BoundOn (p ρ₁ ρ₂) (read ρ₁ ρ₂) reruns fun u =>
      won g d τ (msg₁ ρ₁ u.1.1) (msg₂ ρ₂ u.1.2) (F (sel ρ₁ ρ₂ u.1.1 u.1.2)) (u.2.1 (sel ρ₁ ρ₂ u.1.1 u.1.2)))
    (sixteen : blocks = 16) :
    (∑ ρ₁, ∑ ρ₂, if (h ρ₁ ρ₂).harm then
        (∑ a, ∑ k, Claims.Pr fun ω : Live (F (sel ρ₁ ρ₂ a k)).setting =>
          won g d τ (msg₁ ρ₁ a) (msg₂ ρ₂ k) (F (sel ρ₁ ρ₂ a k)) ω) / (blocks * 2 : ℕ) else 0) /
        ((Fintype.card P₁ : ℝ) * Fintype.card P₂) ≤
      31 / 32 + (∑ ρ₁, ∑ ρ₂, (h ρ₁ ρ₂).slack) / ((Fintype.card P₁ : ℝ) * Fintype.card P₂) := by
  rw [← FlockArgument.avg_const_add]
  refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun ρ₁ _ => Finset.sum_le_sum fun ρ₂ _ => ?_) (by positivity)
  by_cases harm : (h ρ₁ ρ₂).harm
  · simp only [harm, ↓reduceIte]
    exact BoundOn.rate_played g d τ (msg₁ ρ₁) (msg₂ ρ₂) (sel ρ₁ ρ₂) (h ρ₁ ρ₂) harm sixteen
  · simp only [harm, ↓reduceIte]
    exact add_nonneg (by norm_num) (BoundOn.slack_nonneg _)

open Classical in
/-- **The played verdict over the challenge messages as drawn.** The first challenge message is uniform among the
lists of `w₁` bits and the second among those of `w₂`; `e₁` reads a first message as its block and its filling and
`e₂` a second as its child and its filling, each message once. With `h` as in `rate_fillings`, the challenge
messages of a block, a child and fillings being the lists `e₁` and `e₂` read them from: the average over both
messages of the probability, over the selected instance's live coins, that Core's `play` of the composed graph
against `τ` returns the verdict one, counted where a block is incorrect at the trace the fillings' extractor returns,
is at most `31/32` and the average over the fillings of the slack. -/
theorem rate_drawn {w₁ w₂ : ℕ} (e₁ : List.Vector Bool w₁ ≃ Fin blocks × P₁) (e₂ : List.Vector Bool w₂ ≃ Fin 2 × P₂)
    (g : Rounds.Graph Ask 1) (d : Message) (τ : Strategy) (sel : P₁ → P₂ → Fin blocks → Fin 2 → Q)
    (h : ∀ ρ₁ ρ₂, BoundOn (p ρ₁ ρ₂) (read ρ₁ ρ₂) reruns fun u =>
      won g d τ (e₁.symm (u.1.1, ρ₁)).val (e₂.symm (u.1.2, ρ₂)).val (F (sel ρ₁ ρ₂ u.1.1 u.1.2))
        (u.2.1 (sel ρ₁ ρ₂ u.1.1 u.1.2)))
    (sixteen : blocks = 16) :
    (∑ x : List.Vector Bool w₁, ∑ y : List.Vector Bool w₂, if (h (e₁ x).2 (e₂ y).2).harm then
        Claims.Pr fun ω : Live (F (sel (e₁ x).2 (e₂ y).2 (e₁ x).1 (e₂ y).1)).setting =>
          won g d τ x.val y.val (F (sel (e₁ x).2 (e₂ y).2 (e₁ x).1 (e₂ y).1)) ω else 0) /
        ((Fintype.card (List.Vector Bool w₁) : ℝ) * Fintype.card (List.Vector Bool w₂)) ≤
      31 / 32 + (∑ ρ₁, ∑ ρ₂, (h ρ₁ ρ₂).slack) / ((Fintype.card P₁ : ℝ) * Fintype.card P₂) := by
  let G : Fin blocks × P₁ → Fin 2 × P₂ → ℝ := fun s t => if (h s.2 t.2).harm then
    Claims.Pr fun ω : Live (F (sel s.2 t.2 s.1 t.1)).setting =>
      won g d τ (e₁.symm (s.1, s.2)).val (e₂.symm (t.1, t.2)).val (F (sel s.2 t.2 s.1 t.1)) ω else 0
  have terms : ∀ (x : List.Vector Bool w₁) (y : List.Vector Bool w₂),
      (if (h (e₁ x).2 (e₂ y).2).harm then
        Claims.Pr fun ω : Live (F (sel (e₁ x).2 (e₂ y).2 (e₁ x).1 (e₂ y).1)).setting =>
          won g d τ x.val y.val (F (sel (e₁ x).2 (e₂ y).2 (e₁ x).1 (e₂ y).1)) ω else 0) = G (e₁ x) (e₂ y) := by
    intro x y
    simp only [G, Prod.mk.eta, Equiv.symm_apply_apply]
  have sums : ∑ x : List.Vector Bool w₁, ∑ y : List.Vector Bool w₂, G (e₁ x) (e₂ y) =
      ∑ ρ₁, ∑ ρ₂, ∑ a, ∑ k, G (a, ρ₁) (k, ρ₂) := by
    have inner : ∀ s, ∑ y : List.Vector Bool w₂, G s (e₂ y) = ∑ t, G s t := fun s => Equiv.sum_comp e₂ (G s)
    simp only [inner]
    rw [Equiv.sum_comp e₁ fun s => ∑ t, G s t]
    simp only [Fintype.sum_prod_type]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun ρ₁ _ => ?_
    calc ∑ a, ∑ k, ∑ ρ₂, G (a, ρ₁) (k, ρ₂) = ∑ a, ∑ ρ₂, ∑ k, G (a, ρ₁) (k, ρ₂) :=
          Finset.sum_congr rfl fun a _ => Finset.sum_comm
      _ = ∑ ρ₂, ∑ a, ∑ k, G (a, ρ₁) (k, ρ₂) := Finset.sum_comm
  have c₁ : (Fintype.card (List.Vector Bool w₁) : ℝ) = (blocks : ℝ) * Fintype.card P₁ := by
    rw [Fintype.card_congr e₁, Fintype.card_prod, Fintype.card_fin, Nat.cast_mul]
  have c₂ : (Fintype.card (List.Vector Bool w₂) : ℝ) = 2 * Fintype.card P₂ := by
    rw [Fintype.card_congr e₂, Fintype.card_prod, Fintype.card_fin, Nat.cast_mul, Nat.cast_ofNat]
  have fill := rate_fillings g d τ (fun ρ₁ a => (e₁.symm (a, ρ₁)).val) (fun ρ₂ k => (e₂.symm (k, ρ₂)).val) sel h
    sixteen
  have pulled : ∀ ρ₁ ρ₂, (∑ a, ∑ k, G (a, ρ₁) (k, ρ₂)) / (blocks * 2 : ℕ) =
      if (h ρ₁ ρ₂).harm then
        (∑ a, ∑ k, Claims.Pr fun ω : Live (F (sel ρ₁ ρ₂ a k)).setting =>
          won g d τ (e₁.symm (a, ρ₁)).val (e₂.symm (k, ρ₂)).val (F (sel ρ₁ ρ₂ a k)) ω) / (blocks * 2 : ℕ)
      else 0 := by
    intro ρ₁ ρ₂
    by_cases harm : (h ρ₁ ρ₂).harm <;> simp [G, harm]
  simp only [terms]
  rw [sums, c₁, c₂]
  refine le_trans (le_of_eq ?_) fill
  simp only [← pulled, ← Finset.sum_div]
  have p₁ : (0 : ℝ) < Fintype.card P₁ := by exact_mod_cast Fintype.card_pos
  have p₂ : (0 : ℝ) < Fintype.card P₂ := by exact_mod_cast Fintype.card_pos
  have pb : (0 : ℝ) < (blocks : ℝ) := by rw [sixteen]; norm_num
  push_cast
  field_simp

end FlockArgument.Spot
