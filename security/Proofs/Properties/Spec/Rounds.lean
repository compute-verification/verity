module

public import Proofs.Properties.Spec.AlsoHeld

/-!
# The verifier's walk of a fold of rounds

An order whose `also` adds nothing is the order (`also_pure`), so a walk that accepts reaches its last round
(`walk_lastHeld`, by `Core.Spec.walk_also_last`). A round the verifier is no party to adds nothing to what it holds
(`lastHeld_skip`), nor does a fold of such rounds but its length (`lastHeld_foldr`). On a log that has the walk's first
log's messages from a round's place on, a round the verifier is a party to reads that log's message there
(`lastHeld_round_from`), and so does each round of a fold (`lastHeld_foldr_from`, `lastHeld_rounds_from`). A fold of
rounds names no run inside but the ones its tail names (`names_foldr`).
-/

@[expose] public section

namespace Core.Spec

open Properties.Spec.Loop

theorem also_pure {W : Type} (O : Order W) : O.also (fun _ => pure ()) = O := by
  induction O with
  | round m next ih => rw [Order.also]; congr; funext r; exact ih r
  | run id input parties inner next _ ihn => rw [Order.also, ihn]
  | last check =>
    rw [Order.also]
    congr
    funext view
    cases check view <;> rfl

/-- **A walk that accepts reaches its last round.** -/
theorem walk_lastHeld (d : Capabilities) {W : Type} {O : Order W} {id : String} {parties : List Party} {M : Log} {h : Held}
    {w : Option Waits} {place : Nat} (hw : O.walk .verifier d id parties () M h w = .output [] place (.ok ())) :
    ∃ h', LastHeld d O id parties M h w h' := by
  rw [← also_pure O] at hw
  obtain ⟨h', hl, -⟩ := walk_also_last d (fun _ => pure ()) O id parties M h w place hw
  exact ⟨h', hl⟩

/-- **A round the verifier is no party to**: it holds nothing there, and the log is as it was. -/
theorem lastHeld_skip {d : Capabilities} {W : Type} {m : Message W} {next : Option ByteArray → Order W} {id : String}
    {parties : List Party} {M : Log} {h : Held} {w : Option Waits} {h' : Held}
    (hl : LastHeld d (.round m next) id parties M h w h') (hm : m.holds .verifier = false) :
    LastHeld d (next none) id parties M (h.push none) w h' := by
  rw [LastHeld, if_neg (by simp [hm])] at hl
  exact hl

/-- **A fold of rounds the verifier is no party to**: where each element's rounds add `n` entries to what it holds and
leave the log as it was, the fold adds `n` for each element. -/
theorem lastHeld_foldr {d : Capabilities} {W : Type} {α : Type} {id : String} {parties : List Party}
    (f : α → Order W → Order W) (n : Nat)
    (hf : ∀ a O M h w h', LastHeld d (f a O) id parties M h w h' →
      ∃ h₀ : Held, h₀.size = h.size + n ∧ LastHeld d O id parties M h₀ w h')
    (next : Order W) :
    ∀ (L : List α) (M : Log) (h : Held) (w : Option Waits) (h' : Held),
      LastHeld d (L.foldr f next) id parties M h w h' →
        ∃ h₀ : Held, h₀.size = h.size + n * L.length ∧ LastHeld d next id parties M h₀ w h'
  | [], _, h, _, _, hl => ⟨h, by simp, hl⟩
  | a :: L, M, h, w, h', hl => by
    obtain ⟨h₁, hs₁, hl⟩ := hf a _ M h w h' hl
    obtain ⟨h₀, hs₀, hl⟩ := lastHeld_foldr f n hf next L M h₁ w h' hl
    refine ⟨h₀, ?_, hl⟩
    rw [hs₀, hs₁, List.length_cons, Nat.mul_succ, Nat.add_assoc, Nat.add_comm n (n * L.length)]

theorem bytes_push_size (h : Held) (b : Stamped) : Held.bytes (h.push (some b)) h.size = b.bytes := by
  simp [Held.bytes]

/-- **A round, on a log that has `M₀`'s messages from the round's place on**: where the verifier is a party to it, it
read `M₀`'s message there and holds its bytes at the end, and where not, it holds no bytes there; the log after it has
`M₀`'s messages from the next place on. -/
theorem lastHeld_round_from {d : Capabilities} {W : Type} {m : Message W} {O : Order W} {id : String}
    {parties : List Party} {M₀ M : Log} {h h' : Held} (hM : ∀ k, h.size ≤ k → M.message k = M₀.message k)
    (hl : LastHeld d (.round m fun _ => O) id parties M h none h') :
    ∃ (M' : Log) (h₀ : Held), h₀.size = h.size + 1 ∧ (∀ k, h₀.size ≤ k → M'.message k = M₀.message k) ∧
      LastHeld d O id parties M' h₀ none h' ∧
      (m.holds .verifier = true → ∃ e, M₀.message h.size = some e ∧ h'.bytes h.size = e.bytes) ∧
      (m.holds .verifier = false → h'.bytes h.size = .empty) := by
  cases hm : m.holds .verifier with
  | false =>
    have hl := lastHeld_skip hl hm
    refine ⟨M, h.push none, by simp, fun k hk => hM k (by simp at hk; omega), hl, fun h => absurd h (by simp),
      fun _ => ?_⟩
    rw [lastHeld_bytes d _ _ _ _ _ _ _ hl h.size (by simp)]
    simp [Held.bytes]
  | true =>
    rw [LastHeld, if_pos hm] at hl
    obtain ⟨-, e, he, hl⟩ := hl
    refine ⟨M.without h.size, h.push (some ⟨e.bytes, e.time⟩), by simp, fun k hk => ?_, hl,
      fun _ => ⟨e, by rw [← hM _ (Nat.le_refl _)]; exact he, ?_⟩, fun h => absurd h (by simp)⟩
    · simp only [Array.size_push] at hk
      rw [message_without_ne (by omega), hM k (by omega)]
    · rw [lastHeld_bytes d _ _ _ _ _ _ _ hl h.size (by simp), bytes_push_size]

/-- **A fold on a log that has `M₀`'s messages from the fold's place on**: where each element's rounds add `n` entries
to what the verifier holds, keep the log's messages `M₀`'s past them and give `G` of the element at its place, the
fold adds `n` for each element and gives `G` of each at its place. -/
theorem lastHeld_foldr_from {d : Capabilities} {W α : Type} {id : String} {parties : List Party} {M₀ : Log} {h' : Held}
    (f : α → Order W → Order W) (n : Nat) (G : α → Nat → Prop)
    (hf : ∀ a O (M : Log) (h : Held), (∀ k, h.size ≤ k → M.message k = M₀.message k) →
      LastHeld d (f a O) id parties M h none h' →
      ∃ (M' : Log) (h₀ : Held), h₀.size = h.size + n ∧ (∀ k, h₀.size ≤ k → M'.message k = M₀.message k) ∧
        LastHeld d O id parties M' h₀ none h' ∧ G a h.size)
    (next : Order W) :
    ∀ (L : List α) (M : Log) (h : Held), (∀ k, h.size ≤ k → M.message k = M₀.message k) →
      LastHeld d (L.foldr f next) id parties M h none h' →
      ∃ (M' : Log) (h₀ : Held), h₀.size = h.size + n * L.length ∧
        (∀ k, h₀.size ≤ k → M'.message k = M₀.message k) ∧ LastHeld d next id parties M' h₀ none h' ∧
        ∀ t a, L[t]? = some a → G a (h.size + n * t)
  | [], M, h, hM, hl => ⟨M, h, by simp, hM, hl, fun _ _ ht => by simp at ht⟩
  | a :: L, M, h, hM, hl => by
    obtain ⟨M₁, h₁, hs₁, hM₁, hl₁, hG₁⟩ := hf a _ M h hM hl
    obtain ⟨M₂, h₂, hs₂, hM₂, hl₂, hG₂⟩ := lastHeld_foldr_from f n G hf next L M₁ h₁ hM₁ hl₁
    have hs : ∀ t, h.size + n * (t + 1) = h₁.size + n * t := fun t => by
      rw [hs₁, Nat.mul_add, Nat.mul_one, Nat.add_comm (n * t) n, ← Nat.add_assoc]
    refine ⟨M₂, h₂, by rw [hs₂, List.length_cons, hs], hM₂, hl₂, fun t b ht => ?_⟩
    cases t with
    | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at ht
      subst ht
      simpa using hG₁
    | succ t =>
      rw [hs]
      exact hG₂ t b (by simpa using ht)

/-- **A fold of rounds on a log that has `M₀`'s messages from the fold's place on**: the verifier read `M₀`'s message
at the place of each round it is a party to and holds its bytes at the end, and holds no bytes at the others. -/
theorem lastHeld_rounds_from {d : Capabilities} {W : Type} {id : String} {parties : List Party} {M₀ : Log} {h' : Held}
    (next : Order W) (L : List (Message W)) (M : Log) (h : Held)
    (hM : ∀ k, h.size ≤ k → M.message k = M₀.message k)
    (hl : LastHeld d (L.foldr (fun m rest => .round m fun _ => rest) next) id parties M h none h') :
    ∃ (M' : Log) (h₀ : Held), h₀.size = h.size + L.length ∧
      (∀ k, h₀.size ≤ k → M'.message k = M₀.message k) ∧ LastHeld d next id parties M' h₀ none h' ∧
      ∀ t m, L[t]? = some m →
        (m.holds .verifier = true → ∃ e, M₀.message (h.size + t) = some e ∧ h'.bytes (h.size + t) = e.bytes) ∧
        (m.holds .verifier = false → h'.bytes (h.size + t) = .empty) := by
  obtain ⟨M', h₀, hs, hM', hl, hG⟩ := lastHeld_foldr_from (M₀ := M₀) (h' := h') _ 1
    (fun m s => (m.holds .verifier = true → ∃ e, M₀.message s = some e ∧ h'.bytes s = e.bytes) ∧
      (m.holds .verifier = false → h'.bytes s = .empty))
    (fun _ _ _ _ hM hl => by
      obtain ⟨M', h₀, hs, hM', hl, hT, hF⟩ := lastHeld_round_from hM hl
      exact ⟨M', h₀, hs, hM', hl, hT, hF⟩) next L M h hM hl
  exact ⟨M', h₀, by simpa using hs, hM', hl, fun t m ht => by simpa using hG t m ht⟩

/-- **A fold of rounds names nothing its tail doesn't**, where each element names nothing its own tail doesn't. -/
theorem names_foldr {i : String} {W : Type} {α : Type} (f : α → Order W → Order W)
    (hf : ∀ a O, Names i (f a O) → Names i O) (next : Order W) :
    ∀ L : List α, Names i (L.foldr f next) → Names i next
  | [], h => h
  | a :: L, h => names_foldr f hf next L (hf a _ h)

/-- A round names nothing its next doesn't. -/
theorem names_round_next {i : String} {W : Type} {m : Message W} {next : Order W}
    (h : Names i (Order.round m fun _ => next)) : Names i next := by
  cases h
  assumption

end Core.Spec
