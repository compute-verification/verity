import Proofs.Constructions.FlockTyped.ConversationLaw

/-! The conversation's root is one on every coins, for any prover (`response_rooted`): it is the first message, sent
before the first draw (`order_law`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

variable {E Digest : Type} (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints)

/-- A response read from the messages has the root the first message reads as. -/
theorem readSession_root (S : Constraints) {x : Message} {rs : List Message} {m : SessionResponse Digest E E S}
    (h : (readSession coin numberBits digest digestBits S).all (x :: rs) = some m) :
    ((Format.list (Format.fixed digest digestBits)).codec.decode x) = some m.root := by
  unfold Replies.all at h
  split at h
  · rename_i y heq
    cases h
    unfold readSession at heq
    simp only [bind, StateT.bind, Replies.next, pure, StateT.pure, Option.bind_eq_some_iff, Option.map_eq_some_iff] at heq
    obtain ⟨_, ⟨r, hd, rfl⟩, _, _, _, _, _, _, _, _, fin⟩ := heq
    obtain ⟨rfl, -⟩ := Prod.mk.inj (Option.some.inj fin)
    exact hd
  · cases h

/-- Nothing reads as a response. -/
theorem readSession_nil (S : Constraints) :
    (readSession coin numberBits digest digestBits S (E := E)).all [] = none := by
  unfold Replies.all readSession
  simp [bind, StateT.bind, Replies.next]

theorem split_send (ts : List Move) (x : Message) (ms : List Message) :
    (split (.send :: ts) (x :: ms)).1 = x :: (split ts ms).1 := rfl

/-- Any prover's response is read from messages whose first is the root's. -/
theorem response_first (s : DecidedStatement D commit) (σ : Strategy) (c : SessionCoins E (constraints s))
    (m : SessionResponse Digest E E (constraints s))
    (h : response coin numberBits digest digestBits D commit constraints s σ c = some m) :
    ∃ x, (chainMessages (sessionTurns (constraints s) numberBits) σ (sessionDraws coin numberBits c)).take 1 = [some x] ∧
      (Format.list (Format.fixed digest digestBits)).codec.decode x = some m.root := by
  unfold response at h
  obtain ⟨ms, hms, hr⟩ := Option.bind_eq_some_iff.mp h
  rw [eq_map_some hms]
  cases ms with
  | nil => simp [split, readSession_nil] at hr
  | cons x rest =>
    rw [show sessionTurns (constraints s) numberBits = .send :: _ from rfl, split_send] at hr
    exact ⟨x, rfl, readSession_root coin numberBits digest digestBits _ hr⟩

/-- **The root of any prover's response is one on every coins**: no assumption for the conversation's run. -/
theorem response_rooted (s : DecidedStatement D commit) (σ : Strategy) (c c' : SessionCoins E (constraints s))
    (m m' : SessionResponse Digest E E (constraints s))
    (h : response coin numberBits digest digestBits D commit constraints s σ c = some m)
    (h' : response coin numberBits digest digestBits D commit constraints s σ c' = some m') : m.root = m'.root := by
  obtain ⟨x, hx, dx⟩ := response_first coin numberBits digest digestBits D commit constraints s σ c m h
  obtain ⟨x', hx', dx'⟩ := response_first coin numberBits digest digestBits D commit constraints s σ c' m' h'
  have same := order_law (sessionTurns (constraints s) numberBits) σ (sessionDraws coin numberBits c)
    (sessionDraws coin numberBits c') 0 (by simp [sessionTurns, drawsIn, Move.isDraw])
  rw [hx, hx'] at same
  cases same
  exact Option.some.inj (dx.symm.trans dx')

end Constructions.FlockTyped
