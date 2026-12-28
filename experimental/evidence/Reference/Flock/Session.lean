import evidence.Constructions.Flock.Zk
import evidence.Reference.Flock.Rounds

/-! The session numbered, for the proofs, and its graph's execution read
    through it. No construction or statement reads the numbered protocol. -/
set_option autoImplicit false
namespace Verity.Flock.Argument
open _root_.Flock
open Rounds (Handler)

/-- A run that returns is the numbered run with its verdict read off. -/
theorem ok_of_bind {f : Rounds.History → Option Rounds.Message} {x : Except String Rounds.History}
    {out : Option Rounds.Message} {h : Rounds.History}
    (ran : (do let h ← x; pure (f h,h)) = Except.ok (out,h)) : x = .ok h ∧ out = f h := by
  cases x with
  | error => cases ran
  | ok h' => cases ran; exact ⟨rfl,rfl⟩

/-- One statement's interaction, then a verdict, as a Core protocol. -/
def protocolWith (o : Ops) (s : Setting) (decision : Setting → List Rounds.Message → V Unit := decisionWith o) :
    Rounds.Protocol Ask := argument s.schedule.turns fun ms => (decision s ms).isOk

/-- Flock for one statement as a Core protocol. -/
def protocol (s : Setting) : Rounds.Protocol Ask := inlined% protocolWith Plain.ops s decision

theorem protocol_eq (s : Setting) : protocol s = protocolWith Plain.ops s := rfl

/-- **The session's graph at execution.** Against every handler its run is
    `Protocol.interact` on the numbered session: the verdict is the entry
    after the turns and the record is the history. -/
theorem graphWith_interact {m : Type → Type} [Monad m] [LawfulMonad m] [MonadExceptOf String m] (o : Ops) (s : Setting)
    (decision : Setting → List Rounds.Message → V Unit) (reply : Handler Ask m) :
    (graphWith o s decision).interact reply Fin.elim0 =
      (do let h ← (protocolWith o s decision).interact (Handler.numbered reply)
          pure (h[s.schedule.turns.length]?.join,h)) :=
  graph_interact _ _ reply

theorem graph_interact_protocol {m : Type → Type} [Monad m] [LawfulMonad m] [MonadExceptOf String m] (s : Setting)
    (reply : Handler Ask m) :
    (graph s).interact reply Fin.elim0 =
      (do let h ← (protocol s).interact (Handler.numbered reply)
          pure (h[s.schedule.turns.length]?.join,h)) :=
  graphWith_interact Plain.ops s decision reply

section Laws
variable {s : Setting}

/-- Any prover: its replies are arbitrary and the verifier follows the
    protocol. A verdict of one means every message arrived and Flock's
    verifier accepted them. -/
theorem protocol_accepted {reply : Rounds.Reply Ask} {h : Rounds.History} (honest : Rounds.Follows "verifier" reply)
    (ran : Rounds.Protocol.interact (protocol s) reply = .ok h)
    (one : h[s.schedule.turns.length]?.join = some [true]) :
    ∃ messages, (List.range s.schedule.turns.length).mapM (fun i => h[i]?.join) = some messages ∧
      Accepts s messages := by
  unfold protocol argument at ran
  rw [← interaction_length (turns := s.schedule.turns) [] 0] at ran one ⊢
  obtain ⟨messages,arrived,ok⟩ := (Rounds.verdict_one_of honest ran).mp one
  exact ⟨messages,arrived,decision_ok ok⟩

/-- One omitted reply or one missing coin leaves the verdict absent. -/
theorem protocol_absent {reply : Rounds.Reply Ask} {h : Rounds.History} (honest : Rounds.Follows "verifier" reply)
    (ran : Rounds.Protocol.interact (protocol s) reply = .ok h)
    {i : Nat} (lt : i < s.schedule.turns.length) (omitted : h[i]?.join = none) :
    h[s.schedule.turns.length]?.join = none := by
  unfold protocol argument at ran
  rw [← interaction_length (turns := s.schedule.turns) [] 0] at ran lt ⊢
  exact Rounds.verdict_absent_of honest ran (List.mem_range.mpr lt) omitted

/-- Any prover, at graph execution: the handler is arbitrary but for the
    verifier's actions. A verdict of one means every message arrived and
    Flock's verifier accepted them. -/
theorem graph_accepted {reply : Handler Ask (Except String)} {h : Rounds.Record}
    (honest : Handler.Follows "verifier" reply)
    (ran : (graph s).interact reply Fin.elim0 = .ok (some [true],h)) :
    ∃ messages, (List.range s.schedule.turns.length).mapM (fun i => h[i]?.join) = some messages ∧
      Accepts s messages := by
  rw [graph_interact_protocol] at ran
  obtain ⟨ran,one⟩ := ok_of_bind ran
  exact protocol_accepted (Handler.numbered_follows honest) ran one.symm

/-- One omitted reply or one missing coin leaves the verdict absent. -/
theorem graph_absent {reply : Handler Ask (Except String)} {h : Rounds.Record} {out : Option Rounds.Message}
    (honest : Handler.Follows "verifier" reply) (ran : (graph s).interact reply Fin.elim0 = .ok (out,h))
    {i : Nat} (lt : i < s.schedule.turns.length) (omitted : h[i]?.join = none) : out = none := by
  rw [graph_interact_protocol] at ran
  obtain ⟨numbered,rfl⟩ := ok_of_bind ran
  exact protocol_absent (Handler.numbered_follows honest) numbered lt omitted

end Laws
end Verity.Flock.Argument

namespace Verity.Flock.Masked
open Verity.Flock.Argument

/-- Masked Flock for one statement, numbered. -/
def protocol (s : Setting) : Rounds.Protocol Ask := protocolWith ops s

theorem graph_interact_protocol {m : Type → Type} [Monad m] [LawfulMonad m] [MonadExceptOf String m] (s : Setting)
    (reply : Rounds.Handler Ask m) :
    (graph s).interact reply Fin.elim0 =
      (do let h ← (protocol s).interact (Rounds.Handler.numbered reply)
          pure (h[s.schedule.turns.length]?.join,h)) :=
  graphWith_interact ops s (decisionWith ops) reply

end Verity.Flock.Masked
