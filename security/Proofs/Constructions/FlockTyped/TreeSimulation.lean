module

public import Proofs.Constructions.FlockTyped.ChallengeTree

/-! A session with the deployed challenge check. A public decoder fills
the undelivered challenges. Each prover message must be independent
of that choice of completion. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Rounds.Execution Common
open _root_.Flock (F128)
open Claims (Msg ZKmalR)
open Claims.ZKMal (Proto refK)
open Claims.ZKMal.CoinLayer (wrap wrap_binding)
open scoped ENNReal
variable {D : CircuitDescription RowOp} {blindBits width : ℕ}
  {commit : Commitment (Bits blindBits) width} (C : CommitmentCircuit commit)
  (s : DecidedStatement D commit) (least : Nat)

local notation "setup" => (constraints C · least)
local notation "shape" => constraints C s least
local notation "Draw" => FitCoins (E := F128) (constraints C s least)
local notation "Witness" => Opening D (Blind := Bits blindBits)
local notation "Log" => List (Party × Message)
local notation "repair" => trySuffixes numberCodec 128 deployed_codecs.long deployed_codecs.back
  pinned packing (maskSlot C s)

local notation "Tape" => Window F128 shape (maskSlot C s) 1536
local notation "Randomness" => SimWindow F128 shape (maskSlot C s) 1536

noncomputable def proverRound (read : List FlockDeploy.Coin → Draw)
    (frame : Log → ℕ → Msg)
    (a : Witness) (r : Tape) (cs : List FlockDeploy.Coin) (j : ℕ) : Msg :=
  frame (maskedLog numberCodec 128 digestCodec 512 D commit setup (encode C · least)
    (maskSlot C) lagrange skip pinned packing omega _root_.Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau
    1536 innerPoint low s a (read cs) r) j

noncomputable def simulatorTranscript (refs : List (Draw)) (c : Draw) (u : Randomness) : Log :=
  renderTranscript numberCodec 128 digestCodec 512 pinned packing (maskSlot C s) c.1
    (simulate lagrange skip pinned packing omega _root_.Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau
      1536 innerPoint low D commit setup (maskSlot C) s (simWindow 1536 u) (repair refs c).1)

/-- A reference prover, with only the challenge check making logged oracle calls.
The fixed hash computations inside the typed session are pure functions here. -/
noncomputable def treeSession (nr : Msg → ℕ → ℕ) (read : List FlockDeploy.Coin → Draw)
    (frame : Log → ℕ → Msg) (refs : List (Draw)) (dummy : Witness) : Proto (Witness) :=
  wrap (R := Tape) (U := Randomness) nr
    (fun _ a _ r cs => .ret (proverRound C s least read frame a r cs cs.length))
    (fun _ _ r cs => .ret (proverRound C s least read frame dummy r cs cs.length))
    (fun x _ cs u => .ret ((List.range (refK x + 1)).map
      (frame (simulatorTranscript C s least refs (read (List.ofFn cs)) u))))

def CausalRounds (read : List FlockDeploy.Coin → Draw)
    (frame : Log → ℕ → Msg)
    (x : Msg) : Prop :=
  ∀ a, Relation D RowOp.eval commit s.toCircuitStatement a →
    ∀ (r : Tape) (cs : List FlockDeploy.Coin), cs.length = refK x → ∀ j ≤ cs.length,
      proverRound C s least read frame a r (cs.take j) j = proverRound C s least read frame a r cs j

theorem tree_renders (nr : Msg → ℕ → ℕ) (read : List FlockDeploy.Coin → Draw)
    (frame : Log → ℕ → Msg) (refs : List (Draw)) (dummy : Witness)
    (H : Msg → Msg) (x : Msg)
    (causal : CausalRounds C s least read frame x)
    (live : ∀ cs : List FlockDeploy.Coin, cs.length = refK x →
      (repair refs (read cs)).1.stops packing pinned (maskSlot C s) = false) :
    RendersLogs C s least (treeSession C s least nr read frame refs dummy) H x refs := by
  intro ν cs
  refine ⟨read (List.ofFn cs), fun log => (List.range (refK x + 1)).map (frame log),
    live _ List.length_ofFn, ?_, ?_⟩
  · intro a rel
    unfold realLog
    rw [PMF.map_comp]
    apply congrArg (PMF.map · (PMF.uniformOfFintype (Tape)))
    funext r
    change (List.range (refK x + 1)).map (fun j =>
      proverRound C s least read frame a r ((List.ofFn cs).take j) ((List.ofFn cs).take j).length) =
      (List.range (refK x + 1)).map (proverRound C s least read frame a r (List.ofFn cs))
    apply List.map_congr_left
    intro j hj
    have le : j ≤ (List.ofFn cs).length := by
      rw [List.length_ofFn]
      exact Nat.le_of_lt_succ (List.mem_range.mp hj)
    rw [List.length_take, Nat.min_eq_left le]
    exact causal a rel r _ List.length_ofFn j le
  · unfold simulatedLog simulated
    rw [PMF.monad_map_eq_map, PMF.map_comp, PMF.map_comp]
    rfl

/-- Against arbitrary verifier state and adaptive openings. The hash
assumption for the challenge tree enters through the fork term in ZKmalR. -/
theorem tree_malicious (nr : Msg → ℕ → ℕ) (read : List FlockDeploy.Coin → Draw)
    (frame : Log → ℕ → Msg) (refs : List (Draw)) (dummy : Witness)
    {δ : ℝ≥0∞} (hide : LeafHides sizedLeaf 1536 δ)
    (cov : Covered D commit setup (maskSlot C) s) (finite : logError δ ≠ ⊤)
    (H : Msg → Msg) (x : Msg) (causal : CausalRounds C s least read frame x)
    (live : ∀ cs : List FlockDeploy.Coin, cs.length = refK x →
      (repair refs (read cs)).1.stops packing pinned (maskSlot C s) = false)
    (δA : Msg → ℝ) (hPrefix : (treeSession C s least nr read frame refs dummy).PrefixHides H (atStatement s x) δA)
    (t : ℕ) (ht : 0 < t) :
    let G := treeSession C s least nr read frame refs dummy
    ZKmalR H G.k G.prover (atStatement s x) (G.simulatorE t (t * 3 ^ t))
      (fun y => 4 * δA y + 4 * t * (logError δ).toReal + 2 * (1 / 3) ^ t) (fun _ => 4 * t * 3 ^ t) := by
  have binding : (treeSession C s least nr read frame refs dummy).Binding H := by
    unfold treeSession
    apply wrap_binding
  exact (malicious_simulation C s least hide cov finite (treeSession C s least nr read frame refs dummy) H x refs
    (tree_renders C s least nr read frame refs dummy H x causal live) δA hPrefix binding t ht).1

end Constructions.FlockTyped.Deployed
