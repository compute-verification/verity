module

public import Proofs.Flock.Claims.ZK.Matching
public import Proofs.Constructions.FlockTyped.ChallengeTree

/-! A session with the deployed challenge check. The prover receives
only the verified blocks. The simulator can read the full challenge vector. -/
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

/-- Run exactly the public schedule through this round, using only the
challenges already opened. An interrupted exchange produces a shorter log. -/
noncomputable def proverRound (unpack : List FlockDeploy.Coin → List Message)
    (cut : ℕ → ℕ) (frame : Log → ℕ → Msg) (a : Witness) (r : Tape)
    (cs : List FlockDeploy.Coin) (j : ℕ) : Msg :=
  let peer := maskedPeer numberCodec 128 digestCodec 512 D commit setup (encode C · least)
    (maskSlot C) lagrange skip pinned packing omega _root_.Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau
    1536 innerPoint low s a r
  let ts := (maskedSessionTurns shape 128).take (cut j)
  frame (Endpoint.connect prover verifier peer (Phase.request ts (unpack cs))).1 j

/-- Apply the same public cutoff to a simulated log. -/
def frameThrough (cut : ℕ → ℕ) (frame : Log → ℕ → Msg) (log : Log) (j : ℕ) :=
  frame (log.take (cut j)) j

noncomputable def simulatorTranscript (refs : List (Draw)) (c : Draw) (u : Randomness) : Log :=
  renderTranscript numberCodec 128 digestCodec 512 pinned packing (maskSlot C s) c.1
    (simulate lagrange skip pinned packing omega _root_.Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau
      1536 innerPoint low D commit setup (maskSlot C) s (simWindow 1536 u) (repair refs c).1)

/-- A reference prover, with only the challenge check making logged oracle calls.
The fixed hash computations inside the typed session are pure functions here. -/
noncomputable def treeSession (nr : Msg → ℕ → ℕ) (read : List FlockDeploy.Coin → Draw)
    (unpack : List FlockDeploy.Coin → List Message) (cut : ℕ → ℕ) (frame : Log → ℕ → Msg)
    (refs : List (Draw)) (dummy : Witness) : Proto (Witness) :=
  wrap (R := Tape) (U := Randomness) nr
    (fun _ a _ r cs => .ret (proverRound C s least unpack cut frame a r cs cs.length))
    (fun _ _ r cs => .ret (proverRound C s least unpack cut frame dummy r cs cs.length))
    (fun x _ cs u => .ret ((List.range (refK x + 1)).map
      (frameThrough cut frame (simulatorTranscript C s least refs (read (List.ofFn cs)) u))))

/-- The verified blocks received by round j decode to exactly the draws
in the first cut j turns of the completed exchange. -/
def ReadsThrough (read : List FlockDeploy.Coin → Draw)
    (unpack : List FlockDeploy.Coin → List Message) (cut : ℕ → ℕ) (x : Msg) : Prop :=
  ∀ (cs : List FlockDeploy.Coin), cs.length = refK x → ∀ j ≤ cs.length,
    unpack (cs.take j) =
      (maskedSessionDraws numberCodec 128 (read cs).1).take (drawsIn (maskedSessionTurns shape 128) (cut j))

noncomputable def sessionLog : Witness → Draw → Tape → Log := maskedLog numberCodec 128 digestCodec 512 D commit setup (encode C · least)
  (maskSlot C) lagrange skip pinned packing omega _root_.Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau
  1536 innerPoint low s
local notation "logOf" => sessionLog C s least


/-- This equality also holds for the dummy opening, which need not
satisfy the relation. -/
theorem proverRound_eq (read : List FlockDeploy.Coin → Draw)
    (unpack : List FlockDeploy.Coin → List Message) (cut : ℕ → ℕ) (frame : Log → ℕ → Msg)
    (x : Msg) (reads : ReadsThrough C s least read unpack cut x)
    (a : Witness) (r : Tape) (cs : List FlockDeploy.Coin) (len : cs.length = refK x)
    (j : ℕ) (hj : j ≤ cs.length) :
    proverRound C s least unpack cut frame a r (cs.take j) (cs.take j).length =
      frameThrough cut frame (logOf a (read cs) r) j := by
  rw [List.length_take, Nat.min_eq_left hj]
  unfold proverRound frameThrough sessionLog maskedLog
  simp only [Phase.connect_take]
  rw [reads cs len j hj]
  rfl

/-- A fixed-sequence test on the typed session. The exceptional set is
independent of all challenges. A single injection matches the log through
the last turn before the final opening, including any earlier refusal. -/
def MatchesEarlyLog (read : List FlockDeploy.Coin → Draw) (cut : ℕ → ℕ)
    (x : Msg) (dummy : Witness) (ε : ℝ) : Prop :=
  ∀ a, Relation D RowOp.eval commit s.toCircuitStatement a →
    ∃ good : Set (Tape), Claims.Pr (fun r => r ∉ good) ≤ ε ∧
      ∀ cs : List FlockDeploy.Coin, cs.length = refK x →
        ∃ f : Tape → Tape, Set.InjOn f good ∧ ∀ r ∈ good,
          (logOf dummy (read cs) (f r)).take (cut (refK x - 1)) =
          (logOf a (read cs) r).take (cut (refK x - 1))

private theorem paired_round (read : List FlockDeploy.Coin → Draw)
    (unpack : List FlockDeploy.Coin → List Message) (cut : ℕ → ℕ) (frame : Log → ℕ → Msg)
    (x : Msg) (reads : ReadsThrough C s least read unpack cut x) (mono : Monotone cut)
    (a b : Witness) (r t : Tape) (cs : List FlockDeploy.Coin) (len : cs.length = refK x)
    (same : (logOf a (read cs) r).take (cut (refK x - 1)) =
      (logOf b (read cs) t).take (cut (refK x - 1))) (j : ℕ) (hj : j < refK x) :
    proverRound C s least unpack cut frame a r (cs.take j) (cs.take j).length =
    proverRound C s least unpack cut frame b t (cs.take j) (cs.take j).length := by
  have le : j ≤ cs.length := by omega
  rw [proverRound_eq C s least read unpack cut frame x reads a r cs len j le,
    proverRound_eq C s least read unpack cut frame x reads b t cs len j le]
  exact congrArg (fun log => frame log j) (take_prefix (mono (show j ≤ refK x - 1 by omega)) same)

theorem tree_prefix (nr : Msg → ℕ → ℕ) (read : List FlockDeploy.Coin → Draw)
    (unpack : List FlockDeploy.Coin → List Message) (cut : ℕ → ℕ) (frame : Log → ℕ → Msg)
    (refs : List (Draw)) (dummy : Witness) (H : Msg → Msg) (x : Msg)
    (reads : ReadsThrough C s least read unpack cut x) (mono : Monotone cut)
    (ε : ℝ) (pairs : MatchesEarlyLog C s least read cut x dummy ε) :
    (treeSession C s least nr read unpack cut frame refs dummy).PrefixHides H
      (atStatement s x) (fun _ => ε) := by
  apply Proto.prefixHides_of_matching
  rintro y a ⟨rfl, rel⟩ ν
  obtain ⟨good, small, matchAt⟩ := pairs a rel
  refine ⟨good, small, ?_⟩
  intro cs len
  obtain ⟨f, inj, same⟩ := matchAt cs len
  refine ⟨f, inj, ?_⟩
  exact fun r hr => paired_round C s least read unpack cut frame y reads mono dummy a (f r) r
    cs len (same r hr)

theorem tree_renders (nr : Msg → ℕ → ℕ) (read : List FlockDeploy.Coin → Draw)
    (unpack : List FlockDeploy.Coin → List Message) (cut : ℕ → ℕ) (frame : Log → ℕ → Msg)
    (refs : List (Draw)) (dummy : Witness)
    (H : Msg → Msg) (x : Msg)
    (reads : ReadsThrough C s least read unpack cut x)
    (live : ∀ cs : List FlockDeploy.Coin, cs.length = refK x →
      (repair refs (read cs)).1.stops packing pinned (maskSlot C s) = false) :
    RendersLogs C s least (treeSession C s least nr read unpack cut frame refs dummy) H x refs := by
  intro ν cs
  refine ⟨read (List.ofFn cs), fun log => (List.range (refK x + 1)).map (frameThrough cut frame log),
    live _ List.length_ofFn, ?_, ?_⟩
  · intro a _
    unfold realLog
    rw [PMF.map_comp]
    apply congrArg (PMF.map · (PMF.uniformOfFintype (Tape)))
    funext r
    let log := logOf a (read (List.ofFn cs)) r
    change (List.range (refK x + 1)).map (fun j =>
      proverRound C s least unpack cut frame a r ((List.ofFn cs).take j) ((List.ofFn cs).take j).length) =
      (List.range (refK x + 1)).map (frameThrough cut frame log)
    apply List.map_congr_left
    intro j hj
    have le : j ≤ (List.ofFn cs).length := by
      rw [List.length_ofFn]
      exact Nat.le_of_lt_succ (List.mem_range.mp hj)
    exact proverRound_eq C s least read unpack cut frame x reads a r _ List.length_ofFn j le
  · unfold simulatedLog simulated
    rw [PMF.monad_map_eq_map, PMF.map_comp, PMF.map_comp]
    rfl

/-- Against arbitrary verifier state and adaptive openings. The hash
assumption for the challenge tree enters through the fork term in ZKmalR. -/
theorem tree_malicious (nr : Msg → ℕ → ℕ) (read : List FlockDeploy.Coin → Draw)
    (unpack : List FlockDeploy.Coin → List Message) (cut : ℕ → ℕ) (frame : Log → ℕ → Msg)
    (refs : List (Draw)) (dummy : Witness)
    {δ : ℝ≥0∞} (hide : LeafHides sizedLeaf 1536 δ)
    (cov : Covered D commit setup (maskSlot C) s) (finite : logError δ ≠ ⊤)
    (H : Msg → Msg) (x : Msg) (reads : ReadsThrough C s least read unpack cut x)
    (live : ∀ cs : List FlockDeploy.Coin, cs.length = refK x →
      (repair refs (read cs)).1.stops packing pinned (maskSlot C s) = false)
    (δA : Msg → ℝ)
    (hPrefix : (treeSession C s least nr read unpack cut frame refs dummy).PrefixHides H (atStatement s x) δA)
    (t : ℕ) (ht : 0 < t) :
    let G := treeSession C s least nr read unpack cut frame refs dummy
    ZKmalR H G.k G.prover (atStatement s x) (G.simulatorE t (t * 3 ^ t))
      (fun y => 4 * δA y + 4 * t * (logError δ).toReal + 2 * (1 / 3) ^ t) (fun _ => 4 * t * 3 ^ t) := by
  have binding : (treeSession C s least nr read unpack cut frame refs dummy).Binding H := by
    unfold treeSession
    apply wrap_binding
  exact (malicious_simulation C s least hide cov finite
    (treeSession C s least nr read unpack cut frame refs dummy) H x refs
    (tree_renders C s least nr read unpack cut frame refs dummy H x reads live) δA hPrefix binding t ht).1

end Constructions.FlockTyped.Deployed
