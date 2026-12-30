import Proofs.Constructions.FlockTyped.ZerocheckLaw
import constructions.FlockTyped.LoopBehaviour

/-! The graph's honest run of each sumcheck ends at the claim of the folded tables, so the completeness laws apply to
the graph. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds Rounds.Execution

variable {I : Inputs} {p v : Party} {n : ℕ}

/-- **The graph of a sumcheck on two tables, run honestly** on the tables a and b at the coins r, from the claim about
them: its last claim is the claim about the folded tables, and its round messages are the honest ones. -/
theorem tableLoop_honest {X E : Type} {half : ℕ → E → (ℕ → E) → ℕ → E}
    {message : (n : ℕ) → (Fin n → X) → (ℕ → E) → (ℕ → E) → E × E} {move : X → E → E × E → E → E}
    {about : (n : ℕ) → (Fin n → X) → (ℕ → E) → (ℕ → E) → E} {good : X → Prop} (moves : Moves half message move about good)
    (x : Fin n → X) (ok : ∀ i, good (x i)) (input : ℕ → Provider I Id) (hv : v ≠ p) (coin : Codec E) (width : ℕ)
    (pair : Codec (E × E)) (claim : Codec E) (request : Fin n → I p ((ℕ → E) × (ℕ → E))) (coins : Fin n → I v Message)
    (a b : ℕ → E) (r : Fin n → E) (w : Dataflow.Batch State n Empty → Option Message)
    (long : ∀ e, (coin.encode e).length = width) (back : ∀ e, coin.decode (coin.encode e) = some e)
    (pairBack : ∀ e, pair.decode (pair.encode e) = some e) (claimBack : ∀ e, claim.decode (claim.encode e) = some e)
    (drawn : ∀ k j, input k (coins j) = some (coin.encode (r j))) (start : w (.inl .question) = some [])
    (held : w (.inl .claim) = some (claim.encode (about n x a b))) :
    let run := (((honest (loopReply (n := n) coin width pair fun _ t rs => replyRounds half message n x rs t.1 t.2) (a, b)).play
      p input (tableLoop half message move x coin width pair claim request coins fun _ m => m) w).run []).1
    run (.inl .claim) =
        some (claim.encode (about 0 (fun i => i.elim0) (foldRounds half n r a) (foldRounds half n r b))) ∧
      ∀ j, run (.inr (j, ())) = some (pair.encode (sentRounds half message n x r a b j)) := by
  have h := loop_honest input hv coin width pair claim request coins (fun _ t rs => replyRounds half message n x rs t.1 t.2)
    (fun i c m r => move (x i) c m r) (a, b) r (sentRounds half message n x r a b) _ w long back pairBack claimBack drawn
    (fun j => replyRounds_before half message n x r a b j) start held
  exact ⟨h.1.trans (congrArg (fun e => some (claim.encode e)) (moves.rounds n x r a b ok)), h.2⟩

variable {F : Type} [Field F] [CharP F 2]

/-- **The lincheck's graph, run honestly**, on the tables c and z at the coins r, from the claim Σ c·z: its last
claim is Σ c'·z' of the folded tables, the claim `lincheckTables` returns and `lincheck_correct` checks, and its round
messages are `lincheckTables`'s. -/
theorem lincheckLoop_honest (input : ℕ → Provider I Id) (hv : v ≠ p) (coin : Codec F) (width : ℕ)
    (pair : Codec (F × F)) (claim : Codec F) (request : Fin n → I p ((ℕ → F) × (ℕ → F))) (coins : Fin n → I v Message)
    (c z : ℕ → F) (r : Fin n → F) (x : Dataflow.Batch State n Empty → Option Message)
    (long : ∀ e, (coin.encode e).length = width) (back : ∀ e, coin.decode (coin.encode e) = some e)
    (pairBack : ∀ e, pair.decode (pair.encode e) = some e) (claimBack : ∀ e, claim.decode (claim.encode e) = some e)
    (drawn : ∀ k j, input k (coins j) = some (coin.encode (r j))) (start : x (.inl .question) = some [])
    (held : x (.inl .claim) = some (claim.encode (sum (64 * 2 ^ n) fun i => c i * z i))) :
    let run := (((honest (loopReply (n := n) coin width pair fun _ t rs => lincheckReply n rs t.1 t.2) (c, z)).play p input
      (lincheckLoop coin width pair claim request coins fun _ m => m) x).run []).1
    run (.inl .claim) = some (claim.encode (lincheckTables r c z).1.1) ∧
      ∀ j, run (.inr (j, ())) = some (pair.encode ((lincheckTables r c z).2.1 j)) := by
  have h := tableLoop_honest lincheck_moves (fun _ => ()) (fun _ => trivial) input hv coin width pair claim request coins c z r x long
    back pairBack claimBack drawn start held
  rw [lincheckTables_eq]
  refine ⟨h.1.trans ?_, h.2⟩
  simp only [dot_eq]
  rfl

/-- **The zerocheck's graph, run honestly**, on the tables a and b at the coins r, from the claim Σ eq(x, j)·a(j)·b(j),
wherever no coordinate of x is 1: its last claim is a·b at the coins, the value `zerocheckTables` returns. -/
theorem zerocheckLoop_honest (x : Fin n → F) (one : ∀ i, x i ≠ 1) (input : ℕ → Provider I Id) (hv : v ≠ p)
    (coin : Codec F) (width : ℕ) (pair : Codec (F × F)) (claim : Codec F) (request : Fin n → I p ((ℕ → F) × (ℕ → F)))
    (coins : Fin n → I v Message) (a b : ℕ → F) (r : Fin n → F) (w : Dataflow.Batch State n Empty → Option Message)
    (long : ∀ e, (coin.encode e).length = width) (back : ∀ e, coin.decode (coin.encode e) = some e)
    (pairBack : ∀ e, pair.decode (pair.encode e) = some e) (claimBack : ∀ e, claim.decode (claim.encode e) = some e)
    (drawn : ∀ k j, input k (coins j) = some (coin.encode (r j))) (start : w (.inl .question) = some [])
    (held : w (.inl .claim) = some (claim.encode (sum (2 ^ n) fun j => eqAt x j * (a j * b j)))) :
    let run := (((honest (loopReply (n := n) coin width pair fun _ t rs => zerocheckReply n x rs t.1 t.2) (a, b)).play p input
      (zerocheckLoop x coin width pair claim request coins fun _ m => m) w).run []).1
    run (.inl .claim) = some (claim.encode (foldLow n r a 0 * foldLow n r b 0)) ∧
      ∀ j, run (.inr (j, ())) = some (pair.encode (zerocheckMessages n x r a b j)) := by
  have h := tableLoop_honest zerocheck_moves x one input hv coin width pair claim request coins a b r w long back pairBack
    claimBack drawn start held
  exact ⟨h.1.trans (congrArg (fun e => some (claim.encode e)) (zerocheckClaim_zero _ _ _)), h.2⟩

end Constructions.FlockTyped
