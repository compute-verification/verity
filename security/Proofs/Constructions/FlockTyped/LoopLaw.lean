import Proofs.Constructions.FlockTyped.ZerocheckLaw
import constructions.FlockTyped.Loop

/-! The graph's honest run of each sumcheck ends at the claim of the folded tables, so the completeness laws apply to
the graph. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds Rounds.Execution

variable {F : Type} [Field F] [CharP F 2] {I : Inputs} {p v : Party} {n : ℕ}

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
  have h := loop_honest input hv coin width pair claim request coins (fun _ t rs => lincheckReply n rs t.1 t.2)
    (fun _ c m r => update c m r) (c, z) r (messages n r c z) _ x long back pairBack claimBack drawn
    (fun j => lincheckReply_before n r c z j) start held
  refine ⟨h.1.trans ?_, h.2⟩
  rw [rounds_claim]
  simp only [lincheckTables, dot_eq]

/-- **The zerocheck's graph, run honestly**, on the tables a and b at the coins r, from the claim Σ eq(x, j)·a(j)·b(j),
wherever no coordinate of x is 1: its last claim is a·b at the coins, the value `zerocheckTables` returns. -/
theorem zerocheckLoop_honest (x : Fin n → F) (one : ∀ i, x i ≠ 1) (input : ℕ → Provider I Id) (hv : v ≠ p)
    (coin : Codec F) (width : ℕ) (pair : Codec (F × F)) (claim : Codec F) (request : Fin n → I p ((ℕ → F) × (ℕ → F)))
    (coins : Fin n → I v Message) (a b : ℕ → F) (r : Fin n → F) (w : Dataflow.Batch State n Empty → Option Message)
    (long : ∀ e, (coin.encode e).length = width) (back : ∀ e, coin.decode (coin.encode e) = some e)
    (pairBack : ∀ e, pair.decode (pair.encode e) = some e) (claimBack : ∀ e, claim.decode (claim.encode e) = some e)
    (drawn : ∀ k j, input k (coins j) = some (coin.encode (r j))) (start : w (.inl .question) = some [])
    (held : w (.inl .claim) = some (claim.encode (sum (2 ^ n) fun j => eqTable n x j * (a j * b j)))) :
    let run := (((honest (loopReply (n := n) coin width pair fun _ t rs => zerocheckReply n x rs t.1 t.2) (a, b)).play p input
      (zerocheckLoop x coin width pair claim request coins fun _ m => m) w).run []).1
    run (.inl .claim) = some (claim.encode (fold 1 n r a 0 * fold 1 n r b 0)) ∧
      ∀ j, run (.inr (j, ())) = some (pair.encode (zerocheckMessages n x r a b j)) := by
  have h := loop_honest input hv coin width pair claim request coins (fun _ t rs => zerocheckReply n x rs t.1 t.2)
    (fun i c m r => zerocheckRound (x i) c m r) (a, b) r (zerocheckMessages n x r a b) _ w long back pairBack claimBack
    drawn (fun j => zerocheckReply_before n x r a b j) start held
  refine ⟨h.1.trans ?_, h.2⟩
  exact congrArg (fun e => some (claim.encode e)) (zerocheck_rounds n x r a b one)

end Constructions.FlockTyped
