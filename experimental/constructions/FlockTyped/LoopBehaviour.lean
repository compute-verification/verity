import constructions.FlockTyped.Loop

/-! The sumcheck graph's behaviour, from the loop's run: no reply depends on a coin still to come (`sumcheck_fixed`), a
malformed reply ends it without a claim (`loop_refused`), and the prover that follows the graph passes it
(`loop_honest`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds Rounds.Execution
variable {I : Inputs} {p v : Party} {T E A : Type} {n : Nat}

/-- **Timing.** For any prover σ, round i's reply is σ on what was delivered to it through its (i+1)-th turn (Core's
`Strategy.answers_reply`), and those deliveries, with every reply of rounds up to i, are the same in any two runs whose
inputs answer the coins of the rounds before i alike: no coin of round i or later reaches them. -/
theorem sumcheck_fixed (σ : Strategy) (input input' : Nat → Provider I Id) (hv : v ≠ p) (width : Nat)
    (request : Fin n → I p T) (coins : Fin n → I v Message) (reply : Fin n → T → Message → Option Message)
    (check : Fin n → Message → Message → Message → Option Message) (x : Dataflow.Batch State n Empty → Option Message)
    (i : Nat) (agree : ∀ k (j : Fin n), j.val < i → input k (coins j) = input' k (coins j)) :
    let g := sumcheck request coins width reply check
    (∀ j : Fin n, j.val ≤ i →
      ((σ.play p input g x).run []).1 (.inr (j, ())) = ((σ.play p input' g x).run []).1 (.inr (j, ()))) ∧
    (delivered p ((σ.play p input g x).run []).2).take (i + 1) =
      (delivered p ((σ.play p input' g x).run []).2).take (i + 1) ∧
    (σ.answers p input g x).reply i = (σ.answers p input' g x).reply i := by
  intro g
  have same := fixed_loop (σ := σ) (input := input) (input' := input') (width := width) hv n coins check
    (x (.inl .question)) (x (.inl .claim)) [] i agree
  simp only [delivered, List.filterMap_nil, List.length_nil, Nat.zero_add] at same
  have deliv : (delivered p ((σ.play p input g x).run []).2).take (i + 1) =
      (delivered p ((σ.play p input' g x).run []).2).take (i + 1) := by
    simp only [g, play_sumcheck σ _ hv]
    exact same.2
  refine ⟨fun j hj => ?_, deliv, ?_⟩
  · simp only [g, play_sumcheck σ _ hv]
    exact same.1 j hj
  · rw [Strategy.answers_reply, Strategy.answers_reply, deliv]

/-- **A malformed or missing reply ends the loop without a claim**, for any prover: if round j's reply is missing, or
is a message that does not decode as a pair, the run yields no claim. -/
theorem loop_refused (σ : Strategy) (input : Nat → Provider I Id) (hv : v ≠ p) (coin : Codec E) (width : Nat)
    (pair : Codec (E × E)) (claim : Codec A) (request : Fin n → I p T) (coins : Fin n → I v Message)
    (answer : Fin n → T → List E → Option (E × E)) (next : Fin n → A → E × E → E → A)
    (x : Dataflow.Batch State n Empty → Option Message) (j : Fin n)
    (bad : ∀ m, ((σ.play p input (loop coin width pair claim request coins answer next) x).run []).1 (.inr (j, ())) =
      some m → pair.decode m = none) :
    ((σ.play p input (loop coin width pair claim request coins answer next) x).run []).1 (.inl .claim) = none := by
  simp only [loop, play_sumcheck σ input hv] at bad ⊢
  apply Classical.byContradiction
  intro ok
  obtain ⟨m, c', r, at_, some⟩ := replies_of_claim (σ := σ) (input := input) _ _ _ _ _ _ ok j
  have no := bad m at_
  simp [loopCheck, no] at some

/-- The prover that follows the graph: its reply in round k is the graph's reply function on its private input t. -/
def honest (reply : Fin n → T → Message → Option Message) (t : T) : Strategy :=
  Strategy.turns fun k xs => if h : k < n ∧ xs.length = 1 then reply ⟨k, h.1⟩ t (xs[0]'(by omega)) else none

theorem decodeAll_flatMap {X : Type} (c : Codec X) (width : Nat) (long : ∀ x, (c.encode x).length = width)
    (back : ∀ x, c.decode (c.encode x) = some x) :
    ∀ l : List X, decodeAll c.decode width l.length (l.flatMap c.encode) = some l
  | [] => rfl
  | x :: l => by
    simp only [List.length_cons, List.flatMap_cons, decodeAll, List.take_left' (long x), List.drop_left' (long x), back,
      decodeAll_flatMap c width long back l]
    rfl

theorem length_flatMap {X : Type} (c : Codec X) (width : Nat) (long : ∀ x, (c.encode x).length = width) :
    ∀ l : List X, (l.flatMap c.encode).length = l.length * width
  | [] => by simp
  | x :: l => by simp [length_flatMap c width long l, long, Nat.succ_mul, Nat.add_comm]

theorem length_before (r : Fin n → E) {i : Nat} (le : i ≤ n) : (before r i).length = i := by
  simp [before, le]

theorem before_succ (r : Fin n → E) (j : Fin n) : before r (j + 1) = before r j ++ [r j] := by
  simp [before, List.take_add_one]

/-- **The honest run of the loop.** When the prover follows the graph on its private input t, whose answer in each
round is m, the verifier's inputs give the coins r, and the codecs read back what they write, the run returns each
round's message and the claim moved by `next` over the messages and coins. -/
theorem loop_honest (input : Nat → Provider I Id) (hv : v ≠ p) (coin : Codec E) (width : Nat) (pair : Codec (E × E))
    (claim : Codec A) (request : Fin n → I p T) (coins : Fin n → I v Message)
    (answer : Fin n → T → List E → Option (E × E)) (next : Fin n → A → E × E → E → A) (t : T) (r : Fin n → E)
    (m : Fin n → E × E) (a : A) (x : Dataflow.Batch State n Empty → Option Message)
    (long : ∀ e, (coin.encode e).length = width) (back : ∀ e, coin.decode (coin.encode e) = some e)
    (pairBack : ∀ e, pair.decode (pair.encode e) = some e) (claimBack : ∀ e, claim.decode (claim.encode e) = some e)
    (drawn : ∀ k j, input k (coins j) = some (coin.encode (r j))) (answers : ∀ j, answer j t (before r j) = some (m j))
    (start : x (.inl .question) = some []) (held : x (.inl .claim) = some (claim.encode a)) :
    let run := (((honest (loopReply coin width pair answer) t).play p input
      (loop coin width pair claim request coins answer next) x).run []).1
    run (.inl .claim) = some (claim.encode (Fin.foldl n (fun c j => next j c (m j) (r j)) a)) ∧
      ∀ j, run (.inr (j, ())) = some (pair.encode (m j)) := by
  let Q : Fin (n + 1) → Message := fun j => (before r j).flatMap coin.encode
  have q0 : Q 0 = [] := by simp [Q, before]
  have qs : ∀ j : Fin n, Q j.succ = Q j.castSucc ++ coin.encode (r j) := fun j => by
    simp only [Q, Fin.val_succ, Fin.val_castSucc, before_succ, List.flatMap_append, List.flatMap_cons,
      List.flatMap_nil, List.append_nil]
  have honest_at : ∀ (j : Fin n) (d : List (List Message)), d.length = (delivered p []).length + j →
      honest (loopReply coin width pair answer) t (d ++ [[Q j.castSucc]]) = some (pair.encode (m j)) := by
    intro j d hd
    simp only [delivered, List.filterMap_nil, List.length_nil, Nat.zero_add] at hd
    have len : (before r j).length = j := length_before r (Nat.le_of_lt j.isLt)
    simp only [honest, Strategy.turns, List.getLast?_append, List.getLast?_singleton, Option.some_or,
      Option.bind_some, List.length_append, Nat.add_sub_cancel, hd, j.isLt,
      true_and, ↓reduceDIte, List.length_cons, List.length_nil, loopReply]
    have dec : decodeAll coin.decode width j (Q j.castSucc) = some (before r j) := by
      simpa [Q, len] using decodeAll_flatMap coin width long back (before r j)
    simp [dec, answers j]
  have checked : ∀ (j : Fin n) (c : A), loopCheck coin width pair claim next j (claim.encode c) (pair.encode (m j))
      (Q j.succ) = some (claim.encode (next j c (m j) (r j))) := by
    intro j c
    have len : (Q j.castSucc).length = j * width := by
      simp only [Q, Fin.val_castSucc, length_flatMap coin width long, length_before r (Nat.le_of_lt j.isLt)]
    simp only [loopCheck, claimBack, pairBack, qs j, ← len, List.drop_left, back]
    rfl
  have run := loopRun_honest (σ := honest (loopReply coin width pair answer) t) (input := input) (width := width) hv n
    coins (loopCheck coin width pair claim next) Q (fun j => pair.encode (m j)) (fun j => coin.encode (r j))
    claim.encode (fun j c => next j c (m j) (r j)) a [] honest_at drawn (fun j => long (r j)) qs checked
  rw [q0] at run
  intro run'
  simp only [run', loop, play_sumcheck _ input hv, start, held]
  simp only [run]
  exact ⟨rfl, fun j => rfl⟩

end Constructions.FlockTyped

