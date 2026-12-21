import security.Proofs.Examples.Continuity
import security.Proofs.Finite
namespace Verity.Example
open Party

def pairs := (List.finRange 4).flatMap fun i => (List.finRange 4).map (i,·)
#guard pairs.length == 16 && pairs.Nodup

/-- Each pair is one possible sequence of two sampled indices.
    The second early assignment may depend on the first sample. -/
def possible (τ : Bits 19) (σ : Fin 4 → Bits 19) (p : Fin 4 × Fin 4) : Bool :=
  @decide (¬ M τ p.1 ∧ ¬ M (σ p.1) p.2) (by unfold M; infer_instance)

/-- Each position has a period tag. The second period can depend on i,
    and must be fixed before seeing j. -/
def incorrect (τ : Bits 19) (σ : Fin 4 → Bits 19) (p : Fin 4 × Fin 4) (b : Bool × Fin 4) :=
  M (if b.1 then σ p.1 else τ) b.2

variable {r k : Nat} (commit : Commit r k) (child : ProductProof (Obs k) r k) (link : Fin 4)
    (reg : Option (Bits k))
    (a : Fin 4 → Transcript commit child)
    (b : Fin 4 → Fin 4 → Transcript commit child)
    (first : ∀ i, picked commit child (a i) = i) (second : ∀ i j, picked commit child (b i j) = j)
    (τ : Bits 19) (σ : Fin 4 → Bits 19)

/-- Check the two local implications at the actual declarations on this branch. -/
def supported (p : Fin 4 × Fin 4) : Prop :=
  ∀ d e, (system commit child 2).result verifier (reg,()) (a p.1) = some d →
    (system commit child 2).result verifier (some (resultCommitment d.sent link),()) (b p.1 p.2) = some e →
    supports commit child d (a p.1) τ ∧ supports commit child e (b p.1 p.2) (σ p.1)

include first second

theorem eligiblePair (p : Fin 4 × Fin 4)
    (ok : (linked commit child link).verify reg (a p.1,b p.1 p.2) = true)
    (valid : supported commit child link reg a b τ σ p) :
    possible τ σ p = true := by
  obtain ⟨i,j⟩ := p
  obtain ⟨d,e,hd,he,_,together⟩ := continuity commit child link reg (a i) (b i j) ok
  obtain ⟨old,new⟩ := valid d e hd he
  have result := (together τ (σ i) old new).2
  rw [first,second] at result
  unfold possible
  exact @decide_eq_true _ (by unfold M; infer_instance) result

/-- Fix the other coins. Count both samples together even when the second
    declaration depends on the first sample. -/
theorem countPairs :
    hits pairs (fun p =>
      (linked commit child link).verify reg (a p.1,b p.1 p.2) = true ∧
      supported commit child link reg a b τ σ p)
      ≤ pairs.countP (possible τ σ) := by
  rw [← hits.count pairs (event := fun p => possible τ σ p = true) (possible τ σ) (fun _ => Iff.rfl)]
  exact hits.mono pairs fun p h => eligiblePair commit child link reg a b first second τ σ p h.1 h.2


omit first second in
/-- Vary both samples against arbitrary fixed send functions. The second
    period may adapt to i. In each period one reference path suffices to
    check the early bits. Later proof coins and measurements can vary. -/
theorem countPlays
    (send : ∀ p, (system commit child 2).order.Sends (Obs k) p)
    (next : Fin 4 → ∀ p, (system commit child 2).order.Sends (Obs k) p)
    (s : Bool) (s' : Fin 4 → Bool)
    (rest : Fin 4 → Bits (Schedule.challengeBits child.order) × Bits (13*k) × Memory.Clocks)
    (more : Fin 4 → Fin 4 → Bits (Schedule.challengeBits child.order) × Bits (13*k) × Memory.Clocks)
    (proof : ∀ claim h, establishes child.verify (hasWitness (relation commit)) claim h) :
    let a := fun i => sample commit child send s i (rest i)
    let b := fun i j => sample commit child (next i) (s' i) j (more i j)
    let output := (system commit child 2).result verifier
    (∀ i d e, output (reg,()) (a 0) = some d →
      output (some (resultCommitment d.sent link),()) (b i 0) = some e →
      fixed commit d τ ∧ fixed commit e (σ i)) →
    hits pairs (fun p => (linked commit child link).verify reg
      (a p.1,b p.1 p.2) = true) ≤ pairs.countP (possible τ σ) := by
  intro a b output pinned
  refine Nat.le_trans (hits.mono pairs ?_) (countPairs commit child link reg a b
    (fun i => picked_play commit child send s i (rest i))
    (fun i j => picked_play commit child (next i) (s' i) j (more i j)) τ σ)
  rintro ⟨i,j⟩ yes
  refine ⟨yes,?_⟩
  intro d e hd he
  let read := (start (O := Obs k) commit).result verifier
  have firstEq := (before_sample commit child send s 0 i (rest 0) (rest i)).1
  have nextEq := (before_sample commit child (next i) (s' i) 0 j (more i 0) (more i j)).1
  obtain ⟨old,new⟩ := pinned i d e ((congrArg (read reg) firstEq).trans hd)
    ((congrArg (read (some (resultCommitment d.sent link))) nextEq).trans he)
  exact ⟨⟨old,proof _ _⟩,⟨new,proof _ _⟩⟩

end Verity.Example
