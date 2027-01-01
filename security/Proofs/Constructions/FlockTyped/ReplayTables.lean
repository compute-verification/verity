module
public import Proofs.Constructions.FlockTyped.TableCompile
public import Proofs.Constructions.FlockTyped.ProveFits

public section
set_option autoImplicit false
namespace Constructions.FlockTyped.IOP
open Common
variable {D E : Type} [Inhabited D] [DecidableEq D] [Zero E] [Add E] [Mul E] [OfNat E 1]
    [Inv E] [Extension E] [DecidableEq E]
    (node : D → D → D) (leaf : Row → List Bool → D) (salt : Nat)
    (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E)
    (packing : Packing E) (ω : Nat → E) (low : E → Nat)
    (S : Constraints)

/-- Compiling a dimensionally valid IOP transcript preserves the exact
decision. Tables and all algebraic messages are arbitrary. This direction
only uses correctness of the Merkle algorithms, for any node and leaf. -/
theorem replay_compile (tape : List Bool) (long : tapeBits salt S ≤ tape.length)
    (m : Transcript E S) (c : SessionCoins E S)
    (left : Fits (schedule S.m) m.initial m.first.opening.folds)
    (right : Fits (schedule S.m) m.initial m.second.opening.folds)
    (fc : c.first.opening.folds.length = (schedule S.m).length-1)
    (sc : c.second.opening.folds.length = (schedule S.m).length-1) :
    Plain.replay lagrange skip pinned packing ω node leaf salt low S
      (compile node leaf salt low tape c m) c = accepts lagrange skip pinned packing ω low S m c := by
  have salts := salted_of_length salt (S := S) ⟨fun _ _ => false,tape⟩ long
  have root : ((schedule S.m).map fun lv => 2^lv.d * salt).sum ≤ tape.length := by
    simpa only [Witness.Salted,Witness.repetition,repetitionTape,Nat.zero_mul,Nat.add_zero,
      List.take_append_drop] using salts 0 (by decide)
  let links := fun i => (link S c.points i).lift (A := E)
  have test (i : Nat) (hi : i < 2) :=
    check_compiled node leaf salt lagrange skip pinned packing ω low S tape
      (repetitionTape salt tape i (schedule S.m)) root (salts i hi) m.initial links
  rw [Plain.replay_checks]
  have leftEq := test 0 (by decide) m.first c.first left fc
  have rightEq := test 1 (by decide) m.second c.second right sc
  dsimp only [links,compile,compileM,accepts,bind,pure,publish] at leftEq rightEq ⊢
  generalize compileRepetitionM (M := Id) salt low (prepareTree node leaf) Merkle.Tree.cap answersAt
    (schedule S.m) _ _ c.first m.first = lhs at leftEq ⊢
  obtain ⟨os,r⟩ := lhs
  exact congrArg₂ Bool.and leftEq rightEq

/-- No hypothesis on the witness or on the values of the challenges. -/
theorem replay_prove (tape : List Bool) (long : tapeBits salt S ≤ tape.length)
    (z : Table S) (c : SessionCoins E S)
    (fc : c.first.opening.folds.length = (schedule S.m).length-1)
    (sc : c.second.opening.folds.length = (schedule S.m).length-1) :
    let m := prove lagrange skip pinned packing ω low S z c
    Plain.replay lagrange skip pinned packing ω node leaf salt low S
      (compile node leaf salt low tape c m) c = accepts lagrange skip pinned packing ω low S m c := by
  have pos : 0 < (schedule S.m).length := by
    simp only [schedule,List.length_map,List.length_range,levelsAt]
    split_ifs <;> omega
  obtain ⟨a,b⟩ := prove_fits packing ω low lagrange skip pinned S z c (schedule S.m) pos fc sc
  exact replay_compile node leaf salt lagrange skip pinned packing ω low S tape long _ c a b fc sc

end Constructions.FlockTyped.IOP
