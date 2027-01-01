module

public import Proofs.Core.Game.StatClose
public import Proofs.Constructions.FlockTyped.ZkTable
public import Proofs.Flock.Claims.ZK.Matching
public import Proofs.Flock.Soundness.ZK.AdaptivePrefinal

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Game Common
open FlockSoundness.ZK (Strategy Responder run run_eq_iff prCoin_congr_equiv
  ideal_leaves_swap_fintype real_leaves_swap_fintype)
open scoped ENNReal

variable {D : Type} {leaf : List Word → List Bool → D} {saltBits : ℕ}
  (M : Hm96Leaf leaf saltBits)
  {Ω ι Msg C : Type} [Fintype Ω] [Nonempty Ω] [Fintype ι] [DecidableEq ι]
  [Inhabited Msg] {n : ℕ}

local notation "Seed" => M.B × SaltBits saltBits
local notation "Pad" => M.B × M.C
local notation "Tape" => Ω × (ι → (Seed))

/-- Convert a uniform ideal digest to the additive pad for a particular
content. This is a permutation even if the content reads all fixed answers. -/
def Hm96Leaf.removeDigest (content : Ω → ι → M.B) : Equiv.Perm (Tape) :=
  (Equiv.refl Ω).prodShear fun w => Equiv.piCongrRight fun i =>
    (Equiv.addRight (-content w i)).prodCongr (Equiv.refl _)

def Hm96Leaf.pads (p : Tape) : Ω × (ι → (Pad)) :=
  (p.1, fun i => ((p.2 i).1, M.cs (p.2 i).2))

def Hm96Leaf.salted (p : Ω × (ι → SaltBits saltBits)) : Ω × (ι → (Pad)) :=
  (p.1, fun i => (M.My (p.2 i), M.cs (p.2 i)))

omit [Fintype Ω] [Nonempty Ω] [Fintype ι] [DecidableEq ι] in
/-- The same ideal digest under any choice of content. -/
theorem Hm96Leaf.removeDigest_eq (content : Ω → ι → M.B) (p : Tape) (i : ι) :
    let q := M.pads (M.removeDigest content p)
    M.H (content q.1 i + (q.2 i).1, (q.2 i).2) = M.H ((p.2 i).1, M.cs (p.2 i).2) := by
  change M.H (content p.1 i + ((p.2 i).1 + -content p.1 i), _) = _
  rw [add_comm (content p.1 i), add_assoc, neg_add_cancel, add_zero]
  rfl

/-- Replace the pads before running the interaction. Their hidden payloads
can therefore be chosen during the interaction. The matching need only hold
for each fixed answer list, and may permute all the randomness jointly. -/
theorem Hm96Leaf.adaptive_hides {δ : ℝ≥0∞} (hide : Claims.Hm96Hiding M.My M.cs δ)
    (P Q : Strategy (Ω × (ι → (Pad))) Msg C n) (V : Responder Msg C n)
    (fixed : ∀ a, ∃ f : Equiv.Perm (Tape), ∀ p,
      P.msg (M.pads p) a = Q.msg (M.pads (f p)) a) :
    let view := fun R : Strategy (Ω × (ι → (Pad))) Msg C n =>
      (PMF.uniformOfFintype (Ω × (ι → SaltBits saltBits))).map fun p => run R V (M.salted p)
    StatClose (2 * (Fintype.card ι : ℝ≥0∞) * δ) (view P) (view Q) := by
  obtain ⟨f, eq⟩ := Claims.ZKMal.run_perm (P.comap M.pads) (Q.comap M.pads) V
    (fun a => by
      obtain ⟨g, hg⟩ := fixed a
      exact ⟨g, fun p => (hg p).symm⟩)
  have law (R : Strategy (Ω × (ι → (Pad))) Msg C n) (p : Tape) :
      run (R.comap M.pads) V p = run R V (M.pads p) :=
    (run_eq_iff ..).mpr ((run_eq_iff R V (M.pads p) _).mp rfl)
  apply StatClose.of_prCoin
  intro E
  have mid : prCoin (fun p : Tape => E (run P V (M.pads p))) =
      prCoin (fun p : Tape => E (run Q V (M.pads p))) := by
    rw [← prCoin_congr_equiv f (fun p => E (run Q V (M.pads p)))]
    exact congrArg prCoin (funext fun p => congrArg E
      ((law P p).symm.trans ((eq p).symm.trans (law Q (f p)))))
  let event := fun (R : Strategy (Ω × (ι → (Pad))) Msg C n) w y => E (run R V (w,y))
  have left (R) := ideal_leaves_swap_fintype M.My M.cs hide id (fun (_ : Ω) (_ : ι) => (0 : M.B)) (event R)
  have right (R) := real_leaves_swap_fintype M.My M.cs hide id (fun (_ : Ω) (_ : ι) => (0 : M.B)) (event R)
  simp only [id, zero_add] at left right
  constructor
  · refine (left P).trans ((add_le_add (mid.le.trans (right Q)) le_rfl).trans ?_)
    rw [two_mul, add_mul, add_assoc]
    exact le_rfl
  · refine (left Q).trans ((add_le_add (mid.ge.trans (right P)) le_rfl).trans ?_)
    rw [two_mul, add_mul, add_assoc]
    exact le_rfl

end Constructions.FlockTyped
