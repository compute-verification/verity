module

public import Proofs.Constructions.FlockTyped.DeployedOpeningPaths
public import Proofs.Flock.Soundness.Refine.ArithK

/-! The typed opening's rounds against the deployed verifier's (`Flock.challenge`, `Flock.oodIntro`, `Flock.queryLevel`'s
batch), at the deployed field: a number of K is the deployed `F256` of its two words (`wide`), and K's constant is
`F256.xinv`. The deployed verifier keeps a sum s and a round polynomial q = `Poly.ofMsg` m s; the typed check keeps
the claim and its message. They agree when s is the claim and q the polynomial of the message at it (`Tracks`), which
each round, each batch and the queries' last batch keep. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open _root_.Flock (F128 F256 Poly)
open FlockSoundness.Refine (gOf gOf_add gOf_mul gOf_smul gOf_ofF fOf fOf_add fOf_mul fOf_injective)

/-- K = F[u]/(u² + u + x⁻¹), the deployed `F256`. -/
instance extension : Extension F128 := ⟨F256.xinv⟩

/-- A number of K as the deployed `F256`. -/
def wide (w : Wide F128) : F256 := ⟨w.c0, w.c1⟩

/-- A message as the deployed pair. -/
def said (m : Said F128) : F256 × F256 := (wide m.1, wide m.2)

theorem wide_add (a b : Wide F128) : wide (a + b) = wide a + wide b := rfl

theorem wide_smul (a : Wide F128) (s : F128) : wide (a * s) = (wide a).smul s := rfl

theorem wide_mul (a r : Wide F128) : wide (a * r) = wide a * wide r := by
  show (⟨a.c0 * r.c0 + a.c1 * r.c1 * F256.xinv, (a.c0 + a.c1) * (r.c0 + r.c1) + a.c0 * r.c0⟩ : F256) =
    ⟨a.c0 * r.c0 + F256.xinv * (a.c1 * r.c1), (a.c0 + a.c1) * (r.c0 + r.c1) + a.c0 * r.c0⟩
  congr 1
  apply fOf_injective
  simp only [fOf_add, fOf_mul]
  ring

theorem wide_lift (a : Wide F128) : wide (Wide.lift (A := F128) a) = wide a := by
  show (⟨0 + a.c0, 0 + a.c1⟩ : F256) = ⟨a.c0, a.c1⟩
  congr 1 <;> exact zero_add _

theorem gOf_inj {a b : F256} (h : gOf a = gOf b) : a = b := h

theorem wide_zero : wide 0 = 0 := rfl
theorem wide_one : wide 1 = 1 := rfl

/-- **The deployed state tracks the typed claim**: s is the claim and q the polynomial of its message at it. -/
def Tracks (s : Wide F128 × Said F128) (sum : F256) (q : Poly) : Prop :=
  sum = wide s.1 ∧ q = Poly.ofMsg (said s.2) (wide s.1)

/-- **A lane round is the deployed one**: the claim at the coin is the round polynomial at it. -/
theorem lane_deployed (claim : Wide F128) (m : Said F128) (r : Wide F128) :
    wide (lane claim m r) = (Poly.ofMsg (said m) (wide claim)).eval (wide r) := by
  unfold lane update
  simp only [wide_add, wide_mul]
  apply gOf_inj
  simp only [Poly.ofMsg, Poly.eval, said, gOf_add, gOf_mul]
  linear_combination (gOf (wide claim) * (1 + gOf (wide r)) + gOf (wide m.1) * (1 + gOf (wide r)) - gOf (wide m.1)) *
    FlockLevel3.GF256.two_eq_zero

/-- A lane round keeps the tracking: the deployed `challenge` reads the next message after the coin. -/
theorem lane_tracks {s : Wide F128 × Said F128} {sum : F256} {q : Poly} (h : Tracks s sum q) (r : Wide F128)
    (m : Said F128) : Tracks (lane s.1 s.2 r, m) (q.eval (wide r)) (Poly.ofMsg (said m) (q.eval (wide r))) := by
  obtain ⟨-, rfl⟩ := h
  exact ⟨(lane_deployed _ _ _).symm, by rw [← lane_deployed]⟩

/-- **The lane rounds are the deployed challenges**, one coin and the message after it at a time. -/
theorem lanes_tracks : ∀ (ms : List (Said F128)) (rs : List (Wide F128)) (s : Wide F128 × Said F128) (sum : F256)
    (q : Poly), ms.length = rs.length → Tracks s sum q →
    Tracks (lanes s ms rs) ((ms.zip rs).foldl (fun (a : F256 × Poly) (mr : Said F128 × Wide F128) =>
      (a.2.eval (wide mr.2), Poly.ofMsg (said mr.1) (a.2.eval (wide mr.2)))) (sum, q)).1
      ((ms.zip rs).foldl (fun (a : F256 × Poly) (mr : Said F128 × Wide F128) =>
      (a.2.eval (wide mr.2), Poly.ofMsg (said mr.1) (a.2.eval (wide mr.2)))) (sum, q)).2
  | [], [], _, _, _, _, h => h
  | m :: ms, r :: rs, s, _, q, hl, h =>
    lanes_tracks ms rs _ _ _ (by simpa using hl) (lane_tracks h r m)

/-- **A batch is the deployed one**: a value y with its message, at the coin β, is the deployed `addScaled`. -/
theorem join_tracks {s : Wide F128 × Said F128} {sum : F256} {q : Poly} (h : Tracks s sum q) (y : Wide F128)
    (m : Said F128) (β : F128) :
    Tracks (join s y m β) (sum + (wide y).smul β) (q.addScaled (Poly.ofMsg (said m) (wide y)) β) := by
  obtain ⟨rfl, rfl⟩ := h
  refine ⟨rfl, ?_⟩
  simp only [join, Poly.ofMsg, Poly.addScaled, said, Said.add, wide_add, wide_smul, Poly.mk.injEq, true_and]
  refine ⟨?_, trivial⟩
  apply gOf_inj
  simp only [gOf_add, gOf_smul]
  ring

/-- **Level 0's start is the deployed one**: T batched with level 0's out-of-domain value, then the first message. -/
theorem begin_tracks (T value : F128) (first : Said F128) (point : List F128) (β : F128) :
    Tracks (begin T value first point β).claim (F256.ofF T + (F256.ofF value).smul β)
      (Poly.ofMsg (said first) (F256.ofF T + (F256.ofF value).smul β)) :=
  ⟨rfl, rfl⟩

end Constructions.FlockTyped.Deployed
