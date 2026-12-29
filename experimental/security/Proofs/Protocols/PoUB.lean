module

public import security.Definitions.Protocols.PoUB
public import security.Proofs.Causality
public import verity.circuits.Query

@[expose] public section

namespace Verity.PoUB
open Security
variable {W Side Target : Type} {n b : Nat}
  {A : W → Side} {R : W → Bits n} {Z : W → Target}

theorem Requires.traffic (h : Requires A R Z b) : b ≤ n :=
  h.2 n (fun _ r => r) h.1

/-- Cached or locally computable answers give zero new information. -/
theorem Requires.cached (h : Requires A R Z b) (localOnly : A ⟶[∞,0] Z) : b = 0 :=
  Nat.eq_zero_of_le_zero (h.2 0 (fun _ _ => Fin.elim0)
    (fun _ _ eq => localOnly (congrArg Prod.fst eq)))

/-- The answer itself is a sufficient summary. A short receipt alone
    cannot force a larger information bound, however costly to compute. -/
theorem Requires.width {m : Nat} {z : W → Bits m} (h : Requires A R z b) : b ≤ m := by
  obtain ⟨f,eq⟩ := h.1.factor
  apply h.2 m (fun a r => f (a,r))
  intro u v same
  exact (eq u).trans ((congrArg Prod.snd same).trans (eq v).symm)

/-- With unlimited computation, allowing arbitrary extra bits gives the
    same lower bound as summarizing the actual arrivals. For each reachable
    (A,R), use the extra bits from one run with that observation. -/
theorem Requires.bits (h : Requires A R Z b) {k : Nat} (msg : W → Bits k)
    (recover : (fun w => (A w,msg w)) ⟶[∞,0] Z) : b ≤ k := by
  classical
  let pick (a : Side) (r : Bits n) :=
    if p : ∃ w, (A w,R w) = (a,r) then msg p.choose else fun _ => false
  have representative (w : W) :
      ∃ v, A v = A w ∧ msg v = pick (A w) (R w) ∧ Z v = Z w := by
    have p : ∃ v, (A v,R v) = (A w,R w) := ⟨w,rfl⟩
    exact ⟨p.choose,(Prod.mk.inj p.choose_spec).1,by simp only [pick,dite_eq_left p],
      h.1 p.choose_spec⟩
  apply h.2 k pick
  intro u v same
  obtain ⟨a,ha,ma,za⟩ := representative u
  obtain ⟨d,hd,md,zd⟩ := representative v
  exact za.symm.trans ((recover (u := a) (v := d)
    (by change (A a,msg a) = (A d,msg d); rw [ha,ma,hd,md]; exact same)).trans zd)

/-- An information requirement holds at every gate budget on the same
    family. A bound at just one budget can also reflect decoding work. -/
theorem Requires.at_every_budget {Op : Nat → Type} {I J : Type}
    {eval : ∀ {n}, Op n → Bits n → Bool} {X : W → I → Bool} {Y : W → J → Bool}
    (h : Requires X R Y b) {c k : Nat} (run : X ⟶[eval, (fun _ => True), c, k] Y) :
    b ≤ k := by
  obtain ⟨msg,_,_,_,_,ok⟩ := run
  apply h.bits msg
  intro u v same
  obtain ⟨inputs,extra⟩ := Prod.mk.inj same
  have eq : Complexity.joint X msg u = Complexity.joint X msg v := by
    unfold Complexity.joint
    rw [inputs,extra]
  exact (ok u trivial).symm.trans (by rw [eq]; exact ok v trivial)

end Verity.PoUB
