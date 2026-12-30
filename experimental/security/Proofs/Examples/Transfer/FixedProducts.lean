module

public import security.Proofs.Transfer.FixedInputs
public import security.Proofs.Examples.Transfer.RobustProducts

/-! Apply ordinary, per-input challenge hardness to approximate answers.
    The proof of the transfer only consumes the gate bound. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.EdgeProducts
open Verity Program InputComplexity Classical Parents
open FullHash (raw)

variable {V J : Type} {n maxDegree d e rate num den factor : Nat}
    {xs : List (Bits n)} {rs : List (V → Bool)}
    (port : V → Fin n ⊕ Bool) (left right : J → V)

def close (ids : List J) (e : Nat) (x : Bits n) (r : V → Bool) (y : J → Bool) :=
  ids.countP (fun i => decide (y i ≠ T port left right (x,r) i)) ≤ e

variable (apart : ∀ i, left i ≠ right i)
  (distinct : ∀ i j, (left j = left i ∨ left j = right i) →
    (right j = left i ∨ right j = right i) → j = i)
  (incident : V → List J) (degree : ∀ v, (incident v).length ≤ maxDegree)
  (covers : ∀ j v, left j = v ∨ right j = v → j ∈ incident v)
  (ids : List J) (nd : ids.Nodup)
  (coins : PatternBound rs id (5*(d+1)) factor) (rpos : 1 < rate)
  (tail : den * ((31*rate)^(d+1)*factor) ≤ num * (32*(rate-1))^(d+1))
include apart distinct degree covers nd coins rpos tail

theorem hard_close (x : Bits n) :
    Task.Hard rs (fun y => ∃ g < 2*(ids.length-(5*d*maxDegree+4*rate*e)),
      (fun r => X (x,r)) ⟶[BitOp.eval,fun _ => True,g] y)
      (close port left right ids e x) num den := by
  rintro y ⟨g,lt,C,size,feed,pin,ok⟩
  apply Nat.le_of_not_lt
  intro high
  let report (w : Draw V n) := trace C feed X w ∘ pin
  have large : num * (pairs [x] rs).length < den * hits (pairs [x] rs)
      (fun w => ids.countP (mismatch (T port left right) report w) ≤ e) := by
    have agree (r) : report (x,r) = y r := ok r trivial
    rw [count_rows]
    have funs (r) : mismatch (T port left right) report (x,r) =
        (fun i => decide (y r i ≠ T port left right (x,r) i)) := by
      funext i
      simp [mismatch,agree]
    simpa [hits,close,funs] using high
  obtain ⟨l,F,uniq,cnt,tests⟩ := report_probes (d := d) (e := e) port left right apart
    distinct incident degree covers ids nd coins rpos tail report large
  let pick (i : {i // i ∈ l}) := pin i.val
  obtain ⟨a⟩ := allocate (C := C) (feed := feed) (pin := pick) tests.toTests
    (fun w _ => rfl)
  have lower := (a.count l.attach (attach_nd uniq)).1
  rw [List.length_attach] at lower
  omega

theorem fixed_inputs {C : CircuitDescription BitOp} {s δ a b k u : Nat} {cost : Cost}
    (data : PatternBound xs id (u+1) 1)
    (positive : 0 < a) (ratio : 2*a ≤ b)
    (mass : den * (b^(u+1)*1) ≤ δ * (2*(b-a))^(u+1))
    (feed : C.Gate → Ports V n) (pin : J → C.Gate)
    (report : Draw V n → J → Bool) (wired : ∀ w, trace C feed X w ∘ pin = report w)
    (large : (num+δ) * (pairs xs rs).length < den * hits (pairs xs rs)
      (fun w => ids.countP (mismatch (T port left right) report w) ≤ e))
    (room : C.computedGates.length ≤ 2*(ids.length-(5*d*maxDegree+4*rate*e))+s)
    (price : b*s ≤ a*k)
    (hc : C.computedGates.length ≤ cost.cLoc) (hk : u+k ≤ cost.kLoc)
    (gc : C.computedGates.length ≤ cost.cTot) (gk : u+k ≤ cost.kTot) :
    DistributionalComm (pairs xs rs) Prod.fst xs raw cost (fun _ => True) (trace C feed X) := by
  apply FixedGates.of_check (feed := feed) (coins := id) (check := close port left right ids e)
    (hard_close port left right apart distinct incident degree covers ids nd coins rpos tail)
    data positive ratio mass pin _ large room price hc hk gc gk
  intro w hw
  change close port left right ids e w.1 w.2 (trace C feed X w ∘ pin)
  rw [wired]
  exact hw

end Verity.Transfer.EdgeProducts
