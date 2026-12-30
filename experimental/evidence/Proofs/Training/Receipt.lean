module

public import evidence.Proofs.Training.Transfer
public import evidence.Proofs.Accounting.Sketch

/-! At the earlier deadline, before the opening challenge, the receiver
    need not have computed any particular four-byte opening. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Verity.Learning
open Accounting
variable {d N K : Nat} {E : Trial d → Prop}

private def rest (s : Store.Data) : Fin 4 → Bits 8 :=
  fun i => s (if i = 0 then 2 else if i = 1 then 3 else if i = 2 then 5 else 7)

/-- The earlier receipt determines one byte per position given the other
    three. Two of these six are already known through PoUS. -/
private theorem recover_store {x y : Store.Data} {seed : Bits 8}
    (reads : (x 1,x 6) = (y 1,y 6))
    (receipt : (Store.receipts x seed).get = (Store.receipts y seed).get)
    (extra : rest x = rest y) : x = y := by
  apply Store.sketch_identifies receipt
  intro g j
  match g,j with
  | ⟨0,_⟩,⟨0,_⟩ => exact (Prod.mk.inj reads).1
  | ⟨0,_⟩,⟨1,_⟩ => exact congrFun extra 0
  | ⟨0,_⟩,⟨2,_⟩ => exact congrFun extra 1
  | ⟨1,_⟩,⟨0,_⟩ => exact congrFun extra 2
  | ⟨1,_⟩,⟨1,_⟩ => exact (Prod.mk.inj reads).2
  | ⟨1,_⟩,⟨2,_⟩ => exact congrFun extra 3

/-- The two positions must be possible continuations of the same
    history before the opening challenge. A single successful opening does not supply both.
    Only use this for a model determined by the earlier observation. -/
theorem receipt_record {T H : Type} {f : Trial d → Bits d → Bool}
    (traffic : Trial d → T) (other : Trial d → H)
    (network : possibilities E traffic N) (localInputs : possibilities E other K)
    (seed : Bits 8) (passReceipts : Trial d → Bits 146)
    (t : Trial d → Bool → Store.Clocks) (v : Trial d → Bool → Bits 32)
    (reads : ∀ u v, E u → E v → traffic u = traffic v → other u = other v →
      (u.1 1,u.1 6) = (v.1 1,v.1 6))
    (same : ∀ u v, E u → E v → traffic u = traffic v → other u = other v → passReceipts u = passReceipts v)
    (both : ∀ w, E w → ∀ b, Store.checkPass (Store.audit w.1)
      (t w b) seed (passReceipts w) (fun _ => b) (v w b) = true)
    (model : ∀ u v, E u → E v → traffic u = traffic v → other u = other v →
      u.1 = v.1 → f u = f v) : commonRecord E f (N*K) (2^32) := by
  have correct (w : Trial d) (hw : E w) : passReceipts w = (Store.receipts w.1 seed).get :=
    Store.receipts_fixed (Store.audit w.1) seed (passReceipts w) (t w) (v w) (both w hw)
  have extra : possibilities E (fun w => rest w.1) (2^32) :=
    patterns E _ (2^8) (fun _ => bits E _)
  refine from_communication traffic other (fun s => (s 1,s 6))
    (fun s => (Store.receipts s seed).get) _ network localInputs reads ?_ extra
    (fun _ _ _ _ => recover_store (seed := seed)) model
  intro u v hu hv e z
  exact (correct u hu).symm.trans ((same u v hu hv e z).trans (correct v hv))

end Verity.Learning
