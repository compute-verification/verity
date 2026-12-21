import security.Proofs.Examples.SaltedPeriod

namespace Verity.Example
open Party Protocol

variable {k r : Nat} (commit : Commit r k)

/-- The output, the left input and the late mask open to their
    respective messages. The multiplication is the sampled one. -/
def selected (d : Declaration k) (a : Bits 1) (m : Bits (2*k)) (b : Bits 1)
    (v : Fin 6 → Opening r) : Prop :=
  ∃ s, derive d a m b = some s ∧ relation commit s v = true

theorem sampled {O : Inputs} (child : ProductProof O r k) (d : Declaration k)
    (t : (audit commit child).order.Seen verifier)
    (ok : (audit commit child).verify d t = true) :
    let q := SPOT.messages t
    establishes child.verify (hasWitness (relation commit)) (derive d q.group q.commitment q.member) q.proof →
      ∃ v, selected commit d q.group q.commitment q.member v := by
  intro q sound
  obtain ⟨s,hs,v,hv⟩ := Parties.proved project child sound ok
  exact ⟨v,s,hs,hv⟩

/-- Read the three parts of a declaration at their original sources. -/
theorem declaration (child : ProductProof (Obs k) r k) {n : Nat} {products : List (List Nat)}
    {reg : Option (Bits k)} {d : Declaration k}
    {t : (system commit child n products).order.Seen verifier}
    (read : (system commit child n products).result verifier (reg,()) t = some d) :
    let h := (Period.messages t).declaration
    reg = some d.left ∧ d.salt = h.1 0 ∧ d.sent = h.2 := by
  cases reg with
  | none => contradiction
  | some z => cases Option.some.inj read; exact ⟨rfl,rfl,rfl⟩

/-- The device and traffic facts follow directly from the verdict. Using
    the sampled multiplication requires the child's local implication. -/
theorem outcome (child : ProductProof (Obs k) r k) (n : Nat) (products : List (List Nat))
    (reg : Option (Bits k))
    (t : (system commit child n products).order.Seen verifier)
    (ok : (system commit child n products).verify (reg,()) t = true) :
    let seen := Period.messages t
    let q := SPOT.messages seen.audit
    ∃ d, (system commit child n products).result verifier (reg,()) t = some d ∧
      reg = some d.left ∧ validProducts products d = true ∧
      (establishes child.verify (hasWitness (relation commit)) (derive d q.group q.commitment q.member) q.proof → ∃ z, selected commit d q.group q.commitment q.member z) ∧
      (Memory.storage (Net := Bits (13*k)) n).verify () seen.storage = true ∧
      (Memory.bandwidth (Net := Bits (13*k))).verify () seen.bandwidth = true ∧
      Traffic.check slots k d.sent seen.network = true := by
  obtain ⟨_,d,dec,work,pass,store,band,report⟩ :=
    (Period.checked (start commit) (validProducts products)
      (audit commit child) (Memory.storage n) Memory.bandwidth (network k) reg () t).mp ok
  let seen := Period.messages t
  change Traffic.check slots k d.sent seen.network = true at report
  exact ⟨d,dec,(declaration commit child dec).1,work,sampled commit child d seen.audit pass,store,band,report⟩

end Verity.Example
