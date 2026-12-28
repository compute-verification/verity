import constructions.ForcedReads.Ideal
import security.Proofs.Finite

/-! Memory traffic and stacking, with the codec's permutation idealized.

    The device that answers a pass's reads holds `space` bits when the pass starts and learns about the
    memory only through calls: a load, b bits arriving from wherever the memory is, any function of
    the whole memory; or a forward call on a part. That is a hardware hypothesis, and the only one:
    nothing is said of what the device holds after a read, or of which blocks a load carries. -/
set_option autoImplicit false
namespace Verity.ForcedReads.Ideal
open Verity.Accounting

variable {n q : Nat}

/-- **A pass forces traffic.** The device makes `loads` + `forwards` calls in the pass, in any order.
    If space + b·(loads + forwards) + c'·e + s ≤ B, the pass answers all but e blocks on at most a share
    2^-s of the memories. A count over executions. Hypotheses: the idealized permutation; the device
    (above), a hardware hypothesis. -/
theorem pass_traffic {Load Q k : Nat} (stores : List (Fin n → Fin Q)) (unique : stores.Nodup)
    {space b c' s B : Nat} (seen : (Fin n → Fin Q) → Fin (2^space))
    (load : (Fin n → Fin Q) → Fin Load → Fin (2^b)) (part : Fin Q → Fin k → Fin (2^b))
    (ask : Fin (2^space) → List (Fin (2^b)) → Fin Load ⊕ Fin n × Fin k)
    (out : Fin (2^space) → List (Fin (2^b)) → Fin n → Fin Q) (loads forwards e : Nat)
    (word : n*Q+1 ≤ 2^c') (sum : space + b*(loads+forwards) + c'*e + s ≤ B)
    (whole : 2^B ≤ stores.length) :
    stores.countP (fun E => PoUS.high e fun i => out (seen E)
      (run (ask (seen E)) (Sum.elim (load E) fun x => part (E x.1) x.2) (loads+forwards)) i == E i) * 2^s ≤
      stores.length :=
  pass_share stores unique seen _ ask out (loads+forwards) e word sum whole

/-- **The bits loaded.** Off that share, a pass that answers all but e blocks, with at most F forward
    calls (F parts' work is the work available in the pass), loads at least B − space − b·F − c'·e − s
    bits: all the encodings' bits but those held, those recomputed and the slack. -/
theorem loaded {B space b loads F c' e s : Nat} (short : B < space + b*(loads+F) + c'*e + s) :
    B - space - b*F - c'*e - s ≤ b*loads := by
  rw [Nat.mul_add] at short
  omega

/-- **Stacking shrinks the family.** A family of memories that is determined by m of its n coordinates
    (the others are functions of those, as a block whose data is another block's encoding is) has at
    most q^m members: `whole` then holds only with B less those blocks' bits, and every bound here
    credits only the m free blocks. -/
theorem determined {m : Nat} (stores : List (Fin n → Fin q)) (unique : stores.Nodup)
    (free : Fin m → Fin n)
    (rest : ∀ E E', E ∈ stores → E' ∈ stores → (∀ a, E (free a) = E' (free a)) → E = E') :
    stores.length ≤ q^m := by
  have h : possibilities (· ∈ stores) (fun E : Fin n → Fin q => List.ofFn fun a => E (free a)) (q^m) :=
    ⟨lists q m,Nat.le_of_eq (length_lists q m),fun _ _ => mem_lists _ (by simp)⟩
  have := h.count stores unique fun u v a b eq => rest u v a b fun x => by
    have := congrArg (fun l => l[x.val]?) eq
    simpa using this
  rwa [hits,List.countP_eq_length_filter,List.filter_eq_self.mpr (by simp)] at this

end Verity.ForcedReads.Ideal
