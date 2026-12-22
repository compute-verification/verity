import security.Proofs.Accounting.Probes
import security.Proofs.Accounting.Space
import security.Proofs.Accounting.Window
import security.Proofs.Accounting.Traffic

namespace Verity.Accounting
open Store

/-- A fresh address has m+1 possible values. Charge only the incoming
    sources produced after the cut for the m additional continuations.
    The reply must be determined by the computed values before the deadline. -/
theorem storage {X L : Type} {c m q : Nat} {Op : Nat → Type}
    (worlds : List ((Fin (m+1) → Fin q) × X)) (unique : worlds.Nodup)
    {C : CircuitDescription Op} {p : Placement C L} (run : Pebbling p) (devices : L → Prop) (ticks : Std.Rco Nat)
    (legal : run.Legal) (eval : ∀ {n}, Op n → Bits n → Bool)
    (x : ((Fin (m+1) → Fin q) × X) → Fin (m+1) → C.Trace)
    (side : ((Fin (m+1) → Fin q) × X) → Bits c)
    (pass : ((Fin (m+1) → Fin q) × X) → Fin (m+1) → Bool) (e : Nat)
    (past : ∀ w, PoUS.high e (pass w) = true → ∀ g, C.computed g = false →
      p.tick g < ticks.lower → ∀ i, x w i g = x w 0 g)
    (fresh : ∀ u v, PoUS.high e (pass u) = true → PoUS.high e (pass v) = true →
      side u = side v → ∀ i g, p.supplied devices ticks g → x u i g = x v i g)
    (reply : Fin (m+1) → ({g // p.block devices ticks g} → Bool) → Fin q)
    (sound : PoUS.Reads Prod.fst
      (fun w i => reply i (C.values (p.block devices ticks) (C.evaluate eval (x w i)))) pass)
    (target : ∀ u v, PoUS.high e (pass u) = true → PoUS.high e (pass v) = true →
      (∀ i, C.values (p.block devices ticks) (C.evaluate eval (x u i)) = C.values (p.block devices ticks) (C.evaluate eval (x v i))) →
      u.1 = v.1 → u.2 = v.2) :
    let k := (run.resident devices ticks.lower).length + run.delivered devices ticks + (run.later devices ticks).length*m + c
    (worlds.flatMap fun w => (List.finRange (m+1)).map (Prod.mk w)).countP
      (fun t => pass t.1 t.2) ≤
      (m+1-(e+1)) * worlds.length + (e+1) * (2^k * ((m+1)*q+1)^e) := by
  have bound := run.probes devices ticks legal eval x (fun w => PoUS.high e (pass w) = true)
    side past fresh
  exact Storage.fresh worlds unique (fun w i => C.values (p.block devices ticks) (C.evaluate eval (x w i)))
    (fun f i => reply i (f i)) pass e sound bound
    (fun u v a b h => target u v a b (congrFun h))

/-- Before the position challenge, the device has a state and receives
    information. Freeze the seed. Its receipt must be a function of the
    computed values in this block. The challenge affects the later
    opening, which can use new information. Pass can also require that
    an independently varied target is recoverable by this same deadline. -/
theorem bandwidth {X L : Type} {c : Nat} {Op : Nat → Type}
    (worlds : List (Data × X)) (unique : worlds.Nodup)
    {C : CircuitDescription Op} (eval : ∀ {n}, Op n → Bits n → Bool)
    {p : Placement C L} (run : Pebbling p) (devices : L → Prop) (ticks : Std.Rco Nat) (legal : run.Legal)
    (x : Data × X → C.Trace) (side : Data × X → Bits c)
    (seed : Bits 8) (pass : Data × X → Bool → Bool)
    (fresh : ∀ u v, both pass u → both pass v → side u = side v →
      ∀ g, p.supplied devices ticks g → x u g = x v g)
    (publish : ({g // p.block devices ticks g} → Bool) → Bits 146)
    (guess : ({g // p.block devices ticks g} → Bool) → Data → X)
    (evidence : ∀ w j, pass w j = true →
      let localBits := C.values (p.block devices ticks) (C.evaluate eval (x w))
      guess localBits w.1 = w.2 ∧ ∃ t v, checkPass (audit w.1)
        t seed (publish localBits) (fun _ => j) v = true) :
    (worlds.flatMap fun w => [false,true].map (Prod.mk w)).countP
      (fun p => pass p.1 p.2) ≤ worlds.length + 2^((run.resident devices ticks.lower).length + run.delivered devices ticks + c + 48) := by
  let localBits := fun w => C.values (p.block devices ticks) (C.evaluate eval (x w))
  have cap := run.window devices ticks legal eval x (both pass) side fresh
  have bound := receipt_bound worlds unique seed localBits (publish ∘ localBits) pass
    (fun w j ok => (evidence w j ok).2) cap
    (fun _ _ _ _ eq => congrArg publish eq)
    (fun u v a b h r => by
      have left : guess (localBits u) u.1 = u.2 := (evidence u false (a false)).1
      have right : guess (localBits v) v.1 = v.2 := (evidence v false (b false)).1
      rw [← left,← right,h,r])
  rw [Nat.pow_add 2 ((run.resident devices ticks.lower).length + run.delivered devices ticks + c)]
  exact Nat.le_trans (fresh_position worlds pass) (Nat.add_le_add_left bound _)

/-- Uniform over all eight-byte stores, one fresh uniform position.
    With twelve available bits, the joint event has probability at most
    17/32. This is an arithmetic specialization of bandwidth. -/
example : 32 * (2^64 + 2^(12+48)) = 17 * (2*2^64) := by decide

/-- Eight arbitrary bytes, all but one address answerable, 48 available
    bits. At most 2049/65536 of uniform stores can have this property. -/
example : 65536 * (2^48 * (8*256+1)^1) = 2049 * 2^64 := by decide

/-- A warm copy suffices for every seed and position. The two functions
    have only their retained copy and public challenges as inputs. The
    model supplies on-time observations. No fresh transfer is necessary. -/
theorem warm_cache :
    ∃ issue : Data → Bits 8 → Bits 146, ∃ reply : Data → Bits 8 → Bool → Bits 32,
      ∀ d s j, checkPass (audit d) onTime s (issue d s)
        (fun _ => j) (reply d s j) = true := by
  refine ⟨fun d s => (receipts d s).get,
    fun d s j => (opening d (plan s (position (fun _ => j)))).get,?_⟩
  intro d s j
  exact honestPass {audit d with seed := s, position := fun _ => j}

/-- In the demonstration, the two read positions are chosen in advance.
    Retaining those two bytes is sufficient for these two checks alone. -/
theorem fixed_reads (d : Data) (j : Fin 2) :
    let a := audit d
    checkRead a onTime j (a.addressChallenge j) (if j == 0 then d 1 else d 6) = true := by
  intro a
  have eq : (if j == 0 then d 1 else d 6) = a.registered (address (a.addressChallenge j)) := by
    have idx : ∀ k : Fin 2, address ((audit data).addressChallenge k) = (if k == 0 then 1 else 6) := by decide
    change _ = d (address ((audit data).addressChallenge j))
    rw [idx]
    split <;> rfl
  rw [eq]
  let word := a.registered (address (a.addressChallenge j))
  change (true && true && (List.finRange 8).all (fun k => word k == word k)) = true
  simp

end Verity.Accounting
