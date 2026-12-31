module

public import verity.circuits.Evaluation
public import security.Proofs.Correspondence
public import security.Proofs.Protocols.PoUB
public import security.Proofs.Accounting.Probes
public import security.Proofs.Accounting.Space
public import security.Proofs.Accounting.Capacity

@[expose] public section

namespace Verity.Accounting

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

/-- Vary m independent bytes while holding everything else fixed. If
    different byte strings force different observations, the bound on
    the observation must cover at least 8m bits. No population axiom. -/
theorem byte_states {K W : Type} {m N : Nat} {seen : W → K}
    (cap : possibilities (fun _ => True) seen N)
    (vary : (Fin m → Bits 8) → W)
    (distinguish : ∀ u v, seen (vary u) = seen (vary v) → u = v) : 2^(8*m) ≤ N := by
  let unpack := fun (x : Fin (2^(8*m))) (j : Fin m) (b : Fin 8) =>
    (BitVec.ofFin x).getLsbD (8*j.val + b.val)
  have inject (x y) (h : unpack x = unpack y) : x = y := by
    have same : BitVec.ofFin x = BitVec.ofFin y := by
      apply BitVec.eq_of_getLsbD_eq
      intro i hi
      have bit := congrFun (congrFun h ⟨i/8,by omega⟩) ⟨i%8,by omega⟩
      simpa only [unpack,Nat.div_add_mod] using bit
    exact congrArg BitVec.toFin same
  have limit : possibilities (fun _ => True) (fun i => seen (vary (unpack i))) N := by
    obtain ⟨codes,len,mem⟩ := cap
    exact ⟨codes,len,fun _ _ => mem _ trivial⟩
  have enough := limit.count (List.finRange _) (List.nodup_finRange _)
    (fun x y _ _ eq => inject x y (distinguish _ _ eq))
  have keep : (List.finRange (2^(8*m))).filter (fun _ => true) = List.finRange _ :=
    List.filter_eq_self.mpr (fun _ _ => rfl)
  simpa [hits,List.countP_eq_length_filter,keep] using enough

theorem bytes_required {K W : Type} {m k : Nat} {seen : W → K}
    (cap : possibilities (fun _ => True) seen (2^k))
    (vary : (Fin m → Bits 8) → W)
    (distinguish : ∀ u v, seen (vary u) = seen (vary v) → u = v) : 8*m ≤ k :=
  (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp (byte_states cap vary distinguish)

/-- A tuple already matched to sources in this block is a valid target
    for bandwidth accounting on the very same family of runs. -/
theorem matched_target {W I : Type} {Op : Nat → Type} {C : CircuitDescription Op}
    {S : C.Gate → Prop} {τ : W → C.Trace} {z : W → I → Bool}
    (h : Matches (fun _ => True) τ z S (fun _ => True)) :
    (fun w => C.values S (τ w)) ⟶[∞,0] z := by
  intro u v same
  funext i
  obtain ⟨g,inside,eq⟩ := h i trivial
  exact (eq u trivial).symm.trans ((congrFun same ⟨g,inside⟩).trans (eq v trivial))

/-- A function of the declared data determined by the actual block
    requires fresh information beyond the cache and all local inputs.
    The schedule, gate indices and widths are fixed across this family. -/
theorem required_incoming {W Z L : Type} [Nonempty Z] {Op : Nat → Type}
    {C : CircuitDescription Op} {p : Placement C L} {c m : Nat}
    (q : Pebbling p) (devices : L → Prop) (ticks : Std.Rco Nat) (legal : q.Legal)
    (eval : ∀ {k}, Op k → Bits k → Bool) (x : W → C.Trace) (side : W → Bits c)
    (fresh : ∀ u v, side u = side v → ∀ g, p.supplied devices ticks g → x u g = x v g)
    (z : W → Z) (many : ∀ {N}, possibilities (fun _ => True) z N → 2^m ≤ N)
    (produced : (fun w => C.values (p.block devices ticks) (C.evaluate eval (x w))) ⟶[∞,0] z) :
    let τ := fun w => C.evaluate eval (x w)
    let held := q.resident devices ticks.lower
    PoUB.Requires (fun w => (Pebbling.contents held.length held (τ w), side w))
      (fun w => Pebbling.contents (q.delivered devices ticks) (q.received devices ticks) (τ w))
      z (m - (held.length + c)) := by
  intro τ held
  constructor
  · intro u v eq
    apply produced
    let record := fun d => ((Pebbling.contents held.length held (τ d), side d),
      Pebbling.contents (q.delivered devices ticks) (q.received devices ticks) (τ d))
    refine C.determines (p.block devices ticks) eval x (E := fun _ => True)
      (record := record) ?_ u v trivial trivial eq
    intro g cross a b _ _ same
    obtain ⟨pair,moved⟩ := Prod.mk.inj same
    obtain ⟨cached,help⟩ := Prod.mk.inj pair
    rcases q.boundary devices ticks legal g cross with h | h | h
    · exact Pebbling.contents_eq (Nat.le_refl _) cached g h
    · exact Pebbling.contents_eq (Nat.le_refl _) moved g (q.received_of_enters devices ticks h)
    · dsimp only
      rw [C.evaluate_input eval _ g h.2.2.2,C.evaluate_input eval _ g h.2.2.2]
      exact fresh a b help g h
  · intro k f enough
    let state := fun d => Pebbling.contents held.length held (τ d)
    let payload := fun d => Pebbling.contents (q.delivered devices ticks)
      (q.received devices ticks) (τ d)
    let code := fun d => f (state d, side d) (payload d)
    have cap := ((bits (fun _ => True) state).pair (bits _ side)).pair (bits _ code)
    have bound := many (cap.determines (fun _ _ _ _ eq => enough eq))
    rw [← Nat.pow_add, ← Nat.pow_add] at bound
    have := (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp bound
    omega

end Verity.Accounting
