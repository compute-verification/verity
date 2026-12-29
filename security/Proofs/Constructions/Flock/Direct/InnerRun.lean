import Proofs.Constructions.Flock.Direct.Mirror
import Proofs.Constructions.Flock.Prover.Inner
import Proofs.Flock.Claims.Complete.Zk.PadAlgebra
import evidence.Constructions.Flock.Verifier.Inner
import evidence.Constructions.Flock.Prover.Sized

/-!
# The verifier's inner check reads the honest prover's inner proof

`inner_mirror`: on the pads' commitment, wherever the honest prover's inner proof (`Prover.innerOf`) returns, the
verifier's inner check (`Verifier.innerProof`) on the proof it returned, at the same constraints, mirrors its
transcript: the coins are the prover's, `τ` opens its commitment, the batched constraint the prover tested holds of
`Y` (`innerY_batched`), and each opened column lies on `Y`'s codeword (`innerY_column`) and climbs to the pads' root
(`climbs`).
-/

set_option autoImplicit false

namespace FlockArgument.Direct

open Flock Transcript
open Verity.Local (steps)
open Verity.Flock.Argument
open Verity.Flock.Argument.Prover (Channel Talk go innerOf epsilon batching betaAfter tripleOpened withTriple
  batchedForm nonzero combined openColumns innerSent padsCommitted padLeaf columns columns_pow)
open Verity.Flock.Argument.Verifier (innerProof innerShape sacrificeCoin batchCoins tauCoin tauCoinOk tauOk batchOk
  columnCheck columnOk pathDepthOk columnRootOk columnLeaf innerSize innerDepth batched)

variable {C : Type} (ch : Channel C)

/-- A step of the verifier that reads no round and returns. -/
theorem Mirrors.ok {α : Type} {x : V α} {a : α} (hx : x = .ok a) (s : Transcript) :
    Mirrors (liftM x : TM α) s a s := by
  subst hx
  exact Mirrors.pure _ _

/-- A loop of steps that read no round and return. -/
theorem mirror_steps_ok (f : Nat → Unit → V Unit) (s : Transcript) :
    ∀ n, (∀ k < n, f k () = .ok ()) → Mirrors (steps (fun k u => (liftM (f k u) : TM Unit)) n ()) s () s
  | 0, _ => Mirrors.pure _ _
  | n + 1, h => by
    rw [steps_succ]
    exact (mirror_steps_ok f s n fun k hk => h k (by omega)).bind (Mirrors.ok (h n (by omega)) s)

/-- The shape of the pads the inner proof is about. -/
structure PadShape (lay : Zk.PadLayout) (p : FlockComplete.PadsZk) : Prop where
  symbols : (p.h ++ p.padH).size = lay.len + Zk.K_PAD
  rows : (p.mu ++ p.padMu).size = (p.h ++ p.padH).size
  len : p.h.size = lay.len
  mu : p.mu.size = p.h.size
  salt : p.tauSalt.size = Zk.TAU_SALT_BYTES

theorem root_size (p : FlockComplete.PadsZk) (salt : Nat → ByteArray) : (padsCommitted p salt).root.size = 64 := by
  rw [Verity.Flock.Argument.Prover.padsCommitted_tree]
  exact Verity.Flock.Argument.Prover.layerAt_width Verity.Flock.Argument.Prover.sized_hm96 _ _ _ _ (by simp)

theorem tau_size (tau : F128) (salt : ByteArray) : (Zk.tauCommitment tau salt).size = 64 :=
  Verity.Flock.Argument.Prover.sha512_size _

theorem map_bang {α β : Type} [Inhabited α] [Inhabited β] (a : Array α) (f : α → β) {k : Nat} (hk : k < a.size) :
    (a.map f)[k]! = f a[k]! := by
  rw [getElem!_pos _ k (by simpa using hk), getElem!_pos a k hk, Array.getElem_map]

/-- **Each column of the pads' commitment climbs to its root**, through the siblings the prover opens. -/
theorem pads_climb (p : FlockComplete.PadsZk) (salt : Nat → ByteArray) {j : Nat} (hj : j < columns p) :
    climb .hm96Sha512 (padLeaf (padsCommitted p salt).ch (padsCommitted p salt).cm (padsCommitted p salt).salts j) j
      ((Array.range (Nat.log2 (columns p))).map fun k =>
        ((padsCommitted p salt).layers[k]!)[(j >>> k) ^^^ 1]!).toList = (padsCommitted p salt).root := by
  set D := Nat.log2 (columns p)
  have hD : columns p = 2 ^ D := columns_pow p
  set bottom := (Array.range (columns p)).map (padLeaf (padsCommitted p salt).ch (padsCommitted p salt).cm
    (padsCommitted p salt).salts) with hb
  have top := Verity.Flock.Argument.Prover.climbs .hm96Sha512 D bottom (p := j) (by rw [← hD]; exact hj) D 0 (by omega)
  have h0 : j >>> D = 0 := by
    rw [Nat.shiftRight_eq_div_pow, Nat.div_eq_of_lt (by rw [← hD]; exact hj)]
  simp only [Nat.zero_add, Nat.shiftRight_zero, h0] at top
  have hl : (Array.range D).map (fun k => ((padsCommitted p salt).layers[k]!)[(j >>> k) ^^^ 1]!) =
      (Array.range D).map fun k => (Verity.Flock.Argument.Prover.layerAt .hm96Sha512 D bottom k)[(j >>> k) ^^^ 1]! := by
    refine Array.map_congr_left fun k hk => ?_
    have hk : k < D := by simpa using hk
    show ((Verity.Flock.Argument.Prover.layersTo .hm96Sha512 D bottom D)[k]!)[(j >>> k) ^^^ 1]! = _
    rw [Verity.Flock.Argument.Prover.layersTo_get .hm96Sha512 D bottom (by omega)]
  rw [hl, Array.toList_map, Array.toList_range, List.range_eq_range']
  have hleaf : padLeaf (padsCommitted p salt).ch (padsCommitted p salt).cm (padsCommitted p salt).salts j =
      (Verity.Flock.Argument.Prover.layerAt .hm96Sha512 D bottom 0)[j]! := by
    show _ = bottom[j]!
    rw [hb, Verity.Flock.Argument.Prover.tabulated _ hj]
  rw [hleaf, top]
  rfl

theorem bytes_beq (b : ByteArray) : (b == b) = true := by
  show (b.data == b.data) = true
  simp

/-- **The verifier's inner check mirrors the honest prover's inner proof** on the pads' commitment. -/
theorem inner_mirror (lay : Zk.PadLayout) (p : FlockComplete.PadsZk) (hp : PadShape lay p) (salt : Nat → ByteArray)
    (finalC : F128) (cons : Array (String × Zk.Lin)) {s : Talk C} {pr : Zk.InnerProof} {t : Transcript} {c : C}
    (h : go (innerOf ch lay p (padsCommitted p salt) finalC cons) s = .ok ((pr, t), c)) :
    pr.root = (padsCommitted p salt).root ∧ Mirrors (innerProof lay pr finalC cons) s.1 () t := by
  unfold innerOf at h
  obtain ⟨⟨⟨eps, t₁⟩, c₁⟩, h₁, k₁⟩ := go_bind_ok h
  clear h
  unfold epsilon at h₁
  obtain ⟨⟨⟨u₁, t₁₁⟩, c₁₁⟩, e₁, f₁⟩ := go_bind_ok h₁
  obtain ⟨⟨⟨u₂, t₁₂⟩, c₁₂⟩, e₂, f₂⟩ := go_bind_ok f₁
  have m₁ := mirror_label _ e₁
  have m₂ := mirror_absorbF _ e₂
  have m₃ := mirror_sample ch f₂
  obtain ⟨⟨⟨gammas, t₂⟩, c₂⟩, h₂, k₂⟩ := go_bind_ok k₁
  unfold batching at h₂
  obtain ⟨⟨⟨u₃, t₂₁⟩, c₂₁⟩, e₃, f₃⟩ := go_bind_ok h₂
  have m₄ := mirror_absorbSlice _ e₃
  have m₅ := mirror_squeeze ch 2 _ f₃
  have hgs := squeeze_size ch 2 _ f₃
  obtain ⟨⟨⟨l, t₃⟩, c₃⟩, h₃, k₃⟩ := go_bind_ok k₂
  obtain ⟨hl, rfl, rfl⟩ := mirror_liftM h₃
  obtain ⟨⟨⟨beta, t₄⟩, c₄⟩, h₄, k₄⟩ := go_bind_ok k₃
  unfold betaAfter at h₄
  obtain ⟨⟨⟨u₄, t₄₁⟩, c₄₁⟩, e₄, f₄⟩ := go_bind_ok h₄
  have m₆ := mirror_absorbBytes _ e₄
  have m₇ := mirror_sample ch f₄
  obtain ⟨⟨⟨beta', t₅⟩, c₅⟩, h₅, k₅⟩ := go_bind_ok k₄
  obtain ⟨hb, rfl, rfl⟩ := mirror_liftM h₅
  obtain ⟨⟨⟨coins, t₆⟩, c₆⟩, h₆, k₆⟩ := go_bind_ok k₅
  unfold Verity.Flock.Argument.Prover.columnCoins at h₆
  obtain ⟨⟨⟨u₅, t₆₁⟩, c₆₁⟩, e₅, f₅⟩ := go_bind_ok h₆
  have m₈ := mirror_absorbSlice _ e₅
  have m₉ := mirror_squeeze ch 2 _ f₅
  have hcs := squeeze_size ch 2 _ f₅
  obtain ⟨rfl, rfl, -⟩ := go_pure_ok k₆
  dsimp only at hl hb
  -- what the prover's two tests established
  have hbeta : beta' = beta ∧ beta.isZero = false := by
    unfold nonzero at hb
    cases hz : beta.isZero
    · simp only [hz] at hb
      exact ⟨(Except.ok.inj hb).symm, rfl⟩
    · simp [hz] at hb
  obtain ⟨rfl, hbz⟩ := hbeta
  set all := withTriple lay cons eps (tripleOpened lay p eps) with hall
  have hlz : l = Zk.Lin.combo gammas (all.map (·.2)) lay.len ∧
      (l.c + dot l.a p.h).isZero = true := by
    unfold batchedForm at hl
    cases hz : (Zk.Lin.combo gammas (all.map (·.2)) lay.len).c + dot (Zk.Lin.combo gammas (all.map (·.2)) lay.len).a p.h
      |>.isZero
    · simp [hz] at hl
    · simp only [hz, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hl
      obtain rfl := (Except.ok.inj hl).symm
      exact ⟨rfl, hz⟩
  obtain ⟨rfl, hz⟩ := hlz
  -- the pads' commitment
  set ic := padsCommitted p salt with hic
  set n := columns p with hn
  have hpow : n = 2 ^ Nat.log2 n := columns_pow p
  have hN : n = innerSize lay := by
    simp only [hn, columns, innerSize, hp.symbols]
  have hch : ic.ch.size = n := by simp [hic, padsCommitted, hn]
  -- the verifier's run
  dsimp only
  set tau := dot (Zk.Lin.combo gammas (all.map (·.2)) lay.len).a p.mu with htau
  set y := combined p beta' with hy
  set pr := openColumns ic coins (innerSent p (tripleOpened lay p eps) tau y) with hpr
  have hys : y.size = lay.len + Zk.K_PAD := by simp [hy, combined, hp.symbols]
  refine ⟨rfl, ?_⟩
  unfold innerProof sacrificeCoin batchCoins tauCoin Verifier.columnCoins
  simp only [bind_assoc]
  refine Mirrors.lift (a := ()) ?shape ?_
  case shape =>
    simp only [innerShape, Verity.Flock.Argument.Verifier.unlessRefused, hpr, openColumns, innerSent, Array.size_map,
      hcs, hys, hp.salt, hic, root_size, tau_size, beq_self_eq_true, Bool.and_self, ↓reduceIte]
    rfl
  refine m₁.bind (m₂.bind (m₃.bind (m₄.bind (m₅.bind (m₆.bind (m₇.bind ?_))))))
  refine Mirrors.lift (a := ()) (by simp [tauCoinOk, Verity.Flock.Argument.Verifier.unlessRefused, hbz]; rfl) ?_
  refine m₈.bind (m₉.bind ?_)
  refine Mirrors.lift (a := ()) (by
    simp [tauOk, Verity.Flock.Argument.Verifier.unlessRefused, hpr, openColumns, innerSent, bytes_beq]; rfl) ?_
  refine Mirrors.lift (a := ()) ?batch ?_
  case batch =>
    have key := FlockComplete.innerY_batched (Zk.Lin.combo gammas (all.map (·.2)) lay.len) p.h p.mu p.padH p.padMu
      beta' (by rw [FlockSoundness.Discharge.Composed.ZerocheckMasked.size_combo, hp.len]) hp.mu (by exact hz)
    simp only [batchOk, Verity.Flock.Argument.Verifier.unlessRefused]
    split
    · rfl
    · rename_i hne
      exact absurd key hne
  refine mirror_steps_ok (fun k _ => columnCheck lay pr beta' (Verifier.columns lay coins) k) _ _ fun k hk => ?_
  have hk' : k < coins.size := by rw [hcs]; exact hk
  set j := (coins[k]!).lo.toNat % n with hj
  have hjn : j < n := Nat.mod_lt _ (by rw [hpow]; exact Nat.two_pow_pos _)
  have hq : (Verifier.columns lay coins)[k]! = j := by
    rw [Verifier.columns, map_bang _ _ hk', ← hN]
  have hop : pr.opened[k]! = (ic.ch[j]!, ic.cm[j]!) := by
    rw [hpr, openColumns]; dsimp only; rw [map_bang _ _ (by simpa using hk'), map_bang _ _ hk', hch]
  have hsl : pr.salts[k]! = ic.salts[j]! := by
    rw [hpr, openColumns]; dsimp only; rw [map_bang _ _ (by simpa using hk'), map_bang _ _ hk', hch]
  have hpa : pr.paths[k]! = (Array.range (Nat.log2 n)).map fun k' => (ic.layers[k']!)[(j >>> k') ^^^ 1]! := by
    rw [hpr, openColumns]; dsimp only; rw [map_bang _ _ (by simpa using hk'), map_bang _ _ hk', hch]
  have hroot : pr.root = ic.root := by rw [hpr, openColumns]
  have hcol := FlockComplete.innerY_column (p.h ++ p.padH) (p.mu ++ p.padMu) beta' hp.rows n j hjn
  have hleaf : columnLeaf pr k pr.opened[k]! = padLeaf ic.ch ic.cm ic.salts j := by
    rw [hop, columnLeaf, hsl]
    rfl
  have hc := pads_climb p salt (j := j) (by rw [← hn]; exact hjn)
  rw [← hn, ← hic] at hc
  have hcol' : (Zk.codeAt pr.y j == ic.ch[j]! + beta' * ic.cm[j]!) = true := hcol
  unfold columnCheck columnOk pathDepthOk columnRootOk
  rw [hleaf]
  simp only [Verity.Flock.Argument.Verifier.unlessRefused, hq, hop, hpa, hroot, Array.size_map,
    Array.size_range, innerDepth, ← hN, hc, hcol', bytes_beq, beq_self_eq_true, ↓reduceIte]
  rfl

end FlockArgument.Direct
