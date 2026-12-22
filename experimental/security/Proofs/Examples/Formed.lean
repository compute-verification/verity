import security.Proofs.Accounting.Compute.Source
import security.Proofs.Period
import evidence.Examples.Agreement

/-! PoUW in the four-party matrix period, for an arbitrary prover program.
    The declared values are the decoded commitments and formed products.
    The check on the sampled tile, SPOT's sampled step and the located
    outputs of C_P all read this one assignment. -/
set_option autoImplicit false
namespace Rounds.Examples.Matrix
open Verity Verity.Matrix Verity.Properties Verity.Program

/-- Operands and results come from the first message. The formed
    products come from the reply to the salt. -/
def declared (d : Commitments) (formed : Bits (4*16)) : Matrix.Trace := fun g =>
  if h : g.val < 8 then value (inputRoot d ⟨g.val,h⟩)
  else if h' : g.val < 12 then value (word formed ⟨g.val-8,by omega⟩)
  else value (outputRoot d ⟨g.val-12,by omega⟩)

variable (d : Commitments) (formed : Bits (4*16))

theorem declared_source (t i : Fin 4) :
    declared d formed (Matrix.source t i) = byte (operands d (Pearl.inputs t i)) := by
  simp only [declared,Matrix.source,Fin.val_castAdd,(Pearl.inputs t i).isLt,↓reduceDIte]
  rfl

theorem declared_raw (t : Fin 4) : declared d formed (Matrix.raw t) = value (word formed t) := by
  have lt : ¬(Matrix.raw t).val < 8 := by simp [Matrix.raw]
  have inside : (Matrix.raw t).val < 12 := by simp [Matrix.raw]; omega
  simp only [declared,lt,inside,↓reduceDIte]
  congr 2
  exact Fin.ext (by simp [Matrix.raw])

theorem declared_result (t : Fin 4) : declared d formed (Verity.Matrix.result t) = value (outputRoot d t) := by
  have lt : ¬(Verity.Matrix.result t).val < 8 := by simp [Verity.Matrix.result]; omega
  have outside : ¬(Verity.Matrix.result t).val < 12 := by simp [Verity.Matrix.result]
  simp only [declared,lt,outside,↓reduceDIte]
  congr 2
  exact Fin.ext (by simp [Verity.Matrix.result])

theorem unpack_get {n : Nat} {xs : Message} {x : Bits n} (h : unpack n xs = some x) :
    ∃ len : xs.length = n, ∀ b : Fin n, xs[b.val]'(len ▸ b.isLt) = x b := by
  unfold unpack at h
  dsimp only at h
  split at h
  · rename_i size
    cases Option.some.inj h
    exact ⟨by simpa using size,fun _ => rfl⟩
  · contradiction

/-- **What the check refers to.** The verifier's test of the sampled
    tile is local correctness of that tile's two gates in the declared
    circuit, at the salt, on the declared values. -/
theorem tile_checked {xs : List Message} (ok : checkWork batch.positions d xs = true) :
    ∃ (s f a r : Message) (salt : Bits 8) (formed : Bits (4*16)) (q : Bits 2) (i : Fin 4),
      xs = [s,f,a,r] ∧ unpack 8 s = some salt ∧ unpack 64 f = some formed ∧
      unpack 2 a = some q ∧ batch.positions[(first q).val]? = some i ∧
      Matrix.correct salt i (declared d formed) := by
  unfold checkWork at ok
  split at ok <;> try contradiction
  rename_i s f a r
  split at ok <;> try contradiction
  rename_i salt formed i reply eq
  simp only [bind,Option.bind_eq_some_iff,Option.pure_def,Option.some.injEq,Prod.mk.injEq] at eq
  obtain ⟨_,hs,_,hf,q,hq,_,pick,_,_,rfl,rfl,rfl,rfl⟩ := eq
  refine ⟨s,f,a,r,_,_,q,_,rfl,hs,hf,hq,pick,(check_iff ..).mp ?_⟩
  obtain ⟨words,tile⟩ := Bool.and_eq_true_iff.mp ok
  have same (k : Fin 6) := congrArg (unpack 16)
    (eq_of_beq (List.all_eq_true.mp words k (List.mem_finRange _)))
  simp only [unpack_ofFn,Option.some.injEq] at same
  refine Eq.trans (congrArg _ (funext fun k => ?_)) tile
  rw [Function.comp_apply,Function.comp_apply,← same k]
  revert k
  refine Fin.addCases (m := 4) (n := 2) ?_ ?_ <;> intro k
  · simp only [ports,Fin.addCases_left,declared_source]; rfl
  · simp only [ports,Fin.addCases_right]
    by_cases first : k = 0
    · simp only [first,beq_self_eq_true,↓reduceIte,declared_raw]
    · have other : (k == 0) = false := by simpa using first
      simp only [other,Bool.false_eq_true,↓reduceIte,declared_result]

private theorem four {read : Nat → Option Message} {i j k l : Nat} {s f a r : Message}
    (h : [i,j,k,l].mapM read = some [s,f,a,r]) :
    read i = some s ∧ read j = some f ∧ read k = some a ∧ read l = some r := by
  cases hi : read i <;> cases hj : read j <;> cases hk : read k <;> cases hl : read l <;>
    simp [List.mapM_cons,hi,hj,hk,hl] at h
  simp [h]

/-- **One assignment for PoUW and SPOT.** A positive verdict fixes the
    commitments at round 0 and the formed products at round 9, before
    the tile sample at round 13. PoUW's tile i and SPOT's step in tile j
    hold on the same declared values. Neither sample chooses the other. -/
theorem explained {n : Nat} {Op : Nat → Type} (eval : ∀ {k}, Op k → Bits k → Bool)
    (P : Program Op n) (t : RunInputs Input n)
    (yes : (observe eval direct "P" "V" 0 P t).verdict = some true) :
    ∃ m d salt formed i j b mid,
      Program.play direct "P" t.input t.reply = .ok m ∧
      m[0]?.join.bind readCommitments = some d ∧ m[4]?.join.bind (unpack 8) = some salt ∧
      m[9]?.join.bind (unpack 64) = some formed ∧
      (∃ q, m[13]?.join.bind (unpack 2) = some q ∧ batch.positions[(first q).val]? = some i) ∧
      m[2]?.join.bind selected = some j ∧ m[12]?.join = some [b] ∧
      m[7]?.join.bind (unpack 16) = some mid ∧
      let τ := declared d formed
      Matrix.correct salt i τ ∧
      if b then τ (Matrix.source j 1) * τ (Matrix.source j 3) + value mid = τ (Verity.Matrix.result j)
      else τ (Matrix.source j 0) * τ (Matrix.source j 2) = value mid := by
  obtain ⟨m,d,ran,read,⟨ys,frames,step⟩,⟨xs,args,work⟩,_⟩ := agreement eval P t yes
  obtain ⟨s,f,a,r,salt,formed,q,i,rfl,hs,hf,hq,pick,tile⟩ := tile_checked d work
  obtain ⟨hs',hf',ha',_⟩ := four args
  obtain ⟨a₁,mid₁,b,u,w,j,mid,rfl,hj,hmid,eq⟩ := sampledStep d ys step
  rw [List.mapM_cons] at frames
  cases h2 : m[2]?.join <;> cases rest : [7,12,15,18].mapM (fun j => m[j]?.join) <;>
    simp [h2,rest] at frames
  obtain ⟨rfl,rfl⟩ := frames
  obtain ⟨h7,h12,_,_⟩ := four rest
  refine ⟨m,d,salt,formed,i,j,b,mid,ran,read,by simp [hs',hs],by simp [hf',hf],
    ⟨q,by simp [ha',hq],pick⟩,by simp [h2,hj],h12,by simp [h7,hmid],tile,?_⟩
  simp only [declared_source,declared_result]
  exact eq

/-- **What reaches C_P.** With a matching replay, every bit of the
    commitments and of the formed products is the value of a located
    output gate of the unrolled prover circuit. The second position
    depends on the lengths of the two earlier replies only. -/
theorem located {n : Nat} {Op : Nat → Type} (eval : ∀ {k}, Op k → Bits k → Bool)
    (P : Program Op n) (t : RunInputs Input n) (c : Computation Op)
    (yes : (observe eval direct "P" "V" 0 P t).verdict = some true)
    (known : (observe eval direct "P" "V" 0 P t).actual = some c) :
    ∃ m d formed, Program.play direct "P" t.input t.reply = .ok m ∧
      m[0]?.join.bind readCommitments = some d ∧ m[9]?.join.bind (unpack 64) = some formed ∧
      Materialized c.2 d (fun b => c.1.outputAt (2*b.val + 2)) ∧
      Materialized c.2 formed (fun b => c.1.outputAt (offset direct "P" m 9 + 2*b.val + 2)) := by
  obtain ⟨m,d,_,formed,_,_,_,_,ran,read,salted,sent,_⟩ := explained eval P t yes
  have decided : decision direct "P" "V" 0 = some 36 := by with_unfolding_all rfl
  simp only [observe,decided,ran,Id.run] at known
  obtain ⟨h,path,rfl⟩ := Option.map_eq_some_iff.mp known
  have real : Realizes eval P t.initial t.fresh direct "P" t.input m 37 h := ⟨path,t.reply,ran⟩
  have reply (i : Nat) (deps : List Nat) (k : Nat) (x : Bits k) (decode : Message → Option (Bits k))
      (wire : (direct[i]?).map (fun r => (r.party,r.dependencies)) = some ("P",deps))
      (arrived : ∀ j ∈ deps, j < i ∧ ∃ xs, m[j]?.join = some xs) (before : i < 37)
      (same : ∀ xs, decode xs = unpack k xs) (got : m[i]?.join.bind decode = some x) :
      Materialized (h.2.circuit.evaluate eval h.2.inputs) x
        (fun b => h.2.circuit.outputAt (offset direct "P" m i + 2*b.val + 2)) := by
    obtain ⟨r,atRound,eq⟩ := Option.map_eq_some_iff.mp wire
    obtain ⟨party,needs⟩ := Prod.mk.inj eq
    obtain ⟨xs,here,bits⟩ := Option.bind_eq_some_iff.mp got
    obtain ⟨len,value⟩ := unpack_get ((same xs).symm.trans bits)
    have turn := turn_outgoing direct "P" m atRound party (needs ▸ arrived)
    rw [here] at turn
    intro b
    rw [real.trace,← value b]
    exact real.reply before turn ⟨b.val,len ▸ b.isLt⟩
  refine ⟨m,d,formed,ran,read,sent,?_,
    reply 9 [4] 64 formed (unpack 64) (by with_unfolding_all rfl) ?_ (by decide) (fun _ => rfl) sent⟩
  · have first := reply 0 [] 192 d readCommitments (by with_unfolding_all rfl) (by simp)
      (by decide) (fun _ => rfl) read
    simpa only [offset,List.take_zero,List.flatMap_nil,List.length_nil,Nat.zero_add] using first
  · intro j mem
    obtain ⟨xs,here,_⟩ := Option.bind_eq_some_iff.mp salted
    cases List.mem_singleton.mp mem
    exact ⟨by decide,xs,here⟩

/-- The low bit of each honest formed product on the reference operands. -/
def formedLow (salt : Bits 8) (i : Fin 4) : Bool := bits (Pearl.honest salt (byte ∘ data) i).1 0

/-- **Which inputs vary.** With the operands held fixed, the salt alone
    separates the four formed products. It does not separate the four
    results, whose low bits are equal on these operands at every salt. -/
theorem salt_separates : DistinctOn (fun _ : Bits 8 => True) formedLow batch.positions := by
  have sep : ∀ i j : Fin 4, i ≠ j →
      let salt : Bits 8 := fun k => if i.val/2 = j.val/2 then k == 2 else k == 0
      formedLow salt i ≠ formedLow salt j := by decide +kernel
  have nodup : batch.positions.Nodup := List.nodup_finRange _
  exact List.Pairwise.imp (fun {i j} h => ⟨_,trivial,sep i j h⟩) nodup

end Rounds.Examples.Matrix
