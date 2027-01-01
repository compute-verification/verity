module
public import Proofs.Constructions.FlockTyped.Completeness
public import Proofs.Constructions.FlockTyped.TreeProgram
public import Proofs.Constructions.FlockTyped.OpeningShape
public import constructions.Common.Oracle

/-! The checked implementation completes on honest tables. The fold count
and tape length suffice even for adversarial challenge values. -/
public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed.TreeProgram
open Common

private def Ready (lv : Level) (h : Handle) : Prop :=
  ∀ is, (∀ i ∈ is, i < 2^lv.d) → ∃ o, h.2 lv is = some o

variable {E : Type} [Zero E] [Add E] [Mul E] [OfNat E 1] [Inv E] [Extension E]
    (packing : Packing E) (ω : Nat → E) (low : E → Nat)

private abbrev Enough (sch : List Level) (tape : List Bool) :=
  (sch.map fun lv => 2^lv.d * 1536).sum ≤ tape.length

omit [Extension E] in
private theorem publish_ready (sch : List Level) (tape : List Bool) (ht : Enough sch tape)
    (l : Nat) (hl : l < sch.length) (g : Nat → E) :
    ∃ h, IOP.publishM 1536 prepare sch tape l (IOP.encode packing ω (sch.getD l noLevel) g) = some h ∧
      Ready (sch.getD l noLevel) h := by
  let lv := sch.getD l noLevel
  have size : (IOP.encode packing ω lv g).length = 2^lv.d := by simp [IOP.encode]
  have width : ∀ r ∈ IOP.encode packing ω lv g, r.length = 2^lv.lanes := by
    intro r hr
    obtain ⟨p,_,rfl⟩ := List.mem_map.mp hr
    simp [codeRow]
  unfold IOP.publishM prepare
  rw [ite_eq_left ⟨Level.cap_le lv,size,(saltsAt_length 1536 sch tape l).trans size.symm,
    width,saltsAt_bits 1536 sch tape l hl ht⟩]
  refine ⟨_,rfl,?_⟩
  intro is safe
  exact ⟨_,ite_eq_left ⟨rfl,size.symm ▸ safe⟩⟩

private abbrev Acc (E : Type) :=
  Handle × List (Fold (ByteDigest 64) E) × Openings (ByteDigest 64)

private theorem opening_some (sch : List Level) (tape : List Bool) (ht : Enough sch tape)
    (root : Handle) (ready : Ready (sch.getD 0 noLevel) root)
    (start : Front E) (value : E) (c : OpeningCoins E) (fit : c.folds.length = sch.length-1) :
    ∃ out, IOP.compileOpeningM 1536 low prepare Prod.fst Prod.snd sch tape root c
      (IOP.openFrom ω low (IOP.encode packing ω) sch start value c) = some out := by
  let produce := IOP.step (M := Id) ω low Front.halve Front.message sample (IOP.encode packing ω) sch
  let consume := IOP.consumeM 1536 low prepare Prod.fst Prod.snd sch tape
  let inv := fun l (a : Acc E) => Ready (sch.getD l noLevel) a.1
  have step : ∀ i, i < sch.length-1 → ∀ s u, inv i u → ∀ x,
      ∃ v, consume u (i,x) (produce s (i,x)).2 = some v ∧ inv (i+1) v := by
    rintro i hi s ⟨h,fs,os⟩ good x
    obtain ⟨o,ho⟩ := good _ (positions_lt low _ x.query.queries)
    dsimp only at ho
    let next := (s.rounds true x.rounds).1
    obtain ⟨t,htree,valid⟩ := publish_ready packing ω sch tape ht (i+1) (by omega) next.table
    let msg := (produce s (i,x)).2
    have pub : IOP.publishM 1536 prepare sch tape (i+1) msg.cap = some t := htree
    change ∃ v, IOP.consumeM 1536 low prepare Prod.fst Prod.snd sch tape (h,fs,os) (i,x) msg =
      some v ∧ inv (i+1) v
    simp only [IOP.consumeM,IOP.consumeRequestM,IOP.requestAt,pub,ho,Option.bind_eq_bind,Option.bind_some]
    exact ⟨_,rfl,valid⟩
  obtain ⟨⟨last,fs,os⟩,done,valid⟩ := consume_rounds produce consume inv start (root,[],[])
    c.folds (sch.length-1) fit ready step
  obtain ⟨o,ho⟩ := valid _ (positions_lt low _ c.query.queries)
  dsimp only at ho
  rw [IOP.openFrom_eq]
  rw [IOP.compileOpeningM_eq]
  dsimp only [IOP.rounds]
  dsimp only [consume,produce] at done
  erw [done]
  simp only [Option.bind_eq_bind,Option.bind_some,ho]
  exact ⟨_,rfl⟩


variable (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E)

private theorem repetition_some {S : Constraints} (z : Table S) (table : Memo E)
    (links : Fin (2*S.regions.length) → Claim E E S)
    (sch : List Level) (tape : List Bool) (ht : Enough sch tape)
    (root : Handle) (ready : Ready (sch.getD 0 noLevel) root)
    (c : RepetitionCoins E S) (fit : c.opening.folds.length = sch.length-1) :
    ∃ out, IOP.compileRepetitionM 1536 low prepare Prod.fst Prod.snd sch tape root c
      (IOP.respond lagrange skip pinned packing ω low (IOP.encode packing ω) sch S z table links c) =
        some out := by
  let b := (honestFront lagrange skip pinned packing S z links c).1.1
  let f := firstFront S table.fn b c.opening
  obtain ⟨o,ho⟩ := opening_some packing ω low sch tape ht root ready f.1 f.2 c.opening fit
  have he : IOP.compileOpeningM 1536 low prepare Prod.fst Prod.snd sch tape root c.opening
      (IOP.respond lagrange skip pinned packing ω low (IOP.encode packing ω) sch S z table links c).opening =
      some o := ho
  unfold IOP.compileRepetitionM
  rw [he]
  exact ⟨_,rfl⟩

/-- Only the fold counts matter for the tree programs. Neither the values
of the challenges nor the number of addresses in a batch are restricted. -/
theorem compile_prove {S : Constraints} (z : Table S) (tape : List Bool)
    (c : SessionCoins E S) (long : tapeBits 1536 S ≤ tape.length)
    (left : c.first.opening.folds.length = (schedule S.m).length - 1)
    (right : c.second.opening.folds.length = (schedule S.m).length - 1) :
    let m := IOP.prove lagrange skip pinned packing ω low S z c
    IOP.compileM 1536 low prepare Prod.fst Prod.snd tape c m =
      some (IOP.compile sizedNode sizedLeaf 1536 low tape c m) := by
  let sch := schedule S.m
  let table := memo (2 ^ (S.m - 7)) (packed packing.pack (S := S) ⟨z,[]⟩)
  have salts := salted_of_length 1536 (S := S) ⟨z,tape⟩ long
  have enough : Enough sch tape := by
    simpa only [Witness.Salted,Witness.repetition,repetitionTape,Nat.zero_mul,Nat.add_zero,
      List.take_append_drop] using salts 0 (by decide)
  have pos : 0 < sch.length := by
    simp only [sch,schedule,List.length_map,List.length_range,levelsAt]
    split_ifs <;> omega
  obtain ⟨h,h0,ready⟩ := publish_ready packing ω sch tape enough 0 pos table.fn
  have play := fun (i : Nat) (hi : i < 2) =>
    repetition_some packing ω low lagrange skip pinned z table (link S c.points) sch
      (repetitionTape 1536 tape i sch) (salts i hi) h ready
  obtain ⟨a,ha⟩ := play 0 (by decide) c.first left
  obtain ⟨b,hb⟩ := play 1 (by decide) c.second right
  suffices done : ∃ out, IOP.compileM 1536 low prepare Prod.fst Prod.snd tape c
      (IOP.prove lagrange skip pinned packing ω low S z c) = some out by
    obtain ⟨out,e⟩ := done
    exact e.trans (congrArg some (compile_eq low sch tape c _ e))
  dsimp only [IOP.compileM,IOP.prove]
  dsimp only [sch,table] at h0 ha hb
  simp only [h0,ha,hb,Option.bind_eq_bind,Option.bind_some]
  exact ⟨_,rfl⟩

end Constructions.FlockTyped.Deployed.TreeProgram
