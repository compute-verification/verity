import constructions.Wipe.Instance

/-! The hypotheses of `headline` hold together with a run it counts, at every counted parameters whose accept
    certifies (`satisfiable_at`): both primitives drawn, so both errors 0, a server that holds the fill
    whole, and no forgery in any run, so κ = 0. By proof, at no size by evaluation: at ratio 2, where the bound published is below the declared
    memory (`satisfiable`), and at an H200 filled whole (`h200_satisfiable`). -/
set_option autoImplicit false
namespace Constructions.Wipe
open Verity Rounds Rounds.Execution
open Constructions.Common (Finder)

/-- The server that holds the fill whole, sends nothing out and keeps nothing of its prior content, which
    it guesses to be 0. -/
def keeper (P : Params) : Device Nat (List Message) where
  fill _ L := if L.length = P.labels ∧ ∀ l ∈ L, l.length = P.bits then L else List.replicate P.labels (word P.bits 0)
  sent _ := 0
  answer L _ i := L.getD i []
  keep _ _ := 0

theorem mem_tables {P : Params} {L : List Message} : L ∈ tables P ↔ L.length = P.labels ∧ ∀ l ∈ L, l.length = P.bits := by
  simp only [tables,mem_seqs]
  exact and_congr_right fun _ => ⟨fun h l m => (h l m).1,fun h l m => ⟨h l m,fun b _ => by cases b <;> simp⟩⟩

/-- What it holds is one table of labels, which fits any declared memory. -/
theorem keeper_fits (P : Params) : (keeper P).Fits P := by
  refine ⟨fun _ => tables P,fun z L => mem_tables.mpr ?_,fun e => ?_⟩
  · simp only [keeper]
    split
    · next h => exact h
    · exact ⟨List.length_replicate,fun l m => by rw [List.eq_of_mem_replicate m]; exact length_word _ _⟩
  · rw [tables,length_tables,← Nat.pow_mul,Nat.mul_comm P.bits]
    exact Nat.pow_le_pow_right (by decide) (by unfold memoryBits; omega)

/-- Devices of a session on time at any size, whose network attester reports e bits out. -/
def onTimeAttesters (P : Params) (e : Nat) : Attesters :=
  {secret := [], coins := [], key := Toy.key, fillEnd := 0, times := List.replicate P.reads (0,0), mark := word 8 9, egress := e}

/-- What `headline` asks of the parameters for an accept to certify, and the toy signature's key trusted. -/
structure Certifies (P : Params) : Prop where
  counted : P.counted = true
  ratio : 0 < P.ratio
  reads : 0 < P.reads
  sampled : samples P.ratio P.reads = true
  labels : 0 < P.labels
  addressed : P.labels ≤ 2^64
  short : P.reads < 2^64
  trusted : Toy.key ∈ P.trusted

/-- The keeper's run is accepted and counted and the finder returns no forgery in it, at every prior content,
    every table of labels, all k reads and every count e below 2^64. -/
theorem keeper_run (P : Params) (ok : Certifies P) (e z : Nat) (small : e < 2^64)
    {L : List Message} (mL : L ∈ tables P) {c : List Nat} (mc : c ∈ seqs (List.range P.labels) P.reads) :
    let d := (onTimeAttesters P e).drawn L.flatten (c.flatMap (word 64))
    let σ := (keeper P).strategy P z
    verdict (Toy.scheme.drawn P) P σ PROVER d Toy.session = some [true] ∧
      (P.counted = true → reported σ (Toy.scheme.drawn P) P d Toy.session = some e) ∧
      forgery σ (Toy.scheme.drawn P) P d Toy.session = none := by
  have shaped := drawn_shaped Toy.scheme P ok.labels ok.addressed [L.flatten] [c.flatMap (word 64)]
  have table := drawn_table Toy.scheme P mL
  have right : (keeper P).Accepted z ((Toy.scheme.drawn P).table P L.flatten)
      ((Toy.scheme.drawn P).addresses P (c.flatMap (word 64))) := by
    rw [table,drawn_addresses _ _ ok.addressed mc]
    intro j i at_
    have lt : i < L.length := by
      rw [(mem_tables.mp mL).1]
      exact List.mem_range.mp (((mem_seqs _ _ _).mp mc).2 _ (List.mem_of_getElem? at_))
    have held : (keeper P).fill z L = L := ite_eq_left (mem_tables.mp mL)
    rw [held]
    simp [keeper,List.getD_eq_getElem?_getD,lt]
  exact complete (σ := (keeper P).strategy P z) (S := Toy.scheme.drawn P) (P := P) (session := Toy.session)
    (d := (onTimeAttesters P e).drawn L.flatten (c.flatMap (word 64)))
    ((keeper P).truthful z (shaped.width _ List.mem_cons_self) (shaped.inside _ List.mem_cons_self) right)
    { length := List.length_replicate
      prompt := fun st m => by rw [List.eq_of_mem_replicate m]; simp
      after := fun st _ => Nat.zero_le _
      small := fun st m => by rw [List.eq_of_mem_replicate m]; decide
      fillEnd := Nat.two_pow_pos 64
      reads := ok.short
      egress := small }
    ⟨Toy.key,ok.trusted,by simp [Scheme.drawn,Toy.scheme,Attesters.drawn,onTimeAttesters]⟩
    (by simp [Scheme.drawn,Toy.scheme]) (fun _ => by change word 8 9 ≠ []; decide)

/-- The keeper's run is one `headline` counts, its guess right, at prior content 0 and every count e that leaves
    the bound published within the prior content's size. -/
theorem keeper_kept (P : Params) (ok : Certifies P) (e size : Nat) (small : e < 2^64) (large : 2^(threshold P + e) ≤ size)
    {L : List Message} (mL : L ∈ tables P) {c : List Nat} (mc : c ∈ seqs (List.range P.labels) P.reads) :
    (keeper P).Kept (Toy.scheme.drawn P) P Toy.session size 0
      ((onTimeAttesters P e).drawn L.flatten (c.flatMap (word 64))) := by
  have done := keeper_run P ok e 0 small mL mc
  exact ⟨done.1,⟨_,by rw [done.2.1 ok.counted]; exact counted_certifies P ok.counted ok.ratio ok.reads ok.sampled e,large⟩,rfl⟩

/-- **The hypotheses of `headline` hold together with a run it counts**, at the parameters P and a count e of
    the bits out: distinct prior contents, a scheme of the shape, the hardware bound, the device's count
    true in every run, both errors 0 and the finder's success κ = 0, no run holding a forgery; and one of the
    runs, whose device reports e, is accepted and ends with the prior content told. -/
def Satisfied (P : Params) (e : Nat) : Prop :=
  ∃ (V : Device Nat (List Message)) (S : Scheme) (session : Message) (zs : List Nat) (secrets coins : List Message)
    (d : (Nat × Message) × Message → Attesters),
    zs.Nodup ∧ S.Shaped P secrets coins ∧ V.Fits P ∧
    (∀ w ∈ product (product zs secrets) coins,
      V.sent (V.fill w.1.1 (S.table P w.1.2)) ≤ (d w).egress ∧ (d w).egress < 2^64) ∧
    (∀ den, LabelsWithin V S P zs secrets coins 0 den ∧ ReadsWithin V S P zs coins 0 den) ∧
    hits (product (product zs secrets) coins) (Finder.Finds (V.forgeries S P session d)) = 0 ∧
    ∃ w ∈ product (product zs secrets) coins, (d w).egress = e ∧
      V.Kept S P session zs.length w.1.1 ((d w).drawn w.1.2 w.2)

/-- They do, at any parameters whose accept certifies and any count below 2^64. -/
theorem satisfiable_at (P : Params) (ok : Certifies P) (e : Nat) (small : e < 2^64) : Satisfied P e := by
  have mL : List.replicate P.labels (word P.bits 0) ∈ tables P := mem_tables.mpr
    ⟨List.length_replicate,fun l m => by rw [List.eq_of_mem_replicate m]; exact length_word _ _⟩
  have mc : List.replicate P.reads 0 ∈ seqs (List.range P.labels) P.reads := (mem_seqs _ _ _).mpr
    ⟨List.length_replicate,fun a m => by rw [List.eq_of_mem_replicate m]; exact List.mem_range.mpr ok.labels⟩
  refine ⟨keeper P,Toy.scheme.drawn P,Toy.session,List.range (2^(threshold P + e)),drawnSecrets P,drawnCoins P,
    fun _ => onTimeAttesters P e,List.nodup_range,drawn_shaped _ _ ok.labels ok.addressed _ _,keeper_fits P,
    fun _ _ => ⟨Nat.zero_le _,small⟩,drawn_errors _ _ _ ok.addressed _,hits.zero _ ?_,
    ((0,(List.replicate P.labels (word P.bits 0)).flatten),(List.replicate P.reads 0).flatMap (word 64)),?_,rfl,
    keeper_kept P ok e _ small (Nat.le_of_eq List.length_range.symm) mL mc⟩
  · rintro ⟨⟨z,s⟩,r⟩ mem found
    obtain ⟨⟨-,ms⟩,mr⟩ : (z < 2^(threshold P + e) ∧ s ∈ drawnSecrets P) ∧ r ∈ drawnCoins P := by simpa [product] using mem
    obtain ⟨L,mL,rfl⟩ := List.mem_map.mp ms
    obtain ⟨c,mc,rfl⟩ := List.mem_map.mp mr
    simp [Finder.Finds,Device.forgeries,(keeper_run P ok e z small mL mc).2.2] at found
  exact List.mem_flatMap.mpr ⟨_,List.mem_flatMap.mpr ⟨0,List.mem_range.mpr (Nat.two_pow_pos _),
    List.mem_map_of_mem (List.mem_map_of_mem mL)⟩,List.mem_map_of_mem (List.mem_map_of_mem mc)⟩

/-- Four labels of 160 bits, 129 reads, ratio 2, counted: an accept publishes 301 bits and the count, of 640. -/
def small : Params :=
  {labels := 4, bits := 160, reads := 129, limit := 10, trusted := [Toy.key], counted := true, ratio := 2}

#guard threshold small = 301 && memoryBits small = 640

theorem small_certifies : Certifies small :=
  ⟨rfl,by decide,by decide,by decide +kernel,by decide,by decide,by decide,by decide⟩

theorem h200_certifies : Certifies h200 :=
  ⟨rfl,by decide,by decide,by decide +kernel,by decide,by decide,by decide,by decide⟩

/-- They hold together at ratio 2, where the bound an accept publishes is below the declared memory. -/
theorem satisfiable : Satisfied small 3 ∧ threshold small + 3 < memoryBits small :=
  ⟨satisfiable_at small small_certifies 3 (by decide),by decide⟩

/-- **They hold together at an H200 filled whole**, with an accepted run, at every count below 2^64. -/
theorem h200_satisfiable (e : Nat) (below : e < 2^64) : Satisfied h200 e :=
  satisfiable_at h200 h200_certifies e below

end Constructions.Wipe
