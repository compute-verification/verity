import constructions.Wipe.Instance

/-! The hypotheses of `erasure` hold together, for a server that holds the fill whole, at every counted
    parameters whose accept publishes a bound (`fits`), an H200 filled whole among them (`h200_fits`); and
    at three reads of four 160-bit labels, where the bound published is below the declared memory, one of the
    runs counted is accepted with no forgery (`satisfiable`). -/
set_option autoImplicit false
namespace Constructions.Wipe
open Verity Rounds Rounds.Execution

/-- The server that holds the fill whole and nothing of its prior content, which it guesses to be 0. -/
def keeper (P : Params) : Server Nat (List Message) where
  fill _ L := if L.length = P.labels ∧ ∀ l ∈ L, l.length = P.bits then L else List.replicate P.labels (word P.bits 0)
  answer L _ i := L.getD i []
  keep _ _ := 0

/-- What the keeper may hold: every table of labels. -/
def tables (P : Params) : List (List Message) := seqs (seqs [false,true] P.bits) P.labels

/-- **The hypotheses of `erasure` on the server and its prior contents hold together** at any parameters
    and any f: 2^f prior contents, and a server that holds one table of labels, which fits its memory. -/
theorem fits (P : Params) (e f : Nat) : (List.range (2^f)).Nodup ∧ 2^f ≤ (List.range (2^f)).length ∧
    (∀ z L, (keeper P).fill z L ∈ tables P) ∧ (tables P).length ≤ 2^(memoryBits P + e) := by
  have inTables : ∀ L : List Message, L.length = P.labels → (∀ l ∈ L, l.length = P.bits) → L ∈ tables P :=
    fun L len width => (mem_seqs _ _ _).mpr ⟨len,fun l m => (mem_seqs _ _ _).mpr ⟨width l m,fun b _ => by cases b <;> simp⟩⟩
  refine ⟨List.nodup_range,by rw [List.length_range]; exact Nat.le_refl _,fun z L => ?_,?_⟩
  · simp only [keeper]
    split
    · next h => exact inTables L h.1 h.2
    · exact inTables _ List.length_replicate fun l m => by rw [List.eq_of_mem_replicate m]; exact length_word _ _
  · rw [tables,length_tables,← Nat.pow_mul,Nat.mul_comm P.bits]
    exact Nat.pow_le_pow_right (by decide) (by unfold memoryBits; omega)

/-- **The hypotheses of `erasure` hold together at an H200 filled whole**, at every count e of the bits out.
    No run is evaluated at this size. -/
theorem h200_fits (e : Nat) : ∃ (f : Nat) (zs : List Nat) (kept : List (List Message)),
    published h200 (some e) = ⟨true,f⟩ ∧ h200.labels ≤ 2^64 ∧ zs.Nodup ∧ 2^f ≤ zs.length ∧
      (∀ z L, (keeper h200).fill z L ∈ kept) ∧ kept.length ≤ 2^(memoryBits h200 + e) :=
  ⟨_,_,_,counted_certifies h200 rfl (by decide) (by decide) (by decide +kernel) e,by decide,fits h200 e _⟩

/-- The prover relayed the attester's own record: no forgery. -/
theorem not_forged (σ : Strategy) (S : Scheme) (P : Params) (d : Device) (session : Message)
    (same : (verdictReads σ S P d session).bind (·[2]?) =
      (recordReads σ S P d session).bind (recorded S P (d.fillEnd,d.times))) : ¬Forged σ S P d session := by
  rintro ⟨xs,record,s,c,relayed,signature,rest,h1,h2,h3,differ,-⟩
  rw [h1,h3] at same
  simp only [Option.bind_some,h2] at same
  exact differ (Option.some.inj same)

namespace Small

/-- Four labels of 160 bits, three reads, ratio 1, counted: an accept publishes 615 bits and the count, of 640. -/
def params : Params :=
  {labels := 4, bits := 160, reads := 3, limit := 10, trusted := [Toy.key], counted := true, ratio := 1}
def labels : List Message := [word 160 11,word 160 222,word 160 3333,word 160 (2 ^ 159 + 44444)]
def reads : List Nat := [2,0,3]
def ideal : Scheme := Toy.scheme.ideal 160 reads labels

theorem run : verdict ideal params ((keeper params).strategy params 0) PROVER Toy.device Toy.session = some [true] := by
  decide +kernel

theorem unforged : ¬Forged ((keeper params).strategy params 0) ideal params Toy.device Toy.session :=
  not_forged _ _ _ _ _ (by decide +kernel)

end Small

set_option exponentiation.threshold 700 in
open Small in
/-- **The hypotheses of `erasure` hold together**, and one of the runs it counts is accepted, relays no
    forgery and ends with the prior content told: a counted wipe of 640 bits by three reads, a count of 3
    bits out, 2^618 prior contents. The bound published is below the declared memory, and the headline's
    2^-128 is of a nonempty family. -/
theorem satisfiable : ∃ (V : Server Nat (List Message)) (S : Scheme) (P : Params) (session : Message)
    (d : (Nat × List Nat) × List Message → Device) (e f : Nat) (zs : List Nat) (kept : List (List Message)),
    (published P (some e) = ⟨true,f⟩ ∧ P.labels ≤ 2^64 ∧ zs.Nodup ∧ 2^f ≤ zs.length ∧
      (∀ z L, V.fill z L ∈ kept) ∧ kept.length ≤ 2^(memoryBits P + e)) ∧
    (∃ w ∈ runs zs P.labels P.reads P.bits, (d w).egress = e ∧
      verdict (S.ideal P.bits w.1.2 w.2) P (V.strategy P w.1.1) PROVER (d w) session = some [true] ∧
      ¬Forged (V.strategy P w.1.1) (S.ideal P.bits w.1.2 w.2) P (d w) session ∧ V.Keeps w.1.1 w.2 w.1.2) ∧
    f < memoryBits P ∧ 1 < P.labels := by
  refine ⟨keeper params,Toy.scheme,params,Toy.session,fun _ => Toy.device,3,618,List.range (2^618),tables params,
    ⟨by decide +kernel,by decide,fits params 3 618⟩,⟨((0,reads),labels),?_,rfl,run,unforged,rfl⟩,by decide,by decide⟩
  refine List.mem_flatMap.mpr ⟨0,List.mem_range.mpr (Nat.two_pow_pos _),List.mem_flatMap.mpr ⟨reads,?_,
    List.mem_map.mpr ⟨labels,?_,rfl⟩⟩⟩
  · exact (mem_seqs _ _ _).mpr ⟨by decide,fun a m => List.mem_range.mpr (by revert a; decide)⟩
  · exact (mem_seqs _ _ _).mpr ⟨rfl,fun l m => (mem_seqs _ _ _).mpr ⟨by revert l; decide +kernel,fun b _ => by cases b <;> simp⟩⟩

end Constructions.Wipe
