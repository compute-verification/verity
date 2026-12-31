module

public import constructions.Common.Exchange
public import constructions.Common.Response
meta import constructions.Common.Exchange
meta import constructions.Common.Response
public import constructions.PearlPlus.MatrixWords
public import constructions.ForcedReads.Sound
public import constructions.ForcedReads.Frontier
public import security.Proofs.Examples.Boolean
public import verity.circuits.Program
meta import constructions.PearlPlus.MatrixWords
meta import constructions.ForcedReads.Sound
meta import constructions.ForcedReads.Frontier

/-! The interaction issues challenges. Only the second output is hashed.
The local laws concern useful values. Acceptance concerns the selected items. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Constructions.Examples

namespace Matmul
open PearlPlus PearlPlus.Modular PearlPlus.Toy Common Rounds Rounds.Execution

variable {m k n : Nat}

-- A and B may be full matrices or the rows and columns for one output tile.
def respond (L : Matrix UInt16 m k) (R : Matrix UInt16 k n) (A : Matrix UInt16 m k) (B : Matrix UInt16 k n) :=
  multiply L R A B |> mapResponse (scheme.digest ∘ words)

theorem respond_correct (L : Matrix UInt16 m k) (R : Matrix UInt16 k n) (A : Matrix UInt16 m k) (B : Matrix UInt16 k n) :
    (respond L R A B).1 = matmul dot A B :=
  multiply_correct L R A B

-- The scheme hashes one tile at a time. Only its second output goes into the digest.
theorem respond_tile {r s : Nat} (I : Fin r → Fin m) (J : Fin s → Fin n)
    (A : Matrix UInt16 m k) (B : Matrix UInt16 k n)
    (c rootB : Nat) (blindA : Fin m → Nat) (blindB : Fin n → Nat) :
    let L := rowNoise c rootB A blindA
    let R : Matrix UInt16 k n := columnNoise c rootB
    (scheme.decodedProduct removeNoise c (packTile I J A B rootB blindA blindB)).map (mapResponse scheme.digest) =
      some (Prod.map words id (respond (rows I L) (cols J R) (rows I A) (cols J B))) := by
  rw [modular_words]
  rfl

-- Bind both operands before releasing the challenge. Keep Y local and send a digest.
example {D : Type} (commit : Matrix UInt16 m k × Matrix UInt16 k n → D)
    (issue : Nat → D → Nat) (r rootB : Nat) (blind : Fin m → Nat)
    (A : Matrix UInt16 m k) (B : Matrix UInt16 k n) :
    let compute := fun c (x : Matrix UInt16 m k × Matrix UInt16 k n) =>
      modular rootB blind c x.1 x.2 |> mapResponse (scheme.digest ∘ words)
    let c := issue r (commit (A,B))
    (Common.runExchange commit issue compute (A,B) r).2 =
      some (matmul dot A B, (compute c (A,B)).2) := by
  intro compute c
  rw [Common.runExchange_result]
  exact congrArg some (Prod.ext (multiply_correct ..) rfl)

-- An arbitrary prover supplies lists. The check alone does not certify their dimensions.
theorem accepted {challengeBits sampleBits : Nat}
    (P : Strategy) (d challenge sample : Message)
    (ok : verdict scheme challengeBits sampleBits P d challenge sample = some [true]) :
    EverySampledProduct scheme P d challenge sample fun
      c x committed withinBound =>
        ∃ T, scheme.decodedProduct removeNoise c x = some (plain x, T) ∧
          committed (scheme.digest T) ∧
          scheme.within x.shape x.tile T = withinBound := by
  apply EverySampledProduct.of_verdict ok
  intro c x T committed product digest _
  refine ⟨T, ?_, digest, rfl⟩
  unfold Scheme.decodedProduct
  rw [product, Option.map_some, Toy.denoises c x T product]

-- Acceptance requires valid evidence. Each draw has its own work bound.
theorem accepts_iff (S : Scheme)
    (d challenge ticket sample rows : Message) :
    accepts S d challenge ticket sample rows = true ↔
    ∃ withinBound,
      verdicts S d challenge ticket sample rows =
        some withinBound :=
  Option.isSome_iff_exists

-- Each call supplies A and its row blinds. The shared B is stored by column.
private def witness (B : Matrix UInt16 k n) (blindB : Fin n → Nat)
    (calls : List (Matrix UInt16 m k × (Fin m → Nat))) : Witness where
  operands := [packRows (flip B) blindB]
  calls := calls.map fun (A, blindA) => (0, [m,n,k], packRows A blindA)
  blind i := [1000 + i]

-- The second tile of a 2 × 3 by 3 × 4 product uses columns 2 and 3 of B and R.
#guard
  let A : Matrix UInt16 2 3 := fun i j => #v[#v[1,2,3],#v[4,5,6]][i][j]
  let B : Matrix UInt16 3 4 := fun i j => #v[#v[1,0,1,2],#v[0,1,0,3],#v[1,1,4,0]][i][j]
  let J : Fin 2 → Fin 4 := fun j => #v[2,3][j]
  let blindA := fun i : Fin 2 => 81 + i.val
  let blindB := fun j : Fin 4 => 91 + j.val
  let w := witness B blindB [(A, blindA)]
  let rootB := scheme.commit (packRows (flip B) blindB)
  let c := scheme.salt (unword Toy.c1) [rootB]
  let L := rowNoise c rootB A blindA
  let R : Matrix UInt16 3 4 := columnNoise c rootB
  let (Y, h) := respond L (cols J R) A (cols J B)
  words Y == [13,8,28,23] && (w.leaves scheme c)[1]? == some (h :: w.blind 1)

-- A raw opening may have a shorter column or just a blind. The common
-- prefix determines the dot product, and a repeated column stays repeated.
#guard
  let x : Operands := ⟨7, [2,1,2], ⟨[0,1],[0,0]⟩,
    [[65537,99,9],[10]], [[7,77],[7,77]]⟩
  (scheme.decodedProduct removeNoise 13 x).map Prod.fst == some [7,7,0,0]

-- Two calls share the same right operand and the same noise on the right.
def B : Matrix UInt16 2 2 := fun i j => if i = j then 1 else 0
def calls : List (Matrix UInt16 2 2 × (Fin 2 → Nat)) :=
  [(fun i j => #v[#v[3,1],#v[1,5]][i][j], fun i => 81 + i.val),
   (fun i j => #v[#v[2,6],#v[5,3]][i][j], fun i => 83 + i.val)]

def blindB (j : Fin 2) := 91 + j.val
def w := witness B blindB calls

-- For these calls only B is registered. The commitment function deliberately
-- ignores A. The full protocol batches the two digests in one ticket.
def results :=
  let register := fun x : Matrix UInt16 2 2 × Matrix UInt16 2 2 =>
    scheme.commit (packRows (flip x.2) blindB)
  let issue := fun r root => scheme.salt r [root]
  calls.mapM fun (A, blind) =>
    let compute := fun c (x : Matrix UInt16 2 2 × Matrix UInt16 2 2) =>
      modular (register x) blind c x.1 x.2 |> mapResponse (scheme.digest ∘ words)
    (Common.runExchange register issue compute (A,B) (unword Toy.c1)).2

def run (sample : Message) :=
  verdict scheme 32 32 (honest scheme w) (w.declaration scheme) Toy.c1 sample

#eval results.map (List.map (words ∘ Prod.fst))
#guard results.map (List.map (words ∘ Prod.fst)) == some [[3,1,1,5], [2,6,5,3]]
#guard (results.map fun xs => xs.mapIdx fun i p => p.2 :: w.blind i) ==
  some (w.leaves scheme (scheme.salt (unword Toy.c1) (w.operands.map scheme.commit)))
#guard run Toy.c2 == some [true]
#guard run (word 31 6) == none

-- The protocol accepts valid evidence even when every work bound fails.
def overLimit : Scheme := {scheme with within := fun _ _ _ => false}
#guard verdict overLimit (saltBits := 32) (sampleBits := 32)
  (honest overLimit w) (w.declaration overLimit) Toy.c1 Toy.c2 == some [true]

#guard (do
  let ticket ← w.form overLimit Toy.c1
  let rows ← w.openings overLimit Toy.c1 Toy.c2
  verdicts overLimit (w.declaration overLimit) Toy.c1 ticket Toy.c2 rows) == some [false,false,false]
#guard test scheme [] == false

-- Both occurrences of block 1 need their own evidence.
#guard draws scheme (ticketMsg (honest scheme w) Toy.c1) Toy.c2 == [1,1,0]
#guard (do
  let ticket ← w.form scheme Toy.c1
  let rows ← w.openings scheme Toy.c1 Toy.c2
  let fs ← frames (dec scheme.width rows)
  let other ← fs[2]?
  let check := fun xs => accepts scheme (w.declaration scheme) Toy.c1 ticket Toy.c2
    (enc scheme.width (unframes xs))
  return [check fs, check (fs.eraseIdx 1), check (fs.set 1 other)]) == some [true,false,false]

private def single : Witness where
  operands := [[[2, 7], [3, 8]]]
  calls := [(0, [2, 2, 1], [[4, 9], [5, 10]])]
  blind _ := [11]

-- All three draws hit the same tile. Each opening must survive encoding.
example (sample : Message) (size : sample.length = 32) :
    verdict scheme 32 32 (honest scheme single) (single.declaration scheme) c1 sample = some [true] := by
  apply complete sampleBelow _ _ single c1 sample (by decide) size
  have opens : ∀ d vs, scheme.Opens d vs := by
    intro d vs i v h
    simp [scheme, Common.Toy.positional, h]
  constructor
  · decide +kernel
  · decide +kernel
  · intro c2 os
    let c := scheme.salt (unword c1) (single.operands.map scheme.commit)
    let t := single.ticket scheme c
    have one : total scheme t = 1 := by decide +kernel
    have same : picks scheme t (unword c2) = picks scheme t 0 := by
      simp only [picks, one]
      simp [scheme, Nat.mod_one]
    change (picks scheme t (unword c2)).mapM (single.opening scheme c) = some os → _
    rw [same]
    intro ho
    have he := congrArg (fun r => r.getD []) ho
    simp only [Option.getD_some] at he
    rw [← he]
    apply dec_enc (by decide)
    decide +kernel
  · intro call h
    simp [single] at h
    subst call
    decide
  · exact fun _ _ _ _ _ => ⟨opens _ _, opens _ _⟩
  · exact opens _ _
  · intro call g a b h
    simp [Witness.laid, single, scheme, layout] at h
    obtain ⟨rfl,rfl,rfl,rfl⟩ := h
    decide
  · intro call g a b h
    simp [Witness.laid, single, scheme, layout] at h
    obtain ⟨rfl,rfl,rfl,rfl⟩ := h
    refine ⟨_, rfl, ?_⟩
    decide +kernel
  · decide +kernel
end Matmul

namespace Reads
open ForcedReads Common Rounds Rounds.Execution

section
variable (S : Scheme)

-- The same exchange as matmul. Send the index, keep the encoding private,
-- and let the fresh challenge enter only through the digest.
example (issue : Nat → Nat → Nat) (j key B r : Nat) :
    let E := S.codec.encode key B
    let compute := fun s (x : Nat × Nat) => S.respond key x.2 s
    (runExchange Prod.fst issue compute (j,E) r).2 = some (B, S.hash (issue r j) E) := by
  intro E compute
  rw [runExchange_result]
  exact congrArg some (S.respond_encode ..)

-- This is the graph for any number of passes. A reply sees the earlier messages.
theorem order (p v : Party) (passes : List (List Event)) :
    let send (r : Reply) (n : Nat) : Send Ask p v Reply n :=
      .prover r (.plan p) (encodedReply S passes)
    let challenge (w n : Nat) : Send Ask p v Reply n := .verifier (.coin v w, w)
    let turns := fun event => match event with
      | Event.write _ => [send .commitment, challenge S.widths.key]
      | .rekey _ => [challenge S.widths.key]
      | .read => [send .index, challenge S.widths.challenge, send .digest]
    let steps := passes.flatMap fun events =>
      events.flatMap turns ++ [challenge S.widths.coin, send .opening]
    ∃ h, messages S passes p v = history 0 steps h := by
  intro send challenge turns steps
  have perEvent (e : Event) : e.pattern.map (message S passes p v) = turns e := by
    cases e <;> rfl
  have same : (pattern passes).map (message S passes p v) = steps := by
    simp only [pattern, List.map_flatMap, List.map_append, perEvent]
    rfl
  rw [← same]
  exact ⟨by simp, rfl⟩

theorem accepted (passes : List (List Event)) (P : Strategy) (challenges : Nat → Nat)
    (ok : passVerdict S passes P challenges = some [true]) :
    EverySampledRead S passes P challenges fun r =>
      ∃ B blind, r.commitment = S.commit B blind ∧
        let E := S.codec.encode r.key B
        S.respond r.key E r.challenge = (B, r.digest) := by
  simpa only [Read.Holds, Scheme.respond_encode,
    Prod.mk.injEq, true_and, eq_comm (a := S.hash _ _)] using
    passes_fix_digests S passes P challenges ok

end

-- Open every read, including both reads before the change of key.
def S : Scheme := {Toy.scheme with sample := fun _ n => List.range n}
def passes : List (List Event) := [[.write 0, .read, .read, .rekey 0, .read], [.read]]
def plan : Witness where
  data _ := 42
  salt _ := 11
  index _ := 0
def challenges (i : Nat) := [5,7,7,6,7,0,8,0].getD i 0
def prover := honestPasses S passes plan
def E := S.codec.encode 5 42
def E' := S.rekey 5 E 6

def run (P : Strategy) :=
  passGraph S passes "prover" "verifier" |> outcome P "prover" (coins challenges) []

#eval [S.respond 5 E 7, S.respond 6 E' 7]
#guard run prover == some [true]
#guard E' == S.codec.encode 6 42 && E' != E

-- Replay consumes exactly one challenge word before recording the opening.
#guard
  let held := Held.write {} S plan 0 5
  let opened := fun s => honestReply S plan [some .read, none] [[0],s,[S.hash 7 E],[0]] held
  opened [7] == some [42,11,E] && (opened []).isNone && (opened [7,7]).isNone

-- Each opening uses the encoding held at the time of that read.
def transcript := (passTranscript S passes prover challenges).map fun m => m.map (dec 64)
#guard transcript[13]? == some (some [42,11,E, 42,11,E, 42,11,E'])
#guard transcript[18]? == some (some [42,11,E'])

-- An old digest at the first read after the key change must fail.
#guard run (fun h =>
  if h.length == 7 then some (word 64 (S.hash 7 E)) else prover h) == some [false]

-- The block choice in pass two precedes its read challenge.
example (P : Strategy) (u v : Nat → Nat) (same : ∀ i : Fin 6, u i = v i) :
    passLogAt S passes P u 15 = passLogAt S passes P v 15 :=
  pass_messages_fixed S passes P 15 6 (by decide) (funext same)

-- An empty schedule succeeds. A requested read of an unwritten block still aborts.
#guard passVerdict S [] (honestPasses S [] plan) challenges == some [true]
#guard passVerdict S [[.read]] (honestPasses S [[.read]] plan) challenges == none

section
open Verity ForcedReads.Masked

-- Count requests separately from distinct bits. The same gate budget
-- suffices in both cases, but one delivery suffices only for the repeat.
private def feasible {n : Nat} (addr : Fin 8 → Fin n) (work traffic : Nat) : Prop :=
  ∃ (hold : Bits n → Bits 0) (load : Bits n → Bits traffic) (E : Draw n 8 → Prop),
    (draws n 8).length < 2 * hits (draws n 8) E ∧
    (Complexity.joint (inputs 8 hold) (fun x => load x.1) ⟶[Binary.eval,E,work]
      receipts (fun _ => false) addr)

example :
    feasible (fun _ => (0 : Fin 1)) 8 1 ∧ ¬feasible (fun _ => (0 : Fin 1)) 7 8 ∧
    feasible (id : Fin 8 → Fin 8) 8 8 ∧ ¬feasible (id : Fin 8 → Fin 8) 8 7 := by
  have repeatBit := passiveFrontier (eval := @Binary.eval) (fun _ : Fin 1 => false)
    (fun _ : Fin 8 => 0) (fun i => ⟨0,Subsingleton.elim _ i⟩) 0
  have distinctBits := passiveFrontier (eval := @Binary.eval) (fun _ : Fin 8 => false)
    id (fun i => ⟨i,rfl⟩) 0
  exact ⟨(repeatBit 8 1 .add (fun _ => rfl)).mpr (by decide),
    fun h => (by decide : ¬(1 ≤ 0+8 ∧ 8 ≤ 7)) ((repeatBit 7 8 .add (fun _ => rfl)).mp h),
    (distinctBits 8 8 .add (fun _ => rfl)).mpr (by decide),
    fun h => (by decide : ¬(8 ≤ 0+7 ∧ 8 ≤ 8)) ((distinctBits 8 7 .add (fun _ => rfl)).mp h)⟩

-- If the sender may answer after seeing the challenge, zero local
-- gates suffice. Only the receiver's work is priced.
example : ∃ (hold : Bits 8 → Bits 0) (E : Draw 8 8 → Prop),
    (draws 8 8).length < 2 * hits (draws 8 8) E ∧
    (inputs 8 hold ⟶[Binary.eval,E,0,8] receipts (fun _ => false) id) :=
  (frontier (eval := @Binary.eval) _ 0 0 8 .add (fun _ => rfl)).mpr (by decide)

-- Before the read, retain three intermediate bits and compute five.
example : ∃ E : Draw 8 8 → Prop, (draws 8 8).length < 2 * hits (draws 8 8) E ∧
    (inputs 8 id ⟶[Binary.eval,E,5,3] receipts (fun _ => false) id) :=
  (encodingFrontier (n := 8) (eval := @Binary.eval) 3 5 .add (fun _ => rfl)).mpr (by decide)

-- The same toy instance works with the NAND evaluator for the lower bound.
example : Region Program.BitOp.eval (late (Toy.sloth 2)).encode Nat.xor 1 8
    ((draws 8 8).map readRun) (bound 8) :=
  region Program.BitOp.eval (Toy.sloth 2) 8

#guard bound 8 (w := 8) (s := 6) == (16384,65536)
#guard bound 8 (w := 7) (s := 8) == (32768,65536)
#guard bound 8 8 8 == (65536,65536)

end

end Reads
end Constructions.Examples
