import evidence.Examples.Accounting
import security.Proofs.Straight
import security.Proofs.Protocols.SPOT

/-! PoUW's bound in the direct matrix period when every tile is checked.
    Three separate claims, each with exactly its premises.

    Materialization. `Sampled.table`: the formed table is one message and
    every word of it is the salted product of the declared operands.
    Premises: four accepted, replayed continuations that agree through
    the send of the table (`Sampled`). `everyTile` then places each of
    its 32 bits at an output gate of that run's circuit, by Core's
    `published`. A positive verdict without a replay places nothing.

    Functional correspondence. `everyTile`: one gate per bit across a
    family. Further premise: one observed circuit for the whole family
    (`known`), which `commonCircuit` supplies for a branch-free program
    with one receive and send pattern. This is the only place where
    the declared tile is tied to gates of C_P, and it ties output gates
    alone. That those gates compute the tile is not claimed.

    Complexity. Two quantities, kept apart. The count of distinct checked
    outputs is the number of listed formed bits that must sit at
    computed gates of C_P. The cost of a tile is the gate count of the
    arithmetic that forms it. Every theorem here bounds the first. None
    bounds the second, and a bound of 32 on the first says nothing
    about it.
    `gates`: one computed gate per listed bit. Further
    premises: every primary input is an allowed function on the family
    (`raw`), no listed bit equals one (`fresh`), and the listed bits
    differ pairwise (`distinct`). `thirtyGates` is the instance with the
    reference operands and all 256 salts. `checked_le` caps every
    instance at the 32 checked bits. `tile_sampling` replaces the four
    continuations by a count over the tile sample. -/
namespace Rounds.Examples.Matrix
open Verity Verity.Matrix Verity.Properties
variable {n : Nat} {Op : Nat → Type} {eval : ∀ {k}, Op k → Bits k → Bool} {P : Program Op n}

/-- Four continuations of one history, one per tile sample. All pass
    against the same commitments at the same salt. -/
structure Sampled (u : Fin 4 → RunInputs Input n) (l : Fin 4 → History) (d : Commitments)
    (salt : Bits 8) : Prop where
  /-- Every continuation has a positive verdict on the same commitments. -/
  ok : ∀ b, Checks (u b) (l b) d
  /-- The one program P explains every continuation. -/
  replay : ∀ b, ∃ c, (observe eval direct "P" "V" 0 P (u b)).actual = some c
  /-- Nothing P received or sent differs before the formed table is out. -/
  same : ∀ b, through (u b) (l b) (workAt 2) = through (u 0) (l 0) (workAt 2)
  /-- The salt is the same on all four. -/
  salted : ∀ b, (l b)[workAt 1]?.join = some (List.ofFn salt)
  /-- Continuation b draws tile b. -/
  drawn : ∀ b, (l b)[workAt 3]?.join = some (List.ofFn (sampleBits b))

variable {u : Fin 4 → RunInputs Input n} {l : Fin 4 → History} {d : Commitments} {salt : Bits 8}

private theorem sameBits {w : Nat} {x y : Bits w} {msg : Option Message}
    (a : msg = some (List.ofFn x)) (b : msg = some (List.ofFn y)) : x = y := by
  have eq := congrArg (unpack w) (Option.some.inj (a.symm.trans b))
  simpa only [unpack_ofFn,Option.some.injEq] using eq

/-- **Every tile.** The table of formed products is sent before the tile
    sample, so all four continuations check the same table. Each of its
    words is the salted product of the declared operands. -/
theorem Sampled.table (all : Sampled (eval := eval) (P := P) u l d salt) :
    ∃ formed : Bits 64, (∀ b, (l b)[workAt 2]?.join = some (List.ofFn formed)) ∧
      ∀ i, value (Verity.word (n := 4) formed i) = (Pearl.honest salt (byte ∘ operands d) i).1 := by
  have each (b : Fin 4) : ∃ formed : Bits 64, (l b)[workAt 2]?.join = some (List.ofFn formed) ∧
      value (Verity.word (n := 4) formed b) = (Pearl.honest salt (byte ∘ operands d) b).1 := by
    obtain ⟨seed,x,q,i,hs,hx,hq,pick,eq,_⟩ := (all.ok b).product
    cases sameBits hs (all.salted b)
    cases sameBits hq (all.drawn b)
    rw [sampledIndex] at pick
    cases (by simpa [batch] using pick : b = i)
    exact ⟨x,hx,eq⟩
  obtain ⟨formed,first,_⟩ := each 0
  have common (b : Fin 4) : (l b)[workAt 2]?.join = some (List.ofFn formed) := by
    obtain ⟨x,hx,_⟩ := each b
    obtain ⟨c,known⟩ := all.replay b
    obtain ⟨c₀,known₀⟩ := all.replay 0
    cases (all.ok b).fixed (all.ok 0) known known₀ (by decide) (by with_unfolding_all rfl)
      (all.same b) hx first
    exact hx
  refine ⟨formed,common,fun i => ?_⟩
  obtain ⟨x,hx,eq⟩ := each i
  cases sameBits hx (common i)
  exact eq

def honestBit (salt : Bits 8) (x : Store.Data) (p : Fin 4 × Fin 8) : Bool :=
  bits (Pearl.honest salt (byte ∘ x) p.1).1 p.2

/-- All 32 formed bits have one source each in the first continuation's
    circuit, when that circuit is the same across the family. -/
theorem everyTile {W : Type} (E : W → Prop) (populated : ∃ w, E w)
    (C : CircuitDescription Op) (τ : W → C.Trace)
    (inputs : W → Fin 4 → RunInputs Input n) (history : W → Fin 4 → History)
    (declared : W → Commitments) (salt : W → Bits 8)
    (all : ∀ w, E w → Sampled (eval := eval) (P := P) (inputs w) (history w) (declared w) (salt w))
    (known : ∀ w, E w → (observe eval direct "P" "V" 0 P (inputs w 0)).actual = some ⟨C,τ w⟩) :
    Matches E τ (fun w => honestBit (salt w) (operands (declared w)))
      (fun _ => True) (fun _ => True) := by
  apply match_inputs (source := fun p : Fin 4 × Fin 8 =>
    Program.replySource C (2*192 + 2 + (2*16 + 2)) (formedBit p.1 p.2)) (fun _ _ _ => trivial) populated
  intro w hw p
  obtain ⟨formed,sent,right⟩ := (all w hw).table
  have actual := published eval P (inputs w 0) decisionIndex ((all w hw).ok 0).played (known w hw)
    (r := workAt 2) (by decide) (by with_unfolding_all rfl) (sent 0)
  change Materialized (τ w) formed (Program.replySource C (offset (history w 0) (workAt 2))) at actual
  rw [((all w hw).ok 0).formedOffset] at actual
  rw [actual (formedBit p.1 p.2)]
  unfold honestBit
  rw [← right p.1]
  exact congrArg some (unpack_byte (Rows.decode (w := 8) (r := 8) (Verity.word (n := 4) formed p.1)).value p.2).symm

/-- **Distinct checked outputs.** A lower bound on the computed gates of
    C_P by the count of distinct checked outputs, never by the cost of
    a tile. Count the listed formed bits once each. They must be
    pairwise distinct functions on the family and none may equal an
    allowed primary input. There are 32 formed bits to list, however
    large the family and however costly the arithmetic that forms them. -/
theorem gates {W J : Type} (E : W → Prop) (populated : ∃ w, E w)
    (C : CircuitDescription Op) (τ : W → C.Trace)
    (inputs : W → Fin 4 → RunInputs Input n) (history : W → Fin 4 → History)
    (declared : W → Commitments) (salt : W → Bits 8)
    (all : ∀ w, E w → Sampled (eval := eval) (P := P) (inputs w) (history w) (declared w) (salt w))
    (known : ∀ w, E w → (observe eval direct "P" "V" 0 P (inputs w 0)).actual = some ⟨C,τ w⟩)
    (allowed : W → J → Bool)
    (raw : ∀ g, C.computed g = false → ∃ j, ∀ w, E w → τ w g = allowed w j)
    (checked : List (Fin 4 × Fin 8))
    (fresh : ∀ p ∈ checked, ∀ j, ∃ w, E w ∧
      allowed w j ≠ honestBit (salt w) (operands (declared w)) p)
    (distinct : DistinctOn E (fun w => honestBit (salt w) (operands (declared w))) checked) :
    checked.length ≤ C.computedGates.length := by
  have located := everyTile E populated C τ inputs history declared salt all known
  have computed := Matches.computed (C := C) (selected := (· ∈ checked))
    (fun p _ => located p trivial) (fun p hp g input => by
      obtain ⟨j,copy⟩ := raw g input
      obtain ⟨w,hw,ne⟩ := fresh p hp j
      exact ⟨w,hw,by rw [copy w hw]; exact ne⟩)
  obtain ⟨r,len,unique,inside⟩ := computed.assign distinct
  have sub : r.map Prod.fst ⊆ C.computedGates := by
    intro g hg
    obtain ⟨q,mem,rfl⟩ := List.mem_map.mp hg
    exact List.mem_filter.mpr ⟨List.mem_finRange _,(inside q mem).1⟩
  have size : r.length = checked.length := by simpa using congrArg List.length len
  simpa only [List.length_map,size] using unique.length_le_of_subset sub

/-- Every salt, with the reference operands. -/
def allSalts (w : Fin 256) : Bits 8 := fun i => w.val.testBit i.val

/-- Two of the 32 formed bits are constant on the reference operands. -/
def checkedBits : List (Fin 4 × Fin 8) :=
  ((List.finRange 4).flatMap fun i => (List.finRange 8).map (Prod.mk i)).filter
    fun p => p != (0,7) && p != (1,7)

private theorem separate :
    DistinctOn (fun _ => True) (fun w => honestBit (allSalts w) data) checkedBits := by
  unfold DistinctOn
  decide +kernel

private theorem newBits : ∀ p ∈ checkedBits, ∀ j : Bool ⊕ Fin 8,
    ∃ w, Sum.elim id (allSalts w) j ≠ honestBit (allSalts w) data p := by
  simp only [Sum.forall]
  decide +kernel

/-- **All 256 salts, all four tiles.** With the reference operands and
    only constants and salt copies as primary inputs, the common
    unrolling has at least 30 computed gates. This is the count of
    distinct checked outputs, of which there are 32. It is no estimate
    of the cost of the four tiles. -/
theorem thirtyGates (C : CircuitDescription Op) (τ : Fin 256 → C.Trace)
    (inputs : Fin 256 → Fin 4 → RunInputs Input n) (history : Fin 256 → Fin 4 → History)
    (declared : Fin 256 → Commitments)
    (all : ∀ w, Sampled (eval := eval) (P := P) (inputs w) (history w) (declared w) (allSalts w))
    (known : ∀ w, (observe eval direct "P" "V" 0 P (inputs w 0)).actual = some ⟨C,τ w⟩)
    (operandsFixed : ∀ w, operands (declared w) = data)
    (raw : ∀ g, C.computed g = false → ∃ j : Bool ⊕ Fin 8, ∀ w, τ w g = Sum.elim id (allSalts w) j) :
    30 ≤ C.computedGates.length := by
  have bound : checkedBits.length ≤ C.computedGates.length := gates (fun _ => True) ⟨0,trivial⟩ C τ inputs history declared allSalts
    (fun w _ => all w) (fun w _ => known w) (fun w => Sum.elim id (allSalts w))
    (fun g input => (raw g input).imp fun _ copy w _ => copy w) checkedBits
    (by simpa only [operandsFixed,true_and] using newBits)
    (by simpa only [operandsFixed] using separate)
  exact bound

/-- **The count of distinct checked outputs is at most 32.** A list
    that `gates` accepts names each formed bit at most once. The cost
    of a tile is a different quantity and this says nothing about it. -/
theorem checked_le {W : Type} {E : W → Prop} {v : W → Fin 4 × Fin 8 → Bool}
    {checked : List (Fin 4 × Fin 8)} (distinct : DistinctOn E v checked) : checked.length ≤ 32 := by
  have once : checked.Nodup := distinct.imp fun ⟨_,_,ne⟩ eq => ne (eq ▸ rfl)
  have small := once.length_le_of_subset (l₂ := (List.finRange 4).flatMap fun i =>
    (List.finRange 8).map (Prod.mk i)) fun p _ =>
      List.mem_flatMap.mpr ⟨p.1,List.mem_finRange _,List.mem_map.mpr ⟨p.2,List.mem_finRange _,rfl⟩⟩
  exact Nat.le_trans small (by decide)

/-- One history, four tile samples. The premises hold on accepted runs. -/
structure Draws {H : Type} (inputs : H × Fin 4 → RunInputs Input n) (history : H × Fin 4 → History)
    (declared : H → Commitments) (salt : H → Bits 8) : Prop where
  /-- Nothing P received or sent before the formed table depends on the sample. -/
  same : ∀ h r r', through (inputs (h,r)) (history (h,r)) (workAt 2) =
    through (inputs (h,r')) (history (h,r')) (workAt 2)
  /-- The salt belongs to the history. -/
  salted : ∀ h r, (history (h,r))[workAt 1]?.join = some (List.ofFn (salt h))
  /-- Sample r draws tile r. -/
  drawn : ∀ h r, (history (h,r))[workAt 3]?.join = some (List.ofFn (sampleBits r))

/-- **Sampling.** Count the four tile samples at each history. A
    positive, replayed verdict whose formed table has any wrong word
    occurs on at most three of them. -/
theorem tile_sampling {H : Type} (histories : List H) (inputs : H × Fin 4 → RunInputs Input n)
    (history : H × Fin 4 → History) (declared : H → Commitments) (salt : H → Bits 8)
    (draws : Draws inputs history declared salt) :
    let one := fun w : H × Fin 4 => Checks (inputs w) (history w) (declared w.1) ∧
      ∃ c, (observe eval direct "P" "V" 0 P (inputs w)).actual = some c
    let wrong := fun (w : H × Fin 4) (i : Fin 4) => ∃ formed : Bits 64,
      (history w)[workAt 2]?.join = some (List.ofFn formed) ∧
      value (Verity.word (n := 4) formed i) ≠
        (Pearl.honest (salt w.1) (byte ∘ operands (declared w.1)) i).1
    hits (histories.flatMap fun h => (List.finRange 4).map (Prod.mk h))
      (fun w => one w ∧ ∃ i, wrong w i) ≤ histories.length * 3 := by
  intro one wrong
  let M := fun (w : H × Fin 4) (i : Fin 4) => ∃ r, one (w.1,r) ∧ wrong (w.1,r) i
  refine Nat.le_trans (hits.mono _ fun w bad => ⟨bad.1,bad.2.elim fun i hi => ⟨i,w.2,bad.1,hi⟩⟩)
    (Security.sampling histories (List.finRange 4) M one (fun w (_ : Unit) => w.2) 3
      (fun u v eq => by simp only [M,eq]) ?_ ?_)
  · rintro ⟨h,r⟩ ⟨ok,c,known⟩ _ ⟨r₀,⟨ok₀,c₀,known₀⟩,formed₀,sent₀,bad⟩
    obtain ⟨seed,x,q,i,hs,hx,hq,pick,eq,_⟩ := ok.product
    cases sameBits hs (draws.salted h r)
    cases sameBits hq (draws.drawn h r)
    rw [sampledIndex] at pick
    cases (by simpa [batch] using pick : r = i)
    cases ok.fixed ok₀ known known₀ (by decide) (by with_unfolding_all rfl)
      (draws.same h r r₀) hx sent₀
    exact bad eq
  · intro h bad ⟨b,hb⟩
    refine Nat.le_trans (hits.mono _ (b := fun r => r ≠ b) fun r clean eq => clean () (eq ▸ hb)) ?_
    rw [hits.count _ (fun r => r != b) (by intro r; simp)]
    clear hb
    revert b
    decide

/-- A branch-free program whose runs receive and send in one pattern
    has one observed circuit. This supplies the common unrolling that
    the bounds above take as a premise. -/
theorem commonCircuit {W : Type} (E : W → Prop) (w₀ : W) (first : E w₀)
    (straight : P.straight) (inputs : W → RunInputs Input n) (history : W → History)
    (played : ∀ w, E w →
      Program.play direct "P" (inputs w).input (inputs w).reply = .ok (history w))
    (replay : ∀ w, E w → ∃ c, (observe eval direct "P" "V" 0 P (inputs w)).actual = some c)
    (pattern : ∀ w, E w →
      (Program.events ((Program.turns direct "P" (history w)).take (decisionRound+1))
        (inputs w).fresh).map Program.Event.shape =
      (Program.events ((Program.turns direct "P" (history w₀)).take (decisionRound+1))
        (inputs w₀).fresh).map Program.Event.shape) :
    ∃ C : CircuitDescription Op, ∀ w, E w → ∃ τ : C.Trace,
      (observe eval direct "P" "V" 0 P (inputs w)).actual = some ⟨C,τ⟩ := by
  obtain ⟨c₀,known₀⟩ := replay w₀ first
  obtain ⟨h₀,real₀,rfl⟩ := replayed eval P (inputs w₀) decisionIndex (played w₀ first) known₀
  refine ⟨h₀.2.circuit,fun w hw => ?_⟩
  obtain ⟨c,known⟩ := replay w hw
  obtain ⟨h,real,rfl⟩ := replayed eval P (inputs w) decisionIndex (played w hw) known
  rw [known]
  exact real.unrolled straight real₀ (pattern w hw) ▸ ⟨_,rfl⟩

end Rounds.Examples.Matrix
