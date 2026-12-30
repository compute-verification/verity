module

public import security.Proofs.Examples.Transfer.RowExample
public import security.Proofs.Examples.Transfer.RawProducts
public import security.Proofs.Examples.Transfer.LongOutputs
public import security.Proofs.Transfer.Bound

/-! How much does it cost to obtain every unmasked scalar NAND
    alongside the checked product? Vary the very same operand bits
    for both problems. Compare the joint lower bound to an actual
    circuit producing everything, including the useful output. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.LongDot.Shared.Example
open Verity Program Classical InputComplexity
open EdgeProducts (X Ports)
open FullHash (wires)

abbrev inputBits := tiles*(2*(side*terms))
abbrev Key := Line tiles side terms → Fin inputBits
abbrev Products := Raw.Term tiles side terms
abbrev extra := cells*terms
abbrev threshold := retain*(terms*5) + (extra - 4*(11*64-1)*side)

theorem feasible :
    (∃ key : Key, Function.Injective key) ∧
    ∃ (xs : List (Bits inputBits)) (rs : List (V → Bool)),
      Uniform xs ∧ Uniform rs ∧ 0 < (pairs (pairs xs rs) (samples (rate*64))).length :=
  ⟨Raw.packed _ _ _,nonempty_draws _ (by decide)⟩

theorem unmasked (key : Key) :
    (@X V inputBits) ⟶[BitOp.eval,fun _ => True,extra] (fun w => Raw.target key w.1) := by
  have start : (@X V inputBits) ⟶[BitOp.eval,fun _ => True,0] Prod.fst :=
    wires (@X V inputBits) (fun i : Fin inputBits => Sum.inl (Sum.inl i))
  obtain ⟨C,le,f,r,ok⟩ := Raw.alone key
  have work : (fun w : EdgeProducts.Draw V inputBits => w.1)
      ⟶[BitOp.eval,fun _ => True,extra] (fun w => Raw.target key w.1) :=
    ⟨C,le,f,r,fun w _ => ok w.1 trivial⟩
  have all := Complexity.compose_direct BitOp.eval _ start work
  rwa [Nat.zero_add] at all

theorem both (key : Key) :
    (@X V inputBits) ⟶[BitOp.eval,fun _ => True,cap+extra]
      Complexity.joint (answer (label grid) (Raw.port key)) (fun w => Raw.target key w.1) := by
  exact Complexity.together BitOp.eval _ (honest _ _) (unmasked key)

/-- Relative to the cost of the checked product alone, 15% extra
    budget still gives joint success at most 2^(-63), and 20% suffices
    for both tasks with perfect success. -/
theorem interval : cap * 115 < threshold * 100 ∧ (cap+extra)*100 ≤ cap * 120 ∧
    100*threshold ≥ 96*(cap+extra) := by decide

theorem hard {xs : List (Bits inputBits)} (data : Uniform xs)
    (key : Key) (inj : Function.Injective key) {b : Cost}
    (localCap : b.kLoc ≤ 2) (total : b.kTot + 2*(4*(11*64-1)*side) < 2*extra) :
    Task.Hard xs (Comm id · b) (fun x y => y = Raw.target key x) 1 (2^64) :=
  Raw.hard key data inj (by decide) localCap total

/-- For the all-zero challenge the first slot of each term already
    gives the private answer. Every exact sampler has to preserve
    this probability, even if its choice of masks depends on x. -/
theorem reproduction_cost {xs : List (Bits inputBits)} {rs : List (V → Bool)}
    (data : Uniform xs) (coins : Uniform rs) (key : Key) (inj : Function.Injective key)
    {b : Cost} (localCap : b.kLoc ≤ 2)
    (simple : DistributionalComm (pairs xs rs) Prod.fst xs id b (fun _ => True)
      (output (label grid) (Raw.port key))) {a : Nat} (short : FullHash.width V < a) :
    2*extra ≤ b.kTot + 2*(4*(11*a-1)*side) := by
  apply Nat.le_of_not_gt
  intro cheap
  have ban := Raw.hard key data inj (Nat.zero_lt_of_lt short) localCap cheap
  let read := fun j : Products => (j.1,j.2,(0 : Fin 5))
  have zero (x : Bits inputBits) :
      output (label grid) (Raw.port key) (x,fun _ => false) ∘ read = Raw.target key x := by
    funext j
    simp [output,read,table,value,gate,prod,tape,applyMask,expand,line,left,right,
      Raw.port,FullHash.raw,Raw.target,PairTask.values,Raw.A,Raw.B,Raw.pos,axis]
  have many := (simple.select read).one_challenge ban
    (List.length_pos_of_mem (data.full (fun _ => false))) (coins.full (fun _ => false)) zero
  rw [Nat.one_mul] at many
  exact Nat.not_le_of_gt (Nat.pow_lt_pow_right (by decide : 1 < 2) short)
    (Nat.le_trans many (FullHash.coin_count coins))

/-- At 104.2% of the honest cap, the comparison budget from
    `LimitedReuse.transfer` with two incoming bits per block already
    admits a perfect solver. Improving the task lower bound cannot help. -/
theorem generic_limit {xs : List (Bits inputBits)} {rs : List (V → Bool)}
    (data : Uniform xs) (coins : Uniform rs) (key : Key) (inj : Function.Injective key)
    {b : Cost} (hc : 1 ≤ b.cLoc) (hk : b.kLoc = 2) {c₀ k₀ : Nat}
    (simple : DistributionalComm (pairs xs rs) Prod.fst xs id ⟨b.cLoc,b.kLoc,c₀,k₀⟩ (fun _ => True)
      (Complexity.joint X (output (label grid) (Raw.port key))))
    {G L Δ B num den g : Nat} {E : EdgeProducts.Draw V inputBits → Prop}
    (reuse : LimitedReuse X (output (label grid) (Raw.port key)) Δ)
    (lower : SizeLowerBound (pairs xs rs) X (output (label grid) (Raw.port key)) L num den)
    (large : num * (pairs xs rs).length < den * hits (pairs xs rs) E)
    (run : Size X (output (label grid) (Raw.port key)) g E)
    (room : G+Δ ≤ L+B) (work : c₀+B ≤ b.cTot) (bits : k₀+2*B ≤ b.kTot)
    (budget : 1042*cap ≤ 1000*G) : Comm id (Raw.target key) b := by
  let R := tiles * (2 * (2 * (tags * (terms+1))))
  have short : FullHash.width V < R+1 := by rw [seed_width]; exact Nat.lt_succ_self R
  have reported := simple.select Sum.inr
  have paid : 2*extra ≤ k₀ + 2*(4*(11*(R+1)-1)*side) :=
    reproduction_cost (b := ⟨b.cLoc,b.kLoc,c₀,k₀⟩) data coins key inj (Nat.le_of_eq hk) reported short
  -- Even with unlimited communication, c₀ gates can always be
  -- replayed as singleton blocks using at most 2c₀ incoming bits.
  have replay : DistributionalComm (pairs xs rs) Prod.fst xs id ⟨1,2,c₀,2*c₀⟩
      (fun _ => True) (output (label grid) (Raw.port key)) := by
    refine reported.map fun _ ok => ?_
    obtain ⟨g,K,le,_,low⟩ := ok.everywhere
    exact ⟨_,⟨g,2*g,le,Nat.mul_le_mul_left _ le,
      Low.of_gates (Nat.le_refl _) (Nat.le_refl _) low.fits⟩,fun _ _ => rfl⟩
  have gates : 2*extra ≤ 2*c₀ + 2*(4*(11*(R+1)-1)*side) :=
    reproduction_cost (b := ⟨1,2,c₀,2*c₀⟩) data coins key inj (Nat.le_refl _) replay short
  have width := report_credit reuse lower large run
  have numeric : 1000*(cells*(terms*5) + 4*(11*(R+1)-1)*side) < 1042*cap := by decide
  exact ⟨extra,2*extra,by omega,by omega,Low.of_gates hc (Nat.le_of_eq hk.symm) (Raw.alone key)⟩

theorem joint {C : CircuitDescription BitOp} {xs : List (Bits inputBits)} {rs : List (V → Bool)}
    (data : Uniform xs) (coins : Uniform rs) (room : C.computedGates.length < threshold)
    (key : Key) (inj : Function.Injective key) (feed : C.Gate → Ports V inputBits)
    (pin : J × Slot terms → C.Gate) (out : Sample → Products → C.Gate) :
    let fail := wrong (output (label grid) (Raw.port key)) (fun w => trace C feed X w ∘ pin)
    Task.Joint (pairs (pairs xs rs) (samples (rate*64))) (fun p => p.1.1)
      (fun p => ∀ i ∈ p.2.1, fail p.1 i ≠ true)
      (fun p => trace C feed X p.1 ∘ out p.2) (fun x y => y = Raw.target key x)
      2 (2^64) :=
  sampled_outputs (r := rate) (e := errors) (keep := retain) (d := 89*64-1)
    (output (label grid) (Raw.port key)) (tests (labels grid) (Raw.port key))
    (by decide) coins (by decide) (by decide) (by decide) (by decide) (by decide)
    (Raw.sources key data inj (by decide)) room feed pin out

end Verity.Transfer.LongDot.Shared.Example
