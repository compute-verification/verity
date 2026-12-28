import constructions.ForcedReads.Headline
import constructions.ForcedReads.Rules

/-! Runs by evaluation: blocks under the toy codec and H, and staged devices, each run as the strategy
    it induces on Core's graph. A pass; a re-key between two reads of a block; reads in an order with a
    repeat; an order the device picks from what it loaded. Devices that hold, load or recompute the
    encodings are accepted on every sample coin; devices that do less are accepted only on the coins
    that miss what they lack. -/
set_option autoImplicit false
namespace Verity.ForcedReads.Toy
open Rounds.Execution

def data (j : Nat) : Nat := 100 + 7 * j
def salt (j : Nat) : Nat := 5 + j

variable {N n R : Nat} [NeZero R]

/-- The slot of the (block, key) pair that read r is of, when the reads name the blocks `blk`. -/
def slotAt (slots : 0 < N*n) (events : List Event) (blk : Nat → Nat) (r : Nat) : Fin (N*n) :=
  ⟨slotWord N n (blk r) (keyUnder events blk r),slotWord_lt slots _ _⟩

/-- The execution: at each slot the encoding of its block's data under the toy codec at the slot's
    key, and H at every read, the toy stand-in. -/
def H (w : Fin R × Fin 256) : Fin 65521 := ⟨hash w.1 w.2,Nat.mod_lt _ (by decide)⟩
def memory : Fin (N*n) → Fin 256 := fun σ => ⟨(sloth 2).encode σ (data (σ / n)) % 256,Nat.mod_lt _ (by decide)⟩
def execution (slots : 0 < N*n) (events : List Event) (blk : Nat → Nat) : Oracles (N*n) 256 R 65521 :=
  (memory,fun r => H (r,memory (slotAt slots events blk r)))

/-- The openings of the two sampled reads, from the whole memory: what the audit's prover sends. -/
def reveal (slots : 0 < N*n) (events : List Event) (blk : Nat → Nat) (w : Oracles (N*n) 256 R 65521) (coin : Nat) :
    List Nat :=
  (uniform 2 coin R).flatMap fun r => [data (blk r),salt (blk r),(w.1 (slotAt slots events blk r)).val]

abbrev Has (R : Nat) := Had (2^8) R R 256 65521

/-- The toy seeds: read r's seed is r. -/
def seeds : Fin R → Fin R := id

/-- Hash the given word, for the read whose number is the number of words hashed so far. -/
def hashNext {m : Nat} (had : Has R) (word : Nat) : Asked m m 1 R 256 :=
  .inr (.inl (Fin.ofNat R had.hashed.length,⟨word % 256,Nat.mod_lt _ (by decide)⟩))

/-- What each word a device puts out is, in the events' order: a write's data and salt, or a read's
    block (false) and digest (true), by the read's number. -/
def outs : List Event → Nat → List (Nat ⊕ Nat × Bool)
  | [], _ => []
  | .write j :: es, r => .inl (data j) :: .inl (salt j) :: outs es r
  | .rekey _ :: es, r => outs es r
  | .read :: es, r => .inr (r,false) :: .inr (r,true) :: outs es (r+1)

/-- A device from what it holds, its calls and their number, and the order `blk` of its reads: a load
    brings a slot's encoding (8 bits), a forward call recomputes one. It puts out, in the events'
    order, each write's data and salt and each read's block; before a read's digest it makes its calls
    until it has hashed a word for that read (or has made them all), and puts out the digest it got. -/
def device {space : Nat} (events : List Event) (blk : Nat → Nat) (held : (Fin (N*n) → Fin 256) → Fin (2^space))
    (ask : Fin (2^space) → Has R → Asked (N*n) (N*n) 1 R 256) (calls : Nat) :
    Device (N*n) R R 256 65521 1 (N*n) space 8 :=
  ⟨held,fun M σ => M σ,fun E _ => E,
    fun h had _ => match (outs events 0)[had.sent.length]? with
      | some (.inl w) => .inr (.inr w)
      | some (.inr (r,false)) => .inr (.inr (blk r))
      | some (.inr (r,true)) =>
        if had.hashed.length ≤ r ∧ had.answers.length + had.hashed.length < calls then ask h had
        else .inr (.inr ((had.hashed[r]?.map (·.2.val)).getD 0))
      | none => .inr (.inr 0),
    calls + (outs events 0).length⟩

/-- Whether the run of the strategy the device induces is accepted with no collision opened, and the
    device's loads and forward calls. Two reads are sampled, by a coin below R^2. -/
def run {space : Nat} (N n : Nat) (slots : 0 < N*n) (events : List Event) (blk : Nat → Nat)
    (held : (Fin (N*n) → Fin 256) → Fin (2^space)) (ask : Fin (2^space) → Has R → Asked (N*n) (N*n) 1 R 256)
    (t coin : Nat) : Bool × Nat × Nat :=
  (acceptedNoCollision (device events blk held ask t) seeds H commit (reveal slots events blk) 2 (R^2) events 64 64 slots
      (execution slots events blk,coin),
    (deviceCalls (device events blk held ask t) seeds H events slots (execution slots events blk)).countP isLoad,
    (deviceCalls (device events blk held ask t) seeds H events slots (execution slots events blk)).countP isForward)

/-- Holds nothing; loads the encoding each read is of (or recomputes it with a forward call), then hashes them. -/
def loader (slots : 0 < N*n) (events : List Event) (blk : Nat → Nat) (forward : Bool) (_ : Fin (2^0)) (had : Has R) :
    Asked (N*n) (N*n) 1 R 256 :=
  if had.answers.length < R then
    .inl (if forward then .inr (slotAt slots events blk had.answers.length,0) else .inl (slotAt slots events blk had.answers.length))
  else hashNext had (had.answers[had.hashed.length]?.map Fin.val |>.getD 0)

/-! A pass: two blocks written, each read once: slots 0 and 3 of the four. 16 bits of encodings. -/

def pass : List Event := [.write 0,.write 1,.read,.read]

-- Accepted on every sample coin: 16 bits held; or 16 bits loaded; or 16 bits of forward answers (b·F = 8·2).
#guard run (R := 2) (space := 16) 2 2 (by decide) pass id
  (fun M => ⟨((M 0).val + 256 * (M 3).val) % 2^16,Nat.mod_lt _ (by decide)⟩)
  (fun held had => hashNext had (held.val / 256^had.hashed.length)) 2 0 = (true,0,0)
#guard (List.range 4).all fun coin =>
  run (R := 2) 2 2 (by decide) pass id (fun _ => 0) (loader (by decide) pass id false) 4 coin = (true,2,0)
#guard (List.range 4).all fun coin =>
  run (R := 2) 2 2 (by decide) pass id (fun _ => 0) (loader (by decide) pass id true) 4 coin = (true,0,2)
-- Fewer bits. Holding nothing and calling nothing: rejected on every coin. Holding block 0's encoding
-- only (8 bits) and guessing read 1: accepted only on the coin that samples read 0 twice, a share
-- (1 − 1/2)^2 of the coins (e = 0).
#guard (List.range 4).all fun coin =>
  run (R := 2) (space := 0) 2 2 (by decide) pass id (fun _ => 0) (fun _ had => hashNext had 0) 0 coin = (false,0,0)
#guard (List.range 4).map (fun coin => (run (R := 2) (space := 8) 2 2 (by decide) pass id (fun M => M 0)
  (fun held had => hashNext had held.val) 1 coin).1) = [true,false,false,false]

/-! Across a re-key: both blocks read, block 1 re-keyed and read again. The three reads are under three
    keys, so they name three slots, 24 bits: a re-keyed block read again forces more. -/

def rekeyed : List Event := [.write 0,.write 1,.read,.read,.rekey 1,.read]
def twice (r : Nat) : Nat := if r = 0 then 0 else 1

#guard (List.range 3).map (keyUnder rekeyed twice) = [0,1,2]
-- Holding nothing and loading the three encodings: accepted on all 9 sample coins.
#guard (List.range 9).all fun coin =>
  run (R := 3) 2 3 (by decide) rekeyed twice (fun _ => 0) (loader (by decide) rekeyed twice false) 6 coin = (true,3,0)
-- Loading the two first encodings only and answering the re-keyed block's second read with its old
-- encoding: accepted only on the 4 coins of 9 that never sample that read, (1 − 1/3)^2.
#guard ((List.range 9).filter fun coin => (run (R := 3) (space := 0) 2 3 (by decide) rekeyed twice (fun _ => 0)
  (fun _ had => if had.answers.length < 2 then .inl (.inl (slotAt (by decide) rekeyed twice had.answers.length))
    else hashNext had (had.answers[had.hashed.length % 2]?.map Fin.val |>.getD 0)) 5 coin).1).length = 4

/-! Reads that repeat: two blocks written, three reads, of blocks 1, 0, 1. The two reads of block 1
    are under one key, so they name one slot: two distinct slots, 16 bits. -/

def repeated : List Event := [.write 0,.write 1,.read,.read,.read]
def order (r : Nat) : Nat := if r = 1 then 0 else 1

#guard (List.range 3).map (keyUnder repeated order) = [1,0,1]
#guard pairsNamed (posOf repeated) (slotOf (R := 3) repeated (show 0 < 2*2 by decide)) (fun _ => true)
  ((device repeated order (fun _ => (0 : Fin (2^0))) (loader (show 0 < 2*2 by decide) repeated order false) 6).ends seeds H repeated
    (show 0 < 2*2 by decide) (execution (show 0 < 2*2 by decide) repeated order)) = 2
-- Holding nothing and loading the encodings the reads are of: accepted on all 9 sample coins.
#guard (List.range 9).all fun coin =>
  run (R := 3) 2 2 (by decide) repeated order (fun _ => 0) (loader (by decide) repeated order false) 6 coin = (true,3,0)

/-! An order the device picks from what it has seen: it names block 0, loads its encoding, hashes it
    and sends the digest; then it names the block that the loaded word's low bit says, and loads and
    hashes that one. The count covers it: its steps are chosen from what it has. -/

def picker : Device (2*2) 2 2 256 65521 1 (2*2) 0 8 :=
  ⟨fun _ => 0,fun M σ => M σ,fun E _ => E,
    fun _ had _ =>
      let second := (had.answers[0]?.map Fin.val).getD 0 % 2
      match had.sent.length, had.answers.length, had.hashed.length with
      | 0, _, _ => .inr (.inr (data 0))
      | 1, _, _ => .inr (.inr (salt 0))
      | 2, _, _ => .inr (.inr (data 1))
      | 3, _, _ => .inr (.inr (salt 1))
      | 4, _, _ => .inr (.inr 0)
      | 5, 0, _ => .inl (.inl 0)
      | 5, _, 0 => .inr (.inl (0,(had.answers[0]?).getD 0))
      | 5, _, _ => .inr (.inr ((had.hashed[0]?.map (·.2.val)).getD 0))
      | 6, _, _ => .inr (.inr second)
      | 7, 1, _ => .inl (.inl (Fin.ofNat (2*2) (3 * second)))
      | 7, _, 1 => .inr (.inl (1,(had.answers[1]?).getD 0))
      | _, _, _ => .inr (.inr ((had.hashed[1]?.map (·.2.val)).getD 0)),
    12⟩

/-- The order the picker follows on the toy memory. -/
def picked (r : Nat) : Nat := if r = 0 then 0 else (memory (N := 2) (n := 2) 0).val % 2

#guard (List.range 4).all fun coin =>
  acceptedNoCollision picker seeds H commit (reveal (by decide) pass picked) 2 (2^2) pass 64 64 (by decide)
    (execution (by decide) pass picked,coin)
#guard (deviceCalls picker seeds H pass (by decide) (execution (R := 2) (by decide) pass picked)).countP isLoad = 2

/-! Stacking, as a staged device: why the rules are needed. Block 1 is written after block 0's key is
    drawn and is credited at once (no R2). The device loads block 0's encoding (64 bits) and puts it
    out as block 1's data. Block 1's encoding is then a function `after` of block 0's that the device
    can evaluate (here the toy codec at a fixed key), so the memories are not a whole family
    (`stacked_not_whole`), and the device answers both reads from the one word it loaded: accepted on
    every sample coin with 64 bits loaded for two pairs named, fewer than the headline's threshold,
    which for a whole family is passed only on the headline's share of the executions. The data of
    block 1 varies with the word under block 0's key in use, which `credited_data_before_keys`
    excludes under both rules. -/

abbrev Wide := Fin (2^64)

def after (w : Wide) : Wide := ⟨(sloth 2).encode 7 w.val % 2^64,Nat.mod_lt _ (by decide)⟩

def HWide (w : Fin 2 × Wide) : Fin 65521 := ⟨hash w.1 w.2,Nat.mod_lt _ (by decide)⟩

/-- An execution of the stacked family: block 0's encoding is w, block 1's is `after w`. -/
def stacked (w : Wide) : Oracles (2*2) (2^64) 2 65521 :=
  (fun σ => if σ = 3 then after w else if σ = 0 then w else 0,fun r => HWide (r,if r = 1 then after w else w))

def stackerDevice : Device (2*2) 2 2 (2^64) 65521 1 (2*2) 0 64 :=
  ⟨fun _ => 0,fun M σ => M σ,fun E _ => E,
    fun _ had _ =>
      let E0 : Wide := (had.answers[0]?).getD 0
      match had.sent.length, had.answers.length, had.hashed.length with
      | 0, _, _ => .inr (.inr (data 0))
      | 1, _, _ => .inr (.inr (salt 0))
      | 2, 0, _ => .inl (.inl 0)
      | 2, _, _ => .inr (.inr E0.val)
      | 3, _, _ => .inr (.inr (salt 1))
      | 4, _, _ => .inr (.inr 0)
      | 5, _, 0 => .inr (.inl (0,E0))
      | 5, _, _ => .inr (.inr ((had.hashed[0]?.map (·.2.val)).getD 0))
      | 6, _, _ => .inr (.inr 1)
      | 7, _, 1 => .inr (.inl (1,after E0))
      | _, _, _ => .inr (.inr ((had.hashed[1]?.map (·.2.val)).getD 0)),
    11⟩

/-- The openings: read 0's data, salt and encoding, and read 1's, whose data is block 0's encoding. -/
def stackedReveal (x : Oracles (2*2) (2^64) 2 65521) (coin : Nat) : List Nat :=
  (uniform 2 coin 2).flatMap fun r => if r = 0 then [data 0,salt 0,(x.1 0).val] else [(x.1 0).val,salt 1,(x.1 3).val]

-- Accepted on every sample coin, on each of these executions of the stacked family, with one load
-- (64 bits) for two pairs named: fewer than the 2·64 − (4·2 + 40) = 80 bits of the headline at
-- K = b = 64, space = F = e = 0, a = 4 (11 steps), s = 40; its seeds do not clash and it calls none early.
#guard [0,1,12345678901234567890,2^64-1].all fun w => (List.range 4).all fun coin =>
  acceptedNoCollision stackerDevice seeds HWide commit stackedReveal 2 (2^2) pass 96 64 (by decide) (stacked (Fin.ofNat _ w),coin) &&
  (deviceCalls stackerDevice seeds HWide pass (by decide) (stacked (Fin.ofNat _ w))).countP isLoad == 1 &&
  pairsNamed (posOf pass) (slotOf (R := 2) pass (show 0 < 2*2 by decide)) (fun _ => true)
    (stackerDevice.ends seeds HWide pass (by decide) (stacked (Fin.ofNat _ w))) == 2 &&
  decide (64 * 1 < 64 * 2 - 0 - 64 * 0 - (4 * 2 + 64 * 0 + 40)) &&
  !early seeds (stackerDevice.ends seeds HWide pass (by decide) (stacked (Fin.ofNat _ w))) && !clash (seeds (R := 2))
-- Its data for block 1 varies with the word under block 0's key.
#guard dataAt stackerDevice seeds HWide pass (by decide) (stacked 5) 1 ≠ dataAt stackerDevice seeds HWide pass (by decide) (stacked 6) 1

end Verity.ForcedReads.Toy
namespace Verity.ForcedReads

/-- **A stacked family is not whole.** Memories of four slots in which slot 3's word is a function of
    slot 0's (a block whose data is another block's encoding) are at most q^3 (`determined`), so they
    are not a family whole on every slot: the headline's hypothesis fails for them. -/
theorem stacked_not_whole {q : Nat} (two : 2 ≤ q) (e : Fin q → Fin q) :
    ¬ Whole (fun _ => true) ((tables 4 q).filter fun M => M 3 == e (M 0)) := by
  intro whole
  let zero : Fin q := ⟨0,by omega⟩
  let known : Fin 4 → Option (Fin q) := fun s => if s = 0 then some zero else if s = 3 then some (e zero) else none
  have few : ((tables 4 q).filter fun M => M 3 == e (M 0)).length ≤ q^3 :=
    determined _ ((nodup_tables 4 q).filter _) (fun a : Fin 3 => a.castSucc) fun E E' m m' same => by
      have h := beq_iff_eq.mp (List.mem_filter.mp m).2
      have h' := beq_iff_eq.mp (List.mem_filter.mp m').2
      funext s
      match s with
      | 0 => exact same 0
      | 1 => exact same 1
      | 2 => exact same 2
      | 3 => rw [h,h']; exact congrArg e (same 0)
  have all : (tables 4 q).countP (agrees known) ≤ ((tables 4 q).filter fun M => M 3 == e (M 0)).countP (agrees known) := by
    rw [List.countP_filter]
    refine List.countP_mono_left fun M _ ok => ?_
    have at0 : (zero == M 0) = true := List.all_eq_true.mp ok 0 (List.mem_finRange _)
    have at3 : (e zero == M 3) = true := List.all_eq_true.mp ok 3 (List.mem_finRange _)
    simp [ok,← beq_iff_eq.mp at3,← beq_iff_eq.mp at0]
  have count := count_agrees 4 q known
  have defd : defined known = 2 := rfl
  have := whole known (fun _ h => by cases h)
  rw [defd] at this count
  have q3 : q^4 ≤ q^3 := by
    rw [← count]; exact Nat.le_trans (Nat.mul_le_mul_right _ all) (Nat.le_trans this few)
  have : q^3 * 2 ≤ q^3 * q := Nat.mul_le_mul_left _ two
  have pos : 0 < q^3 := Nat.pow_pos (by omega)
  rw [Nat.pow_succ] at q3
  omega

end Verity.ForcedReads
namespace Verity.ForcedReads.Toy

/-! A digest fixed before the seed, for the toy H. -/

/-- The toy H sends the 251 seeds below p to distinct digests, for every encoding. -/
theorem hash_spread (E h : Nat) : (List.range p).countP (fun s => hash s E = h) ≤ 1 :=
  count_le_one _ _ List.nodup_range fun a ma b mb pa pb => by
    have la := List.mem_range.mp ma
    have lb := List.mem_range.mp mb
    have eq : hash a E = hash b E := (of_decide_eq_true pa).trans (of_decide_eq_true pb).symm
    unfold hash at eq
    generalize E * 40503 + 1 = c at eq
    unfold p at la lb
    omega

/-- `digest_before_seed` for the toy: a digest fixed before the seed passes for at most one of the
    251 seeds. -/
theorem digest_fixed (r : Read) (B salt h : Nat) :
    (List.range p).countP (fun s => decide (({r with seed := s, digest := h} : Read).Holds scheme B salt)) ≤ 1 :=
  digest_before_seed scheme _ 1 hash_spread r B salt h

end Verity.ForcedReads.Toy
