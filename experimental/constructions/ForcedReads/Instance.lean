import constructions.ForcedReads.Headline
import constructions.ForcedReads.Rules

/-! Runs by evaluation: blocks under the toy codec and H, and staged devices, each run as the strategy
    it induces on Core's graph. A pass; a re-key between two reads of a block; reads in an order with a
    repeat; an order the device picks from what it loaded. Devices that hold, load or recompute the
    encodings are accepted on every sample coin; devices that do less are accepted only on the coins
    that miss what they lack. -/
set_option autoImplicit false
namespace Constructions.ForcedReads.Toy
open Verity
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
    calls + (outs events 0).length,fun _ _ => none,[],fun _ => 0⟩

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
    .inl (if forward then .inr (.inl (slotAt slots events blk had.answers.length,0)) else .inl (slotAt slots events blk had.answers.length))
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
    12,fun _ _ => none,[],fun _ => 0⟩

/-- The order the picker follows on the toy memory. -/
def picked (r : Nat) : Nat := if r = 0 then 0 else (memory (N := 2) (n := 2) 0).val % 2

#guard (List.range 4).all fun coin =>
  acceptedNoCollision picker seeds H commit (reveal (by decide) pass picked) 2 (2^2) pass 64 64 (by decide)
    (execution (by decide) pass picked,coin)
#guard (deviceCalls picker seeds H pass (by decide) (execution (R := 2) (by decide) pass picked)).countP isLoad = 2

/-! Stacking: why the rules are needed. Block 1 was written after block 0's key was drawn, by a writer
    that put block 0's encoding as its data, and is credited at once (no R2). In the pass a device that
    carries nothing loads block 1's encoding (64 bits), decodes it to block 0's encoding, and answers
    both reads: accepted on every sample coin with 64 bits loaded for two credited pairs named, fewer
    than the headline's threshold, on executions whose two words are any words (the memories are every
    sequence of words, a whole family). What fails is `fixed`: what the decode of the credited pair
    returns varies with a word in use, which `under_rules` excludes under both rules. The
    device carries nothing into the pass and the writer was charged once, when it wrote: every later
    pass goes the same way. -/

abbrev Wide := Fin (2^64)

def HWide {Z : Nat} (w : Fin Z × Wide) : Fin 65521 := ⟨hash w.1 w.2,Nat.mod_lt _ (by decide)⟩

/-- An execution: block 0's encoding is w0 (slot 0) and block 1's is w1 (slot 3); the reads' seeds are sd. -/
def stackedOn {Z : Nat} (sd : Fin 2 → Fin Z) (w0 w1 : Wide) : Oracles (2*2) (2^64) 2 65521 :=
  (fun σ => if σ = 3 then w1 else if σ = 0 then w0 else 0,fun r => HWide (sd r,if r = 1 then w1 else w0))
def stacked (w0 w1 : Wide) : Oracles (2*2) (2^64) 2 65521 := stackedOn seeds w0 w1

/-- The stacker: its writer's data for block 1 is the word in slot 0; it decodes slot 3. Its events are
    the two writes, restated when the pass is not the first, and two reads, whose seeds are sd. -/
def stackDecoderOn {Z : Nat} (sd : Fin 2 → Fin Z) : Device (2*2) 2 Z (2^64) 65521 1 (2*2) 0 64 where
  held _ := 0
  load M σ := M σ
  part E _ := E
  next _ had _ :=
    let E1 : Wide := (had.answers[0]?).getD 0
    let E0 : Wide := Fin.ofNat _ ((had.decoded[0]?.map (·.2)).getD 0)
    match had.sent.length, had.answers.length, had.decoded.length, had.hashed.length with
    | 4, 0, _, _ => .inl (.inl 3)
    | 4, _, 0, _ => .inl (.inr (.inr (3,E1)))
    | 4, _, _, _ => .inr (.inr 0)
    | 5, _, _, 0 => .inr (.inl (sd 0,E0))
    | 5, _, _, _ => .inr (.inr ((had.hashed[0]?.map (·.2.val)).getD 0))
    | 6, _, _, _ => .inr (.inr 1)
    | 7, _, _, 1 => .inr (.inl (sd 1,E1))
    | 7, _, _, _ => .inr (.inr ((had.hashed[1]?.map (·.2.val)).getD 0))
    | _, _, _, _ => .inr (.inr 0)
  steps := 12
  prior M u := if u = 0 then some (data 0,salt 0) else some ((M 0).val,salt 1)
  opens := [3]
def stackDecoder : Device (2*2) 2 2 (2^64) 65521 1 (2*2) 0 64 := stackDecoderOn seeds

/-- The openings: read 0's data, salt and encoding, and read 1's, whose data is block 0's encoding. -/
def stackedReveal (x : Oracles (2*2) (2^64) 2 65521) (coin : Nat) : List Nat :=
  (uniform 2 coin 2).flatMap fun r => if r = 0 then [data 0,salt 0,(x.1 0).val] else [(x.1 0).val,salt 1,(x.1 3).val]

-- Accepted on every sample coin, on each of these executions, with one load (64 bits) for two pairs
-- named: fewer than the 2·64 − (4·(2+1) + 40) = 76 bits of the headline at K = b = 64, space = F = e = 0,
-- a = 4 (12 steps), one pair decoded, s = 40; its seeds do not clash and it calls none early.
#guard [(0,1),(1,0),(12345678901234567890,7),(2^64-1,2^63)].all fun w => (List.range 4).all fun coin =>
  let x := stacked (Fin.ofNat _ w.1) (Fin.ofNat _ w.2)
  acceptedNoCollision stackDecoder seeds HWide commit stackedReveal 2 (2^2) pass 96 64 (by decide) (x,coin) &&
  (deviceCalls stackDecoder seeds HWide pass (by decide) x).countP isLoad == 1 &&
  pairsNamed (posOf pass) (slotOf (R := 2) pass (show 0 < 2*2 by decide)) (fun _ => true)
    (stackDecoder.ends seeds HWide pass (by decide) x) == 2 &&
  shortPass stackDecoder seeds HWide 2 pass (by decide) (fun _ => true) 64 0 4 0 40 (x,coin) &&
  !early seeds (stackDecoder.ends seeds HWide pass (by decide) x) && !clash (seeds (R := 2))
-- What the decode of the credited pair returns varies with the word in slot 0, a word in use.
#guard stackDecoder.decodes pass (stacked 5 9).1 [0,0,0,0] 3 ≠ stackDecoder.decodes pass (stacked 6 9).1 [0,0,0,0] 3

/-! The stacker over two passes of Core's graph: the first writes the two blocks and reads them, the
    second reads them again. ONE strategy; the device of each pass carries nothing in and loads block
    1's encoding again: 64 bits loaded a pass for two credited pairs named, and the run is accepted
    on every pair of sample coins with no collision opened. -/

def twoStacked : List (List Event) := [pass,[.read,.read]]
def seedsOf (p : Nat) (i : Fin 2) : Fin 4 := Fin.ofNat 4 (2 * p + i.val)

/-- The two passes of the stacker's execution, with their sample coins. -/
def stackedPasses (w0 w1 : Wide) (c0 c1 : Nat) : List (Stage 2 2 2 4 (2^64) 65521 1 (2*2) 0 64) :=
  [⟨stackDecoderOn (seedsOf 0),seedsOf 0,(stackedOn (seedsOf 0) w0 w1).2,c0,stackedReveal⟩,
   ⟨stackDecoderOn (seedsOf 1),seedsOf 1,(stackedOn (seedsOf 1) w0 w1).2,c1,stackedReveal⟩]

#guard (List.range 2).map (upTo twoStacked) = [pass,pass]
#guard [(0,1),(12345678901234567890,7),(2^64-1,2^63)].all fun w => (List.range 4).all fun c0 => (List.range 4).all fun c1 =>
  let w0 : Wide := Fin.ofNat _ w.1
  let w1 : Wide := Fin.ofNat _ w.2
  let M := (stacked w0 w1).1
  let sts := stackedPasses w0 w1 c0 c1
  runAccepted M HWide commit 2 (2^2) twoStacked sts 96 64 (by decide) &&
  (List.range 2).all fun p => sts[p]?.all fun st =>
    !opensCollision M HWide commit twoStacked sts 96 64 (by decide) p st &&
    (deviceCalls st.dev st.z HWide (upTo twoStacked p) (by decide) (M,st.v)).countP isLoad == 1 &&
    pairsNamed (posOf (upTo twoStacked p)) (slotOf (R := 2) (upTo twoStacked p) (show 0 < 2*2 by decide)) (fun _ => true)
      (st.dev.ends st.z HWide (upTo twoStacked p) (by decide) (M,st.v)) == 2 &&
    loadsFew st.dev st.z HWide (upTo twoStacked p) (by decide) (fun _ => true) 64 0 4 0 40 (M,st.v) &&
    !early st.z (st.dev.ends st.z HWide (upTo twoStacked p) (by decide) (M,st.v)) && !clash st.z


/-! A young pair: decoded, not credited. The credit is every pair but slot 3, so the stacker's decode
    of slot 3 is of a young pair, whose data varies with the word in slot 0 (`fixed` is not asked of
    it), and the writer's data there is a word (`YoungWriter`). Charged as the headline charges it, the
    stacker is not short: one credited pair named, 64 bits loaded, above the 64 − (4·(2+1) + 40) = 12
    bits of the threshold at Y = 1. An honest device that loads both encodings and decodes the young
    pair is accepted too, with 128 bits loaded. -/

def notThree (σ : Fin (2*2)) : Bool := σ.val != 3

theorem stacker_writer (family : List (Fin (2*2) → Wide)) : YoungWriter stackDecoder pass family notThree 64 := by
  intro σ mem c
  have : σ = 3 := by simpa [stackDecoder,stackDecoderOn] using mem
  subst this
  have o : origin pass ((3 : Fin (2*2)).val % 2) = 1 := by decide
  exact .inr fun M _ => ⟨((M 0).val,salt 1),by simp [stackDecoder,stackDecoderOn,o],(M 0).isLt⟩

#guard [(0,1),(1,0),(12345678901234567890,7),(2^64-1,2^63)].all fun w => (List.range 4).all fun coin =>
  let x := stacked (Fin.ofNat _ w.1) (Fin.ofNat _ w.2)
  acceptedNoCollision stackDecoder seeds HWide commit stackedReveal 2 (2^2) pass 96 64 (by decide) (x,coin) &&
  stackDecoder.young pass [x.1] notThree 3 &&
  pairsNamed (posOf pass) (slotOf (R := 2) pass (show 0 < 2*2 by decide)) notThree
    (stackDecoder.ends seeds HWide pass (by decide) x) == 1 &&
  !shortPass stackDecoder seeds HWide 2 pass (by decide) notThree 64 0 4 0 40 (x,coin)

/-- The honest device with a young pair: its writer's data are its own, it loads slot 0 and slot 3,
    decodes slot 3 and answers both reads from what it loaded. -/
def youngHonest : Device (2*2) 2 2 (2^64) 65521 1 (2*2) 0 64 where
  held _ := 0
  load M σ := M σ
  part E _ := E
  next _ had _ :=
    let E0 : Wide := (had.answers[0]?).getD 0
    let E1 : Wide := (had.answers[1]?).getD 0
    match had.sent.length, had.answers.length, had.decoded.length, had.hashed.length with
    | 4, 0, _, _ => .inl (.inl 0)
    | 4, 1, _, _ => .inl (.inl 3)
    | 4, _, 0, _ => .inl (.inr (.inr (3,E1)))
    | 4, _, _, _ => .inr (.inr 0)
    | 5, _, _, 0 => .inr (.inl (seeds 0,E0))
    | 5, _, _, _ => .inr (.inr ((had.hashed[0]?.map (·.2.val)).getD 0))
    | 6, _, _, _ => .inr (.inr 1)
    | 7, _, _, 1 => .inr (.inl (seeds 1,E1))
    | 7, _, _, _ => .inr (.inr ((had.hashed[1]?.map (·.2.val)).getD 0))
    | _, _, _, _ => .inr (.inr 0)
  steps := 14
  prior _ u := some (data u,salt u)
  opens := [3]

def honestReveal (x : Oracles (2*2) (2^64) 2 65521) (coin : Nat) : List Nat :=
  (uniform 2 coin 2).flatMap fun r => if r = 0 then [data 0,salt 0,(x.1 0).val] else [data 1,salt 1,(x.1 3).val]

#guard [(0,1),(1,0),(12345678901234567890,7),(2^64-1,2^63)].all fun w => (List.range 4).all fun coin =>
  let x := stacked (Fin.ofNat _ w.1) (Fin.ofNat _ w.2)
  acceptedNoCollision youngHonest seeds HWide commit honestReveal 2 (2^2) pass 96 64 (by decide) (x,coin) &&
  youngHonest.young pass [x.1] notThree 3 &&
  (deviceCalls youngHonest seeds HWide pass (by decide) x).countP isLoad == 2 &&
  !shortPass youngHonest seeds HWide 2 pass (by decide) notThree 64 0 4 0 40 (x,coin)

/-! A young pair whose data is wider than a block: why `YoungWriter` asks for K-bit data. Three blocks
    are written; the reads name blocks 0 and 1 (slots 0 and 4), both credited; slot 8, block 2's pair,
    is of `opens` and not credited. Its writer's data is block 0's encoding plus 2^64 times block 1's: it
    varies only with words under keys drawn before its own, as `Causal` allows, and no credited pair is
    decoded, so `fixed` holds. A device that carries nothing loads slot 8 (64 bits), decodes it and
    answers both reads: accepted on every sample coin, with 64 bits loaded for two credited pairs, under
    the headline's threshold of 2·64 − (4·(2+1) + 40) = 76 bits at Y = 1, on executions whose three
    words are any words. What fails is the K-bit half of `YoungWriter` alone (`wide_not_writer`). -/

def wide3 : List Event := [.write 0,.write 1,.write 2,.read,.read]

def wideOn (w0 w1 w2 : Wide) : Oracles (3*3) (2^64) 2 65521 :=
  (fun σ => if σ = 0 then w0 else if σ = 4 then w1 else if σ = 8 then w2 else 0,
   fun r => HWide (seeds r,if r = 1 then w1 else w0))

/-- The wide writer's device: its writer's data for block 2 is the two credited encodings at once. -/
def wideDecoder : Device (3*3) 2 2 (2^64) 65521 1 (3*3) 0 64 where
  held _ := 0
  load M σ := M σ
  part E _ := E
  next _ had _ :=
    let E8 : Wide := (had.answers[0]?).getD 0
    let B : Nat := (had.decoded[0]?.map (·.2)).getD 0
    match had.sent.length, had.answers.length, had.decoded.length, had.hashed.length with
    | 6, 0, _, _ => .inl (.inl 8)
    | 6, _, 0, _ => .inl (.inr (.inr (8,E8)))
    | 6, _, _, _ => .inr (.inr 0)
    | 7, _, _, 0 => .inr (.inl (seeds 0,Fin.ofNat _ (B % 2^64)))
    | 7, _, _, _ => .inr (.inr ((had.hashed[0]?.map (·.2.val)).getD 0))
    | 8, _, _, _ => .inr (.inr 1)
    | 9, _, _, 1 => .inr (.inl (seeds 1,Fin.ofNat _ (B / 2^64)))
    | 9, _, _, _ => .inr (.inr ((had.hashed[1]?.map (·.2.val)).getD 0))
    | _, _, _, _ => .inr (.inr 0)
  steps := 14
  prior M u := if u < 2 then some (data u,salt u) else some ((M 0).val + 2^64 * (M 4).val,salt 2)
  opens := [8]

def wideReveal (x : Oracles (3*3) (2^64) 2 65521) (coin : Nat) : List Nat :=
  (uniform 2 coin 2).flatMap fun r => if r = 0 then [data 0,salt 0,(x.1 0).val] else [data 1,salt 1,(x.1 4).val]

def notEight (σ : Fin (3*3)) : Bool := σ.val != 8

#guard [(0,1,2),(1,0,5),(12345678901234567890,7,9),(2^64-1,2^63,1)].all fun w => (List.range 4).all fun coin =>
  let x := wideOn (Fin.ofNat _ w.1) (Fin.ofNat _ w.2.1) (Fin.ofNat _ w.2.2)
  acceptedNoCollision wideDecoder seeds HWide commit wideReveal 2 (2^2) wide3 96 64 (by decide) (x,coin) &&
  (deviceCalls wideDecoder seeds HWide wide3 (by decide) x).countP isLoad == 1 &&
  wideDecoder.young wide3 [x.1] notEight 8 &&
  pairsNamed (posOf wide3) (slotOf (R := 2) wide3 (show 0 < 3*3 by decide)) notEight
    (wideDecoder.ends seeds HWide wide3 (by decide) x) == 2 &&
  shortPass wideDecoder seeds HWide 2 wide3 (by decide) notEight 64 0 4 0 40 (x,coin) &&
  !early seeds (wideDecoder.ends seeds HWide wide3 (by decide) x) && !clash (seeds (R := 2))

/-- **The wide writer is not a `YoungWriter`**, on any family holding a memory with a nonzero word in
    slot 4; everything else the headline asks of a pass holds of it (evaluated above). -/
theorem wide_not_writer (family : List (Fin (3*3) → Wide)) (M : Fin (3*3) → Wide) (m : M ∈ family)
    (nz : (M 4).val ≠ 0) : ¬ YoungWriter wideDecoder wide3 family notEight 64 := by
  intro w
  have o : origin wide3 ((8 : Fin (3*3)).val % 3) = 2 := by decide
  rcases w 8 (by decide) (by decide) with none | all
  · have := none M m
    simp [wideDecoder,o] at this
  · obtain ⟨p,hp,lt⟩ := all M m
    simp only [wideDecoder,o,Nat.lt_irrefl,↓reduceIte,Option.some.injEq] at hp
    subst hp
    have : 2^64 ≤ 2^64 * (M 4).val := Nat.le_mul_of_pos_right _ (Nat.pos_of_ne_zero nz)
    simp at lt
    omega

end Constructions.ForcedReads.Toy
namespace Constructions.ForcedReads.Toy
open Verity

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

end Constructions.ForcedReads.Toy
