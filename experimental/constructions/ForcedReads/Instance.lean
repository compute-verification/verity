import constructions.ForcedReads.Headline

/-! Runs by evaluation: blocks under the toy codec and H, and devices, each run as the strategy it
    induces on Core's graph. A pass; a re-key between two reads of a block; reads in an order with a
    repeat. Devices that hold, load or recompute the encodings are accepted on every sample coin;
    devices that do less are accepted only on the coins that miss what they lack. -/
set_option autoImplicit false
namespace Verity.ForcedReads.Toy
open Rounds.Execution

def data (j : Nat) : Nat := 100 + 7 * j
def salt (j : Nat) : Nat := 5 + j

variable {R : Nat} [NeZero R]

/-- The execution: the encoding each read is of (its block's data under the toy codec at the read's
    key) and H at every read, the toy stand-in. -/
def H (w : Fin R × Fin 256) : Fin 65521 := ⟨hash w.1 w.2,Nat.mod_lt _ (by decide)⟩
def memory (events : List Event) (blk : Nat → Nat) : Fin R → Fin 256 := fun r =>
  ⟨(sloth 2).encode (firstUnder events blk R (blk r) (keyUnder events blk r)) (data (blk r)) % 256,
    Nat.mod_lt _ (by decide)⟩
def execution (events : List Event) (blk : Nat → Nat) : Oracles R 256 65521 :=
  (memory events blk,fun r => H (r,memory events blk r))

/-- The openings of the two sampled reads, from the whole memory: what the audit's prover sends. -/
def reveal (blk : Nat → Nat) (w : Oracles R 256 65521) (coin : Nat) : List Nat :=
  (uniform 2 coin R).flatMap fun r => [data (blk r),salt (blk r),(w.1 (Fin.ofNat R r)).val]

abbrev Has (R : Nat) := Had (2^8) (Fin R × Fin 256) 65521

/-- Hash the given word, for the read whose number is the number of words hashed so far. -/
def hashNext (had : Has R) (word : Nat) : Asked R R 1 256 :=
  .inr (Fin.ofNat R had.2.length,⟨word % 256,Nat.mod_lt _ (by decide)⟩)

/-- A device from what it holds, its calls and their number: a load brings the encoding of one read
    (8 bits), a forward call recomputes one, and read r is answered with the r-th digest got from H. -/
def device {space : Nat} (held : (Fin R → Fin 256) → Fin (2^space)) (ask : Fin (2^space) → Has R → Asked R R 1 256)
    (calls : Nat) : Device R 256 65521 1 R space 8 :=
  ⟨held,fun E r => E r,fun E _ => E,ask,fun _ had r => (had.2[r.val]?.map Prod.snd).getD ⟨0,by decide⟩,calls⟩

/-- Whether the run of the strategy the device induces is accepted with no collision opened, and the
    device's loads and forward calls. Two reads are sampled. -/
def run {space : Nat} (events : List Event) (blk : Nat → Nat) (held : (Fin R → Fin 256) → Fin (2^space))
    (ask : Fin (2^space) → Has R → Asked R R 1 256) (t coin : Nat) : Bool × Nat × Nat :=
  (acceptedNoCollision (device held ask t) H data salt commit (reveal blk) 2 events blk R 64 64
      (execution events blk,coin),
    (deviceCalls (device held ask t) H (execution events blk)).countP isLoad,
    (deviceCalls (device held ask t) H (execution events blk)).countP isForward)

/-- Holds nothing; loads every read's encoding (or recomputes it with a forward call), then hashes them. -/
def loader (forward : Bool) (_ : Fin (2^0)) (had : Has R) : Asked R R 1 256 :=
  if h : had.1.length < R then .inl (if forward then .inr (⟨had.1.length,h⟩,0) else .inl ⟨had.1.length,h⟩)
  else hashNext had (had.1[had.2.length]?.map Fin.val |>.getD 0)

/-! A pass: two blocks written, each read once. B = 16 bits of encodings. -/

def pass : List Event := [.write 0,.write 1,.read,.read]

-- Accepted on every sample coin: 16 bits held; or 16 bits loaded; or 16 bits of forward answers (b·F = 8·2).
#guard run (R := 2) (space := 16) pass id (fun E => ⟨((E 0).val + 256 * (E 1).val) % 2^16,Nat.mod_lt _ (by decide)⟩)
  (fun held had => hashNext had (held.val / 256^had.2.length)) 2 0 = (true,0,0)
#guard (List.range 4).all fun coin => run (R := 2) pass id (fun _ => 0) (loader false) 4 coin = (true,2,0)
#guard (List.range 4).all fun coin => run (R := 2) pass id (fun _ => 0) (loader true) 4 coin = (true,0,2)
-- Fewer bits. Holding nothing and calling nothing: rejected on every coin. Holding block 0's encoding
-- only (8 bits) and guessing read 1: accepted only on the coin that samples read 0 twice, a share
-- (1 − 1/2)^2 of the coins (e = 0).
#guard (List.range 4).all fun coin => run (R := 2) (space := 0) pass id (fun _ => 0) (fun _ had => hashNext had 0) 0 coin = (false,0,0)
#guard (List.range 4).map (fun coin => (run (R := 2) (space := 8) pass id (fun E => E 0)
  (fun held had => hashNext had held.val) 1 coin).1) = [true,false,false,false]

/-! Across a re-key: both blocks read, block 1 re-keyed and read again. The three reads are under three
    keys, so they are of three encodings, 24 bits: a re-keyed block read again forces more. -/

def rekeyed : List Event := [.write 0,.write 1,.read,.read,.rekey 1,.read]
def twice (r : Nat) : Nat := if r = 0 then 0 else 1

#guard (List.range 3).map (keyUnder rekeyed twice) = [0,1,2]
-- Holding nothing and loading the three encodings: accepted on all 9 sample coins.
#guard (List.range 9).all fun coin => run (R := 3) rekeyed twice (fun _ => 0) (loader false) 6 coin = (true,3,0)
-- Loading the two first encodings only and answering the re-keyed block's second read with its old
-- encoding: accepted only on the 4 coins of 9 that never sample that read, (1 − 1/3)^2.
#guard ((List.range 9).filter fun coin => (run (R := 3) (space := 0) rekeyed twice (fun _ => 0)
  (fun _ had => if h : had.1.length < 2 then .inl (.inl ⟨had.1.length,by omega⟩)
    else hashNext had (had.1[had.2.length % 2]?.map Fin.val |>.getD 0)) 5 coin).1).length = 4

/-! Reads in an order the prover picks: two blocks written, three reads, of blocks 1, 0, 1. The two
    reads of block 1 are under one key, so of one encoding: 16 bits. -/

def repeated : List Event := [.write 0,.write 1,.read,.read,.read]
def order (r : Nat) : Nat := if r = 1 then 0 else 1

#guard (List.range 3).map (keyUnder repeated order) = [1,0,1]
#guard decide (Agrees repeated order (memory (R := 3) repeated order))
-- Holding nothing and loading the encodings the reads are of: accepted on all 9 sample coins.
#guard (List.range 9).all fun coin => run (R := 3) repeated order (fun _ => 0) (loader false) 6 coin = (true,3,0)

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
