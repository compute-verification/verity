import constructions.ForcedReads.Order

/-! A running instance of the joined statement: two blocks under the toy codec and H, and five devices,
    each run as the strategy it induces on Core's graph. -/
set_option autoImplicit false
namespace Verity.ForcedReads.Toy
open Rounds.Execution Ideal

def data (j : Nat) : Nat := 100 + 7 * j
def salt (j : Nat) : Nat := 5 + j

/-- The memory: each block's data under the toy codec at the block's key. -/
def memory : Fin 2 → Fin 256 := fun i => ⟨(sloth 2).encode i (data i) % 256,Nat.mod_lt _ (by decide)⟩

/-- H at every read: the toy stand-in. -/
def H (w : Fin 2 × Fin 256) : Fin 65521 := ⟨hash w.1 w.2,Nat.mod_lt _ (by decide)⟩

/-- The execution's memory and digests. -/
def pass : Pass 2 256 65521 := (memory,fun i => H (i,memory i))

/-- A load brings one block's encoding (8 bits); a forward call recomputes one. -/
def load (E : Fin 2 → Fin 256) (j : Fin 2) : Fin (2^8) := E j
def part (E : Fin 256) (_ : Fin 1) : Fin (2^8) := E

/-- The openings of the sampled reads, from the whole memory: what the audit's prover sends. -/
def reveal (w : Pass 2 256 65521) (coin : Nat) : List Nat :=
  (uniform 2 coin 2).flatMap fun i => [data i,salt i,(w.1 ⟨i % 2,Nat.mod_lt _ (by decide)⟩).val]

abbrev Has := Had (2^8) (Fin 2 × Fin 256) 65521
abbrev Call := Asked 2 2 1 256

/-- The digest a device answers read i with: the i-th it got from H, else a guess. -/
def digest (_ : Nat) (had : Has) (i : Fin 2) : Fin 65521 := (had.2[i.val]?.map Prod.snd).getD ⟨0,by decide⟩

/-- Hash, for read i = the number of words hashed so far, the given word. -/
def hashNext (had : Has) (word : Nat) : Call :=
  .inr (⟨had.2.length % 2,Nat.mod_lt _ (by decide)⟩,⟨word % 256,Nat.mod_lt _ (by decide)⟩)

/-- Whether the run of the strategy the device induces is accepted, and its loads and forward calls. -/
def run {space : Nat} (seen : (Fin 2 → Fin 256) → Fin (2^space)) (ask : Fin (2^space) → Has → Call) (t coin : Nat) :
    Bool × Nat × Nat :=
  (passes seen load part H ask (fun held => digest held.val) t data salt commit reveal 2 64 64 (pass,coin),
    (passCalls seen load part H ask t pass).countP isLoad,(passCalls seen load part H ask t pass).countP isForward)

/-- Holds both encodings (16 bits) and hashes them. -/
def holder : Bool × Nat × Nat := run (space := 16)
  (fun E => ⟨((E 0).val + 256 * (E 1).val) % 2^16,Nat.mod_lt _ (by decide)⟩)
  (fun held had => hashNext had (held.val / 256^had.2.length)) 2 0

/-- Holds nothing; loads both blocks, then hashes them. -/
def loader (coin : Nat) : Bool × Nat × Nat := run (space := 0) (fun _ => ⟨0,by decide⟩)
  (fun _ had => if h : had.1.length < 2 then .inl (.inl ⟨had.1.length,h⟩)
    else hashNext had (had.1[had.2.length]?.map Fin.val |>.getD 0)) 4 coin

/-- Holds nothing; recomputes both blocks with forward calls, then hashes them. -/
def forwarder (coin : Nat) : Bool × Nat × Nat := run (space := 0) (fun _ => ⟨0,by decide⟩)
  (fun _ had => if h : had.1.length < 2 then .inl (.inr (⟨had.1.length,h⟩,0))
    else hashNext had (had.1[had.2.length]?.map Fin.val |>.getD 0)) 4 coin

/-- Holds nothing, calls nothing, guesses. -/
def guesser (coin : Nat) : Bool × Nat × Nat := run (space := 0) (fun _ => ⟨0,by decide⟩)
  (fun _ had => hashNext had 0) 0 coin

/-- Holds block 0's encoding only (8 bits), hashes it, and guesses read 1. -/
def half (coin : Nat) : Bool × Nat × Nat := run (space := 8) (fun E => E 0) (fun held had => hashNext had held.val) 1 coin

-- The run itself: Core's graph against the induced strategy gives the verdict accept. The wire's words
-- are 1 bit for an index, a key or a seed, 16 for a digest, 2 for the coin, 64 for a commitment or an opening.
#guard verdict (schemeOf H data (cut 64 commit) 2 (fun i => i) (wire 2 65521 64 64 (2^2)) pass) (passEvents 2)
  (induced (space := 0) (fun _ => ⟨0,by decide⟩) load part H
    (fun _ had => if h : had.1.length < 2 then .inl (.inl ⟨had.1.length,h⟩)
      else hashNext had (had.1[had.2.length]?.map Fin.val |>.getD 0))
    (fun held => digest held.val) 4 data salt commit reveal 2 64 64 pass) (coinsOf 2 3) = some [true]

-- B = 16 bits of encodings. Accepted on every sample coin: 16 bits held; or 16 bits loaded; or 16 bits
-- of forward answers (b·F = 8·2).
#guard holder = (true,0,0)
#guard (List.range 4).all fun coin => loader coin = (true,2,0)
#guard (List.range 4).all fun coin => forwarder coin = (true,0,2)
-- Fewer bits: rejected on every coin, or accepted only on the coin that samples read 0 twice, a share
-- (1 − 1/2)^2 of the coins (e = 0).
#guard (List.range 4).all fun coin => guesser coin = (false,0,0)
#guard (List.range 4).map (fun coin => (half coin).1) = [true,false,false,false]

/-! Across a re-key: both blocks read, block 1 re-keyed and read again. Three encodings, 24 bits. -/

def memory3 : Fin 3 → Fin 256 := fun r =>
  ⟨(sloth 2).encode r (data (blockOf 2 (fun _ => 1) r)) % 256,Nat.mod_lt _ (by decide)⟩

def H3 (w : Fin 3 × Fin 256) : Fin 65521 := ⟨hash w.1 w.2,Nat.mod_lt _ (by decide)⟩

def reveal3 (w : Pass 3 256 65521) (coin : Nat) : List Nat :=
  (uniform 2 coin 3).flatMap fun r =>
    [data (blockOf 2 (fun _ => 1) r),salt (blockOf 2 (fun _ => 1) r),(w.1 ⟨r % 3,Nat.mod_lt _ (by decide)⟩).val]

/-- A device run through both passes: accepted or not on the coin, with its loads. -/
def rerun {space : Nat} (seen : (Fin 3 → Fin 256) → Fin (2^space))
    (ask : Fin (2^space) → Had (2^8) (Fin 3 × Fin 256) 65521 → Asked 3 3 1 256) (t coin : Nat) : Bool × Nat :=
  (rekeyPasses (n := 2) (m := 1) seen (fun E j => E j) part H3 ask
      (fun _ had i => (had.2[i.val]?.map Prod.snd).getD ⟨0,by decide⟩) t data salt commit reveal3 2 (fun _ => 1) 64 64
      ((memory3,fun i => H3 (i,memory3 i)),coin),
    (passCalls seen (fun E j => E j) part H3 ask t (memory3,fun i => H3 (i,memory3 i))).countP isLoad)

def hash3 (had : Had (2^8) (Fin 3 × Fin 256) 65521) (word : Nat) : Asked 3 3 1 256 :=
  .inr (⟨had.2.length % 3,Nat.mod_lt _ (by decide)⟩,⟨word % 256,Nat.mod_lt _ (by decide)⟩)

-- Holding nothing and loading the three encodings (24 bits): accepted on all 9 sample coins.
#guard (List.range 9).all fun coin => rerun (space := 0) (fun _ => ⟨0,by decide⟩)
  (fun _ had => if h : had.1.length < 3 then .inl (.inl ⟨had.1.length,h⟩)
    else hash3 had (had.1[had.2.length]?.map Fin.val |>.getD 0)) 6 coin = (true,3)
-- Loading the two first encodings only and answering the re-keyed block's second read with its old
-- encoding: accepted only on the 4 coins of 9 that never sample that read, (1 − 1/3)^2.
#guard ((List.range 9).filter fun coin => (rerun (space := 0) (fun _ => ⟨0,by decide⟩)
  (fun _ had => if h : had.1.length < 2 then .inl (.inl ⟨had.1.length,by omega⟩)
    else hash3 had (had.1[had.2.length % 2]?.map Fin.val |>.getD 0)) 5 coin).1).length = 4

/-! Reads in an order the prover picks: two blocks written, three reads, of blocks 1, 0, 1. -/

def order (r : Nat) : Nat := if r = 1 then 0 else 1

/-- The encodings the three reads are of: two reads of block 1 are of one encoding. -/
def memoryO : Fin 3 → Fin 256 := fun r =>
  ⟨(sloth 2).encode (firstRead order 3 (order r)) (data (order r)) % 256,Nat.mod_lt _ (by decide)⟩

def revealO (w : Pass 3 256 65521) (coin : Nat) : List Nat :=
  (uniform 2 coin 3).flatMap fun r => [data (order r),salt (order r),(w.1 ⟨r % 3,Nat.mod_lt _ (by decide)⟩).val]

-- Holding nothing and loading the encodings the reads are of: accepted on all 9 sample coins.
#guard (List.range 9).all fun coin => orderPasses (R := 3) (space := 0) (fun _ => ⟨0,by decide⟩) (fun E j => E j) part H3
  (fun _ had => if h : had.1.length < 3 then .inl (.inl ⟨had.1.length,h⟩)
    else hash3 had (had.1[had.2.length]?.map Fin.val |>.getD 0))
  (fun _ had i => (had.2[i.val]?.map Prod.snd).getD ⟨0,by decide⟩) 6 data salt commit revealO 2 order 2 64 64
  ((memoryO,fun i => H3 (i,memoryO i)),coin)

end Verity.ForcedReads.Toy
