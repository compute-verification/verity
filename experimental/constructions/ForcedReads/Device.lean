import constructions.ForcedReads.Scripted
import constructions.ForcedReads.Encoding

/-! The staged device as a prover of Core's graph, for any declared events.

    A device (any functions: what it holds, and each step from what it has) induces a `Strategy` on
    one execution's memory and H: the blocks its reads name and its digests are the words it sent; the
    data and salts it commits to are its writer's, fixed before the pass, or the words it sent. The join: if the run is accepted and no collision is opened, every
    sampled read carries the right digest. -/
set_option autoImplicit false
namespace Verity.ForcedReads
open Rounds Rounds.Execution Verity.PoUS

/-! The device. -/

/-- A step of the device: a load, a forward call on a part of a slot's encoding, a decode call of a slot
    and a word, H at a seed and a word, or the next word it puts out. -/
abbrev Asked (Load m k Z Q : Nat) := Step (Fin Load ⊕ (Fin m × Fin k) ⊕ (Fin m × Fin Q)) Z Q

def isLoad {Load m k Z Q : Nat} : Asked Load m k Z Q → Bool
  | .inl (.inl _) => true
  | _ => false

def isForward {Load m k Z Q : Nat} : Asked Load m k Z Q → Bool
  | .inl (.inr (.inl _)) => true
  | _ => false

/-- The decode call a call is, if it is one. -/
def decodeOf {Load m k Q : Nat} : Fin Load ⊕ (Fin m × Fin k) ⊕ (Fin m × Fin Q) → Option (Fin m × Fin Q)
  | .inr (.inr c) => some c
  | _ => none

/-- The number of keys drawn when the device has put out ℓ words: a write's key follows its two
    words; a re-key's is counted as soon as the words before it are out. -/
def keysBy : List Event → Nat → Nat
  | [], _ => 0
  | .write _ :: es, ℓ => if 2 ≤ ℓ then keysBy es (ℓ-2) + 1 else 0
  | .rekey _ :: es, ℓ => keysBy es ℓ + 1
  | .read :: es, ℓ => if 2 ≤ ℓ then keysBy es (ℓ-2) else 0

/-- The permutation that exchanges two words. -/
def swap (a b x : Nat) : Nat := if x = a then b else if x = b then a else x

theorem swap_swap (a b x : Nat) : swap a b (swap a b x) = x := by
  unfold swap; repeat' split
  all_goals simp_all

/-- The words opened hold a collision of the commitment with the data a read is under: a data word
    other than that data and a salt that commit to its commitment. -/
def collides (data salt : Nat → Nat) (commit : Nat → Nat → Nat) (R : Nat) (ws : List Nat) : Bool :=
  (List.range R).any fun i => ws.any fun B => ws.any fun s =>
    B != data i && commit B s == commit (data i) (salt i)

/-- A staged device and its writer: any functions. The writer (`prior`) is the prover at the time of a
    write made before the pass: the data and salt of the write that drew key number u, any function of
    the memory; none for a write the device makes in the pass, whose data and salt are the device's
    words. The device holds `held M`, one of 2^space values, when the pass starts. Then it takes `steps`
    steps, each chosen from what it has then and the seeds of the reads it has named (`next`): a load,
    which brings b bits, any function of the whole memory; a forward call, which recomputes a part of
    an encoding; a decode call of one of the pairs `opens` and a word, answered with the pair's data
    if its key is drawn and the word is the pair's, and by `away`, fixed outside every count, if not;
    H at any seed and word; or the next word it puts out, in the events' order: a write's data and
    then its salt, a read's block and then its digest. -/
structure Device (m R Z Q D k Load space b : Nat) where
  held : (Fin m → Fin Q) → Fin (2^space)
  load : (Fin m → Fin Q) → Fin Load → Fin (2^b)
  part : Fin Q → Fin k → Fin (2^b)
  next : Fin (2^space) → Had (2^b) R Z Q D → List (Fin Z) → Asked Load m k Z Q
  steps : Nat
  prior : (Fin m → Fin Q) → Nat → Option (Nat × Nat) := fun _ _ => none
  opens : List (Fin m) := []
  away : Fin m × Fin Q → Nat := fun _ => 0

section
variable {N n R Z Q D k Load space b : Nat}
variable (dev : Device (N*n) R Z Q D k Load space b) (z : Fin R → Fin Z) (H0 : Fin Z × Fin Q → Fin D)
  (commit : Nat → Nat → Nat) (reveal : Oracles (N*n) Q R D → Nat → List Nat)
  (samples coins : Nat) (events : List Event) (C O : Nat) (slots : 0 < N*n)

/-- What the memory tells a call: a load's b bits or a forward call's part. The device learns of the
    memory by these and by decode calls alone: a hardware hypothesis, and the only one. -/
def Device.tells (M : Fin (N*n) → Fin Q) : Fin Load ⊕ (Fin (N*n) × Fin k) ⊕ (Fin (N*n) × Fin Q) → Fin (2^b) :=
  Sum.elim (dev.load M) (Sum.elim (fun c => dev.part (M c.1) c.2) fun _ => ⟨0,Nat.pow_pos (by decide)⟩)

/-- The data and the salt of the write that drew key number u, when the words `sent` are out: the
    writer's, or else the device's own words. -/
def Device.dataWord (M : Fin (N*n) → Fin Q) (sent : List Nat) (u : Nat) : Nat :=
  match dev.prior M u with
  | some p => p.1
  | none => sent.getD (writeAt events u) 0
def Device.saltWord (M : Fin (N*n) → Fin Q) (sent : List Nat) (u : Nat) : Nat :=
  match dev.prior M u with
  | some p => p.2
  | none => sent.getD (writeAt events u + 1) 0

/-- What a decode of slot σ returns when the words `sent` are out: the data of the write the slot's
    key is a key of, for a pair of `opens` whose key is drawn; none otherwise. -/
def Device.decodes (M : Fin (N*n) → Fin Q) (sent : List Nat) (σ : Fin (N*n)) : Option Nat :=
  if σ ∈ dev.opens ∧ σ.val % n < keysBy events sent.length then
    some (dev.dataWord events M sent (origin events (σ.val % n))) else none

/-- The decode oracle of an execution. -/
def Device.decs (M : Fin (N*n) → Fin Q) :
    List Nat → Fin Load ⊕ (Fin (N*n) × Fin k) ⊕ (Fin (N*n) × Fin Q) → Option ((Nat × Fin Q) × Nat) :=
  decAt decodeOf (dev.decodes events M) dev.away M

/-- The slot read i names when the device sends the word j for its block: block j mod N under the
    key it is under then, by the declared events. -/
def slotOf (i : Fin R) (j : Nat) : Fin (N*n) :=
  ⟨slotWord N n j (keyUnder events (fun _ => j % N) i.val),slotWord_lt slots _ _⟩

/-- Where read i's block is among the words the device puts out. -/
def posOf (i : Fin R) : Nat := readAt events i.val

/-- What the device has after its steps on an execution. -/
def Device.ends (x : Oracles (N*n) Q R D) : Had (2^b) R Z Q D :=
  endState (posOf events) (slotOf events slots) dev.held dev.tells (dev.decs events) z H0 dev.next dev.steps x

/-- The device's steps on an execution, in order. -/
def deviceCalls (x : Oracles (N*n) Q R D) : List (Asked Load (N*n) k Z Q) :=
  calls (fun g => dev.next (dev.held x.1) g (seen (posOf events) z g.sent.length)) (dev.tells x.1)
    (hashAt (posOf events) (slotOf events slots) x z H0) (dev.decs events x.1) dev.steps {}

/-- The device's digest for read i is the right one: H of the encoding read i is of. -/
def Device.right (x : Oracles (N*n) Q R D) (i : Fin R) : Bool :=
  digestRight (posOf events) (slotOf events slots) dev.held dev.tells (dev.decs events) z H0 dev.next dev.steps x i

/-- The block read r names and the digest sent for it: the words the device put out, on the wire. -/
def named (x : Oracles (N*n) Q R D) (r : Nat) : Nat := (dev.ends z H0 events slots x).sent.getD (readAt events r) 0 % N
def sent (x : Oracles (N*n) Q R D) (r : Nat) : Nat := (dev.ends z H0 events slots x).sent.getD (readAt events r + 1) 0 % D

/-- The data and the salt of the write that drew key number u: the writer's, or the words the device
    put out, any function of what it had then. -/
def dataAt (x : Oracles (N*n) Q R D) (u : Nat) : Nat := dev.dataWord events x.1 (dev.ends z H0 events slots x).sent u
def saltAt (x : Oracles (N*n) Q R D) (u : Nat) : Nat := dev.saltWord events x.1 (dev.ends z H0 events slots x).sent u

/-- The key read i is under, and the data and salt it is under: those of the write its key is a key of. -/
def keyRead (x : Oracles (N*n) Q R D) (i : Nat) : Nat := keyUnder events (named dev z H0 events slots x) i
def dataOf (x : Oracles (N*n) Q R D) (i : Nat) : Nat := dataAt dev z H0 events slots x (origin events (keyRead dev z H0 events slots x i))
def saltOf (x : Oracles (N*n) Q R D) (i : Nat) : Nat := saltAt dev z H0 events slots x (origin events (keyRead dev z H0 events slots x i))

/-- Read r's seed, as a word. -/
def seedOf (r : Nat) : Nat := if h : r < R then (z ⟨r,h⟩).val else 0

/-- H as the verifier checks with it in an execution: at the seed of a read i, the digest v i at the
    word of the slot read i names and H0 elsewhere; at any other seed, H0. -/
def hashOf (x : Oracles (N*n) Q R D) (c : Fin Z × Fin Q) : Fin D :=
  match (List.finRange R).find? fun i => z i == c.1 with
  | some i => if c.2 = x.1 ((dev.ends z H0 events slots x).slot (posOf events) (slotOf events slots) i) then x.2 i else H0 c
  | none => H0 c

/-- **The scheme of an execution**: what the verifier checks with. H is `hashOf`. The codec at the
    key of a slot is a permutation that carries the data the device committed to, at the write the
    slot's key is a key of, to the memory's word there (the one point of the key's permutation that
    the check touches; a transposition holds the rest). -/
def schemeOf (W : Widths) (x : Oracles (N*n) Q R D) : Scheme where
  codec :=
    { encode := fun σ B => if h : σ < N*n then swap (dataAt dev z H0 events slots x (origin events (σ % n))) (x.1 ⟨σ,h⟩) B else B
      decode := fun σ E => if h : σ < N*n then swap (dataAt dev z H0 events slots x (origin events (σ % n))) (x.1 ⟨σ,h⟩) E else E
      decode_encode := fun σ B => by split <;> simp [swap_swap]
      encode_decode := fun σ E => by split <;> simp [swap_swap] }
  hash s w := if h : s < Z ∧ w < Q then (hashOf dev z H0 events slots x (⟨s,h.1⟩,⟨w,h.2⟩)).val else 0
  commit := commit
  sample := uniform samples
  widths := W

/-- **The strategy a staged device induces** on an execution's memory and H: at each write it commits, in C
    bits, to the data and salt the device put out; at read r it names the block and answers with the digest that the device
    sent, each chosen from what the device had then; and after the sample coin it sends any words
    (`reveal`, any function of the execution and the coin), O bits each. -/
def induced (x : Oracles (N*n) Q R D) : Strategy :=
  scripted (widths (wire N (N*n) Z D C O coins) events)
    (nextMessage (fun u => cut C commit (dataAt dev z H0 events slots x u) (saltAt dev z H0 events slots x u))
      (sent dev z H0 events slots x) (named dev z H0 events slots x) (fun coin => (reveal x coin).map (· % 2^O)) events 0 0)

/-- The verifier's coins in an execution: each key (its slot's word), each read's seed, then the
    sample coin. -/
def coinsOf (x : Oracles (N*n) Q R D) (coin i : Nat) : Nat :=
  (coinWords (slotWord N n) (named dev z H0 events slots x) (seedOf z) events ([],[]) ++ [coin]).getD i 0

/-- **The run is accepted and no collision is opened.** Core's graph for the declared events, run
    against the strategy the device induces on the execution x = ((M, v), coin), under the execution's
    coins and with the execution's scheme, gives the verdict accept; and the words opened hold no
    collision of the commitment. -/
def acceptedNoCollision (x : Oracles (N*n) Q R D × Nat) : Bool :=
  decide (verdict (schemeOf dev z H0 (cut C commit) samples events slots (wire N (N*n) Z D C O coins) x.1) events
      (induced dev z H0 commit reveal coins events C O slots x.1)
      (coinsOf dev z H0 events slots x.1 x.2) = some [true]) &&
    !collides (dataOf dev z H0 events slots x.1) (saltOf dev z H0 events slots x.1) (cut C commit) R
      ((reveal x.1 x.2).map (· % 2^O))

/-- **The join.** If the run of the induced strategy is accepted and no collision is opened, every
    sampled read carries the device's digest, and that digest is H of the encoding of the slot the
    read names. ONE execution, its coin below `coins`, the reads' seeds distinct. No assumption: the
    events have R reads and at most n writes and re-keys; the wire carries every value at `wire`'s
    widths; the break returned is the collision. -/
theorem join (reads : events.count .read = R) (room : keyCount events ≤ n) (distinct : Function.Injective z)
    (x : Oracles (N*n) Q R D × Nat)
    (below : x.2 < coins) (ok : acceptedNoCollision dev z H0 commit reveal samples coins events C O slots x = true)
    (i : Fin R) (mem : i.val ∈ uniform samples x.2 R) :
    dev.right z H0 events slots x.1 i = true := by
  simp only [acceptedNoCollision,Bool.and_eq_true,decide_eq_true_eq,Bool.not_eq_true'] at ok
  obtain ⟨run,free⟩ := ok
  have pN : 0 < N := Nat.pos_of_ne_zero fun h => by simp [h] at slots
  have pn : 0 < n := Nat.pos_of_ne_zero fun h => by simp [h] at slots
  have pD : 0 < D := (x.1.2 i).pos
  have follows := follows_events (W := wire N (N*n) Z D C O coins) (R := R)
    (fun u => cut C commit (dataAt dev z H0 events slots x.1 u) (saltAt dev z H0 events slots x.1 u)) (slotWord N n)
    (sent dev z H0 events slots x.1) (named dev z H0 events slots x.1) (seedOf z)
    _ (coinsOf dev z H0 events slots x.1 x.2) (fun coin => (reveal x.1 coin).map (· % 2^O)) x.2
    (fun u => fits_cut C [commit _ _]) (fun j k => fits_width (slotWord_lt slots j k))
    (fun r _ => fits_width (Nat.mod_lt _ pN)) (fun r lt => fits_width (by simp [seedOf,lt]))
    (fun r => fits_width (Nat.mod_lt _ pD))
    (fits_width below) (fits_cut O _) events ([],[]) [] 0 (fun _ => rfl) (fun i => by simp [coinsOf])
    (by simp [reads])
  have acc := scripted_accepted _ _ _ _ _ follows run
  obtain ⟨v,coin,ws,parsed,opens⟩ := accepts_opened _ _ _ acc
  obtain ⟨rest,seenReads⟩ := view_script _ _ _ (named dev z H0 events slots x.1) (seedOf z) _ events ([],[]) [] {} v _ rfl
    (by simp) (by simp) (by simp [scriptReads]) parsed
  cases rest
  have len : (events.foldl (track (named dev z H0 events slots x.1)) ([],[])).2.length = R := by
    rw [length_tracked]; simpa using reads
  rw [seenReads,scriptReads,List.length_mapIdx,len] at opens
  obtain ⟨r,B,s,E,at_,checks,memB,memS⟩ := opened_checks _ _ _ _ opens i.val mem
  have under : (events.foldl (track (named dev z H0 events slots x.1)) ([],[])).2[i.val]? =
      some (keyUnder events (named dev z H0 events slots x.1) i.val) := by
    unfold keyUnder
    rw [List.getElem?_eq_getElem (by rw [len]; exact i.is_lt)]; rfl
  simp only [List.getElem?_mapIdx,under,Option.map_some,Option.some.injEq] at at_
  subst at_
  obtain ⟨⟨cm,h⟩,-⟩ := (Read.checks_iff _ _ _ _ _).mp checks
  by_cases e : B = dataOf dev z H0 events slots x.1 i.val
  · subst e
    have key : keyUnder events (named dev z H0 events slots x.1) i.val =
        keyUnder events (fun _ => named dev z H0 events slots x.1 i.val) i.val := keyUnder_congr _ _ _ _ rfl
    have slot : (dev.ends z H0 events slots x.1).slot (posOf events) (slotOf events slots) i =
        ⟨slotWord N n (named dev z H0 events slots x.1 i.val) (keyUnder events (named dev z H0 events slots x.1) i.val),
          slotWord_lt slots _ _⟩ := by
      apply Fin.ext
      simp only [Had.slot,slotOf,posOf,key,named,slotWord,Nat.mod_mod]
    have keyMod : slotWord N n (named dev z H0 events slots x.1 i.val)
        (keyUnder events (named dev z H0 events slots x.1) i.val) % n =
        keyUnder events (named dev z H0 events slots x.1) i.val := by
      have := keyUnder_lt events (named dev z H0 events slots x.1) i.val pn room
      unfold slotWord
      rw [Nat.mul_add_mod_self_right,Nat.mod_mod,Nat.mod_eq_of_lt this]
    have first : (List.finRange R).find? (fun i' => z i' == z i) = some i := by
      cases f : (List.finRange R).find? (fun i' => z i' == z i) with
      | none => exact absurd (by simp) (List.find?_eq_none.mp f i (List.mem_finRange i))
      | some i' =>
        have := List.find?_some f
        rw [distinct (beq_iff_eq.mp this)]
    simp only [schemeOf,hashOf,seedOf,slotWord_lt slots,↓reduceDIte,keyMod,dataOf,keyRead,swap,↓reduceIte,i.is_lt,
      Fin.is_lt,and_self,Fin.eta,first,slot] at h
    simp only [Device.right,digestRight,decide_eq_true_eq]
    exact h
  · have : collides (dataOf dev z H0 events slots x.1) (saltOf dev z H0 events slots x.1) (cut C commit) R
        ((reveal x.1 x.2).map (· % 2^O)) = true := by
      simp only [collides,List.any_eq_true,Bool.and_eq_true,bne_iff_ne,beq_iff_eq]
      exact ⟨i.val,List.mem_range.mpr i.is_lt,B,memB,s,memS,e,cm.symm⟩
    rw [this] at free
    cases free

end

end Verity.ForcedReads
