import constructions.ForcedReads.Declared
import constructions.ForcedReads.Digests

/-! The staged device, for any declared events.

    A device (any functions: what it holds, and each step from what it has) puts out, on one
    execution's memory and H, the blocks its reads name and its digests; the data and salts it commits
    to are its writer's, fixed before the pass, or the words it put out. `hashOf` is H as the verifier
    checks a pass with it. `Join` runs the devices of the passes as one prover on Core's graph. -/
set_option autoImplicit false
namespace Constructions.ForcedReads
open Verity Common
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

/-- **The finder among the words opened**, against the data and salt each read is under: the first data
    word other than a read's data, with a salt, that has its commitment. -/
def findOpenedBreak (data salt : Nat → Nat) (commit : Nat → Nat → Nat) (R : Nat) (ws : List Nat) :
    Option (Collision (Commits commit)) :=
  (List.range R).findSome? fun i => ws.findSome? fun B => ws.findSome? fun s => findOpeningBreak commit B s (data i) (salt i)

theorem findOpenedBreak_isSome {data salt : Nat → Nat} {commit : Nat → Nat → Nat} {R : Nat} {ws : List Nat} {i B s : Nat}
    (lt : i < R) (hB : B ∈ ws) (hs : s ∈ ws) (ne : B ≠ data i) (eq : commit B s = commit (data i) (salt i)) :
    (findOpenedBreak data salt commit R ws).isSome = true :=
  List.findSome?_isSome_iff.mpr ⟨i,List.mem_range.mpr lt,List.findSome?_isSome_iff.mpr ⟨B,hB,
    List.findSome?_isSome_iff.mpr ⟨s,hs,findOpeningBreak_isSome ne eq⟩⟩⟩

/-- The break the finder returns is two words opened and the data and salt a read is under. -/
theorem findOpenedBreak_mem {data salt : Nat → Nat} {commit : Nat → Nat → Nat} {R : Nat} {ws : List Nat}
    {c : Collision (Commits commit)} (h : findOpenedBreak data salt commit R ws = some c) :
    c.left ∈ ws ∧ c.leftOpening ∈ ws ∧ ∃ i < R, c.right = data i ∧ c.rightOpening = salt i := by
  obtain ⟨i,hi,h⟩ := List.exists_of_findSome?_eq_some h
  obtain ⟨B,hB,h⟩ := List.exists_of_findSome?_eq_some h
  obtain ⟨s,hs,h⟩ := List.exists_of_findSome?_eq_some h
  obtain ⟨rfl,rfl,r,o⟩ := findOpeningBreak_mem h
  exact ⟨hB,hs,i,List.mem_range.mp hi,r,o⟩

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
    writer's, or else the device's own words. A write carries one block, a word of the codec's domain:
    its data is read modulo Q, whatever word was put out for it. -/
def Device.dataWord (M : Fin (N*n) → Fin Q) (sent : List Nat) (u : Nat) : Nat :=
  (match dev.prior M u with
  | some p => p.1
  | none => sent.getD (writeAt events u) 0) % Q
def Device.saltWord (M : Fin (N*n) → Fin Q) (sent : List Nat) (u : Nat) : Nat :=
  match dev.prior M u with
  | some p => p.2
  | none => sent.getD (writeAt events u + 1) 0

/-- What a decode of slot σ returns when the words `sent` are out: the data of the write the slot's
    key is a key of, for a pair of `opens` whose key is drawn; none otherwise. -/
def Device.decodes (M : Fin (N*n) → Fin Q) (sent : List Nat) (σ : Fin (N*n)) : Option Nat :=
  if σ ∈ dev.opens ∧ σ.val % n < keysBy events sent.length then
    some (dev.dataWord events M sent (origin events (σ.val % n))) else none

/-- Whether the write that drew key u is the writer's does not vary with the memory. -/
def Device.Timed : Prop :=
  ∀ M M' u, (dev.prior M u).isSome = (dev.prior M' u).isSome

/-- A young pair: of `opens`, not credited, its data the writer's on some memory of the family. -/
def Device.young (family : List (Fin (N*n) → Fin Q)) (credit : Fin (N*n) → Bool) (σ : Fin (N*n)) : Bool :=
  decide (σ ∈ dev.opens) && !credit σ && family.any fun M => (dev.prior M (origin events (σ.val % n))).isSome

/-- **A decode returns a block**: a word below Q, for every device. -/
theorem decodes_lt {M : Fin (N*n) → Fin Q} {sent : List Nat} {σ : Fin (N*n)} {B : Nat}
    (hB : dev.decodes events M sent σ = some B) : B < Q := by
  unfold Device.decodes at hB
  split at hB
  · simp only [Device.dataWord,Option.some.injEq] at hB
    subst hB
    exact Nat.mod_lt _ (Nat.lt_of_le_of_lt (Nat.zero_le _) (M σ).isLt)
  · cases hB

theorem young_stable {family : List (Fin (N*n) → Fin Q)} {credit : Fin (N*n) → Bool}
    (timed : dev.Timed) {M : Fin (N*n) → Fin Q}
    {sent sent' : List Nat} {σ : Fin (N*n)} {B B' : Nat} (hy : dev.young events family credit σ = true)
    (hB : dev.decodes events M sent σ = some B) (hB' : dev.decodes events M sent' σ = some B') : B = B' := by
  simp only [Device.young,Bool.and_eq_true,List.any_eq_true] at hy
  obtain ⟨_,M0,_,s0⟩ := hy
  obtain ⟨p,hp⟩ := Option.isSome_iff_exists.mp ((timed M M0 _).trans s0)
  unfold Device.decodes at hB hB'
  split at hB <;> split at hB'
  · simp only [Device.dataWord,hp,Option.some.injEq] at hB hB'; omega
  all_goals cases hB <;> cases hB'

/-- Off the young pairs a decode of a pair not credited returns the same over the family. -/
theorem old_fixed {family : List (Fin (N*n) → Fin Q)} {credit : Fin (N*n) → Bool}
    {M M' : Fin (N*n) → Fin Q} (m : M ∈ family) (m' : M' ∈ family)
    (sent : List Nat) {σ : Fin (N*n)} (hc : credit σ = false) (hy : dev.young events family credit σ = false) :
    dev.decodes events M sent σ = dev.decodes events M' sent σ := by
  by_cases o : σ ∈ dev.opens
  · have none : ∀ A ∈ family, dev.prior A (origin events (σ.val % n)) = none := fun A a => by
      simp only [Device.young,o,hc,decide_true,Bool.not_false,Bool.true_and,List.any_eq_false] at hy
      simpa using hy A a
    simp only [Device.decodes,Device.dataWord,none M m,none M' m']
  · simp [Device.decodes,o]

/-- Whether a decode returns depends on the words out alone. -/
theorem young_ready (M M' : Fin (N*n) → Fin Q) (sent : List Nat) (σ : Fin (N*n)) :
    (dev.decodes events M sent σ).isSome = (dev.decodes events M' sent σ).isSome := by
  unfold Device.decodes
  split <;> rfl

/-- The slots of a list, counted once each, are at most its length. -/
theorem opens_le {m : Nat} (l : List (Fin m)) (p : Fin m → Bool) :
    (List.finRange m).countP (fun σ => decide (σ ∈ l) && p σ) ≤ l.length := by
  refine Nat.le_trans (List.countP_mono_left fun σ _ h => by simp only [Bool.and_eq_true] at h; exact h.1) ?_
  rw [List.countP_eq_length_filter]
  exact List.Nodup.length_le_of_subset ((List.nodup_finRange m).filter _) fun σ h => by simpa using h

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

/-- The key read i is under. -/
def keyRead (x : Oracles (N*n) Q R D) (i : Nat) : Nat := keyUnder events (named dev z H0 events slots x) i

/-- Read r's seed, as a word. -/
def seedOf (r : Nat) : Nat := if h : r < R then (z ⟨r,h⟩).val else 0

/-- H as the verifier checks with it in an execution: at the seed of a read i, the digest v i at the
    word of the slot read i names and H0 elsewhere; at any other seed, H0. -/
def hashOf (x : Oracles (N*n) Q R D) (c : Fin Z × Fin Q) : Fin D :=
  match (List.finRange R).find? fun i => z i == c.1 with
  | some i => if c.2 = x.1 ((dev.ends z H0 events slots x).slot (posOf events) (slotOf events slots) i) then x.2 i else H0 c
  | none => H0 c

end

end Constructions.ForcedReads
