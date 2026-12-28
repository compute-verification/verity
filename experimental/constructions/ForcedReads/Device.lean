import constructions.ForcedReads.Headline
import constructions.ForcedReads.Scripted

/-! The device as a prover of Core's graph, for any declared events: the strategy it induces on one
    execution's memory and H, the messages of that strategy's run, and the join: if the run is accepted
    and no collision is opened, every sampled read carries H of the encoding the read is of. -/
set_option autoImplicit false
namespace Verity.ForcedReads
open Rounds Rounds.Execution Verity.PoUS Ideal

/-! The device as a prover of the graph. -/

/-- The permutation that exchanges two words. -/
def swap (a b x : Nat) : Nat := if x = a then b else if x = b then a else x

theorem swap_swap (a b x : Nat) : swap a b (swap a b x) = x := by
  unfold swap; repeat' split
  all_goals simp_all

/-- The bits that hold a number below N: the least w ≥ 1 with N ≤ 2^w. -/
def bits (N : Nat) : Nat := (N-1).log2 + 1

theorem le_bits (N : Nat) : N ≤ 2^(bits N) := by
  have := Nat.lt_log2_self (n := N-1)
  unfold bits; omega

/-- A k-bit value travels in k bits. -/
theorem bits_two_pow {k : Nat} (pos : 0 < k) : bits (2^k) = k := by
  have one : 1 ≤ 2^(k-1) := Nat.pow_pos (by decide)
  have two : 2^k = 2 * 2^(k-1) := by rw [← Nat.pow_succ']; congr 1; omega
  have : (2^k - 1).log2 = k - 1 := (Nat.log2_eq_iff (by omega)).mpr ⟨by omega,by
    rw [show k - 1 + 1 = k by omega]; omega⟩
  unfold bits; omega

theorem fits_bits {N x : Nat} (lt : x < N) : Wire (bits N) [x] :=
  ⟨Nat.succ_pos _,fun y mem => by
    rw [List.mem_singleton.mp mem]; exact Nat.lt_of_lt_of_le lt (le_bits N)⟩

/-- A commitment of C bits: any function, cut to C bits. -/
def cut (C : Nat) (commit : Nat → Nat → Nat) (B salt : Nat) : Nat := commit B salt % 2^C

theorem fits_cut (C : Nat) (ws : List Nat) : Wire (bits (2^C)) (ws.map (· % 2^C)) :=
  ⟨Nat.succ_pos _,fun y mem => by
    obtain ⟨x,_,rfl⟩ := List.mem_map.mp mem
    exact Nat.lt_of_lt_of_le (Nat.mod_lt _ (Nat.pow_pos (by decide))) (le_bits _)⟩

/-! The declared events and the keys they put each read under. -/

/-- What the events so far fix: each block's key in use, as the number among the writes and re-keys of
    the one that drew it (newest first), and for each read so far the key it is under. -/
abbrev Keys := List (Nat × Nat) × List Nat

/-- One event more. Read r names block `blk r`. -/
def track (blk : Nat → Nat) (st : Keys) : Event → Keys
  | .write j | .rekey j => ((j,st.1.length) :: st.1,st.2)
  | .read => (st.1,st.2 ++ [(st.1.lookup (blk st.2.length)).getD 0])

/-- The key read r is under: the number, among the writes and re-keys, of the one that drew it. -/
def keyUnder (events : List Event) (blk : Nat → Nat) (r : Nat) : Nat :=
  ((events.foldl (track blk) ([],[])).2[r]?).getD 0

theorem length_tracked (blk : Nat → Nat) : ∀ (es : List Event) (st : Keys),
    (es.foldl (track blk) st).2.length = st.2.length + es.count .read
  | [], st => by simp
  | e :: es, st => by
    rw [List.foldl_cons,length_tracked blk es,List.count_cons]
    cases e <;> simp [track] <;> omega

/-- The word that is the key of block j's key number k: the number of the first read under it, and 0
    when no read is (nothing is checked under such a key). What is random about a key is the encoding
    of the reads under it. -/
def firstUnder (events : List Event) (blk : Nat → Nat) (R j k : Nat) : Nat :=
  ((List.range R).find? fun r => blk r == j && keyUnder events blk r == k).getD 0

theorem firstUnder_read (events : List Event) (blk : Nat → Nat) {R r : Nat} (lt : r < R) :
    firstUnder events blk R (blk r) (keyUnder events blk r) < R ∧
      blk (firstUnder events blk R (blk r) (keyUnder events blk r)) = blk r ∧
      keyUnder events blk (firstUnder events blk R (blk r) (keyUnder events blk r)) = keyUnder events blk r := by
  unfold firstUnder
  cases h : (List.range R).find? (fun r' => blk r' == blk r && keyUnder events blk r' == keyUnder events blk r) with
  | none => simpa using List.find?_eq_none.mp h r (List.mem_range.mpr lt)
  | some r0 =>
    have m := List.mem_range.mp (List.mem_of_find?_eq_some h)
    have p := List.find?_some h
    simp only [Bool.and_eq_true,beq_iff_eq] at p
    exact ⟨by simpa using m,by simpa using p.1,by simpa using p.2⟩

theorem firstUnder_fits (events : List Event) (blk : Nat → Nat) (R j k : Nat) :
    Wire (bits R) [firstUnder events blk R j k] := by
  unfold firstUnder
  cases h : (List.range R).find? (fun r => blk r == j && keyUnder events blk r == k) with
  | none => exact ⟨Nat.succ_pos _,fun y mem => by rw [List.mem_singleton.mp mem]; exact Nat.pow_pos (by decide)⟩
  | some r0 => exact fits_bits (by simpa using List.mem_range.mp (List.mem_of_find?_eq_some h))

/-- Reads of one block under one key are of one encoding. -/
def Agrees {R Q : Nat} (events : List Event) (blk : Nat → Nat) (E : Fin R → Fin Q) : Prop :=
  ∀ r r' : Fin R, blk r.val = blk r'.val → keyUnder events blk r.val = keyUnder events blk r'.val → E r = E r'

instance {R Q : Nat} (events : List Event) (blk : Nat → Nat) (E : Fin R → Fin Q) : Decidable (Agrees events blk E) := by
  unfold Agrees; infer_instance

/-- When every read names its own block (a pass), every memory agrees. -/
theorem agrees_of_once {R Q : Nat} (events : List Event) (blk : Nat → Nat)
    (once : ∀ r r', r < R → r' < R → blk r = blk r' → r = r') (E : Fin R → Fin Q) : Agrees events blk E :=
  fun r r' same _ => congrArg E (Fin.ext (once _ _ r.is_lt r'.is_lt same))

/-! The messages of a prover that commits to block j with the word `c j`, names block `blk r` at read
    r and answers it `d r`, when block j's key number k is the word `κ j k` and read r's seed is r. -/

section
variable (c : Nat → Nat) (κ : Nat → Nat → Nat) (d : Nat → Nat) (blk : Nat → Nat)

/-- The events' messages, in order. -/
def script : List Event → Keys → List (List Nat)
  | [], _ => []
  | .write j :: es, st => [c j] :: [κ j st.1.length] :: script es (track blk st (.write j))
  | .rekey j :: es, st => [κ j st.1.length] :: script es (track blk st (.rekey j))
  | .read :: es, st => [blk st.2.length] :: [st.2.length] :: [d st.2.length] :: script es (track blk st .read)

/-- The verifier's coins among them: the keys and the seeds. -/
def coinWords : List Event → Keys → List Nat
  | [], _ => []
  | .write j :: es, st => κ j st.1.length :: coinWords es (track blk st (.write j))
  | .rekey j :: es, st => κ j st.1.length :: coinWords es (track blk st (.rekey j))
  | .read :: es, st => st.2.length :: coinWords es (track blk st .read)

/-- The prover's next message, from the events left, the number of reads before them and the messages
    since: a commitment, a read's index or its digest, and after the sample coin `reveal` of it. -/
def nextMessage (reveal : Nat → List Nat) : List Event → Nat → List (List Nat) → List Nat
  | [], _, ms => reveal ((ms.getLast?.bind List.head?).getD 0)
  | .write j :: _, _, [] => [c j]
  | .write _ :: es, r, _ :: _ :: ms => nextMessage reveal es r ms
  | .rekey _ :: es, r, _ :: ms => nextMessage reveal es r ms
  | .read :: _, r, [] => [blk r]
  | .read :: _, r, [_,_] => [d r]
  | .read :: es, r, _ :: _ :: _ :: ms => nextMessage reveal es (r+1) ms
  | _, _, _ => []

/-- The script follows in the run of a prover that sends `nextMessage`, under the coins `coinWords`
    and then the sample coin, when the wire carries every word. -/
theorem follows_events {W : Widths} {R : Nat} (f : List (List Nat) → List Nat) (ω : Nat → Nat)
    (reveal : Nat → List Nat) (coin : Nat) (wc : ∀ j, Wire W.commitment [c j]) (wk : ∀ j k, Wire W.key [κ j k])
    (wi : ∀ r, r < R → Wire W.index [blk r]) (ws : ∀ r, r < R → Wire W.seed [r]) (wd : ∀ r, Wire W.digest [d r])
    (wn : Wire W.coin [coin]) (wo : Wire W.opening (reveal coin)) :
    ∀ (es : List Event) (st : Keys) (pre : List (List Nat)) (k : Nat),
      (∀ x, f (pre ++ x) = nextMessage c d blk reveal es st.2.length x) →
      (∀ i, ω (k+i) = (coinWords κ blk es st ++ [coin]).getD i 0) →
      st.2.length + es.count .read ≤ R →
      Follows f ω pre k (es.flatMap (fun e => e.turns.zip (e.widths W)) ++ [(false,W.coin),(true,W.opening)])
        (script c κ d blk es st ++ [[coin],reveal coin])
  | [], st, pre, k, next, coins, _ => by
    have c0 := coins 0
    have n1 := next [[coin]]
    simp [coinWords] at c0
    simp [nextMessage] at n1
    exact ⟨by rw [c0],wn,n1,wo,trivial⟩
  | .write j :: es, st, pre, k, next, coins, le => by
    have c0 := coins 0
    have n0 := next []
    simp [coinWords] at c0
    simp [nextMessage] at n0
    refine ⟨n0,wc j,by rw [c0],wk _ _,?_⟩
    exact follows_events f ω reveal coin wc wk wi ws wd wn wo es (track blk st (.write j)) _ (k+1)
      (fun x => by simpa [nextMessage,track] using next ([c j] :: [κ j st.1.length] :: x))
      (fun i => by simpa [coinWords,Nat.add_assoc,Nat.add_comm 1] using coins (i+1))
      (by simpa [track] using le)
  | .rekey j :: es, st, pre, k, next, coins, le => by
    have c0 := coins 0
    simp [coinWords] at c0
    refine ⟨by rw [c0],wk _ _,?_⟩
    exact follows_events f ω reveal coin wc wk wi ws wd wn wo es (track blk st (.rekey j)) _ (k+1)
      (fun x => by simpa [nextMessage,track] using next ([κ j st.1.length] :: x))
      (fun i => by simpa [coinWords,Nat.add_assoc,Nat.add_comm 1] using coins (i+1))
      (by simpa [track] using le)
  | .read :: es, st, pre, k, next, coins, le => by
    have lt : st.2.length < R := by simp at le; omega
    have c0 := coins 0
    have n0 := next []
    have n2 := next [[blk st.2.length],[st.2.length]]
    simp [coinWords] at c0
    simp [nextMessage] at n0 n2
    refine ⟨n0,wi _ lt,by rw [c0],ws _ lt,by simpa using n2,wd _,?_⟩
    exact follows_events f ω reveal coin wc wk wi ws wd wn wo es (track blk st .read) _ (k+1)
      (fun x => by simpa [nextMessage,track] using next ([blk st.2.length] :: [st.2.length] :: [d st.2.length] :: x))
      (fun i => by simpa [coinWords,Nat.add_assoc,Nat.add_comm 1] using coins (i+1))
      (by simp [track] at le ⊢; omega)

/-- The reads the verifier sees in the script: read r of block `blk r`, under its commitment and the
    key it is under, with seed r and the digest `d r`. -/
def scriptReads (under : List Nat) : List Read := under.mapIdx fun r u => ⟨blk r,c (blk r),κ (blk r) u,r,d r⟩

/-- If the script's messages parse, the reads are those. ONE execution. -/
theorem view_script (rest : List (List Nat)) : ∀ (es : List Event) (st : Keys) (v0 v : View) (rest' : List (List Nat)),
    (∀ j x, v0.data.lookup j = some x → x = c j) → (∀ j, v0.keys.lookup j = (st.1.lookup j).map (κ j)) →
    v0.reads = scriptReads c κ d blk st.2 → view es (script c κ d blk es st ++ rest) v0 = some (v,rest') →
    rest' = rest ∧ v.reads = scriptReads c κ d blk (es.foldl (track blk) st).2
  | [], st, v0, v, rest', _, _, reads, parsed => by
    simp only [script,List.nil_append,view,Option.some.injEq,Prod.mk.injEq] at parsed
    exact ⟨parsed.2.symm,parsed.1 ▸ reads⟩
  | .write j :: es, st, v0, v, rest', data, keys, reads, parsed => by
    simp only [script,List.cons_append,view] at parsed
    refine view_script rest es (track blk st (.write j))
      {v0 with data := (j,c j) :: v0.data, keys := (j,κ j st.1.length) :: v0.keys} v rest' ?_ ?_ reads parsed
    · intro j' x h
      simp only [List.lookup_cons] at h
      split at h
      · next eq => simp only [beq_iff_eq] at eq; simp_all
      · exact data _ _ h
    · intro j'
      simp only [track,List.lookup_cons]
      split
      · next eq => simp only [beq_iff_eq] at eq; simp [eq]
      · exact keys j'
  | .rekey j :: es, st, v0, v, rest', data, keys, reads, parsed => by
    simp only [script,List.cons_append,view] at parsed
    refine view_script rest es (track blk st (.rekey j)) {v0 with keys := (j,κ j st.1.length) :: v0.keys} v rest'
      data ?_ reads parsed
    intro j'
    simp only [track,List.lookup_cons]
    split
    · next eq => simp only [beq_iff_eq] at eq; simp [eq]
    · exact keys j'
  | .read :: es, st, v0, v, rest', data, keys, reads, parsed => by
    simp only [script,List.cons_append,view] at parsed
    cases hc : v0.data.lookup (blk st.2.length) with
    | none => simp [hc] at parsed
    | some c' =>
      cases hl : st.1.lookup (blk st.2.length) with
      | none => simp [hc,keys,hl] at parsed
      | some u =>
        simp only [hc,keys,hl,Option.map_some,Option.bind_eq_bind,Option.bind_some] at parsed
        refine view_script rest es (track blk st .read)
          {v0 with reads := v0.reads ++ [⟨blk st.2.length,c',κ (blk st.2.length) u,st.2.length,d st.2.length⟩]}
          v rest' data keys ?_ parsed
        simp [track,hl,scriptReads,List.mapIdx_concat,reads,data _ _ hc]
end

/-! The device. -/

/-- **The widths**: the least that hold a block's index below N, a key and a seed below R, a digest
    below D and a sample coin below `coins`, with commitments of C bits and words opened of O bits. -/
def wire (N R D C O coins : Nat) : Widths :=
  { index := bits N, commitment := bits (2^C), key := bits R, seed := bits R, digest := bits D, coin := bits coins,
    opening := bits (2^O) }

/-- The words opened hold a collision of the commitment with a read's block's committed data: a data
    word other than the block's and a salt that commit to the block's commitment. -/
def collides (data salt : Nat → Nat) (commit : Nat → Nat → Nat) (blk : Nat → Nat) (R : Nat) (ws : List Nat) : Bool :=
  (List.range R).any fun i => ws.any fun B => ws.any fun s =>
    B != data (blk i) && commit B s == commit (data (blk i)) (salt (blk i))

section
variable {R Q D k Load space b : Nat}
variable (seen : (Fin R → Fin Q) → Fin (2^space)) (load : (Fin R → Fin Q) → Fin Load → Fin (2^b))
  (part : Fin Q → Fin k → Fin (2^b)) (H0 : Fin R × Fin Q → Fin D)
  (ask : Fin (2^space) → Had (2^b) (Fin R × Fin Q) D → Asked Load R k Q)
  (out : Fin (2^space) → Had (2^b) (Fin R × Fin Q) D → Fin R → Fin D) (t : Nat)
  (data salt : Nat → Nat) (commit : Nat → Nat → Nat) (reveal : Pass R Q D → Nat → List Nat) (samples : Nat)
  (events : List Event) (blk : Nat → Nat) (N C O : Nat)

/-- **The scheme of an execution**: what the verifier checks with. H is the execution's (`hashAt`: at
    read r's seed and the encoding E r the digest v r, elsewhere H0); the codec at the key that is the
    word r is a permutation that carries the committed data of read r's block to E r (the one point of
    the key's permutation that the check touches; a transposition holds the rest). -/
def schemeOf (W : Widths) (w : Pass R Q D) : Scheme where
  codec :=
    { encode := fun σ B => if h : σ < R then swap (data (blk σ)) (w.1 ⟨σ,h⟩) B else B
      decode := fun σ E => if h : σ < R then swap (data (blk σ)) (w.1 ⟨σ,h⟩) E else E
      decode_encode := fun σ B => by split <;> simp [swap_swap]
      encode_decode := fun σ E => by split <;> simp [swap_swap] }
  hash s x := if h : s < R ∧ x < Q then (hashAt w.1 w.2 H0 (⟨s,h.1⟩,⟨x,h.2⟩)).val else 0
  commit := commit
  sample := uniform samples
  widths := W

/-- The digest the device sends for read r: its output after its t calls against the execution's
    memory and H. -/
def sent (w : Pass R Q D) (r : Nat) : Nat :=
  if h : r < R then
    (out (seen w.1) (final seen (fun E => Sum.elim (load E) fun c => part (E c.1) c.2) H0 ask t w) ⟨r,h⟩).val
  else 0

theorem fits_sent (w : Pass R Q D) (r : Nat) : Wire (bits D) [sent seen load part H0 ask out t w r] := by
  unfold sent; split
  · exact fits_bits (Fin.is_lt _)
  · refine ⟨Nat.succ_pos _,fun y mem => ?_⟩
    rw [List.mem_singleton.mp mem]; exact Nat.pow_pos (by decide)

/-- **The strategy a device induces** on an execution's memory and H: it commits to each block's data
    in C bits, names block `blk r` at read r and answers with the device's digest, and after the sample
    coin sends any words (`reveal`, any function of the execution and the coin), O bits each. -/
def induced (w : Pass R Q D) : Strategy :=
  scripted (widths (wire N R D C O (R^samples)) events)
    (nextMessage (fun j => cut C commit (data j) (salt j)) (sent seen load part H0 ask out t w) blk
      (fun coin => (reveal w coin).map (· % 2^O)) events 0)

/-- The verifier's coins in an execution: each key (`firstUnder`), each read's seed (its number), then
    the sample coin. -/
def coinsOf (R coin i : Nat) : Nat := (coinWords (firstUnder events blk R) blk events ([],[]) ++ [coin]).getD i 0

/-- **The run is accepted and no collision is opened.** Core's graph for the declared events, run
    against the strategy the device induces on the execution x = ((E, v), coin), under the execution's
    coins and with the execution's scheme, gives the verdict accept; and the words opened hold no
    collision of the commitment. -/
def acceptedNoCollision (x : Pass R Q D × Nat) : Bool :=
  decide (verdict (schemeOf H0 data (cut C commit) samples blk (wire N R D C O (R^samples)) x.1) events
      (induced seen load part H0 ask out t data salt commit reveal samples events blk N C O x.1)
      (coinsOf events blk R x.2) = some [true]) &&
    !collides data salt (cut C commit) blk R ((reveal x.1 x.2).map (· % 2^O))

/-- **The join.** If the run of the induced strategy is accepted and no collision is opened, every
    sampled read carries the device's digest, and that digest is H of the encoding the read is of. ONE
    execution, its coin below R^samples, its memory agreeing on the reads of one block under one key.
    No assumption: the events have R reads, of blocks below N; the wire carries every value at
    `wire`'s widths; the break returned is the collision. -/
theorem join (reads : events.count .read = R) (inside : ∀ r, r < R → blk r < N) (x : Pass R Q D × Nat)
    (below : x.2 < R^samples) (agrees : Agrees events blk x.1.1)
    (ok : acceptedNoCollision seen load part H0 ask out t data salt commit reveal samples events blk N C O x = true)
    (i : Fin R) (mem : i.val ∈ uniform samples x.2 R) :
    right seen (fun E => Sum.elim (load E) fun c => part (E c.1) c.2) H0 ask out t x.1 i = true := by
  simp only [acceptedNoCollision,Bool.and_eq_true,decide_eq_true_eq,Bool.not_eq_true'] at ok
  obtain ⟨run,free⟩ := ok
  have follows := follows_events (W := wire N R D C O (R^samples)) (R := R)
    (fun j => cut C commit (data j) (salt j)) (firstUnder events blk R) (sent seen load part H0 ask out t x.1) blk
    _ (coinsOf events blk R x.2) (fun coin => (reveal x.1 coin).map (· % 2^O)) x.2
    (fun j => fits_cut C [commit (data j) (salt j)]) (firstUnder_fits events blk R)
    (fun r lt => fits_bits (inside r lt)) (fun r lt => fits_bits lt) (fits_sent seen load part H0 ask out t x.1)
    (fits_bits below) (fits_cut O _) events ([],[]) [] 0 (fun _ => rfl) (fun i => by simp [coinsOf])
    (by simp [reads])
  have acc := scripted_accepted _ _ _ _ _ follows run
  obtain ⟨v,coin,ws,parsed,opens⟩ := accepts_opened _ _ _ acc
  obtain ⟨rest,seenReads⟩ := view_script _ _ _ blk _ events ([],[]) {} v _ (by simp) (by simp) (by simp [scriptReads])
    parsed
  cases rest
  have len : (events.foldl (track blk) ([],[])).2.length = R := by rw [length_tracked]; simpa using reads
  rw [seenReads,scriptReads,List.length_mapIdx,len] at opens
  obtain ⟨r,B,s,E,at_,checks,memB,memS⟩ := opened_checks _ _ _ _ opens i.val mem
  have under : (events.foldl (track blk) ([],[])).2[i.val]? = some (keyUnder events blk i.val) := by
    unfold keyUnder
    rw [List.getElem?_eq_getElem (by rw [len]; exact i.is_lt)]; rfl
  simp only [List.getElem?_mapIdx,under,Option.map_some,Option.some.injEq] at at_
  subst at_
  obtain ⟨⟨cm,h⟩,-⟩ := (Read.checks_iff _ _ _ _ _).mp checks
  by_cases e : B = data (blk i.val)
  · subst e
    obtain ⟨lt,sameB,sameK⟩ := firstUnder_read events blk i.is_lt
    have one : x.1.1 ⟨firstUnder events blk R (blk i.val) (keyUnder events blk i.val),lt⟩ = x.1.1 i :=
      agrees _ _ sameB sameK
    simp only [schemeOf,sent,i.is_lt,lt,↓reduceDIte,sameB,swap,↓reduceIte,one,Fin.eta,Fin.is_lt,and_self,
      hashAt] at h
    simp only [right,beq_iff_eq]
    exact Fin.ext h
  · have : collides data salt (cut C commit) blk R ((reveal x.1 x.2).map (· % 2^O)) = true := by
      simp only [collides,List.any_eq_true,Bool.and_eq_true,bne_iff_ne,beq_iff_eq]
      exact ⟨i.val,List.mem_range.mpr i.is_lt,B,memB,s,memS,e,cm.symm⟩
    rw [this] at free
    cases free

/-- **The headline.** A COUNT over executions x = ((E, v), coin). -/
theorem headline_events (stores : List (Fin R → Fin Q)) (unique : stores.Nodup) {c' a s B : Nat} (F e : Nat)
    (reads : events.count .read = R) (inside : ∀ r, r < R → blk r < N) (agree : ∀ E ∈ stores, Agrees events blk E)
    (work : ∀ x, (passCalls seen load part H0 ask t x).countP isForward ≤ F)
    (word : R*Q+1 ≤ 2^c') (steps : t+1 ≤ 2^a) (whole : 2^B ≤ stores.length) (some : 0 < D) (pos : 0 < b) :
    ((stores.flatMap fun E => (tables R D).map (Prod.mk E)).flatMap fun w =>
        (List.range (R^samples)).map (Prod.mk w)).countP (fun x =>
          acceptedNoCollision seen load part H0 ask out t data salt commit reveal samples events blk N C O x && decide
          (b * (passCalls seen load part H0 ask t x.1).countP isLoad <
            B - space - b*F - (a*R + c'*e + s))) * (D * 2^s) ≤
      ((R-(e+1))^samples * (D * 2^s) + (D + R * 2^s) * R^samples) * (stores.length * D^R) := by
  refine Nat.le_trans (Nat.mul_le_mul_right _ (List.countP_mono_left fun x mem ok => ?_))
    (headline seen load part H0 ask out t stores unique samples F e
      (fun x => decide (Agrees events blk x.1.1) &&
        acceptedNoCollision seen load part H0 ask out t data salt commit reveal samples events blk N C O x)
      (fun x below ok => by
        simp only [Bool.and_eq_true,decide_eq_true_eq] at ok
        exact join seen load part H0 ask out t data salt commit reveal samples events blk N C O reads inside x below
          ok.1 ok.2)
      work word steps whole some pos)
  simp only [List.mem_flatMap,List.mem_map] at mem
  obtain ⟨w,⟨E,inE,v,-,rfl⟩,coin,-,rfl⟩ := mem
  simp only [Bool.and_eq_true,decide_eq_true_eq] at ok ⊢
  exact ⟨⟨agree E inE,ok.1⟩,ok.2⟩

end
end Verity.ForcedReads
