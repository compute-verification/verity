import constructions.ForcedReads.Sound

/-! A prover that answers from the messages so far, as a strategy on Core's graph, and its messages
    for any declared events.

    The wire carries each message at its width. The messages of a scripted prover's run are a script
    that follows from the events: its commitments, the blocks its reads name and its digests, between
    the verifier's keys and seeds. The verifier's check on the script is its check of the openings
    against the script's reads. ONE execution throughout; no assumption. -/
set_option autoImplicit false
namespace Constructions.ForcedReads
open Verity
open Rounds Rounds.Execution

/-! The wire. -/

private theorem unword_bits (k : Nat) : ∀ x : Nat, unword ((List.range k).map x.testBit) = x % 2^k := by
  induction k with
  | zero => intro x; simp [unword,Nat.mod_one]
  | succ k ih =>
    intro x
    have shift : (List.range k).map (x.testBit ∘ Nat.succ) = (List.range k).map (x/2).testBit :=
      List.map_congr_left fun i _ => by simp [Nat.testBit_succ]
    have low : (x.testBit 0).toNat = x % 2 := by
      rw [Nat.testBit_zero]; rcases Nat.mod_two_eq_zero_or_one x with h | h <;> simp [h]
    rw [List.range_succ_eq_map,List.map_cons,List.map_map,shift]
    show 2 * unword ((List.range k).map (x/2).testBit) + (x.testBit 0).toNat = _
    rw [ih,low,Nat.pow_succ,Nat.mul_comm (2^k),Nat.mod_mul]
    omega

theorem unword_word {w x : Nat} (lt : x < 2^w) : unword (word w x) = x := by
  rw [word,unword_bits,Nat.mod_eq_of_lt lt]

/-- A message the wire carries at width w: w is positive and every word is below 2^w. -/
def Wire (w : Nat) (m : List Nat) : Prop := 0 < w ∧ ∀ x ∈ m, x < 2^w

private theorem decN_enc (w : Nat) (pos : 0 < w) : ∀ (ws : List Nat) (f : Nat), (∀ x ∈ ws, x < 2^w) →
    ws.length ≤ f → decN w f (enc w ws) = ws
  | [], f, _, _ => by cases f <;> rfl
  | x :: ws, f+1, small, le => by
    have len : (word w x).length = w := by simp [word]
    have e : enc w (x :: ws) = word w x ++ enc w ws := rfl
    obtain ⟨b,bs,cons⟩ := List.exists_cons_of_ne_nil (l := word w x ++ enc w ws) fun h => by
      have := congrArg List.length h
      simp [len] at this
      omega
    have step : decN w (f+1) (b :: bs) = unword ((b :: bs).take w) :: decN w f ((b :: bs).drop w) := rfl
    rw [e,cons,step,← cons,List.take_left' len,List.drop_left' len,unword_word (small x (by simp)),
      decN_enc w pos ws f (fun y m => small y (by simp [m])) (by simpa using le)]

/-- A message of w-bit words is read back as sent. -/
theorem dec_enc {w : Nat} {ws : List Nat} (fit : Wire w ws) : dec w (enc w ws) = ws :=
  decN_enc w fit.1 ws _ fit.2 (by
    have : ∀ ws : List Nat, (enc w ws).length = w * ws.length := fun ws => by
      induction ws with
      | nil => rfl
      | cons x ws ih => show (word w x ++ enc w ws).length = _; simp [word,ih,Nat.mul_succ]; omega
    rw [this]
    exact Nat.le_mul_of_pos_left _ fit.1)

/-- The messages on the wire, each at its own width. -/
def encs (wd : List Nat) (L : List (List Nat)) : List Message := L.mapIdx fun i m => enc (wd.getD i 0) m

/-- Every message is one the wire carries at its width. -/
def Fits (wd : List Nat) (L : List (List Nat)) : Prop := ∀ i m, L[i]? = some m → Wire (wd.getD i 0) m

theorem length_encs (wd : List Nat) (L : List (List Nat)) : (encs wd L).length = L.length := by simp [encs]

theorem encs_concat (wd : List Nat) (L : List (List Nat)) (m : List Nat) :
    encs wd (L ++ [m]) = encs wd L ++ [enc (wd.getD L.length 0) m] := by simp [encs,List.mapIdx_append]

/-- Messages that fit are read back as sent. -/
theorem decs_encs {wd : List Nat} {L : List (List Nat)} (fits : Fits wd L) : decs wd (encs wd L) = L := by
  apply List.ext_getElem?
  intro i
  simp only [decs,encs,List.getElem?_mapIdx,Option.map_map]
  cases h : L[i]? with
  | none => rfl
  | some m => simpa using dec_enc (fits i m h)

theorem Fits.concat {wd : List Nat} {L : List (List Nat)} {m : List Nat} (fits : Fits wd L)
    (fit : Wire (wd.getD L.length 0) m) : Fits wd (L ++ [m]) := fun i m' at_ => by
  by_cases lt : i < L.length
  · exact fits i m' (by rwa [List.getElem?_append_left lt] at at_)
  · rw [List.getElem?_append_right (by omega)] at at_
    have : i = L.length := by
      rcases Nat.lt_or_ge (i - L.length) 1 with h | h
      · omega
      · rw [List.getElem?_eq_none (by simpa using h)] at at_; cases at_
    subst this
    simp only [Nat.sub_self,List.getElem?_cons_zero,Option.some.injEq] at at_
    exact at_ ▸ fit

/-- The bits that hold a number below N: the least w ≥ 1 with N ≤ 2^w. -/
def width (N : Nat) : Nat := (N-1).log2 + 1

theorem le_width (N : Nat) : N ≤ 2^(width N) := by
  have := Nat.lt_log2_self (n := N-1)
  unfold width; omega

theorem fits_width {N x : Nat} (lt : x < N) : Wire (width N) [x] :=
  ⟨Nat.succ_pos _,fun y mem => by
    rw [List.mem_singleton.mp mem]; exact Nat.lt_of_lt_of_le lt (le_width N)⟩

/-- A commitment of C bits: any function, cut to C bits. -/
def cut (C : Nat) (commit : Nat → Nat → Nat) (B salt : Nat) : Nat := commit B salt % 2^C

theorem fits_cut (C : Nat) (ws : List Nat) : Wire (width (2^C)) (ws.map (· % 2^C)) :=
  ⟨Nat.succ_pos _,fun y mem => by
    obtain ⟨x,_,rfl⟩ := List.mem_map.mp mem
    exact Nat.lt_of_lt_of_le (Nat.mod_lt _ (Nat.pow_pos (by decide))) (le_width _)⟩

/-- **The widths**: the least that hold a block's index below N, a key below `keys`, a seed below Z,
    a digest below D and a sample coin below `coins` (a coin of w bits: 2^w), with commitments of C
    bits and words opened of O bits. -/
def wire (N keys Z D C O coins : Nat) : Widths :=
  { index := width N, commitment := width (2^C), key := width keys, seed := width Z, digest := width D, coin := width coins,
    opening := width (2^O) }

/-! A prover that answers from the messages so far, and its run. -/

/-- The strategy that sends `answer` of the words of every message so far, each message at its width. -/
def scripted (wd : List Nat) (answer : List (List Nat) → List Nat) : Strategy :=
  fun d => d.getLast?.bind fun xs => some (encAt wd xs.tail (answer (decs wd xs.tail)))

/-- The messages L follow the messages `pre` in the run, for turns given as (the prover's?, its width):
    each prover's message is `answer` of those before it, each coin is the verifier's next, and the wire
    carries each at its width. -/
def Follows (answer : List (List Nat) → List Nat) (ω : Nat → Nat) :
    List (List Nat) → Nat → List (Bool × Nat) → List (List Nat) → Prop
  | _, _, [], [] => True
  | pre, k, (true,w) :: bs, m :: L => answer pre = m ∧ Wire w m ∧ Follows answer ω (pre ++ [m]) k bs L
  | pre, k, (false,w) :: bs, m :: L => m = [ω k] ∧ Wire w m ∧ Follows answer ω (pre ++ [m]) (k+1) bs L
  | _, _, _, _ => False

/-- The turns of a run with their widths. -/
def wturns (W : Widths) (events : List Event) : List (Bool × Nat) :=
  events.flatMap (fun e => e.turns.zip (e.widths W)) ++ [(false,W.coin),(true,W.opening)]

theorem wturns_fst (W : Widths) (events : List Event) : (wturns W events).map Prod.fst = turns events := by
  simp only [wturns,turns,List.map_append,List.map_flatMap]
  congr 1
  induction events with
  | nil => rfl
  | cons e es ih => rw [List.flatMap_cons,List.flatMap_cons,ih]; cases e <;> rfl

theorem wturns_snd (W : Widths) (events : List Event) : (wturns W events).map Prod.snd = widths W events := by
  simp only [wturns,widths,List.map_append,List.map_flatMap]
  congr 1
  induction events with
  | nil => rfl
  | cons e es ih => rw [List.flatMap_cons,List.flatMap_cons,ih]; cases e <;> rfl

private theorem drop_cons {A : Type} {l : List A} {k : Nat} {a : A} {r : List A} (d : A) (h : l.drop k = a :: r) :
    l.getD k d = a ∧ l.drop (k+1) = r := by
  refine ⟨?_,by rw [← List.drop_drop,h]; rfl⟩
  have : (l.drop k)[0]? = l[k]? := by rw [List.getElem?_drop]; rfl
  rw [List.getD_eq_getElem?_getD,← this,h]; rfl

theorem Follows.fits {wd : List Nat} {answer : List (List Nat) → List Nat} {ω : Nat → Nat} : ∀ {bs : List (Bool × Nat)}
    {pre L : List (List Nat)} {k : Nat}, Follows answer ω pre k bs L → wd.drop pre.length = bs.map Prod.snd →
    Fits wd pre → Fits wd (pre ++ L)
  | [], _, [], _, _, _, fits => by simpa using fits
  | [], _, _ :: _, _, a, _, _ => a.elim
  | (true,_) :: _, _, [], _, a, _, _ => a.elim
  | (false,_) :: _, _, [], _, a, _, _ => a.elim
  | (true,w) :: _, pre, m :: L, _, a, at_, fits => by
    obtain ⟨hw,rest⟩ := drop_cons 0 at_
    have := Follows.fits a.2.2 (by simpa using rest) (fits.concat (hw ▸ a.2.1))
    rwa [List.append_assoc] at this
  | (false,w) :: _, pre, m :: L, _, a, at_, fits => by
    obtain ⟨hw,rest⟩ := drop_cons 0 at_
    have := Follows.fits a.2.2 (by simpa using rest) (fits.concat (hw ▸ a.2.1))
    rwa [List.append_assoc] at this

theorem mapM_some {A : Type} : ∀ l : List A, (l.map some).mapM id = some l
  | [] => rfl
  | a :: l => by simp [List.mapM_cons,mapM_some l]

/-- The turns of a chain for a sequence of senders: the prover's action, or a coin of the verifier at
    its message's width. -/
def movesOf (wd : List Nat) (A : ∀ n, Action Ask n) (senders : List Bool) : List (∀ n, Action Ask n) :=
  senders.map fun prover => if prover then A else coinTurn wd "verifier"

/-- **The run of a scripted prover.** If L follows, the log's messages are L, as sent. ONE execution. -/
theorem follows_said (wd : List Nat) (A : ∀ n, Action Ask n) (party : ∀ n, (A n).party = "prover")
    (answer : List (List Nat) → List Nat) (ω : Nat → Nat) :
    ∀ (bs : List (Bool × Nat)) (L pre : List (List Nat)) (h : Log), h.length = pre.length →
      wd.drop pre.length = bs.map Prod.snd → said h = (encs wd pre).map some → Fits wd pre →
      Follows answer ω pre (nextTurn h "verifier") bs L →
      said ((movesOf wd A (bs.map Prod.fst)).foldl (turn (scripted wd answer) "prover" (coins ω)) h) =
        (encs wd (pre ++ L)).map some
  | [], [], pre, h, _, _, inv, _, _ => by simpa [movesOf] using inv
  | [], _ :: _, _, _, _, _, _, _, f => f.elim
  | (true,_) :: _, [], _, _, _, _, _, _, f => f.elim
  | (false,_) :: _, [], _, _, _, _, _, _, f => f.elim
  | (true,w) :: bs, m :: L, pre, h, len, at_, inv, fits, f => by
    obtain ⟨hw,rest⟩ := drop_cons 0 at_
    have args : (some [] :: said h).mapM id = some ([] :: encs wd pre) := by
      rw [inv]; exact mapM_some ([] :: encs wd pre)
    have rep : reply (scripted wd answer) "prover" (coins ω) h A = some (enc (wd.getD pre.length 0) m) := by
      simp [reply,StateT.run,record_fst,args,party,scripted,decs_encs fits,f.1,encAt,length_encs]
    have next := follows_said wd A party answer ω bs L (pre ++ [m]) (turn (scripted wd answer) "prover" (coins ω) h A)
      (by simp [turn_eq,len]) (by simpa using rest) (by rw [said_turn,rep,inv,encs_concat]; simp)
      (fits.concat (hw ▸ f.2.1))
      (by
        have : nextTurn (turn (scripted wd answer) "prover" (coins ω) h A) "verifier" = nextTurn h "verifier" := by
          simp [turn_eq,nextTurn,List.countP_append,args,party]
        rw [this]; exact f.2.2)
    simpa [movesOf] using next
  | (false,w) :: bs, m :: L, pre, h, len, at_, inv, fits, f => by
    obtain ⟨hw,rest⟩ := drop_cons 0 at_
    have args : (some [] :: said h).mapM id = some ([] :: encs wd pre) := by
      rw [inv]; exact mapM_some ([] :: encs wd pre)
    have rep : reply (scripted wd answer) "prover" (coins ω) h (coinTurn wd "verifier") =
        some (enc (wd.getD pre.length 0) m) := by
      simp [reply,StateT.run,record_fst,args,coinTurn,Action.respond,PrivateInput.respond,coins,f.1,enc,word,
        Functor.map,len]
    have next := follows_said wd A party answer ω bs L (pre ++ [m])
      (turn (scripted wd answer) "prover" (coins ω) h (coinTurn wd "verifier"))
      (by simp [turn_eq,len]) (by simpa using rest) (by rw [said_turn,rep,inv,encs_concat]; simp)
      (fits.concat (hw ▸ f.2.1))
      (by
        have : nextTurn (turn (scripted wd answer) "prover" (coins ω) h (coinTurn wd "verifier")) "verifier" =
            nextTurn h "verifier" + 1 := by
          simp [turn_eq,nextTurn,List.countP_append,args,coinTurn]
        rw [this]; exact f.2.2)
    simpa [movesOf] using next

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

private theorem tracked_congr (blk blk' : Nat → Nat) (r : Nat) (same : blk r = blk' r) :
    ∀ (es : List Event) (st st' : Keys), st.1 = st'.1 → st.2.length = st'.2.length → st.2[r]? = st'.2[r]? →
      (es.foldl (track blk) st).2[r]? = (es.foldl (track blk') st').2[r]?
  | [], _, _, _, _, h => h
  | .write j :: es, st, st', k, l, h =>
    tracked_congr blk blk' r same es _ _ (by simp [track,k]) (by simpa [track] using l) (by simpa [track] using h)
  | .rekey j :: es, st, st', k, l, h =>
    tracked_congr blk blk' r same es _ _ (by simp [track,k]) (by simpa [track] using l) (by simpa [track] using h)
  | .read :: es, st, st', k, l, h =>
    tracked_congr blk blk' r same es _ _ k (by simp [track,l]) (by
      simp only [track,← k,← l]
      rcases Nat.lt_trichotomy r st.2.length with lt | eq | gt
      · rw [List.getElem?_append_left lt,List.getElem?_append_left (l ▸ lt)]; exact h
      · subst eq; rw [List.getElem?_append_right (Nat.le_refl _),List.getElem?_append_right (Nat.le_of_eq l.symm),same,l]
      · rw [List.getElem?_eq_none (by simp; omega),List.getElem?_eq_none (by simp; omega)])

/-- The key a read is under depends on the order only through the block the read names. -/
theorem keyUnder_congr (events : List Event) (blk blk' : Nat → Nat) (r : Nat) (same : blk r = blk' r) :
    keyUnder events blk r = keyUnder events blk' r := by
  unfold keyUnder
  rw [tracked_congr blk blk' r same events ([],[]) ([],[]) rfl rfl rfl]

/-- The word that is the key of block j's key number k: one of N·n words, a slot of the memory. What
    is random about a key is the encoding of the block's data under it, the memory's word there. -/
def slotWord (N n j k : Nat) : Nat := j % N * n + k % n

theorem slotWord_lt {N n : Nat} (slots : 0 < N*n) (j k : Nat) : slotWord N n j k < N*n := by
  have pN : 0 < N := Nat.pos_of_ne_zero fun h => by simp [h] at slots
  have pn : 0 < n := Nat.pos_of_ne_zero fun h => by simp [h] at slots
  have a := Nat.mod_lt j pN
  have b := Nat.mod_lt k pn
  have : (j % N + 1) * n ≤ N * n := Nat.mul_le_mul_right n a
  rw [Nat.succ_mul] at this
  unfold slotWord; omega

theorem slotWord_block {N n : Nat} (slots : 0 < N*n) (j k : Nat) : slotWord N n j k / n = j % N := by
  have pn : 0 < n := Nat.pos_of_ne_zero fun h => by simp [h] at slots
  unfold slotWord
  rw [Nat.add_comm,Nat.add_mul_div_right _ _ pn,Nat.div_eq_of_lt (Nat.mod_lt k pn),Nat.zero_add]

/-- The writes and re-keys among the events: the keys drawn. -/
def keyCount (events : List Event) : Nat := events.countP (· != .read)

theorem lookup_mem {l : List (Nat × Nat)} {j u : Nat} (h : l.lookup j = some u) : (j,u) ∈ l := by
  induction l with
  | nil => cases h
  | cons p l ih =>
    obtain ⟨a,b⟩ := p
    simp only [List.lookup_cons] at h
    split at h
    · next eq => simp only [beq_iff_eq] at eq; cases h; simp [eq]
    · exact List.mem_cons_of_mem _ (ih h)

private theorem tracked_lt (blk : Nat → Nat) (B : Nat) (pos : 0 < B) : ∀ (es : List Event) (st : Keys),
    st.1.length + keyCount es ≤ B → (∀ p ∈ st.1, p.2 < B) → (∀ u ∈ st.2, u < B) →
    ∀ u ∈ (es.foldl (track blk) st).2, u < B
  | [], _, _, _, reads => reads
  | .write j :: es, st, le, keys, reads => tracked_lt blk B pos es _ (by simp [keyCount,track] at le ⊢; omega)
      (fun p m => by
        rcases List.mem_cons.mp m with rfl | m
        · simp [keyCount] at le ⊢; omega
        · exact keys p m) reads
  | .rekey j :: es, st, le, keys, reads => tracked_lt blk B pos es _ (by simp [keyCount,track] at le ⊢; omega)
      (fun p m => by
        rcases List.mem_cons.mp m with rfl | m
        · simp [keyCount] at le ⊢; omega
        · exact keys p m) reads
  | .read :: es, st, le, keys, reads => tracked_lt blk B pos es _ (by simpa [keyCount,track] using le) keys
      (fun u m => by
        rcases List.mem_append.mp m with m | m
        · exact reads u m
        · rw [List.mem_singleton.mp m]
          cases h : st.1.lookup (blk st.2.length) with
          | none => exact pos
          | some u' => exact keys _ (lookup_mem h))

/-- The key a read is under is one of the keys drawn. -/
theorem keyUnder_lt (events : List Event) (blk : Nat → Nat) (r : Nat) {n : Nat} (pos : 0 < n)
    (room : keyCount events ≤ n) : keyUnder events blk r < n := by
  unfold keyUnder
  cases h : (events.foldl (track blk) ([],[])).2[r]? with
  | none => exact pos
  | some u =>
    exact tracked_lt blk n pos events ([],[]) (by simpa using room) (by simp) (by simp) u (List.mem_of_getElem? h)

/-- For each key drawn so far, the key drawn by the write whose data it is a key of: a write's own,
    a re-key's that of the block's key before it. `ks`: each block's key in use, newest first. -/
def origins : List Event → List (Nat × Nat) → List Nat → List Nat
  | [], _, o => o
  | .write j :: es, ks, o => origins es ((j,o.length) :: ks) (o ++ [o.length])
  | .rekey j :: es, ks, o => origins es ((j,o.length) :: ks) (o ++ [o.getD ((ks.lookup j).getD 0) 0])
  | .read :: es, ks, o => origins es ks o

/-- The write whose data key number u is a key of, as the number of the key that write drew. -/
def origin (events : List Event) (u : Nat) : Nat := (origins events [] []).getD u 0

theorem origins_prefix : ∀ (es : List Event) (ks : List (Nat × Nat)) (o : List Nat), ∃ r, origins es ks o = o ++ r
  | [], _, o => ⟨[],by simp [origins]⟩
  | .write j :: es, ks, o => by
    obtain ⟨r,h⟩ := origins_prefix es ((j,o.length) :: ks) (o ++ [o.length])
    exact ⟨[o.length] ++ r,by rw [origins,h]; simp⟩
  | .rekey j :: es, ks, o => by
    obtain ⟨r,h⟩ := origins_prefix es ((j,o.length) :: ks) (o ++ [o.getD ((ks.lookup j).getD 0) 0])
    exact ⟨[o.getD ((ks.lookup j).getD 0) 0] ++ r,by rw [origins,h]; simp⟩
  | .read :: es, ks, o => by rw [origins]; exact origins_prefix es ks o

theorem origins_getD (es : List Event) (ks : List (Nat × Nat)) (o : List Nat) {u : Nat} (lt : u < o.length) :
    (origins es ks o).getD u 0 = o.getD u 0 := by
  obtain ⟨r,h⟩ := origins_prefix es ks o
  rw [h,List.getD_eq_getElem?_getD,List.getD_eq_getElem?_getD,List.getElem?_append_left lt]

/-- Where, among the words a device puts out (two for each write, its data and salt, and two for each
    read, its block and digest, in the events' order), read i's block is; its digest is the next. -/
def readAt : List Event → Nat → Nat
  | [], _ => 0
  | .write _ :: es, i => readAt es i + 2
  | .rekey _ :: es, i => readAt es i
  | .read :: _, 0 => 0
  | .read :: es, i+1 => readAt es i + 2

/-- Where the data of the write that drew key number u is; its salt is the next. -/
def writeAt : List Event → Nat → Nat
  | [], _ => 0
  | .write _ :: _, 0 => 0
  | .write _ :: es, u+1 => writeAt es u + 2
  | .rekey _ :: _, 0 => 0
  | .rekey _ :: es, u+1 => writeAt es u
  | .read :: es, u => writeAt es u + 2

/-! The messages of a prover that commits at the write that draws key number u with the word `c u`,
    names block `blk r` at read r and answers it `d r`, when block j's key number k is the word `κ j k`
    and read r's seed is the word `sd r`. -/

section
variable (c : Nat → Nat) (κ : Nat → Nat → Nat) (d : Nat → Nat) (blk : Nat → Nat) (sd : Nat → Nat)

/-- The events' messages, in order. -/
def script : List Event → Keys → List (List Nat)
  | [], _ => []
  | .write j :: es, st => [c st.1.length] :: [κ j st.1.length] :: script es (track blk st (.write j))
  | .rekey j :: es, st => [κ j st.1.length] :: script es (track blk st (.rekey j))
  | .read :: es, st => [blk st.2.length] :: [sd st.2.length] :: [d st.2.length] :: script es (track blk st .read)

/-- The verifier's coins among them: the keys and the seeds. -/
def coinWords : List Event → Keys → List Nat
  | [], _ => []
  | .write j :: es, st => κ j st.1.length :: coinWords es (track blk st (.write j))
  | .rekey j :: es, st => κ j st.1.length :: coinWords es (track blk st (.rekey j))
  | .read :: es, st => sd st.2.length :: coinWords es (track blk st .read)

/-- The prover's next message, from the events left, the number of reads before them and the messages
    since: a commitment, a read's index or its digest, and after the sample coin `reveal` of it. -/
def nextMessage (reveal : Nat → List Nat) : List Event → Nat → Nat → List (List Nat) → List Nat
  | [], _, _, ms => reveal ((ms.getLast?.bind List.head?).getD 0)
  | .write _ :: _, k, _, [] => [c k]
  | .write _ :: es, k, r, _ :: _ :: ms => nextMessage reveal es (k+1) r ms
  | .rekey _ :: es, k, r, _ :: ms => nextMessage reveal es (k+1) r ms
  | .read :: _, _, r, [] => [blk r]
  | .read :: _, _, r, [_,_] => [d r]
  | .read :: es, k, r, _ :: _ :: _ :: ms => nextMessage reveal es k (r+1) ms
  | _, _, _, _ => []

/-- The script follows in the run of a prover that sends `nextMessage`, under the coins `coinWords`
    and then the sample coin, when the wire carries every word; then what follows the pass (`bs`, L). -/
theorem follows_events {W : Widths} {R : Nat} (f : List (List Nat) → List Nat) (ω : Nat → Nat)
    (reveal : Nat → List Nat) (coin : Nat) (wc : ∀ j, Wire W.commitment [c j]) (wk : ∀ j k, Wire W.key [κ j k])
    (wi : ∀ r, r < R → Wire W.index [blk r]) (ws : ∀ r, r < R → Wire W.seed [sd r]) (wd : ∀ r, Wire W.digest [d r])
    (wn : Wire W.coin [coin]) (wo : Wire W.opening (reveal coin)) (bs : List (Bool × Nat)) (L : List (List Nat)) :
    ∀ (es : List Event) (st : Keys) (pre : List (List Nat)) (k : Nat),
      (∀ x, x.length < (turns es).length → f (pre ++ x) = nextMessage c d blk reveal es st.1.length st.2.length x) →
      (∀ i w, (coinWords κ blk sd es st ++ [coin])[i]? = some w → ω (k+i) = w) →
      st.2.length + es.count .read ≤ R →
      Follows f ω (pre ++ (script c κ d blk sd es st ++ [[coin],reveal coin]))
        (k + ((coinWords κ blk sd es st).length + 1)) bs L →
      Follows f ω pre k (wturns W es ++ bs) (script c κ d blk sd es st ++ [[coin],reveal coin] ++ L)
  | [], st, pre, k, next, coins, _, cont => by
    have c0 := coins 0 coin (by simp [coinWords])
    have n1 := next [[coin]] (by simp [turns])
    simp [nextMessage] at n1
    exact ⟨by rw [← c0]; rfl,wn,n1,wo,by simpa [script,coinWords] using cont⟩
  | .write j :: es, st, pre, k, next, coins, le, cont => by
    have c0 := coins 0 (κ j st.1.length) (by simp [coinWords])
    have n0 := next [] (by simp [turns,Event.turns] <;> omega)
    simp [nextMessage] at n0
    refine ⟨n0,wc _,by rw [← c0]; rfl,wk _ _,?_⟩
    exact follows_events f ω reveal coin wc wk wi ws wd wn wo bs L es (track blk st (.write j)) _ (k+1)
      (fun x lt => by
        simpa [nextMessage,track] using next ([c st.1.length] :: [κ j st.1.length] :: x)
          (by simp [turns,Event.turns] at lt ⊢; omega))
      (fun i w h => by
        have := coins (i+1) w (by simpa [coinWords] using h)
        rwa [Nat.add_assoc,Nat.add_comm 1])
      (by simpa [track] using le)
      (by
        have e : k + 1 + ((coinWords κ blk sd es (track blk st (.write j))).length + 1) =
            k + ((coinWords κ blk sd (.write j :: es) st).length + 1) := by simp [coinWords]; omega
        rw [e]; simpa [script] using cont)
  | .rekey j :: es, st, pre, k, next, coins, le, cont => by
    have c0 := coins 0 (κ j st.1.length) (by simp [coinWords])
    refine ⟨by rw [← c0]; rfl,wk _ _,?_⟩
    exact follows_events f ω reveal coin wc wk wi ws wd wn wo bs L es (track blk st (.rekey j)) _ (k+1)
      (fun x lt => by
        simpa [nextMessage,track] using next ([κ j st.1.length] :: x) (by simp [turns,Event.turns] at lt ⊢; omega))
      (fun i w h => by
        have := coins (i+1) w (by simpa [coinWords] using h)
        rwa [Nat.add_assoc,Nat.add_comm 1])
      (by simpa [track] using le)
      (by
        have e : k + 1 + ((coinWords κ blk sd es (track blk st (.rekey j))).length + 1) =
            k + ((coinWords κ blk sd (.rekey j :: es) st).length + 1) := by simp [coinWords]; omega
        rw [e]; simpa [script] using cont)
  | .read :: es, st, pre, k, next, coins, le, cont => by
    have lt : st.2.length < R := by simp at le; omega
    have c0 := coins 0 (sd st.2.length) (by simp [coinWords])
    have n0 := next [] (by simp [turns,Event.turns] <;> omega)
    have n2 := next [[blk st.2.length],[sd st.2.length]] (by simp [turns,Event.turns] <;> omega)
    simp [nextMessage] at n0 n2
    refine ⟨n0,wi _ lt,by rw [← c0]; rfl,ws _ lt,by simpa using n2,wd _,?_⟩
    exact follows_events f ω reveal coin wc wk wi ws wd wn wo bs L es (track blk st .read) _ (k+1)
      (fun x lt => by
        simpa [nextMessage,track] using next ([blk st.2.length] :: [sd st.2.length] :: [d st.2.length] :: x)
          (by simp [turns,Event.turns] at lt ⊢; omega))
      (fun i w h => by
        have := coins (i+1) w (by simpa [coinWords] using h)
        rwa [Nat.add_assoc,Nat.add_comm 1])
      (by simp [track] at le ⊢; omega)
      (by
        have e : k + 1 + ((coinWords κ blk sd es (track blk st .read)).length + 1) =
            k + ((coinWords κ blk sd (.read :: es) st).length + 1) := by simp [coinWords]; omega
        rw [e]; simpa [script] using cont)

/-- The reads the verifier sees in the script: read r of block `blk r`, under the commitment of the
    write its key is a key of (`orig`) and the key it is under, with seed `sd r` and the digest `d r`. -/
def scriptReads (orig : Nat → Nat) (under : List Nat) : List Read :=
  under.mapIdx fun r u => ⟨blk r,c (orig u),κ (blk r) u,sd r,d r⟩

/-- The view holds what the events so far fix: each block's key in use, and for each block written
    the commitment of the write its key in use is a key of (`og`: the write a key is a key of). -/
def Tracks (og : Nat → Nat) (st : Keys) (o : List Nat) (v : View) : Prop :=
  o.length = st.1.length ∧
  (∀ j x, v.data.lookup j = some x → ∃ u, st.1.lookup j = some u ∧ u < o.length ∧ x = c (og u)) ∧
  ∀ j, v.keys.lookup j = (st.1.lookup j).map (κ j)

/-- If the script's messages parse, the reads are those, and the view still tracks the events. The
    events `more` come after these. ONE execution. -/
theorem view_script (rest : List (List Nat)) (more : List Event) (og : Nat → Nat) :
    ∀ (es : List Event) (st : Keys) (o : List Nat) (v0 v : View) (rest' : List (List Nat)),
    og = (fun u => (origins (es ++ more) st.1 o).getD u 0) → Tracks c κ og st o v0 →
    v0.reads = scriptReads c κ d blk sd og st.2 →
    view es (script c κ d blk sd es st ++ rest) v0 = some (v,rest') →
    rest' = rest ∧ v.reads = scriptReads c κ d blk sd og (es.foldl (track blk) st).2 ∧
      Tracks c κ og (es.foldl (track blk) st) (origins es st.1 o) v
  | [], st, o, v0, v, rest', _, tr, reads, parsed => by
    simp only [script,List.nil_append,view,Option.some.injEq,Prod.mk.injEq] at parsed
    exact ⟨parsed.2.symm,parsed.1 ▸ reads,parsed.1 ▸ tr⟩
  | .write j :: es, st, o, v0, v, rest', hog, ⟨len,data,keys⟩, reads, parsed => by
    simp only [script,List.cons_append,view] at parsed
    have e : track blk st (.write j) = ((j,o.length) :: st.1,st.2) := by simp [track,len]
    have hog' : og = fun u => (origins (es ++ more) ((j,o.length) :: st.1) (o ++ [o.length])).getD u 0 := hog
    have old : ∀ u, u < o.length → og u = o.getD u 0 := fun u lt => by rw [hog]; exact origins_getD _ _ _ lt
    have new : og o.length = o.length := by
      rw [hog']
      exact (origins_getD (es ++ more) ((j,o.length) :: st.1) (o ++ [o.length]) (u := o.length) (by simp)).trans
        (by simp [List.getD_eq_getElem?_getD])
    rw [List.foldl_cons,e]
    rw [e,← len] at parsed
    refine view_script rest more og es _ (o ++ [o.length])
      {v0 with data := (j,c o.length) :: v0.data, keys := (j,κ j o.length) :: v0.keys} v rest' hog'
      ⟨by simp [len],?_,?_⟩ reads parsed
    · intro j' x h
      simp only [List.lookup_cons] at h ⊢
      split at h
      · cases h; exact ⟨o.length,rfl,by simp,by rw [new]⟩
      · obtain ⟨u,at_,lt,eq⟩ := data _ _ h
        exact ⟨u,at_,by simp; omega,eq⟩
    · intro j'
      simp only [List.lookup_cons]
      split
      · next eq => simp only [beq_iff_eq] at eq; simp [eq,len]
      · exact keys j'
  | .rekey j :: es, st, o, v0, v, rest', hog, ⟨len,data,keys⟩, reads, parsed => by
    simp only [script,List.cons_append,view] at parsed
    have e : track blk st (.rekey j) = ((j,o.length) :: st.1,st.2) := by simp [track,len]
    have hog' : og = fun u => (origins (es ++ more) ((j,o.length) :: st.1)
        (o ++ [o.getD ((st.1.lookup j).getD 0) 0])).getD u 0 := hog
    have old : ∀ u, u < o.length → og u = o.getD u 0 := fun u lt => by rw [hog]; exact origins_getD _ _ _ lt
    have new : og o.length = o.getD ((st.1.lookup j).getD 0) 0 := by
      rw [hog']
      exact (origins_getD (es ++ more) ((j,o.length) :: st.1) (o ++ [o.getD ((st.1.lookup j).getD 0) 0])
        (u := o.length) (by simp)).trans (by simp [List.getD_eq_getElem?_getD])
    rw [List.foldl_cons,e]
    rw [e,← len] at parsed
    refine view_script rest more og es _ (o ++ [o.getD ((st.1.lookup j).getD 0) 0])
      {v0 with keys := (j,κ j o.length) :: v0.keys} v rest' hog' ⟨by simp [len],?_,?_⟩ reads parsed
    · intro j' x h
      obtain ⟨u,at_,lt,eq⟩ := data _ _ h
      simp only [List.lookup_cons]
      split
      · next same =>
        simp only [beq_iff_eq] at same
        subst same
        exact ⟨o.length,rfl,by simp,by rw [eq,new,at_,old u lt]; rfl⟩
      · exact ⟨u,at_,by simp; omega,eq⟩
    · intro j'
      simp only [List.lookup_cons]
      split
      · next eq => simp only [beq_iff_eq] at eq; simp [eq,len]
      · exact keys j'
  | .read :: es, st, o, v0, v, rest', hog, ⟨len,data,keys⟩, reads, parsed => by
    simp only [script,List.cons_append,view] at parsed
    cases hc : v0.data.lookup (blk st.2.length) with
    | none => simp [hc] at parsed
    | some c' =>
      cases hl : st.1.lookup (blk st.2.length) with
      | none => simp [hc,keys,hl] at parsed
      | some u =>
        simp only [hc,keys,hl,Option.map_some,Option.bind_eq_bind,Option.bind_some] at parsed
        obtain ⟨u',at_,lt,eq⟩ := data _ _ hc
        rw [hl] at at_; cases at_
        exact view_script rest more og es (track blk st .read) o
          {v0 with reads := v0.reads ++ [⟨blk st.2.length,c',κ (blk st.2.length) u,sd st.2.length,d st.2.length⟩]}
          v rest' hog ⟨len,data,keys⟩ (by simp [track,hl,scriptReads,List.mapIdx_concat,reads,eq]) parsed

end

end Constructions.ForcedReads
