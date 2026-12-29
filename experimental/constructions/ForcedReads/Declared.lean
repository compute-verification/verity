import constructions.ForcedReads.Scripted

/-! The declared events and the keys they put each read under, and the messages of a scripted
    prover for any declared events. ONE execution throughout; no assumption. -/
set_option autoImplicit false
namespace Constructions.ForcedReads
open Verity
open Rounds Rounds.Execution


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

theorem lookup_mem {α : Type} {l : List (Nat × α)} {j : Nat} {u : α} (h : l.lookup j = some u) : (j,u) ∈ l := by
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
    (reveal : Nat → List Nat) (coin : Nat) (wc : ∀ j, InWidth W.commitment [c j]) (wk : ∀ j k, InWidth W.key [κ j k])
    (wi : ∀ r, r < R → InWidth W.index [blk r]) (ws : ∀ r, r < R → InWidth W.challenge [sd r]) (wd : ∀ r, InWidth W.digest [d r])
    (wn : InWidth W.coin [coin]) (wo : InWidth W.opening (reveal coin)) (bs : List (Bool × Nat)) (L : List (List Nat)) :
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
