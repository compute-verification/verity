import constructions.ForcedReads.Protocol

/-! The declared events: the keys they draw and put each read under, the write each key is a key of,
    and where each event's words fall among the words a device puts out. Functions of the events
    alone; no assumption. -/
set_option autoImplicit false
namespace Verity.ForcedReads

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

private theorem lookup_mem {l : List (Nat × Nat)} {j u : Nat} (h : l.lookup j = some u) : (j,u) ∈ l := by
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

/-- The number of keys drawn when the device has put out ℓ words: a write's key follows its two
    words; a re-key's is counted as soon as the words before it are out. -/
def keysBy : List Event → Nat → Nat
  | [], _ => 0
  | .write _ :: es, ℓ => if 2 ≤ ℓ then keysBy es (ℓ-2) + 1 else 0
  | .rekey _ :: es, ℓ => keysBy es ℓ + 1
  | .read :: es, ℓ => if 2 ≤ ℓ then keysBy es (ℓ-2) else 0

/-- Key number u is drawn by a write. -/
def writeKey : List Event → Nat → Bool
  | [], _ => false
  | .write _ :: _, 0 => true
  | .write _ :: es, u+1 => writeKey es u
  | .rekey _ :: _, 0 => false
  | .rekey _ :: es, u+1 => writeKey es u
  | .read :: es, u => writeKey es u

private theorem origins_le : ∀ (es : List Event) (ks : List (Nat × Nat)) (o : List Nat),
    (∀ p ∈ ks, p.2 < o.length) → (∀ i, o.getD i 0 ≤ i) → ∀ i, (origins es ks o).getD i 0 ≤ i
  | [], _, _, _, le => le
  | .write j :: es, ks, o, keys, le => origins_le es _ _ (fun p m => by
      rcases List.mem_cons.mp m with rfl | m
      · simp
      · have := keys p m; simp; omega) (fun i => by
      rcases Nat.lt_trichotomy i o.length with lt | eq | gt
      · rw [List.getD_eq_getElem?_getD,List.getElem?_append_left lt,← List.getD_eq_getElem?_getD]; exact le i
      · subst eq; simp
      · rw [List.getD_eq_getElem?_getD,List.getElem?_eq_none (by simp; omega)]; exact Nat.zero_le _)
  | .rekey j :: es, ks, o, keys, le => origins_le es _ _ (fun p m => by
      rcases List.mem_cons.mp m with rfl | m
      · simp
      · have := keys p m; simp; omega) (fun i => by
      rcases Nat.lt_trichotomy i o.length with lt | eq | gt
      · rw [List.getD_eq_getElem?_getD,List.getElem?_append_left lt,← List.getD_eq_getElem?_getD]; exact le i
      · subst eq
        simp only [List.getD_eq_getElem?_getD,List.getElem?_append_right (Nat.le_refl _),Nat.sub_self,
          List.getElem?_cons_zero,Option.getD_some]
        cases h : ks.lookup j with
        | none =>
          have := le 0
          simp only [List.getD_eq_getElem?_getD] at this
          show o[0]?.getD 0 ≤ o.length
          omega
        | some k =>
          have lt := keys _ (lookup_mem h)
          have := le k
          simp only [List.getD_eq_getElem?_getD] at this
          simp only [Option.getD_some]
          omega
      · rw [List.getD_eq_getElem?_getD,List.getElem?_eq_none (by simp; omega)]; exact Nat.zero_le _)
  | .read :: es, ks, o, keys, le => origins_le es ks o keys le

/-- The write a key is a key of drew a key no later than it. -/
theorem origin_le (events : List Event) (u : Nat) : origin events u ≤ u :=
  origins_le events [] [] (by simp) (by simp) u

end Verity.ForcedReads
