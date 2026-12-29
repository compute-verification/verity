import constructions.ForcedReads.Device

/-! The resealing rules, for a writer and a device that decodes.

    The data of a block is written before the block's key is drawn: by the writer, before the pass, or
    by the device, after whatever it has loaded. The memory holds a pair's word only once the pair's
    key is drawn (`Device.Hardware`): a device carries into a pass any function of the words under
    the keys drawn before it. Then the data of a write does not vary with the words under its own key
    or any later one (`data_before_key`), under both rules the data of every credited
    block does not vary with the word under any key in use (`credited_data_before_keys`), and the
    family of memories given the words under keys no longer in use has the two properties the pass's
    count asks of it (`under_rules`). The first two are about ONE pair of executions that differ in
    some of the memory's words. -/
set_option autoImplicit false
namespace Constructions.ForcedReads
open Verity Common
open Verity.PoUS

/-- Two memories take the same steps until p words are out, if until then the device's calls about
    the memory and its decode calls are answered alike and the reads it has named are of slots that
    hold the same word. -/
theorem same_prefix {n q r D R Z : Nat} {Call : Type} (pos : Fin R → Nat) (slot : Fin R → Nat → Fin n)
    (ask : Had r R Z q D → Step Call Z q) (tells tells' : Call → Fin r)
    (Dec Dec' : List Nat → Call → Option ((Nat × Fin q) × Nat)) (M M' : Fin n → Fin q) (v : Fin R → Fin D)
    (z : Fin R → Fin Z) (H0 : Fin Z × Fin q → Fin D) (p : Nat)
    (calls : ∀ g x, g.sent.length < p → ask g = .inl x → tells x = tells' x)
    (decodes : ∀ (g : Had r R Z q D) x, g.sent.length < p → Dec g.sent x = Dec' g.sent x)
    (named : ∀ (i : Fin R) (j : Nat), pos i + 1 < p → M (slot i j) = M' (slot i j)) :
    ∀ (t : Nat) (g : Had r R Z q D), (play ask tells (hashAt pos slot (M,v) z H0) Dec t g).sent.take p =
      (play ask tells' (hashAt pos slot (M',v) z H0) Dec' t g).sent.take p := by
  intro t
  induction t with
  | zero => exact fun _ => rfl
  | succ t ih =>
    intro g
    by_cases lt : g.sent.length < p
    · have same : step ask tells (hashAt pos slot (M,v) z H0) Dec g = step ask tells' (hashAt pos slot (M',v) z H0) Dec' g := by
        cases hk : ask g with
        | inl x => simp [step,hk,calls g x lt hk,decodes g x lt]
        | inr y =>
          cases y with
          | inr w => simp [step,hk]
          | inl c =>
            have : hashAt pos slot (M,v) z H0 g.sent c = hashAt pos slot (M',v) z H0 g.sent c := by
              obtain ⟨c1,c2⟩ := c
              unfold hashAt
              cases hr : resolve pos z g.sent c1 with
              | none => rfl
              | some i => simp [named i _ (by have := (resolve_some hr).1; omega)]
            simp [step,hk,this]
      rw [play,play,same]
      exact ih _
    · obtain ⟨_,_,s,_,eq,_⟩ := grows ask tells (hashAt pos slot (M,v) z H0) Dec (t+1) g
      obtain ⟨_,_,s',_,eq',_⟩ := grows ask tells' (hashAt pos slot (M',v) z H0) Dec' (t+1) g
      rw [eq,eq',List.take_append_of_le_length (by omega),List.take_append_of_le_length (by omega)]

/-! The keys drawn when a device has put out so many words. -/

/-- Key number u is drawn by a write. -/
def writeKey : List Event → Nat → Bool
  | [], _ => false
  | .write _ :: _, 0 => true
  | .write _ :: es, u+1 => writeKey es u
  | .rekey _ :: _, 0 => false
  | .rekey _ :: es, u+1 => writeKey es u
  | .read :: es, u => writeKey es u

/-- Until a write's data and salt are out, the keys drawn are those before its own. -/
theorem keysBy_write : ∀ (es : List Event) (u ℓ : Nat), writeKey es u = true → ℓ ≤ writeAt es u + 1 → keysBy es ℓ ≤ u
  | [], _, _, wk, _ => by cases wk
  | .write _ :: _, 0, ℓ, _, le => by simp [writeAt] at le; simp [keysBy]; omega
  | .write _ :: es, u+1, ℓ, wk, le => by
    have := keysBy_write es u (ℓ-2) wk (by simp [writeAt] at le; omega)
    simp only [keysBy]; split <;> omega
  | .rekey _ :: _, 0, _, wk, _ => by cases wk
  | .rekey _ :: es, u+1, ℓ, wk, le => by
    have := keysBy_write es u ℓ wk (by simpa [writeAt] using le)
    simp only [keysBy]; omega
  | .read :: es, u, ℓ, wk, le => by
    have := keysBy_write es u (ℓ-2) wk (by simp [writeAt] at le; omega)
    simp only [keysBy]; split <;> omega

private theorem tracked_keeps (blk : Nat → Nat) : ∀ (es : List Event) (st : Keys) (k : Nat), k < st.2.length →
    (es.foldl (track blk) st).2[k]? = st.2[k]?
  | [], _, _, _ => rfl
  | .write j :: es, st, k, lt => tracked_keeps blk es _ k (by simpa [track] using lt)
  | .rekey j :: es, st, k, lt => tracked_keeps blk es _ k (by simpa [track] using lt)
  | .read :: es, st, k, lt => by
    rw [List.foldl_cons,tracked_keeps blk es _ k (by simp [track]; omega)]
    simp [track,List.getElem?_append_left lt]

private theorem lookup_lt {l : List (Nat × Nat)} {j u B : Nat} (all : ∀ p ∈ l, p.2 < B) (h : l.lookup j = some u) :
    u < B := by
  induction l with
  | nil => cases h
  | cons p l ih =>
    obtain ⟨a,b⟩ := p
    simp only [List.lookup_cons] at h
    split at h
    · cases h; exact all (a,_) List.mem_cons_self
    · exact ih (fun p m => all p (List.mem_cons_of_mem _ m)) h

private theorem under_lt (blk : Nat → Nat) : ∀ (es : List Event) (st : Keys) (i u : Nat),
    (∀ p ∈ st.1, p.2 < st.1.length) → 0 < st.1.length + u → writeKey es u = true → readAt es i ≤ writeAt es u →
    ∀ x, (es.foldl (track blk) st).2[st.2.length + i]? = some x → x < st.1.length + u
  | [], _, _, _, _, _, wk, _, _, _ => by cases wk
  | .write j :: es, st, i, 0, _, _, _, le, _, _ => by simp [readAt,writeAt] at le
  | .write j :: es, st, i, u+1, keys, _, wk, le, x, at_ => by
    have := under_lt blk es (track blk st (.write j)) i u (fun p m => by
      have m' : p = (j,st.1.length) ∨ p ∈ st.1 := by simpa [track] using m
      show p.2 < (track blk st (.write j)).1.length
      simp only [track,List.length_cons]
      rcases m' with rfl | m'
      · exact Nat.lt_succ_self _
      · exact Nat.lt_succ_of_lt (keys p m')) (by simp only [track,List.length_cons]; omega) wk
      (by simpa [readAt,writeAt] using le) x at_
    simp only [track,List.length_cons] at this; omega
  | .rekey j :: es, st, i, 0, _, _, wk, _, _, _ => by cases wk
  | .rekey j :: es, st, i, u+1, keys, _, wk, le, x, at_ => by
    have := under_lt blk es (track blk st (.rekey j)) i u (fun p m => by
      have m' : p = (j,st.1.length) ∨ p ∈ st.1 := by simpa [track] using m
      show p.2 < (track blk st (.rekey j)).1.length
      simp only [track,List.length_cons]
      rcases m' with rfl | m'
      · exact Nat.lt_succ_self _
      · exact Nat.lt_succ_of_lt (keys p m')) (by simp only [track,List.length_cons]; omega) wk
      (by simpa [readAt,writeAt] using le) x at_
    simp only [track,List.length_cons] at this; omega
  | .read :: es, st, 0, u, keys, pos, _, _, x, at_ => by
    rw [List.foldl_cons,Nat.add_zero,tracked_keeps blk es _ _ (by simp [track])] at at_
    simp only [track,List.getElem?_append_right (Nat.le_refl _),Nat.sub_self,List.getElem?_cons_zero,
      Option.some.injEq] at at_
    subst at_
    cases h : st.1.lookup (blk st.2.length) with
    | none => exact pos
    | some u' => have := lookup_lt keys h; simp; omega
  | .read :: es, st, i+1, u, keys, pos, wk, le, x, at_ =>
    under_lt blk es (track blk st .read) i u keys pos wk (by simpa [readAt,writeAt] using le) x
      (by rw [List.foldl_cons] at at_; rw [← at_]; congr 1; simp [track]; omega)

/-- A read whose block is out before a write's data is under a key drawn before the write's, when
    the events do not begin with a read. -/
theorem keyUnder_before {events : List Event} (starts : events.head? ≠ some .read) (blk : Nat → Nat) {i u : Nat}
    (lt : i < events.count .read) (wk : writeKey events u = true) (le : readAt events i ≤ writeAt events u) :
    keyUnder events blk i < u := by
  have len : i < (events.foldl (track blk) ([],[])).2.length := by rw [length_tracked]; simpa using lt
  unfold keyUnder
  cases h : (events.foldl (track blk) ([],[])).2[i]? with
  | none => rw [List.getElem?_eq_none_iff] at h; omega
  | some x =>
    show x < u
    match events, u with
    | [], _ => cases wk
    | .read :: _, _ => exact absurd rfl starts
    | .write j :: es, 0 => simp [readAt,writeAt] at le
    | .rekey j :: es, 0 => cases wk
    | .write j :: es, u+1 =>
      have := under_lt blk es (track blk ([],[]) (.write j)) i u (by simp [track]) (by simp [track]; omega) wk
        (by simpa [readAt,writeAt] using le) x (by simpa [track] using h)
      simp only [track,List.length_cons,List.length_nil] at this; omega
    | .rekey j :: es, u+1 =>
      have := under_lt blk es (track blk ([],[]) (.rekey j)) i u (by simp [track]) (by simp [track]; omega) wk
        (by simpa [readAt,writeAt] using le) x (by simpa [track] using h)
      simp only [track,List.length_cons,List.length_nil] at this; omega

section
variable {N n R Z Q D k Load space b : Nat}
variable (dev : Device (N*n) R Z Q D k Load space b) (z : Fin R → Fin Z) (H0 : Fin Z × Fin Q → Fin D) (events : List Event) (slots : 0 < N*n)

/-- **The memory holds a pair's word only once the pair's key is drawn** (hardware). `before`: the keys
    drawn before the pass. What the device carries into the pass varies only with the words under
    those keys, any of them, in use or not; and what a load or a forward call made when it has put
    out the words it has tells it varies only with those and the words under the keys of the pass
    drawn by then. -/
def Device.Hardware (before : Nat) : Prop :=
  (∀ M M', (∀ σ : Fin (N*n), σ.val % n < before → M σ = M' σ) → dev.held M = dev.held M') ∧
  ∀ M M' (g : Had (2^b) R Z Q D) (s : List (Fin Z)) call, dev.next (dev.held M) g s = .inl call →
    (∀ σ : Fin (N*n), σ.val % n < max before (keysBy events g.sent.length) → M σ = M' σ) →
    dev.tells M call = dev.tells M' call

/-- `Hardware`, and the same of the writer: what it writes at the write that draws key u does not vary
    with the words under key u or a later one. In a run of passes whose writers are the run's, the
    second follows from the first of the earlier passes (`run_causal`). -/
def Device.Causal (before : Nat) : Prop :=
  dev.Hardware events before ∧
  ∀ M M' u, (∀ σ : Fin (N*n), σ.val % n < u → M σ = M' σ) → dev.prior M u = dev.prior M' u

private theorem origins_le : ∀ (es : List Event) (ks : List (Nat × Nat)) (o : List Nat),
    (∀ p ∈ ks, p.2 < o.length) → (∀ i, o.getD i 0 ≤ i) → ∀ i, (origins es ks o).getD i 0 ≤ i
  | [], _, _, _, le => le
  | .write j :: es, ks, o, small, le => origins_le es _ _
      (fun p m => by
        rcases List.mem_cons.mp m with rfl | m
        · simp
        · have := small p m; simp; omega)
      (fun i => by
        rcases Nat.lt_trichotomy i o.length with lt | rfl | gt
        · simpa [List.getD_eq_getElem?_getD,List.getElem?_append_left lt] using le i
        · simp [List.getD_eq_getElem?_getD]
        · simp [List.getD_eq_getElem?_getD,List.getElem?_eq_none (show (o ++ [o.length]).length ≤ i by simp; omega)])
  | .rekey j :: es, ks, o, small, le => origins_le es _ _
      (fun p m => by
        rcases List.mem_cons.mp m with rfl | m
        · simp
        · have := small p m; simp; omega)
      (fun i => by
        rcases Nat.lt_trichotomy i o.length with lt | rfl | gt
        · simpa [List.getD_eq_getElem?_getD,List.getElem?_append_left lt] using le i
        · have prev : (ks.lookup j).getD 0 ≤ o.length := by
            cases h : ks.lookup j with
            | none => exact Nat.zero_le _
            | some u => exact Nat.le_of_lt (small _ (lookup_mem h))
          have := le ((ks.lookup j).getD 0)
          simp [List.getD_eq_getElem?_getD] at this ⊢; omega
        · have none : (o ++ [o.getD ((ks.lookup j).getD 0) 0])[i]? = none :=
            List.getElem?_eq_none (by simp; omega)
          rw [List.getD_eq_getElem?_getD,none]; exact Nat.zero_le _)
  | .read :: es, ks, o, small, le => origins_le es ks o small le

/-- The write whose data a key is a key of drew a key no later than it. -/
theorem origin_le (events : List Event) (u : Nat) : origin events u ≤ u :=
  origins_le events [] [] (by simp) (by simp) u

/-- Under `Causal`, what a decode call returns does not vary with the words of the pairs whose keys
    are not drawn: the pair's key is drawn, and its data was written no later. -/
theorem Device.Causal.decs {before : Nat} (causal : dev.Causal events before) (M M' : Fin (N*n) → Fin Q) (sent : List Nat)
    (call : Fin Load ⊕ (Fin (N*n) × Fin k) ⊕ (Fin (N*n) × Fin Q))
    (same : ∀ σ : Fin (N*n), σ.val % n < keysBy events sent.length → M σ = M' σ) :
    dev.decs events M sent call = dev.decs events M' sent call := by
  unfold Device.decs decAt
  cases decodeOf call with
  | none => rfl
  | some c =>
    simp only [Option.map_some,Option.some.injEq,Prod.mk.injEq,true_and,Device.decodes]
    by_cases h : c.1 ∈ dev.opens ∧ c.1.val % n < keysBy events sent.length
    · have writer := causal.2 M M' (origin events (c.1.val % n)) fun σ lt =>
        same σ (Nat.lt_of_lt_of_le lt (Nat.le_trans (origin_le events _) (Nat.le_of_lt h.2)))
      simp only [h,and_self,↓reduceIte,Device.dataWord,writer,same c.1 h.2]
    · simp only [h,↓reduceIte]

/-- **Data is fixed before its key.** The data and salt of a write, the writer's or the words the
    device puts out, do not vary with the words of the pairs under the write's own key or any key
    drawn after it: on two executions whose memories hold the same words under every earlier key,
    they are the same. So the word under each key is still uniform given the data it encodes. The
    device may carry into the pass any function of the words under the keys drawn before it
    (`before`); `own`: a write that is not the writer's is a write of the pass. ONE pair of
    executions. Hardware: `Causal`. No other assumption: the events have R reads and at most n keys,
    and do not begin with a read. -/
theorem data_before_key {before : Nat} (causal : dev.Causal events before) (reads : events.count .read = R)
    (room : keyCount events ≤ n) (starts : events.head? ≠ some .read) {u : Nat} (wk : writeKey events u = true)
    (M M' : Fin (N*n) → Fin Q) (own : dev.prior M u = none → before ≤ u)
    (v : Fin R → Fin D) (same : ∀ σ : Fin (N*n), σ.val % n < u → M σ = M' σ) :
    dataAt dev z H0 events slots (M,v) u = dataAt dev z H0 events slots (M',v) u ∧
      saltAt dev z H0 events slots (M,v) u = saltAt dev z H0 events slots (M',v) u := by
  have writer := causal.2 M M' u same
  cases hp : dev.prior M u with
  | some pr => simp only [dataAt,saltAt,Device.dataWord,Device.saltWord,← writer,hp,and_self]
  | none =>
  have le := own hp
  have pn : 0 < n := Nat.pos_of_ne_zero fun h => by simp [h] at slots
  have held : dev.held M = dev.held M' := causal.1.1 M M' fun σ lt => same σ (Nat.lt_of_lt_of_le lt le)
  have pre := same_prefix (posOf events) (slotOf events slots)
    (fun g => dev.next (dev.held M) g (seen (posOf events) z g.sent.length)) (dev.tells M) (dev.tells M')
    (dev.decs events M) (dev.decs events M') M M' v z H0 (writeAt events u + 2)
    (fun g x lt hk => causal.1.2 M M' g _ x hk fun σ drawn =>
      same σ (Nat.lt_of_lt_of_le drawn (Nat.max_le.mpr ⟨le,keysBy_write events u _ wk (by omega)⟩)))
    (fun g x lt => causal.decs dev events M M' g.sent x fun σ drawn =>
      same σ (Nat.lt_of_lt_of_le drawn (keysBy_write events u _ wk (by omega))))
    (fun i j lt => same _ (by
      have before : readAt events i.val ≤ writeAt events u := by
        have : readAt events i.val + 1 < writeAt events u + 2 := lt
        omega
      have under := keyUnder_before starts (fun _ => j % N) (by rw [reads]; exact i.is_lt) wk before
      have small := keyUnder_lt events (fun _ => j % N) i.val pn room
      show slotWord N n j (keyUnder events (fun _ => j % N) i.val) % n < u
      unfold slotWord
      rwa [Nat.mul_add_mod_self_right,Nat.mod_mod,Nat.mod_eq_of_lt small]))
    dev.steps {}
  have at_ : ∀ k, k < writeAt events u + 2 → (dev.ends z H0 events slots (M,v)).sent.getD k 0 =
      (dev.ends z H0 events slots (M',v)).sent.getD k 0 := fun k lt => by
    have := congrArg (fun l => l[k]?) pre
    simp only [List.getElem?_take,lt,↓reduceIte] at this
    simp only [Device.ends,endState,List.getD_eq_getElem?_getD]
    rw [← held,this]
  simp only [dataAt,saltAt,Device.dataWord,Device.saltWord,← writer,hp]
  exact ⟨congrArg (· % Q) (at_ _ (by omega)),at_ _ (by omega)⟩

private theorem writeKey_take : ∀ (es : List Event) (a x : Nat), es[a]? = some (.write x) →
    writeKey es (keyCount (es.take a)) = true
  | [], _, _, h => by simp at h
  | e :: es, 0, x, h => by simp at h; subst h; rfl
  | e :: es, a+1, x, h => by
    have := writeKey_take es a x (by simpa using h)
    cases e <;> simpa [keyCount,writeKey] using this

private theorem keyCount_take : ∀ (es : List Event) (a b x : Nat), a < b → es[a]? = some (.write x) →
    keyCount (es.take a) < keyCount (es.take b)
  | [], _, _, _, _, h => by simp at h
  | e :: es, 0, b+1, x, _, h => by simp at h; subst h; simp [keyCount]
  | e :: es, a+1, b+1, x, lt, h => by
    have := keyCount_take es a b x (by omega) (by simpa using h)
    simp only [keyCount,List.take_succ_cons,List.countP_cons] at this ⊢
    omega

/-- Under both rules, memories that differ only at pairs under keys in use at a time t hold the same
    words under every key drawn before the write of a block credited at t. -/
private theorem agree_before_credit (es : Timed) (sorted : es.Pairwise fun a b => a.1 ≤ b.1) {P T t : Nat}
    (r1 : KeysExpire es P T) (le : t ≤ T) (M M' : Fin (N*n) → Fin Q)
    (differ : ∀ σ : Fin (N*n), M σ ≠ M' σ → ∃ y ∈ blocks es, ∃ k b, keyTime es y t = some k ∧
      (es[b]? = some (k,Event.write y) ∨ es[b]? = some (k,Event.rekey y)) ∧
      σ.val % n = keyCount ((es.map (·.2)).take b))
    {x d a : Nat} (credited : Credited P es x t) (dx : dataTime es x t = some d) (at_ : es[a]? = some (d,Event.write x))
    (σ : Fin (N*n)) (lt : σ.val % n < keyCount ((es.map (·.2)).take a)) : M σ = M' σ := by
  have wr : (es.map (·.2))[a]? = some (Event.write x) := by simp [at_]
  refine Classical.byContradiction fun ne => ?_
  obtain ⟨y,mem,k,b,ky,hb,slot⟩ := differ σ ne
  have dk := data_before_keys r1 le x credited y mem d k dx ky
  have ab : a < b := by
    rcases Nat.lt_or_ge a b with h | h
    · exact h
    · obtain ⟨la,ea⟩ := List.getElem?_eq_some_iff.mp at_
      have order : ∀ ev, es[b]? = some (k,ev) → k ≤ d := fun ev hb => by
        obtain ⟨lb,eb⟩ := List.getElem?_eq_some_iff.mp hb
        rcases Nat.lt_or_eq_of_le h with h | h
        · have := List.pairwise_iff_getElem.mp sorted b a lb la h; rw [ea,eb] at this; exact this
        · subst h; rw [ea] at eb; cases eb; exact Nat.le_refl _
      have := hb.elim (order _) (order _)
      omega
  have := keyCount_take _ a b x ab wr
  omega

/-- **Under both rules a credited block's data does not vary with the word under any key in use.**
    The events have times that do not decrease and keys that expire (R1), up to a horizon. Take two
    executions whose memories differ only at pairs under keys in use at a time t. For every block
    credited at t (R2: its data has been committed for P), the data and salt of the write that
    committed it are the same on both, the writer's or the device's, whatever the device carried into
    the pass of the words under the keys drawn before it. ONE pair of executions. Hardware: `Causal`.
    Without R2 the conclusion fails (`Toy.stackDecoderOn`). -/
theorem credited_data_before_keys (es : Timed) (sorted : es.Pairwise fun a b => a.1 ≤ b.1) {P T t : Nat}
    (r1 : KeysExpire es P T) (le : t ≤ T) {before : Nat} (causal : dev.Causal (es.map (·.2)) before)
    (reads : (es.map (·.2)).count .read = R) (room : keyCount (es.map (·.2)) ≤ n)
    (starts : (es.map (·.2)).head? ≠ some .read) (M M' : Fin (N*n) → Fin Q) (v : Fin R → Fin D)
    (differ : ∀ σ : Fin (N*n), M σ ≠ M' σ → ∃ y ∈ blocks es, ∃ k b, keyTime es y t = some k ∧
      (es[b]? = some (k,Event.write y) ∨ es[b]? = some (k,Event.rekey y)) ∧
      σ.val % n = keyCount ((es.map (·.2)).take b))
    {x d a : Nat} (credited : Credited P es x t) (dx : dataTime es x t = some d) (at_ : es[a]? = some (d,Event.write x))
    (own : dev.prior M (keyCount ((es.map (·.2)).take a)) = none → before ≤ keyCount ((es.map (·.2)).take a)) :
    dataAt dev z H0 (es.map (·.2)) slots (M,v) (keyCount ((es.map (·.2)).take a)) =
        dataAt dev z H0 (es.map (·.2)) slots (M',v) (keyCount ((es.map (·.2)).take a)) ∧
      saltAt dev z H0 (es.map (·.2)) slots (M,v) (keyCount ((es.map (·.2)).take a)) =
        saltAt dev z H0 (es.map (·.2)) slots (M',v) (keyCount ((es.map (·.2)).take a)) :=
  data_before_key dev z H0 _ slots causal reads room starts (writeKey_take _ a x (by simp [at_])) M M' own v
    (agree_before_credit es sorted r1 le M M' differ credited dx at_)

/-- A family whole on some slots is whole on any of them. -/
theorem Whole.mono {m q : Nat} {live credit : Fin m → Bool} {family : List (Fin m → Fin q)}
    (sub : ∀ s, credit s = true → live s = true) (whole : Whole live family) : Whole credit family :=
  fun known off => whole known fun s dead => off s (by
    cases h : credit s
    · rfl
    · rw [sub s h] at dead; cases dead)

/-- **Under both rules the pass's count has its two hypotheses on the family.** The events have times
    that do not decrease and keys that expire (R1) up to a horizon; t is a time of the pass. `inuse`:
    pairs under keys in use at t. The family: every memory that holds the given words ω at the pairs
    not in use (the words under keys drawn and replaced before; every word under a key in use is
    counted, a block's not yet credited too). If the credited pairs are in use, each credited pair the
    device decodes is of a block credited at t (R2), and each pair it decodes but is not credited is
    in use, then the family is whole on the credited and decoded pairs and what a decode of a credited
    pair returns does not vary over it: `headline_unbroken`'s `whole` and `fixed`.
    Hardware: `Causal`, of which only the writer's part is read: what the device carries into the
    pass may vary with every word under a key drawn before it, in use or not (`before`; in a run,
    `run_causal`). Idealized: the codec's permutation (`whole_fixed`). -/
theorem under_rules (es : Timed) (sorted : es.Pairwise fun a b => a.1 ≤ b.1) {P T t : Nat}
    (r1 : KeysExpire es P T) (le : t ≤ T) {before : Nat} (causal : dev.Causal (es.map (·.2)) before)
    (inuse credit : Fin (N*n) → Bool) (ω : Fin (N*n) → Fin Q) (sub : ∀ s, credit s = true → inuse s = true)
    (used : ∀ σ : Fin (N*n), inuse σ = true → ∃ y ∈ blocks es, ∃ k b, keyTime es y t = some k ∧
      (es[b]? = some (k,Event.write y) ∨ es[b]? = some (k,Event.rekey y)) ∧
      σ.val % n = keyCount ((es.map (·.2)).take b))
    (decoded : ∀ σ ∈ dev.opens, credit σ = true → ∃ x d a, Credited P es x t ∧ dataTime es x t = some d ∧
      es[a]? = some (d,Event.write x) ∧ origin (es.map (·.2)) (σ.val % n) = keyCount ((es.map (·.2)).take a))
    (young : ∀ σ ∈ dev.opens, credit σ = false → inuse σ = true) :
    Whole (fun σ => credit σ || decide (σ ∈ dev.opens))
      ((tables (N*n) Q).filter fun M => agrees (fun s => if inuse s then none else some (ω s)) M) ∧
    ∀ M ∈ (tables (N*n) Q).filter fun M => agrees (fun s => if inuse s then none else some (ω s)) M,
      ∀ M' ∈ (tables (N*n) Q).filter fun M => agrees (fun s => if inuse s then none else some (ω s)) M,
        ∀ sent σ, credit σ = true → dev.decodes (es.map (·.2)) M sent σ = dev.decodes (es.map (·.2)) M' sent σ := by
  refine ⟨(whole_fixed (N*n) Q inuse ω).mono fun σ h => ?_,fun M mem M' mem' => ?_⟩
  · cases hc : credit σ
    · simp only [hc,Bool.false_or,decide_eq_true_eq] at h; exact young σ h hc
    · exact sub σ hc
  have old : ∀ (A : Fin (N*n) → Fin Q), A ∈ (tables (N*n) Q).filter (fun M =>
      agrees (fun s => if inuse s then none else some (ω s)) M) → ∀ σ, inuse σ = false → A σ = ω σ := fun A m σ no => by
    have := List.all_eq_true.mp (List.mem_filter.mp m).2 σ (List.mem_finRange σ)
    simp only [no] at this
    exact (beq_iff_eq.mp this).symm
  have differ : ∀ σ : Fin (N*n), M σ ≠ M' σ → ∃ y ∈ blocks es, ∃ k b, keyTime es y t = some k ∧
      (es[b]? = some (k,Event.write y) ∨ es[b]? = some (k,Event.rekey y)) ∧
      σ.val % n = keyCount ((es.map (·.2)).take b) := fun σ ne => used σ (by
    cases h : inuse σ
    · exact absurd ((old M mem σ h).trans (old M' mem' σ h).symm) ne
    · rfl)
  intro sent σ hc
  unfold Device.decodes
  split
  · next h =>
    obtain ⟨x,d,a,credited,dx,at_,orig⟩ := decoded σ h.1 hc
    have := causal.2 M M' (origin (es.map (·.2)) (σ.val % n)) fun σ' lt =>
      agree_before_credit es sorted r1 le M M' differ credited dx at_ σ' (orig ▸ lt)
    simp only [Device.dataWord,this]
  · rfl

end

end Constructions.ForcedReads
