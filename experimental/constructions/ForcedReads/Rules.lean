import constructions.ForcedReads.Device

/-! The resealing rules, for a prover that picks its data during the run.

    A write commits to data picked when the block is written: by the device, after whatever it has
    loaded, or by a writer that reads the memory. The memory holds a pair's word only once the pair's
    key is drawn (`Device.Causal`, hardware). Then the data of a write does not vary with the words
    under its own key or any later one (`data_before_key`, no rule); under both rules the data of every
    credited block does not vary with the word under any key in use (`credited_data_before_keys`); and
    once every write has waited, what every write commits to is settled over the executions that share
    the words not in use (`settled_under_rules`), which is what the headline asks of a decoding device.
    Each theorem is about ONE pair of executions that differ in some of the memory's words. -/
set_option autoImplicit false
namespace Verity.ForcedReads
open Verity.PoUS

/-- Two memories take the same steps until p words are out, if until then the device's calls about
    the memory and its decodes are answered alike and the reads it has named are of slots that hold
    the same word. -/
theorem same_prefix {n q r D R Z : Nat} {Call : Type} (pos : Fin R → Nat) (slot : Fin R → Nat → Fin n)
    (ask : Had r R Z q D → Step Call Z q) (tells tells' : Call → Fin r) (dec dec' : List Nat → Nat × Fin q → Nat)
    (M M' : Fin n → Fin q) (v : Fin R → Fin D) (z : Fin R → Fin Z) (H0 : Fin Z × Fin q → Fin D) (p : Nat)
    (calls : ∀ g x, g.sent.length < p → ask g = .inl x → tells x = tells' x)
    (decs : ∀ (g : Had r R Z q D) c, g.sent.length < p → dec g.sent c = dec' g.sent c)
    (named : ∀ (i : Fin R) (j : Nat), pos i + 1 < p → M (slot i j) = M' (slot i j)) :
    ∀ (t : Nat) (g : Had r R Z q D), (play ask tells dec (hashAt pos slot (M,v) z H0) t g).sent.take p =
      (play ask tells' dec' (hashAt pos slot (M',v) z H0) t g).sent.take p := by
  intro t
  induction t with
  | zero => exact fun _ => rfl
  | succ t ih =>
    intro g
    by_cases lt : g.sent.length < p
    · have same : step ask tells dec (hashAt pos slot (M,v) z H0) g = step ask tells' dec' (hashAt pos slot (M',v) z H0) g := by
        cases hk : ask g with
        | inl x => simp [step,hk,calls g x lt hk]
        | inr y =>
          rcases y with c | w | c
          · have : hashAt pos slot (M,v) z H0 g.sent c = hashAt pos slot (M',v) z H0 g.sent c := by
              obtain ⟨c1,c2⟩ := c
              unfold hashAt
              cases hr : resolve pos z g.sent c1 with
              | none => rfl
              | some i => simp [named i _ (by have := (resolve_some hr).1; omega)]
            simp [step,hk,this]
          · simp [step,hk]
          · simp [step,hk,decs g c lt]
      rw [play,play,same]
      exact ih _
    · obtain ⟨_,_,s,_,eq,_⟩ := grows ask tells dec (hashAt pos slot (M,v) z H0) (t+1) g
      obtain ⟨_,_,s',_,eq',_⟩ := grows ask tells' dec' (hashAt pos slot (M',v) z H0) (t+1) g
      rw [eq,eq',List.take_append_of_le_length (by omega),List.take_append_of_le_length (by omega)]

/-! The keys drawn when a device has put out so many words. -/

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
variable (dev : Device (N*n) R Z Q D k Load space b) (z : Fin R → Fin Z) (H0 : Fin Z × Fin Q → Fin D)
  (ρ : Nat × Fin Q → Nat) (events : List Event) (slots : 0 < N*n)

/-- **The memory holds a pair's word only once the pair's key is drawn** (hardware). What the device
    holds when the run starts, and what a load or a forward call tells it, do not vary with the words
    of the pairs whose keys are not drawn when it has put out the words it has; and what a write
    commits to does not vary with the words under the write's own key or a later one. -/
def Device.Causal : Prop :=
  (∀ M M', (∀ σ : Fin (N*n), σ.val % n < keysBy events 0 → M σ = M' σ) → dev.held M = dev.held M') ∧
  (∀ M M' (g : Had (2^b) R Z Q D) call, (∀ σ : Fin (N*n), σ.val % n < keysBy events g.sent.length → M σ = M' σ) →
    dev.tells M call = dev.tells M' call) ∧
  ∀ M M' u, (∀ σ : Fin (N*n), σ.val % n < u → M σ = M' σ) → dev.write M u = dev.write M' u

/-- **Data is fixed before its key.** The data and salt a device puts out at a write do not vary with
    the words of the pairs under the write's own key or any key drawn after it: on two executions whose
    memories hold the same words under every earlier key, they are the same. So the word under each
    key is still uniform given the data it encodes. ONE pair of executions. Hardware: `Causal`. No
    other assumption: the events have R reads and at most n keys, and do not begin with a read. -/
theorem data_before_key (causal : dev.Causal events) (reads : events.count .read = R) (room : keyCount events ≤ n)
    (starts : events.head? ≠ some .read) {u : Nat} (wk : writeKey events u = true) (M M' : Fin (N*n) → Fin Q)
    (v : Fin R → Fin D) (same : ∀ σ : Fin (N*n), σ.val % n < u → M σ = M' σ) :
    dataAt dev z H0 ρ events slots (M,v) u = dataAt dev z H0 ρ events slots (M',v) u ∧
      saltAt dev z H0 ρ events slots (M,v) u = saltAt dev z H0 ρ events slots (M',v) u := by
  have pn : 0 < n := Nat.pos_of_ne_zero fun h => by simp [h] at slots
  have held : dev.held M = dev.held M' := causal.1 M M' fun σ lt =>
    same σ (Nat.lt_of_lt_of_le lt (keysBy_write events u 0 wk (Nat.zero_le _)))
  have pre := same_prefix (posOf events) (slotOf events slots)
    (fun g => dev.next (dev.held M) g (seen (posOf events) z g.sent.length)) (dev.tells M) (dev.tells M')
    (decAt M (dev.wr events M) ρ) (decAt M' (dev.wr events M') ρ) M M' v z H0 (writeAt events u + 2)
    (fun g x lt _ => causal.2.1 M M' g x fun σ drawn =>
      same σ (Nat.lt_of_lt_of_le drawn (keysBy_write events u _ wk (by omega))))
    (fun g c lt => by
      unfold decAt Device.wr
      by_cases drawn : writeKey events (origin events (c.1 % n)) = true ∧ c.1 % n < keysBy events g.sent.length
      · have early : c.1 % n < u := Nat.lt_of_lt_of_le drawn.2 (keysBy_write events u _ wk (by omega))
        have wr := causal.2.2 M M' (origin events (c.1 % n)) fun σ lt' =>
          same σ (Nat.lt_of_lt_of_le lt' (Nat.le_trans (origin_le events _) (Nat.le_of_lt early)))
        simp only [drawn,and_self,↓reduceIte,wr]
        by_cases inside : c.1 < N*n
        · simp only [inside,↓reduceDIte,same ⟨c.1,inside⟩ early]
        · simp only [inside,↓reduceDIte]
      · simp only [drawn,↓reduceIte])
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
  have at_ : ∀ k, k < writeAt events u + 2 → (dev.ends z H0 ρ events slots (M,v)).sent.getD k 0 =
      (dev.ends z H0 ρ events slots (M',v)).sent.getD k 0 := fun k lt => by
    have := congrArg (fun l => l[k]?) pre
    simp only [List.getElem?_take,lt,↓reduceIte] at this
    simp only [Device.ends,endState,List.getD_eq_getElem?_getD]
    rw [← held,this]
  have wr := causal.2.2 M M' u same
  simp only [dataAt,saltAt,at_ _ (show writeAt events u < writeAt events u + 2 by omega),
    at_ _ (show writeAt events u + 1 < writeAt events u + 2 by omega),wr]
  exact ⟨trivial,trivial⟩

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

/-- **Under both rules a credited block's data does not vary with the word under any key in use.**
    The events have times that do not decrease and keys that expire (R1), up to a horizon. Take two
    executions whose memories differ only at pairs under keys in use at a time t. For every block
    credited at t (R2: its data has been committed for P), the device put out the same data and salt
    at the write that committed it. So over the executions that share the words of the pairs not in
    use (`whole_fixed`: a family whole on the pairs in use) the credited data is fixed: decoding a
    credited encoding tells nothing of a word in use. ONE pair of executions. Hardware: `Causal`.
    Without R2 the conclusion fails (`Toy.stackerDevice`). -/
theorem credited_data_before_keys (es : Timed) (sorted : es.Pairwise fun a b => a.1 ≤ b.1) {P T t : Nat}
    (r1 : KeysExpire es P T) (le : t ≤ T) (causal : dev.Causal (es.map (·.2)))
    (reads : (es.map (·.2)).count .read = R) (room : keyCount (es.map (·.2)) ≤ n)
    (starts : (es.map (·.2)).head? ≠ some .read) (M M' : Fin (N*n) → Fin Q) (v : Fin R → Fin D)
    (differ : ∀ σ : Fin (N*n), M σ ≠ M' σ → ∃ y ∈ blocks es, ∃ k b, keyTime es y t = some k ∧
      (es[b]? = some (k,Event.write y) ∨ es[b]? = some (k,Event.rekey y)) ∧
      σ.val % n = keyCount ((es.map (·.2)).take b))
    {x d a : Nat} (credited : Credited P es x t) (dx : dataTime es x t = some d) (at_ : es[a]? = some (d,Event.write x)) :
    dataAt dev z H0 ρ (es.map (·.2)) slots (M,v) (keyCount ((es.map (·.2)).take a)) =
        dataAt dev z H0 ρ (es.map (·.2)) slots (M',v) (keyCount ((es.map (·.2)).take a)) ∧
      saltAt dev z H0 ρ (es.map (·.2)) slots (M,v) (keyCount ((es.map (·.2)).take a)) =
        saltAt dev z H0 ρ (es.map (·.2)) slots (M',v) (keyCount ((es.map (·.2)).take a)) := by
  have wr : (es.map (·.2))[a]? = some (Event.write x) := by simp [at_]
  refine data_before_key dev z H0 ρ _ slots causal reads room starts (writeKey_take _ a x wr) M M' v fun σ lt => ?_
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

private theorem writeKey_index : ∀ (es : List Event) (u : Nat), writeKey es u = true →
    ∃ a x, es[a]? = some (.write x) ∧ u = keyCount (es.take a)
  | [], _, wk => by cases wk
  | .write j :: _, 0, _ => ⟨0,j,rfl,rfl⟩
  | .write j :: es, u+1, wk => by
    obtain ⟨a,x,at_,eq⟩ := writeKey_index es u wk
    exact ⟨a+1,x,by simpa using at_,by simp [keyCount] at eq ⊢; omega⟩
  | .rekey j :: _, 0, wk => by cases wk
  | .rekey j :: es, u+1, wk => by
    obtain ⟨a,x,at_,eq⟩ := writeKey_index es u wk
    exact ⟨a+1,x,by simpa using at_,by simp [keyCount] at eq ⊢; omega⟩
  | .read :: es, u, wk => by
    obtain ⟨a,x,at_,eq⟩ := writeKey_index es u wk
    exact ⟨a+1,x,by simpa using at_,by simpa [keyCount] using eq⟩

/-- **Under both rules, once every write has waited, what the writes commit to is settled.** The
    events have times that do not decrease, keys that expire (R1) and, at a time t, every write at
    least P old (R2 for every block). Then on two executions whose memories differ only at pairs under
    keys in use at t, every write commits to the same data and salt of the same words: a decode of any
    pair returns data that does not vary with a word in use. This is the headline's hypothesis
    `settled` for the family that holds fixed the words not in use (`whole_fixed`). ONE pair of
    executions. Hardware: `Causal`. -/
theorem settled_under_rules (es : Timed) (sorted : es.Pairwise fun a b => a.1 ≤ b.1) {P T t : Nat}
    (r1 : KeysExpire es P T) (le : t ≤ T) (causal : dev.Causal (es.map (·.2)))
    (waited : ∀ a τ x : Nat, es[a]? = some (τ,Event.write x) → τ + P ≤ t) (M M' : Fin (N*n) → Fin Q)
    (differ : ∀ σ : Fin (N*n), M σ ≠ M' σ → ∃ y ∈ blocks es, ∃ k b, keyTime es y t = some k ∧
      (es[b]? = some (k,Event.write y) ∨ es[b]? = some (k,Event.rekey y)) ∧
      σ.val % n = keyCount ((es.map (·.2)).take b)) :
    ∀ u, writeKey (es.map (·.2)) u = true → dev.write M u = dev.write M' u := by
  intro u wk
  obtain ⟨a,x,wr,rfl⟩ := writeKey_index _ u wk
  obtain ⟨⟨τ,ev⟩,at_,rfl⟩ : ∃ e, es[a]? = some e ∧ e.2 = Event.write x := by
    simpa [List.getElem?_map] using wr
  refine causal.2.2 M M' _ fun σ lt => Classical.byContradiction fun ne => ?_
  obtain ⟨y,mem,k,b,ky,hb,slot⟩ := differ σ ne
  have fresh := r1 t le y mem k ky
  have old := waited a τ x at_
  have ab : a < b := by
    rcases Nat.lt_or_ge a b with h | h
    · exact h
    · obtain ⟨la,ea⟩ := List.getElem?_eq_some_iff.mp at_
      have order : ∀ ev, es[b]? = some (k,ev) → k ≤ τ := fun ev hb => by
        obtain ⟨lb,eb⟩ := List.getElem?_eq_some_iff.mp hb
        rcases Nat.lt_or_eq_of_le h with h | h
        · have := List.pairwise_iff_getElem.mp sorted b a lb la h; rw [ea,eb] at this; exact this
        · subst h; rw [ea] at eb; cases eb; exact Nat.le_refl _
      have := hb.elim (order _) (order _)
      omega
  have := keyCount_take _ a b x ab wr
  omega

end

end Verity.ForcedReads
