import verity.protocols.Sharing
import verity.runtime.Local

set_option autoImplicit false
namespace Exchange.Protocol
variable {I : Inputs} {v : Party}

private theorem rename_id {α : Type} (e : Expr α) : e.rename id = e := by
  cases e; rename_i ks run
  suffices ∀ (l : List Key) (eq : l = ks) (sub : ∀ k ∈ ks, k.rename id ∈ l),
      HEq (fun r : Read l => run fun k h => r (k.rename id) (sub k h)) run by
    simp [Expr.rename, show (fun k : Key => k.rename id) = id from rfl]
    apply this
    simp [show (fun k : Key => k.rename id) = id from rfl]
  rintro _ rfl _
  rfl

private theorem message_id (m : ScheduledMessage I) : m.rename id = m := by
  cases m with
  | mk r src => cases src <;> simp [ScheduledMessage.rename,Key.rename,rename_id]

/-- Sharing edits one position and redirects reads in every surviving message. -/
theorem share_schedule (p : Protocol I v) (choice : Match p.candidates) :
    let remaining := match choice.pair with
      | none => p.messages.toList
      | some (_,j) => p.messages.toList.eraseIdx j
    (p.share choice).rounds = p.rounds ∧
      (p.share choice).messages.toList = remaining.map (·.rename choice.address) := by
  unfold share
  cases h : choice.pair with
  | none =>
    have same : choice.address = id := by funext i; unfold Match.address; rw [h]; rfl
    rw [same]
    simp [message_id]
  | some pair => simp

/-- For every assignment of message contents, including missing words,
    evaluating the original checks with the duplicate restored gives the
    same tests at the same checkpoints. This concerns the tests alone. -/
theorem share_decisions (p : Protocol I v) (choice : Match p.candidates)
    (get : ∀ k : Key, Option (Payload k)) :
    (p.share choice).decisions.map (fun d => (d.before, d.test.eval fun k _ => get k)) =
    p.decisions.map (fun d => (d.before, d.test.eval fun k _ => get (k.rename choice.address))) := by
  unfold share
  cases h : choice.pair with
  | none =>
    have same : choice.address = id := by funext i; unfold Match.address; rw [h]; rfl
    rw [same]; rfl
  | some pair => simp only [List.map_map]; rfl

private theorem Match.selected {xs : List (ScheduledMessage I × ScheduledMessage I)}
    {i j : Nat} (choice : Match xs) (h : choice.pair = some (i,j)) :
    ∃ a b, (a,b) ∈ xs ∧ a.key.id = i ∧ b.key.id = j ∧ withoutId a = withoutId b := by
  induction choice with
  | stop => contradiction
  | found eq =>
    simp only [Match.pair, Option.some.injEq, Prod.mk.injEq] at h
    exact ⟨_,_,.head _, h.1, h.2, eq⟩
  | skip _ ih =>
    obtain ⟨a,b,mem,e⟩ := ih h
    exact ⟨a,b,.tail _ mem,e⟩

private theorem duplicate {p : Protocol I v} (choice : Match p.candidates)
    {i j : Nat} (h : choice.pair = some (i,j)) :
    ∃ a ∈ p.messages, ∃ b ∈ p.messages, a.key.id = i ∧ b.key.id = j ∧ i < j ∧
      b.source ≠ .challenge ∧ a.rename choice.address = b.rename choice.address := by
  obtain ⟨a,b,mem,rfl,rfl,same⟩ := choice.selected h
  obtain ⟨x,hx,hb⟩ := List.mem_flatMap.mp mem
  obtain ⟨y,hy,hxy⟩ := List.mem_filterMap.mp hb
  split at hxy <;> simp at hxy
  obtain ⟨rfl,rfl⟩ := hxy
  have lt : x.key.id < y.key.id := by rename_i eligible; simp at eligible; exact eligible.1.1.1
  refine ⟨x,by simpa using (List.mem_filter.mp hx).1, y,by simpa using (List.mem_filter.mp hy).1,
    rfl,rfl,lt,?_,?_⟩
  · intro challenge
    have allowed := (List.mem_filter.mp hy).2
    rw [challenge] at allowed
    simp at allowed
  let setId := fun i (m : ScheduledMessage I) =>
    (⟨{m.toRoute with key := {m.key with id := i}},m.source⟩ : ScheduledMessage I)
  have put (m : ScheduledMessage I) : m.rename choice.address =
      setId (choice.address m.key.id) ((withoutId m).rename choice.address) := by
    cases m with | mk r src => cases src <;> rfl
  have ids : choice.address x.key.id = choice.address y.key.id := by
    simp [Match.address,h,Nat.ne_of_lt lt,lt]
  rw [put x, put y, same, ids]

private theorem position {p : Protocol I v} {names : List Party}
    (valid : p.validate names = .ok ()) {m : ScheduledMessage I} (hm : m ∈ p.messages) :
    p.messages[m.key.id]? = some m := by
  by_cases ordered : ∀ i : Fin p.messages.size, p.messages[i].key.id = i.val
  · obtain ⟨i,h,rfl⟩ := Array.getElem_of_mem hm
    have eq : p.messages[i].key.id = i := ordered ⟨i,h⟩
    rw [eq,Array.getElem?_eq_getElem h]
  · unfold validate at valid
    cases hb : p.buildError <;> rw [hb] at valid
    · split at valid
      · contradiction
      split at valid <;> contradiction
    · contradiction

/-- Distinct challenges stay distinct, in the same order within a round. -/
theorem share_challenges (p : Protocol I v) (choice : Match p.candidates)
    {names : List Party} (valid : p.validate names = .ok ())
    {a b : ScheduledMessage I} (ha : a ∈ p.messages) (hb : b ∈ p.messages)
    (ca : a.source = .challenge) (cb : b.source = .challenge) (lt : a.key.id < b.key.id) :
    choice.address a.key.id < choice.address b.key.id := by
  cases h : choice.pair with
  | none => simpa [Match.address,h] using lt
  | some ij =>
    obtain ⟨i,j⟩ := ij
    obtain ⟨_,_,drop,hd,_,rfl,_,computed,_⟩ := duplicate choice h
    have keep (m : ScheduledMessage I) (hm : m ∈ p.messages) (c : m.source = .challenge) :
        m.key.id ≠ drop.key.id := by
      intro eq
      have pos := position valid hm
      rw [eq, position valid hd] at pos
      obtain rfl := Option.some.inj pos
      exact computed c
    have left := keep a ha ca
    have right := keep b hb cb
    simp [Match.address,h,left,right]
    split <;> split <;> omega

/-- Every original message, including the one removed, has exactly its
    original function and route at the new address, with reads redirected. -/
theorem share_lookup (p : Protocol I v) (choice : Match p.candidates)
    {names : List Party} (valid : p.validate names = .ok ())
    {m : ScheduledMessage I} (hm : m ∈ p.messages) :
    (p.share choice).messages[choice.address m.key.id]? = some (m.rename choice.address) := by
  have pos := position valid hm
  unfold share
  cases h : choice.pair with
  | none =>
    have same : choice.address = id := by funext i; unfold Match.address; rw [h]; rfl
    rw [same]
    change p.messages[m.key.id]? = _
    rw [pos, message_id]
  | some ij =>
    obtain ⟨i,j⟩ := ij
    obtain ⟨a,ha,b,hb,rfl,rfl,lt,_,eq⟩ := duplicate choice h
    simp only [List.getElem?_toArray,List.getElem?_map,List.getElem?_eraseIdx,Array.getElem?_toList]
    by_cases drop : m.key.id = b.key.id
    · rw [drop,position valid hb] at pos
      obtain rfl := Option.some.inj pos
      have keep : choice.address b.key.id = a.key.id := by simp [Match.address,h]
      rw [keep,ite_eq_left lt,position valid ha,Option.map_some,eq]
    · by_cases before : m.key.id < b.key.id
      · have keep : choice.address m.key.id = m.key.id := by simp [Match.address,h,drop,before]
        rw [keep,ite_eq_left before,pos]; rfl
      · have next : choice.address m.key.id = m.key.id - 1 := by simp [Match.address,h,drop,before]
        rw [next,ite_eq_right (by omega),show m.key.id - 1 + 1 = m.key.id by omega,pos]; rfl

private theorem emitted (p : Protocol I v) (m : ScheduledMessage I) (hm : m ∈ p.messages)
    (x : I m.sender) (c : Fresh) (s : State) :
    m.run x c s.history ∈ (p.project m.sender).emit m.round x c s := by
  apply List.mem_map.mpr
  refine ⟨⟨m.toRoute,m.source⟩,List.mem_filter.mpr ⟨?_,by simp⟩,?_⟩
  · exact List.mem_filterMap.mpr ⟨m,by simpa using hm,by simp⟩
  · cases m with | mk r src => cases src <;> rfl

/-- Each send of the original schedule occurs in the compiled party's
    batch, given the same prior words and fresh bits at their new addresses.
    The two equal sends can have the same witness in that batch. -/
theorem share_emit (p : Protocol I v) (choice : Match p.candidates)
    {names : List Party} (valid : p.validate names = .ok ())
    {m : ScheduledMessage I} (hm : m ∈ p.messages) (x : I m.sender)
    (c : Fresh) (h : History) (s : State)
    (reads : ∀ k ∈ m.source.needs, lookup h k = lookup s.history (k.rename choice.address)) :
    let old := m.run x (fun k => c (k.rename choice.address)) h
    (⟨{old.toRoute with key := old.key.rename choice.address},old.data⟩ : Packet) ∈
      ((p.share choice).project m.sender).emit m.round x c s := by
  have member := Array.mem_iff_getElem?.mpr ⟨_,p.share_lookup choice valid hm⟩
  have actual := emitted (p.share choice) _ member x c s
  suffices eq : (m.rename choice.address).run x c s.history =
      (let old := m.run x (fun k => c (k.rename choice.address)) h
       (⟨{old.toRoute with key := old.key.rename choice.address},old.data⟩ : Packet)) by
    rw [eq] at actual
    exact actual
  cases m with
  | mk r src =>
    cases src with
    | challenge => rfl
    | compute e =>
      have eq : (e.rename choice.address).run s.history = e.run h := by
        apply congrArg e.eval
        funext k hk
        exact (reads k hk).symm
      exact congrArg (fun y => (⟨{r with key := r.key.rename choice.address},
        Option.bind y (fun g => g x)⟩ : Packet)) eq

private theorem decide_same {X : Type} (a b : Local X) (t : Nat) (x : X) (l r : State)
    (prior : l.decisions = r.decisions)
    (complete : (l.faults.isEmpty && l.history.all (·.data.isSome)) =
      (r.faults.isEmpty && r.history.all (·.data.isSome)))
    (tests : a.decisions.map (fun d => (d.before, d.test.run l.history)) =
      b.decisions.map (fun d => (d.before, d.test.run r.history))) :
    (a.decide t x l).decisions = (b.decide t x r).decisions := by
  rcases a with ⟨ao,ai,ds,an⟩
  rcases b with ⟨bo,bi,es,bn⟩
  induction ds generalizing es l r with
  | nil =>
    cases es <;> simp [Local.decide,prior] at tests ⊢
  | cons d ds ih =>
    cases es with
    | nil => simp at tests
    | cons e es =>
      simp only [List.map_cons,List.cons.injEq,Prod.mk.injEq] at tests
      obtain ⟨⟨time,eq⟩,rest⟩ := tests
      let left := (⟨ao,ai,[d],an⟩ : Local X).decide t x l
      let right := (⟨bo,bi,[e],bn⟩ : Local X).decide t x r
      have step : left.decisions = right.decisions := by
        have both := congrArg (· = true) complete
        simp at both
        by_cases cut : e.before = t <;>
          simp [left,right,Local.decide,State.verdict,time,cut,eq,prior,both]
      have next := ih left right step (by
        by_cases cut : e.before = t <;> simpa [left,right,Local.decide,time,cut] using complete) es
        (by by_cases cut : e.before = t <;> simpa [left,right,Local.decide,time,cut] using rest)
      by_cases cut : e.before = t <;> simpa [left,right,Local.decide,time,cut] using next

/-- When histories agree through the address map, prior decisions agree
    and both parties have complete histories or both have incomplete ones,
    the verifier records exactly the same decisions at this checkpoint. -/
theorem share_checkpoint (p : Protocol I v) (choice : Match p.candidates)
    (t : Nat) (x : I v) (l r : State)
    (prior : l.decisions = r.decisions)
    (complete : (l.faults.isEmpty && l.history.all (·.data.isSome)) =
      (r.faults.isEmpty && r.history.all (·.data.isSome)))
    (reads : ∀ k, lookup l.history k = lookup r.history (k.rename choice.address)) :
    ((p.project v).decide t x l).decisions =
      (((p.share choice).project v).decide t x r).decisions := by
  apply decide_same _ _ _ _ _ _ prior complete
  simp only [project, ↓reduceDIte, Expr.run, reads]
  exact (share_decisions p choice (lookup r.history)).symm

end Exchange.Protocol
