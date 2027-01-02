module
public import security.Proofs.Endpoint.Input

/-! Two-party message framing. The same request handles the honest
encoder and an arbitrary stream peer, including refusals. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Endpoint
section

variable {L V A : Type} [DecidableEq L] {b : L} {p : Endpoint L V A} {n m : Nat} {x : A}

/-- Replay from a single peer returns the same value for every list of
the given length. This concerns inputs only. A send can still be refused. -/
def ReadsFrom (b : L) (p : Endpoint L V A) (n : Nat) (x : A) : Prop :=
  ∀ vs, vs.length = n → fromInputs b p vs = some x

theorem ReadsFrom.done : ReadsFrom b (.done x : Endpoint L V A) 0 x := by
  rintro vs len
  rw [List.length_eq_zero_iff.mp len]
  rfl

theorem ReadsFrom.send {v : V} (h : ReadsFrom b p n x) : ReadsFrom b (.send b v p) n x := by
  intro vs len
  simpa only [fromInputs,ite_true] using h vs len

theorem ReadsFrom.recv {k : V → Endpoint L V A} (h : ∀ v, ReadsFrom b (k v) n x) :
    ReadsFrom b (.recv b k) (n + 1) x := by
  rintro (_ | ⟨v,vs⟩) len
  · contradiction
  simpa only [fromInputs,ite_true] using h v vs (Nat.succ.inj len)

theorem ReadsFrom.bind {B : Type} {k : A → Endpoint L V B} {z : B}
    (h : ReadsFrom b p n x) (next : ReadsFrom b (k x) m z) : ReadsFrom b (p >>= k) (n + m) z := by
  intro vs len
  refine (fromInputs_bind ..).mpr ⟨x,vs.take n,vs.drop n,(List.take_append_drop ..).symm,h _ ?_,next _ ?_⟩
  · rw [List.length_take,len,Nat.min_eq_left (Nat.le_add_right ..)]
  · rw [List.length_drop,len,Nat.add_sub_cancel_left]

theorem ReadsFrom.inputCount (h : ReadsFrom b p n x) (v : V) : p.inputCount v = n := by
  have run := h (List.replicate n v) (List.length_replicate ..)
  clear h
  induction p generalizing n with
  | done => cases n <;> first | rfl | contradiction
  | send l _ p ih =>
    rw [fromInputs] at run
    split at run
    · exact ih run
    · contradiction
  | recv l k ih =>
    cases n with
    | zero => contradiction
    | succ n =>
      rw [List.replicate_succ,fromInputs] at run
      split at run
      · exact congrArg Nat.succ (ih v run)
      · contradiction

end

variable {L B A F : Type} [DecidableEq L] (a b : L)
    (read : L → F → Endpoint L B (Option (List B)))

/-- A fixed peer gives the same reply at index i whenever the requests
have the same layout and the peer has seen the same outgoing bits up to
that reply. Later transfers may differ. Both frame reads must succeed. -/
theorem SameLayout.readFrames_get {v w : Endpoint L (List B) Bool}
    (same : SameLayout v w) (fs : List F) (p : Endpoint L B A)
    {ms ns : List (List B)}
    (left : (runAgainst a b (v.readFrames read fs) p).bind Prod.fst = some ms)
    (right : (runAgainst a b (w.readFrames read fs) p).bind Prod.fst = some ns)
    (i : Nat)
    (sent : ((v.repliesTo (ms.take i)).flatMap Prod.snd) =
      ((w.repliesTo (ns.take i)).flatMap Prod.snd)) : ms[i]? = ns[i]? := by
  induction same generalizing fs p ms ns i with
  | @done ok =>
    cases ok <;> simp [readFrames,runAgainst] at left right
    rw [left, right]
  | @send l xs ys v w width _ ih =>
    simp only [repliesTo,List.flatMap_cons] at sent
    obtain ⟨rfl,rest⟩ := List.append_inj sent width
    rw [readFrames,runAgainst_bind] at left right
    cases h : runAgainst a b (sendAll l xs) p with
    | none => rw [h] at left; contradiction
    | some r =>
      rw [h] at left right
      exact ih fs r.2 left right i rest
  | @recv l f g _ ih =>
    cases fs with
    | nil => simp [readFrames,runAgainst] at left
    | cons t ts =>
      rw [runAgainst_readFrames_recv] at left right
      cases h : runAgainst a b (read l t) p with
      | none => rw [h] at left; contradiction
      | some r =>
        obtain ⟨_|m,q⟩ := r
        · rw [h] at left; contradiction
        rw [h] at left right
        obtain ⟨xs,hx,rfl⟩ := Option.map_eq_some_iff.mp left
        obtain ⟨ys,hy,rfl⟩ := Option.map_eq_some_iff.mp right
        cases i with
        | zero => rfl
        | succ i =>
          simp only [List.take_succ_cons,repliesTo] at sent
          exact ih m ts q hx hy i sent

/-- Simulate a stream peer on the message channel. The public receiver
determines when to run a reader. At an output, wait for the actual
message before feeding any of it to the peer. -/
def messagePeer {X : Type} : Endpoint L (List B) X → List F → Endpoint L B A → Endpoint L (List B) Unit
  | .done _, _, _ | .recv .., [], _ => .done ()
  | .recv l k, f :: fs, q =>
    match runAgainst a b (read l f) q with
    | some (some m,r) => .send a m (messagePeer (k m) fs r)
    | _ => .done ()
  | .send l _ p, fs, q => .recv a fun m =>
    match runAgainst a b (sendAll l m) q with
    | some (_,r) => messagePeer p fs r
    | none => .done ()

/-- The peer uses the request only for its layout. Payloads come from the
supplied stream, even when replies depend on their earlier values. -/
theorem SameLayout.messagePeer_fragment {X : Type} {v w : Endpoint L (List B) X}
    (same : SameLayout v w) (fs : List F) (p : Endpoint L B A) :
    messagePeer a b read v.fragment fs p = messagePeer a b read w.fragment fs p := by
  induction same generalizing fs p with
  | done => rfl
  | @recv l f g _ ih =>
    cases fs with
    | nil => rfl
    | cons d ds =>
      simp only [fragment,messagePeer]
      cases runAgainst a b (read l d) p with
      | none => rfl
      | some z => rcases z with ⟨_|m,r⟩ <;> first | rfl | exact congrArg _ (ih m ds r)
  | @send l xs ys v w width rest ih =>
    simp only [fragment]
    induction xs generalizing ys p with
    | nil => cases ys <;> simp_all
    | cons x xs step =>
      cases ys with
      | nil => simp at width
      | cons y ys =>
        simp only [List.foldr_cons,messagePeer]
        congr 1
        funext m
        cases runAgainst a b (sendAll l m) p with
        | none => rfl
        | some z => exact step (Nat.succ.inj width) z.2

/-- On a complete outgoing frame, giving the peer one bit at a time
has the same effect on all later replies as delivering the whole frame.
This makes no assumption on the peer's willingness to receive it. -/
theorem repliesTo_messagePeer_send {X : Type} (l : L) (xs : List B)
    (v : Endpoint L (List B) X) (fs : List F) (p : Endpoint L B A) (ds : List (List B)) :
    (messagePeer a b read (fragment (.send l xs v)) fs p).repliesTo
        ((xs.map fun b => [b]) ++ ds) =
      match runAgainst a b (sendAll l xs) p with
      | some (_,r) => (messagePeer a b read v.fragment fs r).repliesTo ds
      | none => [] := by
  induction xs generalizing p with
  | nil => rfl
  | cons x xs ih =>
    change (messagePeer a b read (.send l [x] (fragment (.send l xs v))) fs p).repliesTo
      ([x] :: ((xs.map fun b => [b]) ++ ds)) = _
    rw [messagePeer,repliesTo]
    cases p with
    | recv k f =>
      by_cases ok : a ≠ b ∧ l = b ∧ k = a
      · simpa only [sendAll,runAgainst,ite_eq_left ok] using ih (f x)
      · simp [sendAll,runAgainst,ok,repliesTo]
    | _ => rfl

private theorem total_done {V : Type} [Inhabited V] (n : Nat) (x : Bool)
    (total : ReadsFrom b (.done x : Endpoint L V Bool) n true) : x = true ∧ n = 0 := by
  have h := total (List.replicate n default) (by simp)
  cases n with
  | zero => cases h; exact ⟨rfl,rfl⟩
  | succ n => rw [List.replicate_succ] at h; contradiction

private theorem total_send {V : Type} {l : L} {p : Endpoint L V Bool} {n : Nat} {d : V}
    (total : ReadsFrom b (.send l d p) n true)
    (last : LastInput b (Endpoint.send l d p >>= fun x => .done (some x))) :
    l = b ∧ 0 < n ∧ (ReadsFrom b p n true) ∧
      LastInput b (p >>= fun x => .done (some x)) := by
  have h := total (List.replicate n d) (by simp)
  have e : l = b := by simp [fromInputs] at h; exact h.1
  subst l
  have rest : ReadsFrom b p n true :=
    fun xs len => by simpa only [fromInputs,ite_true] using total xs len
  obtain ⟨empty,tail⟩ := last rfl
  refine ⟨rfl,?_,rest,tail⟩
  cases n with
  | succ => exact Nat.zero_lt_succ _
  | zero =>
    change (fromInputs b (p >>= fun x => .done (some x)) []).join = none at empty
    rw [fromInputs_return,rest [] rfl] at empty
    contradiction

private theorem total_recv {V : Type} [Inhabited V] {l : L} {k : V → Endpoint L V Bool} {n : Nat}
    (total : ReadsFrom b (.recv l k) n true) :
    l = b ∧ 0 < n ∧ ∀ m, ReadsFrom b (k m) (n - 1) true := by
  cases n with
  | zero => exact absurd (total [] rfl) (by simp [fromInputs])
  | succ n =>
    have h := total (default :: List.replicate n default) (by simp)
    have e : l = b := by simp [fromInputs] at h; exact h.1
    subst l
    exact ⟨rfl,Nat.zero_lt_succ _,fun m xs len => by
      simpa only [fromInputs,ite_true] using total (m :: xs) (congrArg Nat.succ len)⟩

/-- Framing commutes with sequencing when the first request uses exactly
its supplied readers and always finishes successfully on complete input.
Reader failure still stops both endpoints at the same transfer. -/
theorem readFrames_append {p : Endpoint L (List B) Bool} (q : Endpoint L (List B) Bool)
    (fs gs : List F) (total : ReadsFrom b p fs.length true) :
    readFrames read (p >>= fun _ => q) (fs ++ gs) =
      appendFrames (readFrames read p fs) (readFrames read q gs) := by
  induction p generalizing fs with
  | done ok =>
    obtain ⟨rfl,len⟩ := total_done b _ _ total
    rw [List.length_eq_zero_iff.mp len]
    change readFrames read q gs = (readFrames read q gs >>= fun ns => .done (ns.map ([] ++ ·)))
    have eq : (fun ns : Option (List (List B)) =>
        (Endpoint.done (ns.map ([] ++ ·)) : Endpoint L B _)) = pure := by
      funext ns
      cases ns <;> rfl
    rw [eq,bind_pure]
  | send l d p ih =>
    have rest : ReadsFrom b p fs.length true := by
      intro xs len
      have h := total xs len
      rw [fromInputs] at h
      split at h
      · exact h
      · contradiction
    change readFrames read (.send l d (p >>= fun _ => q)) _ = _
    rw [readFrames,readFrames,ih _ rest,appendFrames,appendFrames,bind_assoc]
  | recv l k ih =>
    obtain ⟨_,pos,rest⟩ := total_recv b total
    cases fs with
    | nil => contradiction
    | cons f fs =>
      change readFrames read (.recv l fun v => k v >>= fun _ => q) _ = _
      rw [List.cons_append,readFrames,readFrames,appendFrames,bind_assoc]
      congr 1
      funext x
      cases x with
      | none => rfl
      | some m =>
        dsimp only
        rw [ih m fs (rest m),appendFrames,bind_assoc,bind_assoc]
        congr 1
        funext a
        cases a with
        | none => rfl
        | some ms =>
          dsimp only
          rw [bind_assoc]
          change _ = (readFrames read q gs >>= fun ns => .done (ns.map ((m :: ms) ++ ·)))
          congr 1
          funext t
          cases t <;> rfl

theorem incoming_send {V X Y : Type} (ab : a ≠ b) (m : V) (p : Endpoint L V X)
    (k : V → Endpoint L V Y) :
    incoming a b (.send b m p) (.recv a k) = incoming a b p (k m) := by
  simp [incoming,connect,sentValues,ab]

theorem incoming_recv {V X Y : Type} (ab : a ≠ b) (m : V) (k : V → Endpoint L V X)
    (p : Endpoint L V Y) :
    incoming a b (.recv b k) (.send a m p) = m :: incoming a b (k m) p := by
  simp [incoming,connect,sentValues,ab]

private theorem incoming_done {V X : Type} (p : Endpoint L V X) :
    incoming a b p (.done ()) = [] := by cases p <;> rfl

/-- A single message peer works for every choice of the receiver's
outgoing messages. Successful reads give the same messages, in order.
Failures, including interrupted outgoing transfers, leave a short list.
The receiver can branch on its inputs. It must be able to finish on any
n messages and cannot finish with an output. -/
theorem messagePeer_replay (ab : a ≠ b) (p : Endpoint L (List B) Bool)
    (fs : List F) (q : Endpoint L B A) (n : Nat)
    (total : ReadsFrom b p n true)
    (last : LastInput b (p >>= fun x => .done (some x))) (ds : List (List B)) :
    let v := supply false p ds
    let ms := incoming a b v (messagePeer a b read p fs q)
    let out := (runAgainst a b (v.readFrames read fs) q).bind Prod.fst
    out = some ms ∨ (out = none ∧ ms.length < n) := by
  induction p generalizing fs q n ds with
  | done ok =>
    obtain ⟨rfl,rfl⟩ := total_done b n ok total
    exact .inl rfl
  | send l d p ih =>
    obtain ⟨peer,pos,rest,tail⟩ := total_send b total last
    subst l
    cases ds with
    | nil => exact .inr ⟨rfl,pos⟩
    | cons m ds =>
      simp only [supply,messagePeer,readFrames,runAgainst_bind,incoming_send _ _ ab]
      cases runAgainst a b (sendAll b m) q with
      | none => simp [incoming_done,pos]
      | some pair =>
        obtain ⟨_,r⟩ := pair
        exact ih fs r n rest tail ds
  | recv l k ih =>
    obtain ⟨peer,pos,rest⟩ := total_recv b total
    subst l
    cases fs with
    | nil => exact .inr ⟨rfl,pos⟩
    | cons f fs =>
      simp only [supply,messagePeer,runAgainst_readFrames_recv]
      cases runAgainst a b (read b f) q with
      | none => exact .inr ⟨rfl,pos⟩
      | some pair =>
        obtain ⟨_|m,r⟩ := pair
        · exact .inr ⟨rfl,pos⟩
        simp only [incoming_recv _ _ ab]
        rcases ih m fs r (n-1) (rest m) (last rfl m) ds with eq | ⟨eq,short⟩
        · exact .inl (congrArg (Option.map (m :: ·)) eq)
        · refine .inr ⟨congrArg (Option.map (m :: ·)) eq,?_⟩
          rw [List.length_cons]
          omega

/-- If the request succeeds on a list of messages, framing and streaming
give exactly that list. The prover must supply the next message on its
actual challenge prefix. Each reader need only consume that message and
leave its continuation untouched. The request may branch on replies. -/
theorem readFrames_answerTo (ab : a ≠ b) (p : Endpoint L (List B) Bool)
    (fs : List F) (ms : List (List B)) (reply : Nat → List B → Option (List B))
    (ok : fromInputs b p ms = some true)
    (enough : ms.length ≤ fs.length)
    (reads : ∀ {f m}, (f,m) ∈ fs.zip ms → ∀ r : Endpoint L B (Option Unit),
      runAgainst a b (read b f) (sendAll a m >>= fun _ => r) = some (some m,r))
    (answers : ∀ rs, rs <+: ms → rs.length < ms.length →
      reply rs.length ((p.repliesTo rs).flatMap Prod.snd) = ms[rs.length]?) :
    (runAgainst a b (p.readFrames read fs) (answerTo a reply p 0 [])).bind Prod.fst =
      some ms := by
  suffices ∀ (i : Nat) (xs : List B), (∀ rs, rs <+: ms → rs.length < ms.length →
      reply (i+rs.length) (xs ++ (p.repliesTo rs).flatMap Prod.snd) = ms[rs.length]?) →
      (runAgainst a b (p.readFrames read fs) (answerTo a reply p i xs)).bind Prod.fst =
        some ms by
    exact this 0 [] (by simpa using answers)
  clear answers
  induction p generalizing ms fs with
  | done v =>
    cases ms with
    | nil => cases ok; exact fun _ _ _ => rfl
    | cons => contradiction
  | send l d p ih =>
    by_cases e : l = b
    · subst l
      rw [fromInputs,ite_eq_left rfl] at ok
      intro i xs next
      rw [readFrames,answerTo,runAgainst_bind,sendAll_receiveFixed ab]
      refine ih fs ms ok enough reads i (xs ++ d) ?_
      intro rs pre lt
      simpa only [repliesTo,List.flatMap_cons,List.append_assoc] using next rs pre lt
    · simp [fromInputs,e] at ok
  | recv l k ih =>
    cases ms with
    | nil => contradiction
    | cons m ms =>
      cases fs with
      | nil => simp at enough
      | cons f fs =>
        rw [fromInputs] at ok
        split at ok
        · rename_i e
          subst l
          rw [List.zip_cons_cons] at reads
          intro i xs next
          have now := next [] List.nil_prefix (by simp)
          simp only [List.length_nil,Nat.add_zero,repliesTo,List.flatMap_nil,List.append_nil,
            List.getElem?_cons_zero] at now
          rw [answerTo,now,runAgainst_readFrames_recv,reads (List.mem_cons_self ..)]
          refine congrArg (Option.map (m :: ·)) (ih m fs ms ok (Nat.le_of_succ_le_succ enough)
            (fun {_ _} h => reads (List.mem_cons_of_mem _ h)) (i+1) xs ?_)
          intro rs pre lt
          simpa only [repliesTo,List.length_cons,List.getElem?_cons_succ,Nat.add_assoc,Nat.add_comm 1]
            using next (m :: rs) (List.cons_prefix_cons.mpr ⟨rfl,pre⟩) (Nat.succ_lt_succ lt)
        · contradiction

/-- Replay a successful request with a per-message limit. The receiver
chooses its continuation on the actual message. An oversized reply
exposes its first k symbols, then stops the exchange in both directions. -/
def framedLog (a b : L) (k : Nat) : Endpoint L (List B) Bool → List (List B) → List (L × B)
  | .done _, _ | .recv .., [] => []
  | .send _ d p, ms => d.map (Prod.mk a) ++ framedLog a b k p ms
  | .recv _ next, m :: ms =>
    (m.take k).map (Prod.mk b) ++
      if m.length ≤ k then framedLog a b k (next m) ms else []

/-- No honesty, fixed schedule or final input assumption is needed.
A complete run at the larger budget determines every smaller log,
including the part of the last frame received before failure. -/
theorem readFrames_log (req : Endpoint L (List B) Bool) (fs : List (List B → Bool))
    (n k : Nat) (le : k ≤ n) (p : Endpoint L B A) (ms : List (List B))
    (ok : (runAgainst a b (req.readFrames (fun _ r => r)
      (fs.map fun f => receiveUntil b f n [])) p).bind Prod.fst = some ms) :
    (connect a b (req.readFrames (fun _ r => r) (fs.map fun f => receiveUntil b f k [])) p).1 =
      framedLog a b k req ms := by
  induction req generalizing fs p ms with
  | done x => cases p <;> rfl
  | send l d req ih =>
    rw [readFrames,runAgainst_bind,Option.bind_assoc] at ok
    obtain ⟨⟨_,q⟩,ran,tail⟩ := Option.bind_eq_some_iff.mp ok
    rw [readFrames,connect_bind_log,ran,sendAll_log d p q ran,framedLog]
    exact congrArg (_ ++ ·) (ih fs q ms tail)
  | recv l next ih =>
    cases fs with
    | nil => simp [readFrames,runAgainst] at ok
    | cons f fs =>
      rw [List.map_cons,runAgainst_readFrames_recv] at ok
      split at ok
      · rename_i m q ran
        obtain ⟨rest,tail,rfl⟩ := Option.map_eq_some_iff.mp ok
        have got := receiveUntil_log b a f n [] m p q ran
        simp only [List.map_nil,List.nil_append] at got
        rw [List.map_cons,readFrames,connect_bind_log,receiveUntil_take b a f n k le,
          got,← List.map_take,framedLog]
        apply congrArg (_ ++ ·)
        by_cases fit : m.length ≤ k
        · rw [ite_eq_left fit,(receiveUntil_budget b a f n k le [] m p q).mpr ⟨ran,by simpa⟩]
          simp only [connect_return_log,ih m fs q rest tail]
        · rw [ite_eq_right fit]
          cases step : runAgainst a b (receiveUntil b f k []) p with
          | none => rfl
          | some pair =>
            obtain ⟨_|y,r⟩ := pair
            · cases r <;> rfl
            obtain ⟨eq,bound⟩ := (receiveUntil_budget b a f n k le [] y p r).mp step
            rw [ran] at eq
            cases eq
            exact (fit (by simpa using bound)).elim
      · contradiction

omit [DecidableEq L] in
/-- If the receiver ignores the contents of its inputs, any observation
that hides the sender's symbols needs only the input lengths. -/
theorem Nonadaptive.framedLog_map {W : Type} {p : Endpoint L (List B) Bool}
    (fixed : p.Nonadaptive) (k : Nat) (observe : L × B → W)
    (blind : ∀ x y, observe (b,x) = observe (b,y))
    {ms ns : List (List B)} (same : ms.map List.length = ns.map List.length) :
    (framedLog a b k p ms).map observe = (framedLog a b k p ns).map observe := by
  have erase (xs ys : List B) (len : xs.length = ys.length) :
      (xs.map (Prod.mk b)).map observe = (ys.map (Prod.mk b)).map observe := by
    induction xs generalizing ys with
    | nil => cases ys <;> first | rfl | contradiction
    | cons x xs ih =>
      cases ys with
      | nil => contradiction
      | cons y ys =>
        simp only [List.map_cons,blind x y,ih ys (Nat.succ.inj len)]
  induction p generalizing ms ns with
  | done => rfl
  | send l d p ih =>
    rw [framedLog,framedLog,List.map_append,List.map_append,ih fixed same]
  | recv l next ih =>
    cases ms with
    | nil => cases ns <;> first | rfl | contradiction
    | cons m ms =>
      cases ns with
      | nil => contradiction
      | cons n ns =>
        obtain ⟨len,rest⟩ := List.cons.inj same
        rw [framedLog,framedLog,List.map_append,List.map_append,
          erase (m.take k) (n.take k) (by simp [len]),len,fixed.1 m n]
        split
        · rw [ih n (fixed.2 n) rest]
        · rfl

omit [DecidableEq L] in
private theorem supply_answers {X : Type} (req : Endpoint L (List B) X)
    {reply : Nat → List B → Option (List B)} (ms : List (List B))
    (agrees : ∀ j xs m, reply j xs = some m → ms[j]? = some m) (i : Nat) (bs : List B) :
    let p := answerTo b reply req i bs
    supply none p (ms.drop i).flatten = p := by
  induction req generalizing i bs with
  | done => rfl
  | send l d p ih =>
    dsimp only [answerTo]
    rw [(sends_receiveFixed b some d.length).supply_input]
    congr 1
    funext m
    cases m with
    | none => rfl
    | some m => exact ih i (bs ++ m)
  | recv l next ih =>
    dsimp only
    rw [answerTo]
    cases h : reply i bs with
    | none => rfl
    | some m =>
      obtain ⟨hi,eq⟩ := List.getElem?_eq_some_iff.mp (agrees _ _ _ h)
      rw [List.drop_eq_getElem_cons hi,eq,List.flatten_cons]
      simp only [supply_sendAll _ _ _ _ _ rfl]
      exact congrArg (fun q => sendAll b m >>= fun _ => q) (ih m (i+1) bs)

/-- A sender may refuse at any point, even based on what it received.
If every answer it does send agrees with the corresponding message,
its delivered bits form a prefix, including a possibly partial last answer. -/
theorem sentValues_answerTo_prefix {X : Type} (req : Endpoint L (List B) X)
    (ms : List (List B)) (q : Endpoint L B A) {reply : Nat → List B → Option (List B)}
    (agrees : ∀ i bs m, reply i bs = some m → ms[i]? = some m) :
    sentValues a (connect a b (answerTo b reply req 0 []) q).1 <+: ms.flatten := by
  rw [connect_swap_log,← show supply none (answerTo b reply req 0 []) ms.flatten =
    answerTo b reply req 0 [] from supply_answers b req ms agrees 0 []]
  exact sentValues_supply_prefix ..

/-- Finish reading each reply before passing it to the peer. The peer still
chooses every challenge. If it stops, retain the last reply, including
any unread suffix. The request may branch on the replies. -/
def buffer {X : Type} (widths : List Nat) :
    Endpoint L (List B) X → Endpoint L B A → Nat → Endpoint L B (List (List B))
  | .done _, _, _ => .done []
  | .recv _ k, q, i =>
    match widths[i]? with
    | none => .done []
    | some n => receiveFixed a some n >>= fun
      | none => .done []
      | some m =>
        match runAgainst a b (sendAll b m) q with
        | none => .done [m]
        | some (_,r) => buffer widths (k m) r (i+1) >>= fun ms => .done (m :: ms)
  | .send _ d p, q, i =>
    match runAgainst a b (receiveFixed b some d.length) q with
    | some (some ys,r) => sendAll a ys >>= fun _ => buffer widths p r i
    | _ => .done []

private theorem receiveFixed_sendAll {X Y : Type} (ab : a ≠ b)
    (xs : List B) (decode : List B → Option X) (p : Endpoint L B Y) :
    runAgainst b a (receiveFixed a decode xs.length) (sendAll b xs >>= fun _ => p) =
      some (decode xs,p) := by
  induction xs generalizing decode with
  | nil => rfl
  | cons x xs ih =>
    rw [List.length_cons,receiveFixed,sendAll]
    change runAgainst b a (.recv a _) (.send b x (sendAll b xs >>= fun _ => p)) = _
    rw [runAgainst,ite_eq_left ⟨ab.symm,rfl,rfl⟩,ih]

/-- The buffering peer learns precisely the offered replies. Widths
need only be correct up to the request's challenge budget. A missing
reply and an empty reply have distinct outcomes. -/
theorem buffer_offered {X : Type} (ab : a ≠ b) (widths : List Nat)
    (f : Nat → List B → Option (List B)) (p : Endpoint L (List B) X) (q : Endpoint L B A)
    (i : Nat) (xs : List B) {n : Nat}
    (bound : ∀ ans, xs.length + (p.sentStream ans).length ≤ n)
    (width : ∀ j ys, ys.length ≤ n → (f j ys).map List.length = widths[j]?) :
    (runAgainst b a (buffer a b widths p q i) (answerTo b f p i xs)).map Prod.fst =
      some (offered a b f p q i xs) := by
  induction p generalizing q i xs with
  | done => rfl
  | recv l k ih =>
    have now := width i xs (by have := bound (fun _ => []); omega)
    rw [buffer,← now,answerTo,offered]
    cases f i xs with
    | none => rfl
    | some m =>
      simp only [Option.map_some,runAgainst_bind,receiveFixed_sendAll a b ab,Option.bind_some]
      cases runAgainst a b (sendAll b m) q with
      | none => rfl
      | some pair =>
        obtain ⟨_,r⟩ := pair
        have rest := ih m r (i+1) xs (fun ans => bound (fun | 0 => m | j+1 => ans j))
        obtain ⟨⟨ms,p⟩,run,eq⟩ := Option.map_eq_some_iff.mp rest
        rw [runAgainst_bind,run]
        change ms = _ at eq
        subst ms
        rfl
  | send l d p ih =>
    rw [buffer,answerTo,offered]
    cases step : runAgainst a b (receiveFixed b some d.length) q with
    | none => rfl
    | some pair =>
      obtain ⟨_|ys,r⟩ := pair
      · rfl
      obtain ⟨zs,len,eq⟩ := receiveFixed_result _ q _ step
      cases Option.some.inj eq
      dsimp only
      rw [runAgainst_bind,← len,sendAll_receiveFixed ab.symm]
      refine ih r i (xs ++ ys) ?_
      intro ans
      simpa only [sentStream,List.length_append,len,Nat.add_assoc] using bound ans

/-- The change of peer in `buffer_offered` is essential. A peer reads
one bit of a two-bit reply and stops. Its entire delivered log, hence
also every interruption of that run, is independent of the last bit. -/
theorem unread_suffix :
    let req : Endpoint Bool (List Bool) Unit := .recv false fun _ => .done ()
    let q : Endpoint Bool Bool Unit := .recv false fun _ => .done ()
    let reply := fun (v : Bool) (_ : Nat) (_ : List Bool) => some [false,v]
    ¬ ∃ decode : List (Bool × Bool) → List (List Bool), ∀ v,
      decode (connect false true (answerTo true (reply v) req 0 []) q).1 =
        offered false true (reply v) req q 0 [] := by
  rintro req q reply ⟨decode,works⟩
  have left : decode [(false,false)] = [[false,false]] := works false
  have right : decode [(false,false)] = [[false,true]] := works true
  cases left.symm.trans right

end Verity.Endpoint
