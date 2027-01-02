module

public import security.Proofs.Endpoint.Prefix
public import security.Proofs.Transmission
public import verity.math.Determination

@[expose] public section
set_option autoImplicit false
namespace Verity.Endpoint

variable {L V X Y : Type} [DecidableEq L] (a b : L)

/-- Recover the local return value from the delivered history. Only for
logs of an actual run. This does not validate a proposed log. -/
def localResult (p : Endpoint L V X) (log : List (L × V)) : Option X := do
  let result ← replay a p (history a (log.map (between a b)))
  let .done x := result.2 | none
  return x

theorem localResult_connect (p : Endpoint L V X) (q : Endpoint L V Y) :
    localResult a b p (connect a b p q).1 = (runAgainst a b p q).map Prod.fst := by
  induction p generalizing q with
  | done => cases q <;> rfl
  | send l v p ih =>
    cases q <;> simp only [connect,runAgainst,and_true] <;> try rfl
    split
    · rw [← ih]
      simp [localResult,history,traffic,between,replay,Option.bind_map,Function.comp_def]
    · rfl
  | recv l k ih =>
    cases q <;> simp only [connect,runAgainst,and_true] <;> try rfl
    split
    · rename_i h
      rw [← ih]
      simp [localResult,history,traffic,between,h.1,Ne.symm h.1,replay,Option.bind_map,Function.comp_def]
    · rfl

/-- Ask for just the next transfer along the sender sequence already
observed. The auditor supplies its offer, or none when receiving. -/
def recover : Endpoint L V Y → (List L → Option V → Option V) → List (L × V)
  | .done _, _ => []
  | .send _ v q, peek =>
    match peek [] (some v) with
    | none => []
    | some v => (b,v) :: recover q (fun ss => peek (b :: ss))
  | .recv _ k, peek =>
    match peek [] none with
    | none => []
    | some v => (a,v) :: recover (k v) (fun ss => peek (a :: ss))

private def probe (log : List (L × V)) (ss : List L) (offer : Option V) :=
  let l := if offer.isSome then b else a
  ((permitted (ss ++ [l]) (fun _ => true) (log.map (between a b)))[ss.length]?).map Delivery.value

private theorem probe_cons (s : L) (v : V) (log : List (L × V)) :
    (fun ss => probe a b ((s,v) :: log) (s :: ss)) = probe a b log := by
  funext ss l
  simp [probe,permitted,between]

private theorem recover_probe (p : Endpoint L V X) (q : Endpoint L V Y) :
    recover a b q (probe a b (connect a b p q).1) = (connect a b p q).1 := by
  have send (v : V) (log : List (L × V)) :
      probe a b ((b,v) :: log) [] (some v) = some v := by simp [probe,permitted,between]
  have recv (v : V) (log : List (L × V)) :
      probe a b ((a,v) :: log) [] none = some v := by simp [probe,permitted,between]
  induction q generalizing p with
  | done => cases p <;> rfl
  | send t v q ih =>
    cases p <;> simp only [connect] <;> try rfl
    split
    · rw [recover,send,probe_cons]
      exact congrArg ((b,v) :: ·) (ih _)
    · rfl
  | recv s k ih =>
    cases p <;> simp only [connect] <;> try rfl
    split
    · rw [recover,recv,probe_cons]
      exact congrArg (_ :: ·) (ih _ _)
    · rfl

/-- For a fixed observer, count delivered offers and keep only the
incoming values. The observer determines all interleaving and payloads
in the other direction. -/
def compactLog (log : List (L × V)) : Nat × List V :=
  ((sentValues b log).length, sentValues a log)

def readDelivery (data : Nat × List V) (ss : List L) : Option V → Option V
  | some v => if ss.count b < data.1 then some v else none
  | none => data.2[ss.count a]?

private theorem readDelivery_cons (ne : a ≠ b) (s : L) (v : V) (log : List (L × V))
    (h : s = a ∨ s = b) :
    (fun ss => readDelivery a b (compactLog a b ((s,v) :: log)) (s :: ss)) =
      readDelivery a b (compactLog a b log) := by
  funext ss out
  rcases h with rfl | rfl <;> cases out <;>
    simp [readDelivery,compactLog,sentValues,ne,Ne.symm ne] <;> rfl

theorem recover_compactLog (p : Endpoint L V X) (q : Endpoint L V Y) :
    recover a b q (readDelivery a b (compactLog a b (connect a b p q).1)) =
      (connect a b p q).1 := by
  have offer (v : V) (log : List (L × V)) :
      readDelivery a b (compactLog a b ((b,v) :: log)) [] (some v) = some v := by
    simp [readDelivery,compactLog,sentValues]
  have input (v : V) (log : List (L × V)) :
      readDelivery a b (compactLog a b ((a,v) :: log)) [] none = some v := by
    simp [readDelivery,compactLog,sentValues]
  induction q generalizing p with
  | done => cases p <;> rfl
  | send t v q ih =>
    cases p <;> simp only [connect] <;> try rfl
    split
    · rename_i h
      rw [recover,offer,readDelivery_cons a b h.1 b v _ (.inr rfl)]
      exact congrArg ((b,v) :: ·) (ih _)
    · rfl
  | recv s k ih =>
    cases p <;> simp only [connect] <;> try rfl
    split
    · rename_i h
      rw [recover,input,readDelivery_cons a b h.1 a _ _ (.inl rfl)]
      exact congrArg (_ :: ·) (ih _ _)
    · rfl

/-- Recover just the inputs received before the next send after n sends.
The local endpoint and its complete input record suffice. The peer may
have stopped at any point, even before sending its first value. This
does not recover the number of sends the peer actually received. -/
theorem recover_incoming (ne : a ≠ b) (stop : X) (p : Endpoint L V X) (q : Endpoint L V Y) (n : Nat) :
    sentValues b (recover b a p (readDelivery b a (n, incoming a b p q))) =
      incoming a b (limitSends stop p n) q := by
  have send (l : L) (v : V) (p : Endpoint L V X) (xs : List V) (k : Nat) :
      sentValues b (recover b a (.send l v p) (readDelivery b a (k+1,xs))) =
        sentValues b (recover b a p (readDelivery b a (k,xs))) := by
    have shift : (fun ss => readDelivery b a (k+1,xs) (a :: ss)) = readDelivery b a (k,xs) := by
      funext ss y
      cases y <;> simp [readDelivery,ne]
    have offer : readDelivery b a (k+1,xs) [] (some v) = some v := by simp [readDelivery]
    rw [recover, offer, shift]
    simp [sentValues,ne]
  have empty (p : Endpoint L V X) (n : Nat) :
      sentValues b (recover b a p (readDelivery b a (n,[]))) = [] := by
    induction p generalizing n with
    | done | recv => rfl
    | send l v p ih =>
      cases n with
      | zero => rfl
      | succ n => rw [send, ih]
  induction p generalizing q n with
  | done => cases q <;> rfl
  | send l v p ih =>
    cases n with
    | zero => cases q <;> rfl
    | succ n =>
      rw [limitSends]
      cases q with
      | done | send => exact empty _ _
      | recv t f =>
        by_cases e : l = b ∧ t = a
        · simpa [incoming,connect,ne,e.1,e.2,sentValues] using
            (send l v p (incoming a b p (f v)) n).trans (ih (f v) n)
        · simpa [incoming,connect,ne,e,sentValues] using empty (.send l v p) (n+1)
  | recv l f ih =>
    rw [limitSends]
    cases q with
    | done | recv => rfl
    | send t v q =>
      by_cases e : t = a ∧ l = b
      · have shift (xs : List V) : (fun ss => readDelivery b a (n,v :: xs) (b :: ss)) =
            readDelivery b a (n,xs) := by
          funext ss y
          cases y <;> simp [readDelivery,ne.symm]
        simp [incoming,connect,ne,e.1,e.2,sentValues,recover,
          show ∀ xs : List V, readDelivery b a (n,v :: xs) [] none = some v from fun _ => rfl,shift]
        exact ih v q n
      · simp [incoming,connect,ne,e,sentValues,recover,readDelivery]

/-- With the observer fixed, two runs have identical visible logs
exactly when both the accepted offer count and incoming data agree. -/
theorem compactLog_eq_iff {Z : Type} (p : Endpoint L V X) (r : Endpoint L V Z)
    (q : Endpoint L V Y) :
    compactLog a b (connect a b p q).1 = compactLog a b (connect a b r q).1 ↔
      (connect a b p q).1 = (connect a b r q).1 := by
  refine ⟨fun eq => ?_,congrArg _⟩
  exact (recover_compactLog a b p q).symm.trans
    ((congrArg (fun data => recover a b q (readDelivery a b data)) eq).trans (recover_compactLog a b r q))

/-- Stopping before a challenge and receiving it before stopping both
produce empty replies. The auditor distinguishes them at its first send. -/
theorem refusal_count (ne : a ≠ b) (v : V) :
    let q : Endpoint L V Unit := .send a v (.done ())
    let stop : Endpoint L V Unit := .done ()
    let wait : Endpoint L V Unit := .recv b fun _ => stop
    compactLog a b (connect a b stop q).1 = (0,[]) ∧
      compactLog a b (connect a b wait q).1 = (1,[]) := by
  simp [connect,ne,Ne.symm ne,compactLog,sentValues]

variable {A : L → Type}

/-- One observation for every interruption, including the residual
endpoint. Replaying an inconsistent log may fail to return an endpoint. -/
abbrev Interruptions (L V X : Type) :=
  List L → (Delivery L V → Bool) → List (Delivery L V) × Option (Endpoint L V X)

def interruptions (net : ∀ l, Endpoint L V (A l)) : Interruptions L V (A b) :=
  fun ss guard =>
    let r := executePrefix net ss guard
    (r.1,some (r.2 b))

/-- Reconstruct a single log from the observer's record, then allow
every interruption of that same run. -/
def replayView {R T : Type} (read : Endpoint L V Y → R → List (L × V))
    (q : T → Endpoint L V Y) (z : T × R) : T × Interruptions L V Y :=
  let peer := q z.1
  let log := read peer z.2
  (z.1, fun ss guard => replayPair a b peer ss guard log)

theorem replayView_of_log {R T : Type} {net : ∀ l, Endpoint L V (A l)}
    (idle : ∀ l, l ≠ a → l ≠ b → ∃ x, net l = .done x)
    (read : Endpoint L V (A b) → R → List (L × V)) (q : T → Endpoint L V (A b)) (t : T) (r : R)
    (fixed : net b = q t) (correct : read (q t) r = (connect a b (net a) (net b)).1) :
    replayView a b read q (t,r) = (t,interruptions b net) := by
  unfold replayView
  dsimp only
  rw [correct,← fixed]
  refine Prod.ext rfl ?_
  funext ss guard
  exact replayPair_eq idle ss guard

/-- Reconstruct the log by allowing the next transfer of the same run
at each prefix. The observer decides who sends next. -/
def recoverView (q : Endpoint L V Y) (view : Interruptions L V Y) :=
  recover a b q fun ss offer =>
    let l := if offer.isSome then b else a
    ((view (ss ++ [l]) (fun _ => true)).1[ss.length]?).map Delivery.value

theorem recover_prefix (net : ∀ l, Endpoint L V (A l))
    (idle : ∀ l, l ≠ a → l ≠ b → ∃ x, net l = .done x) :
    recoverView a b (net b) (interruptions b net) = (connect a b (net a) (net b)).1 := by
  simp only [recoverView,interruptions,executePrefix_pair idle]
  exact recover_probe a b _ _

/-- Prepend a public exchange to a simulated view. A failed delivery or
a local rejection reveals just the prefix, including any partial frame.
Replay starts at the observer's original state. -/
def prependLog (first : Endpoint L V (Option X)) (q : Endpoint L V Y)
    (view : Interruptions L V Y) : List (L × V) :=
  (connect a b first q).1 ++
    match runAgainst a b first q with
    | some (some _, r) => recoverView a b r view
    | _ => []

/-- Only a successful prefix needs a continuation theorem. No condition
on a simulated suffix is needed when the initial exchange stops. -/
theorem prependLog_eq (first : Endpoint L V (Option X)) (q : Endpoint L V Y)
    (k : X → Endpoint L V Unit) (view : Interruptions L V Y)
    (ok : ∀ x r, runAgainst a b first q = some (some x,r) →
      recoverView a b r view = (connect a b (k x) r).1) :
    prependLog a b first q view =
      (connect a b (first >>= fun x => x.elim (.done ()) k) q).1 := by
  rw [connect_bind_log]
  unfold prependLog
  cases e : runAgainst a b first q with
  | none => rfl
  | some z =>
    rcases z with ⟨_ | x,r⟩
    · cases r <;> rfl
    · exact congrArg (_ ++ ·) (ok x r e)

/-- For a fixed observer, the delivered replies determine every interrupted
view exactly when they determine how many of its sends succeeded.
The prior state can itself vary across runs. -/
theorem replies_determine_iff {Ω T : Type} (ps : Ω → ∀ l, Endpoint L V (A l))
    (tape : Ω → T) (fixed : Determines tape (fun ω => ps ω b))
    (idle : ∀ ω l, l ≠ a → l ≠ b → ∃ x, ps ω l = .done x) :
    let log := fun ω => (connect a b (ps ω a) (ps ω b)).1
    let record := fun ω => (tape ω, sentValues a (log ω))
    Determines record (fun ω => interruptions b (ps ω)) ↔
      Determines record (fun ω => (sentValues b (log ω)).length) := by
  intro log record
  constructor
  · intro views u v eq
    have same : ps u b = ps v b := fixed (congrArg Prod.fst eq)
    have obs : interruptions b (ps u) = interruptions b (ps v) := views eq
    have logs : log u = log v := by
      calc
        log u = recoverView a b (ps u b) (interruptions b (ps u)) := (recover_prefix a b _ (idle u)).symm
        _ = recoverView a b (ps v b) (interruptions b (ps v)) := by rw [same,obs]
        _ = log v := recover_prefix a b _ (idle v)
    exact congrArg (fun t => (sentValues b t).length) logs
  · intro counts u v eq
    have same : ps u b = ps v b := fixed (congrArg Prod.fst eq)
    have logs : log u = log v := by
      have values := congrArg Prod.snd eq
      have h : compactLog a b (log u) = compactLog a b (log v) :=
        Prod.ext (counts eq) values
      unfold log at h ⊢
      rw [same] at h ⊢
      exact (compactLog_eq_iff a b _ _ _).mp h
    funext ss guard
    simp only [interruptions]
    rw [← replayPair_eq (idle u),← replayPair_eq (idle v)]
    change replayPair a b (ps u b) ss guard (log u) = replayPair a b (ps v b) ss guard (log v)
    rw [same,logs]

end Verity.Endpoint
