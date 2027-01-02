module
public import security.Proofs.Transmission

/-! When does a two-party endpoint's input stream determine its result?
A refusal conveys no value. It can still prevent a final send from completing. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Endpoint

variable {L V X Y : Type} [DecidableEq L] (a b : L)

/-- No successful execution may end with a send. An empty exchange is fine. -/
def LastInput : Endpoint L V (Option X) → Prop
  | .done _ => True
  | .send l _ p => l = b → (fromInputs b p []).join = none ∧ LastInput p
  | .recv l p => l = b → ∀ x, LastInput (p x)

variable {a b} (ab : a ≠ b)

include ab in
theorem LastInput.result {p : Endpoint L V (Option X)} (last : LastInput b p) (q : Endpoint L V Y) :
    (fromInputs b p (incoming a b p q)).join =
      (runAgainst a b p q).bind Prod.fst := by
  induction p generalizing q with
  | done x => cases q <;> rfl
  | send l v p ih =>
    by_cases e : l = b
    · subst l
      obtain ⟨stop,h⟩ := last rfl
      cases q with
      | done | send => simpa [fromInputs,incoming,connect,sentValues,runAgainst] using stop
      | recv k f =>
        by_cases g : k = a
        · subst k
          simpa [fromInputs,incoming,connect,runAgainst,ab,sentValues] using ih h (f v)
        · simpa [incoming,connect,runAgainst,fromInputs,g,sentValues] using stop
    · cases q <;> simp [fromInputs,runAgainst,e]
  | recv l k ih =>
    cases q with
    | done | recv => rfl
    | send j v q =>
      by_cases e : j = a ∧ l = b
      · obtain ⟨rfl,rfl⟩ := e
        simpa [fromInputs,incoming,connect,runAgainst,ab,ab.symm,sentValues] using
          ih v (last rfl v) q
      · simp [incoming,connect,runAgainst,fromInputs,sentValues,e,ab]


include ab in
/-- The verifier may compute a verdict after reading. The incoming stream
still determines everything it read, including incomplete reception. -/
theorem LastInput.read {Z : Type} {p : Endpoint L V (Option X)} (last : LastInput b p)
    (decide : Option X → Z) (q : Endpoint L V Y) :
    (fromInputs b p (incoming a b (p >>= fun x => .done (decide x)) q)).join =
      (runAgainst a b p q).bind Prod.fst := by
  unfold incoming
  rw [connect_return_log]
  exact last.result ab q

include ab in
private theorem noInputs (p : Endpoint L V X) :
    ∃ q : Endpoint L V Unit, incoming a b p q = [] ∧
      (runAgainst a b p q).map Prod.fst = fromInputs b p [] := by
  induction p with
  | done => exact ⟨.done (),rfl,rfl⟩
  | recv => exact ⟨.done (),rfl,rfl⟩
  | send l v p ih =>
    obtain ⟨q,t,u⟩ := ih
    by_cases e : l = b
    · subst l
      refine ⟨.recv a (fun _ => q),?_,?_⟩
      · simpa [incoming,connect,ab,sentValues] using t
      · simpa [runAgainst,fromInputs,ab] using u
    · exact ⟨.done (),rfl,by simp [runAgainst,fromInputs,e]⟩

include ab in
/-- Exact even allowing an arbitrary reconstruction function. A peer
can refuse the final send or receive it silently, with identical input. -/
theorem lastInput_iff (p : Endpoint L V (Option X)) :
    LastInput b p ↔ ∃ f : List V → Option X, ∀ q : Endpoint L V Unit,
      f (incoming a b p q) = (runAgainst a b p q).bind Prod.fst := by
  refine ⟨fun h => ⟨fun xs => (fromInputs b p xs).join,fun q => LastInput.result ab h q⟩,?_⟩
  induction p with
  | done => exact fun _ => trivial
  | send l v p ih =>
    rintro ⟨f,h⟩
    intro e
    subst l
    have next (q : Endpoint L V Unit) :
        f (incoming a b p q) = (runAgainst a b p q).bind Prod.fst := by
      simpa [incoming,connect,runAgainst,ab,sentValues] using h (.recv a fun _ => q)
    refine ⟨?_,ih ⟨f,next⟩⟩
    obtain ⟨q,empty,out⟩ := noInputs ab p
    have stop : f [] = none := h (.done ())
    rw [← out]
    have eq := next q
    rw [empty] at eq
    have result := eq.symm.trans stop
    cases e : runAgainst a b p q <;> rw [e] at result <;> exact result
  | recv l p ih =>
    rintro ⟨f,h⟩
    intro e v
    subst l
    refine ih v ⟨fun xs => f (v :: xs),fun q => ?_⟩
    simpa [incoming,connect,runAgainst,ab,ab.symm,sentValues] using h (.send a v q)


/-- An input-only prefix cannot introduce a final send. -/
theorem LastInput.after_input (b : L) {p : Endpoint L V X}
    (input : Sends (fun _ => True) p 0) (k : X → Endpoint L V (Option Y))
    (last : ∀ x, LastInput b (k x)) : LastInput b (p >>= k) := by
  induction p with
  | done x => exact last x
  | send => exact False.elim (Nat.lt_irrefl _ input.1)
  | recv l f ih => exact fun _ v => ih v (input v)

/-- A mandatory reply in the continuation discharges every earlier send.
This includes continuations that simply report failure. -/
theorem LastInput.bind (b : L) (p : Endpoint L V X) (k : X → Endpoint L V (Option Y))
    (h : ∀ x, LastInput b (k x) ∧ (fromInputs b (k x) []).join = none) :
    LastInput b (p >>= k) ∧ (fromInputs b (p >>= k) []).join = none := by
  induction p with
  | done x => exact h x
  | recv l f ih =>
    exact ⟨fun _ v => (ih v).1,rfl⟩
  | send l v p ih =>
    refine ⟨fun _ => ⟨ih.2,ih.1⟩,?_⟩
    change (fromInputs b (.send l v (p >>= k)) []).join = none
    rw [fromInputs]
    split
    · exact ih.2
    · rfl


/-- Splitting a program at a bind splits its incoming stream. Sends
consume no input and are entirely local to this replay. -/
theorem fromInputs_bind (b : L) (p : Endpoint L V X) (k : X → Endpoint L V Y)
    (xs : List V) (y : Y) :
    fromInputs b (p >>= k) xs = some y ↔
      ∃ x u v, xs = u ++ v ∧ fromInputs b p u = some x ∧ fromInputs b (k x) v = some y := by
  induction p generalizing xs with
  | done x =>
    constructor
    · exact fun h => ⟨x,[],xs,rfl,rfl,h⟩
    · rintro ⟨z,_|⟨a,u⟩,v,rfl,hx,hy⟩
      · cases hx; exact hy
      · contradiction
  | send l w p ih =>
    change fromInputs b (.send l w (p >>= k)) xs = _ ↔ _
    by_cases h : l = b
    · simpa only [fromInputs,h,ite_true] using ih xs
    · simp [fromInputs,h]
  | recv l f ih =>
    change fromInputs b (.recv l (fun v => f v >>= k)) xs = _ ↔ _
    constructor
    · intro h
      cases xs with
      | nil => contradiction
      | cons v vs =>
        rw [fromInputs] at h
        split at h
        · rename_i e
          obtain ⟨x,u,t,rfl,hx,hy⟩ := (ih v vs).mp h
          exact ⟨x,v::u,t,rfl,by simpa [fromInputs,e] using hx,hy⟩
        · contradiction
    · rintro ⟨x,_|⟨a,u⟩,v,rfl,hx,hy⟩
      · contradiction
      · rw [fromInputs] at hx
        split at hx
        · rename_i e
          simpa [fromInputs,e] using (ih a (u ++ v)).mpr ⟨x,u,v,rfl,hx,hy⟩
        · contradiction

/-- A pure local decision can be evaluated either before or after replay. -/
theorem fromInputs_return (b : L) (p : Endpoint L V X) (f : X → Y) (xs : List V) :
    fromInputs b (p >>= fun x => .done (f x)) xs = (fromInputs b p xs).map f := by
  induction p generalizing xs with
  | done => cases xs <;> rfl
  | send l v p ih =>
    change fromInputs b (.send l v (p >>= fun x => .done (f x))) xs = _
    by_cases e : l = b
    · simpa [fromInputs,e] using ih xs
    · simp [fromInputs,e]
  | recv l k ih =>
    change fromInputs b (.recv l (fun v => k v >>= fun x => .done (f x))) xs = _
    cases xs with
    | nil => rfl
    | cons v vs =>
      by_cases e : l = b
      · simpa [fromInputs,e] using ih v vs
      · simp [fromInputs,e]

include ab in
/-- When success requires a final input, replaying just the delivered inputs
recovers the verdict. Both refusal and a failed check count as false. -/
theorem LastInput.verdict {p : Endpoint L V (Option X)} (last : LastInput b p)
    (check : X → Bool) (q : Endpoint L V Y) :
    let v := p >>= fun x => .done (x.any check)
    (fromInputs b v (incoming a b v q)).getD false = (runAgainst a b v q).any Prod.fst := by
  have any (r : Option (Option X)) :
      (r.map fun x => x.any check).getD false = r.join.any check := by cases r <;> rfl
  dsimp only
  rw [fromInputs_return,any,LastInput.read ab last,runAgainst_bind]
  cases runAgainst a b p q <;> rfl

/-- Replacing outgoing values preserves the final input condition, even
when the supplied stream runs out. Exhaustion must report failure. -/
theorem LastInput.supply_spec {p : Endpoint L V (Option X)} (last : LastInput b p) (xs : List V) :
    LastInput b (Endpoint.supply none p xs) ∧
      ((fromInputs b p []).join = none → (fromInputs b (Endpoint.supply none p xs) []).join = none) := by
  induction p generalizing xs with
  | done => exact ⟨trivial,id⟩
  | recv l k ih => exact ⟨fun e v => (ih v (last e v) xs).1,fun _ => rfl⟩
  | send l v p ih =>
    cases xs with
    | nil => exact ⟨trivial,fun _ => rfl⟩
    | cons x xs =>
      by_cases e : l = b
      · subst l
        obtain ⟨empty,tail⟩ := last rfl
        obtain ⟨ok,still⟩ := ih tail xs
        exact ⟨fun _ => ⟨still empty,ok⟩,by simpa [Endpoint.supply,fromInputs] using still⟩
      · exact ⟨fun h => (e h).elim,by simp [Endpoint.supply,fromInputs,e]⟩

theorem LastInput.supply {p : Endpoint L V (Option X)} (last : LastInput b p) (xs : List V) :
    LastInput b (Endpoint.supply none p xs) := by
  exact (last.supply_spec xs).1

private theorem fromInputs_map_none {p : Endpoint L V (Option X)}
    (empty : (fromInputs b p []).join = none) (f : X → Y) :
    (fromInputs b (p >>= fun x => .done (x.map f)) []).join = none := by
  rw [fromInputs_return]
  cases h : fromInputs b p [] with
  | none => rfl
  | some r =>
    rw [h] at empty
    cases r <;> first | rfl | contradiction

/-- Postprocessing a result cannot turn a refused send into success. -/
theorem LastInput.map {p : Endpoint L V (Option X)} (h : LastInput b p) (f : X → Y) :
    LastInput b (p >>= fun x => .done (x.map f)) := by
  induction p with
  | done => trivial
  | recv l k ih => exact fun e x => ih x (h e x)
  | send l v p ih =>
    intro e
    obtain ⟨empty,last⟩ := h e
    exact ⟨fromInputs_map_none empty f,ih last⟩

/-- A mandatory final input remains mandatory through framing. Earlier
requests may branch on the messages and earlier readers may be empty.
The continuation only has to work on suffixes of the supplied readers. -/
theorem LastInput.readFrames_bind {F : Type} (b : L)
    (read : L → F → Endpoint L V (Option (List V)))
    (p : Endpoint L (List V) X) (k : X → Endpoint L (List V) Bool)
    (fs : List F)
    (last : ∀ x gs, gs <:+ fs → LastInput b ((k x).readFrames read gs) ∧
      (fromInputs b ((k x).readFrames read gs) []).join = none) :
    LastInput b ((p >>= k).readFrames read fs) ∧
      (fromInputs b ((p >>= k).readFrames read fs) []).join = none := by
  induction p generalizing fs with
  | done x => exact last x fs (List.suffix_refl _)
  | send l m q ih =>
    simp only [show (Endpoint.send l m q >>= k) = .send l m (q >>= k) from rfl, readFrames]
    exact LastInput.bind b _ _ fun _ => ih fs last
  | recv l h ih =>
    cases fs with
    | nil => exact ⟨trivial,rfl⟩
    | cons f fs =>
      simp only [show (Endpoint.recv l h >>= k) = .recv l (fun m => h m >>= k) from rfl, readFrames]
      apply LastInput.bind
      intro r
      cases r with
      | none => exact ⟨trivial,rfl⟩
      | some m =>
        obtain ⟨safe,empty⟩ := ih m fs (fun x gs sub => last x gs (sub.trans (List.suffix_cons _ _)))
        exact ⟨safe.map (m :: ·),fromInputs_map_none empty (m :: ·)⟩

end Verity.Endpoint

namespace Verity.Endpoint
variable {L V A : Type} [DecidableEq L] {a b : L}

/-- Successful input streams of a deterministic endpoint are prefix-free.
Even an endpoint that ends with a send must have exhausted its inputs. -/
theorem fromInputs_prefix (b : L) (p : Endpoint L V A) {xs ys : List V} {x y : A}
    (pre : xs <+: ys) (left : fromInputs b p xs = some x) (right : fromInputs b p ys = some y) :
    xs = ys := by
  induction p generalizing xs ys with
  | done => cases xs <;> cases ys <;> first | rfl | contradiction
  | send l v p ih =>
    rw [fromInputs] at left right
    split at left <;> rename_i h
    · rw [ite_eq_left h] at right
      exact ih pre left right
    · contradiction
  | recv l next ih =>
    cases xs with
    | nil => contradiction
    | cons u xs =>
      cases ys with
      | nil => contradiction
      | cons v ys =>
        obtain ⟨rfl,tail⟩ := List.cons_prefix_cons.mp pre
        rw [fromInputs] at left right
        split at left <;> rename_i h
        · rw [ite_eq_left h] at right
          exact congrArg (_ :: ·) (ih _ tail left right)
        · contradiction

/-- Replaying a local send consumes no input. -/
theorem fromInputs_sendAll (b : L) (xs ys : List V) (q : Endpoint L V A) :
    fromInputs b (sendAll b xs >>= fun _ => q) ys = fromInputs b q ys := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    change fromInputs b (.send b x (sendAll b xs >>= fun _ => q)) ys = _
    rw [fromInputs,ite_eq_left rfl,ih]

/-- For an input-only endpoint, replay means receiving all the input
from a peer and leaving that peer finished. -/
theorem Sends.fromInputs_iff (ab : a ≠ b) {p : Endpoint L V A}
    (input : Sends (fun _ => True) p 0) (xs : List V) (x : A) :
    fromInputs b p xs = some x ↔ runAgainst a b p (Endpoint.sendAll a xs) = some (x,.done ()) := by
  induction p generalizing xs with
  | done => cases xs <;> simp [Endpoint.sendAll,runAgainst,fromInputs]
  | send => exact False.elim (Nat.lt_irrefl _ input.1)
  | recv l k ih =>
    cases xs with
    | nil => simp [fromInputs,Endpoint.sendAll,runAgainst]
    | cons y ys =>
      by_cases e : l = b
      · simpa [fromInputs,Endpoint.sendAll,runAgainst,e,ab] using ih y (input y) ys
      · simp [fromInputs,Endpoint.sendAll,runAgainst,e]

omit [DecidableEq L] in
private theorem sendAll_eq (a : L) (xs ys : List V) :
    sendAll a xs = (sendAll a ys >>= fun _ => .done ()) ↔ xs = ys := by
  induction ys generalizing xs with
  | nil =>
    change sendAll a xs = .done () ↔ xs = []
    cases xs <;> simp [sendAll]
  | cons y ys ih =>
    cases xs with
    | nil =>
      simp [sendAll]
      exact fun h => by cases h
    | cons x xs =>
      change Endpoint.send a x (sendAll a xs) = Endpoint.send a y (sendAll a ys >>= fun _ => .done ()) ↔ _
      rw [Endpoint.send.injEq,List.cons.injEq,ih]
      simp

/-- Replay uses the same first completed prefix as live reception. -/
theorem fromInputs_receiveUntil (ab : a ≠ b) (test : List V → Bool) (limit : Nat)
    (xs m : List V) :
    fromInputs b (receiveUntil b test limit []) xs = some (some m) ↔
      xs = m ∧ m.length ≤ limit ∧
        ∀ i, i ≤ m.length → (test (m.take i) = true ↔ i = m.length) := by
  rw [(sends_receiveUntil b test limit []).fromInputs_iff ab,receiveUntil_iff ab,sendAll_eq]

/-- Replay a single successful request on its flattened input. The request
may stop or branch differently on other messages. Only the readers used
on this path must recognize their own frames and enforce the given bound. -/
theorem fromInputs_readFrames {F : Type} (b : L) (p : Endpoint L (List V) Bool)
    (read : L → F → Endpoint L V (Option (List V))) (valid : List V → Prop)
    (fs : List F) (xs : List V) (ms : List (List V))
    (ok : fromInputs b p ms = some true) (enough : ms.length ≤ fs.length)
    (reads : ∀ {f m}, (f,m) ∈ fs.zip ms → ∀ u,
      fromInputs b (read b f) u = some (some m) ↔ u = m ∧ valid m) :
    fromInputs b (p.readFrames read fs) xs = some (some ms) ↔
      xs = ms.flatten ∧ ∀ m ∈ ms, valid m := by
  induction p generalizing fs xs ms with
  | done v =>
    cases ms with
    | nil => cases ok; cases xs <;> simp [readFrames,fromInputs]
    | cons => contradiction
  | send l d q ih =>
    rw [fromInputs] at ok
    split at ok
    · subst l
      rw [readFrames,fromInputs_sendAll]
      exact ih fs xs ms ok enough reads
    · contradiction
  | recv l k ih =>
    cases ms with
    | nil => contradiction
    | cons m ms =>
      cases fs with
      | nil => simp at enough
      | cons f fs =>
        rw [fromInputs] at ok
        split at ok
        · subst l
          have next := fun ys => ih m fs ys ms ok (Nat.le_of_succ_le_succ enough)
            (fun {_ _} h => reads (List.mem_cons_of_mem _ h))
          have first := reads (f := f) (m := m) List.mem_cons_self
          rw [readFrames,fromInputs_bind,List.flatten_cons,List.forall_mem_cons]
          constructor
          · rintro ⟨_|x,u,v,rfl,one,more⟩
            · cases v <;> cases more
            rw [fromInputs_return,Option.map_eq_some_iff] at more
            obtain ⟨_|ys,run,eq⟩ := more
            · contradiction
            cases eq
            obtain ⟨rfl,pass⟩ := (first u).mp one
            obtain ⟨rfl,all⟩ := (next v).mp run
            exact ⟨rfl,pass,all⟩
          · rintro ⟨rfl,pass,all⟩
            refine ⟨some m,m,ms.flatten,rfl,(first m).mpr ⟨rfl,pass⟩,?_⟩
            rw [fromInputs_return,(next ms.flatten).mpr ⟨rfl,all⟩]
            rfl
        · contradiction

end Verity.Endpoint

namespace Verity.Endpoint
variable {L V A B : Type} [DecidableEq L] {a b : L}

/-- A designated result requires delivery of the full tape. The peer
need not finish or return a successful result. -/
theorem Sends.delivered {ok : A → Prop} (ab : a ≠ b) (p : Endpoint L V A) (q : Endpoint L V B)
    (stop : A) (xs : List V) (h : Sends ok p xs.length) {x : A} {rest : Endpoint L V B}
    (run : runAgainst a b (supply stop p xs) q = some (x,rest)) (good : ok x) :
    incoming b a q (supply stop p xs) = xs := by
  induction p generalizing xs q with
  | done y =>
    cases run
    cases rest <;> exact (List.length_eq_zero_iff.mp (h good)).symm
  | send l v p ih =>
    cases xs with
    | nil => exact False.elim (Nat.lt_irrefl _ h.1)
    | cons y xs =>
      cases q with
      | done | send => simp [supply,runAgainst] at run
      | recv j k =>
        rw [supply,runAgainst] at run
        split at run
        · rename_i labels
          obtain ⟨_,rfl,rfl⟩ := labels
          simpa [supply,incoming,connect,ab.symm,sentValues] using ih (k y) xs h.2 run
        · contradiction
  | recv l k ih =>
    cases q with
    | done | recv => simp [supply,runAgainst] at run
    | send j y q =>
      rw [supply,runAgainst] at run
      split at run
      · rename_i labels
        obtain ⟨_,rfl,rfl⟩ := labels
        simpa [supply,incoming,connect,ab,ab.symm,sentValues] using ih y q xs (h y) run
      · contradiction

omit [DecidableEq L] in
/-- Before all required sends, a verdict that rejects every failed read
can only reject, regardless of what it knows about the rest of the tape. -/
theorem Sends.verdict_prefix {p : Endpoint L V (Option A)} {n : Nat}
    (sends : Sends (fun x => x.isSome) p n) (f : Option A → Bool) (reject : f none = false)
    (xs : List V) (k : Nat) (few : k < n) :
    limitSends false (supply none p xs >>= fun x => .done (f x)) k =
      (supply none p (xs.take k) >>= fun _ => .done false) := by
  rw [← reject,limitSends_return,limitSends_supply]
  exact sends.short none _ (by rw [List.length_take];omega) f (by rintro (_|x) <;> simp)

theorem Sends.verdict_delivers {p : Endpoint L V (Option A)} (ab : a ≠ b) (q : Endpoint L V B)
    (xs : List V) (sends : Sends (fun x => x.isSome) p xs.length)
    (f : Option A → Bool) (reject : f none = false) :
    let v := supply none p xs >>= fun x => .done (f x)
    let seen := incoming b a q v
    seen <+: xs ∧ (∀ rest, runAgainst a b v q = some (true,rest) → seen = xs) := by
  have h : Sends (fun x => x = true) (p >>= fun x => .done (f x)) xs.length :=
    sends.return_map f (by rintro (_|x) <;> simp [reject])
  dsimp only
  rw [← supply_return]
  exact ⟨sentValues_supply_prefix ..,fun _ run => h.delivered ab _ q (f none) xs run rfl⟩

end Verity.Endpoint
