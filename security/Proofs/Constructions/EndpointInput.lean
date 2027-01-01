module
public import security.Proofs.Transmission

public import Proofs.Constructions.EndpointView

/-! When does a two-party endpoint's input stream determine its result?
A refusal conveys no value. It can still prevent a final send from completing. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Endpoint

variable {L V X Y : Type} [DecidableEq L] (a b : L)

/-- Input values in order, without the local sends or message boundaries. -/
def incoming (p : Endpoint L V X) (q : Endpoint L V Y) : List V :=
  sentValues b (connect a b p q).1

/-- Replay an endpoint on a stream of inputs from one peer. Assume each
local send succeeded. Missing and trailing inputs both fail. -/
def fromInputs : Endpoint L V X → List V → Option X
  | .done x, [] => some x
  | .done _, _ :: _ => none
  | .send l _ p, xs => if l = b then fromInputs p xs else none
  | .recv _ _, [] => none
  | .recv l p, x :: xs => if l = b then fromInputs (p x) xs else none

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

end Verity.Endpoint

namespace Verity.Endpoint
variable {L V A B : Type} [DecidableEq L] {a b : L}

/-- The peer gets a prefix of the tape. If the sender finishes with
a designated result, the peer got the whole tape. No condition on
the peer's own result, inputs or willingness to receive is needed. -/
theorem Sends.delivered {ok : A → Prop} (ab : a ≠ b) (p : Endpoint L V A) (q : Endpoint L V B)
    (stop : A) (xs : List V) (h : Sends ok p xs.length) :
    let sent := supply stop p xs
    let seen := Endpoint.incoming b a q sent
    seen <+: xs ∧ (∀ x rest, runAgainst a b sent q = some (x,rest) → ok x → seen = xs) := by
  induction p generalizing xs q with
  | done x =>
    have nil : Endpoint.incoming b a q (.done x) = [] := by cases q <;> rfl
    refine ⟨by simp [supply,nil],?_⟩
    intro y rest run hy
    cases run
    exact nil.trans (List.length_eq_zero_iff.mp (h hy)).symm
  | send l v p ih =>
    cases xs with
    | nil => exact False.elim (Nat.lt_irrefl _ h.1)
    | cons x xs =>
      cases q with
      | done | send => simp [supply,incoming,connect,runAgainst,sentValues]
      | recv j k =>
        by_cases e : l = b ∧ j = a
        · obtain ⟨rfl,rfl⟩ := e
          obtain ⟨pre,last⟩ := ih (k x) xs h.2
          simpa [supply,incoming,connect,runAgainst,ab,ab.symm,sentValues] using
            And.intro pre last
        · simp [supply,incoming,connect,runAgainst,ab,ab.symm,e,sentValues]
  | recv l k ih =>
    cases q with
    | done | recv => simp [supply,incoming,connect,runAgainst,sentValues]
    | send j x q =>
      by_cases e : j = a ∧ l = b
      · obtain ⟨rfl,rfl⟩ := e
        simpa [supply,incoming,connect,runAgainst,ab,ab.symm,sentValues] using ih x q xs (h x)
      · simp [supply,incoming,connect,runAgainst,ab,ab.symm,e,sentValues]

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
  obtain ⟨pre,all⟩ := h.delivered ab _ q (f none) xs
  exact ⟨pre,fun r eq => all true r eq rfl⟩

end Verity.Endpoint
