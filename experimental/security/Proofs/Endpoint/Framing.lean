module
public import security.Proofs.Endpoint.Input

/-! Two-party message framing. The same request handles the honest
encoder and an arbitrary stream peer, including refusals. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Endpoint
variable {L B A F : Type} [DecidableEq L] (a b : L)
    (read : L → F → Endpoint L B (Option (List B)))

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

private theorem total_done {V : Type} [Inhabited V] (n : Nat) (x : Bool)
    (total : ∀ xs : List V, xs.length = n → fromInputs b (.done x) xs = some true) : x = true ∧ n = 0 := by
  have h := total (List.replicate n default) (by simp)
  cases n with
  | zero => cases h; exact ⟨rfl,rfl⟩
  | succ n => rw [List.replicate_succ] at h; contradiction

private theorem total_send {V : Type} {l : L} {p : Endpoint L V Bool} {n : Nat} {d : V}
    (total : ∀ xs, xs.length = n → fromInputs b (.send l d p) xs = some true)
    (last : LastInput b (Endpoint.send l d p >>= fun x => .done (some x))) :
    l = b ∧ 0 < n ∧ (∀ xs, xs.length = n → fromInputs b p xs = some true) ∧
      LastInput b (p >>= fun x => .done (some x)) := by
  have h := total (List.replicate n d) (by simp)
  have e : l = b := by simp [fromInputs] at h; exact h.1
  subst l
  have rest : ∀ xs, xs.length = n → fromInputs b p xs = some true :=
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
    (total : ∀ xs, xs.length = n → fromInputs b (.recv l k) xs = some true) :
    l = b ∧ 0 < n ∧ ∀ m xs, xs.length = n - 1 → fromInputs b (k m) xs = some true := by
  cases n with
  | zero => exact absurd (total [] rfl) (by simp [fromInputs])
  | succ n =>
    have h := total (default :: List.replicate n default) (by simp)
    have e : l = b := by simp [fromInputs] at h; exact h.1
    subst l
    exact ⟨rfl,Nat.zero_lt_succ _,fun m xs len => by
      simpa only [fromInputs,ite_true] using total (m :: xs) (congrArg Nat.succ len)⟩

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
    (total : ∀ xs, xs.length = n → fromInputs b p xs = some true)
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

/-- Streaming an honest message peer preserves every complete reply.
Each reader need only consume its own message, leaving the peer at the
start of its continuation. No condition is imposed on other strings. -/
theorem readFrames_sendFrames (ab : a ≠ b) (p : Endpoint L (List B) Bool)
    (fs : List F) (q : Endpoint L (List B) A) (n : Nat)
    (total : ∀ xs, xs.length = n → fromInputs b p xs = some true)
    (last : LastInput b (p >>= fun x => .done (some x))) (ds : List (List B)) :
    let v := supply false p ds
    let ms := incoming a b v q
    ms.length = n →
    n ≤ fs.length →
    (∀ {f m}, (f,m) ∈ fs.zip ms → ∀ r : Endpoint L B (Option A),
      runAgainst a b (read b f) (sendAll a m >>= fun _ => r) = some (some m,r)) →
    (runAgainst a b (v.readFrames read fs) (sendFrames q (ds.map List.length))).bind Prod.fst =
      some ms := by
  induction p generalizing fs q n ds with
  | done ok =>
    obtain ⟨rfl,rfl⟩ := total_done b n ok total
    cases q <;> exact fun _ _ _ => rfl
  | send l d p ih =>
    obtain ⟨peer,pos,rest,tail⟩ := total_send b total last
    subst l
    intro v ms full enough ok
    dsimp only [ms,v] at full ok ⊢
    cases ds with
    | nil => cases q <;> exact absurd full (Nat.ne_of_gt pos).symm
    | cons m ds =>
      cases q with
      | done | send => exact absurd full (Nat.ne_of_gt pos).symm
      | recv j k =>
        by_cases e : j = a
        · subst j
          rw [supply,incoming_send _ _ ab] at full ok
          rw [supply,incoming_send _ _ ab,readFrames,runAgainst_bind,List.map_cons,
            sendFrames,sendAll_receiveFixed ab]
          exact ih fs (k m) n rest tail ds full enough ok
        · simp [incoming,supply,connect,sentValues,e,(Nat.ne_of_gt pos).symm] at full
  | recv l k ih =>
    obtain ⟨peer,pos,rest⟩ := total_recv b total
    subst l
    intro v ms full enough ok
    dsimp only [ms,v] at full ok ⊢
    cases q with
    | done | recv => exact absurd full (Nat.ne_of_gt pos).symm
    | send j m q =>
      by_cases e : j = a
      · subst j
        rw [supply,incoming_recv _ _ ab] at full ok
        cases fs with
        | nil => exact absurd enough (Nat.not_le.mpr pos)
        | cons f fs =>
          rw [List.zip_cons_cons] at ok
          have one := ok (List.mem_cons_self ..)
          rw [supply,incoming_recv _ _ ab,sendFrames,runAgainst_readFrames_recv,one]
          rw [List.length_cons] at full enough
          refine congrArg (Option.map (m :: ·)) (ih m fs q _ (rest m) (last rfl m) ds (by omega)
            (by omega) ?_)
          intro x y mem
          exact ok (List.mem_cons_of_mem _ mem)
      · simp [incoming,supply,connect,sentValues,e,(Nat.ne_of_gt pos).symm] at full

end Verity.Endpoint
