import Proofs.Flock.Argument.Spot.Delivery
import Proofs.Flock.Argument.Spot.Prefix

/-!
# One strategy on two tapes of the verifier's inputs

Statements about TWO executions of one normalized graph against one `Strategy`, on Core's execution. Nothing here is
about Flock or SPOT. If the two tapes give the same coins at every challenge before a reply turn that the first run
reaches, the strategy gives the same reply at that turn in both runs (`reply_same`): a strategy reads no later coin.
-/

set_option autoImplicit false

namespace FlockArgument.Spot

open Verity Rounds Rounds.Execution

variable {I : Inputs} {p v : Party}

/-- The log entry of one turn of the compiled graph, played from the log `h`. -/
def Entry (a : Answers I) (p v : Party) (h : Log) (e : Delivery) : Kind I v → Prop
  | none => ∃ args, e = .turn (nextTurn h p) p args (args.bind fun _ => a.reply (nextTurn h p))
  | some slot => ∃ args, e = .turn (nextTurn h v) v args
      (args.bind fun _ => (a.input (nextTurn h v) slot.1 : Option Message).bind (Move.sized slot.2))

/-- The reply an entry holds. -/
def replyOf : Delivery → Option Message
  | .turn _ _ _ y => y
  | .choice _ _ => none

/-- **The turns, entry by entry**: one log entry for each turn, each the turn's entry from the log before it, and its
reply the turn's result. -/
theorem Turns.entries {a : Answers I} : ∀ {ks : List (Kind I v)} {pre : List (Option Message)} {h seg : Log}
    {vals : List (Option Message)}, Turns a p v ks pre h seg vals →
    seg.length = ks.length ∧ vals = seg.map replyOf ∧
      ∀ (k : Nat) (e : Delivery) (kind : Kind I v), seg[k]? = some e → ks[k]? = some kind →
        Entry a p v (h ++ seg.take k) e kind
  | [], pre, h, seg, vals, one => by
    obtain ⟨rfl, rfl⟩ := one
    exact ⟨rfl, rfl, fun k e kind at_ => by simp at at_⟩
  | none :: ks, pre, h, seg, vals, one => by
    obtain ⟨extra, rest, more, rfl, rfl, tail⟩ := one
    obtain ⟨len, replies, each⟩ := tail.entries
    refine ⟨by simp [len], by simp [replies, replyOf], fun k e kind at_ is_ => ?_⟩
    cases k with
    | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at at_ is_
      subst at_ is_
      rw [List.take_zero, List.append_nil]
      exact ⟨_, rfl⟩
    | succ k =>
      simp only [List.getElem?_cons_succ] at at_ is_
      simpa using each k e kind at_ is_
  | some slot :: ks, pre, h, seg, vals, one => by
    obtain ⟨rest, more, rfl, rfl, tail⟩ := one
    obtain ⟨len, replies, each⟩ := tail.entries
    refine ⟨by simp [len], by simp [replies, replyOf], fun k e kind at_ is_ => ?_⟩
    cases k with
    | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at at_ is_
      subst at_ is_
      rw [List.take_zero, List.append_nil]
      exact ⟨_, rfl⟩
    | succ k =>
      simp only [List.getElem?_cons_succ] at at_ is_
      simpa using each k e kind at_ is_

theorem nextTurn_concat (h : Log) (i : Nat) (q q' : Party) (xs : List Message) (y : Option Message) :
    nextTurn (h ++ [.turn i q (some xs) y]) q' = nextTurn h q' + if q = q' then 1 else 0 := by
  by_cases same : q = q' <;> simp [nextTurn, List.countP_append, same]

/-- **A run whose results are all present reaches every turn.** Turn `k` is in the log with its arguments and its
result, and the parties' turn indices there count the replies and the challenges before it. -/
theorem Turns.present {a : Answers I} (ne : p ≠ v) : ∀ {ks : List (Kind I v)} {pre : List (Option Message)}
    {h seg : Log} {zs : List Message}, Turns a p v ks pre h seg (zs.map some) →
    ∀ (k : Nat) (kind : Kind I v), ks[k]? = some kind →
      ∃ (i : Nat) (args : List Message) (z : Message),
        seg[k]? = some (.turn i (match kind with | none => p | some _ => v) (some args) (some z)) ∧
          zs[k]? = some z ∧
          nextTurn (h ++ seg.take k) p = nextTurn h p + (ks.take k).countP Option.isNone ∧
          nextTurn (h ++ seg.take k) v = nextTurn h v + (ks.take k).countP Option.isSome
  | [], _, _, _, _, _, k, kind, is_ => by simp at is_
  | none :: ks, pre, h, seg, zs, one, k, kind, is_ => by
    obtain ⟨extra, rest, more, rfl, vals, tail⟩ := one
    cases zs with
    | nil => simp at vals
    | cons z zs =>
      simp only [List.map_cons, List.cons.injEq] at vals
      obtain ⟨reply, rfl⟩ := vals
      obtain ⟨args, given, -⟩ := Option.bind_eq_some_iff.mp reply.symm
      rw [given] at tail reply ⊢
      have result := reply.symm
      simp only [Option.bind_some] at result
      cases k with
      | zero =>
        simp only [List.getElem?_cons_zero, Option.some.injEq] at is_
        subst is_
        exact ⟨nextTurn h p, args, z, by simp [result], rfl, by simp, by simp⟩
      | succ k =>
        simp only [List.getElem?_cons_succ] at is_
        obtain ⟨i, args', z', at_, val, np, nv⟩ := tail.present ne k kind is_
        refine ⟨i, args', z', by simpa using at_, by simpa using val, ?_, ?_⟩
        · rw [List.append_assoc, List.singleton_append, nextTurn_concat] at np
          simp only [List.take_succ_cons, List.countP_cons]
          rw [np]; simp <;> omega
        · rw [List.append_assoc, List.singleton_append, nextTurn_concat] at nv
          simp only [List.take_succ_cons, List.countP_cons]
          rw [nv]; simp [ne]
  | some slot :: ks, pre, h, seg, zs, one, k, kind, is_ => by
    obtain ⟨rest, more, rfl, vals, tail⟩ := one
    cases zs with
    | nil => simp at vals
    | cons z zs =>
      simp only [List.map_cons, List.cons.injEq] at vals
      obtain ⟨reply, rfl⟩ := vals
      obtain ⟨args, given, -⟩ := Option.bind_eq_some_iff.mp reply.symm
      rw [given] at tail reply ⊢
      have result := reply.symm
      simp only [Option.bind_some] at result
      cases k with
      | zero =>
        simp only [List.getElem?_cons_zero, Option.some.injEq] at is_
        subst is_
        exact ⟨nextTurn h v, args, z, by simp [result], rfl, by simp, by simp⟩
      | succ k =>
        simp only [List.getElem?_cons_succ] at is_
        obtain ⟨i, args', z', at_, val, np, nv⟩ := tail.present ne k kind is_
        refine ⟨i, args', z', by simpa using at_, by simpa using val, ?_, ?_⟩
        · rw [List.append_assoc, List.singleton_append, nextTurn_concat] at np
          simp only [List.take_succ_cons, List.countP_cons]
          rw [np]; simp [Ne.symm ne]
        · rw [List.append_assoc, List.singleton_append, nextTurn_concat] at nv
          simp only [List.take_succ_cons, List.countP_cons]
          rw [nv]; simp <;> omega

/-- **A challenge of a run whose results are all present**, from the empty log: its result is the verifier's coins
at its turn index, the number of challenges before it, at their width. -/
theorem Turns.read_coins {a : Answers I} (ne : p ≠ v) {ks : List (Kind I v)} {pre : List (Option Message)}
    {seg : Log} {zs : List Message} (run : Turns a p v ks pre [] seg (zs.map some)) {k : Nat}
    {slot : I v Message × Nat} (is_ : ks[k]? = some (some slot)) :
    ∃ z, zs[k]? = some z ∧
      (a.input ((ks.take k).countP Option.isSome) slot.1 : Option Message).bind (Move.sized slot.2) = some z ∧
      nextTurn (seg.take k) v = (ks.take k).countP Option.isSome := by
  obtain ⟨i, args, z, at_, val, -, nv⟩ := run.present ne k (some slot) is_
  obtain ⟨args', eq⟩ := (run.entries).2.2 k _ (some slot) at_ is_
  injection eq with _ _ given result
  subst given
  simp only [List.nil_append, show nextTurn [] v = 0 from rfl, Nat.zero_add] at nv result
  rw [nv] at result
  exact ⟨z, val, result.symm, nv⟩

/-- **A reply of a run whose results are all present**, from the empty log: its turn is reached, with the prover's
turn index the number of replies before it. -/
theorem Turns.read_reply {a : Answers I} (ne : p ≠ v) {ks : List (Kind I v)} {pre : List (Option Message)}
    {seg : Log} {zs : List Message} (run : Turns a p v ks pre [] seg (zs.map some)) {k : Nat}
    (is_ : ks[k]? = some none) :
    ∃ (i : Nat) (args : List Message) (z : Message), seg[k]? = some (.turn i p (some args) (some z)) ∧
      zs[k]? = some z ∧ nextTurn (seg.take k) p = (ks.take k).countP Option.isNone := by
  obtain ⟨i, args, z, at_, val, np, -⟩ := run.present ne k none is_
  simp only [List.nil_append, show nextTurn [] p = 0 from rfl, Nat.zero_add] at np
  exact ⟨i, args, z, at_, val, np⟩

/-- **A reached turn of the prover holds the strategy's reply** to what the log delivered to it before, with this
turn's arguments last, in Core's run of the table the strategy induces. -/
theorem obeyed_prefix {X Y : Type} (τ : Strategy) (p : Party) (input : Nat → Provider I Id)
    (g : Dataflow (Action I) WireFn X Y) (x : X → Option Message) {h : Log} {i : Nat} {xs : List Message}
    {y : Option Message}
    (inside : h ++ [.turn i p (some xs) y] <+: ((play (τ.answers p input g x) g x).run []).2) :
    y = τ (delivered p h ++ [xs]) := by
  obtain ⟨t, eq⟩ := inside
  have one : delivered p [.turn i p (some xs) y] = [xs] := by simp [delivered]
  have reply : replies p [.turn i p (some xs) y] = [y] := by simp [replies]
  have at_ : (replies p ((play (τ.answers p input g x) g x).run []).2)[nextTurn h p]? = some y := by
    rw [← eq, Strategy.replies_append, Strategy.replies_append, reply, ← length_replies, List.append_assoc,
      List.getElem?_append_right (Nat.le_refl _)]
    simp
  have took : (delivered p ((play (τ.answers p input g x) g x).run []).2).take (nextTurn h p + 1) =
      delivered p h ++ [xs] := by
    rw [← eq, Strategy.delivered_append, Strategy.delivered_append, one,
      List.take_append_of_le_length (by simp [length_delivered])]
    exact List.take_of_length_le (by simp [length_delivered])
  rw [← took]
  exact Strategy.reply_at τ p input g x at_

theorem at_of_prefix {h L : Log} {e : Delivery} (pre : h ++ [e] <+: L) :
    L[h.length]? = some e ∧ L.take h.length = h := by
  obtain ⟨t, rfl⟩ := pre
  simp

theorem prefix_of_at {L : Log} {m : Nat} {e : Delivery} (at_ : L[m]? = some e) : L.take m ++ [e] <+: L := by
  obtain ⟨lt, rfl⟩ := List.getElem?_eq_some_iff.mp at_
  refine ⟨L.drop (m + 1), ?_⟩
  rw [List.append_assoc, List.singleton_append, List.getElem_cons_drop, List.take_append_drop]

/-- **One strategy on two tapes gives the same reply while the coins agree.** ONE normalized graph, one strategy `τ`,
the same inputs, and two tapes `input`, `input'` of the parties' private inputs. Entry `m` of the first run's log is a
reached turn of the prover, and the two tapes give the same coins at every challenge among the turns before `m`. Then
the reply at that turn's index in the table `τ` induces on the second tape is the first run's reply `y`. -/
theorem reply_same (τ : Strategy) (other : v ≠ p) {n : Nat} (N : Normalized I p v n) {g : Graph I n}
    (prepared : N.graph = .ok g) (input input' : Nat → Provider I Id) (x : Fin n → Option Message)
    {m i : Nat} {xs : List Message} {y : Option Message}
    (at_ : (((play (τ.answers p input g x) g x).run []).2)[m]? = some (.turn i p (some xs) y))
    (coins : ∀ (k : Nat) (slot : I v Message × Nat), k < m → (kinds N.source)[k]? = some (some slot) →
      input' (nextTurn ((((play (τ.answers p input g x) g x).run []).2).take k) v) slot.1 =
        input (nextTurn ((((play (τ.answers p input g x) g x).run []).2).take k) v) slot.1) :
    (τ.answers p input' g x).reply (nextTurn ((((play (τ.answers p input g x) g x).run []).2).take m) p) = y := by
  obtain ⟨seg, vals, turns, -, run⟩ := graph_turns (p := p) (τ.answers p input g x) rfl other N prepared x
  obtain ⟨seg', vals', turns', -, run'⟩ := graph_turns (p := p) (τ.answers p input' g x) rfl other N prepared x
  obtain ⟨len, -, each⟩ := turns.entries
  obtain ⟨len', -, each'⟩ := turns'.entries
  have log := congrArg Prod.snd run
  have log' := congrArg Prod.snd run'
  simp only at log log'
  set L := ((play (τ.answers p input g x) g x).run []).2 with hL
  set L' := ((play (τ.answers p input' g x) g x).run []).2 with hL'
  have mlt : m < seg.length := by
    have lt : m < L.length := (List.getElem?_eq_some_iff.mp at_).1
    rw [log] at lt at_
    simp only [List.length_append, List.length_singleton] at lt
    by_contra not
    obtain rfl : m = seg.length := by omega
    simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero,
      Option.some.injEq] at at_
    injection at_ with _ party
    exact other party
  have segk : ∀ k, k < seg.length → L.take k = seg.take k ∧ L[k]? = seg[k]? := fun k hk => by
    rw [log]
    exact ⟨List.take_append_of_le_length (Nat.le_of_lt hk), List.getElem?_append_left hk⟩
  have segk' : ∀ k, k < seg'.length → L'.take k = seg'.take k ∧ L'[k]? = seg'[k]? := fun k hk => by
    rw [log']
    exact ⟨List.take_append_of_le_length (Nat.le_of_lt hk), List.getElem?_append_left hk⟩
  have agree : ∀ (h : Log) (e e' : Delivery), h ++ [e] <+: L.take m → h ++ [e'] <+: L' → Alike e e' → e' = e := by
    intro h e e' inP inL' alike
    have inL : h ++ [e] <+: L := inP.trans (List.take_prefix _ _)
    obtain ⟨atk, takek⟩ := at_of_prefix inL
    obtain ⟨atk', takek'⟩ := at_of_prefix inL'
    have klt : h.length < m := by
      have := inP.length_le
      simp only [List.length_append, List.length_singleton, List.length_take] at this
      omega
    have ks : h.length < seg.length := by omega
    have ks' : h.length < seg'.length := by omega
    obtain ⟨kind, is_⟩ : ∃ kind, (kinds N.source)[h.length]? = some kind :=
      ⟨_, List.getElem?_eq_getElem (by omega)⟩
    have E := each h.length e kind (by rw [← (segk _ ks).2]; exact atk) is_
    have E' := each' h.length e' kind (by rw [← (segk' _ ks').2]; exact atk') is_
    rw [List.nil_append, ← (segk _ ks).1, takek] at E
    rw [List.nil_append, ← (segk' _ ks').1, takek'] at E'
    cases kind with
    | none =>
      obtain ⟨args, rfl⟩ := E
      obtain ⟨args', rfl⟩ := E'
      obtain ⟨-, -, rfl⟩ := alike
      cases args with
      | none => rfl
      | some zs =>
        have r := obeyed_prefix τ p input g x inL
        have r' := obeyed_prefix τ p input' g x inL'
        simp only [Option.bind_some] at r r' ⊢
        rw [r, r']
    | some slot =>
      obtain ⟨args, rfl⟩ := E
      obtain ⟨args', rfl⟩ := E'
      obtain ⟨-, -, rfl⟩ := alike
      have c := coins h.length slot klt is_
      rw [takek] at c
      change Delivery.turn _ _ _ (args.bind fun _ => (input' (nextTurn h v) slot.1 : Option Message).bind _) =
        Delivery.turn _ _ _ (args.bind fun _ => (input (nextTurn h v) slot.1 : Option Message).bind _)
      rw [c]
  have e_in : L.take m ++ [.turn i p (some xs) y] <+: L := prefix_of_at at_
  obtain ⟨-, next⟩ := play_prefix (τ.answers p input g x) (τ.answers p input' g x) g x (L.take m)
    (List.take_prefix _ _) agree
  obtain ⟨e', inL', alike⟩ := next _ e_in
  have mlen : (L.take m).length = m := by
    rw [List.length_take]; exact Nat.min_eq_left (Nat.le_of_lt (List.getElem?_eq_some_iff.mp at_).1)
  obtain ⟨atm', takem'⟩ := at_of_prefix inL'
  rw [mlen] at atm' takem'
  obtain ⟨kind, is_⟩ : ∃ kind, (kinds N.source)[m]? = some kind := ⟨_, List.getElem?_eq_getElem (by omega)⟩
  have E := each m _ kind (by rw [← (segk m mlt).2]; exact at_) is_
  have E' := each' m e' kind (by rw [← (segk' m (by omega)).2]; exact atm') is_
  rw [List.nil_append, ← (segk m mlt).1] at E
  rw [List.nil_append, ← (segk' m (by omega)).1, takem'] at E'
  cases kind with
  | some slot =>
    obtain ⟨args, eq⟩ := E
    injection eq with _ party
    exact absurd party.symm other
  | none =>
    obtain ⟨args, eq⟩ := E
    injection eq with _ _ given reply
    subst given
    obtain ⟨args', rfl⟩ := E'
    obtain ⟨-, -, same⟩ := alike
    subst same
    have r := obeyed_prefix τ p input g x e_in
    have r' := obeyed_prefix τ p input' g x inL'
    simp only [Option.bind_some] at r'
    rw [r', ← r]

end FlockArgument.Spot
