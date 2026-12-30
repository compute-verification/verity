module

public import Proofs.Constructions.Flock.Spot.Prefix
public import Proofs.Constructions.Flock.Spot.Delivery
public import Proofs.Constructions.Flock.Spot.Protocol
public import evidence.Reference.Flock.Play

/-!
# ONE accepted run of a compiled graph, read turn by turn

`read_run`: for any source interaction, prover and tape of coins, an accepted run's canonical padded transcript holds
the tape's coins at each challenge and the prover's reply at each reply, on any tape agreeing at every earlier challenge.
The last is TWO executions against one `Strategy`: it reads no later coin (`reply_same`).
-/

@[expose] public section

set_option autoImplicit false

namespace FlockArgument.Spot

open Verity Rounds Rounds.Execution Verity.Flock.Argument

section Turns

variable {I : Inputs} {p v : Party}

/-- **The turns, entry by entry**: one log entry for each turn, each the turn's entry from the log before it. -/
theorem Turns.entries {a : Answers I} : ∀ {ks : List (Kind I v)} {h seg : Log}, Turns a p ks h seg →
    seg.length = ks.length ∧ ∀ (k : Nat) (e : Delivery) (kind : Kind I v), seg[k]? = some e → ks[k]? = some kind →
      Entry a p (h ++ seg.take k) e kind
  | [], _, _, one => by cases one; simp
  | _ :: _, h, _, ⟨e, rest, eq, entry, tail⟩ => by
    subst eq
    obtain ⟨len, each⟩ := tail.entries
    refine ⟨by simp [len], fun k e' kind at_ is_ => ?_⟩
    cases k with
    | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at at_ is_
      subst at_ is_
      simpa using entry
    | succ k => simpa using each k e' kind (by simpa using at_) (by simpa using is_)

theorem nextTurn_concat (h : Log) (i : Nat) (q q' : Party) (xs : List Message) (y : Option Message) :
    nextTurn (h ++ [.turn i q (some xs) y]) q' = nextTurn h q' + if q = q' then 1 else 0 := by
  by_cases same : q = q' <;> simp [nextTurn, List.countP_append, same]

/-- **A run whose results are all present reaches every turn.** Turn `k` is in the log with its arguments and its
result, which is its value there, and the parties' turn indices count the replies and the challenges before it. -/
theorem Turns.present {a : Answers I} (ne : p ≠ v) : ∀ {ks : List (Kind I v)} {h seg : Log} {zs : List Message},
    Turns a p ks h seg → results seg = zs.map some → ∀ (k : Nat) (kind : Kind I v), ks[k]? = some kind →
      ∃ (i : Nat) (args : List Message) (z : Message),
        seg[k]? = some (.turn i (kind.party p) (some args) (some z)) ∧ zs[k]? = some z ∧
          kind.value a p (h ++ seg.take k) = some z ∧
          nextTurn (h ++ seg.take k) p = nextTurn h p + (ks.take k).countP Option.isNone ∧
          nextTurn (h ++ seg.take k) v = nextTurn h v + (ks.take k).countP Option.isSome
  | [], _, _, _, _, _, k, kind, is_ => by simp at is_
  | first :: ks, h, seg, zs, ⟨e, rest, eq, ⟨given, entry⟩, tail⟩, full, k, kind, is_ => by
    subst eq entry
    cases zs with
    | nil => simp [results] at full
    | cons z zs =>
      obtain ⟨reply, more⟩ : _ = some z ∧ results rest = zs.map some := by simpa [results] using full
      obtain ⟨args, rfl, value⟩ := Option.bind_eq_some_iff.mp reply
      cases k with
      | zero =>
        obtain rfl : first = kind := by simpa using is_
        exact ⟨nextTurn h (first.party p), args, z, by simp [value], rfl, by simpa using value, by simp, by simp⟩
      | succ k =>
        obtain ⟨i, args', z', at_, val, value', np, nv⟩ := tail.present ne more k kind (by simpa using is_)
        rw [List.append_assoc, List.singleton_append] at value' np nv
        rw [← List.singleton_append, ← List.append_assoc, nextTurn_concat, List.append_assoc] at np nv
        refine ⟨i, args', z', by simpa using at_, by simpa using val, by simpa using value', ?_, ?_⟩
        · rw [List.take_succ_cons, List.take_succ_cons, List.countP_cons]
          cases first <;> simp_all [Kind.party, Ne.symm ne]; omega
        · rw [List.take_succ_cons, List.take_succ_cons, List.countP_cons]
          cases first <;> simp_all [Kind.party, Ne.symm ne]; omega

/-- **A reached turn of the prover holds `τ`'s reply** to what the log delivered to it before, with this turn's
arguments last, in Core's run of the table `τ` induces. -/
theorem obeyed_prefix {X Y : Type} (τ : Strategy) (p : Party) (input : Nat → Provider I Id)
    (g : Protocol (Local I) X Y) (x : X → Option Message) {h : Log} {i : Nat} {xs : List Message}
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

/-- Entry `k` of a run's log is the entry of the graph's turn `k`, from the log before it. -/
theorem entry_at {a : Answers I} (prover : a.prover = p) (other : v ≠ p) {n : Nat} (N : Normalized I p v n)
    {g : Protocol (Local I) (Fin n) Unit} (prepared : N.graph = g) (x : Fin n → Option Message) {k : Nat} {e : Delivery} {kind : Kind I v}
    (at_ : ((play a g x).run []).2[k]? = some e) (is_ : (N.slots.map Normalized.Slot.challenge?)[k]? = some kind) :
    Entry a p (((play a g x).run []).2.take k) e kind := by
  obtain ⟨seg, turns, run⟩ := graph_turns a prover other N prepared x
  obtain ⟨len, each⟩ := turns.entries
  have lt : k < seg.length := len ▸ (List.getElem?_eq_some_iff.mp is_).1
  rw [run] at at_ ⊢
  rw [List.getElem?_append_left lt] at at_
  rw [List.take_append_of_le_length (Nat.le_of_lt lt)]
  simpa using each k e kind at_ is_

/-- **One prover on two tapes gives the same reply while the coins agree.** If entry `m` of the first run's log is a
reached prover turn and `input`, `input'` agree on every earlier challenge, `τ` replies `y` there on `input'`. -/
theorem reply_same (τ : Strategy) (other : v ≠ p) {n : Nat} (N : Normalized I p v n) {g : Protocol (Local I) (Fin n) Unit}
    (prepared : N.graph = g) (input input' : Nat → Provider I Id) (x : Fin n → Option Message)
    {m i : Nat} {xs : List Message} {y : Option Message} (is_ : (N.slots.map Normalized.Slot.challenge?)[m]? = some none)
    (at_ : (((play (τ.answers p input g x) g x).run []).2)[m]? = some (.turn i p (some xs) y))
    (coins : ∀ (k : Nat) (slot : I v Message × Nat), k < m → (N.slots.map Normalized.Slot.challenge?)[k]? = some (some slot) →
      input' (nextTurn ((((play (τ.answers p input g x) g x).run []).2).take k) v) slot.1 =
        input (nextTurn ((((play (τ.answers p input g x) g x).run []).2).take k) v) slot.1) :
    (τ.answers p input' g x).reply (nextTurn ((((play (τ.answers p input g x) g x).run []).2).take m) p) = y := by
  have before := prefix_of_at at_
  obtain ⟨-, next⟩ := play_prefix (τ.answers p input g x) (τ.answers p input' g x) g x _ (List.take_prefix m _) (by
    intro h e e' inP inL' alike
    have inL := inP.trans (List.take_prefix _ _)
    obtain ⟨atk, takek⟩ := at_of_prefix inL
    obtain ⟨atk', takek'⟩ := at_of_prefix inL'
    have klt : h.length < m := by
      have := inP.length_le
      simp only [List.length_append, List.length_singleton, List.length_take] at this
      omega
    obtain ⟨kind, isk⟩ : ∃ kind, (N.slots.map Normalized.Slot.challenge?)[h.length]? = some kind :=
      ⟨_, List.getElem?_eq_getElem (klt.trans (List.getElem?_eq_some_iff.mp is_).1)⟩
    obtain ⟨args, rfl⟩ := takek ▸ entry_at (p := p) rfl other N prepared x atk isk
    obtain ⟨args', rfl⟩ := takek' ▸ entry_at (p := p) rfl other N prepared x atk' isk
    obtain ⟨-, -, rfl⟩ := alike
    cases args with
    | none => rfl
    | some zs =>
      cases kind with
      | none => exact congrArg _ ((obeyed_prefix τ p input' g x inL').trans (obeyed_prefix τ p input g x inL).symm)
      | some slot =>
        have same := coins h.length slot klt isk
        rw [takek] at same
        exact congrArg (fun c : Option Message => Delivery.turn _ _ _ (c.bind (Message.sized slot.2))) same)
  obtain ⟨e', inL', alike⟩ := next _ before
  obtain ⟨atm', takem'⟩ := at_of_prefix inL'
  rw [List.length_take, Nat.min_eq_left (Nat.le_of_lt (List.getElem?_eq_some_iff.mp at_).1)] at atm' takem'
  obtain ⟨args, eq⟩ := entry_at (p := p) rfl other N prepared x at_ is_
  injection eq with _ _ given
  subst given
  obtain ⟨args', rfl⟩ := takem' ▸ entry_at (p := p) rfl other N prepared x atm' is_
  obtain ⟨-, -, rfl⟩ := alike
  exact (obeyed_prefix τ p input' g x inL').trans (obeyed_prefix τ p input g x before).symm

end Turns

theorem sized_some' {c : Option Message} {w : Nat} {z : Message} (h : c.bind (Message.sized w) = some z) :
    c = some z ∧ z.length = w := by
  obtain ⟨m, rfl, sz⟩ := Option.bind_eq_some_iff.mp h
  unfold Message.sized at sz
  split at sz
  · cases sz; exact ⟨rfl, ‹_›⟩
  · cases sz

/-- **ONE accepted run of a compiled graph, turn by turn.** -/
theorem read_run {src : Protocol (Port Ask "prover" "verifier") (Fin 1) Unit} {g : Protocol (Local Ask) (Fin 1) Unit}
    (prepared : normalize src = g) (τ : Strategy) (d : Message) (input : Nat → Provider Ask Id)
    (yes : ((play (τ.answers "prover" input g fun _ => some d) g fun _ => some d).run []).1 () = some [true]) :
    ∃ xs : List Message,
      (Normalize.schedule src).canonical (d :: xs) = true ∧
      (Normalize.schedule src).decide (d :: xs) = true ∧
      xs.length = ((Normalize.schedule src).slots.map Normalized.Slot.challenge?).length ∧
      (∀ (k : Nat) (slot : Ask "verifier" Message × Nat), ((Normalize.schedule src).slots.map Normalized.Slot.challenge?)[k]? = some (some slot) →
        ∃ z, xs[k]? = some z ∧ input ((((Normalize.schedule src).slots.map Normalized.Slot.challenge?).take k).countP Option.isSome) slot.1 = some z ∧
          z.length = slot.2) ∧
      ∀ (k : Nat), ((Normalize.schedule src).slots.map Normalized.Slot.challenge?)[k]? = some none → ∀ input' : Nat → Provider Ask Id,
        (∀ (k' : Nat) (slot : Ask "verifier" Message × Nat), k' < k → ((Normalize.schedule src).slots.map Normalized.Slot.challenge?)[k']? = some (some slot) →
          input' ((((Normalize.schedule src).slots.map Normalized.Slot.challenge?).take k').countP Option.isSome) slot.1 =
            input ((((Normalize.schedule src).slots.map Normalized.Slot.challenge?).take k').countP Option.isSome) slot.1) →
        (τ.answers "prover" input' g fun _ => some d).reply ((((Normalize.schedule src).slots.map Normalized.Slot.challenge?).take k).countP Option.isNone) =
          xs[k]? := by
  obtain ⟨seg, run, eq⟩ := graph_turns (p := "prover")
    (τ.answers "prover" input g fun _ => some d) rfl (by decide) (Normalize.schedule src) prepared (fun _ => some d)
  have one : List.ofFn (fun _ : Fin 1 => some d) = [some d] := by simp
  rw [one] at eq
  have log := congrArg Prod.snd eq
  have out := congrFun (congrArg Prod.fst eq) ()
  simp only at log out
  rw [out] at yes
  obtain ⟨full, given, verdict⟩ := Option.map_eq_some_iff.mp yes
  have all := mapM_id_some.mp given
  cases full with
  | nil => simp at all
  | cons d' xs =>
    simp only [List.singleton_append, List.map_cons, List.cons.injEq, Option.some.injEq] at all
    obtain ⟨rfl, all⟩ := all
    have decided : (Normalize.schedule src).decide (d :: xs) = true := by simpa using verdict
    have canonical : (Normalize.schedule src).canonical (d :: xs) = true := (Normalize.schedule src).canonical_of_decide _ decided
    have ne : ("prover" : Party) ≠ "verifier" := by decide
    refine ⟨xs, canonical, decided, ?_, ?_, ?_⟩
    · have := congrArg List.length all
      rw [run.results_length] at this
      simpa only [List.length_map] using this.symm
    · intro k slot is_
      obtain ⟨_, _, z, -, vz, cz, -, nv⟩ := run.present ne all k _ is_
      have h := sized_some' cz
      rw [nv, show nextTurn [] "verifier" + _ = _ from Nat.zero_add _] at h
      exact ⟨z, vz, h.1, h.2⟩
    · intro k is_ input' agree
      obtain ⟨L, hL⟩ : ∃ L, L =
          ((play (τ.answers "prover" input g fun _ => some d) g fun _ => some d).run []).2 := ⟨_, rfl⟩
      rw [← hL] at log
      obtain ⟨i, args, z, at_, vz, -, np, -⟩ := run.present ne all k _ is_
      have lt := (List.getElem?_eq_some_iff.mp at_).1
      have atL : L[k]? = some (.turn i "prover" (some args) (some z)) := by
        rw [log, List.getElem?_append_left lt]; exact at_
      have takeL : ∀ k', k' ≤ k → L.take k' = seg.take k' := fun k' le => by
        rw [log]; exact List.take_append_of_le_length (by omega)
      have rs := reply_same τ (p := "prover") (v := "verifier") (by decide) (Normalize.schedule src) prepared input input'
        (fun _ => some d) (m := k) (i := i) (xs := args) (y := some z) is_ (by rw [← hL]; exact atL)
        (by
          intro k' slot klt is_k
          obtain ⟨_, _, _, -, -, -, -, nvk⟩ := run.present ne all k' _ is_k
          rw [← hL, takeL k' (by omega), show nextTurn (seg.take k') "verifier" = _ by simpa [nextTurn] using nvk]
          exact agree k' slot klt is_k)
      rw [← hL, takeL k (Nat.le_refl _), show nextTurn (seg.take k) "prover" = _ by simpa [nextTurn] using np] at rs
      rw [vz]
      exact rs

end FlockArgument.Spot
