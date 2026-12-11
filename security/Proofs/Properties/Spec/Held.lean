module

public import Proofs.Properties.Spec.Accepted

/-!
# What the verifier's walk read, from an output it gives

An output of the verifier's walk at a round it holds read that round's message (`walk_held`, `walk_read`), and a last
round's accept is its check's (`last_ok`); a last round gives no bit of a run inside (`last_under`). A walk that ends
with a bit found the verifier's entry to no one with that bit's bytes (`walk_done_bytes`). What the verifier held at an
accepting last move holds the messages of the run's log at the same places (`message_held`).
-/

@[expose] public section

open Core

namespace Properties.Spec.Loop

/-- **At a round the verifier holds, an output read the round's message**: the log holds it, and the walk goes on from
it. -/
theorem walk_held {W : Type} {m : Message W} {next : Option ByteArray → Order W} {d : Capabilities} {id : String}
    {parties : List Party} {M : Log} {h : Held} {w : Option Waits} {r : Path} {q : Nat} {res : Flock.V Unit}
    (hw : (Order.round m next).walk .verifier d id parties () M h w = .output r q res)
    (hm : m.holds .verifier = true) :
    w = none ∧ ∃ e, M.message h.size = some e ∧
      (Order.round m next).walk .verifier d id parties () M h w =
        (next (if m.read parties then some e.bytes else none)).walk .verifier d id parties () (M.without h.size)
          (h.push (some ⟨e.bytes, e.time⟩)) none := by
  rw [walk_round] at hw ⊢
  simp only [hm, Bool.not_true, Bool.false_eq_true, ite_false] at hw ⊢
  rcases w with _ | ⟨wake, senders⟩
  · refine ⟨rfl, ?_⟩
    simp only at hw ⊢
    split at hw
    · rename_i mv hs
      subst hw
      cases hmsg : M.message h.size with
      | none =>
        rcases step_move_none hmsg hs with ⟨_, _, h1⟩ | ⟨_, h1⟩ | ⟨_, h1⟩ | ⟨_, _, h1⟩ <;> cases h1
      | some e => obtain ⟨_, h1⟩ := step_move_some hmsg hs; cases h1
    · rename_i rd L' h' hs
      obtain ⟨e, he, rfl, rfl, rfl⟩ := step_on hs
      exact ⟨e, he, rfl⟩
  · cases hw

/-- `walk_held` at a round whose message the order reads. -/
theorem walk_read {W : Type} {m : Message W} {next : Option ByteArray → Order W} {d : Capabilities} {id : String}
    {parties : List Party} {M : Log} {h : Held} {w : Option Waits} {r : Path} {q : Nat} {res : Flock.V Unit}
    (hw : (Order.round m next).walk .verifier d id parties () M h w = .output r q res)
    (hm : m.holds .verifier = true) (hread : m.read parties = true) :
    w = none ∧ ∃ e, M.message h.size = some e ∧
      (next (some e.bytes)).walk .verifier d id parties () (M.without h.size) (h.push (some ⟨e.bytes, e.time⟩))
        none = .output r q res := by
  obtain ⟨hw0, e, he, heq⟩ := walk_held hw hm
  rw [heq] at hw
  simp only [hread, ite_true] at hw
  exact ⟨hw0, e, he, hw⟩

/-- **A last round's accept is its check's**, of the run itself, on what the verifier holds. -/
theorem last_ok {W : Type} {check : View Unit → Flock.V Unit} {d : Capabilities} {id : String} {parties : List Party}
    {M : Log} {h : Held} {w : Option Waits} {r : Path} {q : Nat}
    (hw : (Order.last check : Order W).walk .verifier d id parties () M h w = .output r q (.ok ())) :
    r = [] ∧ check { given := (), held := h, randomness := .empty, now := d.now, kept := d.kept id } = .ok () := by
  rw [walk_last] at hw
  rcases w with _ | ⟨wake, senders⟩
  · simp only [lastMove_verifier] at hw
    split at hw
    · cases hw
    · obtain ⟨rfl, -, hres⟩ := Move.output.inj hw
      refine ⟨rfl, ?_⟩
      split at hres
      · cases hres
      · exact hres
  · cases hw

/-- **A last round gives no bit of a run inside.** -/
theorem last_under {W : Type} {check : View Unit → Flock.V Unit} {d : Capabilities} {id : String} {parties : List Party}
    {M : Log} {h : Held} {w : Option Waits} {k : Nat} {r : Path} {q : Nat} {res : Flock.V Unit} :
    (Order.last check : Order W).walk .verifier d id parties () M h w ≠ .output (k :: r) q res := by
  intro hw
  rw [walk_last] at hw
  rcases w with _ | ⟨wake, senders⟩
  · simp only [lastMove_verifier] at hw
    split at hw
    · cases hw
    · cases hw
  · cases hw

theorem last_wait {W : Type} {check : View Unit → Flock.V Unit} {d : Capabilities} {id : String} {parties : List Party}
    {M : Log} {h : Held} {w : Waits} {r : Path} {q : Nat} {res : Flock.V Unit} :
    (Order.last check : Order W).walk .verifier d id parties () M h (some w) ≠ .output r q res := by
  intro hw
  rw [walk_last] at hw
  cases hw

/-- A last round that refuses gives no accept, and no bit of a run inside. -/
theorem last_throw {W : Type} {why : String} {d : Capabilities} {id : String} {parties : List Party} {M : Log} {h : Held}
    {w : Option Waits} {r : Path} {q : Nat} {res : Flock.V Unit} (hres : r = [] → res = .ok ()) :
    (Order.last (fun _ => throw why) : Order W).walk .verifier d id parties () M h w ≠ .output r q res := by
  intro hw
  cases r with
  | cons k r => exact last_under hw
  | nil =>
    rw [hres rfl] at hw
    have := (last_ok hw).2
    simp [throw, throwThe, MonadExceptOf.throw] at this

/-- **A walk that ends with a bit found it**: the verifier's entry to no one, with the bit's bytes. -/
theorem walk_done_bytes (d : Capabilities) {W : Type} (O : Order W) :
    ∀ (id : String) (parties : List Party) (M : Log) (h : Held) (w : Option Waits) (b : Stamped),
    O.walk .verifier d id parties () M h w = .done (some b) → ∃ e ∈ M, Own e ∧ e.bytes = b.bytes := by
  induction O with
  | round m next ih =>
    intro id parties M h w b hw
    rw [walk_round] at hw
    split at hw
    · exact ih none id parties M _ w b hw
    · rcases w with _ | ⟨wake, senders⟩
      · simp only at hw
        split at hw
        · rename_i mv hs
          subst hw
          cases hmsg : M.message h.size with
          | none =>
        rcases step_move_none hmsg hs with ⟨_, _, h1⟩ | ⟨_, h1⟩ | ⟨_, h1⟩ | ⟨_, _, h1⟩ <;> cases h1
          | some e => obtain ⟨_, h1⟩ := step_move_some hmsg hs; cases h1
        · rename_i r L' h' hs
          obtain ⟨e, _, rfl, rfl, rfl⟩ := step_on hs
          obtain ⟨e', he', ho, hb⟩ := ih _ id parties _ _ none b hw
          exact ⟨e', Log.mem_without he', ho, hb⟩
      · cases hw
  | run rid input rparties inner next _ ihNext =>
    intro id parties M h w b hw
    rw [walk_run] at hw
    generalize innerOf d rid rparties inner (M.inside h.size) = x at hw
    split at hw
    · obtain ⟨e, he, ho, hb⟩ := ihNext id parties _ _ w b hw
      exact ⟨e, Log.mem_outside he, ho, hb⟩
    · obtain ⟨e, he, ho, hb⟩ := ihNext id parties _ _ _ b hw
      exact ⟨e, Log.mem_outside he, ho, hb⟩
    · rename_i hd _
      exact absurd (under_done hw) (hd _)
  | last check =>
    intro id parties M h w b hw
    rw [walk_last] at hw
    rcases w with _ | ⟨wake, senders⟩
    · simp only at hw
      rw [lastMove_verifier] at hw
      split at hw
      · rename_i bit hf
        cases hw
        have h1 := Array.mem_of_find?_eq_some hf
        have h2 := Array.find?_some hf
        simp only [Bool.and_eq_true, List.isEmpty_iff, beq_iff_eq] at h2
        exact ⟨bit, h1, ⟨h2.1.1.1, h2.1.2, h2.2⟩, rfl⟩
      · cases hw
    · cases hw

/-- **A run followed by a last round that accepts ended**: the verifier's own `build` of the run's spec gives its bit on
the run's log, and the last round's check accepts with that bit held. -/
theorem run_last_ok {S : Spec} {pp : S.Params} {x : S.Statement} {W : Type} {input : W → S.Input}
    {check : View Unit → Flock.V Unit} {d : Capabilities} {id : String} {parties : List Party} {M : Log} {h : Held}
    {q : Nat} (hv : S.parties.contains .verifier = true)
    (hw : (S.run pp x input (.last check)).walk .verifier d id parties () M h none = .output [] q (.ok ())) :
    ∃ bit, build S pp .verifier x () (M.inside h.size) d = .done bit ∧
      check { given := (), held := h.push bit, randomness := .empty, now := d.now, kept := d.kept id } =
        .ok () := by
  replace hw := (build_run S pp x input (.last check) .verifier d id parties () M h none).symm.trans hw
  rw [hv, if_pos rfl] at hw
  generalize hb : build S pp .verifier x (Party.Reads.map input .verifier ()) (M.inside h.size) d = mv at hw
  cases mv with
  | done bit => exact ⟨bit, hb, (last_ok hw).2⟩
  | wait wake senders => exact absurd hw last_wait
  | _ => exact absurd hw under_output_nil

/-- An entry of the run at `k` is, labelled with `k`, an entry of the log. -/
theorem mem_inside_run {L : Log} {k : Nat} {e : Entry} (h : e ∈ L.inside k) : { e with run := k :: e.run } ∈ L := by
  obtain ⟨e₀, h₀, hf⟩ := Array.mem_filterMap.mp h
  have hf' : Log.Into k e₀ = some e := hf
  unfold Log.Into at hf'
  split at hf'
  · rename_i first rest hr
    split at hf'
    · rename_i hk
      cases hf'
      have : first = k := by simpa using hk
      subst this
      have : e₀ = { e₀ with run := first :: rest } := by cases e₀; simp_all
      rw [← this]
      exact h₀
    · cases hf'
  · cases hf'

theorem find?_dropLast {α : Type} (f : α → Bool) {c : α} :
    ∀ l : List α, l.dropLast.find? f = some c → l.find? f = some c
  | [], h => by simp at h
  | [_], h => by simp at h
  | a :: b :: t, h => by
    rw [List.dropLast_cons_cons, List.find?_cons] at h
    rw [List.find?_cons]
    cases hf : f a
    · rw [hf] at h; exact find?_dropLast f (b :: t) h
    · rw [hf] at h; exact h

theorem find?_eraseIdx {α : Type} (f : α → Bool) :
    ∀ (l : List α) (i : Nat) (hi : i < l.length), f l[i] = false → (l.eraseIdx i).find? f = l.find? f
  | [], _, hi, _ => by simp at hi
  | a :: l, 0, _, h => by simp at h; simp [h]
  | a :: l, i + 1, hi, h => by
    simp only [List.eraseIdx_cons_succ, List.find?_cons]
    rw [find?_eraseIdx f l i (by simpa using hi) (by simpa using h)]

theorem message_pop {L : Log} {p : Nat} {c : Entry} (h : Log.message L.pop p = some c) : L.message p = some c := by
  rw [Log.message_eq, ← Array.find?_toList] at h ⊢
  rw [Array.toList_pop] at h
  exact find?_dropLast _ _ h

theorem message_map {L : Log} {p : Nat} (τ : Entry → Nat) :
    Log.message (L.map fun e => { e with time := τ e }) p = (L.message p).map fun e => { e with time := τ e } := by
  rw [Log.message_eq, Log.message_eq, Array.find?_map]
  rfl

theorem message_without_ne {L : Log} {p q : Nat} (hpq : p ≠ q) : (L.without q).message p = L.message p := by
  rw [Log.without_eq]
  split
  · rename_i i hi
    have hq := Array.findFinIdx?_eq_some_iff.mp hi
    rw [Log.message_eq, Log.message_eq, ← Array.find?_toList, ← Array.find?_toList, Array.toList_eraseIdx]
    refine find?_eraseIdx _ _ _ (by simp) ?_
    have h1 := hq.1
    simp only [Log.At, Bool.and_eq_true, beq_iff_eq] at h1
    have h2 : L[i.val].place = q := h1.2
    simp [Log.At, h2, Ne.symm hpq]
  · rfl

/-- What the verifier held at its accepting last move holds the messages of the log at the same places. -/
theorem message_held {log : Log} {τ : Entry → Nat} {p : Nat} {c : Entry}
    (h : Log.message (((log.of .verifier).pop).map fun e => { e with time := τ e }) p = some c) :
    ∃ c', (log.of .verifier).message p = some c' ∧ c'.bytes = c.bytes := by
  rw [message_map] at h
  cases hm : Log.message (log.of .verifier).pop p with
  | none => rw [hm] at h; cases h
  | some c' => rw [hm] at h; cases h; exact ⟨c', message_pop hm, rfl⟩

/-- An entry of what the verifier held at its accepting last move is, but for its time, one of the log's. -/
theorem mem_held {log : Log} {τ : Entry → Nat} {e : Entry}
    (h : e ∈ ((log.of .verifier).pop).map fun e => { e with time := τ e }) :
    ∃ e' ∈ log.of .verifier, e = { e' with time := τ e' } := by
  obtain ⟨e', he', rfl⟩ := Array.mem_map.mp h
  refine ⟨e', ?_, rfl⟩
  rw [← Array.mem_toList_iff, Array.toList_pop] at he'
  exact Array.mem_toList_iff.mp (List.mem_of_mem_dropLast he')

end Properties.Spec.Loop
