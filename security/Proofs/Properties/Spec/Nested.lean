module

public import Proofs.Properties.Spec.Held
public import Proofs.Properties.Spec.AdaptiveSound
public import Properties.Spec.Moved

/-!
# The verifier's moves in a run inside, and what they read

A move past a round the verifier holds read that round's message (`walk_past`); a last round's move is its output or
a bit (`last_position`, `last_send`). A move inside a run is the run's spec's own move by `build` on the run's log
(`run_under`). Over a family, the walk's move is a member's own, or the last round's on the members' bits
(`each_walk`). What the verifier holds before an entry of a log, each entry at some time, holds the messages of the
log's runs at the same places, up to their times (`message_before`, `message_before_inside`).
-/

@[expose] public section

open Core Core.Spec

namespace Properties.Spec.Loop

/-- **A move past a round the verifier holds read the round's message**: the log holds it, and the walk goes on from
it. -/
theorem walk_past {W : Type} {m : Message W} {next : Option ByteArray → Order W} {d : Capabilities} {id : String}
    {parties : List Party} {M : Log} {h : Held} {w : Option Waits} {mv : Move} {t : Nat}
    (hw : (Order.round m next).walk .verifier d id parties () M h w = mv) (hm : m.holds .verifier = true)
    (ht : mv.position.head? = some t) (hlt : h.size < t) :
    w = none ∧ ∃ e, M.message h.size = some e ∧
      (next (if m.read parties then some e.bytes else none)).walk .verifier d id parties () (M.without h.size)
        (h.push (some ⟨e.bytes, e.time⟩)) none = mv := by
  rw [walk_round] at hw
  simp only [hm, Bool.not_true, Bool.false_eq_true, ite_false] at hw
  rcases w with _ | ⟨wake, senders⟩
  · refine ⟨rfl, ?_⟩
    simp only at hw
    split at hw
    · rename_i mv' hs
      subst hw
      exfalso
      cases hmsg : M.message h.size with
      | none =>
        rcases step_move_none hmsg hs with ⟨_, _, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, _, rfl⟩ <;>
          simp [Move.position] at ht <;> omega
      | some e =>
        obtain ⟨_, rfl⟩ := step_move_some hmsg hs
        simp [Move.position] at ht; omega
    · rename_i rd L' h' hs
      obtain ⟨e, he, rfl, rfl, rfl⟩ := step_on hs
      exact ⟨e, he, hw⟩
  · subst hw; simp [Move.position] at ht

/-- `walk_past` at a round whose message the order reads. -/
theorem walk_past_read {W : Type} {m : Message W} {next : Option ByteArray → Order W} {d : Capabilities} {id : String}
    {parties : List Party} {M : Log} {h : Held} {w : Option Waits} {mv : Move} {t : Nat}
    (hw : (Order.round m next).walk .verifier d id parties () M h w = mv) (hm : m.holds .verifier = true)
    (hread : m.read parties = true) (ht : mv.position.head? = some t) (hlt : h.size < t) :
    w = none ∧ ∃ e, M.message h.size = some e ∧
      (next (some e.bytes)).walk .verifier d id parties () (M.without h.size) (h.push (some ⟨e.bytes, e.time⟩))
        none = mv := by
  obtain ⟨hw0, e, he, h⟩ := walk_past hw hm ht hlt
  simp only [hread, ↓reduceIte] at h
  exact ⟨hw0, e, he, h⟩

/-- **A last round's move at a place is its output there.** -/
theorem last_position {W : Type} {check : View Unit → Flock.V Unit} {d : Capabilities} {id : String} {parties : List Party}
    {M : Log} {h : Held} {w : Option Waits} {mv : Move} {t : Nat}
    (hw : (Order.last check : Order W).walk .verifier d id parties () M h w = mv) (ht : mv.position.head? = some t) :
    ∃ res, mv = .output [] h.size res := by
  rw [walk_last] at hw
  rcases w with _ | ⟨wake, senders⟩
  · simp only [lastMove_verifier] at hw
    split at hw
    · subst hw; simp [Move.position] at ht
    · exact ⟨_, hw.symm⟩
  · subst hw; simp [Move.position] at ht

/-- A last round sends nothing. -/
theorem last_send {W : Type} {check : View Unit → Flock.V Unit} {d : Capabilities} {id : String} {parties : List Party}
    {M : Log} {h : Held} {w : Option Waits} {r : Path} {q : Nat} {rs : List Party} {b : ByteArray} {s : String}
    {pg : Option String} {kp : Bool} :
    (Order.last check : Order W).walk .verifier d id parties () M h w ≠ .send r q rs b s pg kp := by
  intro hw
  obtain ⟨res, hres⟩ := last_position hw (t := (r ++ [q]).headD 0) (by cases r <;> simp [Move.position])
  cases hres

/-- A round of another party's message to the verifier, then a last round, sends nothing. -/
theorem round_last_send {W : Type} {m : Message W} {check : View Unit → Flock.V Unit} {d : Capabilities} {id : String}
    {parties : List Party} {M : Log} {h : Held} {w : Option Waits} {r : Path} {q : Nat} {rs : List Party}
    {b : ByteArray} {s : String} {pg : Option String} {kp : Bool} (hm : m.holds .verifier = true)
    (hs : m.sender ≠ .verifier) :
    (Order.round m fun _ => (Order.last check : Order W)).walk .verifier d id parties () M h w ≠
      .send r q rs b s pg kp := by
  intro hw
  rw [walk_round] at hw
  simp only [hm, Bool.not_true, Bool.false_eq_true, ite_false] at hw
  rcases w with _ | ⟨wake, senders⟩
  · simp only at hw
    split at hw
    · rename_i mv hst
      subst hw
      cases hmsg : M.message h.size with
      | none =>
        rcases step_move_none hmsg hst with ⟨_, _, h1⟩ | ⟨_, h1⟩ | ⟨_, h1⟩ | ⟨h2, _, h1⟩
        · cases h1
        · cases h1
        · cases h1
        · exact hs h2
      | some e => obtain ⟨_, h1⟩ := step_move_some hmsg hst; cases h1
    · exact last_send hw
  · cases hw

/-- **A move inside a run is the run's spec's own**, by `build` on the run's log, under the run's place. -/
theorem run_under {S : Spec} {pp : S.Params} {x : S.Statement} {W : Type} {input : W → S.Input} {next : Order W}
    {d : Capabilities} {id : String} {parties : List Party} {M : Log} {h : Held} {w : Option Waits} {mv : Move}
    (hv : S.parties.contains .verifier = true)
    (hw : (S.run pp x input next).walk .verifier d id parties () M h w = mv) (ht : mv.position.head? = some h.size) :
    ∃ mv', build S pp .verifier x () (M.inside h.size) d = mv' ∧ mv'.under h.size = mv := by
  replace hw := (build_run S pp x input next .verifier d id parties () M h w).symm.trans hw
  simp only [hv, ↓reduceIte] at hw
  generalize hb : build S pp .verifier x (Party.Reads.map input .verifier ()) (M.inside h.size) d = mv' at hw
  cases mv' with
  | done bit =>
    have := walk_top d next id parties _ _ w h.size (hw ▸ ht)
    simp at this
  | wait wake senders =>
    have := walk_top d next id parties _ _ _ h.size (hw ▸ ht)
    simp at this
  | _ => exact ⟨_, hb, hw⟩

/-- **Over a family, the walk's move is a member's own**, by `build` on its run's log, under its place, **or the last
round's**, on the bits of the members' runs; where the last round moves with no wait, every member's run ended with its
bit. -/
theorem each_walk {S : Spec} {pp : S.Params} {W : Type} {input : W → Nat → S.Input} {check : View Unit → Flock.V Unit}
    {d : Capabilities} {id : String} {parties : List Party} (hv : S.parties.contains .verifier = true) :
    ∀ (members : List S.Statement) (n : Nat) (M : Log) (h : Held) (w : Option Waits) (mv : Move), h.size = n →
    ((members.zipIdx n).foldr (fun (x, k) rest => S.run pp x (fun w => input w k) rest) (.last check)).walk
      .verifier d id parties () M h w = mv →
    (∃ j, ∃ hj : j < members.length, ∃ mv', build S pp .verifier members[j] () (M.inside (n + j)) d = mv' ∧
      mv'.under (n + j) = mv) ∨
    (∃ (bits : List (Option Stamped)) (M' : Log) (w' : Option Waits), bits.length = members.length ∧
      (w' = none → w = none ∧ ∀ j (hj : j < members.length) (hb : j < bits.length),
        build S pp .verifier members[j] () (M.inside (n + j)) d = .done bits[j]) ∧
      (Order.last check : Order W).walk .verifier d id parties () M' (h ++ bits.toArray) w' = mv) := by
  intro members
  induction members with
  | nil =>
    intro n M h w mv _ hw
    refine .inr ⟨[], M, w, rfl, fun hw' => ⟨hw', fun j hj => absurd hj (by simp)⟩, ?_⟩
    simpa using hw
  | cons a l ih =>
    intro n M h w mv hn hw
    simp only [List.zipIdx_cons, List.foldr_cons] at hw
    replace hw := (build_run S pp a (fun w => input w n) _ .verifier d id parties () M h w).symm.trans hw
    simp only [hv, ↓reduceIte] at hw
    generalize hb : build S pp .verifier a (Party.Reads.map (fun w => input w n) .verifier ()) (M.inside h.size)
      d = mv' at hw
    have hio : ∀ j, (M.outside h.size).inside (n + 1 + j) = M.inside (n + (j + 1)) := fun j => by
      rw [Log.inside_outside (by omega)]; congr 1; omega
    cases mv' with
    | done bit =>
      rcases ih (n + 1) _ _ w mv (by simp [hn]) hw with ⟨j, hj, mv'', hj', hu⟩ | ⟨bits, M', w', hl, hd, hlast⟩
      · refine .inl ⟨j + 1, by simp; omega, mv'', ?_, ?_⟩
        · simpa [hio] using hj'
        · rw [← hu]; congr 1; omega
      · refine .inr ⟨bit :: bits, M', w', by simp [hl], fun hw' => ⟨(hd hw').1, fun j hj hb' => ?_⟩, ?_⟩
        · cases j with
          | zero => simp only [List.getElem_cons_zero, Nat.add_zero, ← hn]; exact hb
          | succ j =>
            have := (hd hw').2 j (by simpa using hj) (by simpa using hb')
            simpa [hio] using this
        · simpa using hlast
    | wait wake senders =>
      rcases ih (n + 1) _ _ _ mv (by simp [hn]) hw with ⟨j, hj, mv'', hj', hu⟩ | ⟨bits, M', w', hl, hd, hlast⟩
      · refine .inl ⟨j + 1, by simp; omega, mv'', ?_, ?_⟩
        · simpa [hio] using hj'
        · rw [← hu]; congr 1; omega
      · refine .inr ⟨none :: bits, M', w', by simp [hl], fun hw' => absurd (hd hw').1 (by simp), ?_⟩
        simpa using hlast
    | _ =>
      refine .inl ⟨0, by simp, _, ?_, by simpa [hn] using hw⟩
      simp only [List.getElem_cons_zero, Nat.add_zero, ← hn]; exact hb

theorem under_output {mv : Move} {k : Nat} {r : Path} {q : Nat} {res : Flock.V Unit}
    (h : mv.under k = .output r q res) : ∃ r', r = k :: r' ∧ mv = .output r' q res := by
  cases mv <;> simp_all [Move.under]

theorem under_send {mv : Move} {k : Nat} {r : Path} {q : Nat} {rs : List Party} {b : ByteArray} {s : String}
    {pg : Option String} {kp : Bool} (h : mv.under k = .send r q rs b s pg kp) :
    ∃ r', r = k :: r' ∧ mv = .send r' q rs b s pg kp := by
  cases mv <;> simp_all [Move.under]

/-- Bits that all accept are each some accept. -/
theorem accepts_get {bits : Held} (h : bits.accepts = true) {j : Nat} (hj : j < bits.size) :
    ∃ b, bits[j] = some b ∧ b.bytes = ACCEPT := by
  have h1 : (bits[j].map (·.bytes) == some ACCEPT) = true := Array.all_iff_forall.mp h j hj ⟨Nat.zero_le _, hj⟩
  rcases hb : bits[j] with _ | b
  · rw [hb] at h1; cases h1
  · rw [hb] at h1
    have h2 : (b.bytes == ACCEPT) = true := by simpa using h1
    exact ⟨b, rfl, ByteArray.ext (beq_iff_eq.1 h2)⟩

/-- An entry with no time. -/
def untimed (e : Entry) : Entry := { e with time := 0 }

theorem untimed_map_time (X : Log) (τ : Entry → Nat) :
    (X.map fun e => { e with time := τ e }).map untimed = X.map untimed := by
  rw [Array.map_map]; rfl

theorem untimed_inside (X : Log) (k : Nat) : (X.inside k).map untimed = Log.inside (X.map untimed) k := by
  rw [Log.inside_eq, Log.inside_eq, Array.map_filterMap, Array.filterMap_map]
  congr 1
  funext e
  rcases e with ⟨r, q, s, rs, b, t⟩
  cases r with
  | nil => rfl
  | cons f r =>
    simp only [Log.Into, Function.comp, untimed]
    split <;> rfl

theorem untimed_of (X : Log) (p : Party) : (X.of p).map untimed = Log.of (X.map untimed) p := by
  simp only [Log.of, Array.filter_map]
  rfl

theorem untimed_message (X : Log) (p : Nat) : Log.message (X.map untimed) p = (X.message p).map untimed := by
  rw [Log.message_eq, Log.message_eq, Array.find?_map]
  rfl

theorem extract_split (L : Log) (i : Nat) : L = L.extract 0 i ++ L.extract i L.size := by
  rw [Array.extract_append_extract, Nat.zero_min]
  rcases Nat.le_total i L.size with h | h
  · rw [Nat.max_eq_right h, Array.extract_size]
  · rw [Nat.max_eq_left h]; exact (Array.extract_eq_self_of_le h).symm

/-- **What the verifier holds before an entry holds the messages of the log's runs at `a` and `b` at the same places**,
up to their times. -/
theorem message_before_inside {L : Log} {i : Nat} {τ : Entry → Nat} {a b p : Nat} {c : Entry}
    (h : (((heldBefore L i τ).inside a).inside b).message p = some c) :
    ∃ c', (((L.inside a).inside b).of .verifier).message p = some c' ∧ c'.bytes = c.bytes := by
  have hU := congrArg (Option.map untimed) h
  rw [← untimed_message, untimed_inside, untimed_inside, heldBefore, untimed_map_time, untimed_of,
    AllSim.of_inside, AllSim.of_inside, ← untimed_inside, ← untimed_inside, ← untimed_of] at hU
  have hF : (((L.inside a).inside b).of .verifier).map untimed =
      (((Log.inside (L.extract 0 i) a).inside b).of .verifier).map untimed ++
        (((Log.inside (L.extract i L.size) a).inside b).of .verifier).map untimed := by
    conv => lhs; rw [extract_split L i]
    rw [inside_append, inside_append, of_append, Array.map_append]
  have hm := congrArg (fun X : Log => X.message p) hF
  rw [message_append_of _ (by rw [hU]; rfl), hU, untimed_message] at hm
  cases hc : (((L.inside a).inside b).of .verifier).message p with
  | none => rw [hc] at hm; cases hm
  | some c' =>
    rw [hc] at hm
    have hu : untimed c' = untimed c := Option.some.inj hm
    have hb : (untimed c').bytes = (untimed c).bytes := congrArg Entry.bytes hu
    exact ⟨c', rfl, hb⟩

/-- `message_before_inside` of the run itself. -/
theorem message_before {L : Log} {i : Nat} {τ : Entry → Nat} {p : Nat} {c : Entry}
    (h : (heldBefore L i τ).message p = some c) :
    ∃ c', (L.of .verifier).message p = some c' ∧ c'.bytes = c.bytes := by
  rw [heldBefore, message_map] at h
  cases hc : (Log.of (L.extract 0 i) .verifier).message p with
  | none => rw [hc] at h; cases h
  | some c' =>
    rw [hc] at h
    cases h
    refine ⟨c', ?_, rfl⟩
    rw [extract_split L i, of_append, message_append_of _ (by rw [hc]; rfl), hc]

/-- An entry of what the verifier holds before an entry is, but for its time, one of the log's. -/
theorem mem_before {L : Log} {i : Nat} {τ : Entry → Nat} {e : Entry} (h : e ∈ heldBefore L i τ) :
    ∃ e' ∈ L, untimed e' = untimed e := by
  obtain ⟨e', he', rfl⟩ := Array.mem_map.mp h
  exact ⟨e', (extract_split L i) ▸ Array.mem_append_left _ (Array.mem_filter.mp he').1, rfl⟩

end Properties.Spec.Loop
