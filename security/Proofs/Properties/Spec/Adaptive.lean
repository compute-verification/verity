module

public import Proofs.Properties.Spec.Loop

/-!
# An adaptive spec's verdict

`adaptive_verdictAt`: an accepted run of `S.adaptive` read the first message, and the relay where there is one, before any
entry the loop records, so on every log the loop reaches the walk is the run of `S` on the statement read
(`adaptive_two_ok`, `adaptive_three_ok`), which tracks (`prefix_tracks`); the last check's reading of the relay as the
first message holds of the held entries (`runs_held`).
-/

@[expose] public section

open Core

namespace Properties.Spec.Loop

theorem step_on_sender {W : Type} {m : Message W} {p : Party} {d : Capabilities} {id : String} {parties : List Party}
    {g : p.Reads W} {M : Log} {h : Held} {r : Option ByteArray} {L' : Log} {h' : Held} {e : Entry}
    (hs : m.step p d id parties g M h = .on r L' h') (hM : M.message h.size = some e) : e.sender = m.sender := by
  unfold Message.step at hs
  simp only [hM] at hs
  by_cases he : e.sender = m.sender
  · exact he
  · simp [he] at hs

section Stated

variable (S : Spec) (id : String) (most : S.Params → Nat) (read : ByteArray → Flock.V S.Statement) (pp : S.Params)
  (d : Capabilities)

abbrev adaptiveParties : List Party := (S.parties ++ [Party.prover, .verifier]).eraseDups

/-- The prover's first message of `S.adaptive`. -/
abbrev said0 : Message (ByteArray × S.Input) :=
  { sender := .prover, receivers := [.verifier], size := most pp, exact := false,
    compute := fun view => pure view.given.1 }

/-- The verifier's relay of `S.adaptive`. -/
abbrev relay : Message (ByteArray × S.Input) :=
  { sender := .verifier, receivers := (adaptiveParties S).erase .verifier, size := most pp, exact := false,
    compute := fun view => pure (view.held.bytes 0) }

/-- The walk of the run of `S` on `x` at place `K` and the last round after it. -/
abbrev runAt (x : S.Statement) (K : Nat) (L : Log) (h : Held) : Move :=
  (S.run pp x (fun w : ByteArray × S.Input => w.2) (.last (checkAt K))).walk .verifier d id (adaptiveParties S) () L h
    none

variable {S id most read pp d}

theorem adaptive_move {L : Log} {mv : Move}
    (hs : (said0 S most pp).step .verifier d id (adaptiveParties S) () L #[] = .move mv) :
    build (S.adaptive id most read) pp .verifier () () L d = mv := by
  simp only [build, Spec.adaptive]
  rw [walk_round]
  simp only [Message.holds, List.contains, List.elem, beq_self_eq_true, Bool.or_true, Bool.not_true, ite_false,
    Bool.false_eq_true]
  rw [hs]

theorem adaptive_two {L L' : Log} {r : Option ByteArray} {h' : Held} (hlen : (adaptiveParties S).length ≤ 2)
    (hs : (said0 S most pp).step .verifier d id (adaptiveParties S) () L #[] = .on r L' h') :
    (∃ b x, r = some b ∧ read b = .ok x ∧ build (S.adaptive id most read) pp .verifier () () L d = runAt S id pp d x 1 L' h')
      ∨ ∃ why, build (S.adaptive id most read) pp .verifier () () L d = lastMove .verifier d id (fun _ => throw why) L' h' := by
  simp only [build, Spec.adaptive]
  rw [walk_round]
  simp only [Message.holds, List.contains, List.elem, beq_self_eq_true, Bool.or_true, Bool.not_true, ite_false,
    Bool.false_eq_true]
  rw [hs]
  simp only [hlen, ite_true]
  rcases r with _ | b
  · exact .inr ⟨_, walk_last _ _ _ _ _ _ _⟩
  · cases hr : read b with
    | error why => exact .inr ⟨_, by simp only [hr]; exact walk_last _ _ _ _ _ _ _⟩
    | ok x => exact .inl ⟨b, x, rfl, hr, by simp only [hr]⟩

theorem adaptive_three {L L' : Log} {r : Option ByteArray} {h' : Held} (hlen : ¬ (adaptiveParties S).length ≤ 2)
    (hs : (said0 S most pp).step .verifier d id (adaptiveParties S) () L #[] = .on r L' h') :
    match (relay S most pp).step .verifier d id (adaptiveParties S) () L' h' with
    | .move mv => build (S.adaptive id most read) pp .verifier () () L d = mv
    | .on r1 L'' h'' =>
      (∃ b x, r1 = some b ∧ read b = .ok x ∧
        build (S.adaptive id most read) pp .verifier () () L d = runAt S id pp d x 2 L'' h'') ∨
      ∃ why, build (S.adaptive id most read) pp .verifier () () L d = lastMove .verifier d id (fun _ => throw why) L'' h'' := by
  simp only [build, Spec.adaptive]
  rw [walk_round]
  simp only [Message.holds, List.contains, List.elem, beq_self_eq_true, Bool.or_true, Bool.not_true, ite_false,
    Bool.false_eq_true]
  rw [hs]
  simp only [hlen, ite_false]
  rw [walk_round]
  simp only [Message.holds, beq_self_eq_true, Bool.true_or, Bool.not_true, ite_false, Bool.false_eq_true]
  split
  · next mv hs1 => rw [hs1]
  · next r1 L'' h'' hs1 =>
    rw [hs1]
    rcases r1 with _ | b
    · exact .inr ⟨_, walk_last _ _ _ _ _ _ _⟩
    · cases hr : read b with
      | error why => exact .inr ⟨_, by simp only [hr]; exact walk_last _ _ _ _ _ _ _⟩
      | ok x => exact .inl ⟨b, x, rfl, hr, by simp only [hr]⟩

theorem adaptive_two_ok {L L' : Log} {b : ByteArray} {x : S.Statement} {h' : Held}
    (hlen : (adaptiveParties S).length ≤ 2)
    (hs : (said0 S most pp).step .verifier d id (adaptiveParties S) () L #[] = .on (some b) L' h')
    (hr : read b = .ok x) : build (S.adaptive id most read) pp .verifier () () L d = runAt S id pp d x 1 L' h' := by
  simp only [build, Spec.adaptive]
  rw [walk_round]
  simp only [Message.holds, List.contains, List.elem, beq_self_eq_true, Bool.or_true, Bool.not_true, ite_false,
    Bool.false_eq_true]
  rw [hs]
  simp only [hlen, ite_true, hr]

theorem adaptive_three_ok {L L' L'' : Log} {r : Option ByteArray} {b : ByteArray} {x : S.Statement} {h' h'' : Held}
    (hlen : ¬ (adaptiveParties S).length ≤ 2)
    (hs : (said0 S most pp).step .verifier d id (adaptiveParties S) () L #[] = .on r L' h')
    (hs1 : (relay S most pp).step .verifier d id (adaptiveParties S) () L' h' = .on (some b) L'' h'')
    (hr : read b = .ok x) : build (S.adaptive id most read) pp .verifier () () L d = runAt S id pp d x 2 L'' h'' := by
  simp only [build, Spec.adaptive]
  rw [walk_round]
  simp only [Message.holds, List.contains, List.elem, beq_self_eq_true, Bool.or_true, Bool.not_true, ite_false,
    Bool.false_eq_true]
  rw [hs]
  simp only [hlen, ite_false]
  rw [walk_round]
  simp only [Message.holds, beq_self_eq_true, Bool.true_or, Bool.not_true, ite_false, Bool.false_eq_true]
  rw [hs1]
  simp only [hr]

end Stated

end Properties.Spec.Loop

namespace Properties.Spec.Loop

theorem go_reach (T : Spec) (ppT : T.Params) (xT : T.Statement) (now : Nat) (kept : String → Option ByteArray)
    (Q : Log → Prop) (hQp : ∀ L e, Q L → Recorded now (build T ppT .verifier xT () L { now, kept }) e → Q (L.push e)) :
    ∀ f L, Q L → Spec.verdictAt.go T ppT xT now kept f L = .ok () →
      ∃ L', Q L' ∧ ∃ q, build T ppT .verifier xT () L' { now, kept } = .output [] q (.ok ())
  | 0, _, _, h => by simp [Spec.verdictAt.go, throw, throwThe, MonadExceptOf.throw] at h
  | f + 1, L, hL, h => by
    rcases go_ok T ppT xT now kept h with ⟨q, hq⟩ | ⟨e, he, hgo⟩
    · exact ⟨L, hL, q, hq⟩
    · exact go_reach T ppT xT now kept Q hQp f (L.push e) (hQp L e hL he) hgo

theorem bytes_push {h : Held} {b : Option Stamped} {i : Nat} (hi : i < h.size) : Held.bytes (h.push b) i = h.bytes i := by
  unfold Held.bytes
  rw [Array.getElem?_push_lt hi, Array.getElem?_eq_getElem hi]

theorem mem_withoutOwn {L : Log} {e : Entry} (h : e ∈ L.withoutOwn) : e ∈ L := (Array.mem_filter.mp h).1

theorem relay_receivers (S : Spec) (hlen : ¬ (adaptiveParties S).length ≤ 2) :
    (adaptiveParties S).erase .verifier ≠ [] := by
  intro hnil
  have hmem : Party.verifier ∈ adaptiveParties S := by simp [adaptiveParties, List.mem_eraseDups]
  have := congrArg List.length hnil
  rw [List.length_erase_of_mem hmem] at this
  simp at this
  omega

/-- **An adaptive spec's verdict accepts its spec on the statement said**: where the verifier's loop accepts
`S.adaptive id most read` at the clock's reading `now`, the record's first message, the prover's, reads to a statement
`x`, and the loop accepts `S` at `x` on the part of the record inside the run of `S`, its place after the first message
and the verifier's relay where it has one. -/
theorem adaptive_verdictAt (S : Spec) (id : String) (most : S.Params → Nat) (read : ByteArray → Flock.V S.Statement)
    (pp : S.Params) (now : Nat) (held : Log) (fuel : Nat) (kept : String → Option ByteArray)
    (h : (S.adaptive id most read).verdictAt pp () now held fuel kept = .ok ()) :
    ∃ e ∈ held, e.run = [] ∧ e.place = 0 ∧ e.sender = .prover ∧ ∃ x, read e.bytes = .ok x ∧
      S.verdictAt pp x now
        (held.inside (if (S.parties ++ [Party.prover, .verifier]).eraseDups.length ≤ 2 then 1 else 2)) fuel kept
        = .ok () := by
  have h' : Spec.verdictAt.go (S.adaptive id most read) pp () now kept fuel held.withoutOwn = .ok () := h
  have hp := go_productive _ _ _ _ _ h'
  have hfirst : ∀ {e : Entry}, held.withoutOwn.message 0 = some e →
      e ∈ held ∧ e.run = [] ∧ e.place = 0 := fun hm =>
    let ⟨hmem, hrun, hplace⟩ := Log.message_mem hm
    ⟨mem_withoutOwn hmem, hrun, hplace⟩
  cases hs : (said0 S most pp).step .verifier { now, kept } id (adaptiveParties S) () held.withoutOwn #[] with
  | move mv =>
    rw [adaptive_move hs] at hp
    exact absurd hp (not_productive_step hs (fun h => by cases h))
  | on r L1 h1 =>
    obtain ⟨e0, hm0, hL1, hh1, hr⟩ := step_on hs
    have hm0' : held.withoutOwn.message 0 = some e0 := hm0
    have hsender := step_on_sender hs hm0
    subst hL1 hh1
    simp only [Array.size_empty] at hs
    by_cases hlen : (adaptiveParties S).length ≤ 2
    · obtain ⟨b, x, rfl, hread, -⟩ : ∃ b x, r = some b ∧ read b = .ok x ∧ True := by
        rcases adaptive_two (read := read) hlen hs with ⟨b, x, hrb, hread, -⟩ | ⟨why, hb⟩
        · exact ⟨b, x, hrb, hread, trivial⟩
        · rw [hb] at hp
          exact absurd hp (not_productive_lastMove _ _ _ _ _ _)
      have hb : b = e0.bytes := by
        split at hr
        · exact Option.some.inj hr
        · cases hr
      subst hb
      let Q : Log → Prop := fun L => (said0 S most pp).step .verifier { now, kept } id (adaptiveParties S) () L #[] =
        .on (some e0.bytes) (L.without 0) (#[].push (some ⟨e0.bytes, e0.time⟩))
      have hQp : ∀ L e, Q L → Recorded now (build (S.adaptive id most read) pp .verifier () () L { now, kept }) e →
          Q (L.push e) := by
        intro L e hL _
        obtain ⟨e', hm', -⟩ := step_on hL
        have hm'0 : L.message 0 = some e' := hm'
        show (said0 S most pp).step _ _ _ _ _ _ _ = _
        rw [step_congr_some (m := said0 S most pp) (p := .verifier) (g := ()) hm'
          ((Log.message_push_of (L := L) (p := (#[] : Held).size) e (by simp [hm'0])).trans hm')]
        rw [hL]
        rfl
      have track := prefix_tracks (S.adaptive id most read) pp () S pp x 1 now kept Q (·.without 0)
        (#[].push (some ⟨e0.bytes, e0.time⟩)) (by simp) (fun L hL => adaptive_two_ok hlen hL hread)
        (fun L => Log.inside_without L 0 1)
      have hgo := simulate_accepts (S.adaptive id most read) pp () S pp x 1 now kept Q track hQp fuel held.withoutOwn
        hs no_own_withoutOwn h'
      rw [Log.withoutOwn_inside] at hgo
      obtain ⟨hmem, hrun, hplace⟩ := hfirst hm0'
      refine ⟨e0, hmem, hrun, hplace, hsender, x, hread, ?_⟩
      rw [ite_eq_left hlen]
      exact hgo
    · have h3 := adaptive_three (read := read) hlen hs
      cases hs1 : (relay S most pp).step .verifier { now, kept } id (adaptiveParties S) ()
          (held.withoutOwn.without 0) (#[].push (some ⟨e0.bytes, e0.time⟩)) with
      | move mv =>
        rw [hs1] at h3
        simp only at h3
        rw [h3] at hp
        exact absurd hp (not_productive_step hs1 (fun _ => relay_receivers S hlen))
      | on r1 L2 h2 =>
        rw [hs1] at h3
        simp only at h3
        obtain ⟨b, x, rfl, hread, -⟩ : ∃ b x, r1 = some b ∧ read b = .ok x ∧ True := by
          rcases h3 with ⟨b, x, hrb, hread, -⟩ | ⟨why, hb⟩
          · exact ⟨b, x, hrb, hread, trivial⟩
          · rw [hb] at hp
            exact absurd hp (not_productive_lastMove _ _ _ _ _ _)
        obtain ⟨e1, hm1, hL2, hh2, hr1⟩ := step_on hs1
        subst hL2 hh2
        have hb : b = e1.bytes := by
          split at hr1
          · exact Option.some.inj hr1
          · cases hr1
        subst hb
        let h1 : Held := #[].push (some ⟨e0.bytes, e0.time⟩)
        let h2 : Held := h1.push (some ⟨e1.bytes, e1.time⟩)
        let Q : Log → Prop := fun L =>
          (said0 S most pp).step .verifier { now, kept } id (adaptiveParties S) () L #[] = .on r (L.without 0) h1 ∧
          (relay S most pp).step .verifier { now, kept } id (adaptiveParties S) () (L.without 0) h1 =
            .on (some e1.bytes) ((L.without 0).without 1) h2
        have hQp : ∀ L e, Q L → Recorded now (build (S.adaptive id most read) pp .verifier () () L { now, kept }) e →
            Q (L.push e) := by
          intro L e ⟨hL0, hL1⟩ _
          obtain ⟨e', hm', -⟩ := step_on hL0
          obtain ⟨e'', hm'', -⟩ := step_on hL1
          have hm'0 : L.message 0 = some e' := hm'
          have hw : Log.without (L.push e) 0 = (L.without 0).push e := Log.without_push_of e (by simp [hm'0])
          refine ⟨?_, ?_⟩
          · show (said0 S most pp).step _ _ _ _ _ _ _ = _
            rw [step_congr_some (m := said0 S most pp) (p := .verifier) (g := ()) hm'
              ((Log.message_push_of (L := L) (p := (#[] : Held).size) e (by simp [hm'0])).trans hm')]
            rw [hL0]
            rfl
          · rw [hw]
            rw [step_congr_some (m := relay S most pp) (p := .verifier) (g := ()) hm''
              ((Log.message_push_of (L := L.without 0) (p := h1.size) e (by simp [hm''])).trans hm'')]
            rw [hL1]
            rfl
        have hQ0 : Q held.withoutOwn := ⟨hs, hs1⟩
        have hwalk : ∀ L, Q L → build (S.adaptive id most read) pp .verifier () () L { now, kept } =
            runAt S id pp { now, kept } x 2 ((L.without 0).without 1) h2 :=
          fun L hL => adaptive_three_ok hlen hL.1 hL.2 hread
        have track := prefix_tracks (S.adaptive id most read) pp () S pp x 2 now kept Q (fun L => (L.without 0).without 1)
          h2 (by simp [h2, h1]) hwalk
          (fun L => (Log.inside_without (L.without 0) 1 2).trans (Log.inside_without L 0 2))
        have hgo := simulate_accepts (S.adaptive id most read) pp () S pp x 2 now kept Q track hQp fuel held.withoutOwn
          hQ0 no_own_withoutOwn h'
        rw [Log.withoutOwn_inside] at hgo
        obtain ⟨L', hQ', q, hq⟩ := go_reach (S.adaptive id most read) pp () now kept Q hQp fuel held.withoutOwn hQ0 h'
        rw [hwalk L' hQ'] at hq
        have hrel : h2.bytes 1 = h2.bytes 0 :=
          runs_held { now, kept } id (adaptiveParties S) (checkAt 2) 2 (fun held => held.bytes 1 = held.bytes 0)
            (fun view hv => by
              simp only [checkAt] at hv
              by_cases hne : (view.held.bytes 1 != view.held.bytes 0) = true
              · simp [hne, throw, throwThe, MonadExceptOf.throw] at hv
              · simp only [bne, Bool.not_eq_true'] at hne
                exact bytes_eq_of_beq (by simpa using hne))
            (fun h b hle hpush => by
              rw [bytes_push (by omega), bytes_push (by omega)] at hpush
              exact hpush)
            [S] (pp, ()) (x, ()) (fun w : ByteArray × S.Input => (w.2, ())) _ h2 none q (by simp [h2, h1]) hq
        have he : e1.bytes = e0.bytes := by simpa [h2, h1, Held.bytes] using hrel
        obtain ⟨hmem, hrun, hplace⟩ := hfirst hm0'
        refine ⟨e0, hmem, hrun, hplace, hsender, x, he ▸ hread, ?_⟩
        rw [ite_eq_right hlen]
        exact hgo

end Properties.Spec.Loop
