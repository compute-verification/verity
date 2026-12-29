import Proofs.Constructions.Flock.Direct.Kept
import evidence.Constructions.Flock.Prover.OpenAccepts
import evidence.Constructions.Flock.Prover.OpenMasked

/-!
# The verifier's opening reads what the honest prover sent

`Paired y p s st v s' st'`: the prover went from `s` to `s'` only adding to what it sends, and wherever the proof `p`
carries what it sent, the verifier's opening step `y`, from a state `st` whose counters are `s`'s lists' lengths, mirrors
the prover's transcript and returns `v` at `st'`, whose counters are `s'`'s. Each step of the prover's opening is paired
with the verifier's: a lane round (`lane_paired`), an out-of-domain sample (`sampled_paired`), a level's queries
(`asked_paired`), each level (`level_paired`, `last_paired`), the opening from level 0's front (`openFrom_paired`) and level
0's start (`begin_paired`, which also gives level 0's first sample; masked Flock's blinded last lane round,
`blind_paired`).

`opening_mirror`: for any start of level 0, the verifier's opening (`Verifier.opening`), run on the prover's rounds, reaches
the state its final check reads (`openingTo`), and accepts wherever that check accepts there; the state keeps level 0's
first sample (`first_kept`, by `Kept`). `plain_opening_mirror` and
`masked_opening_mirror` are its instances on the prover's `opening` and `maskedOpening`.
-/

set_option autoImplicit false

namespace FlockArgument.Direct

open Flock Transcript
open Verity.Local (steps)
open Verity.Flock.Argument
open Verity.Flock.Argument.Prover (Sent OM Front Standing)

section Kept

/-- What the prover keeps that the proof carries: its lists, the levels' caps, and the levels' openings. -/
abbrev Kept := Sent × Array (Array ByteArray) × Array LevelProof

/-- `k` keeps a prefix of each of `k'`'s lists. -/
def Grows (k k' : Kept) : Prop :=
  k.1.messages.toList <+: k'.1.messages.toList ∧ k.1.oods.toList <+: k'.1.oods.toList ∧
    k.1.queryNonces.toList <+: k'.1.queryNonces.toList ∧
    k.1.consistencyNonces.toList <+: k'.1.consistencyNonces.toList ∧
    k.1.claimNonces.toList <+: k'.1.claimNonces.toList ∧ k.2.1.toList <+: k'.2.1.toList ∧
    k.2.2.toList <+: k'.2.2.toList

/-- The proof `p` carries each list `k` keeps. -/
def Ahead (p : LigeritoProof) (k : Kept) : Prop :=
  k.1.messages.toList <+: p.messages.toList ∧ k.1.oods.toList <+: p.oodValues.toList ∧
    k.1.queryNonces.toList <+: p.queryNonces.toList ∧
    k.1.consistencyNonces.toList <+: p.consistencyNonces.toList ∧
    k.1.claimNonces.toList <+: p.claimNonces.toList ∧ k.2.1.toList <+: p.recursiveCaps.toList ∧
    k.2.2.toList <+: p.initialProof :: p.recursiveProofs.toList

/-- The verifier's counters are the lengths of the lists sent. -/
def Counted (st : LState) (s : Sent) : Prop :=
  st.msg = s.messages.size ∧ st.ood = s.oods.size ∧ st.qn = s.queryNonces.size ∧
    st.cn = s.consistencyNonces.size ∧ st.cbn = s.claimNonces.size

theorem Grows.refl (k : Kept) : Grows k k :=
  ⟨List.prefix_refl _, List.prefix_refl _, List.prefix_refl _, List.prefix_refl _, List.prefix_refl _,
    List.prefix_refl _, List.prefix_refl _⟩

theorem Grows.trans {k k' k'' : Kept} (h : Grows k k') (h' : Grows k' k'') : Grows k k'' :=
  ⟨h.1.trans h'.1, h.2.1.trans h'.2.1, h.2.2.1.trans h'.2.2.1, h.2.2.2.1.trans h'.2.2.2.1,
    h.2.2.2.2.1.trans h'.2.2.2.2.1, h.2.2.2.2.2.1.trans h'.2.2.2.2.2.1, h.2.2.2.2.2.2.trans h'.2.2.2.2.2.2⟩

theorem Ahead.back {p : LigeritoProof} {k k' : Kept} (h : Ahead p k') (g : Grows k k') : Ahead p k :=
  ⟨g.1.trans h.1, g.2.1.trans h.2.1, g.2.2.1.trans h.2.2.1, g.2.2.2.1.trans h.2.2.2.1,
    g.2.2.2.2.1.trans h.2.2.2.2.1, g.2.2.2.2.2.1.trans h.2.2.2.2.2.1, g.2.2.2.2.2.2.trans h.2.2.2.2.2.2⟩

/-- **A step of the verifier's opening, paired with the prover's.** -/
def Paired {α : Type} (y : LM α) (p : LigeritoProof) (k : Kept) (st : LState) (v : α) (k' : Kept) (st' : LState) :
    Prop :=
  Grows k k' ∧ (Ahead p k' → Counted st k.1 → Counted st' k'.1 ∧
    Mirrors (y.run st) k.1.transcript (v, st') k'.1.transcript)

variable {α β : Type} {p : LigeritoProof}

theorem Paired.pure (v : α) (k : Kept) (st : LState) : Paired (Pure.pure v) p k st v k st :=
  ⟨Grows.refl k, fun _ hc => ⟨hc, Mirrors.pure _ _⟩⟩

theorem Paired.bind {y : LM α} {g : α → LM β} {k k₁ k₂ : Kept} {st st₁ st₂ : LState} {a : α} {b : β}
    (h₁ : Paired y p k st a k₁ st₁) (h₂ : Paired (g a) p k₁ st₁ b k₂ st₂) : Paired (y >>= g) p k st b k₂ st₂ := by
  refine ⟨h₁.1.trans h₂.1, fun ha hc => ?_⟩
  obtain ⟨hc₁, m₁⟩ := h₁.2 (ha.back h₂.1) hc
  obtain ⟨hc₂, m₂⟩ := h₂.2 ha hc₁
  refine ⟨hc₂, ?_⟩
  rw [StateT.run_bind]
  exact m₁.bind m₂

theorem Paired.map {y : LM α} {f : α → β} {k k' : Kept} {st st' : LState} {a : α} (h : Paired y p k st a k' st') :
    Paired (f <$> y) p k st (f a) k' st' := by
  rw [map_eq_pure_bind]
  exact h.bind (Paired.pure _ _ _)

/-- A verifier step on its own state, which keeps its counters. -/
theorem Paired.modify (f : LState → LState) (k : Kept) (st : LState) (hf : ∀ s : Sent, Counted st s → Counted (f st) s) :
    Paired (modify f : LM Unit) p k st () k (f st) :=
  ⟨Grows.refl k, fun _ hc => ⟨hf _ hc, fun hs => ⟨List.prefix_refl _, hs, fun _ _ => rfl⟩⟩⟩

/-- A step of the verifier on its transcript alone. -/
theorem Paired.lift {y : TM α} {k : Kept} {st : LState} {v : α} {t : Transcript} (h : Mirrors y k.1.transcript v t) :
    Paired (Flock.lift y) p k st v ({ k.1 with transcript := t }, k.2) st :=
  ⟨⟨List.prefix_refl _, List.prefix_refl _, List.prefix_refl _, List.prefix_refl _, List.prefix_refl _,
    List.prefix_refl _, List.prefix_refl _⟩, fun _ hc => ⟨hc, by
      intro hs
      obtain ⟨p₁, s₁, r₁⟩ := h hs
      exact ⟨p₁, s₁, fun R hR => by
        show (do let a ← y (view R k.1.transcript); Pure.pure ((a.1, st), a.2)) = _
        rw [r₁ R hR]
        rfl⟩⟩⟩

/-- A step, then a rest that reaches some state. -/
theorem Paired.then {y : LM α} {g : α → LM β} {k k₁ k₂ : Kept} {st st₁ : LState} {a : α} {b : β}
    (h₁ : Paired y p k st a k₁ st₁) (h₂ : ∃ st₂, Paired (g a) p k₁ st₁ b k₂ st₂) :
    ∃ st₂, Paired (y >>= g) p k st b k₂ st₂ :=
  let ⟨st₂, h⟩ := h₂
  ⟨st₂, h₁.bind h⟩

/-- `Paired.then`, carrying a fact about the state the rest reaches. -/
theorem Paired.thenQ {y : LM α} {g : α → LM β} {k k₁ k₂ : Kept} {st st₁ : LState} {a : α} {b : β} {Q : LState → Prop}
    (h₁ : Paired y p k st a k₁ st₁) (h₂ : ∃ st₂, Paired (g a) p k₁ st₁ b k₂ st₂ ∧ Q st₂) :
    ∃ st₂, Paired (y >>= g) p k st b k₂ st₂ ∧ Q st₂ :=
  let ⟨st₂, h, q⟩ := h₂
  ⟨st₂, h₁.bind h, q⟩

end Kept

section Acts

open Verity.Flock.Argument.Prover (act put draw sendMessage sendValue sendCap queryNonce consistencyNonce claimNonce)

variable {C : Type} (ch : Prover.Channel C) {α β : Type}

/-- A peeled bind of the opening's prover. -/
theorem go_bind_ok' {x : OM C α} {f : α → OM C β} {s : Sent × C} {out : (β × Sent) × C}
    (h : Prover.go (x >>= f) s = .ok out) : ∃ r, Prover.go x s = .ok r ∧ Prover.go (f r.1.1) (Prover.after_ r) = .ok out := by
  rw [Prover.go_bind] at h
  cases e : Prover.go x s with
  | error _ => rw [e] at h; cases h
  | ok r => rw [e] at h; exact ⟨r, rfl, h⟩

theorem go_pure_ok' {a a' : α} {s : Sent × C} {s' : Sent} {c : C} (h : Prover.go (pure a : OM C α) s = .ok ((a', s'), c)) :
    a' = a ∧ s' = s.1 ∧ c = s.2 := by
  cases h
  exact ⟨rfl, rfl, rfl⟩

theorem go_act (x : Prover.PM C α) (s : Sent) (c : C) :
    Prover.go (act x) (s, c) = Prover.go x (s.transcript, c) >>= fun r => pure ((r.1.1, { s with transcript := r.1.2 }), r.2) := by
  simp only [Prover.go, act, StateT.run, bind, StateT.bind, pure, StateT.pure, Except.pure]

theorem go_act_ok {x : Prover.PM C α} {s s' : Sent} {c c' : C} {v : α} (h : Prover.go (act x) (s, c) = .ok ((v, s'), c')) :
    ∃ t, s' = { s with transcript := t } ∧ Prover.go x (s.transcript, c) = .ok ((v, t), c') := by
  rw [go_act] at h
  cases e : Prover.go x (s.transcript, c) with
  | error _ => rw [e] at h; cases h
  | ok r => rw [e] at h; cases h; exact ⟨_, rfl, rfl⟩

/-- **A send on the transcript alone**: an absorb the prover makes is the verifier's own. -/
theorem put_mirror {x : TM Unit} (f : ByteArray → ByteArray) (hx : ∀ u : Transcript, x u = .ok ((), { u with pending := f u.pending }))
    {s s' : Sent} {c c' : C} {v : Unit} (h : Prover.go (put x : OM C Unit) (s, c) = .ok ((v, s'), c')) :
    ∃ t, s' = { s with transcript := t } ∧ Mirrors x s.transcript () t ∧ c' = c := by
  obtain ⟨t, rfl, h₁⟩ := go_act_ok h
  have e : Prover.go (liftTM x : Prover.PM C Unit) (s.transcript, c) =
      .ok (((), { s.transcript with pending := f s.transcript.pending }), c) := by
    show (x s.transcript >>= fun a => pure (a, c)) = _
    rw [hx]
    rfl
  rw [e] at h₁
  cases h₁
  exact ⟨_, rfl, fun hs => ⟨List.prefix_refl _, hs, fun R _ => hx _⟩, rfl⟩

/-- **A draw**: the round the prover records is the one the verifier's squeeze reads. -/
theorem draw_mirror (kind : UInt8) (n : Nat) {s s' : Sent} {c c' : C} {v : Array F128}
    (h : Prover.go (draw ch kind n) (s, c) = .ok ((v, s'), c')) :
    ∃ t, s' = { s with transcript := t } ∧ Mirrors (Transcript.squeeze kind n) s.transcript v t ∧ v.size = n := by
  obtain ⟨t, rfl, h₁⟩ := go_act_ok h
  exact ⟨t, rfl, mirror_squeeze ch kind n h₁, squeeze_size ch kind n h₁⟩

end Acts

section Steps

open Verity.Flock.Argument.Prover (act put draw sendMessage sendValue sendCap queryNonce consistencyNonce claimNonce)

variable {C : Type} (ch : Prover.Channel C) {α β : Type} {p : LigeritoProof}

/-- A verifier step whose run, where the proof carries what was sent, is a transcript action paired with the prover's. -/
theorem Paired.ofRun {y : LM α} {z : TM α} {k k' : Kept} {st st' : LState} {v : α} (hg : Grows k k')
    (hc : Counted st k.1 → Counted st' k'.1) (hz : Mirrors z k.1.transcript v k'.1.transcript)
    (hrun : Ahead p k' → Counted st k.1 → y.run st = (fun a => (a, st')) <$> z) : Paired y p k st v k' st' :=
  ⟨hg, fun ha hcn => ⟨hc hcn, by rw [hrun ha hcn]; exact hz.map⟩⟩

theorem push_prefix_get {γ : Type} {a : Array γ} {x : γ} {l : List γ} (h : (a.push x).toList <+: l) : l[a.size]? = some x := by
  obtain ⟨t, rfl⟩ := h
  simp

theorem prefix_push {γ : Type} (a : Array γ) (x : γ) : a.toList <+: (a.push x).toList := by
  simp [List.prefix_append]

/-- **A message**, sent and read. -/
theorem message_paired {m : F256 × F256} {s s' : Sent} {c c' : C} {v : Unit} (K : Array (Array ByteArray) × Array LevelProof)
    (st : LState) (h : Prover.go (sendMessage m : OM C Unit) (s, c) = .ok ((v, s'), c')) :
    Paired (nextMsg p) p (s, K) st m (s', K) { st with msg := st.msg + 1 } ∧
      s'.messages = s.messages.push m ∧ s'.oods = s.oods ∧ s'.queryNonces = s.queryNonces ∧
      s'.consistencyNonces = s.consistencyNonces ∧ s'.claimNonces = s.claimNonces ∧ c' = c := by
  unfold sendMessage at h
  obtain ⟨r₁, h₁, h⟩ := go_bind_ok' h
  have e₁ : r₁ = (((), { s with messages := s.messages.push m }), c) := by cases h₁; rfl
  subst e₁
  obtain ⟨⟨⟨v₂, s₂⟩, c₂⟩, h₂, h⟩ := go_bind_ok' h
  obtain ⟨t₁, rfl, m₁, rfl⟩ := put_mirror (fun q => (#[m.1.c0, m.1.c1] : Array F128).foldl F128.pushBytes (q ++ header 3 2 2))
    (fun _ => rfl) h₂
  obtain ⟨t₂, rfl, m₂, rfl⟩ := put_mirror (fun q => (#[m.2.c0, m.2.c1] : Array F128).foldl F128.pushBytes (q ++ header 3 2 2))
    (fun _ => rfl) h
  have hs' : ({ { { s with messages := s.messages.push m } with transcript := t₁ } with transcript := t₂ } : Sent) =
      { s with messages := s.messages.push m, transcript := t₂ } := rfl
  refine ⟨Paired.ofRun (z := absorbK m.1 >>= fun _ => absorbK m.2 >>= fun _ => Pure.pure m) ?_ ?_ ?_ ?_,
    by rw [hs'], by rw [hs'], by rw [hs'], by rw [hs'], by rw [hs'], rfl⟩
  · rw [hs']
    exact ⟨prefix_push _ _, List.prefix_refl _, List.prefix_refl _, List.prefix_refl _, List.prefix_refl _,
      List.prefix_refl _, List.prefix_refl _⟩
  · intro hc
    rw [hs']
    exact ⟨by simp [hc.1], hc.2.1, hc.2.2.1, hc.2.2.2.1, hc.2.2.2.2⟩
  · exact m₁.bind (m₂.bind (Mirrors.pure _ _))
  · intro ha hc
    have hget : p.messages[st.msg]? = some m := by
      rw [hc.1, ← Array.getElem?_toList]
      exact push_prefix_get (by rw [hs'] at ha; exact ha.1)
    simp only [nextMsg, StateT.run_bind, StateT.run_get, hget, Flock.lift, StateT.run_set, StateT.run_lift,
      StateT.run_pure, bind_assoc, pure_bind, map_eq_pure_bind]

theorem draw_paired (kind : UInt8) (n : Nat) {s s' : Sent} {c c' : C} {v : Array F128} (K : Array (Array ByteArray) × Array LevelProof)
    (st : LState) (h : Prover.go (draw ch kind n) (s, c) = .ok ((v, s'), c')) :
    Paired (Flock.lift (Transcript.squeeze kind n)) p (s, K) st v (s', K) st ∧ v.size = n := by
  obtain ⟨t, rfl, m, hn⟩ := draw_mirror ch kind n h
  exact ⟨Paired.lift m, hn⟩

/-- A lane round's coin. -/
theorem drawK_paired {s s' : Sent} {c c' : C} {v : Array F128} (K : Array (Array ByteArray) × Array LevelProof)
    (st : LState) (h : Prover.go (draw ch 2 2) (s, c) = .ok ((v, s'), c')) :
    Paired (Flock.lift sampleK) p (s, K) st (Prover.coinOf v) (s', K) st := by
  obtain ⟨t, rfl, m, -⟩ := draw_mirror ch 2 2 h
  exact Paired.lift (m.bind (Mirrors.pure _ _))

/-- A claim's coin. -/
theorem drawOne_paired {s s' : Sent} {c c' : C} {v : Array F128} (K : Array (Array ByteArray) × Array LevelProof)
    (st : LState) (h : Prover.go (draw ch 1 1) (s, c) = .ok ((v, s'), c')) :
    Paired (Flock.lift sample) p (s, K) st (v.getD 0 0) (s', K) st := by
  obtain ⟨t, rfl, m, -⟩ := draw_mirror ch 1 1 h
  exact Paired.lift (m.bind (Mirrors.pure _ _))

/-- **An out-of-domain value**, read where it was sent. -/
theorem ood_paired (y : F128) (s : Sent) (K : Array (Array ByteArray) × Array LevelProof) (st : LState) :
    Paired (nextOod p) p (s, K) st y ({ s with oods := s.oods.push y }, K) { st with ood := st.ood + 1 } := by
  refine ⟨⟨List.prefix_refl _, prefix_push _ _, List.prefix_refl _, List.prefix_refl _, List.prefix_refl _,
    List.prefix_refl _, List.prefix_refl _⟩, fun ha hc => ⟨⟨hc.1, by simp [hc.2.1], hc.2.2⟩, ?_⟩⟩
  have hget : p.oodValues[st.ood]? = some y := by
    rw [hc.2.1, ← Array.getElem?_toList]
    exact push_prefix_get ha.2.1
  have e : (nextOod p).run st = Pure.pure (y, { st with ood := st.ood + 1 }) := by
    simp only [nextOod, StateT.run_bind, StateT.run_get, hget, StateT.run_set, StateT.run_pure, pure_bind]
  rw [e]
  exact Mirrors.pure _ _

theorem value_mirror {y : F128} {s s' : Sent} {c c' : C} {v : Unit}
    (h : Prover.go (sendValue y : OM C Unit) (s, c) = .ok ((v, s'), c')) :
    ∃ t, s' = { s with oods := s.oods.push y, transcript := t } ∧ Mirrors (absorbF y) s.transcript () t ∧ c' = c := by
  unfold sendValue at h
  obtain ⟨r₁, h₁, h⟩ := go_bind_ok' h
  have e₁ : r₁ = (((), { s with oods := s.oods.push y }), c) := by cases h₁; rfl
  subst e₁
  obtain ⟨t, rfl, m, rfl⟩ := put_mirror (fun q => F128.pushBytes (q ++ header 3 1 1) y) (fun _ => rfl) h
  exact ⟨t, rfl, m, rfl⟩

/-- **A claim's nonce**, read where it was sent. -/
theorem claim_paired {s s' : Sent} {c c' : C} {v : Unit} (K : Array (Array ByteArray) × Array LevelProof) (st : LState)
    (h : Prover.go (claimNonce : OM C Unit) (s, c) = .ok ((v, s'), c')) :
    ∃ t, s' = { s with claimNonces := s.claimNonces.push 0, transcript := t } ∧
      Paired (claimPow p) p (s, K) st () (s', K) { st with cbn := st.cbn + 1 } ∧ c' = c := by
  unfold claimNonce at h
  obtain ⟨r₁, h₁, h⟩ := go_bind_ok' h
  have e₁ : r₁ = (((), { s with claimNonces := s.claimNonces.push 0 }), c) := by cases h₁; rfl
  subst e₁
  obtain ⟨t, rfl, m, rfl⟩ := put_mirror (fun q => q ++ header 5 0 (le64 0).size ++ padded (le64 0)) (fun _ => rfl) h
  refine ⟨t, rfl, Paired.ofRun (z := pow 0) ⟨List.prefix_refl _, List.prefix_refl _, List.prefix_refl _,
    List.prefix_refl _, prefix_push _ _, List.prefix_refl _, List.prefix_refl _⟩
    (fun hc => ⟨hc.1, hc.2.1, hc.2.2.1, hc.2.2.2.1, by simp [hc.2.2.2.2]⟩) m (fun ha hc => ?_), rfl⟩
  have hget : p.claimNonces[st.cbn]? = some 0 := by
    rw [hc.2.2.2.2, ← Array.getElem?_toList]
    exact push_prefix_get ha.2.2.2.2.1
  simp only [claimPow, nonceFrom, StateT.run_bind, StateT.run_get, hget, StateT.run_set, Flock.lift, StateT.run_lift,
    StateT.run_pure, pure_bind, map_eq_pure_bind]

end Steps

section Lanes

open Verity.Flock.Argument.Prover (draw foldLane lane lanes coinOf)
open Verity.Flock.Argument.Verifier (laneRound Lanes fourLanes)

variable {C : Type} (ch : Prover.Channel C) {p : LigeritoProof}

theorem counted_s {st : LState} {s : Sent} (x : F256) (h : Counted st s) : Counted { st with s := x } s := h
theorem counted_q {st : LState} {s : Sent} (x : Poly) (h : Counted st s) : Counted { st with q := x } s := h

/-- **A lane round**, of any level but a hiding level's last: its coin and its message. -/
theorem lane_paired (hide : Option Zk.Level0) (b : Bool) (hb : hide = none ∨ b = false)
    (cover : F256 × F256 → F256 × F256) (last : Bool) (f f' : Front) (now : Lanes)
    {s s₁ s' : Sent} {c c₁ c' : C} {v : Array F128} (K : Array (Array ByteArray) × Array LevelProof) (st : LState)
    (h₁ : Prover.go (draw ch 2 2) (s, c) = .ok ((v, s₁), c₁))
    (h₂ : Prover.go (foldLane cover last v f) (s₁, c₁) = .ok ((f', s'), c')) :
    ∃ st', Paired (laneRound hide p b now) p (s, K) st (now.1.push (coinOf v), now.2) (s', K) st' := by
  unfold foldLane at h₂
  obtain ⟨⟨⟨u, s₂⟩, c₂⟩, h₃, h₄⟩ := go_bind_ok' h₂
  obtain ⟨rfl, rfl, rfl⟩ := go_pure_ok' h₄
  obtain ⟨hm, -⟩ := message_paired (p := p) K { st with s := st.q.eval (coinOf v) } h₃
  have hlr : laneRound hide p b now = (do
      let r ← Flock.lift sampleK
      modify fun st => { st with s := st.q.eval r }
      let m ← nextMsg p
      modify fun st => { st with q := Poly.ofMsg m st.s }
      Pure.pure (now.1.push r, now.2)) := by
    rcases hb with rfl | rfl
    · cases b <;> rfl
    · cases hide <;> rfl
  apply Exists.intro
  rw [hlr]
  let m := cover (Prover.roundPoly (Prover.foldWord last v f.word) (Prover.foldWeight last v f.weight))
  exact (drawK_paired ch K st h₁).bind ((Paired.modify (fun st => { st with s := st.q.eval (coinOf v) }) _ _
    fun _ h => counted_s _ h).bind (hm.bind ((Paired.modify (fun st => { st with q := Poly.ofMsg m st.s }) _ _
      fun _ h => counted_q _ h).bind (Paired.pure _ _ _))))

/-- **A run of lane rounds.** -/
theorem lanes_paired (hide : Option Zk.Level0) (b : Nat → Bool) (hb : ∀ j, hide = none ∨ b j = false)
    (last : Nat → Bool) (K : Array (Array ByteArray) × Array LevelProof) (now : Lanes) :
    ∀ (n : Nat) (f f' : Front) (s s' : Sent) (c c' : C) (st : LState),
      Prover.go (lanes ch n last f) (s, c) = .ok ((f', s'), c') →
      ∃ v st', Paired (steps (fun j => laneRound hide p (b j)) n now) p (s, K) st v (s', K) st'
  | 0, f, f', s, s', c, c', st, h => by
    obtain ⟨-, rfl, -⟩ := go_pure_ok' h
    exact ⟨_, _, Paired.pure _ _ _⟩
  | n + 1, f, f', s, s', c, c', st, h => by
    unfold lanes at h
    rw [steps_succ] at h
    obtain ⟨⟨⟨f₁, s₁⟩, c₁⟩, h₁, h⟩ := go_bind_ok' h
    obtain ⟨v₁, st₁, hp₁⟩ := lanes_paired hide b hb last K now n f f₁ s s₁ c c₁ st h₁
    unfold lane at h
    obtain ⟨⟨⟨w, s₂⟩, c₂⟩, h₂, h⟩ := go_bind_ok' h
    obtain ⟨st', hp⟩ := lane_paired ch hide (b n) (hb n) (fun m => m) (last n) f₁ f' v₁ K st₁ h₂ h
    exact ⟨_, st', by rw [steps_succ]; exact hp₁.bind hp⟩

end Lanes

section Samples

open Verity.Flock.Argument.Prover (draw join sampled sendValue mleF embedF)

variable {C : Type} (ch : Prover.Channel C) {p : LigeritoProof}

/-- **A claim addScaled behind its message**: the message, the claim's nonce and its coin, then what the verifier keeps. -/
theorem join_paired (F : F256 × F256 → F128 → LState → LState)
    (hF : ∀ m b st (s : Sent), Counted st s → Counted (F m b st) s) (g : Array F128) (more : Array F256)
    (f f' : Front) {s s' : Sent} {c c' : C} (K : Array (Array ByteArray) × Array LevelProof) (st : LState)
    (h : Prover.go (join ch g more f) (s, c) = .ok ((f', s'), c')) :
    ∃ st', Paired (do let m ← nextMsg p; claimPow p; let b ← Flock.lift sample; modify (F m b)) p (s, K) st () (s', K) st' := by
  unfold join at h
  obtain ⟨⟨⟨u₁, s₁⟩, c₁⟩, h₁, h⟩ := go_bind_ok' h
  obtain ⟨hm, -⟩ := message_paired (p := p) K st h₁
  obtain ⟨⟨⟨u₂, s₂⟩, c₂⟩, h₂, h⟩ := go_bind_ok' h
  obtain ⟨t₂, rfl, hc, rfl⟩ := claim_paired (p := p) K { st with msg := st.msg + 1 } h₂
  obtain ⟨⟨⟨b, s₃⟩, c₃⟩, h₃, h⟩ := go_bind_ok' h
  obtain ⟨-, rfl, -⟩ := go_pure_ok' h
  exact ⟨_, hm.bind (hc.bind ((drawOne_paired ch K _ h₃).bind (Paired.modify _ _ _ (hF _ _ _))))⟩

/-- **An out-of-domain sample with its message**, of a level above 0. -/
theorem sampled_paired (g : Array F128) (dim split : Nat) (f f' : Front) {s s' : Sent} {c c' : C}
    (K : Array (Array ByteArray) × Array LevelProof) (st : LState)
    (h : Prover.go (sampled ch g dim f) (s, c) = .ok ((f', s'), c')) :
    ∃ st', Paired (oodIntro p dim split) p (s, K) st () (s', K) st' := by
  unfold sampled at h
  obtain ⟨⟨⟨z, s₁⟩, c₁⟩, h₁, h⟩ := go_bind_ok' h
  obtain ⟨hz, -⟩ := draw_paired (p := p) ch 2 dim K st h₁
  obtain ⟨⟨⟨u, s₂⟩, c₂⟩, h₂, h⟩ := go_bind_ok' h
  obtain ⟨t₂, rfl, hy, rfl⟩ := value_mirror h₂
  obtain ⟨st', hj⟩ := join_paired ch (p := p) (fun m b st => { st with
      q := st.q.addScaled (Poly.ofMsg m (F256.ofF (mleF g z))) b, s := st.s + (F256.ofF (mleF g z)).smul b,
      oods := st.oods.push ⟨z, b, some split⟩ }) (fun _ _ _ _ h => h) g _ f f' K { st with ood := st.ood + 1 } h
  exact ⟨st', hz.bind ((ood_paired (mleF g z) s₁ K st).bind ((Paired.lift hy).bind hj))⟩

end Samples

section Queries

open Verity.Flock.Argument.Prover (draw asked queryNonce consistencyNonce openings consW put Commit)
open Verity.Flock.Argument.Verifier (queries drawQueries drawCoins demand enforced queryCount)

variable {C : Type} (ch : Prover.Channel C) {p : LigeritoProof}

/-- A check the verifier makes that holds wherever the proof carries what was sent. -/
theorem Paired.demand {x : V Unit} {k : Kept} {st : LState} (hx : Ahead p k → x = .ok ()) :
    Paired (demand x) p k st () k st :=
  ⟨Grows.refl k, fun ha hc => ⟨hc, by rw [hx ha]; exact Mirrors.pure _ _⟩⟩

theorem nonce_put {s s' : Sent} {c c' : C} {v : Unit} {f : Sent → Sent} (hf : ∀ s : Sent, (f s).transcript = s.transcript)
    (h : Prover.go (do modify f; put (pow 0) : OM C Unit) (s, c) = .ok ((v, s'), c')) :
    ∃ t, s' = { f s with transcript := t } ∧ Mirrors (pow 0) s.transcript () t ∧ c' = c := by
  obtain ⟨r₁, h₁, h⟩ := go_bind_ok' h
  have e₁ : r₁ = (((), f s), c) := by cases h₁; rfl
  subst e₁
  obtain ⟨t, rfl, m, rfl⟩ := put_mirror (fun q => q ++ header 5 0 (le64 0).size ++ padded (le64 0)) (fun _ => rfl) h
  exact ⟨t, rfl, by rw [← hf s]; exact m, rfl⟩

/-- **A level's queries**: their nonces and coins, then the check of the openings the prover answers with, wherever they
are the ones the verifier reads (`hop`) and open against its cap at any coins (`hM`). -/
theorem asked_paired (ms : MerkleScheme) (lv : Level) (cm : Commit) {s s' : Sent} {c c' : C}
    {o : LevelProof × Array F128} (K : Array (Array ByteArray) × Array LevelProof) (K' : Array (Array ByteArray) × Array LevelProof)
    (hK : K.1.toList <+: K'.1.toList ∧ K.2.toList <+: K'.2.toList) (st : LState) (cap : Array ByteArray) (opened : LevelProof)
    (lanes : Nat) (width : Array F128 → Nat) (fold : Array F256)
    (h : Prover.go (asked ch ms lv cm) (s, c) = .ok ((o, s'), c'))
    (hop : Ahead p (s', K') → opened = o.1)
    (hM : Ahead p (s', K') → ∀ coins, merkleCheck ms cap lv.cap lv.d (positions lv coins)
      (openings ms cm (lv.d - lv.cap) (queryCount lv) (positions lv coins)).rows
      (openings ms cm (lv.d - lv.cap) (queryCount lv) (positions lv coins)).siblings
      (openings ms cm (lv.d - lv.cap) (queryCount lv) (positions lv coins)).salts lanes = .ok ()) :
    ∃ v st', Paired (queries ms p lv cap opened lanes width fold) p (s, K) st v (s', K') st' := by
  unfold asked at h
  obtain ⟨⟨⟨u₁, s₁⟩, c₁⟩, h₁, k₁⟩ := go_bind_ok' h
  clear h
  obtain ⟨t₁, rfl, m₁, rfl⟩ := nonce_put (f := fun s => { s with queryNonces := s.queryNonces.push 0 }) (fun _ => rfl) h₁
  obtain ⟨⟨⟨coins, s₂⟩, c₂⟩, h₂, k₂⟩ := go_bind_ok' k₁
  obtain ⟨t₂, rfl, m₂, -⟩ := draw_mirror ch 2 lv.q h₂
  obtain ⟨⟨⟨u₃, s₃⟩, c₃⟩, h₃, k₃⟩ := go_bind_ok' k₂
  obtain ⟨t₃, rfl, m₃, rfl⟩ := nonce_put (f := fun s => { s with consistencyNonces := s.consistencyNonces.push 0 })
    (fun _ => rfl) h₃
  obtain ⟨⟨⟨alpha, s₄⟩, c₄⟩, h₄, k₄⟩ := go_bind_ok' k₃
  obtain ⟨t₄, rfl, m₄, -⟩ := draw_mirror ch 2 (Nat.log2 (lv.q - 1) + 1) h₄
  obtain ⟨rfl, rfl, rfl⟩ := go_pure_ok' k₄
  let s₅ : Sent := { s with queryNonces := s.queryNonces.push 0, consistencyNonces := s.consistencyNonces.push 0 }
  let k' : Kept := ({ s₅ with transcript := t₄ }, K')
  have hg : Grows (s, K) k' := ⟨List.prefix_refl _, List.prefix_refl _, prefix_push _ _, prefix_push _ _,
    List.prefix_refl _, hK.1, hK.2⟩
  have hd : Paired (drawCoins p lv) p (s, K) st (coins, alpha) k' { st with qn := st.qn + 1, cn := st.cn + 1 } := by
    refine Paired.ofRun (z := pow 0 >>= fun _ => squeeze 2 lv.q >>= fun a => pow 0 >>= fun _ =>
      squeeze 2 (Nat.log2 (lv.q - 1) + 1) >>= fun b => Pure.pure (a, b)) hg (fun hc => ⟨hc.1, hc.2.1, by simp [k', s₅, hc.2.2.1], by simp [k', s₅, hc.2.2.2.1], hc.2.2.2.2⟩)
      (m₁.bind (m₂.bind (m₃.bind (m₄.bind (Mirrors.pure _ _))))) fun ha hc => ?_
    have hq : p.queryNonces[st.qn]? = some 0 := by
      rw [hc.2.2.1, ← Array.getElem?_toList]
      exact push_prefix_get (List.IsPrefix.trans (by simp [k', s₅, List.prefix_append]) ha.2.2.1)
    have hn : p.consistencyNonces[st.cn]? = some 0 := by
      rw [hc.2.2.2.1, ← Array.getElem?_toList]
      exact push_prefix_get ha.2.2.2.1
    simp only [drawCoins, nonceFrom, StateT.run_bind, StateT.run_get, hq, hn, StateT.run_set, Flock.lift,
      StateT.run_lift, StateT.run_pure, pure_bind, bind_assoc, map_eq_pure_bind, sampleVec]
  apply Exists.intro
  apply Exists.intro
  unfold queries drawQueries
  rw [bind_assoc]
  exact hd.bind ((Paired.pure _ _ _).bind ((Paired.demand fun ha => by rw [hop ha]; exact hM ha coins).bind
    (Paired.pure _ _ _)))

end Queries

section Rise

open Verity.Flock.Argument.Prover (draw asked join sampled sendCap put rise tableOf commitTo liftU embedF Commit)
open Verity.Flock.Argument.Verifier (queries nextLevel batch Queries lvl remaining)

variable {C : Type} (ch : Prover.Channel C) {p : LigeritoProof}

theorem steps_of_eq {m : Type → Type} [Monad m] [LawfulMonad m] {σ : Type} (step : Nat → σ → m σ) {k n : Nat}
    (h : k = n + 1) (a : σ) : steps step k a = steps step n a >>= step n := by
  subst h
  exact steps_succ step n a

theorem steps_two {m : Type → Type} [Monad m] [LawfulMonad m] {σ : Type} (step : Nat → σ → m σ) (a : σ) :
    steps step 2 a = step 0 a >>= step 1 := by
  simp only [steps, show List.range' 0 2 = [0, 1] from rfl, List.foldlM_cons, List.foldlM_nil, bind_pure]

/-- **The next level's cap**, sent and absorbed where the proof carries it (`hcap`). -/
theorem cap_paired {cap cap' : Array ByteArray} {s s' : Sent} {c c' : C} {v : Unit}
    (K K' : Array (Array ByteArray) × Array LevelProof) (hK : K.1.toList <+: K'.1.toList ∧ K.2.toList <+: K'.2.toList)
    (st : LState) (h : Prover.go (sendCap cap : OM C Unit) (s, c) = .ok ((v, s'), c'))
    (hcap : Ahead p (s', K') → cap' = cap) :
    Paired (Flock.lift (absorbBytes (cap'.foldl (· ++ ·) ByteArray.empty))) p (s, K) st () (s', K') st ∧
      s' = { s with transcript := s'.transcript } ∧ c' = c := by
  obtain ⟨t, rfl, m, rfl⟩ := put_mirror (fun q => q ++ header 5 0 (cap.foldl (· ++ ·) ByteArray.empty).size ++
    padded (cap.foldl (· ++ ·) ByteArray.empty)) (fun _ => rfl) h
  refine ⟨Paired.ofRun ⟨List.prefix_refl _, List.prefix_refl _, List.prefix_refl _, List.prefix_refl _,
    List.prefix_refl _, hK.1, hK.2⟩ id m fun ha _ => ?_, rfl, rfl⟩
  rw [hcap ha]
  rfl

/-- **A level's rise**: the next level's cap and its two out-of-domain samples, then this level's queries and their
addScaled sum, where the proof carries the cap (`hcap`) and the openings (`hop`) the verifier reads, and they open at any
coins (`hM`). -/
theorem rise_paired (ms : MerkleScheme) (sch : _root_.Flock.Schedule) (salts : Array (Array ByteArray)) (a : Nat) (sd sd' : Standing)
    {s s' : Sent} {c c' : C} (st : LState) (cap' capQ : Array ByteArray) (split : Nat) (opened : LevelProof)
    (lanes : Nat) (width : Array F128 → Nat) (fold : Array F256) (E : Queries × F256 → F256) (cols level : Nat)
    (h : Prover.go (rise ch ms sch salts a sd) (s, c) = .ok ((sd', s'), c'))
    (hcap : sd'.caps.toList <+: p.recursiveCaps.toList → cap' = sd'.held.cap)
    (hop : sd'.proofs.toList <+: p.initialProof :: p.recursiveProofs.toList → opened = sd'.proofs.back!)
    (hM : sd.caps.toList <+: p.recursiveCaps.toList → ∀ coins, merkleCheck ms capQ (lvl sch a).cap (lvl sch a).d (positions (lvl sch a) coins)
      (Prover.openings ms sd.held ((lvl sch a).d - (lvl sch a).cap) (Verifier.queryCount (lvl sch a))
        (positions (lvl sch a) coins)).rows
      (Prover.openings ms sd.held ((lvl sch a).d - (lvl sch a).cap) (Verifier.queryCount (lvl sch a))
        (positions (lvl sch a) coins)).siblings
      (Prover.openings ms sd.held ((lvl sch a).d - (lvl sch a).cap) (Verifier.queryCount (lvl sch a))
        (positions (lvl sch a) coins)).salts lanes = .ok ()) :
    (∃ st', Paired (do
        nextLevel p cap' (remaining sch a) split
        let r ← queries ms p (lvl sch a) capQ opened lanes width fold
        batch p (E r) cols level r.1) p (s, (sd.caps, sd.proofs)) st () (s', (sd'.caps, sd'.proofs)) st') ∧
      sd'.held = commitTo ms (lvl sch (a + 1)) salts[a + 1]! (tableOf sd.front.word) ∧
      sd'.caps = sd.caps.push sd'.held.cap ∧ ∃ o, sd'.proofs = sd.proofs.push o := by
  unfold rise at h
  obtain ⟨⟨⟨u₁, s₁⟩, c₁⟩, h₁, k₁⟩ := go_bind_ok' h
  clear h
  obtain ⟨⟨⟨f₂, s₂⟩, c₂⟩, h₂, k₂⟩ := go_bind_ok' k₁
  obtain ⟨⟨⟨q, s₃⟩, c₃⟩, h₃, k₃⟩ := go_bind_ok' k₂
  obtain ⟨⟨⟨f₄, s₄⟩, c₄⟩, h₄, k₄⟩ := go_bind_ok' k₃
  obtain ⟨rfl, rfl, rfl⟩ := go_pure_ok' k₄
  refine ⟨?_, rfl, rfl, _, rfl⟩
  let Kf : Array (Array ByteArray) × Array LevelProof :=
    (sd.caps.push (commitTo ms (lvl sch (a + 1)) salts[a + 1]! (tableOf sd.front.word)).cap, sd.proofs.push q.1)
  have hKf : sd.caps.toList <+: Kf.1.toList ∧ sd.proofs.toList <+: Kf.2.toList := ⟨prefix_push _ _, prefix_push _ _⟩
  have hKr : Kf.1.toList <+: Kf.1.toList ∧ Kf.2.toList <+: Kf.2.toList := ⟨List.prefix_refl _, List.prefix_refl _⟩
  obtain ⟨hc₁, -, rfl⟩ := cap_paired (p := p) (cap' := cap') (sd.caps, sd.proofs) Kf hKf st h₁
    (fun ha => hcap ha.2.2.2.2.2.1)
  rw [steps_two] at h₂
  obtain ⟨⟨⟨f₅, s₅⟩, c₅⟩, h₅, k₅⟩ := go_bind_ok' h₂
  obtain ⟨st₅, hs₅⟩ := sampled_paired ch (p := p) _ (remaining sch a) split _ _ Kf st h₅
  obtain ⟨st₆, hs₆⟩ := sampled_paired ch (p := p) _ (remaining sch a) split _ _ Kf st₅ k₅
  obtain ⟨v, st₃, hq⟩ := asked_paired ch (p := p) ms (lvl sch a) sd.held Kf Kf hKr st₆ capQ opened lanes width fold h₃
    (fun ha => by rw [hop ha.2.2.2.2.2.2]; simp [Kf]) (fun ha => hM ((prefix_push _ _).trans ha.2.2.2.2.2.1))
  obtain ⟨st₄, hj⟩ := join_paired ch (p := p)
    (fun m b st => { st with
      q := st.q.addScaled (Poly.ofMsg m (E v)) b, s := st.s + (E v).smul b,
      conss := st.conss.push ⟨cols, v.1.1, v.1.2, b, level⟩ }) (fun _ _ _ _ h => h) _ _ _ _ Kf st₃ h₄
  refine ⟨st₄, ?_⟩
  unfold nextLevel
  simp only [bind_assoc]
  exact hc₁.bind (hs₅.bind (hs₆.bind (hq.bind hj)))

/-- What a rise leaves: the next level's commitment, its cap and this level's opening added. -/
theorem rise_shape (ms : MerkleScheme) (sch : _root_.Flock.Schedule) (salts : Array (Array ByteArray)) (a : Nat)
    (sd sd' : Standing) {s s' : Sent} {c c' : C} (h : Prover.go (rise ch ms sch salts a sd) (s, c) = .ok ((sd', s'), c')) :
    sd'.held = commitTo ms (lvl sch (a + 1)) salts[a + 1]! (tableOf sd.front.word) ∧
      sd'.caps = sd.caps.push sd'.held.cap ∧ ∃ o, sd'.proofs = sd.proofs.push o := by
  unfold rise at h
  obtain ⟨⟨⟨u₁, s₁⟩, c₁⟩, h₁, k₁⟩ := go_bind_ok' h
  clear h
  obtain ⟨⟨⟨f₂, s₂⟩, c₂⟩, h₂, k₂⟩ := go_bind_ok' k₁
  obtain ⟨⟨⟨q, s₃⟩, c₃⟩, h₃, k₃⟩ := go_bind_ok' k₂
  obtain ⟨⟨⟨f₄, s₄⟩, c₄⟩, h₄, k₄⟩ := go_bind_ok' k₃
  obtain ⟨rfl, rfl, rfl⟩ := go_pure_ok' k₄
  exact ⟨rfl, rfl, _, rfl⟩

end Rise

section Level

open Verity.Flock.Argument.Prover (lanes level rise tableOf commitTo Commit)
open Verity.Flock.Argument.Verifier (levelRound fourLanes lvl remaining queryCount)

variable {C : Type} (ch : Prover.Channel C) {p : LigeritoProof}

theorem prefix_bang {γ : Type} [Inhabited γ] {a : Array γ} {l : List γ} (h : a.toList <+: l) {i : Nat} (hi : i < a.size) :
    l[i]?.getD default = a[i]! := by
  obtain ⟨t, rfl⟩ := h
  rw [List.getElem?_append_left (by simpa using hi)]
  simp [getElem!_def, hi]

theorem array_bang {γ : Type} [Inhabited γ] (a : Array γ) (i : Nat) : a[i]! = a.toList[i]?.getD default := by
  rw [getElem!_def, Array.getElem?_toList]
  cases a[i]? <;> rfl

/-- What every level's commitment meets: its openings open against its cap at any coins. -/
def Opens (ms : MerkleScheme) (sch : _root_.Flock.Schedule) (salts : Array (Array ByteArray)) : Prop :=
  ∀ b, 1 ≤ b → ∀ g coins, let cm := commitTo ms (lvl sch b) salts[b]! g
    let o := Prover.openings ms cm ((lvl sch b).d - (lvl sch b).cap) (queryCount (lvl sch b)) (positions (lvl sch b) coins)
    merkleCheck ms cm.cap (lvl sch b).cap (lvl sch b).d (positions (lvl sch b) coins) o.rows o.siblings o.salts
      (2 ^ (lvl sch b).lanes) = .ok ()

/-- Every level's commitment opens, from the scheme's sizes, the schedule's levels and the salts' widths
(`Prover.asked_opens`). -/
theorem opens_of (ms : MerkleScheme) (sch : _root_.Flock.Schedule) (salts : Array (Array ByteArray))
    (sized : Prover.Sized ms) (fits : ∀ b, (lvl sch b).cap ≤ (lvl sch b).d)
    (strata : ∀ b, ∀ c ∈ (lvl sch b).strata, c ≤ (lvl sch b).d)
    (salted : ∀ b, ∀ q < 2 ^ (lvl sch b).d, salts[b]![q]!.size = ms.saltBytes) : Opens ms sch salts :=
  fun b _ g coins => Prover.asked_opens sized (lvl sch b) (fits b) (strata b) g salts[b]! (salted b) coins

/-- What the prover's levels hold after level `i`: one cap and one opening a level, the last cap the commitment's. -/
def Held (ms : MerkleScheme) (sch : _root_.Flock.Schedule) (salts : Array (Array ByteArray)) (i : Nat) (sd : Standing) :
    Prop :=
  sd.caps.size = i + 1 ∧ sd.caps.back! = sd.held.cap ∧ sd.proofs.size = i + 1 ∧
    ∃ g, sd.held = commitTo ms (lvl sch (i + 1)) salts[i + 1]! g

theorem back_push {γ : Type} [Inhabited γ] (a : Array γ) (x : γ) : (a.push x).back! = x := by
  simp [Array.back!, getElem!_def]

/-- **A level below the last**: its four lane rounds, then its rise. -/
theorem level_paired (ms : MerkleScheme) (sch : _root_.Flock.Schedule) (salts : Array (Array ByteArray)) (i : Nat)
    (sd sd' : Standing) {s s' : Sent} {c c' : C} (st : LState) (levels : Array (Array F256))
    (h : Prover.go (level ch ms sch salts i sd) (s, c) = .ok ((sd', s'), c'))
    (hi : i + 1 < sch.levels.size - 1) (hr : ¬ remaining sch i < 4) (hr' : ¬ remaining sch i - 4 + 1 < 4)
    (hopens : Opens ms sch salts) (hheld : Held ms sch salts i sd) :
    (∃ v st', Paired (levelRound ms sch p i levels) p (s, (sd.caps, sd.proofs)) st v (s', (sd'.caps, sd'.proofs)) st') ∧
      Held ms sch salts (i + 1) sd' := by
  unfold level at h
  obtain ⟨⟨⟨f₁, s₁⟩, c₁⟩, h₁, k₁⟩ := go_bind_ok' h
  clear h
  obtain ⟨v₁, st₁, hl⟩ := lanes_paired ch (p := p) none (fun _ => false) (fun _ => Or.inl rfl) _ (sd.caps, sd.proofs)
    (#[], (0, 0)) 4 _ _ _ _ _ _ st h₁
  obtain ⟨hc, hcm, hcs, hcp⟩ := hheld
  obtain ⟨hheld', hcaps', o, hproofs'⟩ := rise_shape ch ms sch salts (i + 1) _ _ k₁
  obtain ⟨hrise, -⟩ := rise_paired ch (p := p) ms sch salts (i + 1) { sd with front := f₁ } sd'
    st₁ p.recursiveCaps[i + 1]! p.recursiveCaps[i]! (i + 1) p.recursiveProofs[i]! (2 ^ (lvl sch (i + 1)).lanes) Array.size
    v₁.1 (fun r => r.2) (remaining sch i - 4) (i + 1) k₁
    (fun hp => by
      rw [array_bang, prefix_bang hp (by rw [hcaps']; simp [hc]), hcaps']
      simp [getElem!_def, Array.getElem?_push, hc]
      simp [← hc])
    (fun hp => by
      have := prefix_bang hp (i := i + 1) (by rw [hproofs']; simp [hcs])
      simp only [List.getElem?_cons_succ] at this
      rw [array_bang, this, hproofs', back_push, getElem!_def]
      simp [hcs]
      simp [← hcs])
    (fun hp coins => by
      obtain ⟨g, hg⟩ := hcp
      have e : p.recursiveCaps[i]! = sd.held.cap := by
        rw [array_bang, prefix_bang hp (by simp [hc]), ← hcm, Array.back!, getElem!_def, getElem!_def]
        simp [hc]
      simp only [e]
      rw [hg]
      exact hopens (i + 1) (by omega) g coins)
  obtain ⟨st₂, hrise⟩ := hrise
  refine ⟨?_, ⟨by rw [hcaps']; simp [hc], by rw [hcaps', back_push], by rw [hproofs']; simp [hcs], _, hheld'⟩⟩
  apply Exists.intro
  apply Exists.intro
  unfold levelRound
  simp only [hr, hr', hi, if_false, if_true, bind_assoc]
  have hD : Paired (Verifier.demand (pure ()) >>= fun _ => (Pure.pure (levels.push v₁.1) : LM (Array (Array F256)))) p
      (s', sd'.caps, sd'.proofs) st₂ (levels.push v₁.1) (s', sd'.caps, sd'.proofs) st₂ :=
    (Paired.demand fun _ => rfl).bind (Paired.pure _ _ _)
  have H := Paired.bind (g := fun _ => Verifier.demand (pure ()) >>= fun _ =>
    (Pure.pure (levels.push v₁.1) : LM (Array (Array F256)))) hrise hD
  simp only [bind_assoc] at H
  exact (Paired.demand fun _ => rfl).bind (hl.bind H)

end Level

section Word

open Verity.Flock.Argument.Verifier (finalWord)

theorem forM_absorbF (l : List F128) (u : Transcript) :
    (l.foldlM (fun _ => absorbF) ⟨⟩ : TM PUnit) u = .ok (⟨⟩, { u with pending := l.foldl (fun q w => F128.pushBytes (q ++ header 3 1 1) w) u.pending }) := by
  induction l generalizing u with
  | nil => rfl
  | cons w l ih =>
    rw [List.foldlM_cons]
    show (do let r ← absorbF w u; (l.foldlM (fun _ => absorbF) ⟨⟩ : TM PUnit) r.2) = _
    rw [show absorbF w u = .ok ((), { u with pending := F128.pushBytes (u.pending ++ header 3 1 1) w }) from rfl]
    exact ih _

theorem forIn_absorbF (l : List F128) (st : LState) :
    (forIn l PUnit.unit (fun w _ => do Flock.lift (absorbF w); Pure.pure (ForInStep.yield PUnit.unit)) : LM PUnit).run st =
      (fun a => (a, st)) <$> (l.foldlM (fun _ => absorbF) ⟨⟩ : TM PUnit) := by
  induction l with
  | nil => rfl
  | cons w l ih =>
    rw [List.forIn_cons]
    rw [List.foldlM_cons]
    simp only [Flock.lift] at ih
    simp only [StateT.run_bind, Flock.lift, StateT.run_lift, StateT.run_pure, bind_assoc, pure_bind, ih, map_eq_pure_bind]

end Word

section Last

open Verity.Flock.Argument.Prover (lanes lastLevel asked splitK put draw claimNonce Commit)
open Verity.Flock.Argument.Verifier (levelRound fourLanes lvl remaining finalWord finalOpenings batchLast)

variable {C : Type} (ch : Prover.Channel C) {p : LigeritoProof}

theorem asked_shape (ms : MerkleScheme) (lv : Level) (cm : Commit) {s s' : Sent} {c c' : C}
    {o : LevelProof × Array F128} (h : Prover.go (asked ch ms lv cm) (s, c) = .ok ((o, s'), c')) :
    s'.messages = s.messages ∧ s'.oods = s.oods ∧ s'.claimNonces = s.claimNonces := by
  unfold Prover.asked at h
  obtain ⟨⟨⟨u₁, s₁⟩, c₁⟩, h₁, k₁⟩ := go_bind_ok' h
  clear h
  obtain ⟨t₁, rfl, -, rfl⟩ := nonce_put (f := fun s => { s with queryNonces := s.queryNonces.push 0 }) (fun _ => rfl) h₁
  obtain ⟨⟨⟨coins, s₂⟩, c₂⟩, h₂, k₂⟩ := go_bind_ok' k₁
  obtain ⟨t₂, rfl, -, -⟩ := draw_mirror ch 2 lv.q h₂
  obtain ⟨⟨⟨u₃, s₃⟩, c₃⟩, h₃, k₃⟩ := go_bind_ok' k₂
  obtain ⟨t₃, rfl, -, rfl⟩ := nonce_put (f := fun s => { s with consistencyNonces := s.consistencyNonces.push 0 })
    (fun _ => rfl) h₃
  obtain ⟨⟨⟨alpha, s₄⟩, c₄⟩, h₄, k₄⟩ := go_bind_ok' k₃
  obtain ⟨t₄, rfl, -, -⟩ := draw_mirror ch 2 (Nat.log2 (lv.q - 1) + 1) h₄
  obtain ⟨rfl, rfl, rfl⟩ := go_pure_ok' k₄
  exact ⟨rfl, rfl, rfl⟩

theorem forM_pending (yr : Array F128) (u : Transcript) :
    (yr.forM absorbF : TM PUnit) u =
      .ok (⟨⟩, { u with pending := yr.toList.foldl (fun q w => F128.pushBytes (q ++ header 3 1 1) w) u.pending }) := by
  show (yr.foldlM (fun _ => absorbF) ⟨⟩ 0 yr.size : TM PUnit) u = _
  rw [← Array.foldlM_toList]
  exact forM_absorbF _ _

/-- **The last level**: its four lane rounds, the folded word, its queries and their batch, wherever the proof's final
part is what the prover returns (`hfin`) and its messages are the ones sent (`hmsg`). -/
theorem last_paired (ms : MerkleScheme) (sch : _root_.Flock.Schedule) (salts : Array (Array ByteArray)) (sd : Standing)
    (fin : FinalProof) {s s' : Sent} {c c' : C} (st : LState) (levels : Array (Array F256))
    (h : Prover.go (lastLevel ch ms (lvl sch (sch.levels.size - 1)) sd) (s, c) = .ok ((fin, s'), c'))
    (hL : 2 ≤ sch.levels.size) (hr : ¬ remaining sch (sch.levels.size - 2) < 4)
    (hopens : Opens ms sch salts) (hheld : Held ms sch salts (sch.levels.size - 2) sd)
    (hfin : p.finalProof = fin) (hmsg : p.messages.size = s'.messages.size)
    (hyr : p.finalProof.yr.size = 2 ^ (remaining sch (sch.levels.size - 2) - 4 + 1)) :
    ∃ v st', Paired (levelRound ms sch p (sch.levels.size - 2) levels) p (s, (sd.caps, sd.proofs)) st v
      (s', (sd.caps, sd.proofs)) st' := by
  unfold lastLevel at h
  obtain ⟨⟨⟨f₁, s₁⟩, c₁⟩, h₁, k₁⟩ := go_bind_ok' h
  clear h
  obtain ⟨v₁, st₁, hl⟩ := lanes_paired ch (p := p) none (fun _ => false) (fun _ => Or.inl rfl) _ (sd.caps, sd.proofs)
    (#[], (0, 0)) 4 _ _ _ _ _ _ st h₁
  obtain ⟨⟨⟨u₂, s₂⟩, c₂⟩, h₂, k₂⟩ := go_bind_ok' k₁
  obtain ⟨t₂, rfl, m₂, rfl⟩ := put_mirror
    (fun q => (splitK f₁.word).toList.foldl (fun q w => F128.pushBytes (q ++ header 3 1 1) w) q)
    (forM_pending (splitK f₁.word)) h₂
  obtain ⟨⟨⟨q, s₃⟩, c₃⟩, h₃, k₃⟩ := go_bind_ok' k₂
  have hsh := asked_shape ch ms _ _ h₃
  obtain ⟨⟨⟨u₄, s₄⟩, c₄⟩, h₄, k₄⟩ := go_bind_ok' k₃
  obtain ⟨⟨⟨b, s₅⟩, c₅⟩, h₅, k₅⟩ := go_bind_ok' k₄
  obtain ⟨t₅, rfl, m₅, -⟩ := draw_mirror ch 1 1 h₅
  obtain ⟨hf₅, hs₅, hc₅⟩ := go_pure_ok' k₅
  obtain ⟨hc, hcm, hcs, g, hg⟩ := hheld
  have hidx : sch.levels.size - 2 + 1 = sch.levels.size - 1 := by omega
  have e : ∀ hp : sd.caps.toList <+: p.recursiveCaps.toList, p.recursiveCaps[sch.levels.size - 2]! = sd.held.cap :=
    fun hp => by
      rw [array_bang, prefix_bang hp (by simp [hc]), ← hcm, Array.back!, getElem!_def, getElem!_def]
      simp [hc]
  obtain ⟨vq, stq, hq⟩ := asked_paired ch (p := p) ms (lvl sch (sch.levels.size - 1)) sd.held (sd.caps, sd.proofs)
    (sd.caps, sd.proofs) ⟨List.prefix_refl _, List.prefix_refl _⟩ st₁ p.recursiveCaps[sch.levels.size - 2]!
    (finalOpenings p) (2 ^ (lvl sch (sch.levels.size - 1)).lanes) Array.size v₁.1 h₃
    (fun _ => by unfold finalOpenings; rw [hfin, hf₅])
    (fun ha coins => by rw [e ha.2.2.2.2.2.1, hg, ← hidx]; exact hopens _ (by omega) g coins)
  obtain ⟨t₄, hs₄, hcl, hc₄⟩ := claim_paired (p := p) (sd.caps, sd.proofs) stq h₄
  have hms : s'.messages = s₁.messages := by
    rw [hs₅]
    show s₄.messages = _
    rw [hs₄]
    exact hsh.1
  have hm₂ : Mirrors ((splitK f₁.word).toList.foldlM (fun _ => absorbF) ⟨⟩ : TM PUnit) s₁.transcript () t₂ := by
    rw [Array.foldlM_toList]
    exact m₂
  have hw : Paired (finalWord p (remaining sch (sch.levels.size - 2) - 4)) p (s₁, (sd.caps, sd.proofs)) st₁ ()
      ({ s₁ with transcript := t₂ }, (sd.caps, sd.proofs)) st₁ := by
    refine Paired.ofRun (Grows.refl _) id hm₂ fun _ hc => ?_
    have h1 : (st₁.msg != p.messages.size) = false := by
      rw [hmsg, hms, hc.1]
      simp
    have hy : p.finalProof.yr = splitK f₁.word := by rw [hfin, hf₅]
    have h2 : ((splitK f₁.word).size != 2 ^ (remaining sch (sch.levels.size - 2) - 4 + 1)) = false := by
      rw [← hy, hyr]
      simp
    simp only [finalWord, StateT.run_bind, StateT.run_get, pure_bind, h1, h2, Bool.false_eq_true, ite_false, hy]
    rw [← Array.forIn_toList, forIn_absorbF]
    simp only [StateT.run_pure, map_eq_pure_bind, bind_assoc, pure_bind]
  have hb := drawOne_paired (p := p) ch (sd.caps, sd.proofs) { stq with cbn := stq.cbn + 1 } h₅
  subst hs₅
  have hnot : ¬ (sch.levels.size - 2 + 1 < sch.levels.size - 1) := by omega
  have hbl : ∃ st', Paired (Verifier.batchLast p vq.2 (remaining sch (sch.levels.size - 2) - 4) (sch.levels.size - 1)
      vq.1 >>= fun _ => (Pure.pure (levels.push v₁.1) : LM (Array (Array F256)))) p (s₃, sd.caps, sd.proofs) stq
      (levels.push v₁.1) ({ s₄ with transcript := t₅ }, sd.caps, sd.proofs) st' := by
    unfold batchLast
    simp only [bind_assoc]
    exact ⟨_, hcl.bind (hb.bind ((Paired.modify _ _ _ fun _ h => h).bind (Paired.pure _ _ _)))⟩
  obtain ⟨stb, hbl⟩ := hbl
  refine ⟨levels.push v₁.1, stb, ?_⟩
  unfold levelRound
  simp only [hr, hnot, ite_false]
  have hD : Paired (Verifier.demand (pure ())) p (s, sd.caps, sd.proofs) st () (s, sd.caps, sd.proofs) st :=
    Paired.demand fun _ => rfl
  refine Paired.bind hD ?_
  refine Paired.bind hl ?_
  refine Paired.bind hw ?_
  refine Paired.bind hq ?_
  exact hbl

end Last

section From

open Verity.Flock.Argument.Prover (level lastLevel openFrom proofOf rise Commit)
open Verity.Flock.Argument.Verifier (levelRound lvl remaining queries nextLevel batch withHidden extraLanes foldedLanes
  Lanes)

variable {C : Type} (ch : Prover.Channel C) {p : LigeritoProof}

/-- **The levels below the last.** -/
theorem levels_paired (ms : MerkleScheme) (sch : _root_.Flock.Schedule) (salts : Array (Array ByteArray))
    (hr : ∀ i < sch.levels.size - 1, ¬ remaining sch i < 4)
    (hr' : ∀ i, i + 1 < sch.levels.size - 1 → ¬ remaining sch i - 4 + 1 < 4) (hopens : Opens ms sch salts)
    (levels : Array (Array F256)) :
    ∀ (n : Nat), n ≤ sch.levels.size - 2 → ∀ (sd sd' : Standing) (s s' : Sent) (c c' : C) (st : LState),
      Held ms sch salts 0 sd → Prover.go (steps (level ch ms sch salts) n sd) (s, c) = .ok ((sd', s'), c') →
      (∃ v st', Paired (steps (levelRound ms sch p) n levels) p (s, (sd.caps, sd.proofs)) st v (s', (sd'.caps, sd'.proofs))
        st') ∧ Held ms sch salts n sd'
  | 0, _, sd, sd', s, s', c, c', st, hh, h => by
    obtain ⟨rfl, rfl, -⟩ := go_pure_ok' h
    exact ⟨⟨_, _, Paired.pure _ _ _⟩, hh⟩
  | n + 1, hn, sd, sd', s, s', c, c', st, hh, h => by
    rw [steps_succ] at h
    obtain ⟨⟨⟨sd₁, s₁⟩, c₁⟩, h₁, k₁⟩ := go_bind_ok' h
    obtain ⟨⟨v₁, st₁, hp₁⟩, hh₁⟩ := levels_paired ms sch salts hr hr' hopens levels n (by omega) sd sd₁ s s₁ c c₁ st hh h₁
    obtain ⟨⟨v₂, st₂, hp₂⟩, hh₂⟩ := level_paired ch (p := p) ms sch salts n sd₁ sd' st₁ v₁ k₁ (by omega)
      (hr n (by omega)) (hr' n (by omega)) hopens hh₁
    exact ⟨⟨v₂, st₂, by rw [steps_succ]; exact hp₁.bind hp₂⟩, hh₂⟩

theorem head_extract {γ : Type} [Inhabited γ] (a : Array γ) (h : 0 < a.size) :
    a.toList = a[0]! :: (a.extract 1 a.size).toList := by
  rcases a with ⟨_ | ⟨x, l⟩⟩
  · simp at h
  · simp [getElem!_def]

/-- **The opening from level 0's front**: level 0's rise, the levels below the last and the last, for any start whose
lane rounds left the coins `lanes`; the proof the prover returns carries what it sent (`Ahead`). -/
theorem openFrom_paired (hide : Option Zk.Level0) (ms : MerkleScheme) (sch : _root_.Flock.Schedule)
    (salts : Array (Array ByteArray)) (cm : Commit) (f : Front) {s s' : Sent} {c c' : C} {P : LigeritoProof}
    (st : LState) (lanes : Lanes) (h : Prover.go (openFrom ch ms sch salts cm f) (s, c) = .ok ((P, s'), c'))
    (hL : 2 ≤ sch.levels.size) (hr : ∀ i < sch.levels.size - 1, ¬ remaining sch i < 4)
    (hr' : ∀ i, i + 1 < sch.levels.size - 1 → ¬ remaining sch i - 4 + 1 < 4) (hopens : Opens ms sch salts)
    (hM0 : ∀ coins, merkleCheck ms cm.cap (lvl sch 0).cap (lvl sch 0).d (positions (lvl sch 0) coins)
      (Prover.openings ms cm ((lvl sch 0).d - (lvl sch 0).cap) (Verifier.queryCount (lvl sch 0))
        (positions (lvl sch 0) coins)).rows
      (Prover.openings ms cm ((lvl sch 0).d - (lvl sch 0).cap) (Verifier.queryCount (lvl sch 0))
        (positions (lvl sch 0) coins)).siblings
      (Prover.openings ms cm ((lvl sch 0).d - (lvl sch 0).cap) (Verifier.queryCount (lvl sch 0))
        (positions (lvl sch 0) coins)).salts (2 ^ (lvl sch 0).lanes + extraLanes hide) = .ok ())
    (hyr : P.finalProof.yr.size = 2 ^ (remaining sch (sch.levels.size - 2) - 4 + 1)) :
    P.initialCap = cm.cap ∧ ∃ K' levels st', Ahead P (s', K') ∧ Paired (do
      nextLevel P P.recursiveCaps[0]! (remaining sch 0) 0
      let r ← queries ms P (lvl sch 0) cm.cap P.initialProof (2 ^ (lvl sch 0).lanes + extraLanes hide)
        (foldedLanes hide (lvl sch 0)) lanes.1
      batch P (withHidden hide (lvl sch 0) P.initialProof lanes.2 r.1 r.2) (sch.n - sch.k0) 0 r.1
      steps (levelRound ms sch P) (sch.levels.size - 1) #[]) P (s, (#[], #[])) st levels (s', K') st' := by
  unfold openFrom at h
  obtain ⟨⟨⟨sd₁, s₁⟩, c₁⟩, h₁, k₁⟩ := go_bind_ok' h
  clear h
  obtain ⟨⟨⟨sd₂, s₂⟩, c₂⟩, h₂, k₂⟩ := go_bind_ok' k₁
  obtain ⟨⟨⟨fin, s₃⟩, c₃⟩, h₃, k₃⟩ := go_bind_ok' k₂
  obtain ⟨⟨⟨sent, s₄⟩, c₄⟩, h₄, k₄⟩ := go_bind_ok' k₃
  have e₄ : sent = s₃ ∧ s₄ = s₃ := by cases h₄; exact ⟨rfl, rfl⟩
  obtain ⟨rfl, rfl⟩ := e₄
  obtain ⟨hP, rfl, -⟩ := go_pure_ok' k₄
  subst hP
  obtain ⟨hheld₁, hcaps₁, o, hproofs₁⟩ := rise_shape ch ms sch salts 0 _ _ h₁
  have hH₁ : Held ms sch salts 0 sd₁ :=
    ⟨by rw [hcaps₁]; rfl, by rw [hcaps₁, back_push], by rw [hproofs₁]; rfl, _, hheld₁⟩
  obtain ⟨⟨st₁, hp₁⟩, -⟩ := rise_paired ch (p := proofOf cm.cap sd₂.caps sd₂.proofs fin s') ms sch salts 0
    ⟨f, cm, #[], #[]⟩ sd₁ st (proofOf cm.cap sd₂.caps sd₂.proofs fin s').recursiveCaps[0]! cm.cap 0
    (proofOf cm.cap sd₂.caps sd₂.proofs fin s').initialProof (2 ^ (lvl sch 0).lanes + extraLanes hide)
    (foldedLanes hide (lvl sch 0)) lanes.1
    (fun r => withHidden hide (lvl sch 0) (proofOf cm.cap sd₂.caps sd₂.proofs fin s').initialProof lanes.2 r.1 r.2)
    (sch.n - sch.k0) 0 h₁
    (fun hp => by
      rw [array_bang, prefix_bang hp (by rw [hcaps₁]; simp), hcaps₁]
      simp [getElem!_def])
    (fun hp => by
      have := prefix_bang hp (i := 0) (by rw [hproofs₁]; simp)
      simp only [List.getElem?_cons_zero, Option.getD_some] at this
      rw [this, hproofs₁, back_push]
      simp [getElem!_def])
    (fun _ coins => hM0 coins)
  obtain ⟨⟨v₂, st₂, hp₂⟩, hH₂⟩ := levels_paired ch (p := proofOf cm.cap sd₂.caps sd₂.proofs fin s') ms sch salts hr hr'
    hopens #[] (sch.levels.size - 2) (Nat.le_refl _) sd₁ sd₂ _ _ _ _ st₁ hH₁ h₂
  obtain ⟨v₃, st₃, hp₃⟩ := last_paired ch (p := proofOf cm.cap sd₂.caps sd₂.proofs fin s') ms sch salts sd₂ fin st₂ v₂ h₃
    hL (hr _ (by omega)) hopens hH₂ rfl rfl hyr
  refine ⟨rfl, (sd₂.caps, sd₂.proofs), v₃, st₃, ⟨List.prefix_refl _, List.prefix_refl _, List.prefix_refl _,
    List.prefix_refl _, List.prefix_refl _, List.prefix_refl _, ?_⟩, ?_⟩
  · rw [head_extract sd₂.proofs (by rw [hH₂.2.2.1]; omega)]
    exact List.prefix_refl _
  · have hn : sch.levels.size - 1 = sch.levels.size - 2 + 1 := by omega
    have H := Paired.bind (g := fun _ => steps (levelRound ms sch (proofOf cm.cap sd₂.caps sd₂.proofs fin s'))
      (sch.levels.size - 1) #[]) hp₁ (by rw [hn, steps_succ]; exact hp₂.bind hp₃)
    simp only [bind_assoc] at H
    exact H

end From

section Start

open Verity.Flock.Argument.Prover (begin_ put draw sendCap sendValue claimNonce sendMessage mleF embedF addScaled
  roundPoly)
open Verity.Flock.Argument.Verifier (openingStart firstSample openingInit)

variable {C : Type} (ch : Prover.Channel C) {p : LigeritoProof}

local instance lawfulBEqByteArrayOpening : LawfulBEq ByteArray where
  eq_of_beq h := ByteArray.ext (beq_iff_eq.1 h)
  rfl {a} := by show (a.data == a.data) = true; exact beq_self_eq_true _

/-- What ends the statement: masked Flock's level 0 opens its hiding. -/
def opensOf : Option Zk.Level0 → TM Unit
  | none => pure ()
  | some _ => label Zk.LABEL_OPEN

theorem opensOf_pending (hide : Option Zk.Level0) :
    ∃ f : ByteArray → ByteArray, ∀ u : Transcript, opensOf hide u = .ok ((), { u with pending := f u.pending }) := by
  cases hide with
  | none => exact ⟨id, fun _ => rfl⟩
  | some _ => exact ⟨fun q => q ++ header 2 0 Zk.LABEL_OPEN.toUTF8.size ++ padded Zk.LABEL_OPEN.toUTF8, fun _ => rfl⟩

/-- The verifier's start, where the proof's cap is the commitment's and a hiding level 0's messages have its shape. -/
theorem openingStart_eq (hide : Option Zk.Level0) (T : F128) (cap : Array ByteArray) (hcap : p.initialCap = cap)
    (hshape : ∀ zl, hide = some zl → (zl.msgs.ybar.size == zl.tPad && decide (zl.rep < Zk.EXTRA_LANES / 2)) = true) :
    openingStart hide T cap p = (do
      label "flock-ligerito-basis-f256-split-v0"
      absorbF T
      absorbBytes (cap.foldl (· ++ ·) ByteArray.empty)
      opensOf hide) := by
  cases hide with
  | none => simp [openingStart, Flock.check, hcap, opensOf]
  | some zl => simp [openingStart, Flock.check, hcap, opensOf, hshape zl rfl]

/-- **Level 0's start**: the statement and the cap, then its out-of-domain sample and first message, sent as the
variant's cover sends them. -/
theorem begin_paired (hide : Option Zk.Level0) (cover : Prover.Cover) (hco : cover.opens = opensOf hide)
    (sch : _root_.Flock.Schedule) (T : F128) (cap : Array ByteArray) (g basis : Array F128) {s s' : Sent} {c c' : C}
    {r : Front × F128 × F128} (K : Array (Array ByteArray) × Array LevelProof)
    (h : Prover.go (begin_ ch sch cover T cap g basis) (s, c) = .ok ((r, s'), c')) :
    ∃ sa : Sent, Mirrors (do
        label "flock-ligerito-basis-f256-split-v0"
        absorbF T
        absorbBytes (cap.foldl (· ++ ·) ByteArray.empty)
        opensOf hide) s.transcript () sa.transcript ∧ sa = { s with transcript := sa.transcript } ∧
      s'.oods = s.oods.push r.2.2 ∧
      ∃ st', Paired (firstSample p sch.n) p (sa, K) (openingInit T) () (s', K) st' ∧ st'.oods.size = 1 ∧
        (st'.oods[0]!).beta = r.2.1 := by
  unfold begin_ at h
  obtain ⟨⟨⟨u₁, s₁⟩, c₁⟩, h₁, k₁⟩ := go_bind_ok' h
  clear h
  obtain ⟨t₁, rfl, m₁, rfl⟩ := put_mirror (x := label "flock-ligerito-basis-f256-split-v0")
    (fun q => q ++ header 2 0 "flock-ligerito-basis-f256-split-v0".toUTF8.size ++
      padded "flock-ligerito-basis-f256-split-v0".toUTF8) (fun _ => rfl) h₁
  obtain ⟨⟨⟨u₂, s₂⟩, c₂⟩, h₂, k₂⟩ := go_bind_ok' k₁
  obtain ⟨t₂, rfl, m₂, rfl⟩ := put_mirror (x := absorbF T) (fun q => F128.pushBytes (q ++ header 3 1 1) T)
    (fun _ => rfl) h₂
  obtain ⟨⟨⟨u₃, s₃⟩, c₃⟩, h₃, k₃⟩ := go_bind_ok' k₂
  obtain ⟨t₃, rfl, m₃, rfl⟩ := put_mirror (x := absorbBytes (cap.foldl (· ++ ·) ByteArray.empty))
    (fun q => q ++ header 5 0 (cap.foldl (· ++ ·) ByteArray.empty).size ++ padded (cap.foldl (· ++ ·) ByteArray.empty))
    (fun _ => rfl) h₃
  obtain ⟨⟨⟨u₄, s₄⟩, c₄⟩, h₄, k₄⟩ := go_bind_ok' k₃
  obtain ⟨fo, hfo⟩ := opensOf_pending hide
  obtain ⟨t₄, rfl, m₄, rfl⟩ := put_mirror (x := cover.opens) fo (by rw [hco]; exact hfo) h₄
  rw [hco] at m₄
  obtain ⟨⟨⟨z, s₅⟩, c₅⟩, h₅, k₅⟩ := go_bind_ok' k₄
  obtain ⟨hz, -⟩ := draw_paired (p := p) ch 2 sch.n K (openingInit T) h₅
  obtain ⟨⟨⟨u₆, s₆⟩, c₆⟩, h₆, k₆⟩ := go_bind_ok' k₅
  obtain ⟨t₆, rfl, hy, rfl⟩ := value_mirror h₆
  obtain ⟨⟨⟨u₇, s₇⟩, c₇⟩, h₇, k₇⟩ := go_bind_ok' k₆
  obtain ⟨t₇, hs₇, hcl, rfl⟩ := claim_paired (p := p) K { openingInit T with ood := (openingInit T).ood + 1 } h₇
  obtain ⟨⟨⟨b, s₈⟩, c₈⟩, h₈, k₈⟩ := go_bind_ok' k₇
  have hb := drawOne_paired (p := p) ch K { openingInit T with ood := (openingInit T).ood + 1, cbn := 1 } h₈
  obtain ⟨⟨⟨u₉, s₉⟩, c₉⟩, h₉, k₉⟩ := go_bind_ok' k₈
  obtain ⟨rfl, rfl, rfl⟩ := go_pure_ok' k₉
  have hoods : s'.oods = s.oods.push (cover.value (mleF g z)) := by
    obtain ⟨-, e₉, -⟩ := (message_paired (p := p) K (openingInit T) h₉).2
    obtain ⟨_, e₈, -⟩ := draw_mirror ch 1 1 h₈
    obtain ⟨_, e₅, -⟩ := draw_mirror ch 2 sch.n h₅
    rw [e₉, e₈, hs₇, e₅]
  refine ⟨{ s with transcript := t₄ }, m₁.bind (m₂.bind (m₃.bind m₄)), rfl, hoods, ?_⟩
  unfold firstSample
  refine hz.thenQ ?_
  refine (ood_paired (cover.value (mleF g z)) _ K _).thenQ ?_
  refine (Paired.lift hy).thenQ ?_
  refine (hcl.thenQ ?_)
  refine (hb.thenQ ?_)
  refine (Paired.modify _ _ _ fun _ h => h).thenQ ?_
  refine (message_paired (p := p) K _ h₉).1.thenQ ?_
  exact ⟨_, (Paired.modify _ _ _ fun _ h => h), rfl, rfl⟩

end Start

section Whole

open Verity.Flock.Argument.Prover (openFrom Commit)
open Verity.Flock.Argument.Verifier (opening openingBody openingStart openingInit firstSample laneRound levelRound lvl
  remaining queries nextLevel batch withHidden extraLanes foldedLanes settle Lanes)

variable {C : Type} (ch : Prover.Channel C)

/-- The verifier's opening up to its final check: what the check reads. -/
def openingPre (hide : Option Zk.Level0) (ms : MerkleScheme) (sch : _root_.Flock.Schedule) (cap : Array ByteArray)
    (p : LigeritoProof) : LM (Lanes × Array (Array F256)) := do
  firstSample p sch.n
  let lanes ← steps (fun j => laneRound hide p (j + 1 == sch.k0)) sch.k0 (#[], (0, 0))
  nextLevel p p.recursiveCaps[0]! (remaining sch 0) 0
  let r ← queries ms p (lvl sch 0) cap p.initialProof (2 ^ (lvl sch 0).lanes + extraLanes hide)
    (foldedLanes hide (lvl sch 0)) lanes.1
  batch p (withHidden hide (lvl sch 0) p.initialProof lanes.2 r.1 r.2) (sch.n - sch.k0) 0 r.1
  let levels ← steps (levelRound ms sch p) (sch.levels.size - 1) #[]
  pure (lanes, levels)

theorem body_eq (hide : Option Zk.Level0) (ms : MerkleScheme) (sch : _root_.Flock.Schedule) (T : F128)
    (cap : Array ByteArray) (p : LigeritoProof) (basisAt : Array F256 → Nat → Array F256) :
    openingBody hide ms sch T cap p basisAt = openingPre hide ms sch cap p >>= fun x => settle sch T p basisAt x.1 x.2 := by
  simp only [openingBody, openingPre, bind_assoc, pure_bind]

/-- The verifier's opening up to its final check, from its start. -/
def openingTo (hide : Option Zk.Level0) (ms : MerkleScheme) (sch : _root_.Flock.Schedule) (T : F128)
    (cap : Array ByteArray) (p : LigeritoProof) : TM ((Lanes × Array (Array F256)) × LState) := do
  openingStart hide T cap p
  (openingPre hide ms sch cap p).run (openingInit T)

theorem Paired.mirrors {α : Type} {y : LM α} {p : LigeritoProof} {k k' : Kept} {st st' : LState} {v : α}
    (h : Paired y p k st v k' st') (ha : Ahead p k') (hc : Counted st k.1) :
    Mirrors (y.run st) k.1.transcript (v, st') k'.1.transcript :=
  (h.2 ha hc).2

/-- **Level 0's first sample is the one the final check reads**: wherever the verifier's opening up to its final check
returns, its state keeps the samples its first sample left. -/
theorem first_kept (hide : Option Zk.Level0) (ms : MerkleScheme) (sch : _root_.Flock.Schedule) (cap : Array ByteArray)
    (p : LigeritoProof) {st st₁ : LState} {u u₁ : Transcript} {r : ((Lanes × Array (Array F256)) × LState) × Transcript}
    (h₁ : (firstSample p sch.n).run st u = .ok (((), st₁), u₁)) (h : (openingPre hide ms sch cap p).run st u = .ok r) :
    st₁.oods.toList <+: r.1.2.oods.toList := by
  unfold openingPre at h
  rw [StateT.run_bind, run_bind h₁] at h
  refine ((keeps_steps _ (fun _ _ => keeps_laneRound p _ _ _) _ _).bind fun _ => (keeps_nextLevel p _ _ _).bind fun _ =>
    (keeps_queries p _ _ _ _ _ _ _).bind fun _ => (keeps_batch p _ _ _ _).bind fun _ =>
    (keeps_steps _ (fun _ _ => keeps_levelRound p _ _ _ _) _ _).bind fun _ => keeps_pure _) st₁ u₁ r h

/-- **The verifier's opening, run on what the honest prover sent from any start of level 0.** The start sent the
statement and the cap (`hhead`), and its first sample (`hfirst`) and lane rounds (`hlanes`) pair with the verifier's;
the opening from the front it left (`hrun`) then pairs with the rest. The verifier's run, up to its final check, reaches
the state `stF` on the prover's rounds, keeping the first sample's state's samples, and the proof carries the values the
first sample sent; wherever its final check accepts there, it accepts the whole opening. -/
theorem opening_mirror (hide : Option Zk.Level0) (ms : MerkleScheme) (sch : _root_.Flock.Schedule)
    (salts : Array (Array ByteArray)) (T : F128) (cm : Commit) (basisAt : Array F256 → Nat → Array F256) (f : Front)
    {s sa sm sf s' : Sent} {c c' : C} {P : LigeritoProof} {lanes : Lanes} {st₁ st₀ : LState}
    (hhead : Mirrors (do
        label "flock-ligerito-basis-f256-split-v0"
        absorbF T
        absorbBytes (cm.cap.foldl (· ++ ·) ByteArray.empty)
        opensOf hide) s.transcript () sa.transcript)
    (hfirst : Paired (firstSample P sch.n) P (sa, (#[], #[])) (openingInit T) () (sm, (#[], #[])) st₁)
    (hlanes : Paired (steps (fun j => laneRound hide P (j + 1 == sch.k0)) sch.k0 (#[], (0, 0))) P
      (sm, (#[], #[])) st₁ lanes (sf, (#[], #[])) st₀)
    (hempty : Counted (openingInit T) sa)
    (hrun : Prover.go (openFrom ch ms sch salts cm f) (sf, c) = .ok ((P, s'), c'))
    (hshape : ∀ zl, hide = some zl → (zl.msgs.ybar.size == zl.tPad && decide (zl.rep < Zk.EXTRA_LANES / 2)) = true)
    (hL : 2 ≤ sch.levels.size) (hr : ∀ i < sch.levels.size - 1, ¬ remaining sch i < 4)
    (hr' : ∀ i, i + 1 < sch.levels.size - 1 → ¬ remaining sch i - 4 + 1 < 4) (hopens : Opens ms sch salts)
    (hM0 : ∀ coins, merkleCheck ms cm.cap (lvl sch 0).cap (lvl sch 0).d (positions (lvl sch 0) coins)
      (Prover.openings ms cm ((lvl sch 0).d - (lvl sch 0).cap) (Verifier.queryCount (lvl sch 0))
        (positions (lvl sch 0) coins)).rows
      (Prover.openings ms cm ((lvl sch 0).d - (lvl sch 0).cap) (Verifier.queryCount (lvl sch 0))
        (positions (lvl sch 0) coins)).siblings
      (Prover.openings ms cm ((lvl sch 0).d - (lvl sch 0).cap) (Verifier.queryCount (lvl sch 0))
        (positions (lvl sch 0) coins)).salts (2 ^ (lvl sch 0).lanes + extraLanes hide) = .ok ())
    (hyr : P.finalProof.yr.size = 2 ^ (remaining sch (sch.levels.size - 2) - 4 + 1)) :
    ∃ levels stF, Mirrors (openingTo hide ms sch T cm.cap P) s.transcript ((lanes, levels), stF) s'.transcript ∧
      (Synced s.transcript → st₁.oods.toList <+: stF.oods.toList) ∧ sm.oods.toList <+: P.oodValues.toList ∧
      ∀ rec, (settle sch T P basisAt lanes levels).run stF = pure (rec, stF) →
        Mirrors (opening hide ms sch T cm.cap P basisAt) s.transcript rec s'.transcript := by
  obtain ⟨hcap, K', levels, stF, ha, hp⟩ := openFrom_paired ch hide ms sch salts cm f st₀ lanes hrun hL hr hr' hopens hM0
    hyr
  have hrest : Paired (do
      let lanes ← steps (fun j => laneRound hide P (j + 1 == sch.k0)) sch.k0 (#[], (0, 0))
      nextLevel P P.recursiveCaps[0]! (remaining sch 0) 0
      let r ← queries ms P (lvl sch 0) cm.cap P.initialProof (2 ^ (lvl sch 0).lanes + extraLanes hide)
        (foldedLanes hide (lvl sch 0)) lanes.1
      batch P (withHidden hide (lvl sch 0) P.initialProof lanes.2 r.1 r.2) (sch.n - sch.k0) 0 r.1
      let levels ← steps (levelRound ms sch P) (sch.levels.size - 1) #[]
      pure (lanes, levels)) P (sm, (#[], #[])) st₁ (lanes, levels) (s', K') stF := by
    have H := Paired.bind (g := fun lanes => (do
      nextLevel P P.recursiveCaps[0]! (remaining sch 0) 0
      let r ← queries ms P (lvl sch 0) cm.cap P.initialProof (2 ^ (lvl sch 0).lanes + extraLanes hide)
        (foldedLanes hide (lvl sch 0)) lanes.1
      batch P (withHidden hide (lvl sch 0) P.initialProof lanes.2 r.1 r.2) (sch.n - sch.k0) 0 r.1
      let levels ← steps (levelRound ms sch P) (sch.levels.size - 1) #[]
      pure (lanes, levels))) hlanes (by
        have H' := hp.bind (g := fun levels => (Pure.pure (lanes, levels) : LM (Lanes × Array (Array F256))))
          (Paired.pure _ _ _)
        simp only [bind_assoc] at H'
        exact H')
    exact H
  have hpre : Paired (openingPre hide ms sch cm.cap P) P (sa, (#[], #[])) (openingInit T) (lanes, levels) (s', K') stF :=
    hfirst.bind hrest
  have hm := hpre.mirrors ha hempty
  have ham : Ahead P (sm, (#[], #[])) := ha.back hrest.1
  refine ⟨levels, stF, ?_, fun hs => ?_, ham.2.1, fun rec hset => ?_⟩
  · unfold openingTo
    rw [openingStart_eq hide T cm.cap hcap hshape]
    exact hhead.bind hm
  · obtain ⟨hc₁, mf⟩ := hfirst.2 ham hempty
    have hsa := (hhead hs).2.1
    obtain ⟨-, hsm, rf⟩ := mf hsa
    obtain ⟨hpre', -, -⟩ := hrest.mirrors ha hc₁ hsm
    exact first_kept hide ms sch cm.cap P (rf s'.transcript.rounds ((Reads.refl _).of_prefix hpre')) ((hm hsa).2.2 _ (Reads.refl _))
  unfold opening
  rw [openingStart_eq hide T cm.cap hcap hshape, body_eq, StateT.run_bind]
  refine hhead.bind ?_
  have hb : Mirrors ((openingPre hide ms sch cm.cap P).run (openingInit T) >>= fun x =>
      (settle sch T P basisAt x.1.1 x.1.2).run x.2) sa.transcript (rec, stF) s'.transcript :=
    hm.bind (by rw [hset]; exact Mirrors.pure _ _)
  exact hb.map

/-- **Flock's opening accepts on what the honest prover sent**, wherever its final check accepts at the state its
run reaches: `opening_mirror` from plain level 0's start, the statement, the cap, the first sample and the lane rounds. -/
theorem plain_opening_mirror (ms : MerkleScheme) (sch : _root_.Flock.Schedule) (salts : Array (Array ByteArray))
    (T : F128) (cm : Commit) (g basis : Array F128) (basisAt : Array F256 → Nat → Array F256) {s s' : Sent}
    {c c' : C} {P : LigeritoProof}
    (h : Prover.go (Prover.opening ch ms sch salts T cm g basis) (s, c) = .ok ((P, s'), c'))
    (hempty : Counted (openingInit T) s)
    (hL : 2 ≤ sch.levels.size) (hr : ∀ i < sch.levels.size - 1, ¬ remaining sch i < 4)
    (hr' : ∀ i, i + 1 < sch.levels.size - 1 → ¬ remaining sch i - 4 + 1 < 4) (hopens : Opens ms sch salts)
    (hM0 : ∀ coins, merkleCheck ms cm.cap (lvl sch 0).cap (lvl sch 0).d (positions (lvl sch 0) coins)
      (Prover.openings ms cm ((lvl sch 0).d - (lvl sch 0).cap) (Verifier.queryCount (lvl sch 0))
        (positions (lvl sch 0) coins)).rows
      (Prover.openings ms cm ((lvl sch 0).d - (lvl sch 0).cap) (Verifier.queryCount (lvl sch 0))
        (positions (lvl sch 0) coins)).siblings
      (Prover.openings ms cm ((lvl sch 0).d - (lvl sch 0).cap) (Verifier.queryCount (lvl sch 0))
        (positions (lvl sch 0) coins)).salts (2 ^ (lvl sch 0).lanes) = .ok ())
    (hyr : P.finalProof.yr.size = 2 ^ (remaining sch (sch.levels.size - 2) - 4 + 1)) :
    ∃ lanes levels stF, Mirrors (openingTo none ms sch T cm.cap P) s.transcript ((lanes, levels), stF) s'.transcript ∧
      ∀ rec, (settle sch T P basisAt lanes levels).run stF = pure (rec, stF) →
        Mirrors (opening none ms sch T cm.cap P basisAt) s.transcript rec s'.transcript := by
  unfold Prover.opening at h
  obtain ⟨⟨⟨r, s₁⟩, c₁⟩, h₁, k₁⟩ := go_bind_ok' h
  clear h
  obtain ⟨⟨⟨f, s₂⟩, c₂⟩, h₂, k₂⟩ := go_bind_ok' k₁
  obtain ⟨sa, hhead, hsa, -, st₁, hfs, -⟩ := begin_paired ch (p := P) none {} rfl sch T cm.cap g basis (#[], #[]) h₁
  obtain ⟨v, st₂, hl⟩ := lanes_paired ch (p := P) none (fun j => j + 1 == sch.k0) (fun _ => Or.inl rfl) _ (#[], #[])
    (#[], (0, 0)) sch.k0 _ _ _ _ _ _ st₁ h₂
  have hpre := opening_mirror ch none ms sch salts T cm basisAt f hhead hfs hl
    (by rw [hsa]; exact hempty) k₂ (fun _ h => by cases h) hL hr hr' hopens hM0 hyr
  obtain ⟨levels, stF, hm, -, -, hacc⟩ := hpre
  exact ⟨_, levels, stF, hm, hacc⟩

end Whole

section Masked

open Verity.Flock.Argument.Prover (Masking maskedLane maskedStart maskedOpening blind sendSums sendHiding pairCoins
  pairSums hidingMsgs blinded put draw sendMessage foldLane liftU embedF splitK foldK coinOf maskMsg Started)
open Verity.Flock.Argument.Verifier (laneRound Lanes)

variable {C : Type} (ch : Prover.Channel C) {p : LigeritoProof}

theorem liftM_ok {α : Type} {x : V α} {s s' : Sent} {c c' : C} {v : α}
    (h : Prover.go (liftM x : OM C α) (s, c) = .ok ((v, s'), c')) : x = .ok v ∧ s' = s ∧ c' = c := by
  rw [Prover.go_lift] at h
  cases x with
  | error _ => cases h
  | ok a => cases h; exact ⟨rfl, rfl, rfl⟩

theorem absorbK_mirror {x : F256} {s s' : Sent} {c c' : C} {v : Unit}
    (h : Prover.go (put (absorbK x) : OM C Unit) (s, c) = .ok ((v, s'), c')) :
    ∃ t, s' = { s with transcript := t } ∧ Mirrors (absorbK x) s.transcript () t ∧ c' = c :=
  put_mirror (fun q => (#[x.c0, x.c1] : Array F128).foldl F128.pushBytes (q ++ header 3 2 2)) (fun _ => rfl) h

/-- **The last lane round of masked level 0**: its coin, the pair's sums and coins, the hiding messages and the blinded
claim's message, where the verifier's hiding messages are the prover's (`hzl`). -/
theorem blind_paired (mk : Masking) (zl : Zk.Level0) (L : Nat) (now : Lanes) (sd sd' : Started) {s s₁ s' : Sent}
    {c c₁ c' : C} {v : Array F128} (K : Array (Array ByteArray) × Array LevelProof) (st : LState)
    (h₁ : Prover.go (draw ch 2 2) (s, c) = .ok ((v, s₁), c₁))
    (h₂ : Prover.go (blind mk ch L (sd.coins.push (coinOf v)) (foldK (coinOf v) sd.front.word)
      (foldK (coinOf v) sd.front.weight)) (s₁, c₁) = .ok ((sd', s'), c'))
    (hzl : zl.msgs = sd'.msgs) :
    sd'.coins = sd.coins.push (coinOf v) ∧
      ∃ st', Paired (laneRound (some zl) p true now) p (s, K) st (now.1.push (coinOf v), sd'.rho) (s', K) st' := by
  unfold blind at h₂
  obtain ⟨⟨⟨u₁, s₂⟩, c₂⟩, e₁, k₁⟩ := go_bind_ok' h₂
  clear h₂
  unfold sendSums at e₁
  obtain ⟨⟨⟨u₃, s₃⟩, c₃⟩, e₃, k₃⟩ := go_bind_ok' e₁
  obtain ⟨t₃, rfl, m₃, rfl⟩ := absorbK_mirror e₃
  obtain ⟨t₂, rfl, m₂, rfl⟩ := absorbK_mirror k₃
  obtain ⟨⟨⟨a, s₄⟩, c₄⟩, e₄, k₄⟩ := go_bind_ok' k₁
  obtain ⟨⟨⟨b, s₅⟩, c₅⟩, e₅, k₅⟩ := go_bind_ok' k₄
  obtain ⟨⟨⟨rho, s₆⟩, c₆⟩, e₆, k₆⟩ := go_bind_ok' k₅
  obtain ⟨hrho, rfl, rfl⟩ := liftM_ok e₆
  obtain ⟨⟨⟨u₇, s₇⟩, c₇⟩, e₇, k₇⟩ := go_bind_ok' k₆
  unfold sendHiding at e₇
  obtain ⟨⟨⟨u₈, s₈⟩, c₈⟩, e₈, k₈⟩ := go_bind_ok' e₇
  obtain ⟨t₈, rfl, m₈, rfl⟩ := put_mirror (x := label Zk.LABEL_CLOSE)
    (fun q => q ++ header 2 0 Zk.LABEL_CLOSE.toUTF8.size ++ padded Zk.LABEL_CLOSE.toUTF8) (fun _ => rfl) e₈
  obtain ⟨⟨⟨u₉, s₉⟩, c₉⟩, e₉, k₉⟩ := go_bind_ok' k₈
  obtain ⟨t₉, rfl, m₉, rfl⟩ := absorbK_mirror e₉
  obtain ⟨t₁₀, rfl, m₁₀, rfl⟩ := put_mirror (x := absorbSlice (splitK (hidingMsgs mk L (sd.coins.push (coinOf v))
    (pairSums mk (foldK (coinOf v) sd.front.word) (foldK (coinOf v) sd.front.weight)) rho
    (foldK (coinOf v) sd.front.word) (foldK (coinOf v) sd.front.weight)).ybar))
    (fun q => (splitK (hidingMsgs mk L (sd.coins.push (coinOf v))
      (pairSums mk (foldK (coinOf v) sd.front.word) (foldK (coinOf v) sd.front.weight)) rho
      (foldK (coinOf v) sd.front.word) (foldK (coinOf v) sd.front.weight)).ybar).foldl F128.pushBytes
      (q ++ header 3 2 (splitK (hidingMsgs mk L (sd.coins.push (coinOf v))
        (pairSums mk (foldK (coinOf v) sd.front.word) (foldK (coinOf v) sd.front.weight)) rho
        (foldK (coinOf v) sd.front.word) (foldK (coinOf v) sd.front.weight)).ybar).size)) (fun _ => rfl) k₉
  obtain ⟨⟨⟨u₁₁, s₁₁⟩, c₁₁⟩, e₁₁, k₁₁⟩ := go_bind_ok' k₇
  obtain ⟨rfl, rfl, rfl⟩ := go_pure_ok' k₁₁
  have hind : Zk.rhoIndependent (coinOf a, coinOf b) = true ∧ rho = (coinOf a, coinOf b) := by
    unfold pairCoins at hrho
    by_cases hi : Zk.rhoIndependent (coinOf a, coinOf b) = true
    · simp only [hi, Bool.not_true, Bool.false_eq_true, if_false] at hrho
      exact ⟨hi, (Except.ok.inj hrho).symm⟩
    · simp only [hi] at hrho
      simp at hrho
  obtain ⟨hi, rfl⟩ := hind
  refine ⟨rfl, ?_⟩
  have hlr : laneRound (some zl) p true now = (do
      let r ← Flock.lift sampleK
      modify fun st => { st with s := st.q.eval r }
      let rho ← Verifier.blind zl
      let m ← nextMsg p
      modify fun st => { st with q := Poly.ofMsg m st.s }
      Pure.pure (now.1.push r, rho)) := rfl
  rw [hlr]
  unfold Verifier.blind
  rw [hzl]
  simp only [bind_assoc]
  refine (drawK_paired ch K st h₁).then ?_
  refine (Paired.modify _ _ _ fun _ h => h).then ?_
  refine (Paired.lift m₃).then ?_
  refine (Paired.lift m₂).then ?_
  refine (drawK_paired ch K _ e₄).then ?_
  refine (drawK_paired ch K _ e₅).then ?_
  simp only [hi, Bool.not_true, Bool.false_eq_true, ite_false, bind_assoc]
  refine (Paired.lift m₈).then ?_
  refine (Paired.lift m₉).then ?_
  refine (Paired.lift m₁₀).then ?_
  refine (Paired.modify _ _ _ fun _ h => h).then ?_
  simp only [pure_bind]
  refine (message_paired (p := p) K _ e₁₁).1.then ?_
  exact ⟨_, (Paired.modify _ _ _ fun _ h => h).bind (Paired.pure _ _ _)⟩

/-- **Masked level 0's lane rounds before its last.** -/
theorem maskedLanes_paired (mk : Masking) (zl : Zk.Level0) (L k0 : Nat) (K : Array (Array ByteArray) × Array LevelProof) :
    ∀ (n : Nat), n + 1 ≤ k0 → ∀ (sd sd' : Started) (s s' : Sent) (c c' : C) (st : LState),
      Prover.go (steps (fun j => maskedLane mk ch L (j + 1 == k0) j) n sd) (s, c) = .ok ((sd', s'), c') →
      sd'.rho = sd.rho ∧ ∃ st', Paired (steps (fun j => laneRound (some zl) p (j + 1 == k0)) n (sd.coins, sd.rho)) p
        (s, K) st (sd'.coins, sd'.rho) (s', K) st'
  | 0, _, sd, sd', s, s', c, c', st, h => by
    obtain ⟨rfl, rfl, -⟩ := go_pure_ok' h
    exact ⟨rfl, _, Paired.pure _ _ _⟩
  | n + 1, hn, sd, sd', s, s', c, c', st, h => by
    rw [steps_succ] at h
    obtain ⟨⟨⟨sd₁, s₁⟩, c₁⟩, h₁, k₁⟩ := go_bind_ok' h
    clear h
    obtain ⟨hr₁, st₁, hp₁⟩ := maskedLanes_paired mk zl L k0 K n (by omega) sd sd₁ s s₁ c c₁ st h₁
    have hf : (n + 1 == k0) = false := by simp; omega
    unfold maskedLane at k₁
    obtain ⟨⟨⟨w, s₂⟩, c₂⟩, h₂, k₂⟩ := go_bind_ok' k₁
    simp only [hf, Bool.false_eq_true, ite_false] at k₂
    obtain ⟨⟨⟨f, s₃⟩, c₃⟩, h₃, k₃⟩ := go_bind_ok' k₂
    obtain ⟨rfl, rfl, rfl⟩ := go_pure_ok' k₃
    obtain ⟨st₂, hp₂⟩ := lane_paired ch (p := p) (some zl) false (Or.inr rfl) (maskMsg mk.lay mk.h (n + 1)) false sd₁.front f
      (sd₁.coins, sd₁.rho) K st₁ h₂ h₃
    refine ⟨hr₁, st₂, ?_⟩
    rw [steps_succ]
    simp only [hf]
    exact hp₁.bind hp₂

end Masked

section MaskedWhole

open Verity.Flock.Argument.Prover (Masking maskedLane maskedStart maskedOpening recordOf Commit Started)
open Verity.Flock.Argument.Verifier (opening openingInit laneRound lvl remaining extraLanes settle firstSample)

variable {C : Type} (ch : Prover.Channel C)

/-- **Masked Flock's opening accepts on what the honest prover sent**, wherever its final check accepts at the state its
run reaches: `opening_mirror` from masked level 0's start, whose verifier reads the prover's hiding messages (`hzl`) in
their shape (`hshape`). The prover's record is the one the final check records there: level 0's first sample's coin and
value, and its lane rounds' coins. -/
theorem masked_opening_mirror (mk : Masking) (zl : Zk.Level0) (ms : MerkleScheme) (sch : _root_.Flock.Schedule)
    (salts : Array (Array ByteArray)) (T : F128) (cm : Commit) (g basis : Array F128)
    (basisAt : Array F256 → Nat → Array F256) {s s' : Sent} {c c' : C} {P : LigeritoProof} {msgs : Zk.Level0Msgs}
    {rec₀ : Zk.L0Rec}
    (h : Prover.go (maskedOpening mk ch sch ms salts T cm g basis) (s, c) = .ok (((P, msgs, rec₀), s'), c'))
    (hzl : zl.msgs = msgs) (hshape : (zl.msgs.ybar.size == zl.tPad && decide (zl.rep < Zk.EXTRA_LANES / 2)) = true)
    (hempty : Counted (openingInit T) s) (hk0 : 1 ≤ sch.k0)
    (hL : 2 ≤ sch.levels.size) (hr : ∀ i < sch.levels.size - 1, ¬ remaining sch i < 4)
    (hr' : ∀ i, i + 1 < sch.levels.size - 1 → ¬ remaining sch i - 4 + 1 < 4) (hopens : Opens ms sch salts)
    (hM0 : ∀ coins, merkleCheck ms cm.cap (lvl sch 0).cap (lvl sch 0).d (positions (lvl sch 0) coins)
      (Prover.openings ms cm ((lvl sch 0).d - (lvl sch 0).cap) (Verifier.queryCount (lvl sch 0))
        (positions (lvl sch 0) coins)).rows
      (Prover.openings ms cm ((lvl sch 0).d - (lvl sch 0).cap) (Verifier.queryCount (lvl sch 0))
        (positions (lvl sch 0) coins)).siblings
      (Prover.openings ms cm ((lvl sch 0).d - (lvl sch 0).cap) (Verifier.queryCount (lvl sch 0))
        (positions (lvl sch 0) coins)).salts (2 ^ (lvl sch 0).lanes + Zk.EXTRA_LANES) = .ok ())
    (hyr : P.finalProof.yr.size = 2 ^ (remaining sch (sch.levels.size - 2) - 4 + 1)) :
    ∃ lanes levels stF, Mirrors (openingTo (some zl) ms sch T cm.cap P) s.transcript ((lanes, levels), stF)
        s'.transcript ∧
      (Synced s.transcript → rec₀ = ⟨T, #[((stF.oods[0]!).beta, P.oodValues[0]!)], lanes.1, lanes.2⟩) ∧
      ∀ rec, (settle sch T P basisAt lanes levels).run stF = pure (rec, stF) →
        Mirrors (opening (some zl) ms sch T cm.cap P basisAt) s.transcript rec s'.transcript := by
  unfold maskedOpening at h
  obtain ⟨⟨⟨st0, s₁⟩, c₁⟩, h₁, k₁⟩ := go_bind_ok' h
  clear h
  obtain ⟨⟨⟨P, s₂⟩, c₂⟩, h₂, k₂⟩ := go_bind_ok' k₁
  obtain ⟨he, rfl, rfl⟩ := go_pure_ok' k₂
  simp only [Prod.mk.injEq] at he
  obtain ⟨rfl, rfl, rfl⟩ := he
  unfold maskedStart at h₁
  obtain ⟨⟨⟨r, s₃⟩, c₃⟩, h₃, k₃⟩ := go_bind_ok' h₁
  obtain ⟨⟨⟨sd, s₄⟩, c₄⟩, h₄, k₄⟩ := go_bind_ok' k₃
  obtain ⟨rfl, rfl, rfl⟩ := go_pure_ok' k₄
  obtain ⟨sa, hhead, hsa, hoods, st₁, hfs, hsz, hbeta⟩ :=
    begin_paired ch (p := P) (some zl) mk.cover rfl sch T cm.cap g basis (#[], #[]) h₃
  have hk : sch.k0 = sch.k0 - 1 + 1 := by omega
  rw [steps_of_eq _ hk] at h₄
  obtain ⟨⟨⟨sd₁, s₅⟩, c₅⟩, h₅, k₅⟩ := go_bind_ok' h₄
  obtain ⟨hr₁, st₂, hp₁⟩ := maskedLanes_paired ch (p := P) mk zl _ sch.k0 (#[], #[]) (sch.k0 - 1) (by omega) _ _ _ _ _ _
    st₁ h₅
  have ht : (sch.k0 - 1 + 1 == sch.k0) = true := by simp; omega
  unfold maskedLane at k₅
  obtain ⟨⟨⟨w, s₆⟩, c₆⟩, h₆, k₆⟩ := go_bind_ok' k₅
  simp only [ht, ite_true] at k₆
  obtain ⟨hcoins, st₃, hp₂⟩ := blind_paired ch (p := P) mk zl _ (sd₁.coins, sd₁.rho) sd₁ sd (#[], #[]) st₂ h₆ k₆ hzl
  rw [← hcoins] at hp₂
  have hv : Paired (steps (fun j => laneRound (some zl) P (j + 1 == sch.k0)) sch.k0 (#[], (0, 0))) P (s₃, #[], #[]) st₁
      (sd.coins, sd.rho) (s₁, #[], #[]) st₃ := by
    rw [steps_of_eq _ hk]
    refine hp₁.bind ?_
    simp only [ht]
    exact hp₂
  obtain ⟨levels, stF, hm, hkept, hpv, hacc⟩ := opening_mirror ch (some zl) ms sch salts T cm basisAt _ hhead hfs hv
    (by rw [hsa]; exact hempty) h₂ (fun z e => by cases e; exact hshape) hL hr hr' hopens hM0 hyr
  refine ⟨_, levels, stF, hm, fun hs => ?_, hacc⟩
  have h0 : s.oods = #[] := Array.eq_empty_of_size_eq_zero hempty.2.1.symm
  have hb : (stF.oods[0]!).beta = r.2.1 := by
    rw [array_bang stF.oods 0, prefix_bang (hkept hs) (by rw [hsz]; omega), hbeta]
  have hy : P.oodValues[0]! = r.2.2 := by
    rw [array_bang P.oodValues 0, prefix_bang hpv (by rw [hoods]; simp), hoods, h0]
    rfl
  rw [hb, hy]
  rfl

end MaskedWhole

end FlockArgument.Direct
