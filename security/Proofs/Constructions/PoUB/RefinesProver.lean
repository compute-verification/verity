module

public import Proofs.Constructions.PoUB.RefinesPlay
public import Proofs.Constructions.PoUB.RefinesTrace

/-!
# PoUB: a deployed prover is a prover of the library's graph

`induce` turns any deployed prover into a program of the library's graph. At a window's roots, and at its openings, it
reads the coins it has been sent, runs the whole deployed interaction (`drive`) against the prover under them up to that
place, and answers what the attester's session then holds: the window's roots, or the openings it accepted. It needs no
coin it has not been sent (`roots_blind`, `openings_blind`), which is the bridge's one fact about the two orders.

`bridge`: ONE execution, any prover, any coins. Where the deployed check accepts the log of the interaction, the
library's run of the induced prover on the same coins accepts.
-/

@[expose] public section

set_option autoImplicit false

namespace Verity.Constructions.PoUB.Library

open _root_.Poub _root_.Poub.P2 _root_.Poub.Session Properties.Poub
open _root_.Constructions
open Flock (V)

variable {held : P2Session.Held} {n : ℕ} {P : LineProver} {κ : Coins}

/-- Window `t`'s roots, as the library's words, after the interaction up to them. -/
noncomputable def rootsAt (held : P2Session.Held) (n : ℕ) (P : LineProver) (κ : Coins) (t : ℕ) : Option (List ℕ) :=
  match drive held n P κ (toRoots t) with
  | .ok y => some (y.state.windows[t]!.roots.toList.map code)
  | .error _ => none

/-- The openings the prover's last logged line presents. -/
def presented (x : At) : Array P2.Opening :=
  P2Session.openingsOf ((P2Session.messageOf (lastLine x) "openings").getD .null)

open Classical in
/-- Window `t`'s openings, as the library's words, where the attester's session accepted them; an abort where not. -/
noncomputable def openingsAt (held : P2Session.Held) (n : ℕ) (P : LineProver) (κ : Coins) (t : ℕ) : Option (List ℕ) :=
  match drive held n P κ (toOpenings t) with
  | .ok y => if y.state.windows[t]!.verdict = some .accept then some ((presented y).toList.flatMap wordsOf) else none
  | .error _ => none

/-- The deployed coins the library's coins `ω` stand for. A library challenge is the 32 bytes the session keeps; the rest
of the deployed 64, `extra`, reaches the prover and nothing else. -/
noncomputable def coinsOfWords (extra : ℕ → ByteArray) (ω : ℕ → ℕ) : Coins where
  challenge t := uncode (ω (PoUB.coinNo (PoUB.challengeIx t))) ++ extra t
  close t := coinOf (ω (2 * t + 2))

/-- The same, from the messages the library's prover has been sent. -/
noncomputable def coinsOfSent (extra : ℕ → ByteArray) (ms : List (List ℕ)) : Coins where
  challenge t := uncode ((ms.getD (PoUB.challengeIx t) []).headD 0) ++ extra t
  close t := coinOf ((ms.getD (PoUB.closingIx t) []).headD 0)

/-- **The library prover a deployed prover induces.** -/
noncomputable def induce (held : P2Session.Held) (n : ℕ) (P : LineProver) (extra : ℕ → ByteArray) (ms : List (List ℕ)) :
    Option (List ℕ) :=
  if ms.length % 4 = 1 then rootsAt held n P (coinsOfSent extra ms) (ms.length / 4)
  else openingsAt held n P (coinsOfSent extra ms) (ms.length / 4 - 1)

/-- What the induced prover's run says, message by message. -/
noncomputable def table (held : P2Session.Held) (n : ℕ) (P : LineProver) (extra : ℕ → ByteArray) (ω : ℕ → ℕ) (i : ℕ) :
    Option (List ℕ) :=
  if i = 25 then some [0] else if i % 4 = 1 then rootsAt held n P (coinsOfWords extra ω) (i / 4)
  else if i % 4 = 0 ∧ i ≠ 0 then openingsAt held n P (coinsOfWords extra ω) (i / 4 - 1) else some [ω (PoUB.coinNo i)]

/-- **Every word fits its message's width.** A condition on the encoding alone; `width` is chosen for it (`fits_some`). -/
def Fits (held : P2Session.Held) (n : ℕ) (P : LineProver) (extra : ℕ → ByteArray) (width : ℕ) (ω : ℕ → ℕ) : Prop :=
  ∀ i < 26, ∀ ws, table held n P extra ω i = some ws → ∀ x ∈ ws, x < 2 ^ (if i % 4 = 3 then 8 * COIN else width)

theorem table_coin {extra : ℕ → ByteArray} {ω : ℕ → ℕ} {i : ℕ} (h : i % 4 = 2 ∨ i % 4 = 3 ∨ i = 0) :
    table held n P extra ω i = some [ω (PoUB.coinNo i)] := by
  unfold table
  rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega)]

theorem table_roots {extra : ℕ → ByteArray} {ω : ℕ → ℕ} {t : ℕ} (lt : t < 6) :
    table held n P extra ω (PoUB.rootsIx t) = rootsAt held n P (coinsOfWords extra ω) t := by
  unfold table PoUB.rootsIx
  rw [ite_eq_right (by omega), ite_eq_left (by omega), show (4 * t + 1) / 4 = t by omega]

theorem table_openings {extra : ℕ → ByteArray} {ω : ℕ → ℕ} {t : ℕ} :
    table held n P extra ω (PoUB.openingsIx t) = openingsAt held n P (coinsOfWords extra ω) t := by
  unfold table PoUB.openingsIx
  rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega), show (4 * t + 4) / 4 - 1 = t by omega]

theorem firsts_get {E : ℕ → Option (List ℕ)} {m i : ℕ} (lt : i < m) : (firsts E m).getD i [] = (E i).getD [] := by
  simp [firsts, List.getD_eq_getElem?_getD, lt]

/-- The coins the library's prover has been sent by message `m` are the run's, among those sent. -/
theorem sent_agree {extra : ℕ → ByteArray} {ω : ℕ → ℕ} {m a b : ℕ} (ha : ∀ t < a, PoUB.challengeIx t < m)
    (hb : ∀ t < b, PoUB.closingIx t < m) :
    (coinsOfSent extra (firsts (table held n P extra ω) m)).Agree a b (coinsOfWords extra ω) := by
  constructor
  · intro t lt
    simp only [coinsOfSent, coinsOfWords]
    rw [firsts_get (ha t lt), table_coin (by unfold PoUB.challengeIx; omega)]
    rfl
  · intro t lt
    simp only [coinsOfSent, coinsOfWords]
    rw [firsts_get (hb t lt), table_coin (by unfold PoUB.closingIx; omega)]
    simp only [Option.getD_some, List.headD_cons]
    rw [show PoUB.coinNo (PoUB.closingIx t) = 2 * t + 2 by unfold PoUB.coinNo PoUB.closingIx; omega]

section

variable {c : P2Protocol.Commitment} {width : ℕ} {extra : ℕ → ByteArray} {ω : ℕ → ℕ}

theorem COIN_pos : 0 < COIN := by
  rw [COIN_def]
  decide +kernel

/-- **The induced prover's run is its table.** ONE execution; this is where the orders of the two protocols meet. -/
theorem tells (hw : 0 < width) (fits : Fits c.held n P extra width ω) :
    Tells (scheme c.held.reg c.held.plan width) (session c) (induce c.held n P extra) ω (table c.held n P extra ω) := by
  have w6 : (session c).windows = 6 := rfl
  have cw : ∀ i, PoUB.widthAt (scheme c.held.reg c.held.plan width) i = if i % 4 = 3 then 8 * COIN else width := fun _ => rfl
  constructor
  · intro i lt hk
    rw [w6] at lt hk
    refine table_coin ?_
    unfold PoUB.kindAt at hk
    split at hk
    · cases hk
    split at hk
    · cases hk
    · omega
  · intro i lt hk _
    rw [w6] at lt hk
    have hi : i % 4 = 1 ∧ i < 25 ∨ i % 4 = 0 ∧ i ≠ 0 := by
      unfold PoUB.kindAt at hk
      split at hk
      · cases hk
      split at hk
      · omega
      · cases hk
    unfold induce
    rw [firsts_length]
    rcases hi with ⟨h1, h2⟩ | ⟨h1, h2⟩
    · obtain ⟨t, rfl⟩ : ∃ t, i = PoUB.rootsIx t := ⟨i / 4, by unfold PoUB.rootsIx; omega⟩
      have lt : t < 6 := by unfold PoUB.rootsIx at h2; omega
      rw [ite_eq_left h1, table_roots lt, show PoUB.rootsIx t / 4 = t by unfold PoUB.rootsIx; omega]
      unfold rootsAt
      rw [roots_blind lt (sent_agree (fun u hu => by unfold PoUB.challengeIx PoUB.rootsIx; omega)
        fun u hu => by unfold PoUB.closingIx PoUB.rootsIx; omega)]
    · obtain ⟨t, rfl⟩ : ∃ t, i = PoUB.openingsIx t := ⟨i / 4 - 1, by unfold PoUB.openingsIx; omega⟩
      have lt : t < 6 := by unfold PoUB.openingsIx at lt; omega
      rw [ite_eq_right (by omega), table_openings, show PoUB.openingsIx t / 4 - 1 = t by unfold PoUB.openingsIx; omega]
      unfold openingsAt
      rw [openings_blind lt (sent_agree (fun u hu => by unfold PoUB.challengeIx PoUB.openingsIx; omega)
        fun u hu => by unfold PoUB.closingIx PoUB.openingsIx; omega)]
  · intro i lt hk _
    rw [w6] at lt hk
    unfold PoUB.kindAt at hk
    split at hk
    · subst i; rfl
    · split at hk <;> cases hk
  · intro i lt ws he x hx
    rw [w6] at lt
    rw [cw]
    exact fits i lt ws he x hx
  · intro i
    rw [cw]
    split
    · have := COIN_pos; omega
    · exact hw

/-! ## The bridge -/

/-- The library's coins are the deployed ones, as words: each challenge a 32-byte string, each closing coin a close's. -/
structure Coined (ω : ℕ → ℕ) : Prop where
  challenge : ∀ t < 6, ∃ b : ByteArray, b.size = Codec.COIN_BYTES ∧ ω (PoUB.coinNo (PoUB.challengeIx t)) = code b
  close : ∀ t < 6, ω (2 * t + 2) < 256 ^ COIN

theorem coinWord_coinOf {m : ℕ} (h : m < 256 ^ COIN) : coinWord (coinOf m) = m := by
  unfold coinWord
  have e : (fun i : Fin COIN => (((coinOf m).data.getD i 0).toFin : Fin 256)) = finFunctionFinEquiv.symm ⟨m, h⟩ := by
    funext i
    refine Fin.ext ?_
    rw [finFunctionFinEquiv_symm_apply_val]
    unfold coinOf Properties.Spot.bytesOf
    simp [Array.getD_eq_getD_getElem?]
  rw [e, Equiv.apply_symm_apply]

theorem coinOf_size (m : ℕ) : (coinOf m).size = COIN := by
  unfold coinOf Properties.Spot.bytesOf
  simp [← ByteArray.size_data]

theorem chop_append {a b : ByteArray} (h : a.size = Codec.COIN_BYTES) : chop (a ++ b) = a := by
  unfold chop
  rw [← h, ByteArray.extract_append_eq_left rfl]

/-- The log `e` holds the interaction's requests, in order. -/
def Kept (e : P2Protocol.Evidence) (x : At) : Prop := e.log.toList.map (·.op) = x.log

/-- **The deployed run accepts**: the interaction ends, and the deployed check accepts evidence that holds its log. -/
def Accepts (p : P2Protocol.Params) (c : P2Protocol.Commitment) (P : LineProver) (κ : Coins) (x : At) : Prop :=
  drive c.held p.notBeforeNs P κ order = .ok x ∧ ∃ e out prof, Kept e x ∧ verify p c e = .accept out prof

/-- The session a kept log replays to is the interaction's own. -/
theorem replay_kept {p : P2Protocol.Params} {e : P2Protocol.Evidence} {x : At} {s : State}
    (h : drive c.held p.notBeforeNs P κ order = .ok x) (hk : Kept e x) (hs : P2Protocol.replay p c e = .ok s) :
    s = x.state := by
  have hf := (replay_iff.1 hs).2
  obtain ⟨l, hl, hx, -, -⟩ := fold_trace _ _ _ h
  rw [init_log, List.nil_append] at hl
  rw [hk, hl] at hf
  exact Except.ok.inj (hf.symm.trans hx)

/-- **What an accepted deployed run gives the induced prover**: every message, and words the library's check accepts. -/
theorem accepts_table {b : ByteArray} {p : P2Protocol.Params} (decoded : P2Protocol.decodeCommitment b = .ok c) {x : At}
    (co : Coined ω) (ok : Accepts p c P (coinsOfWords extra ω) x) (width : ℕ) :
    (∀ i < 26, (table c.held p.notBeforeNs P extra ω i).isSome) ∧
      PoUB.accepts (scheme c.held.reg c.held.plan width) (session c)
        (firsts (table c.held p.notBeforeNs P extra ω) 26) = true := by
  obtain ⟨hd, e, out, prof, hk, hv⟩ := ok
  obtain ⟨s, ms, hs, ⟨hlen, dec⟩, hacc⟩ := refines_decoded width decoded hv
  obtain rfl := replay_kept hd hk hs
  have hf : x.state.failed = none := by
    obtain ⟨-, -, -, s', sm, hs', hf, -⟩ := (verify_iff p c e out prof).1 hv
    rw [hs] at hs'; cases hs'; exact hf
  have roots : ∀ t < 6, table c.held p.notBeforeNs P extra ω (PoUB.rootsIx t) =
      some (x.state.windows[t]!.roots.toList.map code) := by
    intro t lt
    obtain ⟨y, hy, hr⟩ := roots_kept lt hd
    rw [table_roots lt]; unfold rootsAt; rw [hy, hr]
  have opens : ∀ t < 6, ∃ y, table c.held p.notBeforeNs P extra ω (PoUB.openingsIx t) =
      some ((presented y).toList.flatMap wordsOf) ∧ ∀ l, P2Protocol.Op.openings t l ∈ x.log → l = lastLine y := by
    intro t lt
    obtain ⟨y, hy, hacc, hl⟩ := drive_presented lt hd hf
    refine ⟨y, ?_, hl⟩
    rw [table_openings]; unfold openingsAt; rw [hy]; exact ite_eq_left hacc
  have coins_ : ∀ i, i % 4 = 2 ∨ i % 4 = 3 ∨ i = 0 → table c.held p.notBeforeNs P extra ω i = some [ω (PoUB.coinNo i)] :=
    fun i h => table_coin h
  refine ⟨fun i lt => ?_, ?_⟩
  · by_cases h25 : i = 25
    · subst h25; rfl
    by_cases h1 : i % 4 = 1
    · have := roots (i / 4) (by omega)
      rw [show PoUB.rootsIx (i / 4) = i by unfold PoUB.rootsIx; omega] at this
      rw [this]; rfl
    by_cases h0 : i % 4 = 0 ∧ i ≠ 0
    · obtain ⟨y, hy, -⟩ := opens (i / 4 - 1) (by omega)
      rw [show PoUB.openingsIx (i / 4 - 1) = i by unfold PoUB.openingsIx; omega] at hy
      rw [hy]; rfl
    · rw [coins_ i (by omega)]; rfl
  have logged : ∀ op, Logged e op → op ∈ x.log := by
    rintro op ⟨l, hl, rfl⟩
    rw [← hk]; exact List.mem_map.2 ⟨l, Array.mem_toList_iff.2 hl, rfl⟩
  have get : ∀ i < 26, (firsts (table c.held p.notBeforeNs P extra ω) 26).getD i [] =
      (table c.held p.notBeforeNs P extra ω i).getD [] := fun i lt => firsts_get lt
  have same : ∀ t < 6, PoUB.window (session c) (firsts (table c.held p.notBeforeNs P extra ω) 26) t =
      PoUB.window (session c) ms t := by
    have rs : ∀ t < 6, (firsts (table c.held p.notBeforeNs P extra ω) 26).getD (PoUB.rootsIx t) [] =
        ms.getD (PoUB.rootsIx t) [] := fun t lt => by
      rw [get _ (by unfold PoUB.rootsIx; omega), roots t lt, (dec t lt).2.1]; rfl
    intro t lt
    obtain ⟨d1, -, coin, os, hrel, hsize, hpres, d3, d4⟩ := dec t lt
    have e1 : (firsts (table c.held p.notBeforeNs P extra ω) 26).getD (PoUB.challengeIx t) [] =
        ms.getD (PoUB.challengeIx t) [] := by
      obtain ⟨b', hb', he⟩ := co.challenge t lt
      rw [get _ (by unfold PoUB.challengeIx; omega), coins_ _ (by unfold PoUB.challengeIx; omega), d1,
        drive_challenge hd hf lt]
      simp only [coinsOfWords, he, uncode_code, chop_append hb', Option.getD_some]
    have e3 : (firsts (table c.held p.notBeforeNs P extra ω) 26).getD (PoUB.closingIx t) [] =
        ms.getD (PoUB.closingIx t) [] := by
      obtain ⟨now, hop⟩ := hrel
      have hc := drive_released hd (logged _ hop)
      rw [get _ (by unfold PoUB.closingIx; omega), coins_ _ (by unfold PoUB.closingIx; omega), d3, hc]
      simp only [coinsOfWords, coinWord_coinOf (co.close t lt), Option.getD_some]
      rw [show PoUB.coinNo (PoUB.closingIx t) = 2 * t + 2 by unfold PoUB.coinNo PoUB.closingIx; omega]
    have e4 : (firsts (table c.held p.notBeforeNs P extra ω) 26).getD (PoUB.openingsIx t) [] =
        ms.getD (PoUB.openingsIx t) [] := by
      obtain ⟨y, hy, hl⟩ := opens t lt
      obtain ⟨line, v, hop, hm, rfl⟩ := hpres
      have := hl _ (logged _ hop)
      subst this
      rw [get _ (by unfold PoUB.openingsIx; omega), hy, d4]
      unfold presented
      rw [hm]; rfl
    unfold PoUB.window
    rw [e1, e3, e4, rs t lt]
    by_cases h0 : t = 0
    · subst h0; rfl
    · rw [rs (t - 1) (by omega)]
  simp only [PoUB.accepts, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range] at hacc ⊢
  exact ⟨⟨firsts_length _, rfl⟩, fun t lt => by rw [same t lt]; exact hacc.2 t lt⟩

/-- **The bridge.** ONE execution, any deployed prover `P`, any coins. If the interaction of `P` with the attester under
the coins `ω` stands for ends, and the deployed check accepts evidence that holds its log, then the library's run of the
prover `P` induces accepts, on the same coins. Of the encoding: `Fits`, which `width` is chosen for, and `Coined`, that
`ω` codes deployed coins. Of the commitment: the verifier decoded it. Of the prover: nothing. -/
theorem bridge {b : ByteArray} {p : P2Protocol.Params} (decoded : P2Protocol.decodeCommitment b = .ok c) {x : At}
    (hw : 0 < width) (fits : Fits c.held p.notBeforeNs P extra width ω) (co : Coined ω)
    (ok : Accepts p c P (coinsOfWords extra ω) x) :
    PoUB.verdict (scheme c.held.reg c.held.plan width) (session c)
      (playing (scheme c.held.reg c.held.plan width) (induce c.held p.notBeforeNs P extra)) ω = some [true] := by
  obtain ⟨all, acc⟩ := accepts_table decoded co ok width
  exact verdict_program (tells hw fits) all acc

end

end Verity.Constructions.PoUB.Library
