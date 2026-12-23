import Proofs.Constructions.Core
import Proofs.Constructions.Poub.Sound
import Proofs.Poub.RemoteHeld.Subprotocol
import Proofs.Properties.Poub.Remote.RecordAccepts
import Proofs.Properties.Poub.Remote.SharedLink

/-!
# PoUB's older protocol, `verity/remote-bandwidth/v0`, as a second verifier of the family

`Poub.Protocol.check`, which no configuration's list runs; P2 (`P2Protocol.check`) superseded it. Both replay a log through
one session machine (`Poub.Session`) and publish the pooled bound's credit, so they share what a sample says: `DrawOpens`,
stated once, with P2's window (`Audited.drawOpens`) and v0's sample (`Relation.opens`) its two instances.

What v0 reads: the session's parameters (any positive ones, `groups_per_coin` `g` among them), a registration with its own
payload root and codec key, and the verifier's log with its coins. What it publishes: `q_bytes` at 4,096 bytes a receipt and
`eps = 2^-101 + ⌈W/g⌉·s/2^64`. How the two differ:

| | P2 | v0 |
|---|---|---|
| store | PoUS's `C*`, by its published root | its own payload tree, decoded under the codec's key |
| the log | signed by a trusted memory challenger | the verifier's own, unsigned |
| the session | `SESSION`: six windows, 1,024 samples, a sample a window | any, `g` windows a sample |
| appends, re-keys, releases | refused | allowed |

* `accepts_iff`: an accept, reduced to the decoded session's run (**unconditional**).
* `relation_of_accept` (**unconditional**, error 0): every sample's draw opens.
* `line_held` (**imported**, conditional): the deployed `LineHeldAtSubprotocol`, at its own bound.
* `accepted_not_p2`: v0's session machine accepts a session of one window, whose state P2's relation holds of for no
  parameters, commitment or log, since P2 has six windows. It is about the machine, not an accept of `verify` on a log, and
  no such accept is shown here. The converse is not stated: the two stores differ in type, and no function maps one's log to
  the other's.
* `older_of_run`: `Relation` for an accepted run of Core's period with this check as an accounting child.

A root of its own, which `Poub.lean` doesn't import: `line_held` brings in Flock's proofs.
-/

set_option autoImplicit false

namespace Verity.Constructions.Poub

open _root_.Poub Properties.Poub

/-- **What an accepted sample says**, of either protocol: the draw of `min(samples, U)` of `U` receipts on `coin` ended, and
each receipt it drew opens. -/
def DrawOpens (samples U : ℕ) (coin : ByteArray) (Open : ℕ → Prop) : Prop :=
  ∃ us, SampleValues samples U coin us ∧ ∀ u ∈ us, Open u

/-- **P2's instance**: an audited window's draw, on the coins released at its close, opens. -/
theorem Audited.drawOpens {c : P2Protocol.Commitment} {e : P2Protocol.Evidence} {s : Session.State} {t : ℕ}
    (h : Audited c.held.reg e s t) : ∃ coin, Released e t coin ∧
      DrawOpens s.params.samples (lengths s t).toList.sum coin fun u => ∃ o, Shown c.held.reg e s t u o :=
  let ⟨coin, us, read, hrel, h0, hus, hs⟩ := h.shown
  ⟨coin, hrel, us, .inr ⟨h0, read, hus⟩, hs⟩

namespace Older

open Properties.Poub.Shared Flock
open private positive from Poub.Difftest

/-- The deployed check, unchanged. -/
abbrev verify : Protocol.Params → _root_.Poub.Registration → Protocol.Evidence → Core.Outcome Protocol.Public Lean.Json :=
  Protocol.check

/-- A decoded log's session, run from its first state to an accepted one with a summary. -/
structure Session (p : Protocol.Params) (reg : _root_.Poub.Registration) (e : Protocol.Evidence) where
  params : _root_.Poub.Session.Params
  g : ℕ
  coins : Array ByteArray
  appendCoins : Array ByteArray
  notBeforeNs : ℕ
  events : Array _root_.Poub.Session.Event
  results : Array _root_.Poub.Session.Result
  state : _root_.Poub.Session.State
  summary : _root_.Poub.Session.Summary
  decoded : Protocol.sessionOf p e = .ok (params, g, coins, appendCoins, notBeforeNs, events)
  ran : _root_.Poub.Shared.run g (_root_.Poub.Session.State.init params reg coins appendCoins notBeforeNs) events =
    .ok (results, state)
  accepted : state.outcome = some "accepted"
  summed : state.summary = some summary

/-- **An accept, reduced**: the log decodes to a session that runs to an accepted state, and `certify` of it is published. -/
theorem accepts_iff {p : Protocol.Params} {reg : _root_.Poub.Registration} {e : Protocol.Evidence} {out : Protocol.Public}
    {prof : Lean.Json} : verify p reg e = .accept out prof ↔
      ∃ S : Session p reg e, (out, prof) = Protocol.certify S.params S.g S.summary := by
  constructor
  · intro h
    unfold verify Protocol.check at h
    split at h
    · cases h
    rename_i s params g hr
    split at h
    · rename_i sm hout hsum
      obtain ⟨coins, ac, nb, events, rs, hs, hrun⟩ := Subprotocol.replay_ok hr
      refine ⟨⟨params, g, coins, ac, nb, events, rs, s, sm, hs, hrun, hout, hsum⟩, ?_⟩
      cases h; rfl
    · cases h
    · cases h
  · rintro ⟨S, h⟩
    rw [verify, Subprotocol.acceptIsVerified_complete S.decoded S.ran S.accepted S.summed, ← h]

/-- **v0's relation**: every sample's draw on its coin opens in the sample's windows, and what is published is `certify` of
the session. -/
def Relation {p : Protocol.Params} {reg : _root_.Poub.Registration} {e : Protocol.Evidence} (S : Session p reg e)
    (out : Protocol.Public) : Prop :=
  out = (Protocol.certify S.params S.g S.summary).1 ∧ ∀ c, c * S.g < S.params.windows →
    DrawOpens S.params.samples (lengthsOf (sampleRecords S.g S.state c)).toList.sum S.coins[S.params.windows + c]! fun v =>
      ∃ k, ∃ hk : k < (sampleRecords S.g S.state c).length, receiptCount ((sampleRecords S.g S.state c).take k) ≤ v ∧
        Openable reg S.state.appends (sampleRecords S.g S.state c)[k]
          (v - receiptCount ((sampleRecords S.g S.state c).take k))

/-- Every value `x` gives meets `P`. -/
def Gives {α : Type} (x : V α) (P : α → Prop) : Prop := ∀ a, x = .ok a → P a

theorem Gives.bind {α β : Type} {x : V α} {f : α → V β} {P : β → Prop} (h : ∀ a, x = .ok a → Gives (f a) P) :
    Gives (x >>= f) P := by
  intro b hb
  cases x with
  | error => cases hb
  | ok a => exact h a rfl b hb

theorem Gives.pure {α : Type} {a : α} {P : α → Prop} (h : P a) : Gives (Pure.pure a : V α) P := by
  intro b hb; cases hb; exact h

theorem Gives.ite {α : Type} {c : Prop} [Decidable c] {x y : V α} {P : α → Prop} (h : Gives x P) (h' : Gives y P) :
    Gives (if c then x else y) P := by
  split <;> assumption

theorem Gives.thrown {α β : Type} {s : String} {f : α → V β} {P : β → Prop} : Gives ((throw s : V α) >>= f) P := by
  intro b hb; cases hb

theorem positive_pos {j : Lean.Json} {k : String} : Gives (positive j k) (0 < ·) := by
  unfold positive
  refine .bind fun n _ => ?_
  dsimp only
  split
  · intro a h; cases h
  · intro a h; cases h; omega

/-- A decoded session samples one or more windows a coin. -/
theorem perCoin_pos {j : Lean.Json} : Gives (Difftest.perCoinOf j) (0 < ·) := by
  unfold Difftest.perCoinOf
  refine .bind fun p _ => ?_
  split
  · exact positive_pos
  · intro a h; cases h; omega

set_option maxHeartbeats 1000000 in
/-- A decoded session asks each window for a pass or more. -/
theorem passes_pos {j : Lean.Json} : Gives (Difftest.sessionOf j) (0 < ·.1.minPasses) := by
  unfold Difftest.sessionOf
  repeat' first
    | with_reducible exact Gives.thrown
    | with_reducible (refine Gives.bind fun _ _ => ?_)
    | with_reducible refine Gives.ite ?_ ?_
    | dsimp only
    | split
  all_goals with_reducible refine Gives.pure ?_
  all_goals exact positive_pos _ (by with_reducible assumption)

theorem Session.positive {p : Protocol.Params} {reg : _root_.Poub.Registration} {e : Protocol.Evidence} (S : Session p reg e) :
    0 < S.g ∧ 0 < S.params.minPasses := by
  have h : Gives (Protocol.sessionOf p e) fun x => 0 < x.2.1 ∧ 0 < x.1.minPasses := by
    unfold Protocol.sessionOf
    refine .bind fun x hx => .bind fun g hg => .bind fun f _ => ?_
    split
    · exact .thrown
    · exact .bind fun _ _ => .pure ⟨perCoin_pos _ hg, passes_pos _ hx⟩
  exact h _ S.decoded

/-- **An accept establishes v0's relation**, whatever the prover did. -/
theorem relation_of_accept {p : Protocol.Params} {reg : _root_.Poub.Registration} {e : Protocol.Evidence} {out : Protocol.Public}
    {prof : Lean.Json} (h : verify p reg e = .accept out prof) : ∃ S : Session p reg e, Relation S out := by
  obtain ⟨S, h⟩ := accepts_iff.1 h
  obtain ⟨hg, hm⟩ := S.positive
  refine ⟨S, congrArg Prod.fst h, fun c hc => ?_⟩
  have hinv : _root_.Properties.Poub.Inv S.state ∧ S.state.params = S.params := by
    refine srun_inv S.g (fun s => _root_.Properties.Poub.Inv s ∧ s.params = S.params) (fun s e r s' hs he => ?_) _ _ _ _
      ⟨inv_init .., rfl⟩ S.ran
    by_cases h1 : S.g ≤ 1
    · rw [step_le_one h1] at he
      obtain ⟨a, b⟩ := step_inv hs.1 he
      exact ⟨a, b.1.trans hs.2⟩
    · obtain ⟨a, b, -⟩ := sstep (by omega) hs.1 he
      exact ⟨a, b.1.trans hs.2⟩
  have hall : S.state.windows.size = S.params.windows ∧ ∀ w ∈ S.state.windows, w.verdict = some .accept := by
    have ho := S.accepted
    unfold _root_.Poub.Session.State.outcome at ho
    split at ho
    · rename_i f _; cases hf : f.failure <;> rw [hf] at ho <;> exact absurd (Option.some.inj ho) (by decide)
    · split at ho
      · rename_i ha
        rw [Bool.and_eq_true, beq_iff_eq, hinv.2, Array.all_eq_true] at ha
        refine ⟨ha.1, fun w hw => ?_⟩
        obtain ⟨i, hi, rfl⟩ := Array.mem_iff_getElem.1 hw
        exact verdict_beq (ha.2 i hi)
      · cases ho
  have hv : ∀ t < S.params.windows, S.state.windows[t]!.verdict = some .accept := fun t ht => by
    rw [getElem!_pos _ t (by omega)]; exact hall.2 _ (Array.getElem_mem _)
  refine acceptedSamplesOpenable S.g S.params reg S.coins S.appendCoins S.notBeforeNs S.events S.results S.state S.ran c hg hm hc
    ?_ fun k hk => hv _ ?_
  · have hd := InvOn.drawn hinv.1 (c * S.g) (by omega) (by rw [← getElem!_pos _ _ (by omega)]; exact hv _ hc)
    unfold sampledOf
    rw [getElem?_pos _ _ (by omega)]; exact hd
  · simp only [sampleRecords, sampleWindows, List.length_map, List.length_range, hinv.2] at hk
    omega

/-- **The deployed guarantee**, imported, at its own premises and bound: but for that bound, an accept that plays a record
on a node credits no more bits than its passes read there. -/
theorem line_held : Subprotocol.LineHeldAtSubprotocol := Subprotocol.SecurityProofs.lineHeldAtSubprotocol

/-- **An accepted v0 state that P2's relation never holds of**: v0's machine accepts a session of one window; P2's has six. -/
theorem accepted_not_p2 : ∃ (g : ℕ) (P : _root_.Poub.Session.Params) (reg : _root_.Poub.Registration) (C A : Array ByteArray) (n : ℕ)
    (es : Array _root_.Poub.Session.Event) (rs : Array _root_.Poub.Session.Result) (s : _root_.Poub.Session.State),
    _root_.Poub.Shared.run g (_root_.Poub.Session.State.init P reg C A n) es = .ok (rs, s) ∧
      s.outcome = some "accepted" ∧ ∀ p c e out, ¬ Constructions.Poub.Relation p c e out s := by
  obtain ⟨rs, s, hr, ho, hsm⟩ := Line.Honest.record_run
  refine ⟨_, _, _, _, _, _, _, rs, s, hr, ho, fun p c e out h => ?_⟩
  obtain ⟨sm, hsm', hw⟩ := Option.map_eq_some_iff.1 hsm
  have h1 := congrArg Array.size hw
  rw [Array.size_map, (summary_windows hsm').2.1, h.2.2.2.2.1] at h1
  cases h1

open Verity.Security Verity.Constructions.Core in
/-- **An accepted run of Core's period holds a log v0's check accepts**: its report is a registration and a log, and v0's relation
holds of it. No configuration places it. -/
theorem older_of_run {I : Rounds.Inputs} {D : Type} {p v challenger : Rounds.Party} {policy : Rounds.Message → Bool}
    {accounting : List (Rounds.Graph I 1)} {input : I challenger D} {observe : D → Rounds.Message}
    {select : Rounds.Message → Option _root_.Poub.Protocol.Params}
    {read : Rounds.Message → Option (_root_.Poub.Registration × _root_.Poub.Protocol.Evidence)}
    (run : AcceptedRun I p v policy accounting)
    (mem : Rounds.network challenger v input observe select
      (fun s r => (read r).any fun x => accepted (verify s x.1 x.2)) ∈ accounting) :
    ∃ m d q i r c e, run.Declared m d ∧ select d = some q ∧ run.SentBy challenger m i r ∧ read r = some (c, e) ∧
      ∃ (out : _root_.Poub.Protocol.Public) (S : Session q c e), Relation S out := by
  obtain ⟨m, d, q, i, r, ⟨c, e⟩, hd, hq, hr, he, ok⟩ := run.report mem
  obtain ⟨out, _, ok⟩ := accepted_iff.1 ok
  exact ⟨m, d, q, i, r, c, e, hd, hq, hr, he, out, relation_of_accept ok⟩

end Older

end Verity.Constructions.Poub
