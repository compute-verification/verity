import Proofs.Constructions.Poub.Graph
import Proofs.Constructions.Poub.Sound

/-!
# PoUB, one prover across the challenges

A prover is one `Prover`: what it holds is fixed before any coin, so its roots are a function of the seed message, and its
openings a function of the seed and the closing coins. Its case at a seed and coins is `caseOf`: the log the attester
keeps of its run, under the attester's close. Every line before the first close is fixed by the seed alone.

`liveRun`: so every window of an accepted case is the same at every value of the closing coins, for every prover. `LiveRun`
is a premise `sampling` takes of the strategy, as a model assumption; for a prover on the graph it is a theorem, and
`sampling_graph`, `credited_graph` are `sampling`, `credited_bound` without it. It holds because the graph sends every
closing coin after the last root (the boundary's change B2). The deployed session releases window `t`'s coins before
window `t + 1`'s roots; `LiveRun` asks only that window `t` not read its own coins or a later window's, which this file
doesn't show of that order.
-/

set_option autoImplicit false

namespace Verity.Constructions.Poub.InGraph

open Rounds Rounds.Execution
open _root_.Poub _root_.Poub.Session Properties.Poub ResourceAccounting.Remote.Sample
  ResourceAccounting.SecurityProofs.Remote.RawSample

/-- **One prover.** `roots` is its receipt on a seed, `openings` its opening on a seed and the closing coins. -/
structure Prover where
  roots : Message → Option Message
  openings : Message → Message → Option Message

/-- The replies Core's interpreter reads, for the seed and the coins the attester holds: the roots at the prover's first
turn, the openings at every later one. -/
def Prover.answers (σ : Prover) {I : Inputs} (prover : Party) (input : Nat → Provider I Id) (seed coins : Message) :
    Answers I :=
  ⟨prover, input, fun j => if j = 0 then σ.roots seed else σ.openings seed coins⟩

/-- **The case of a prover** at a seed and coins: its messages, decoded, under the attester's measurement `z`. -/
def Prover.caseOf (σ : Prover) (B : Boundary) (p : P2Protocol.Params) (c : P2Protocol.Commitment) (z : Measurement)
    (seed coins : Message) : P2Protocol.Evidence :=
  evidenceOf p c ((B.challenges seed).getD []) ((B.roots ((σ.roots seed).getD [])).getD []) ((B.coins coins).getD [])
    ((B.openings ((σ.openings seed coins).getD [])).getD []) z

/-- An accepted run of the graph against a prover is its case at the seed and the coins the attester drew, accepted by
the deployed check, where the log numbers the prover's turns as the interpreter does (`ordered`): Core's `Played` reads
the index of a turn from the log and holds it to nothing. -/
theorem Prover.accepted {I : Inputs} {X : Type} (σ : Prover) {B : Boundary} {p : P2Protocol.Params}
    {c : P2Protocol.Commitment} {a v : Party} {witness : I "prover" X} {seedIn : I a Message × Nat}
    {sampleIn : I a Message} {measurement : I a Measurement} {receipt : X → Message → Option Message}
    {opening : X → Message → Message → Option Message} {input : Nat → Provider I Id} {seed coins : Message}
    (ha : a ≠ "prover") (hv : v ≠ "prover") (hs : ∀ j, input j seedIn.1 = some seed)
    (hc : ∀ j, input j sampleIn = some coins) {d : Message} {h : Log} {out : Unit → Option Message}
    (ran : Played (σ.answers "prover" input seed coins)
      (p2 B (fun _ => some (p, c)) "prover" a v witness seedIn sampleIn measurement receipt opening)
      (fun _ => some d) h out) (yes : out () = some [true])
    (ordered : ∀ (t : Transcript) (i : Fin 6 → ℕ), h = t.log "prover" a v i → i 1 = 0 ∧ i 3 ≠ 0) :
    ∃ z, (∃ j, input j measurement = some z) ∧ ∃ out prof, verify p c (σ.caseOf B p c z seed coins) = .accept out prof := by
  obtain ⟨t, i, z, dc, ch, rs, cs, os, -, hh, h0, h1, h2, h3, h4, hd, hch, hrs, hcs, hos, ok⟩ :=
    p2_accepted (ans := σ.answers "prover" input seed coins) rfl ha hv ran yes
  obtain ⟨o1, o3⟩ := ordered t i hh
  cases hd
  have es : t.seed = seed := Option.some.inj (h0.symm.trans (hs _))
  have ec : t.position = coins := Option.some.inj (h2.symm.trans (hc _))
  have er : σ.roots seed = some t.receipt := by simpa [Prover.answers, o1, es] using h1
  have eo : σ.openings seed coins = some t.opening := by simpa [Prover.answers, o3, es, ec] using h3
  refine ⟨z, ⟨_, h4⟩, ?_⟩
  rw [es] at hch
  rw [ec] at hcs
  simpa [Prover.caseOf, hch, er, hrs, hcs, eo, hos] using ok

/-! ## What the closing coins can't change -/

/-- What a window's record and lengths read of it. -/
def fields (w : Win) : ByteArray × Array ByteArray × Array Plan × Array (Option ByteArray) :=
  (w.challenge, w.roots, w.plans, w.heads)

/-- `s'` keeps all that every window's record reads of `s`. -/
def Keeps (s s' : State) : Prop :=
  s'.digest = s.digest ∧ ∀ u : Nat, fields s'.windows[u]! = fields s.windows[u]!

theorem Keeps.refl (s : State) : Keeps s s := ⟨rfl, fun _ => rfl⟩

theorem Keeps.trans {a b c : State} (h : Keeps a b) (k : Keeps b c) : Keeps a c :=
  ⟨k.1.trans h.1, fun u => (k.2 u).trans (h.2 u)⟩

theorem fields_modify (ws : Array Win) (u : Nat) (f : Win → Win) (hf : ∀ w, fields (f w) = fields w) (t : Nat) :
    fields (ws.modify u f)[t]! = fields ws[t]! := by
  rw [get!_modify]
  split
  · exact hf _
  · rfl

theorem keeps_modify (s : State) (u : Nat) (f : Win → Win) (hf : ∀ w, fields (f w) = fields w) :
    Keeps s { s with windows := s.windows.modify u f } :=
  ⟨rfl, fields_modify _ _ _ hf⟩

theorem keeps_fail (s : State) (t : Nat) (f : Failure) (a : Option (Nat × Nat)) : Keeps s (s.fail t f a).2 := by
  unfold State.fail
  refine ⟨rfl, fun u => ?_⟩
  dsimp only
  split
  · rw [get!_modify]; split <;> rfl
  · rfl

theorem keeps_close {s s' : State} {t : Int} {now : Nat} {r : Result} (h : Session.close s t now = .ok (r, s')) :
    Keeps s s' := by
  rcases close_cases h with ⟨_, -, rfl⟩ | ⟨f, -, rfl⟩ | ⟨ds, -, -, -, -, -, -, rfl⟩
  · exact Keeps.refl _
  · exact Keeps.trans (b := finalAt s t.toNat) (keeps_modify s _ _ fun _ => rfl) (keeps_fail _ _ _ _)
  · exact Keeps.trans (b := finalAt s t.toNat) (keeps_modify s _ _ fun _ => rfl)
      (keeps_modify (finalAt s t.toNat) t.toNat (fun w => { w with drawn := some ds, openedNs := some now })
        fun _ => rfl)

theorem keeps_verifyBy (s : State) (t : Int) (check : Array (Nat × Nat) → Verdict) :
    Keeps s (Session.verifyBy s t check).2 := by
  unfold Session.verifyBy
  simp only [Id.run]
  repeat' split
  all_goals first
    | exact Keeps.refl _
    | exact keeps_fail _ _ _ _
    | exact keeps_modify _ _ _ fun _ => rfl

theorem keeps_closeStep {held : P2Session.Held} {s s' : State} {t : Int} {now : Nat} {c : Option ByteArray}
    (h : P2Protocol.step held s (.event (.close t now) c) = .ok s') : Keeps s s' := by
  unfold P2Protocol.step at h
  have key : ∀ co, (do let (_, s) ← Verifier.eventOn 2 1 s (.close t now) co; pure s : Except String State) = .ok s' →
      ∃ r, Verifier.eventOn 2 1 s (.close t now) co = .ok (r, s') := by
    intro co hk
    cases h₁ : Verifier.eventOn 2 1 s (.close t now) co with
    | error w => rw [h₁] at hk; cases hk
    | ok q => rw [h₁] at hk; cases hk; exact ⟨q.1, rfl⟩
  obtain ⟨r, he⟩ := key _ h
  obtain ⟨s₁, s₂, h₁, h₂, -, rfl⟩ := eventOn_ok he
  have k1 : Keeps s s₁ := by
    cases c with
    | none => cases h₁; exact Keeps.refl _
    | some x => obtain ⟨-, -, rfl⟩ := withCoin_ok h₁; exact ⟨rfl, fun _ => rfl⟩
  have k3 : Keeps s₂ (Verifier.kept s r s₂) := by
    unfold Verifier.kept
    split <;> exact ⟨rfl, fun _ => rfl⟩
  exact k1.trans ((keeps_close h₂).trans k3)

theorem keeps_openingsStep {held : P2Session.Held} {s s' : State} {t : Int} {line : ByteArray}
    (h : P2Protocol.step held s (.openings t line) = .ok s') : Keeps s s' := by
  cases h
  unfold P2Session.verify P2Session.fail
  split
  · split
    · exact keeps_fail _ _ _ _
    · exact Keeps.refl _
  · exact keeps_verifyBy _ _ _

/-- A request that closes a window or opens its receipts. -/
def Audit : P2Protocol.Op → Prop
  | .event (.close ..) _ => True
  | .openings .. => True
  | _ => False

theorem keeps_audit {held : P2Session.Held} :
    ∀ (ops : List P2Protocol.Op) (s s' : State), (∀ op ∈ ops, Audit op) →
      ops.foldlM (P2Protocol.step held) s = .ok s' → Keeps s s'
  | [], s, s', _, h => by cases h; exact Keeps.refl _
  | op :: ops, s, s', ha, h => by
    rw [List.foldlM_cons] at h
    cases h₁ : P2Protocol.step held s op with
    | error w => rw [h₁] at h; cases h
    | ok s₁ =>
      rw [h₁] at h
      refine Keeps.trans ?_ (keeps_audit ops s₁ s' (fun o ho => ha o (List.mem_cons_of_mem _ ho)) h)
      have hop := ha op List.mem_cons_self
      rcases op with ⟨ev, co⟩ | _ | _ | _
      · cases ev <;> simp only [Audit] at hop
        exact keeps_closeStep h₁
      · exact hop.elim
      · exact keeps_openingsStep h₁
      · exact hop.elim

theorem Keeps.window {s s' : State} (h : Keeps s s') (t : Nat) : s'.record t = s.record t ∧ lengths s' t = lengths s t := by
  have ht := h.2 t
  have ht1 := h.2 (t - 1)
  simp only [fields, Prod.mk.injEq] at ht ht1
  obtain ⟨a1, a2, a3, a4⟩ := ht
  refine ⟨?_, by simp only [lengths, a3]⟩
  simp only [State.record, a1, a2, a3, a4, ht1.2.1, h.1]

/-- The replay of a log is its requests, folded from the session's first state. -/
theorem replay_fold {p : P2Protocol.Params} {c : P2Protocol.Commitment} {e : P2Protocol.Evidence} {s : State}
    (h : P2Protocol.replay p c e = .ok s) : ∃ x, P2Session.requestOf c.held P2Session.SESSION p.request = .ok x ∧
      (e.log.toList.map (·.op)).foldlM (P2Protocol.step c.held)
        (P2Session.init c.held x (Array.replicate (2 * x.windows) ByteArray.empty) p.notBeforeNs) = .ok s := by
  unfold P2Protocol.replay at h
  cases hr : P2Session.requestOf c.held P2Session.SESSION p.request with
  | error w => rw [hr] at h; cases h
  | ok x =>
    refine ⟨x, rfl, ?_⟩
    rw [hr] at h
    simp only [bind, Except.bind, pure, Except.pure, Std.Legacy.Range.forIn_eq_forIn_range'] at h
    split at h
    · cases h
    rename_i s₁ h₁
    cases h
    have key : ∀ (f : ℕ → State → Except String (ForInStep State)),
        (∀ k x s', P2Protocol.step c.held x e.log[k]!.op = .ok s' → f k x = .ok (.yield s')) →
        (∀ k x w, P2Protocol.step c.held x e.log[k]!.op = .error w → ∃ w', f k x = .error w') →
        ∀ (m i : ℕ) (s0 : State), i + m = e.log.size → forIn (List.range' i m) s0 f = .ok s →
          ((e.log.toList.map (·.op)).drop i).foldlM (P2Protocol.step c.held) s0 = .ok s := by
      intro f hok herr m
      induction m with
      | zero =>
        intro i s0 hi hf
        rw [List.drop_eq_nil_of_le (by simp; omega)]
        cases hf; rfl
      | succ m ih =>
        intro i s0 hi hf
        rw [List.range'_succ, List.forIn_cons] at hf
        rw [List.drop_eq_getElem_cons (by simp; omega), List.foldlM_cons]
        have e1 : (e.log.toList.map (·.op))[i]'(by simp; omega) = e.log[i]!.op := by
          rw [getElem!_pos _ i (by omega)]; simp
        rw [e1]
        cases hs : P2Protocol.step c.held s0 e.log[i]!.op with
        | error w =>
          obtain ⟨w', hw⟩ := herr i s0 w hs
          rw [hw] at hf; cases hf
        | ok s1 =>
          rw [hok i s0 s1 hs] at hf
          exact ih (i + 1) s1 (by omega) hf
    simp at h₁
    refine key _ (fun k x s' hs => by rw [hs]) (fun k x w hs => ?_) e.log.size 0 _ (by omega) h₁
    rw [hs]
    exact ⟨_, rfl⟩

/-- A prover's log is the part before any close, then the closes and openings. -/
theorem caseOf_ops (σ : Prover) (B : Boundary) (p : P2Protocol.Params) (c : P2Protocol.Commitment) (z : Measurement)
    (seed coins : Message) : ∃ aud, (∀ op ∈ aud, Audit op) ∧ (σ.caseOf B p c z seed coins).log.toList.map (·.op) =
      (prefixLines ((B.challenges seed).getD []) ((B.roots ((σ.roots seed).getD [])).getD []) z).map (·.op) ++ aud := by
  refine ⟨((List.range P2Session.SESSION.windows).flatMap (auditLines ((B.coins coins).getD [])
    ((B.openings ((σ.openings seed coins).getD [])).getD []) z)).map (·.op), ?_,
    by simp only [Prover.caseOf, evidenceOf, logOf, List.toList_toArray, List.map_append]⟩
  intro op hop
  simp only [List.mem_map, List.mem_flatMap, auditLines, closeLine, openLine, eventLine, line, List.mem_cons, List.not_mem_nil, or_false] at hop
  obtain ⟨l, ⟨t, -, rfl | rfl⟩, rfl⟩ := hop <;> trivial

/-- **Every window of a prover's accepted case is fixed by the seed**, at every value of the closing coins. -/
theorem window_fixed (σ : Prover) (B : Boundary) (p : P2Protocol.Params) (c : P2Protocol.Commitment) (z : Measurement)
    (seed : Message) {coins coins' : Message} {s s' : State}
    (hs : P2Protocol.replay p c (σ.caseOf B p c z seed coins) = .ok s)
    (hs' : P2Protocol.replay p c (σ.caseOf B p c z seed coins') = .ok s') (t : Nat) :
    s.record t = s'.record t ∧ lengths s t = lengths s' t := by
  obtain ⟨x, hx, hf⟩ := replay_fold hs
  obtain ⟨x', hx', hf'⟩ := replay_fold hs'
  cases hx.symm.trans hx'
  obtain ⟨aud, ha, he⟩ := caseOf_ops σ B p c z seed coins
  obtain ⟨aud', ha', he'⟩ := caseOf_ops σ B p c z seed coins'
  rw [he, List.foldlM_append] at hf
  rw [he', List.foldlM_append] at hf'
  generalize List.foldlM (P2Protocol.step c.held)
    (P2Session.init c.held x (Array.replicate (2 * x.windows) ByteArray.empty) p.notBeforeNs)
    ((prefixLines ((B.challenges seed).getD []) ((B.roots ((σ.roots seed).getD [])).getD []) z).map (·.op)) = q
    at hf hf'
  cases q with
  | error w => simp [bind, Except.bind] at hf
  | ok s0 =>
    have k := (keeps_audit aud s0 s ha hf).window t
    have k' := (keeps_audit aud' s0 s' ha' hf').window t
    exact ⟨k.1.trans k'.1.symm, k.2.trans k'.2.symm⟩

/-! ## The sampling bound on the graph -/

variable {κ : ℕ} {X : Type}

/-- A prover's strategy as `sampling` reads one: its case at the seed the other coins give and the coins the closing
coins encode. -/
def Prover.strategy (σ : Prover) (B : Boundary) (p : P2Protocol.Params) (c : P2Protocol.Commitment) (z : Measurement)
    (seedOf : X → Message) (coinMsg : (Fin 6 → Pous.Bits κ) → Message) : Strategy κ X :=
  fun ω => σ.caseOf B p c z (seedOf ω.1) (coinMsg ω.2)

/-- **`LiveRun`, proved of every prover on the graph.** -/
theorem liveRun (σ : Prover) (B : Boundary) (p : P2Protocol.Params) (c : P2Protocol.Commitment) (z : Measurement)
    (seedOf : X → Message) (coinMsg : (Fin 6 → Pous.Bits κ) → Message) (blocks : Nat → ByteArray) :
    LiveRun p c blocks (σ.strategy B p c z seedOf coinMsg) := by
  intro t ω ω' h1 _ _ _ s s' hs hs'
  simp only [Prover.strategy, h1] at hs
  exact window_fixed σ B p c z _ hs hs' t

/-- **The sampling bound for every prover on the graph**: over the attester's coins, its log is accepted, holds no break
of the store's root or of the close, and has more wrong receipts than the pooled bound at `δ`, with probability at most
`δ` plus the receipts' binding term. `sampling` with `LiveRun` discharged. -/
theorem sampling_graph [Fintype X] (σ : Prover) (B : Boundary) {p : P2Protocol.Params} {c : P2Protocol.Commitment}
    (z : Measurement) (seedOf : X → Message) (coinMsg : (Fin 6 → Pous.Bits κ) → Message) {blocks : Nat → ByteArray}
    {Ch : SampleCoins 6 κ X → Closes} (hs : Stored c.held.reg blocks)
    (decoded : ∀ ω, Decoded (σ.strategy B p c z seedOf coinMsg ω).log) (faithful : Faithful Ch coinsAt)
    {δ : ℝ} (hδ : 0 ≤ δ) :
    Pouw.pr (fun ω => (Accepted p c blocks (σ.strategy B p c z seedOf coinMsg ω) ∧
        ¬ CloseBreak p c (Ch ω) (σ.strategy B p c z seedOf coinMsg ω)) ∧
        (run p c blocks (σ.strategy B p c z seedOf coinMsg)).pooled δ ω <
          (run p c blocks (σ.strategy B p c z seedOf coinMsg)).incorrect ω) ≤
      δ + ((receipts p c (σ.strategy B p c z seedOf coinMsg)).binding
        (openings (run p c blocks (σ.strategy B p c z seedOf coinMsg)))).toReal :=
  sampling hs (liveRun σ B p c z seedOf coinMsg blocks) decoded faithful hδ

/-- **The credited bytes for every prover on the graph**: at most 8,224 for each correct receipt, but for `2^-40` plus the
binding term. `credited_bound` with `LiveRun` discharged. -/
theorem credited_graph [Fintype X] (σ : Prover) (B : Boundary) {p : P2Protocol.Params} {c : P2Protocol.Commitment}
    (z : Measurement) (seedOf : X → Message) (coinMsg : (Fin 6 → Pous.Bits κ) → Message) {blocks : Nat → ByteArray}
    {Ch : SampleCoins 6 κ X → Closes} (hs : Stored c.held.reg blocks)
    (decoded : ∀ ω, Decoded (σ.strategy B p c z seedOf coinMsg ω).log) (faithful : Faithful Ch coinsAt) :
    Pouw.pr (fun ω => ¬ StoreBreak c.held.reg blocks (σ.strategy B p c z seedOf coinMsg ω) ∧
      ¬ CloseBreak p c (Ch ω) (σ.strategy B p c z seedOf coinMsg ω) ∧
      ∃ out prof, verify p c (σ.strategy B p c z seedOf coinMsg ω) = .accept out prof ∧
        P2.UNIT_BYTES * ∑ t, (run p c blocks (σ.strategy B p c z seedOf coinMsg)).good t ω < out.qBytes) ≤
      1 / 2 ^ 40 + ((receipts p c (σ.strategy B p c z seedOf coinMsg)).binding
        (openings (run p c blocks (σ.strategy B p c z seedOf coinMsg)))).toReal :=
  credited_bound hs (liveRun σ B p c z seedOf coinMsg blocks) decoded faithful

/-! ## What the receipts bind, and what the transcript tells apart -/

/-- **A receipt binds its unit only through the sketch**: two units with one sketch under a pass's seed have one receipt
at every place. The sketch is `rows` int32 sums, 512 bits at 16 rows. -/
theorem receipt_of_sketch {reg : P2.Registration} {seed u u' : ByteArray} (g : Nat)
    (h : P2.unitSketch (P2.unitSigns seed reg.rows) u = P2.unitSketch (P2.unitSigns seed reg.rows) u') :
    receiptOf reg seed g u = receiptOf reg seed g u' := by
  simp only [receiptOf, h]

/-- **The check reads the prover only through its two messages**: two provers that send the same roots on a seed and the
same openings on it and the coins have the same case, so the same verdict and the same published output. Where the
sketches were computed, and on which device, is in neither message. -/
theorem caseOf_eq {σ τ : Prover} (B : Boundary) (p : P2Protocol.Params) (c : P2Protocol.Commitment) (z : Measurement)
    {seed coins : Message} (h1 : σ.roots seed = τ.roots seed) (h2 : σ.openings seed coins = τ.openings seed coins) :
    σ.caseOf B p c z seed coins = τ.caseOf B p c z seed coins := by
  simp only [Prover.caseOf, h1, h2]

end Verity.Constructions.Poub.InGraph
