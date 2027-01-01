module

public import Proofs.Constructions.EndpointPrefix
public import Proofs.Core.Game.StatClose
public import verity.runtime.Transmission
public import verity.math.Determination

@[expose] public section
set_option autoImplicit false
namespace Verity.Endpoint

variable {L V X Y : Type} [DecidableEq L] (a b : L)

/-- Recover the local return value from the delivered history. Only for
logs of an actual run. This does not validate a proposed log. -/
def localResult (p : Endpoint L V X) (log : List (L × V)) : Option X := do
  let result ← replay a p (history a (log.map (between a b)))
  let .done x := result.2 | none
  return x

theorem localResult_connect (p : Endpoint L V X) (q : Endpoint L V Y) :
    localResult a b p (connect a b p q).1 = (runAgainst a b p q).map Prod.fst := by
  induction p generalizing q with
  | done => cases q <;> rfl
  | send l v p ih =>
    cases q <;> simp only [connect,runAgainst,and_true] <;> try rfl
    split
    · rw [← ih]
      simp [localResult,history,traffic,between,replay,Option.bind_map]
    · rfl
  | recv l k ih =>
    cases q <;> simp only [connect,runAgainst,and_true] <;> try rfl
    split
    · rename_i h
      rw [← ih]
      simp [localResult,history,traffic,between,h.1,Ne.symm h.1,replay,Option.bind_map]
    · rfl

/-- Ask for just the next transfer along the sender sequence already
observed. The auditor supplies its offer, or none when receiving. -/
def recover : Endpoint L V Y → (List L → Option V → Option V) → List (L × V)
  | .done _, _ => []
  | .send _ v q, peek =>
    match peek [] (some v) with
    | none => []
    | some v => (b,v) :: recover q (fun ss => peek (b :: ss))
  | .recv _ k, peek =>
    match peek [] none with
    | none => []
    | some v => (a,v) :: recover (k v) (fun ss => peek (a :: ss))

private def probe (log : List (L × V)) (ss : List L) (offer : Option V) :=
  let l := if offer.isSome then b else a
  ((permitted (ss ++ [l]) (fun _ => true) (log.map (between a b)))[ss.length]?).map Delivery.value

private theorem probe_cons (s : L) (v : V) (log : List (L × V)) :
    (fun ss => probe a b ((s,v) :: log) (s :: ss)) = probe a b log := by
  funext ss l
  simp [probe,permitted,between]

private theorem recover_probe (p : Endpoint L V X) (q : Endpoint L V Y) :
    recover a b q (probe a b (connect a b p q).1) = (connect a b p q).1 := by
  have send (v : V) (log : List (L × V)) :
      probe a b ((b,v) :: log) [] (some v) = some v := by simp [probe,permitted,between]
  have recv (v : V) (log : List (L × V)) :
      probe a b ((a,v) :: log) [] none = some v := by simp [probe,permitted,between]
  induction q generalizing p with
  | done => cases p <;> rfl
  | send t v q ih =>
    cases p <;> simp only [connect] <;> try rfl
    split
    · rw [recover,send,probe_cons]
      exact congrArg ((b,v) :: ·) (ih _)
    · rfl
  | recv s k ih =>
    cases p <;> simp only [connect] <;> try rfl
    split
    · rw [recover,recv,probe_cons]
      exact congrArg (_ :: ·) (ih _ _)
    · rfl

/-- For a fixed observer, count delivered offers and keep only the
incoming values. The observer determines all interleaving and payloads
in the other direction. -/
def compactLog (log : List (L × V)) : Nat × List V :=
  ((sentValues b log).length, sentValues a log)

def readDelivery (data : Nat × List V) (ss : List L) : Option V → Option V
  | some v => if ss.count b < data.1 then some v else none
  | none => data.2[ss.count a]?

private theorem readDelivery_cons (ne : a ≠ b) (s : L) (v : V) (log : List (L × V))
    (h : s = a ∨ s = b) :
    (fun ss => readDelivery a b (compactLog a b ((s,v) :: log)) (s :: ss)) =
      readDelivery a b (compactLog a b log) := by
  funext ss out
  rcases h with rfl | rfl <;> cases out <;>
    simp [readDelivery,compactLog,sentValues,ne,Ne.symm ne]

theorem recover_compactLog (p : Endpoint L V X) (q : Endpoint L V Y) :
    recover a b q (readDelivery a b (compactLog a b (connect a b p q).1)) =
      (connect a b p q).1 := by
  have offer (v : V) (log : List (L × V)) :
      readDelivery a b (compactLog a b ((b,v) :: log)) [] (some v) = some v := by
    simp [readDelivery,compactLog,sentValues]
  have input (v : V) (log : List (L × V)) :
      readDelivery a b (compactLog a b ((a,v) :: log)) [] none = some v := by
    simp [readDelivery,compactLog,sentValues]
  induction q generalizing p with
  | done => cases p <;> rfl
  | send t v q ih =>
    cases p <;> simp only [connect] <;> try rfl
    split
    · rename_i h
      rw [recover,offer,readDelivery_cons a b h.1 b v _ (.inr rfl)]
      exact congrArg ((b,v) :: ·) (ih _)
    · rfl
  | recv s k ih =>
    cases p <;> simp only [connect] <;> try rfl
    split
    · rename_i h
      rw [recover,input,readDelivery_cons a b h.1 a _ _ (.inl rfl)]
      exact congrArg (_ :: ·) (ih _ _)
    · rfl

/-- With the observer fixed, two runs have identical visible logs
exactly when both the accepted offer count and incoming data agree. -/
theorem compactLog_eq_iff {Z : Type} (p : Endpoint L V X) (r : Endpoint L V Z)
    (q : Endpoint L V Y) :
    compactLog a b (connect a b p q).1 = compactLog a b (connect a b r q).1 ↔
      (connect a b p q).1 = (connect a b r q).1 := by
  refine ⟨fun eq => ?_,congrArg _⟩
  exact (recover_compactLog a b p q).symm.trans
    ((congrArg (fun data => recover a b q (readDelivery a b data)) eq).trans (recover_compactLog a b r q))

/-- Stopping before a challenge and receiving it before stopping both
produce empty replies. The auditor distinguishes them at its first send. -/
theorem refusal_count (ne : a ≠ b) (v : V) :
    let q : Endpoint L V Unit := .send a v (.done ())
    let stop : Endpoint L V Unit := .done ()
    let wait : Endpoint L V Unit := .recv b fun _ => stop
    compactLog a b (connect a b stop q).1 = (0,[]) ∧
      compactLog a b (connect a b wait q).1 = (1,[]) := by
  simp [connect,ne,Ne.symm ne,compactLog,sentValues]

variable {A : L → Type}

/-- One observation for every interruption, including the residual
endpoint. Replaying an inconsistent log may fail to return an endpoint. -/
abbrev Interruptions (L V X : Type) :=
  List L → (Delivery L V → Bool) → List (Delivery L V) × Option (Endpoint L V X)

def interruptions (net : ∀ l, Endpoint L V (A l)) : Interruptions L V (A b) :=
  fun ss guard =>
    let r := executePrefix net ss guard
    (r.1,some (r.2 b))

/-- Reconstruct a single log from the observer's record, then allow
every interruption of that same run. -/
def replayView {R T : Type} (read : Endpoint L V Y → R → List (L × V))
    (q : T → Endpoint L V Y) (z : T × R) : T × Interruptions L V Y :=
  let peer := q z.1
  let log := read peer z.2
  (z.1, fun ss guard => replayPair a b peer ss guard log)

theorem replayView_of_log {R T : Type} {net : ∀ l, Endpoint L V (A l)}
    (idle : ∀ l, l ≠ a → l ≠ b → ∃ x, net l = .done x)
    (read : Endpoint L V (A b) → R → List (L × V)) (q : T → Endpoint L V (A b)) (t : T) (r : R)
    (fixed : net b = q t) (correct : read (q t) r = (connect a b (net a) (net b)).1) :
    replayView a b read q (t,r) = (t,interruptions b net) := by
  unfold replayView
  dsimp only
  rw [correct,← fixed]
  refine Prod.ext rfl ?_
  funext ss guard
  exact replayPair_eq idle ss guard

/-- Reconstruct the log by allowing the next transfer of the same run
at each prefix. The observer decides who sends next. -/
def recoverView (q : Endpoint L V Y) (view : Interruptions L V Y) :=
  recover a b q fun ss offer =>
    let l := if offer.isSome then b else a
    ((view (ss ++ [l]) (fun _ => true)).1[ss.length]?).map Delivery.value

theorem recover_prefix (net : ∀ l, Endpoint L V (A l))
    (idle : ∀ l, l ≠ a → l ≠ b → ∃ x, net l = .done x) :
    recoverView a b (net b) (interruptions b net) = (connect a b (net a) (net b)).1 := by
  simp only [recoverView,interruptions,executePrefix_pair idle]
  exact recover_probe a b _ _

/-- For a fixed observer, the delivered replies determine every interrupted
view exactly when they determine how many of its sends succeeded.
The prior state can itself vary across runs. -/
theorem replies_determine_iff {Ω T : Type} (ps : Ω → ∀ l, Endpoint L V (A l))
    (tape : Ω → T) (fixed : Determines tape (fun ω => ps ω b))
    (idle : ∀ ω l, l ≠ a → l ≠ b → ∃ x, ps ω l = .done x) :
    let log := fun ω => (connect a b (ps ω a) (ps ω b)).1
    let record := fun ω => (tape ω, sentValues a (log ω))
    Determines record (fun ω => interruptions b (ps ω)) ↔
      Determines record (fun ω => (sentValues b (log ω)).length) := by
  intro log record
  constructor
  · intro views u v eq
    have same : ps u b = ps v b := fixed (congrArg Prod.fst eq)
    have obs := views eq
    have logs : log u = log v := by
      calc
        log u = recoverView a b (ps u b) (interruptions b (ps u)) := (recover_prefix a b _ (idle u)).symm
        _ = recoverView a b (ps v b) (interruptions b (ps v)) := congrArg₂ (recoverView a b) same obs
        _ = log v := recover_prefix a b _ (idle v)
    exact congrArg (fun t => (sentValues b t).length) logs
  · intro counts u v eq
    have same : ps u b = ps v b := fixed (congrArg Prod.fst eq)
    have logs : log u = log v := by
      have values := congrArg Prod.snd eq
      have h : compactLog a b (log u) = compactLog a b (log v) :=
        Prod.ext (counts eq) values
      unfold log at h ⊢
      rw [same] at h ⊢
      exact (compactLog_eq_iff a b _ _ _).mp h
    funext ss guard
    exact (replayPair_eq (idle u) ss guard).symm.trans
      ((congrArg₂ (fun q t => replayPair a b q ss guard t) same logs).trans
        (replayPair_eq (idle v) ss guard))

open Game
open scoped ENNReal

/-- Any simulated record from which the auditor can recover its log
simulates all interruptions jointly. Charge a failed recovery once. -/
theorem replayView_close {Ω R T : Type} (real : PMF Ω)
    (net : Ω → ∀ l, Endpoint L V (A l))
    (idle : ∀ ω l, l ≠ a → l ≠ b → ∃ x, net ω l = .done x)
    (read : Endpoint L V (A b) → R → List (L × V)) (q : T → Endpoint L V (A b)) (t : T)
    (fixed : ∀ ω, net ω b = q t)
    (record : Ω → R) {sim : PMF R} {ε δ : ℝ≥0∞}
    (close : StatClose ε (real.map record) sim)
    (bad : Set Ω) (small : real.toOuterMeasure bad ≤ δ)
    (correct : ∀ ω, ω ∉ bad → read (q t) (record ω) = (connect a b (net ω a) (net ω b)).1) :
    StatClose (δ + ε) (real.map fun ω => (t,interruptions b (net ω)))
      (sim.map fun r => replayView a b read q (t,r)) := by
  have h := close.map fun r => replayView a b read q (t,r)
  rw [PMF.map_comp] at h
  refine StatClose.trans ?_ h
  refine StatClose.mono (ε := 0 + real.toOuterMeasure bad) ?_ (by rw [zero_add]; exact small)
  unfold PMF.map
  apply StatClose.bind_except
  intro ω ok
  have view := replayView_of_log a b (idle ω) read q t _ (fixed ω) (correct ω ok)
  simp only [Function.comp_def,view]
  apply StatClose.refl

/-- A single joint simulation of all interruptions is equivalent to
simulation of the unrestricted log, with the same error. The reverse
direction reads successive prefixes of the same sample. It does not
apply to separately sampled simulators for individual schedules. -/
theorem prefixes_private_iff {W Ω T : Type} (supported : W → Prop)
    (real : W → PMF Ω) (ps : W → Ω → ∀ l, Endpoint L V (A l))
    (q : T → Endpoint L V (A b)) (tape : Ω → T)
    (fixed : ∀ w ω, ps w ω b = q (tape ω))
    (idle : ∀ w ω l, l ≠ a → l ≠ b → ∃ x, ps w ω l = .done x)
    (ε : ℝ≥0∞) :
    (∃ sim : PMF (T × Interruptions L V (A b)),
      ∀ w, supported w → StatClose ε ((real w).map fun ω =>
        (tape ω, interruptions b (ps w ω))) sim) ↔
    (∃ sim : PMF (T × List (L × V)), ∀ w, supported w →
      StatClose ε ((real w).map fun ω =>
        (tape ω,(connect a b (ps w ω a) (ps w ω b)).1)) sim) := by
  constructor
  · rintro ⟨sim,close⟩
    let read := fun (x : T × Interruptions L V (A b)) =>
      (x.1,recoverView a b (q x.1) x.2)
    refine ⟨sim.map read,?_⟩
    intro w hw
    have h := (close w hw).map read
    rw [PMF.map_comp] at h
    simp only [Function.comp_def,read,← fixed w,recover_prefix a b _ (idle w _)] at h
    exact h
  · rintro ⟨sim,close⟩
    let view := fun (x : T × List (L × V)) =>
      (x.1,fun ss guard => replayPair a b (q x.1) ss guard x.2)
    refine ⟨sim.map view,?_⟩
    intro w hw
    have h := (close w hw).map view
    rw [PMF.map_comp] at h
    simp only [Function.comp_def,view,← fixed w,replayPair_eq (idle w _)] at h
    exact h

/-- Exact simulation criterion for a fixed adaptive observer, including
refusals. No frame lengths or communication schedule are assumed. -/
theorem compact_private_iff {W Ω T : Type} (supported : W → Prop)
    (real : W → PMF Ω) (ps : W → Ω → ∀ l, Endpoint L V (A l))
    (q : T → Endpoint L V (A b)) (tape : Ω → T)
    (fixed : ∀ w ω, ps w ω b = q (tape ω))
    (idle : ∀ w ω l, l ≠ a → l ≠ b → ∃ x, ps w ω l = .done x)
    (ε : ℝ≥0∞) :
    (∃ sim : PMF (T × Interruptions L V (A b)),
      ∀ w, supported w → StatClose ε ((real w).map fun ω =>
        (tape ω, interruptions b (ps w ω))) sim) ↔
    (∃ sim : PMF (T × Nat × List V), ∀ w, supported w → StatClose ε ((real w).map fun ω =>
      (tape ω,compactLog a b (connect a b (ps w ω a) (ps w ω b)).1)) sim) := by
  rw [prefixes_private_iff a b supported real ps q tape fixed idle ε]
  constructor
  · rintro ⟨sim,close⟩
    let keep := fun z : T × List (L × V) => (z.1,compactLog a b z.2)
    refine ⟨sim.map keep,fun w hw => ?_⟩
    simpa only [PMF.map_comp,Function.comp_def,keep] using (close w hw).map keep
  · rintro ⟨sim,close⟩
    let read := fun z : T × Nat × List V => (z.1,recover a b (q z.1) (readDelivery a b z.2))
    refine ⟨sim.map read,fun w hw => ?_⟩
    simpa only [PMF.map_comp,Function.comp_def,read,← fixed w,recover_compactLog] using
      (close w hw).map read

end Verity.Endpoint
