module

public import Proofs.Constructions.EndpointPrefix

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
observed. The auditor's program determines which sender to try. -/
def recover : Endpoint L V Y → (List L → L → Option V) → List (L × V)
  | .done _, _ => []
  | .send _ _ q, peek =>
    match peek [] b with
    | none => []
    | some v => (b,v) :: recover q (fun ss => peek (b :: ss))
  | .recv _ k, peek =>
    match peek [] a with
    | none => []
    | some v => (a,v) :: recover (k v) (fun ss => peek (a :: ss))

private def probe (log : List (L × V)) (ss : List L) (l : L) :=
  ((permitted (ss ++ [l]) (fun _ => true) (log.map (between a b)))[ss.length]?).map Delivery.value

private theorem probe_cons (s : L) (v : V) (log : List (L × V)) :
    (fun ss => probe a b ((s,v) :: log) (s :: ss)) = probe a b log := by
  funext ss l
  simp [probe,permitted,between]

private theorem recover_probe (p : Endpoint L V X) (q : Endpoint L V Y) :
    recover a b q (probe a b (connect a b p q).1) = (connect a b p q).1 := by
  have first (s : L) (v : V) (log : List (L × V)) :
      probe a b ((s,v) :: log) [] s = some v := by simp [probe,permitted,between]
  induction q generalizing p with
  | done => cases p <;> rfl
  | send t v q ih =>
    cases p <;> simp only [connect] <;> try rfl
    split
    · rw [recover,first,probe_cons]
      exact congrArg ((b,v) :: ·) (ih _)
    · rfl
  | recv s k ih =>
    cases p <;> simp only [connect] <;> try rfl
    split
    · rw [recover,first,probe_cons]
      exact congrArg (_ :: ·) (ih _ _)
    · rfl

variable {A : L → Type}

theorem recover_prefix (net : ∀ l, Endpoint L V (A l))
    (idle : ∀ l, l ≠ a → l ≠ b → ∃ x, net l = .done x) :
    recover a b (net b) (fun ss l =>
      ((executePrefix net (ss ++ [l]) (fun _ => true)).1[ss.length]?).map Delivery.value) =
        (connect a b (net a) (net b)).1 := by
  simp only [executePrefix_pair idle]
  exact recover_probe a b _ _

open Game
open scoped ENNReal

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
    (∃ sim : PMF (T × (List L → (Delivery L V → Bool) →
        List (Delivery L V) × Option (Endpoint L V (A b)))),
      ∀ w, supported w → StatClose ε ((real w).map fun ω =>
        (tape ω, fun ss guard =>
          let r := executePrefix (ps w ω) ss guard
          (r.1,some (r.2 b)))) sim) ↔
    (∃ sim : PMF (T × List (L × V)), ∀ w, supported w →
      StatClose ε ((real w).map fun ω =>
        (tape ω,(connect a b (ps w ω a) (ps w ω b)).1)) sim) := by
  constructor
  · rintro ⟨sim,close⟩
    let read := fun (x : T × (List L → (Delivery L V → Bool) →
        List (Delivery L V) × Option (Endpoint L V (A b)))) =>
      (x.1,recover a b (q x.1) (fun ss l =>
        ((x.2 (ss ++ [l]) (fun _ => true)).1[ss.length]?).map Delivery.value))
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

end Verity.Endpoint
