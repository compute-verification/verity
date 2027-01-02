module

public import security.Definitions.Argument

/-! Facts about the properties of an argument that hold for every
    construction. They read no protocol and no execution model.

    Completeness pulls back along a witness map. Knowledge soundness pushes
    forward along one: a construction proves it once, for the relation its
    extractor reaches, and reads every other relation through
    `KnowledgeSound.map`, within the same bound and with the same reruns.
    It also moves to any other execution whose transcripts read back as
    the first one's (`KnowledgeSound.execution`). -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Security

namespace Extractor
variable {C T W W' : Type}

/-- The extractor with its answer read through `g`. -/
def mapOutput (g : Option W → Option W') : Extractor C T W → Extractor C T W'
  | output w => output (g w)
  | rerun c next => rerun c fun t => (next t).mapOutput g

theorem extract_mapOutput (oracle : C → T) (g : Option W → Option W') :
    ∀ E : Extractor C T W, (E.mapOutput g).extract oracle = g (E.extract oracle)
  | output _ => rfl
  | rerun c next => extract_mapOutput oracle g (next (oracle c))

theorem reruns_mapOutput (oracle : C → T) (g : Option W → Option W') :
    ∀ E : Extractor C T W, (E.mapOutput g).reruns oracle = E.reruns oracle
  | output _ => rfl
  | rerun c next => congrArg (· + 1) (reruns_mapOutput oracle g (next (oracle c)))

/-- Translate an adaptive extractor's queries. The local reader still
knows which challenge was chosen, even if different choices have the
same encoding. The peer sees only the encoded challenge. -/
def mapQueries {B U : Type} (send : C → B) (read : C → U → T) :
    Extractor C T W → Extractor B U W
  | output w => output w
  | rerun c next => rerun (send c) fun u => (next (read c u)).mapQueries send read

theorem mapQueries_run {B U : Type} (oracle : B → U) (send : C → B) (read : C → U → T)
    (E : Extractor C T W) :
    let play := fun c => read c (oracle (send c))
    (E.mapQueries send read).extract oracle = E.extract play ∧
    (E.mapQueries send read).reruns oracle = E.reruns play := by
  induction E with
  | output => exact ⟨rfl, rfl⟩
  | rerun c next ih =>
    have step := ih (read c (oracle (send c)))
    exact ⟨step.1, congrArg (· + 1) step.2⟩

/-- Read each transcript through `f`, with unchanged challenges. -/
def comap {T' : Type} (f : T' → T) (E : Extractor C T W) : Extractor C T' W :=
  E.mapQueries id (fun _ => f)

theorem extract_comap {T' : Type} (oracle : C → T') (f : T' → T) (E : Extractor C T W) :
    (E.comap f).extract oracle = E.extract fun c => f (oracle c) :=
  (mapQueries_run oracle id (fun _ => f) E).1

theorem reruns_comap {T' : Type} (oracle : C → T') (f : T' → T) (E : Extractor C T W) :
    (E.comap f).reruns oracle = E.reruns fun c => f (oracle c) :=
  (mapQueries_run oracle id (fun _ => f) E).2

/-- Query order matters, even if two challenges are equal. -/
theorem extract_rerunAll (oracle : C → T) : ∀ (seed : List C) (answer : List T → Option W),
    (rerunAll seed answer).extract oracle = answer (seed.map oracle)
  | [], _ => rfl
  | c :: cs, answer => by
    rw [rerunAll,extract,extract_rerunAll]
    rfl

theorem reruns_rerunAll (oracle : C → T) : ∀ (seed : List C) (answer : List T → Option W),
    (rerunAll seed answer).reruns oracle = seed.length
  | [], _ => rfl
  | c :: cs, answer => by rw [rerunAll,reruns,reruns_rerunAll,List.length_cons]

theorem mapOutput_rerunAll (f : Option W → Option W') :
    ∀ (seed : List C) (answer : List T → Option W),
      (rerunAll seed answer).mapOutput f = rerunAll seed (f ∘ answer)
  | [], _ => rfl
  | c :: cs, answer => by
    simp only [rerunAll,mapOutput]
    exact congrArg (rerun c) (funext fun t => mapOutput_rerunAll f cs (fun ts => answer (t :: ts)))

theorem comap_rerunAll {U : Type} (read : U → T) :
    ∀ (seed : List C) (answer : List T → Option W),
      (rerunAll seed answer).comap read = rerunAll seed (answer ∘ List.map read)
  | [], _ => rfl
  | c :: cs, answer => by
    simp only [rerunAll, comap, mapQueries, id_eq]
    exact congrArg (rerun c) (funext fun t => comap_rerunAll read cs (fun ts => answer (read t :: ts)))

/-- Run the fallback only if the first extractor returned no witness. -/
def orElse : Extractor C T W → Extractor C T W → Extractor C T W
  | .output none, fallback => fallback
  | .output (some w), _ => .output (some w)
  | .rerun c next, fallback => .rerun c fun t => (next t).orElse fallback

theorem orElse_run (oracle : C → T) (first fallback : Extractor C T W) :
    let e := first.orElse fallback
    e.extract oracle = (first.extract oracle).or (fallback.extract oracle) ∧
    e.reruns oracle = first.reruns oracle +
      if first.extract oracle = none then fallback.reruns oracle else 0 := by
  induction first with
  | output w => cases w <;> simp [orElse,extract,reruns]
  | rerun c next ih =>
    dsimp only [orElse,extract,reruns]
    rw [(ih (oracle c)).1,(ih (oracle c)).2,Nat.add_right_comm]
    exact ⟨rfl,rfl⟩

/-- Try independent or correlated seeds in order until one returns a witness. -/
def retry {S : Type} (attempt : S → Extractor C T W) (seeds : List S) : Extractor C T W :=
  seeds.foldr (fun s rest => (attempt s).orElse rest) (.output none)

theorem extract_retry {S : Type} (attempt : S → Extractor C T W) (oracle : C → T) (seeds : List S) :
    (retry attempt seeds).extract oracle = seeds.findSome? fun s => (attempt s).extract oracle := by
  induction seeds with
  | nil => rfl
  | cons s seeds ih =>
    change ((attempt s).orElse (retry attempt seeds)).extract oracle = _
    rw [(orElse_run oracle _ _).1,ih,List.findSome?_cons]
    cases (attempt s).extract oracle <;> rfl

theorem reruns_retry_le {S : Type} (attempt : S → Extractor C T W) (oracle : C → T) (seeds : List S) :
    (retry attempt seeds).reruns oracle ≤ (seeds.map fun s => (attempt s).reruns oracle).sum := by
  induction seeds with
  | nil => exact Nat.le_refl _
  | cons s seeds ih =>
    change ((attempt s).orElse (retry attempt seeds)).reruns oracle ≤ _
    rw [(orElse_run oracle _ _).2,List.map_cons,List.sum_cons]
    exact Nat.add_le_add_left (by split <;> first | exact ih | exact Nat.zero_le _) _

end Extractor

namespace QueriesSeed
variable {X C T W : Type} {E : X → List C → Extractor C T W}

theorem count (h : QueriesSeed E) (x : X) (seed : List C) (oracle : C → T) :
    (E x seed).reruns oracle = seed.length := by
  obtain ⟨answer,eq⟩ := h x seed
  rw [eq,Extractor.reruns_rerunAll]

theorem congr (h : QueriesSeed E) (x : X) (seed : List C) (f g : C → T)
    (agree : ∀ c ∈ seed, f c = g c) :
    (E x seed).extract f = (E x seed).extract g := by
  obtain ⟨answer,eq⟩ := h x seed
  rw [eq,Extractor.extract_rerunAll,Extractor.extract_rerunAll,List.map_congr_left agree]

theorem mapOutput {U : Type} (h : QueriesSeed E) (decode : X → Option W → Option U) :
    QueriesSeed fun x seed => (E x seed).mapOutput (decode x) := by
  intro x seed
  obtain ⟨answer,eq⟩ := h x seed
  exact ⟨_,(congrArg (Extractor.mapOutput (decode x)) eq).trans (Extractor.mapOutput_rerunAll (decode x) seed answer)⟩

theorem comap {U : Type} (h : QueriesSeed E) (read : U → T) :
    QueriesSeed fun x seed => (E x seed).comap read := by
  intro x seed
  obtain ⟨answer,eq⟩ := h x seed
  exact ⟨_,(congrArg (Extractor.comap read) eq).trans (Extractor.comap_rerunAll read seed answer)⟩

end QueriesSeed

namespace UsesDecoder
variable {X C T W : Type} {E : X → List C → Extractor C T W} {decode : X → List T → Option W}

theorem queriesSeed (h : UsesDecoder decode E) : QueriesSeed E :=
  fun x seed => ⟨_, h x seed⟩

theorem comap {U : Type} (h : UsesDecoder decode E) (read : U → T) :
    UsesDecoder (fun x => decode x ∘ List.map read) (fun x seed => (E x seed).comap read) :=
  fun x seed => (congrArg (Extractor.comap read) (h x seed)).trans (Extractor.comap_rerunAll read seed _)

end UsesDecoder

universe u
variable {Statement Witness Witness' Verifier Coins Seed Transcript : Type} {Prover : Type u}

/-- A fixed-statement proof suffices when it names the same extractor at
each statement. The resource requirement applies once to the whole family.
This matters when a proof specializes the type of statements to Unit. -/
theorem KnowledgeSound.uniform_iff (relation : Statement → Witness → Prop)
    (verifier : Coins → Verifier) (run : Prover → Verifier → Statement → Transcript)
    (accepts : Statement → Transcript → Prop)
    (efficient : (Statement → Seed → Extractor Coins Transcript Witness) → Prop)
    (within : Prover → Statement → (Coins × Seed → Prop) → Prop) :
    KnowledgeSound relation verifier run accepts efficient within ↔
      ∃ E, efficient E ∧ ∀ x, KnowledgeSound (Statement := Unit)
        (fun _ => relation x) verifier (fun P V _ => run P V x) (fun _ => accepts x)
        (fun localE => localE = fun _ => E x) (fun P _ => within P x) := by
  constructor
  · rintro ⟨E, cost, bound⟩
    exact ⟨E, cost, fun x => ⟨_, rfl, fun P _ => bound P x⟩⟩
  · rintro ⟨E, cost, each⟩
    refine ⟨E, cost, fun P x => ?_⟩
    obtain ⟨_, rfl, bound⟩ := each x
    exact bound P ()

/-- If the resource requirement permits every statement-dependent answer
that ignores the prover, the guarantee reduces to soundness on false statements.
The only condition on the error budget is that it allows the empty event. -/
theorem KnowledgeSound.ignoring_iff (relation : Statement → Witness → Prop)
    (verifier : Coins → Verifier) (run : Prover → Verifier → Statement → Transcript)
    (accepts : Statement → Transcript → Prop)
    (allowed : (Statement → Seed → Extractor Coins Transcript Witness) → Prop)
    (within : Prover → Statement → (Coins × Seed → Prop) → Prop)
    (empty : ∀ P x, within P x (fun _ => False))
    (permit : ∀ f : Statement → Option Witness, ∃ E, allowed E ∧
      ∀ x seed oracle, (E x seed).extract oracle = f x) :
    KnowledgeSound relation verifier run accepts allowed within ↔
      ∀ P x, (¬ ∃ w, relation x w) →
        within P x (fun r => accepts x (run P (verifier r.1) x)) := by
  classical
  constructor
  · rintro ⟨E, _, bound⟩ P x noWitness
    have none (o : Option Witness) : ¬ ∃ w, o = some w ∧ relation x w := by
      rintro ⟨w, _, h⟩
      exact noWitness ⟨w, h⟩
    simpa only [Sound, none, not_false_eq_true, and_true] using bound P x
  · intro bound
    let pick (x : Statement) := if h : ∃ w, relation x w then some h.choose else none
    obtain ⟨E, good, out⟩ := permit pick
    refine ⟨E, good, ?_⟩
    intro P x
    by_cases h : ∃ w, relation x w
    · have ok : ∃ w, pick x = some w ∧ relation x w :=
        ⟨h.choose, by simp [pick, h], h.choose_spec⟩
      simpa only [Sound, out, ok, not_true_eq_false, and_false] using empty P x
    · simpa [Sound, out, pick, h] using bound P x h

/-- The bound must survive shrinking the event (`hmono`), and the
    efficiency notion must accept the mapped extractor (`heff`). -/
theorem KnowledgeSound.map {relation : Statement → Witness → Prop}
    {relation' : Statement → Witness' → Prop} {verifier : Coins → Verifier}
    {run : Prover → Verifier → Statement → Transcript}
    {accepts : Statement → Transcript → Prop}
    {efficient : (Statement → Seed → Extractor Coins Transcript Witness) → Prop}
    {efficient' : (Statement → Seed → Extractor Coins Transcript Witness') → Prop}
    {within : Prover → Statement → (Coins × Seed → Prop) → Prop}
    (g : Statement → Witness → Option Witness')
    (hg : ∀ x w, relation x w → ∃ w', g x w = some w' ∧ relation' x w')
    (heff : ∀ E, efficient E → efficient' fun x s => (E x s).mapOutput (·.bind (g x)))
    (hmono : ∀ P x (ev ev' : Coins × Seed → Prop), (∀ r, ev' r → ev r) →
      within P x ev → within P x ev')
    (h : KnowledgeSound relation verifier run accepts efficient within) :
    KnowledgeSound relation' verifier run accepts efficient' within := by
  obtain ⟨E, hE, hs⟩ := h
  refine ⟨_, heff E hE, fun P x => hmono P x _ _ (fun r hr => ⟨hr.1, ?_⟩) (hs P x)⟩
  intro ⟨w, hw, hR⟩
  obtain ⟨w', hw', hR'⟩ := hg x w hR
  have hw : Extractor.extract (fun c => run P (verifier c) x) (E x r.2) = some w := hw
  refine hr.2 ⟨w', ?_, hR'⟩
  show Extractor.extract _ ((E x r.2).mapOutput _) = some w'
  rw [Extractor.extract_mapOutput, hw]
  exact hw'

/-- Knowledge soundness at another execution of the same argument: one
    whose transcript, read through `f`, is the first execution's against
    the prover `φ P`, and which accepts when that one does. The extractor
    reads its reruns through `f`. -/
theorem KnowledgeSound.execution.{v} {Prover' : Type v} {Transcript' : Type}
    {relation : Statement → Witness → Prop} {verifier : Coins → Verifier}
    {run : Prover → Verifier → Statement → Transcript} {accepts : Statement → Transcript → Prop}
    {efficient : (Statement → Seed → Extractor Coins Transcript Witness) → Prop}
    {within : Prover → Statement → (Coins × Seed → Prop) → Prop}
    (φ : Prover' → Prover) (f : Transcript' → Transcript)
    {run' : Prover' → Verifier → Statement → Transcript'} {accepts' : Statement → Transcript' → Prop}
    {efficient' : (Statement → Seed → Extractor Coins Transcript' Witness) → Prop}
    (hrun : ∀ P V x, f (run' P V x) = run (φ P) V x)
    (hacc : ∀ P V x, accepts' x (run' P V x) ↔ accepts x (run (φ P) V x))
    (heff : ∀ E, efficient E → efficient' fun x s => (E x s).comap f)
    (h : KnowledgeSound relation verifier run accepts efficient within) :
    KnowledgeSound relation verifier run' accepts' efficient' fun P => within (φ P) := by
  obtain ⟨E, hE, hs⟩ := h
  refine ⟨_, heff E hE, fun P x => ?_⟩
  unfold Sound
  simp only [hacc, hrun, Extractor.extract_comap]
  exact hs (φ P) x

/-- A prescribed query list alone cannot force the extractor to use its
replies. With no restriction on the decoder, a witness can be chosen from
the statement alone. In that case only false statements constrain the bound. -/
theorem KnowledgeSound.queriesSeed_iff_sound (relation : Statement → Witness → Prop)
    (verifier : Coins → Verifier) (run : Prover → Verifier → Statement → Transcript)
    (accepts : Statement → Transcript → Prop)
    (within : Prover → Statement → (Coins × List Coins → Prop) → Prop)
    (empty : ∀ P x, within P x (fun _ => False)) :
    KnowledgeSound relation verifier run accepts QueriesSeed within ↔
      ∀ P x, (¬ ∃ w, relation x w) →
        within P x (fun r => accepts x (run P (verifier r.1) x)) := by
  apply KnowledgeSound.ignoring_iff _ _ _ _ _ _ empty
  intro f
  refine ⟨fun x seed => Extractor.rerunAll seed (fun _ => f x), fun _ _ => ⟨_,rfl⟩, ?_⟩
  intro x seed oracle
  rw [Extractor.extract_rerunAll]

/-- With a specified decoder, the entire extraction claim is a bound
on that function applied to the recorded replies, for every prover. -/
theorem KnowledgeSound.usesDecoder_iff {relation : Statement → Witness → Prop}
    {verifier : Coins → Verifier} {run : Prover → Verifier → Statement → Transcript}
    {accepts : Statement → Transcript → Prop} {decode : Statement → List Transcript → Option Witness}
    {within : Prover → Statement → (Coins × List Coins → Prop) → Prop} :
    KnowledgeSound relation verifier run accepts (UsesDecoder decode) within ↔
      ∀ p x, within p x fun r => accepts x (run p (verifier r.1) x) ∧
        ¬ ∃ w, decode x (r.2.map fun c => run p (verifier c) x) = some w ∧ relation x w := by
  constructor
  · rintro ⟨E, uses, sound⟩ p x
    simpa only [Sound, uses x, Extractor.extract_rerunAll] using sound p x
  · intro sound
    refine ⟨fun x seed => Extractor.rerunAll seed (decode x), fun _ _ => rfl, fun p x => ?_⟩
    simpa only [Sound, Extractor.extract_rerunAll] using sound p x

/-- Replaying the same transcript on supported challenges preserves the
extractor itself. The bound may depend on the prover and change presentation,
provided it transfers events that agree on supported trials. -/
theorem KnowledgeSound.replay {P : Type _} (valid : Coins → Prop) (strategy : P → Prover)
    {play : Prover → Coins → Statement → Transcript} {record : P → Coins → Statement → Transcript}
    {relation : Statement → Witness → Prop} {accepts : Statement → Transcript → Prop}
    {within : Prover → Statement → (Coins × List Coins → Prop) → Prop}
    {bound : P → Statement → (Coins × List Coins → Prop) → Prop}
    {decode : Statement → List Transcript → Option Witness}
    (same : ∀ p c x, valid c → record p c x = play (strategy p) c x)
    (localBound : ∀ p x bad bad', (∀ r : Coins × List Coins, valid r.1 → (∀ c ∈ r.2, valid c) →
      (bad r ↔ bad' r)) → within (strategy p) x bad → bound p x bad')
    (h : KnowledgeSound relation id play accepts (UsesDecoder decode) within) :
    KnowledgeSound relation id record accepts (UsesDecoder decode) bound := by
  obtain ⟨E,q,sound⟩ := h
  refine ⟨E,q,fun p x => localBound p x _ _ ?_ (sound (strategy p) x)⟩
  intro r hc hs
  have reruns := q.queriesSeed.congr x r.2 (fun c => record p c x) (fun c => play (strategy p) c x)
    (fun c h => same p c x (hs c h))
  simp only [id_eq,same p r.1 x hc,reruns]

/-- The query restriction is pointwise in the public statement. Choosing
an answer function for each statement gives no uniform time bound. -/
theorem KnowledgeSound.queriesSeed_family (relation : Statement → Witness → Prop)
    (verifier : Coins → Verifier) (run : Prover → Verifier → Statement → Transcript)
    (check : Statement → Transcript → Prop)
    (within : Prover → Statement → (Coins × List Coins → Prop) → Prop) :
    KnowledgeSound relation verifier run check QueriesSeed within ↔
      ∀ x, KnowledgeSound (Statement := Unit) (fun _ => relation x) verifier
        (fun p v _ => run p v x) (fun _ => check x) QueriesSeed (fun p _ => within p x) := by
  constructor
  · rintro ⟨e,queries,sound⟩ x
    exact ⟨fun _ => e x,fun _ => queries x,fun p _ => sound p x⟩
  · intro h
    exact ⟨fun x => (h x).choose (),fun x => (h x).choose_spec.1 (),
      fun p x => (h x).choose_spec.2 p ()⟩

/-- The decoder changes only by reading the new transcripts. It needs
no inverse on the challenge space, even for a lossy encoding, provided
every supported run and every supported rerun can be read back. -/
theorem KnowledgeSound.encodeChallenges {B U : Type}
    (valid : Coins → Prop) (write : Coins → B) (restore : U → Transcript)
    {play : Prover → Coins → Statement → Transcript} {record : Prover → B → Statement → U}
    {relation : Statement → Witness → Prop} {decode : Statement → List Transcript → Option Witness}
    {accepts : Statement → Transcript → Prop} {check : Statement → U → Prop}
    {within : Prover → Statement → (Coins × List Coins → Prop) → Prop}
    (replay : ∀ p c x, valid c → restore (record p (write c) x) = play p c x)
    (verdict : ∀ p c x, valid c → (check x (record p (write c) x) ↔ accepts x (play p c x)))
    (localBound : ∀ p x bad bad', (∀ r : Coins × List Coins, valid r.1 → (∀ c ∈ r.2, valid c) →
      (bad r ↔ bad' r)) → within p x bad → within p x bad')
    (h : KnowledgeSound relation id play accepts (UsesDecoder decode) within) :
    KnowledgeSound relation id record check (UsesDecoder fun x => decode x ∘ List.map restore)
      (fun p x bad => within p x (fun r => bad (Prod.map write (List.map write) r))) := by
  rw [usesDecoder_iff] at h ⊢
  intro p x
  refine localBound p x _ _ ?_ (h p x)
  intro r hc hs
  have replies : ((r.2.map write).map fun b => record p b x).map restore =
      r.2.map fun c => play p c x := by
    rw [List.map_map,List.map_map]
    exact List.map_congr_left fun c h => replay p c x (hs c h)
  simp only [Prod.map,id_eq,Function.comp_apply,verdict p r.1 x hc,replies]

/-- Completeness at another execution whose acceptance reads back as the
    first one's on the honest prover's run. -/
theorem Complete.execution {Prover' : Type u} {Transcript' Tape : Type}
    {relation : Statement → Witness → Prop} {honest : Statement → Witness → Tape → Prover}
    {verifier : Coins → Verifier} {run : Prover → Verifier → Statement → Transcript}
    {accepts : Statement → Transcript → Prop}
    {within : Statement → Witness → (Tape × Coins → Prop) → Prop}
    {honest' : Statement → Witness → Tape → Prover'} {run' : Prover' → Verifier → Statement → Transcript'}
    {accepts' : Statement → Transcript' → Prop}
    (same : ∀ x w ρ V, accepts' x (run' (honest' x w ρ) V x) ↔ accepts x (run (honest x w ρ) V x))
    (h : Complete relation honest verifier run accepts within) :
    Complete relation honest' verifier run' accepts' within := by
  intro x w rel
  have event : (fun r : Tape × Coins => ¬accepts' x (run' (honest' x w r.1) (verifier r.2) x)) =
      fun r => ¬accepts x (run (honest x w r.1) (verifier r.2) x) := by
    funext r
    rw [same]
  exact event ▸ h x w rel

/-- Transfer a simulator along a public observation of its output.
The observation can depend on the auditor and the public input. Both
the cost and the comparison are charged after applying it. -/
theorem Simulated.execution {Auditor Public Secret V W : Type} {Dist : Type → Type}
    {real : Auditor → Public → Secret → Dist V} {target : Auditor → Public → Secret → Dist W}
    {supported : Public → Secret → Prop}
    {efficient : (Public → Dist V) → Prop} {close : Dist V → Dist V → Prop}
    {cost : (Public → Dist W) → Prop} {compareView : Dist W → Dist W → Prop}
    (h : Simulated real supported efficient close)
    (read : Auditor → Public → Dist V → Dist W)
    (same : ∀ a x w, supported x w → target a x w = read a x (real a x w))
    (stable : ∀ a x p q, close p q → compareView (read a x p) (read a x q))
    (cheap : ∀ a sim, efficient sim → cost fun x => read a x (sim x)) :
    Simulated target supported cost compareView := by
  intro a
  obtain ⟨sim,eff,cl⟩ := h a
  refine ⟨_,cheap a sim eff,fun x w ok => ?_⟩
  rw [same a x w ok]
  exact stable a x _ _ (cl x w ok)

/-- Special honest-verifier zero knowledge at another execution of the
    same argument: one whose transcript on the honest prover is the first
    execution's read through `g`. The simulator's output is read through
    `g` too, and closeness must survive that. -/
theorem SHVZK.execution.{v} {Dist : Type → Type} [Functor Dist] [LawfulFunctor Dist] {Prover' : Type v}
    {Transcript' Tape : Type} {relation : Statement → Witness → Prop} {honest : Statement → Witness → Tape → Prover}
    {verifier : Coins → Verifier} {run : Prover → Verifier → Statement → Transcript} {tape : Dist Tape}
    {efficient : (Statement × Coins → Dist Transcript) → Prop} {close : Dist Transcript → Dist Transcript → Prop}
    {honest' : Statement → Witness → Tape → Prover'} {run' : Prover' → Verifier → Statement → Transcript'}
    {efficient' : (Statement × Coins → Dist Transcript') → Prop}
    {close' : Dist Transcript' → Dist Transcript' → Prop} (g : Transcript → Transcript')
    (same : ∀ x w ρ V, run' (honest' x w ρ) V x = g (run (honest x w ρ) V x))
    (hclose : ∀ a b, close a b → close' (g <$> a) (g <$> b))
    (heff : ∀ sim, efficient sim → efficient' fun u => g <$> sim u)
    (h : SHVZK relation honest verifier run tape efficient close) :
    SHVZK relation honest' verifier run' tape efficient' close' := by
  unfold SHVZK at h ⊢
  refine h.execution (fun _ _ p => g <$> p) ?_ (fun _ _ => hclose) (fun _ => heff)
  intro _ u w _
  rw [← comp_map]
  exact congrArg (· <$> tape) (funext fun ρ => same u.1 w ρ (verifier u.2))

end Verity.Security
