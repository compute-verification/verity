import security.Definitions.Protocols.Sampled

/-! What SPOT over a base argument preserves. -/
set_option autoImplicit false
namespace Verity.Security.Sampled
universe u
variable {X W C₁ S₁ C₂ S₂ J Statement Witness V Coins T Tape Tape₁ Tape₂ : Type} {P : Type u}

private theorem mem_zip_map {A B : Type} (f : A → B) (l : List A) (p : A × B) :
    p ∈ l.zip (l.map f) ↔ ∃ a ∈ l, p = (a, f a) := by
  induction l with
  | nil => simp
  | cons a l ih =>
    simp only [List.map_cons, List.zip_cons_cons, List.mem_cons, ih]
    constructor
    · rintro (rfl | ⟨c, hc, rfl⟩)
      · exact ⟨a, .inl rfl, rfl⟩
      · exact ⟨c, .inr hc, rfl⟩
    · rintro ⟨c, rfl | hc, rfl⟩
      · exact .inl rfl
      · exact .inr ⟨c, hc, rfl⟩

/-- SPOT accepts a run exactly when the base verifier accepts each
    selected statement from the base prover fixed for it. -/
theorem accepts_run (d : Design X C₁ S₁ C₂ S₂ J Statement) (base : P → V → Statement → T)
    (ok : Statement → T → Prop) (p : Prover C₁ S₁ C₂ S₂ J P) (v : S₁ × S₂ × V) (x : X) :
    accepts d ok x (run d base p v x) ↔ ∀ j ∈ d.selected x v.1 v.2.1,
      ok (d.statement x p.first v.1 (p.second v.1) v.2.1 j)
        (base (p.base v.1 v.2.1 j) v.2.2 (d.statement x p.first v.1 (p.second v.1) v.2.1 j)) := by
  simp only [accepts, run, List.length_map, true_and, mem_zip_map]
  exact ⟨fun h j hj => h _ ⟨j, hj, rfl⟩, fun h _ ⟨j, hj, eq⟩ => eq ▸ h j hj⟩

/-! ## Zero knowledge

    The verifier's view of a run is the transcript: both stages of
    commitments, its own two samples and each selected statement's base
    transcript. The honest prover's private input and randomness are never
    messages. -/

variable {Dist : Type → Type} [Monad Dist] [LawfulMonad Dist]

private theorem zipWith_map {A B C : Type} (f : A → B → C) (g : A → B) (l : List A) :
    List.zipWith f l (l.map g) = l.map fun a => f a (g a) := by
  induction l with
  | nil => rfl
  | cons a l ih => simp [ih]

/-- Independent draws, one for each element, read through a function of
    the element. -/
private theorem mapM_zipWith {A B C D : Type} (f : A → B → C) (tape : Dist B) (l : List A) (k : List C → Dist D) :
    ((l.mapM fun _ => tape) >>= fun ts => k (List.zipWith f l ts)) = (l.mapM fun a => f a <$> tape) >>= k := by
  induction l generalizing k with
  | nil => simp
  | cons a l ih =>
    simp only [List.mapM_cons, bind_assoc, pure_bind, List.zipWith_cons_cons, bind_map_left]
    exact bind_congr fun t => ih fun bs => k (f a t :: bs)

/-- Closeness of independent draws adds up over a list. -/
theorem Closeness.mapM (c : Closeness Dist) {A B : Type} {e : Nat} (l : List A) (f g : A → Dist B)
    (each : ∀ a ∈ l, c.close e (f a) (g a)) : c.close (l.length * e) (l.mapM f) (l.mapM g) := by
  induction l with
  | nil =>
    simp only [List.mapM_nil, List.length_nil, Nat.zero_mul]
    exact c.refl _
  | cons a l ih =>
    rw [List.mapM_cons, List.mapM_cons, List.length_cons, Nat.succ_mul, Nat.add_comm]
    exact c.bind (each a List.mem_cons_self) fun b =>
      c.mono (Nat.le_of_eq (Nat.add_zero _)) (c.bind (ih fun a h => each a (List.mem_cons_of_mem _ h))
        fun bs => c.refl (pure (b :: bs)))

/-- The view against a chooser of the samples and of the base verifier,
    once the base transcripts are simulated: only the commitments still
    depend on the private input. Every other theorem here is this one read
    at a class of verifiers.

    The base argument enters through `closeB` alone: for each key, a
    simulator close to the honest base prover's transcripts against the
    base verifier of that key. With the honest base verifier the key is
    its coins and `closeB` is `SHVZK`. A base argument that is zero
    knowledge against every base verifier takes the verifier itself as the
    key, which the chooser may pick from both stages of commitments. -/
theorem opened (c : Closeness Dist) {εB n : Nat} {Key : Type}
    {relation : Statement → Witness → Prop} {honest : Statement → Witness → Tape → P}
    {verifierOf : Key → V} {baseRun : P → V → Statement → T} {tape : Dist Tape}
    {simB : Statement × Key → Dist T}
    (closeB : ∀ s w, relation s w → ∀ key,
      c.close εB ((fun t => baseRun (honest s w t) (verifierOf key) s) <$> tape) (simB (s, key)))
    (d : Design X C₁ S₁ C₂ S₂ J Statement) (h : Honest X W Tape₁ S₁ Tape₂ S₂ C₁ C₂ J Witness) {x : X} {w : W}
    (related : ∀ ρ₁ s₁ ρ₂ s₂, ∀ j ∈ d.selected x s₁ s₂,
      relation (d.statement x (h.first x w ρ₁) s₁ (h.second x w ρ₁ s₁ ρ₂) s₂ j) (h.witness x w ρ₁ s₁ ρ₂ s₂ j))
    (few : ∀ s₁ s₂, (d.selected x s₁ s₂).length ≤ n)
    (first : C₁ → S₁) (second : C₁ → C₂ → S₂) (key : C₁ → C₂ → Key)
    {stages : Dist (Tape₁ × Tape₂)} {tapes : Dist (Tape₁ × Tape₂ × (J → Tape))}
    (independent : Independent tapes stages tape fun a =>
      d.selected x (first (h.commitments x w first a).1)
        (second (h.commitments x w first a).1 (h.commitments x w first a).2)) :
    c.close (n * εB)
      ((fun ρ => play d baseRun (h.prover d honest x w ρ)
        ⟨first, second, fun c₁ c₂ => verifierOf (key c₁ c₂)⟩ x) <$> tapes)
      (stages >>= fun a => extend d simB
        (x, first (h.commitments x w first a).1,
          second (h.commitments x w first a).1 (h.commitments x w first a).2,
          key (h.commitments x w first a).1 (h.commitments x w first a).2)
        (h.commitments x w first a)) := by
  -- The honest prover's messages and the samples chosen on the randomness a of both stages.
  let commitments (a : Tape₁ × Tape₂) : C₁ × C₂ := h.commitments x w first a
  let s₁ (a : Tape₁ × Tape₂) : S₁ := first (commitments a).1
  let s₂ (a : Tape₁ × Tape₂) : S₂ := second (commitments a).1 (commitments a).2
  let statement (a : Tape₁ × Tape₂) (j : J) := d.statement x (commitments a).1 (s₁ a) (commitments a).2 (s₂ a) j
  let proof (a : Tape₁ × Tape₂) (j : J) (t : Tape) :=
    baseRun (honest (statement a j) (h.witness x w a.1 (s₁ a) a.2 (s₂ a) j) t)
      (verifierOf (key (commitments a).1 (commitments a).2)) (statement a j)
  let view (a : Tape₁ × Tape₂) (proofs : List T) : Transcript C₁ S₁ C₂ S₂ T :=
    ⟨(commitments a).1, s₁ a, (commitments a).2, s₂ a, proofs⟩
  have real : (fun ρ => play d baseRun (h.prover d honest x w ρ) ⟨first, second, fun c₁ c₂ => verifierOf (key c₁ c₂)⟩ x) <$> tapes =
      stages >>= fun a => ((d.selected x (s₁ a) (s₂ a)).mapM fun j => proof a j <$> tape) >>= fun proofs =>
        pure (view a proofs) := by
    have shape : (fun ρ : Tape₁ × Tape₂ × (J → Tape) =>
        play d baseRun (h.prover d honest x w ρ) ⟨first, second, fun c₁ c₂ => verifierOf (key c₁ c₂)⟩ x) =
        (fun q : Tape₁ × Tape₂ × List Tape => view (q.1, q.2.1)
          (List.zipWith (proof (q.1, q.2.1)) (d.selected x (s₁ (q.1, q.2.1)) (s₂ (q.1, q.2.1))) q.2.2)) ∘
          fun ρ => (ρ.1, ρ.2.1, (d.selected x (s₁ (ρ.1, ρ.2.1)) (s₂ (ρ.1, ρ.2.1))).map ρ.2.2) := by
      funext ρ
      simp only [Function.comp, zipWith_map]
      rfl
    have draws := independent
    unfold Independent at draws
    rw [shape, comp_map, draws]
    simp only [map_bind, map_pure]
    exact bind_congr fun a => mapM_zipWith (proof a) tape _ fun proofs => pure (view a proofs)
  rw [real]
  exact c.mono (by omega) (c.bind (c.refl stages) fun a => c.mono (Nat.mul_le_mul_right _ (few (s₁ a) (s₂ a)))
    (c.mono (Nat.le_of_eq (Nat.add_zero _)) (c.bind
      (c.mapM (e := εB) _ _ _ fun j hj => closeB _ _ (related a.1 (s₁ a) a.2 (s₂ a) j hj) _)
      fun proofs => c.refl (pure (view a proofs)))))

/-- **What SPOT discloses beyond its commitments.** Over a base argument
    that is special honest-verifier zero knowledge with error εB, the
    view of the honest prover is simulated from the statement, the coins
    and both stages of commitments, with error εB for each selected
    statement. The leakage is the statement, the sampled indices, the base
    coins and the commitments. Nothing is assumed of the commitments. -/
theorem given_commitments (c : Closeness Dist) {εB n : Nat}
    (relation : Statement → Witness → Prop) (honest : Statement → Witness → Tape → P)
    (baseVerifier : Coins → V) (baseRun : P → V → Statement → T) (tape : Dist Tape)
    (efficientB : (Statement × Coins → Dist T) → Prop)
    (base : SHVZK relation honest baseVerifier baseRun tape efficientB (c.close εB))
    (d : Design X C₁ S₁ C₂ S₂ J Statement) (h : Honest X W Tape₁ S₁ Tape₂ S₂ C₁ C₂ J Witness)
    (valid : X → W → Prop)
    (related : ∀ x w, valid x w → ∀ ρ₁ s₁ ρ₂ s₂, ∀ j ∈ d.selected x s₁ s₂,
      relation (d.statement x (h.first x w ρ₁) s₁ (h.second x w ρ₁ s₁ ρ₂) s₂ j) (h.witness x w ρ₁ s₁ ρ₂ s₂ j))
    (few : ∀ x s₁ s₂, (d.selected x s₁ s₂).length ≤ n)
    (stages : Dist (Tape₁ × Tape₂)) (tapes : Dist (Tape₁ × Tape₂ × (J → Tape)))
    (independent : ∀ x s₁ s₂, Independent tapes stages tape fun _ => d.selected x s₁ s₂) :
    Private (Auditor := Unit)
      (fun _ (r : {xw : X × W // valid xw.1 xw.2} × (S₁ × S₂ × Coins)) =>
        (fun ρ => run d baseRun (h.prover d honest r.1.1.1 r.1.1.2 ρ) (verifier baseVerifier r.2) r.1.1.1) <$> tapes)
      (fun _ r => (fun a => ((r.1.1.1, r.2),
        (h.first r.1.1.1 r.1.1.2 a.1, h.second r.1.1.1 r.1.1.2 a.1 r.2.1 a.2))) <$> stages)
      (fun sim => ∃ proofs, efficientB proofs ∧ sim = fun leak => extend d proofs leak.1 leak.2)
      (c.close (n * εB)) := by
  obtain ⟨simB, fastB, closeB⟩ := base ()
  intro _
  refine ⟨_, ⟨simB, fastB, rfl⟩, fun r => ?_⟩
  obtain ⟨⟨⟨x, w⟩, ok⟩, s₁, s₂, coins⟩ := r
  rw [bind_map_left]
  exact opened c (fun s w rel coins => by have := closeB ⟨⟨(s, w), rel⟩, coins⟩; rwa [pure_bind] at this) d h
    (related x w ok) (few x) (fun _ => s₁) (fun _ _ => s₂) (fun _ _ => coins) (independent x s₁ s₂)

/-- **The same against a verifier that chooses its samples.** For each
    way of choosing the first sample from the stage-one commitments and
    the second from both stages, the view is simulated from the statement,
    the base coins and both stages of commitments. The base verifier is
    still the honest one on coins fixed in advance, so this is the first
    step toward zero knowledge against every verifier and no more. -/
theorem given_commitments_adaptive (c : Closeness Dist) {εB n : Nat}
    (relation : Statement → Witness → Prop) (honest : Statement → Witness → Tape → P)
    (baseVerifier : Coins → V) (baseRun : P → V → Statement → T) (tape : Dist Tape)
    (efficientB : (Statement × Coins → Dist T) → Prop)
    (base : SHVZK relation honest baseVerifier baseRun tape efficientB (c.close εB))
    (d : Design X C₁ S₁ C₂ S₂ J Statement) (h : Honest X W Tape₁ S₁ Tape₂ S₂ C₁ C₂ J Witness)
    (valid : X → W → Prop)
    (related : ∀ x w, valid x w → ∀ ρ₁ s₁ ρ₂ s₂, ∀ j ∈ d.selected x s₁ s₂,
      relation (d.statement x (h.first x w ρ₁) s₁ (h.second x w ρ₁ s₁ ρ₂) s₂ j) (h.witness x w ρ₁ s₁ ρ₂ s₂ j))
    (few : ∀ x s₁ s₂, (d.selected x s₁ s₂).length ≤ n)
    (stages : Dist (Tape₁ × Tape₂)) (tapes : Dist (Tape₁ × Tape₂ × (J → Tape)))
    (independent : ∀ selected : Tape₁ × Tape₂ → List J, Independent tapes stages tape selected) :
    Private (Auditor := (C₁ → S₁) × (C₁ → C₂ → S₂))
      (fun v (r : {xw : X × W // valid xw.1 xw.2} × Coins) =>
        (fun ρ => play d baseRun (h.prover d honest r.1.1.1 r.1.1.2 ρ) ⟨v.1, v.2, fun _ _ => baseVerifier r.2⟩ r.1.1.1) <$> tapes)
      (fun v r => (fun a => ((r.1.1.1, r.2), h.commitments r.1.1.1 r.1.1.2 v.1 a)) <$> stages)
      (fun sim => ∃ (v : (C₁ → S₁) × (C₁ → C₂ → S₂)) (proofs : Statement × Coins → Dist T), efficientB proofs ∧
        sim = fun leak => extend d proofs (leak.1.1, v.1 leak.2.1, v.2 leak.2.1 leak.2.2, leak.1.2) leak.2)
      (c.close (n * εB)) := by
  obtain ⟨simB, fastB, closeB⟩ := base ()
  intro v
  refine ⟨_, ⟨v, simB, fastB, rfl⟩, fun r => ?_⟩
  obtain ⟨⟨⟨x, w⟩, ok⟩, coins⟩ := r
  rw [bind_map_left]
  exact opened c (fun s w rel coins => by have := closeB ⟨⟨(s, w), rel⟩, coins⟩; rwa [pure_bind] at this) d h
    (related x w ok) (few x) v.1 v.2 (fun _ _ => coins) (independent _)

/-- **SPOT preserves special honest-verifier zero knowledge.** Over a
    base argument that is special honest-verifier zero knowledge with
    error εB, and with both stages of commitments hiding with error εC
    given the statement and the first sample, SPOT is special
    honest-verifier zero knowledge with error εB for each selected
    statement plus εC. Its simulator is `simulator`, built from the
    commitment simulator and the base simulator: it is given the statement
    and the coins, which fix the sampled indices and the shape of every
    selected statement, and returns a whole transcript. The base tapes of
    the selected statements must be independent draws. -/
theorem shvzk (c : Closeness Dist) {εB εC n : Nat}
    (relation : Statement → Witness → Prop) (honest : Statement → Witness → Tape → P)
    (baseVerifier : Coins → V) (baseRun : P → V → Statement → T) (tape : Dist Tape)
    (efficientB : (Statement × Coins → Dist T) → Prop)
    (base : SHVZK relation honest baseVerifier baseRun tape efficientB (c.close εB))
    (d : Design X C₁ S₁ C₂ S₂ J Statement) (h : Honest X W Tape₁ S₁ Tape₂ S₂ C₁ C₂ J Witness)
    (valid : X → W → Prop)
    (related : ∀ x w, valid x w → ∀ ρ₁ s₁ ρ₂ s₂, ∀ j ∈ d.selected x s₁ s₂,
      relation (d.statement x (h.first x w ρ₁) s₁ (h.second x w ρ₁ s₁ ρ₂) s₂ j) (h.witness x w ρ₁ s₁ ρ₂ s₂ j))
    (few : ∀ x s₁ s₂, (d.selected x s₁ s₂).length ≤ n)
    (stages : Dist (Tape₁ × Tape₂)) (tapes : Dist (Tape₁ × Tape₂ × (J → Tape)))
    (independent : ∀ x s₁ s₂, Independent tapes stages tape fun _ => d.selected x s₁ s₂)
    (efficientC : (X × S₁ → Dist (C₁ × C₂)) → Prop)
    (hides : Hiding (Value := {xw : X × W // valid xw.1 xw.2} × S₁) (fun v => (v.1.1.1, v.2))
      (fun v ρ => (h.first v.1.1.1 v.1.1.2 ρ.1, h.second v.1.1.1 v.1.1.2 ρ.1 v.2 ρ.2)) stages efficientC
      (c.close εC)) :
    SHVZK valid (h.prover d honest) (verifier baseVerifier) (run d baseRun) tapes
      (fun sim => ∃ commitments proofs, efficientC commitments ∧ efficientB proofs ∧
        sim = simulator d commitments proofs)
      (c.close (n * εB + εC)) := by
  obtain ⟨_, ⟨simB, fastB, rfl⟩, closeB⟩ := given_commitments c relation honest baseVerifier baseRun tape efficientB
    base d h valid related few stages tapes independent ()
  obtain ⟨simC, fastC, closeC⟩ := hides ()
  intro _
  refine ⟨simulator d simC simB, ⟨simC, simB, fastC, fastB, rfl⟩, fun r => ?_⟩
  have opened := closeB r
  obtain ⟨⟨⟨x, w⟩, ok⟩, s₁, s₂, coins⟩ := r
  have hidden := c.bind (closeC (⟨(x, w), ok⟩, s₁)) fun cc => c.refl (extend d simB (x, s₁, s₂, coins) cc)
  rw [pure_bind, bind_map_left] at hidden
  rw [bind_map_left] at opened
  rw [pure_bind]
  exact c.trans opened hidden

/-- **Zero knowledge against a verifier that chooses its samples.**
    When both stages of commitments are hiding against the choice of the
    first sample (`Hiding` at `Honest.commitments`, whose simulator is
    given the statement and the way the sample is chosen), the view is
    simulated from the statement and the base coins alone. This is not
    special honest-verifier zero knowledge, whose simulator is handed the
    samples, and not zero knowledge against every verifier: the base
    verifier here is honest on coins fixed in advance. -/
theorem adaptive (c : Closeness Dist) {εB εC n : Nat}
    (relation : Statement → Witness → Prop) (honest : Statement → Witness → Tape → P)
    (baseVerifier : Coins → V) (baseRun : P → V → Statement → T) (tape : Dist Tape)
    (efficientB : (Statement × Coins → Dist T) → Prop)
    (base : SHVZK relation honest baseVerifier baseRun tape efficientB (c.close εB))
    (d : Design X C₁ S₁ C₂ S₂ J Statement) (h : Honest X W Tape₁ S₁ Tape₂ S₂ C₁ C₂ J Witness)
    (valid : X → W → Prop)
    (related : ∀ x w, valid x w → ∀ ρ₁ s₁ ρ₂ s₂, ∀ j ∈ d.selected x s₁ s₂,
      relation (d.statement x (h.first x w ρ₁) s₁ (h.second x w ρ₁ s₁ ρ₂) s₂ j) (h.witness x w ρ₁ s₁ ρ₂ s₂ j))
    (few : ∀ x s₁ s₂, (d.selected x s₁ s₂).length ≤ n)
    (stages : Dist (Tape₁ × Tape₂)) (tapes : Dist (Tape₁ × Tape₂ × (J → Tape)))
    (independent : ∀ selected : Tape₁ × Tape₂ → List J, Independent tapes stages tape selected)
    (efficientC : (X × (C₁ → S₁) → Dist (C₁ × C₂)) → Prop)
    (hides : Hiding (Value := {xw : X × W // valid xw.1 xw.2} × (C₁ → S₁)) (fun v => (v.1.1.1, v.2))
      (fun v ρ => h.commitments v.1.1.1 v.1.1.2 v.2 ρ) stages efficientC (c.close εC)) :
    Private (Auditor := (C₁ → S₁) × (C₁ → C₂ → S₂))
      (fun v (r : {xw : X × W // valid xw.1 xw.2} × Coins) =>
        (fun ρ => play d baseRun (h.prover d honest r.1.1.1 r.1.1.2 ρ) ⟨v.1, v.2, fun _ _ => baseVerifier r.2⟩ r.1.1.1) <$> tapes)
      (fun _ r => pure (r.1.1.1, r.2))
      (fun sim => ∃ (v : (C₁ → S₁) × (C₁ → C₂ → S₂)) (commitments : X × (C₁ → S₁) → Dist (C₁ × C₂))
        (proofs : Statement × Coins → Dist T), efficientC commitments ∧ efficientB proofs ∧
        sim = fun leak => commitments (leak.1, v.1) >>= fun cc =>
          extend d proofs (leak.1, v.1 cc.1, v.2 cc.1 cc.2, leak.2) cc)
      (c.close (n * εB + εC)) := by
  obtain ⟨simC, fastC, closeC⟩ := hides ()
  obtain ⟨simB, fastB, closeB⟩ := base ()
  intro v
  refine ⟨_, ⟨v, simC, simB, fastC, fastB, rfl⟩, fun r => ?_⟩
  obtain ⟨⟨⟨x, w⟩, ok⟩, coins⟩ := r
  have disclosed := opened c (fun s w rel coins => by have := closeB ⟨⟨(s, w), rel⟩, coins⟩; rwa [pure_bind] at this)
    d h (related x w ok) (few x) v.1 v.2 (fun _ _ => coins) (independent _)
  have hidden := c.bind (closeC (⟨(x, w), ok⟩, v.1)) fun cc =>
    c.refl (extend d simB (x, v.1 cc.1, v.2 cc.1 cc.2, coins) cc)
  rw [pure_bind, bind_map_left] at hidden
  rw [pure_bind]
  exact c.trans disclosed hidden

end Verity.Security.Sampled
