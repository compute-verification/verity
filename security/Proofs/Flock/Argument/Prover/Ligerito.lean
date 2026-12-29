import Proofs.Flock.Argument.Prover.Open
import Proofs.Flock.Claims.Complete.Replay.LigeritoProver
import Flock.With.Eq

/-!
# The plain opening is the deployed prover model's

`opening` (`evidence/Constructions/Flock/Prover/OpenSteps.lean`), a pure function of the live coins, is what the deployed
model's Ligerito prover (`FlockComplete.ligeritoP`) returns in the pure session, where the coin of round `k` is the reply
to send `L + k` (`Replay.Lg.cfOf resp L`). The model keeps the tables and the proof's lists in its state (`LigState`) and
the transcript in its monad; `opening` passes one `Front`. `Does` runs a step of the model between two fronts.
-/

set_option autoImplicit false

namespace FlockArgument.Prover

open Flock Transcript
open FlockComplete (PS LP LigState asksS)
open FlockComplete.Replay.Lg (cfOf)
open Verity.Flock.Argument.Prover
open Verity.Flock.Argument.Verifier (lvl remaining positions_size)

/-- The model's state at a front. -/
def stateOf (f : Front) : LigState :=
  ⟨f.word, f.weight, f.sent.messages, f.sent.oods, f.sent.queryNonces, f.sent.consistencyNonces, f.sent.claimNonces⟩

/-- **A step of the model** from the front `f`, `L + k` bodies sent before round `k`, returns `b` and leaves the front
`f'`. -/
def Does (L : ℕ) {β : Type} (y : LP PS β) (f : Front) (b : β) (f' : Front) : Prop :=
  ∀ l : Array Hash.Msg, l.size = L + f.sent.transcript.k → ∃ l' : Array Hash.Msg, l'.size = L + f'.sent.transcript.k ∧
    ((y.run (stateOf f)).run f.sent.transcript).go l = (.ok ((b, stateOf f'), f'.sent.transcript), l')

/-- A front with another record of what was sent. -/
@[reducible] def after (f : Front) (s : Sent) : Front := ⟨f.word, f.weight, s⟩

section Steps
variable {L : ℕ} {α β σ : Type}

theorem Does.bind {x : LP PS α} {k : α → LP PS β} {f g h : Front} {a : α} {b : β} (hx : Does L x f a g)
    (hk : Does L (k a) g b h) : Does L (x >>= k) f b h := by
  intro l hl
  obtain ⟨l₁, h₁, e₁⟩ := hx l hl
  obtain ⟨l₂, h₂, e₂⟩ := hk l₁ h₁
  refine ⟨l₂, h₂, ?_⟩
  rw [StateT.run_bind, StateT.run_bind, FlockComplete.go_bind, e₁]
  exact e₂

theorem Does.pure (f : Front) (b : β) : Does L (Pure.pure b : LP PS β) f b f := fun l hl => ⟨l, hl, rfl⟩

theorem Does.to {y : LP PS β} {f g g' : Front} {b b' : β} (h : Does L y f b g) (hb : b = b') (hg : g = g') :
    Does L y f b' g' := hb ▸ hg ▸ h

theorem Does.modify (u : LigState → LigState) (f f' : Front) (hu : u (stateOf f) = stateOf f')
    (ht : f.sent.transcript = f'.sent.transcript) : Does L (_root_.modify u : LP PS PUnit) f ⟨⟩ f' := by
  intro l hl
  refine ⟨l, ht ▸ hl, ?_⟩
  show (Except.ok ((_, u (stateOf f)), _), l) = _
  rw [hu, ht]

/-- New tables. -/
theorem Does.tables (u : LigState → LigState) (f : Front) (w v : Array F256)
    (hu : u (stateOf f) = stateOf ⟨w, v, f.sent⟩) : Does L (_root_.modify u : LP PS PUnit) f ⟨⟩ ⟨w, v, f.sent⟩ :=
  .modify u f _ hu rfl

theorem Does.get (f : Front) : Does L (MonadState.get : LP PS LigState) f (stateOf f) f := fun l hl => ⟨l, hl, rfl⟩

theorem Does.sendMsg (f : Front) (m : F256 × F256) :
    Does L (FlockComplete.sendMsg m) f () (after f (f.sent.send m)) := fun l hl => ⟨l, hl, rfl⟩

/-- An action that only absorbs. -/
theorem Does.absorb (x : TM Unit) (hx : ∀ t : Transcript, ∃ p, x t = .ok ((), { t with pending := p })) (f : Front) :
    Does L (FlockComplete.liftT (liftTM x)) f () (after f (f.sent.put x)) := by
  intro l hl
  obtain ⟨p, e⟩ := hx f.sent.transcript
  have e' : (f.sent.put x).transcript = { f.sent.transcript with pending := p } := by
    simp only [Sent.put, absorbed, e]
  refine ⟨l, by rw [e']; exact hl, ?_⟩
  rw [FlockComplete.Replay.Lg.liftT_go (FlockComplete.Replay.liftTM_ok e l), ← e']
  rfl

theorem Does.absorbF (v : F128) (f : Front) :
    Does L (FlockComplete.liftT (liftTM (Transcript.absorbF v))) f ()
      (after f (f.sent.put (Transcript.absorbF v))) := .absorb _ (fun t => ⟨_, Flock.RecAlgebra.absorbF_eq v t⟩) f

/-- A cap sent. -/
theorem Does.cap (c : Array ByteArray) (f : Front) :
    Does L (FlockComplete.liftT (liftTM (absorbBytes (FlockComplete.flat c)))) f ()
      (after f (f.sent.cap c)) := .absorb _ (fun t => ⟨_, Flock.RecAlgebra.absorbBytes_eq _ t⟩) f

theorem Does.powQ (nonce : ℕ → ℕ → UInt64) (f : Front) :
    Does L (FlockComplete.powP nonce 0) f () (after f f.sent.queryNonce) := fun l hl => ⟨l, hl, rfl⟩
theorem Does.powC (nonce : ℕ → ℕ → UInt64) (f : Front) :
    Does L (FlockComplete.powP nonce 1) f () (after f f.sent.consistencyNonce) := fun l hl => ⟨l, hl, rfl⟩
theorem Does.powB (nonce : ℕ → ℕ → UInt64) (f : Front) :
    Does L (FlockComplete.powP nonce 2) f () (after f f.sent.claimNonce) := fun l hl => ⟨l, hl, rfl⟩

variable (resp : ℕ → Hash.Msg)

/-- **A squeeze** is the live round `draw` makes. -/
theorem squeezeP_draw (kind : UInt8) (n : ℕ) (s : Sent) (l : Array Hash.Msg) (hl : l.size = L + s.transcript.k) :
    ∃ l' : Array Hash.Msg, l'.size = L + (s.draw (cfOf resp L) kind n).2.transcript.k ∧
      ((FlockComplete.squeezeP (asksS resp) kind n).run s.transcript).go l =
        (.ok ((s.draw (cfOf resp L) kind n).1, (s.draw (cfOf resp L) kind n).2.transcript), l') := by
  by_cases h : n = 0
  · subst h
    exact ⟨l, hl, rfl⟩
  · refine ⟨l.push (Claims.toMsg (framed s.transcript kind n)), ?_, ?_⟩
    · simp only [Sent.draw, h, ↓reduceIte, Array.size_push, hl]
      omega
    · rw [FlockComplete.Replay.squeezeP_go resp kind h, hl]
      simp only [Sent.draw, h, ↓reduceIte]
      rfl

theorem draw_lists (tape : Tape) (kind : UInt8) (n : ℕ) (f : Front) :
    stateOf (after f (f.sent.draw tape kind n).2) = stateOf f := by
  by_cases h : n = 0 <;> simp [Sent.draw, h, stateOf]

attribute [local irreducible] Sent.draw

/-- A squeeze and what is read of its coins. -/
theorem Does.draw {y : TMW PS α} (kind : UInt8) (n : ℕ) (read : Array F128 → α)
    (hy : y = FlockComplete.squeezeP (asksS resp) kind n >>= fun c => Pure.pure (read c)) (f : Front) :
    Does L (FlockComplete.liftT y) f (read (f.sent.draw (cfOf resp L) kind n).1)
      (after f (f.sent.draw (cfOf resp L) kind n).2) := by
  subst hy
  intro l hl
  obtain ⟨l', h', e⟩ := squeezeP_draw (L := L) resp kind n f.sent l hl
  refine ⟨l', h', ?_⟩
  rw [draw_lists]
  refine FlockComplete.Replay.Lg.liftT_go ?_ _
  rw [FlockComplete.Replay.bind_go e]
  rfl

theorem Does.sampleVec (n : ℕ) (f : Front) :
    Does L (FlockComplete.liftT (FlockComplete.sampleVecP (asksS resp) n)) f (f.sent.draw (cfOf resp L) 2 n).1
      (after f (f.sent.draw (cfOf resp L) 2 n).2) :=
  .draw resp 2 n id (by unfold FlockComplete.sampleVecP; exact (bind_pure _).symm) f

theorem Does.sample (f : Front) :
    Does L (FlockComplete.liftT (FlockComplete.sampleP (asksS resp))) f ((f.sent.draw (cfOf resp L) 1 1).1.getD 0 0)
      (after f (f.sent.draw (cfOf resp L) 1 1).2) := .draw resp 1 1 (·.getD 0 0) rfl f

theorem Does.sampleK (f : Front) :
    Does L (FlockComplete.liftT (FlockComplete.sampleKP (asksS resp))) f
      ⟨(f.sent.draw (cfOf resp L) 2 2).1.getD 0 0, (f.sent.draw (cfOf resp L) 2 2).1.getD 1 0⟩
      (after f (f.sent.draw (cfOf resp L) 2 2).2) := .draw resp 2 2 (fun c => (⟨c.getD 0 0, c.getD 1 0⟩ : F256)) rfl f

/-- **A loop over `[0:n]`** through the states `S` and the fronts `C`. -/
theorem Does.loop (body : ℕ → σ → LP PS (ForInStep σ)) (C : ℕ → Front) (S : ℕ → σ) (n : ℕ)
    (each : ∀ j < n, Does L (body j (S j)) (C j) (.yield (S (j + 1))) (C (j + 1))) :
    Does L (forIn [:n] (S 0) body) (C 0) (S n) (C n) := by
  rw [Std.Legacy.Range.forIn_eq_forIn_range']
  simp only [Std.Legacy.Range.size, Nat.sub_zero, Nat.add_sub_cancel, Nat.div_one]
  suffices h : ∀ k a, a + k = n → Does L (forIn (List.range' a k) (S a) body) (C a) (S n) (C n) from h n 0 (by omega)
  intro k
  induction k with
  | zero => rintro a rfl; exact .pure _ _
  | succ k ih =>
    intro a ha
    rw [List.range'_succ, List.forIn_cons]
    exact (each a (by omega)).bind (ih (a + 1) (by omega))

/-- A loop whose last round is its own. -/
theorem Does.loop_last (body : ℕ → σ → LP PS (ForInStep σ)) (C : ℕ → Front) (S : ℕ → σ) (n : ℕ) {s : σ} {f : Front}
    (each : ∀ j < n, Does L (body j (S j)) (C j) (.yield (S (j + 1))) (C (j + 1)))
    (last : Does L (body n (S n)) (C n) (.yield s) f) : Does L (forIn [:n + 1] (S 0) body) (C 0) s f := by
  have := Does.loop (L := L) body (fun j => if j ≤ n then C j else f) (fun j => if j ≤ n then S j else s) (n + 1)
    fun j hj => by
      by_cases h : j = n
      · subst h
        simpa using last
      · simpa [show j ≤ n by omega, show j + 1 ≤ n by omega] using each j (by omega)
  simpa using this

/-- An out-of-domain value sent. -/
theorem Does.value (y : F128) {k : PUnit → LP PS β} {f : Front} {b : β} {f' : Front}
    (hk : Does L (k ⟨⟩) (after f (f.sent.value y)) b f') :
    Does L (_root_.modify (fun st : LigState => { st with oods := st.oods.push y }) >>= fun _ =>
      FlockComplete.liftT (liftTM (Transcript.absorbF y)) >>= k) f b f' :=
  (Does.modify (L := L) _ f (after f { f.sent with oods := f.sent.oods.push y }) rfl rfl).bind
    ((Does.absorbF (L := L) y _).bind hk)

/-- Each of `xs` absorbed in turn. -/
theorem Does.absorbAll (xs : Array F128) (f : Front) :
    Does L (ForIn.forIn xs PUnit.unit fun x (_ : PUnit) => do
        FlockComplete.liftT (liftTM (Transcript.absorbF x))
        Pure.pure (ForInStep.yield PUnit.unit)) f ⟨⟩
      (after f (xs.foldl (fun s x => s.put (Transcript.absorbF x)) f.sent)) := by
  rw [← Array.forIn_toList, ← Array.foldl_toList]
  generalize xs.toList = xs
  induction xs generalizing f with
  | nil => exact .pure _ _
  | cons x xs ih =>
    rw [List.forIn_cons]
    exact Does.bind ((Does.absorbF x f).bind (.pure _ _)) (ih (after f (f.sent.put (Transcript.absorbF x))))

end Steps

section Tables
theorem mleF_eq : FlockComplete.mleF = valueAt := rfl
theorem roundPoly_eq : FlockComplete.roundPoly = roundMessage := rfl
theorem embedF_eq : FlockComplete.embedF = embedded := rfl
theorem addScaled_eq : FlockComplete.addScaled = batched := rfl
theorem foldK_eq : FlockComplete.foldK = fold := rfl
theorem splitK_eq : FlockComplete.splitK = split := rfl
theorem liftU_eq : FlockComplete.liftU = lifted := rfl
theorem consW_eq : FlockComplete.consW = rowWeight := rfl

theorem tableOf_embedded (g : Array F128) : tableOf (embedded g) = g := by
  apply Array.ext <;> simp [tableOf, embedded, F256.ofF]
end Tables

section Parts
variable {L : ℕ} (resp : ℕ → Hash.Msg) (nonce : ℕ → ℕ → UInt64)

/-- **A challenge** is a lane round. -/
theorem challengeP_does (last : Bool) (f : Front) :
    Does L (FlockComplete.challengeP (asksS resp) last) f
      ⟨(f.sent.draw (cfOf resp L) 2 2).1.getD 0 0, (f.sent.draw (cfOf resp L) 2 2).1.getD 1 0⟩
      (lane (cfOf resp L) last f) := by
  unfold FlockComplete.challengeP
  simp only [foldK_eq, splitK_eq, liftU_eq, embedF_eq, roundPoly_eq]
  let d := f.sent.draw (cfOf resp L) 2 2
  let r : F256 := ⟨d.1.getD 0 0, d.1.getD 1 0⟩
  refine (Does.sampleK resp f).bind ((Does.tables _ (after f d.2) (fold r f.word) (fold r f.weight) ?_).bind ?_)
  · rfl
  cases last
  · exact (Does.get _).bind ((Does.sendMsg _ _).bind (.pure _ _))
  · refine (Does.tables _ _ (embedded (split (fold r f.word))) (lifted (fold r f.weight)) ?_).bind
      ((Does.get _).bind ((Does.sendMsg _ _).bind (.pure _ _)))
    rfl

/-- **An out-of-domain intro** is a sample batched into the claim. -/
theorem oodIntroP_does (g : Array F128) (dim : ℕ) (f : Front) :
    Does L (FlockComplete.oodIntroP (asksS resp) nonce g dim) f ⟨⟩ (sampled (cfOf resp L) g dim f) := by
  unfold FlockComplete.oodIntroP
  simp only [mleF_eq, embedF_eq, roundPoly_eq, addScaled_eq]
  refine (Does.sampleVec resp dim f).bind (Does.value _ ?_)
  let z := f.sent.draw (cfOf resp L) 2 dim
  let basis := embedded (eqTable z.1)
  let s₁ := ((z.2.value (valueAt g z.1)).send (roundMessage (embedded g) basis)).claimNonce
  let b := s₁.draw (cfOf resp L) 1 1
  refine (Does.sendMsg (after f (z.2.value (valueAt g z.1))) _).bind ?_
  refine (Does.powB nonce (after f ((z.2.value (valueAt g z.1)).send (roundMessage (embedded g) basis)))).bind ?_
  refine (Does.sample resp (after f s₁)).bind ?_
  refine Does.tables _ (after f b.2) f.word (batched f.weight basis (b.1.getD 0 0)) ?_
  simp only [stateOf, basis, b, s₁, z]

variable (ms : MerkleScheme)

/-- The query coins of a level after `s`, and the consistency coins after them. -/
def coinsAt (tape : Tape) (lv : Level) (s : Sent) : Array F128 × Sent := s.queryNonce.draw tape 2 lv.q
def alphaAt (tape : Tape) (lv : Level) (s : Sent) : Array F128 × Sent :=
  (coinsAt tape lv s).2.consistencyNonce.draw tape 2 (Nat.log2 (lv.q - 1) + 1)

/-- **A level's queries**, their openings and the weight of the sum they enforce. -/
theorem queryP_does (lv : Level) (cm : Committed) (f : Front) :
    Does L (FlockComplete.queryP (asksS resp) nonce ms lv cm.model) f
      (FlockComplete.openP ms cm.model lv (positions lv (coinsAt (cfOf resp L) lv f.sent).1),
        rowWeight lv.cols (positions lv (coinsAt (cfOf resp L) lv f.sent).1) (alphaAt (cfOf resp L) lv f.sent).1)
      (after f (alphaAt (cfOf resp L) lv f.sent).2) := by
  unfold FlockComplete.queryP
  simp only [consW_eq]
  exact (Does.powQ nonce f).bind ((Does.sampleVec resp _ (after f f.sent.queryNonce)).bind
    ((Does.powC nonce (after f (coinsAt (cfOf resp L) lv f.sent).2)).bind
    ((Does.sampleVec resp _ (after f (coinsAt (cfOf resp L) lv f.sent).2.consistencyNonce)).bind (.pure _ _))))

theorem asked_eq (tape : Tape) (lv : Level) (cm : Committed) (s : Sent) :
    asked ms tape lv cm s =
      ⟨FlockComplete.openP ms cm.model lv (positions lv (coinsAt tape lv s).1),
        rowWeight lv.cols (positions lv (coinsAt tape lv s).1) (alphaAt tape lv s).1, (alphaAt tape lv s).2⟩ := by
  simp only [asked, ← openings_eq, positions_size]
  rfl

/-- The sum the queries enforce, batched on the next level's table. -/
theorem join_does (g v : Array F128) (f : Front) {β : Type} {k : PUnit → LP PS β} {b : β} {f' : Front}
    (hk : Does L (k ⟨⟩) (joined (cfOf resp L) g v f) b f') :
    Does L (do
      FlockComplete.sendMsg (roundMessage (embedded g) (lifted (embedded v)))
      FlockComplete.powP nonce 2
      let c ← FlockComplete.liftT (FlockComplete.sampleP (asksS resp))
      modify fun st => { st with w := batched st.w (lifted (embedded v)) c }
      k ⟨⟩) f b f' := by
  refine (Does.sendMsg f _).bind ((Does.powB nonce (after f (f.sent.send (roundMessage (embedded g) (lifted (embedded v)))))).bind
    ((Does.sample resp (after f (f.sent.send (roundMessage (embedded g) (lifted (embedded v)))).claimNonce)).bind
    ((Does.tables _ _ f.word (joined (cfOf resp L) g v f).weight ?_).bind hk)))
  simp only [stateOf, joined]

/-- The scheme's own leaf and node, computed through `h`. -/
structure Hashed (h : ByteArray → ByteArray) (ms : MerkleScheme) : Prop where
  leaf : ∀ r s, (ms.opsWith (Hashes.ofSha512 h : Hashes V)).leaf r s = .ok (ms.leaf r s)
  node : ∀ l r, (ms.opsWith (Hashes.ofSha512 h : Hashes V)).node l r = .ok (ms.node l r)

/-- The levels' leaf salts, each fitted to the scheme's salt. -/
def fitted (sch : Schedule) (salt : ℕ → ℕ → ByteArray) : Array (Array ByteArray) :=
  (Array.range sch.levels.size).map fun l =>
    (Array.range (2 ^ (lvl sch l).d)).map fun q => FlockComplete.fitBytes ms.saltBytes (salt l q)

/-- A computation of the session that sends nothing. -/
theorem Does.lift {L : ℕ} {α : Type} (x : PS α) (a : α) (hx : ∀ l, x.go l = (.ok a, l)) (f : Front) :
    Does L (FlockComplete.liftT (StateT.lift x)) f a f := by
  intro l hl
  refine ⟨l, hl, FlockComplete.Replay.Lg.liftT_go ?_ _⟩
  show ((x >>= fun c => Pure.pure (c, f.sent.transcript)) : PS _).go l = _
  rw [FlockComplete.go_bind, hx l]
  rfl

/-- **A commitment** sends nothing. -/
theorem commitP_does {h : ByteArray → ByteArray} (hashed : Hashed h ms) (lv : Level) (g : Array F128)
    (salt : ℕ → ByteArray) (f : Front) :
    Does L (FlockComplete.liftT (StateT.lift (FlockComplete.commitP (Hashes.ofSha512 h : Hashes PS) ms lv g salt))) f
      (committed ms lv.cap lv.d (codeword lv g)
        ((Array.range (2 ^ lv.d)).map fun q => FlockComplete.fitBytes ms.saltBytes (salt q))).model f :=
  Does.lift _ _ (fun l => by
    rw [FlockComplete.JsonRT.commitP_pureS h ms lv g salt l, commitP_eq ms _ _ _ _ hashed.leaf hashed.node]) f

theorem nextOf_eq (sch : Schedule) (salt : ℕ → ℕ → ByteArray) (a : ℕ) (ha : a + 1 < sch.levels.size) (s : Standing) :
    nextOf ms sch (fitted ms sch salt) a s = committed ms (lvl sch (a + 1)).cap (lvl sch (a + 1)).d
      (codeword (lvl sch (a + 1)) (tableOf s.front.word))
      ((Array.range (2 ^ (lvl sch (a + 1)).d)).map fun q => FlockComplete.fitBytes ms.saltBytes (salt (a + 1) q)) := by
  unfold nextOf fitted
  rw [tabulated _ ha]

end Parts

section Levels
variable (ms : MerkleScheme) (tape : Tape) (sch : Schedule) (salts : Array (Array ByteArray))

/-- The standing after the first `i` levels below level 0. -/
def climbedTo (s : Standing) (i : ℕ) : Standing :=
  (List.range' 0 i).foldl (fun s i => level ms sch tape salts i s) s

theorem climbedTo_succ (s : Standing) (i : ℕ) :
    climbedTo ms tape sch salts s (i + 1) = level ms sch tape salts i (climbedTo ms tape sch salts s i) := by
  simp [climbedTo, List.range'_concat]

theorem lanes_succ (n : ℕ) (last : ℕ → Bool) (f : Front) :
    lanes tape (n + 1) last f = lane tape (last n) (lanes tape n last f) := by
  simp [lanes, List.range'_concat]

theorem lanes_congr {n : ℕ} {last last' : ℕ → Bool} (h : ∀ j < n, last j = last' j) (f : Front) :
    lanes tape n last f = lanes tape n last' f := by
  induction n with
  | zero => rfl
  | succ n ih => rw [lanes_succ, lanes_succ, h n (by omega), ih fun j hj => h j (by omega)]

/-- Level 0's opening is the first, and each level adds one. -/
theorem climbed_proofs (s : Standing) (o : LevelProof) (one : s.proofs = #[o]) (i : ℕ) :
    ∃ ps, (climbedTo ms tape sch salts s i).proofs = #[o] ++ ps := by
  induction i with
  | zero => exact ⟨#[], by simp [climbedTo, one]⟩
  | succ i ih =>
    obtain ⟨ps, h⟩ := ih
    exact ⟨ps.push (askedOf ms sch tape salts (i + 1)
      { climbedTo ms tape sch salts s i with front := lanes tape 4 (fun j => j + 1 == 4) (climbedTo ms tape sch salts s i).front }).opened,
      by simp [climbedTo_succ, level, rise, h]⟩

/-- The openings below level 0's. -/
def below (s : Standing) : Array LevelProof := s.proofs.extract 1 s.proofs.size

theorem below_push {s : Standing} {o : LevelProof} {ps : Array LevelProof} (h : s.proofs = #[o] ++ ps) (q : LevelProof) :
    (s.proofs.push q).extract 1 (s.proofs.push q).size = (below s).push q := by
  simp only [below, h]
  apply Array.ext'
  simp
end Levels

section Rise
variable {L : ℕ} (resp : ℕ → Hash.Msg) (nonce : ℕ → ℕ → UInt64) (ms : MerkleScheme)

theorem Does.start {β : Type} {y : LP PS β} {f f' g : Front} {b : β} (e : f = f') (h : Does L y f' b g) :
    Does L y f b g := e ▸ h

/-- What the model's rise of level `a` queries. -/
def queried (tape : Tape) (sch : Schedule) (salts : Array (Array ByteArray)) (a : ℕ) (s : Standing) :
    LevelProof × Array F128 :=
  let q := (sampledOf ms sch tape salts a s).sent
  (FlockComplete.openP ms s.held.model (lvl sch a) (positions (lvl sch a) (coinsAt tape (lvl sch a) q).1),
    rowWeight (lvl sch a).cols (positions (lvl sch a) (coinsAt tape (lvl sch a) q).1) (alphaAt tape (lvl sch a) q).1)

/-- **A level's rise**, as the model writes it: the next level's commitment, its two samples, this level's queries
and their batch. -/
theorem rise_does {h : ByteArray → ByteArray} (hashed : Hashed h ms) (sch : Schedule) (salt : ℕ → ℕ → ByteArray) (a : ℕ)
    (ha : a + 1 < sch.levels.size) (s : Standing) (G : Array F128) (hG : tableOf s.front.word = G) (D : ℕ)
    (hD : remaining sch a = D) {β : Type} {k : FlockComplete.Commit → LevelProof × Array F128 → LP PS β} {b : β}
    {f' : Front}
    (hk : Does L (k (nextOf ms sch (fitted ms sch salt) a s).model (queried ms (cfOf resp L) sch (fitted ms sch salt) a s))
      (rise ms sch (cfOf resp L) (fitted ms sch salt) a s).front b f') :
    Does L (do
      let c ← FlockComplete.liftT (StateT.lift
        (FlockComplete.commitP (Hashes.ofSha512 h) ms (sch.levels.getD (a + 1) default) G (salt (a + 1))))
      FlockComplete.liftT (liftTM (absorbBytes (FlockComplete.flat c.cap)))
      FlockComplete.oodIntroP (asksS resp) nonce G D
      FlockComplete.oodIntroP (asksS resp) nonce G D
      let x ← FlockComplete.queryP (asksS resp) nonce ms (sch.levels.getD a default) s.held.model
      FlockComplete.sendMsg (roundMessage (embedded G) (lifted (embedded x.2)))
      FlockComplete.powP nonce 2
      let bq ← FlockComplete.liftT (FlockComplete.sampleP (asksS resp))
      modify fun st => { st with w := batched st.w (lifted (embedded x.2)) bq }
      k c x) s.front b f' := by
  subst hG hD
  refine ((commitP_does ms hashed _ _ _ s.front).to
    (congrArg Committed.model (nextOf_eq ms sch salt a ha s).symm) rfl).bind ?_
  refine (Does.cap _ _).bind ((oodIntroP_does resp nonce _ _ _).bind ((oodIntroP_does resp nonce _ _ _).bind ?_))
  refine (queryP_does resp nonce ms _ _ _).bind ?_
  refine join_does (L := L) (k := fun (_ : PUnit.{1}) => k (nextOf ms sch (fitted ms sch salt) a s).model
    (queried ms (cfOf resp L) sch (fitted ms sch salt) a s)) resp nonce (tableOf s.front.word)
    (queried ms (cfOf resp L) sch (fitted ms sch salt) a s).2 _ (Does.start ?_ hk)
  rfl

/-- A step whose tables are the state's after it. -/
theorem Does.update (u : LigState → LigState) (f : Front)
    (hu : stateOf ⟨(u (stateOf f)).tab, (u (stateOf f)).w, f.sent⟩ = u (stateOf f)) :
    Does L (_root_.modify u : LP PS PUnit) f ⟨⟩ ⟨(u (stateOf f)).tab, (u (stateOf f)).w, f.sent⟩ :=
  .modify u f _ hu.symm rfl

theorem Does.ite {β : Type} {c : Prop} [Decidable c] {y z : LP PS β} {f g : Front} {b : β}
    (hy : c → Does L y f b g) (hz : ¬c → Does L z f b g) : Does L (if c then y else z) f b g := by
  by_cases h : c
  · rw [ite_eq_left h]; exact hy h
  · rw [ite_eq_right h]; exact hz h

/-- A loop over `[0:R]` for `R = n + 1`, from a state that is `S 0`. -/
theorem Does.loopTo {σ : Type} (body : ℕ → σ → LP PS (ForInStep σ)) (C : ℕ → Front) (S : ℕ → σ) (n R : ℕ)
    (hR : R = n + 1) (s₀ : σ) (h₀ : s₀ = S 0) {s : σ} {f : Front}
    (each : ∀ j < n, Does L (body j (S j)) (C j) (.yield (S (j + 1))) (C (j + 1)))
    (last : Does L (body n (S n)) (C n) (.yield s) f) : Does L (forIn [:R] s₀ body) (C 0) s f := by
  subst hR h₀
  exact Does.loop_last body C S n each last

/-- **The fourth lane round** of a level as the model writes it: the tables are split after it, and its message is the
split tables' (`last = false`) or the folded ones' (`last = true`). -/
theorem fourth_does (last : Bool) (F0 : Front) :
    Does L (do
      let r ← FlockComplete.liftT (FlockComplete.sampleKP (asksS resp))
      modify fun st => { st with tab := fold r st.tab, w := fold r st.w }
      let d ← MonadState.get
      modify fun st => { st with tab := embedded (split st.tab), w := lifted st.w }
      let st ← MonadState.get
      FlockComplete.sendMsg (if last = true then roundMessage d.tab d.w else roundMessage st.tab st.w)
      Pure.pure (ForInStep.yield d.tab)) F0
      (.yield (fold ⟨(F0.sent.draw (cfOf resp L) 2 2).1.getD 0 0, (F0.sent.draw (cfOf resp L) 2 2).1.getD 1 0⟩ F0.word))
      ⟨(lane (cfOf resp L) true F0).word, (lane (cfOf resp L) true F0).weight, (lane (cfOf resp L) (!last) F0).sent⟩ := by
  refine (Does.sampleK resp F0).bind ((Does.update _ _ rfl).bind ((Does.get _).bind ((Does.update _ _ rfl).bind
    ((Does.get _).bind ?_))))
  cases last
  · exact (Does.sendMsg _ _).bind (Does.pure _ _)
  · exact (Does.sendMsg _ _).bind (Does.pure _ _)

/-- The openings below level 0's after a rise. -/
theorem below_rise (sch : Schedule) (tape : Tape) (salts : Array (Array ByteArray)) (a : ℕ) (s : Standing)
    {o : LevelProof} {ps : Array LevelProof} (h : s.proofs = #[o] ++ ps) :
    below (rise ms sch tape salts a s) = (below s).push (queried ms tape sch salts a s).1 := by
  have e : (rise ms sch tape salts a s).proofs = s.proofs.push (queried ms tape sch salts a s).1 := by
    simp only [rise, askedOf, asked_eq, queried]
  rw [below, e, below_push h]

/-- The last level's lane rounds, as the model runs them. -/
def lastFront (tape : Tape) (s : Standing) : Front := lane tape false (lanes tape 3 (fun j => j + 1 == 4) s.front)

theorem lanes_last (tape : Tape) (s : Standing) : lanes tape 4 (fun _ => false) s.front = lastFront tape s := by
  rw [lanes_succ, lanes_congr tape (last' := fun j => j + 1 == 4) (fun j hj => by simp; omega)]
  rfl

/-- What the last level sends after its word. -/
def lastSent (tape : Tape) (s : Standing) : Sent :=
  (split (lastFront tape s).word).foldl (fun s x => s.put (absorbF x)) (lastFront tape s).sent

theorem lastLevel_eq (lv : Level) (tape : Tape) (s : Standing) :
    lastLevel ms lv tape s =
      (⟨split (lastFront tape s).word,
        (FlockComplete.openP ms s.held.model lv (positions lv (coinsAt tape lv (lastSent tape s)).1)).rows,
        (FlockComplete.openP ms s.held.model lv (positions lv (coinsAt tape lv (lastSent tape s)).1)).siblings,
        (FlockComplete.openP ms s.held.model lv (positions lv (coinsAt tape lv (lastSent tape s)).1)).salts⟩,
       ((alphaAt tape lv (lastSent tape s)).2.claimNonce.draw tape 1 1).2) := by
  unfold lastLevel
  rw [lanes_last]
  dsimp only
  rw [asked_eq]
  rfl

end Rise

section Whole
variable {L : ℕ} (resp : ℕ → Hash.Msg) (nonce : ℕ → ℕ → UInt64) (ms : MerkleScheme)

/-- An absorb ahead of the rest. -/
theorem absorb_go {γ : Type} (x : TM Unit) (hx : ∀ t : Transcript, ∃ p, x t = .ok ((), { t with pending := p }))
    (k : PUnit → TMW PS γ) (t : Transcript) (l : Array Hash.Msg) :
    ((liftTM x >>= k).run t).go l = ((k ()).run (absorbed x t)).go l := by
  obtain ⟨p, e⟩ := hx t
  rw [FlockComplete.Replay.bind_go (FlockComplete.Replay.liftTM_ok e l)]
  simp only [absorbed, e]

/-- The model's state run from a front, then the rest. -/
theorem Does.run {β γ : Type} {y : LP PS β} {k : β × LigState → TMW PS γ} {f f' : Front} {b : β}
    (hy : Does L y f b f') {l : Array Hash.Msg} (hl : l.size = L + f.sent.transcript.k)
    {P : Except String (γ × Transcript) × Array Hash.Msg → Prop}
    (hk : ∀ l', l'.size = L + f'.sent.transcript.k → P (((k (b, stateOf f')).run f'.sent.transcript).go l')) :
    P (((y.run (stateOf f) >>= k).run f.sent.transcript).go l) := by
  obtain ⟨l', h', e⟩ := hy l hl
  rw [FlockComplete.Replay.bind_go e]
  exact hk l' h'

variable (tape : Tape) (sch : Schedule) (salts : Array (Array ByteArray)) (T : F128) (cm : Committed)
  (g basis : Array F128) (t : Transcript)

/-- Where the model starts: the statement absorbed. -/
def startF : Front := ⟨embedded g, embedded basis, ((({ transcript := t } : Sent).put
  (label "flock-ligerito-basis-f256-split-v0")).put (absorbF T)).cap cm.cap⟩

/-- After level 0's lane rounds. -/
def laned : Front := lanes tape sch.k0 (fun j => j + 1 == sch.k0) (begin_ tape sch.n T cm.cap g basis t)

/-- After level 0's rise, from the front its lane rounds leave. -/
def risen (f : Front) : Standing := rise ms sch tape salts 0 ⟨f, cm, #[], #[]⟩

/-- Before the last level. -/
def topped (f : Front) : Standing := climbedTo ms tape sch salts (risen ms tape sch salts cm f) (sch.levels.size - 2)

/-- The last level's lane rounds. -/
def lastLanes (f : Front) : Front := lanes tape 4 (fun _ => false) (topped ms tape sch salts cm f).front

/-- Where the model ends: its tables split once more, which nothing reads. -/
def endF (f : Front) : Front := ⟨embedded (split (lastLanes ms tape sch salts cm f).word),
  lifted (lastLanes ms tape sch salts cm f).weight,
  (lastLevel ms (lvl sch (sch.levels.size - 1)) tape (topped ms tape sch salts cm f)).2⟩

/-- Level 0's opening, as the model writes it. -/
def opened0 (f : Front) : LevelProof :=
  let s := (sampledOf ms sch tape salts 0 ⟨f, cm, #[], #[]⟩).sent
  FlockComplete.openP ms cm.model (lvl sch 0) (positions (lvl sch 0) (coinsAt tape (lvl sch 0) s).1)

/-- The model's run from the front level 0's lane rounds leave, to the end: the tail of `ligeritoP` and of
`ligeritoPZk`, which are the same text. -/
syntax "opening_tail" term : tactic
set_option hygiene false in
macro_rules
  | `(tactic| opening_tail $f1) => `(tactic| (
  refine rise_does resp nonce ms hashed sch salt 0 (by omega) ⟨$f1, cm, #[], #[]⟩ _ rfl _ rfl ?_
  refine (Does.loopTo (n := sch.levels.size - 2) (R := sch.levels.size - 1)
    (C := fun i => (climbedTo ms (cfOf resp L) sch (fitted ms sch salt) (risen ms (cfOf resp L) sch (fitted ms sch salt) cm $f1) i).front)
    (S := fun i => (remaining sch i,
      (climbedTo ms (cfOf resp L) sch (fitted ms sch salt) (risen ms (cfOf resp L) sch (fitted ms sch salt) cm $f1) i).held.model,
      (climbedTo ms (cfOf resp L) sch (fitted ms sch salt) (risen ms (cfOf resp L) sch (fitted ms sch salt) cm $f1) i).caps,
      below (climbedTo ms (cfOf resp L) sch (fitted ms sch salt) (risen ms (cfOf resp L) sch (fitted ms sch salt) cm $f1) i),
      (default : FinalProof)))
    (s := (remaining sch (sch.levels.size - 2), (topped ms (cfOf resp L) sch (fitted ms sch salt) cm $f1).held.model,
      (topped ms (cfOf resp L) sch (fitted ms sch salt) cm $f1).caps,
      below (topped ms (cfOf resp L) sch (fitted ms sch salt) cm $f1),
      (lastLevel ms (lvl sch (sch.levels.size - 1)) (cfOf resp L) (topped ms (cfOf resp L) sch (fitted ms sch salt) cm $f1)).1))
    (f := endF ms (cfOf resp L) sch (fitted ms sch salt) cm $f1)
    _ (by omega) _ ?h0 ?each ?top).bind ?fin
  case h0 =>
    simp [climbedTo, risen, rise, below]
    exact ⟨rfl, rfl⟩
  case each =>
    intro j hj
    have hne : (j + 1 == sch.levels.size - 1) = false := by simp; omega
    refine (Does.loopTo (n := 3) (R := 4) (C := fun k => lanes (cfOf resp L) k (fun j => j + 1 == 4) (climbedTo ms (cfOf resp L) sch (fitted ms sch salt) (risen ms (cfOf resp L) sch (fitted ms sch salt) cm $f1) j).front)
      (S := fun _ => (#[] : Array F256)) (s := fold ⟨((lanes (cfOf resp L) 3 (fun j => j + 1 == 4) (climbedTo ms (cfOf resp L) sch (fitted ms sch salt) (risen ms (cfOf resp L) sch (fitted ms sch salt) cm $f1) j).front).sent.draw (cfOf resp L) 2 2).1.getD 0 0, ((lanes (cfOf resp L) 3 (fun j => j + 1 == 4) (climbedTo ms (cfOf resp L) sch (fitted ms sch salt) (risen ms (cfOf resp L) sch (fitted ms sch salt) cm $f1) j).front).sent.draw (cfOf resp L) 2 2).1.getD 1 0⟩ (lanes (cfOf resp L) 3 (fun j => j + 1 == 4) (climbedTo ms (cfOf resp L) sch (fitted ms sch salt) (risen ms (cfOf resp L) sch (fitted ms sch salt) cm $f1) j).front).word)
      (f := ⟨(lane (cfOf resp L) true (lanes (cfOf resp L) 3 (fun j => j + 1 == 4) (climbedTo ms (cfOf resp L) sch (fitted ms sch salt) (risen ms (cfOf resp L) sch (fitted ms sch salt) cm $f1) j).front)).word, (lane (cfOf resp L) true (lanes (cfOf resp L) 3 (fun j => j + 1 == 4) (climbedTo ms (cfOf resp L) sch (fitted ms sch salt) (risen ms (cfOf resp L) sch (fitted ms sch salt) cm $f1) j).front)).weight,
        (lane (cfOf resp L) (!(j + 1 == sch.levels.size - 1)) (lanes (cfOf resp L) 3 (fun j => j + 1 == 4) (climbedTo ms (cfOf resp L) sch (fitted ms sch salt) (risen ms (cfOf resp L) sch (fitted ms sch salt) cm $f1) j).front)).sent⟩) _ rfl _ rfl ?inner ?four).bind ?rest
    case inner =>
      intro k hk
      refine Does.ite (fun hc => absurd hc (by simp; omega)) fun _ => ?_
      refine ((challengeP_does resp false _).bind (Does.pure _ (ForInStep.yield #[]))).to rfl ?_
      rw [lanes_succ]
      congr 1
      simp
      omega
    case four =>
      refine Does.ite (fun _ => fourth_does resp _ _) (fun hc => absurd (by simp) hc)
    case rest =>
      refine Does.ite (fun _ => ?_) (fun hc => absurd (by simp [hne]) hc)
      refine Does.start ?_ (rise_does resp nonce ms hashed sch salt (j + 1) (by omega)
        { (climbedTo ms (cfOf resp L) sch (fitted ms sch salt) (risen ms (cfOf resp L) sch (fitted ms sch salt) cm $f1) j) with front := lanes (cfOf resp L) 4 (fun j => j + 1 == 4) (climbedTo ms (cfOf resp L) sch (fitted ms sch salt) (risen ms (cfOf resp L) sch (fitted ms sch salt) cm $f1) j).front } _ ?_ _ rfl ?_)
      · rw [hne, lanes_succ]
        rfl
      · rw [lanes_succ]
        exact tableOf_embedded _
      refine (Does.pure _ _).to ?_ ?_
      · obtain ⟨ps, hps⟩ := climbed_proofs ms (cfOf resp L) sch (fitted ms sch salt)
          (risen ms (cfOf resp L) sch (fitted ms sch salt) cm $f1) _ rfl j
        rw [climbedTo_succ, level, below_rise ms sch _ _ _
          { (climbedTo ms (cfOf resp L) sch (fitted ms sch salt) (risen ms (cfOf resp L) sch (fitted ms sch salt) cm $f1) j) with front := lanes (cfOf resp L) 4 (fun j => j + 1 == 4) (climbedTo ms (cfOf resp L) sch (fitted ms sch salt) (risen ms (cfOf resp L) sch (fitted ms sch salt) cm $f1) j).front } hps, remaining]
        dsimp only
        rfl
      · rw [climbedTo_succ]
        rfl
  case top =>
    have he : (sch.levels.size - 2 + 1 == sch.levels.size - 1) = true := by simp; omega
    refine (Does.loopTo (n := 3) (R := 4) (C := fun k => lanes (cfOf resp L) k (fun j => j + 1 == 4) (climbedTo ms (cfOf resp L) sch (fitted ms sch salt) (risen ms (cfOf resp L) sch (fitted ms sch salt) cm $f1) (sch.levels.size - 2)).front)
      (S := fun _ => (#[] : Array F256)) (s := fold ⟨((lanes (cfOf resp L) 3 (fun j => j + 1 == 4) (climbedTo ms (cfOf resp L) sch (fitted ms sch salt) (risen ms (cfOf resp L) sch (fitted ms sch salt) cm $f1) (sch.levels.size - 2)).front).sent.draw (cfOf resp L) 2 2).1.getD 0 0, ((lanes (cfOf resp L) 3 (fun j => j + 1 == 4) (climbedTo ms (cfOf resp L) sch (fitted ms sch salt) (risen ms (cfOf resp L) sch (fitted ms sch salt) cm $f1) (sch.levels.size - 2)).front).sent.draw (cfOf resp L) 2 2).1.getD 1 0⟩ (lanes (cfOf resp L) 3 (fun j => j + 1 == 4) (climbedTo ms (cfOf resp L) sch (fitted ms sch salt) (risen ms (cfOf resp L) sch (fitted ms sch salt) cm $f1) (sch.levels.size - 2)).front).word)
      (f := ⟨(lane (cfOf resp L) true (lanes (cfOf resp L) 3 (fun j => j + 1 == 4) (climbedTo ms (cfOf resp L) sch (fitted ms sch salt) (risen ms (cfOf resp L) sch (fitted ms sch salt) cm $f1) (sch.levels.size - 2)).front)).word, (lane (cfOf resp L) true (lanes (cfOf resp L) 3 (fun j => j + 1 == 4) (climbedTo ms (cfOf resp L) sch (fitted ms sch salt) (risen ms (cfOf resp L) sch (fitted ms sch salt) cm $f1) (sch.levels.size - 2)).front)).weight,
        (lane (cfOf resp L) (!(sch.levels.size - 2 + 1 == sch.levels.size - 1)) (lanes (cfOf resp L) 3 (fun j => j + 1 == 4) (climbedTo ms (cfOf resp L) sch (fitted ms sch salt) (risen ms (cfOf resp L) sch (fitted ms sch salt) cm $f1) (sch.levels.size - 2)).front)).sent⟩) _ rfl _ rfl ?inner ?four).bind ?rest
    case inner =>
      intro k hk
      refine Does.ite (fun hc => absurd hc (by simp; omega)) fun _ => ?_
      refine ((challengeP_does resp false _).bind (Does.pure _ (ForInStep.yield #[]))).to rfl ?_
      rw [lanes_succ]
      congr 1
      simp
      omega
    case four =>
      refine Does.ite (fun _ => fourth_does resp _ _) (fun hc => absurd (by simp) hc)
    case rest =>
      refine Does.ite (fun hc => absurd hc (by simp [he])) (fun _ => ?_)
      rw [he]
      refine (Does.absorbAll _ _).bind ?_
      refine (queryP_does resp nonce ms _ _ _).bind ?_
      refine (Does.powB nonce _).bind ((Does.sample resp _).bind ?_)
      refine (Does.pure _ _).to ?_ ?_
      · simp only [topped, lastLevel_eq]
        rfl
      · simp only [endF, lastLanes, topped, lanes_last, lastLevel_eq]
        rfl
  case fin =>
    exact Does.pure _ _))

/-- **The plain opening is the deployed prover model's.** Run in the pure session from a transcript at which `L + k` bodies
have been sent (`k` its position), the modelled Ligerito prover returns `opening`'s proof at the live coins
`cfOf resp L` and the salts fitted to the scheme, ends at its transcript, and keeps `L + k` bodies sent. -/
theorem ligeritoP_opening (h : ByteArray → ByteArray) (hashed : Hashed h ms)
    (levels : 2 ≤ sch.levels.size) (salt : ℕ → ℕ → ByteArray)
    (l : Array Hash.Msg) (hl : l.size = L + t.k) :
    ∃ l' : Array Hash.Msg,
      l'.size = L + (opening ms sch (cfOf resp L) (fitted ms sch salt) T cm g basis t).2.k ∧
      ((FlockComplete.ligeritoP (asksS resp) (Hashes.ofSha512 h) ms sch T cm.model g basis salt nonce).run t).go l =
        (.ok (opening ms sch (cfOf resp L) (fitted ms sch salt) T cm g basis t), l') := by
  unfold FlockComplete.ligeritoP
  rw [absorb_go _ (fun t => ⟨_, Flock.RecAlgebra.label_eq _ t⟩), absorb_go _ (fun t => ⟨_, Flock.RecAlgebra.absorbF_eq _ t⟩),
    absorb_go _ (fun t => ⟨_, Flock.RecAlgebra.absorbBytes_eq _ t⟩)]
  simp only [mleF_eq, roundPoly_eq, embedF_eq, addScaled_eq, foldK_eq, splitK_eq, liftU_eq]
  refine Does.run (L := L) (f := startF T cm g basis t) (f' := endF ms (cfOf resp L) sch (fitted ms sch salt) cm (laned (cfOf resp L) sch T cm g basis t))
    (b := ((topped ms (cfOf resp L) sch (fitted ms sch salt) cm (laned (cfOf resp L) sch T cm g basis t)).caps,
      below (topped ms (cfOf resp L) sch (fitted ms sch salt) cm (laned (cfOf resp L) sch T cm g basis t)),
      (lastLevel ms (lvl sch (sch.levels.size - 1)) (cfOf resp L) (topped ms (cfOf resp L) sch (fitted ms sch salt) cm (laned (cfOf resp L) sch T cm g basis t))).1,
      opened0 ms (cfOf resp L) sch (fitted ms sch salt) cm (laned (cfOf resp L) sch T cm g basis t)))
    (P := fun r => ∃ l' : Array Hash.Msg, l'.size = L + (opening ms sch (cfOf resp L) (fitted ms sch salt) T cm g basis t).2.k ∧
      r = (.ok (opening ms sch (cfOf resp L) (fitted ms sch salt) T cm g basis t), l')) ?_ hl ?_
  rotate_left
  · intro l' hl'
    refine ⟨l', hl', ?_⟩
    obtain ⟨ps, hps⟩ := climbed_proofs ms (cfOf resp L) sch (fitted ms sch salt)
      (risen ms (cfOf resp L) sch (fitted ms sch salt) cm (laned (cfOf resp L) sch T cm g basis t)) _ rfl (sch.levels.size - 2)
    have e0 : (topped ms (cfOf resp L) sch (fitted ms sch salt) cm (laned (cfOf resp L) sch T cm g basis t)).proofs[0]! = opened0 ms (cfOf resp L) sch (fitted ms sch salt) cm (laned (cfOf resp L) sch T cm g basis t) := by
      rw [topped, hps, getElem!_pos _ 0 (by simp), Array.getElem_append_left (by simp)]
      simp only [askedOf, asked_eq, List.getElem_toArray, List.getElem_cons_zero]
      rfl
    have ec : climbedFrom ms sch (cfOf resp L) (fitted ms sch salt) cm
        (lanes (cfOf resp L) sch.k0 (fun j => j + 1 == sch.k0) (begin_ (cfOf resp L) sch.n T cm.cap g basis t)) = (topped ms (cfOf resp L) sch (fitted ms sch salt) cm (laned (cfOf resp L) sch T cm g basis t)) :=
      rfl
    show (Except.ok (_, _), l') = (Except.ok (proofOf cm _ _, _), l')
    rw [ec, proofOf, e0]
    rfl
  refine (Does.sampleVec resp _ _).bind (Does.value _ ?_)
  refine (Does.powB nonce _).bind ((Does.sample resp _).bind ((Does.update _ _ rfl).bind ((Does.get _).bind
    ((Does.sendMsg _ _).bind (Does.start (f' := begin_ (cfOf resp L) sch.n T cm.cap g basis t) rfl ?_)))))
  refine (Does.loop (S := fun _ => PUnit.unit)
    (C := fun j => lanes (cfOf resp L) j (fun j => j + 1 == sch.k0) (begin_ (cfOf resp L) sch.n T cm.cap g basis t))
    _ _ fun j _ => by
      exact ((challengeP_does resp _ _).bind (Does.pure _ (ForInStep.yield PUnit.unit))).to rfl (lanes_succ _ _ _ _).symm).bind ?_
  refine (Does.get _).bind ?_
  opening_tail (laned (cfOf resp L) sch T cm g basis t)
end Whole

/-- **Every registered scheme is hashed through SHA-512**, so `ligeritoP_opening` holds at it with no hypothesis on the
hashes. -/
theorem hashed_named (ms : MerkleScheme) (named : ms.Named) : Hashed Sha512.hash ms :=
  ⟨fun _ _ => by rw [Flock.With.opsWith_std ms named]; rfl, fun _ _ => by rw [Flock.With.opsWith_std ms named]; rfl⟩

end FlockArgument.Prover
