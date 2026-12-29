import Proofs.Constructions.Pouw.TicketProver
import Proofs.Constructions.Pouw.Weights
import constructions.Common.Break

/-!
# PoUW, the salt is tied to the first challenge

The first challenge is the verifier's randomness for the epoch's salt coin (`Coins.ofChallenge?`). `load` holds every pass's salt to the
stream of the salt coin its manifest opens against the commitment (`load_salt`), and the commitment opens to one coin
(`Properties.Pouw.Commit.coinBinding`). So in an accepted run every pass's salt is `PouwCommit.saltOf` of the challenge's
commitment, the challenge's salt coin and the pass's fixed operands' root, or two messages hashed in checking the coin's
openings collide (`AcceptedRun.salt_tied`). `sound_tied` is `sound` at that salt.
-/

set_option autoImplicit false

namespace Verity.Constructions.Pouw

open Rounds
open PouwCommit PouwVerifier.PearlPlus Properties.Pouw.PearlPlus Properties.Pouw.Commit
open _root_.Constructions.Common (HashCollision)
open _root_.Pouw.PearlPlus.Sample

/-- **`load` ties a pass's salt to the epoch's salt coin**: under an in-process challenger's commitment `c`, the pass's
salt is `epochSalt` of an opening against `c` after the pass's fixed operands' root, which is the fold of the roots the
pass states. -/
theorem load_salt {coins : EpochCoins} {man : Lean.Json} {p : Pass} (h : load coins man = .ok p) :
    (∀ c, coins = .inproc c → ∃ o, saltOpening man = some o ∧ epochSalt c o p.weightsRoot = .ok (.ok p.salt)) ∧
      PouwCommit.weightsRoot p.weightRoots = .ok p.weightsRoot :=
  ⟨(load_ok h).salt, (load_ok h).weightsRoot⟩

/-- The finder of the salt coin's break on two openings of an epoch's salt coin: the first messages hashed in checking
them, one of each, that differ and have one SHA-512 digest. -/
def coinCollision (epoch : ℕ) (o o' : CoinOpening) : Option (HashCollision Flock.Sha512.hash) :=
  HashCollision.find Flock.Sha512.hash (coinHashed epoch (LABELS.idxOf "salt") o) (coinHashed epoch (LABELS.idxOf "salt") o')

theorem Coins.sizes {b : ByteArray} {k : Coins} (h : Coins.split? b = some k) :
    k.salt.size = 32 ∧ k.saltHiding.size = 192 := by
  unfold Coins.split? at h
  split at h
  · cases h
    constructor <;> simp only [ByteArray.size_extract] <;> omega
  · cases h

/-- **The deployed check accepts the opening the challenge gives**, after any value. -/
theorem Coins.opens (k : Coins) (epoch : ℕ) (after : ByteArray) (h32 : k.salt.size = 32)
    (h192 : k.saltHiding.size = 192) :
    coinReason (k.commitment epoch) (k.opening epoch after) "salt" after = .ok none := by
  have hsib : (k.sibling epoch).size = 64 := by
    show ((coinDomain epoch).leaf 1 SCHEME _).size = 64
    exact frameHash_size ..
  have hroot : (k.commitment epoch).root.size = 64 := by
    show ((coinDomain epoch).node 0 0 _ _).size = 64
    exact frameHash_size ..
  have hidx : LABELS.idxOf? "salt" = some 0 := by simp [LABELS, List.idxOf?, List.findIdx?, List.findIdx?.go]
  have he : (k.commitment epoch).root = coinRoot epoch 0 k.salt k.saltHiding (k.sibling epoch) := by
    simp only [coinRoot, Coins.commitment, Nat.zero_mod, Nat.zero_div, ite_true]
  have hep : (k.opening epoch after).epoch = ((k.commitment epoch).epoch : ℤ) := by simp only [Coins.opening, Coins.commitment]
  have hl : (k.opening epoch after).label = "salt" := by simp only [Coins.opening]
  have hpath : (k.opening epoch after).path = [k.sibling epoch] := by simp only [Coins.opening]
  have haf : (k.opening epoch after).after = after := by simp only [Coins.opening]
  exact coinAccepts_complete _ _ _ _ ⟨0, k.sibling epoch, hidx, hep, hl, h32, h192, hpath, hsib, hroot, he, haf⟩

/-- **The salt, a function of the first challenge and a fixed operands' root**: the deployed `saltOf` of the
challenge's commitment at epoch 0 and its salt coin. -/
def Coins.saltAt (k : Coins) (weightsRoot : ByteArray) : Except String ByteArray :=
  saltOf (k.commitment 0) k.salt weightsRoot

theorem load_salt_tied {k : Coins} (h32 : k.salt.size = 32) (h192 : k.saltHiding.size = 192) {man : Lean.Json}
    {p : Pass} (h : load (.inproc (k.commitment 0)) man = .ok p) :
    k.saltAt p.weightsRoot = .ok p.salt ∨ ∃ o, saltOpening man = some o ∧
      (coinCollision 0 o (k.opening 0 p.weightsRoot)).isSome = true := by
  obtain ⟨o, hso, ho⟩ := (load_salt h).1 _ rfl
  obtain ⟨hopen, hs⟩ := epochSaltAccepts _ _ _ _ ho
  rcases coinBinding _ o (k.opening 0 p.weightsRoot) "salt" _ _ (coinAccepts_complete _ _ _ _ hopen)
    (k.opens 0 _ h32 h192) with e | col
  · exact .inl (by rw [Coins.saltAt, ← show o.coin = k.salt from e]; exact hs)
  · obtain ⟨x, hx, y, hy, ne, eq⟩ := col
    exact .inr ⟨o, hso, HashCollision.find_isSome hx hy ne eq⟩

/-- **The finder of the salt coin's break**: of the manifests that load under `coins` to a pass, the first whose stated
opening of the salt coin (`saltOpening`) collides (`coinCollision`) with the challenge's opening after that pass's fixed
operands' root. -/
def coinBreak (coins : EpochCoins) (ms : List Lean.Json) (k : Coins) : Option (HashCollision Flock.Sha512.hash) :=
  ms.findSome? fun man => match load coins man, saltOpening man with
    | .ok p, some o => coinCollision 0 o (k.opening 0 p.weightsRoot)
    | _, _ => none

/-- The finder `coinBreak` returns a break on these coins and manifests. -/
def CoinBreak (coins : EpochCoins) (ms : List Lean.Json) (k : Coins) : Prop := (coinBreak coins ms k).isSome = true

/-- A manifest that loads and states a colliding opening makes the finder return a break. -/
theorem coinBreak_isSome {coins : EpochCoins} {ms : List Lean.Json} {k : Coins} {man : Lean.Json} {p : Pass}
    {o : CoinOpening} (mem : man ∈ ms) (loaded : load coins man = .ok p) (stated : saltOpening man = some o)
    (col : (coinCollision 0 o (k.opening 0 p.weightsRoot)).isSome = true) : CoinBreak coins ms k :=
  List.findSome?_isSome_iff.mpr ⟨man, mem, by simpa only [loaded, stated] using col⟩

variable {P : Params} {select : Message → Option Declaration}

/-- The run's break of the salt coin (`CoinBreak` of its coins and manifests). -/
def AcceptedRun.CoinBreak {B : Boundary} (r : AcceptedRun B P select) (k : Coins) : Prop :=
  Verity.Constructions.Pouw.CoinBreak r.decoded.coins r.decoded.manifests k

/-- The coins a run's first challenge gives, and the commitment the check read. -/
theorem AcceptedRun.coins (r : AcceptedRun Boundary.bytes P select) :
    ∃ k, (bytes? r.transcript.salt).bind Coins.ofChallenge? = some k ∧ r.decoded.coins = .inproc (k.commitment 0) := by
  have h := r.decoded.salt_eq
  cases hb : bytes? r.transcript.salt with
  | none => simp [Boundary.bytes, hb] at h
  | some b =>
    cases hk : Coins.ofChallenge? b with
    | none => simp [Boundary.bytes, hb, hk] at h
    | some k => exact ⟨k, by simp [hk], by simpa [Boundary.bytes, hb, hk] using h.symm⟩

/-- **The salt is tied to the first challenge.** In an accepted run every pass's salt is `saltAt` of the challenge's
coins and the pass's fixed operands' root, or two messages hashed in checking the salt coin's openings collide. -/
theorem AcceptedRun.salt_tied (r : AcceptedRun Boundary.bytes P select) {k : Coins}
    (hk : (bytes? r.transcript.salt).bind Coins.ofChallenge? = some k) :
    (∀ p ∈ r.passes, k.saltAt p.weightsRoot = .ok p.salt) ∨ r.CoinBreak k := by
  obtain ⟨k', hk', hc⟩ := r.coins
  cases Option.some.inj (hk.symm.trans hk')
  obtain ⟨b, hb, hkb⟩ := Option.bind_eq_some_iff.1 hk
  unfold Coins.ofChallenge? at hkb
  split at hkb
  swap
  · cases hkb
  obtain ⟨h32, h192⟩ := Coins.sizes hkb
  by_cases col : r.CoinBreak k
  · exact .inr col
  refine .inl fun p hp => ?_
  have hload := (planMeans _ _ r.decoded.planned).2.1
  obtain ⟨man, hm, hman₀⟩ := mapM_ok_mem hload p hp
  have hman : load (.inproc (k.commitment 0)) man = .ok p := hc ▸ hman₀
  exact (load_salt_tied h32 h192 hman).resolve_right fun ⟨o, hso, h⟩ => col (coinBreak_isSome hm hman₀ hso h)

variable {Q R S : Type}

/-- **Soundness at the challenge's salt.** `sound`, with the tiles' salt the function `Coins.saltAt` of the first
challenge and the passes' fixed operands' root: there is one salt `x`, `saltAt` of the challenge's coins at every pass's
fixed operands' root, such that over a uniform sample an accepted run leaves the tiles that are not good at `x` more
than `epsilon` of the tickets with probability at most `DELTA`; or two of the prover's openings collide; or two
messages hashed in checking the salt coin's openings collide. -/
theorem sound_tied (H : Q → R) (s : S) (σ : TicketProver) (d salt : Message) {r₀ : AcceptedRun Boundary.bytes P select}
    (h₀ : σ.runs d salt r₀) (one : OneOperand r₀.passes) (served : P.testInstance = false) {k : Coins}
    (hk : (bytes? salt).bind Coins.ofChallenge? = some k) :
    (∃ x, (∀ p ∈ r₀.passes, k.saltAt p.weightsRoot = .ok x) ∧
      Claims.Pr (fun c : Sample r₀.passes P.draws => ∃ (r : AcceptedRun Boundary.bytes P select) (n : ℕ), σ.runs d salt r ∧
        r.Published c n ∧
        ¬ TicketShare r₀.passes (badTiles (fun _ : S => _root_.Pouw.PearlPlus.Bridge.bytesNat x) (runRoot r₀.passes) H s r₀.passes
          (σ.table d salt r₀).workload (σ.table d salt r₀).trace) (epsilon P.draws r.over DELTA)) ≤ (DELTA : ℝ)) ∨
      Rewound (σ.table d salt r₀) ∨ r₀.CoinBreak k := by
  rcases r₀.salt_tied (h₀.2.1 ▸ hk) with tied | col
  · rcases sound H s σ d salt h₀ one served with h | rew
    · refine .inl ⟨r₀.passes[0]!.salt, fun p hp => ?_, h⟩
      have e : p.salt = r₀.passes[0]!.salt := (planMeans _ _ r₀.decoded.planned).2.2.1 p hp
      exact (tied p hp).trans (congrArg Except.ok e)
    · exact .inr (.inl rew)
  · exact .inr (.inr col)

/-! ## The salt as a function of the declaration and the first challenge -/

/-- The passes are one pass `p`, which commits one fixed operand `a` under the root `x`, read by each of its calls, of
which it has one at least. -/
structure OneOperandPass (passes : List Pass) (p : Pass) (a : ℕ) (x : ByteArray) : Prop where
  one : passes = [p]
  reads : ∀ u ∈ p.records, u.matmul.weight = a
  called : p.records ≠ []
  root : p.weightRoots = [(a, x)]

section Declared

variable {B : Boundary} {r r' : AcceptedRun B P select} {w : Lean.Json} {p p' : Pass} {a a' : ℕ} {x x' : ByteArray}

/-- An accepted run's operand is the one its declaration's version-2 record registers. -/
theorem AcceptedRun.declares (r : AcceptedRun B P select) (hw : r.declared.window = some w)
    (version : wVersion w = .ok W_VERSION) (h : OneOperandPass r.passes p a x) : Declares w a x :=
  declared_operand r.decoded.planned
    (show r.input.tie = some (windowOf w r.decoded.coins r.decoded.manifests r.declared.rounds) by
      simp [AcceptedRun.input, inputOf, hw])
    version h.one h.reads h.called h.root

/-- **The fixed operands' root is the declaration's.** Two accepted runs whose declarations hold the same version-2
record, each of one pass committing one fixed operand, have the same operand, the same root for it and the same fixed
operands' root. The runs may be of different provers, at different challenges. The restriction to one pass and one
operand is `OneOperandPass`; nothing else is assumed. -/
theorem weightsRoot_of_declaration (hw : r.declared.window = some w) (hw' : r'.declared.window = some w)
    (version : wVersion w = .ok W_VERSION) (h : OneOperandPass r.passes p a x)
    (h' : OneOperandPass r'.passes p' a' x') : a = a' ∧ x = x' ∧ p.weightsRoot = p'.weightsRoot := by
  obtain ⟨rfl, rfl⟩ := (r.declares hw version h).unique (r'.declares hw' version h')
  refine ⟨rfl, rfl, ?_⟩
  obtain ⟨man, -, hman⟩ := mapM_ok_mem (planMeans _ _ r.decoded.planned).2.1 p
    (show p ∈ r.passes by rw [h.one]; exact List.mem_singleton_self p)
  obtain ⟨man', -, hman'⟩ := mapM_ok_mem (planMeans _ _ r'.decoded.planned).2.1 p'
    (show p' ∈ r'.passes by rw [h'.one]; exact List.mem_singleton_self p')
  have e := (load_salt hman).2
  have e' := (load_salt hman').2
  rw [h.root] at e
  rw [h'.root] at e'
  exact Except.ok.inj (e.symm.trans e')

end Declared

/-- Two accepted runs of one pass each, at one first challenge and one fixed operands' root, have the same salt, or two
messages hashed in checking the salt coin's openings of one of them collide. -/
theorem salt_of_root {r r' : AcceptedRun Boundary.bytes P select} {k : Coins}
    (hk : (bytes? r.transcript.salt).bind Coins.ofChallenge? = some k)
    (hk' : (bytes? r'.transcript.salt).bind Coins.ofChallenge? = some k) {p p' : Pass} (one : r.passes = [p])
    (one' : r'.passes = [p']) (root : p.weightsRoot = p'.weightsRoot) : p.salt = p'.salt ∨ r.CoinBreak k ∨ r'.CoinBreak k := by
  rcases r.salt_tied hk with tied | col
  · rcases r'.salt_tied hk' with tied' | col'
    · have e := tied p (by rw [one]; exact List.mem_singleton_self p)
      rw [root] at e
      exact .inl (Except.ok.inj (e.symm.trans (tied' p' (by rw [one']; exact List.mem_singleton_self p'))))
    · exact .inr (.inr col')
  · exact .inr (.inl col)

/-- **The salt is a function of the declaration and the first challenge.** Two accepted runs of `pearl Boundary.bytes`
at one first challenge, whose declarations hold the same version-2 record, each of one pass committing one fixed
operand, have the same salt; or two messages hashed in checking the salt coin's openings of one of them collide. Nothing
the prover sends after the challenge enters: with `sound_tied`, the tiles' equations of such a run are fixed by its
declaration and the first challenge. Kinds of assumption: none, and one exhibited collision. -/
theorem salt_of_declaration {r r' : AcceptedRun Boundary.bytes P select} {k : Coins}
    (hk : (bytes? r.transcript.salt).bind Coins.ofChallenge? = some k)
    (hk' : (bytes? r'.transcript.salt).bind Coins.ofChallenge? = some k) {w : Lean.Json}
    (hw : r.declared.window = some w) (hw' : r'.declared.window = some w) (version : wVersion w = .ok W_VERSION)
    {p p' : Pass} {a a' : ℕ} {x x' : ByteArray} (h : OneOperandPass r.passes p a x)
    (h' : OneOperandPass r'.passes p' a' x') :
    p.salt = p'.salt ∨ r.CoinBreak k ∨ r'.CoinBreak k :=
  salt_of_root hk hk' h.one h'.one (weightsRoot_of_declaration hw hw' version h h').2.2

/-! ## One pass, several fixed operands -/

/-- The passes are one pass `p`, which states a root for each fixed operand a call of it reads and for no other, each
operand once. -/
structure OperandsPass (passes : List Pass) (p : Pass) : Prop where
  one : passes = [p]
  read : ∀ ax ∈ p.weightRoots, ∃ u ∈ p.records, u.matmul.weight = ax.1
  committed : ∀ u ∈ p.records, (p.weightRoots.lookup u.matmul.weight).isSome
  distinct : (p.weightRoots.map (·.1)).Nodup

/-- **The fixed operands' root is the declaration's, for one pass of any number of operands.** Two accepted runs
whose declarations hold the same version-2 record, each of one pass (`OperandsPass`), commit the same operands under the
same roots, in whatever order their manifests state them, and have the same fixed operands' root. No collision
enters: the root folds the stated roots in the operands' order (`weightsRoot_perm`). -/
theorem weightsRoot_of_declaration_operands {B : Boundary} {r r' : AcceptedRun B P select} {w : Lean.Json}
    {p p' : Pass} (hw : r.declared.window = some w) (hw' : r'.declared.window = some w)
    (version : wVersion w = .ok W_VERSION) (h : OperandsPass r.passes p) (h' : OperandsPass r'.passes p') :
    p.weightRoots.Perm p'.weightRoots ∧ p.weightsRoot = p'.weightsRoot := by
  have tie : ∀ q : AcceptedRun B P select, q.declared.window = some w →
      q.input.tie = some (windowOf w q.decoded.coins q.decoded.manifests q.declared.rounds) := fun q hq => by
    simp [AcceptedRun.input, inputOf, hq]
  have perm : p.weightRoots.Perm p'.weightRoots :=
    (List.perm_ext_iff_of_nodup (List.Nodup.of_map _ h.distinct) (List.Nodup.of_map _ h'.distinct)).2
      fun ⟨a, x⟩ =>
        (mem_weightRoots_iff r.decoded.planned (tie r hw) version h.one h.read h.committed h.distinct a x).trans
          (mem_weightRoots_iff r'.decoded.planned (tie r' hw') version h'.one h'.read h'.committed h'.distinct a
            x).symm
  refine ⟨perm, ?_⟩
  obtain ⟨man, -, hman⟩ := mapM_ok_mem (planMeans _ _ r.decoded.planned).2.1 p
    (show p ∈ r.passes by rw [h.one]; exact List.mem_singleton_self p)
  obtain ⟨man', -, hman'⟩ := mapM_ok_mem (planMeans _ _ r'.decoded.planned).2.1 p'
    (show p' ∈ r'.passes by rw [h'.one]; exact List.mem_singleton_self p')
  have e := (load_salt hman).2
  have e' := (load_salt hman').2
  rw [weightsRoot_perm perm h.distinct] at e
  exact Except.ok.inj (e.symm.trans e')

/-- **The salt is a function of the declaration and the first challenge, for one pass of any number of operands**:
`salt_of_declaration` with `OperandsPass` in place of `OneOperandPass`. -/
theorem salt_of_declaration_operands {r r' : AcceptedRun Boundary.bytes P select} {k : Coins}
    (hk : (bytes? r.transcript.salt).bind Coins.ofChallenge? = some k)
    (hk' : (bytes? r'.transcript.salt).bind Coins.ofChallenge? = some k) {w : Lean.Json}
    (hw : r.declared.window = some w) (hw' : r'.declared.window = some w) (version : wVersion w = .ok W_VERSION)
    {p p' : Pass} (h : OperandsPass r.passes p) (h' : OperandsPass r'.passes p') :
    p.salt = p'.salt ∨ r.CoinBreak k ∨ r'.CoinBreak k :=
  salt_of_root hk hk' h.one h'.one (weightsRoot_of_declaration_operands hw hw' version h h').2

end Verity.Constructions.Pouw
