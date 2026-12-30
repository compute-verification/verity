module

public import Proofs.Constructions.PearlPlus.TicketProver
public import Proofs.Constructions.PearlPlus.Declared
public import constructions.Common.Break

/-!
# PoUW, the salt is tied to the first challenge

The first challenge is the verifier's randomness for the epoch's salt coin (`Coins.ofChallenge?`). `load` holds every pass's salt to the
stream of the salt coin its manifest opens against the commitment (`load_ok`), and the commitment opens to one coin
(`Properties.Pouw.Commit.coinBinding`). So in an accepted run every pass's salt is `PouwCommit.saltOf` of the challenge's
commitment, the challenge's salt coin and the pass's fixed operands' root, or two messages hashed in checking the coin's
openings collide (`AcceptedRun.salt_tied`).
-/

@[expose] public section

set_option autoImplicit false

namespace Verity.Constructions.PearlPlus

open Rounds
open PouwCommit PouwVerifier.PearlPlus Properties.Pouw.PearlPlus Properties.Pouw.Commit
open _root_.Constructions.Common (HashCollision)
open _root_.Pouw.PearlPlus.Sample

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
  obtain ⟨o, hso, ho⟩ := (load_ok h).salt _ rfl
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
  Verity.Constructions.PearlPlus.CoinBreak r.decoded.coins r.decoded.manifests k

/-- The coins the deployed boundary reads are those of the challenge's bytes: their commitment at epoch 0. -/
theorem coins_bytes {m : Message} {e : EpochCoins} (h : Boundary.bytes.coins m = some e) :
    ∃ c k, bytes? m = some c ∧ Coins.ofChallenge? c = some k ∧ e = .inproc (k.commitment 0) := by
  obtain ⟨c, hc, h⟩ := Option.bind_eq_some_iff.1 h
  obtain ⟨k, hk, h⟩ := Option.bind_eq_some_iff.1 h
  exact ⟨c, k, hc, hk, (Option.some.inj h).symm⟩

/-- Every pass of an accepted run is loaded from a manifest of its ticket. -/
theorem AcceptedRun.loaded {B : Boundary} (r : AcceptedRun B P select) :
    ∀ p ∈ r.passes, ∃ man ∈ r.decoded.manifests, load r.decoded.coins man = .ok p :=
  mapM_ok_mem (planMeans _ _ r.decoded.planned).2.1

/-- **The salt is tied to the first challenge.** In an accepted run every pass's salt is `saltAt` of the challenge's
coins and the pass's fixed operands' root, or two messages hashed in checking the salt coin's openings collide. -/
theorem AcceptedRun.salt_tied (r : AcceptedRun Boundary.bytes P select) {k : Coins}
    (hk : (bytes? r.transcript.salt).bind Coins.ofChallenge? = some k) :
    (∀ p ∈ r.passes, k.saltAt p.weightsRoot = .ok p.salt) ∨ r.CoinBreak k := by
  obtain ⟨b, hb, hkb⟩ := Option.bind_eq_some_iff.1 hk
  obtain ⟨_, _, hb', hk', hc⟩ := coins_bytes r.decoded.salt_eq
  cases hb.symm.trans hb'
  cases hkb.symm.trans hk'
  unfold Coins.ofChallenge? at hkb
  split at hkb
  swap
  · cases hkb
  obtain ⟨h32, h192⟩ := Coins.sizes hkb
  by_cases col : r.CoinBreak k
  · exact .inr col
  refine .inl fun p hp => ?_
  obtain ⟨man, hm, hman₀⟩ := r.loaded p hp
  have hman : load (.inproc (k.commitment 0)) man = .ok p := hc ▸ hman₀
  exact (load_salt_tied h32 h192 hman).resolve_right fun ⟨o, hso, h⟩ => col (coinBreak_isSome hm hman₀ hso h)

variable {Q R S : Type}

variable {Q R S : Type}

/-- **Soundness at the challenge's salt**, at every first challenge. There is one salt `x`, `saltAt` of the challenge's
coins at every pass's fixed operands' root, such that over a uniform sample an accepted run leaves the tiles that are not
good at `x` more than `epsilon` of the tickets with probability at most `DELTA`; or two of the prover's openings collide;
or two messages hashed in checking the salt coin's openings collide. -/
theorem sound_tied (H : Q → R) (s : S) (σ : TicketProver) (d salt : Message) {r₀ : AcceptedRun Boundary.bytes P select}
    (h₀ : σ.runs d salt r₀) (one : OneOperand r₀.passes) (served : P.testInstance = false) {k : Coins}
    (hk : (bytes? salt).bind Coins.ofChallenge? = some k) :
    (∃ x, (∀ p ∈ r₀.passes, k.saltAt p.weightsRoot = .ok x) ∧
      Claims.Pr (fun c : Sample r₀.passes P.draws => ∃ (r : AcceptedRun Boundary.bytes P select) (n : ℕ),
        σ.runs d salt r ∧ Drawn r₀.passes r.input r.opener c n ∧
        ¬ TicketShare r₀.passes (badTiles (fun _ : S => _root_.Pouw.PearlPlus.Bridge.bytesNat x) (runRoot r₀.passes) H s
          r₀.passes (σ.table d salt r₀).workload (σ.table d salt r₀).trace) (epsilon P.draws r.over DELTA)) ≤ (DELTA : ℝ)) ∨
      Rewound (σ.table d salt r₀) ∨ r₀.CoinBreak k := by
  rcases r₀.salt_tied (h₀.2.1 ▸ hk) with tied | col
  swap
  · exact .inr (.inr col)
  rcases ticketShare_answers (σ.table d salt r₀) H s fun _ _ _ _ _ _ _ => one with h | rew
  swap
  · exact .inr (.inl rew)
  refine .inl ⟨r₀.passes[0]!.salt, fun p hp => ?_, le_trans (_root_.Pouw.pr_mono ?_) h⟩
  · exact (tied p hp).trans (congrArg Except.ok ((planMeans _ _ r₀.decoded.planned).2.2.1 p hp))
  · rintro c ⟨r, n, hr, hD, hn⟩
    exact ⟨n, r.input, r.opener, r.decoded.plan, ⟨r, hr, rfl, rfl⟩, hD, served, r.decoded.planned, hn⟩

end Verity.Constructions.PearlPlus
