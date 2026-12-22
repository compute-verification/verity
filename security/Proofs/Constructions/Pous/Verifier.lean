import PousVerifier.RunProtocol
import Properties.Pous.EndToEndAt
import Proofs.Properties.Pous.SetupAccepts

/-!
# PoUS: the real verifier

`verify` is the deployed compiled check, unchanged: `RunProtocol.check` under S1's LMS (`SCHEMES`), the check onsite
Verity runs on PoUS's case (`RunProtocol.protocol`, `verity/pous/p2/v4/run`). Its parameters are the auditor's point,
designated session id and trusted memory-challenger keys; its commitment is setup's public outputs; its evidence is
the challenger's row-digest table, the signed session, and setup's commitment and `C*`. It accepts exactly when
setup accepts `C*` and publishes the commitment, and the composed check accepts the session
(`verify_iff`); it then publishes `certify` of the point.

The decoder tie, `decodeIsModel`, proves the deployed tree's open `DecodeIsModel`: the code's per-block decoder
`P2.decodeValue` is the ring model's `decBlock` at the identity labeling, at every width and modulus `p ≤ 2^w`, even or
odd. It is proved on numbers below `p` (a label's value, `σ_K` as `xor`), not through the ring lemmas, which need `p`
odd.
-/

set_option autoImplicit false

namespace Verity.Constructions.Pous

open PousVerifier MemoryAttester

/-- **The verifier**: PoUS's compiled check under S1's LMS. -/
abbrev verify : RunProtocol.Params → SetupProtocol.Public → RunProtocol.Evidence →
    Core.Outcome RunProtocol.Public Run.Point :=
  RunProtocol.check SCHEMES

theorem verify_eq : verify = RunProtocol.protocol.check := rfl

/-- **`verify` accepts exactly the runs the deployed checks accept** (`Pous.EndToEnd.AcceptedAt`: setup accepts `C*`
and publishes `pub`, and the composed check accepts the session), and publishes `certify` of the point. -/
theorem verify_iff (p : RunProtocol.Params) (pub : SetupProtocol.Public) (e : RunProtocol.Evidence)
    (out : RunProtocol.Public) (prof : Run.Point) :
    verify p pub e = .accept out prof ↔
      _root_.Pous.EndToEnd.AcceptedAt p.point p.trusted.toList e.setup.commitment e.setup.store pub e.digests
          e.session p.sessionId ∧ out = RunProtocol.certify p.point ∧ prof = p.point := by
  show RunProtocol.check SCHEMES p pub e = _ ↔ _
  unfold RunProtocol.check _root_.Pous.EndToEnd.AcceptedAt
  rw [← RunProtocol.accepts_iff]
  cases RunProtocol.accepts SCHEMES p.point p.trusted.toList e.setup.commitment e.setup.store pub e.digests e.session
    p.sessionId with
  | ok u => cases u; simp [eq_comm]
  | error r => simp

/-! ## The decoder tie -/

namespace Decoder

open _root_.Pous PousVerifier.Properties

theorem symm_testBit {w n : ℕ} (h : n < 2 ^ w) (i : Fin w) : (bitsEquiv w).symm ⟨n, h⟩ i = n.testBit i := by
  simp only [bitsEquiv, Equiv.symm_trans_apply, Equiv.arrowCongr_symm, Equiv.arrowCongr_apply, Equiv.refl_symm,
    Equiv.symm_symm, Function.comp_apply, Equiv.refl_apply]
  rw [Nat.testBit_eq_decide_div_mod_eq]
  have := finFunctionFinEquiv_symm_apply_val (m := 2) (n := w) ⟨n, h⟩ i
  generalize finFunctionFinEquiv.symm ⟨n, h⟩ i = f at this ⊢
  rcases Nat.mod_two_eq_zero_or_one (n / 2 ^ (i : ℕ)) with h2 | h2 <;> rw [h2] at this <;>
    fin_cases f <;> simp_all [finTwoEquiv]

theorem bitsVal_symm {w n : ℕ} (h : n < 2 ^ w) : bitsVal ((bitsEquiv w).symm ⟨n, h⟩) = n := by
  simp [bitsVal]

theorem val_bitsOfNat (w n : ℕ) : bitsVal (bitsOfNat w n) = n % 2 ^ w := by
  simp [bitsOfNat, bitsVal]

theorem eq_symm {w : ℕ} (x : Bits w) : x = (bitsEquiv w).symm ⟨bitsVal x, PousP2p.bitsVal_lt x⟩ := by
  simp [bitsVal]

theorem bitsVal_xor {w : ℕ} (r K : Bits w) :
    bitsVal (fun i => xor (r i) (K i) : Bits w) = bitsVal r ^^^ bitsVal K := by
  have hlt : bitsVal r ^^^ bitsVal K < 2 ^ w := Nat.xor_lt_two_pow (PousP2p.bitsVal_lt r) (PousP2p.bitsVal_lt K)
  have : (fun i => xor (r i) (K i) : Bits w) = (bitsEquiv w).symm ⟨_, hlt⟩ := by
    funext i
    rw [symm_testBit, Nat.testBit_xor, eq_symm r, eq_symm K, symm_testBit, symm_testBit, bitsVal_symm,
      bitsVal_symm]
  rw [this, bitsVal_symm]

variable {p : ℕ} [NeZero p]

theorem eltD_id {w : ℕ} {a : Bits w} (h : bitsVal a < p) : eltD (idLabeling p) a = (bitsVal a : ZMod p) := by
  simp only [eltD, h, ↓reduceDIte, Equiv.symm_apply_eq]
  apply Fin.ext
  rw [SecurityProofs.Accepts.idLabeling_val, ZMod.val_natCast, Nat.mod_eq_of_lt h]

theorem lab_id {w : ℕ} (hp : p ≤ 2 ^ w) (x : ZMod p) : bitsVal (lab w (idLabeling p) x) = x.val := by
  rw [lab, val_bitsOfNat, SecurityProofs.Accepts.idLabeling_val,
    Nat.mod_eq_of_lt ((ZMod.val_lt x).trans_le hp)]

theorem ringOp_id {w : ℕ} (hp : p ≤ 2 ^ w) (op : ZMod p → ZMod p → ZMod p) {a b : Bits w} (ha : bitsVal a < p)
    (hb : bitsVal b < p) :
    bitsVal (ringOp (idLabeling p) op a b) = (op (bitsVal a) (bitsVal b)).val := by
  simp only [ringOp, ha, hb, and_self, ↓reduceIte]
  rw [lab_id hp, eltD_id ha, eltD_id hb]

theorem d_lt (a : ℕ) : P2.d p a < p := by
  have hp := Nat.pos_of_ne_zero (NeZero.ne p)
  unfold P2.d P2.square
  split <;> exact Nat.mod_lt _ hp

theorem sqFix_id {w : ℕ} (hp : p ≤ 2 ^ w) {a s : Bits w} (hs : bitsVal s = bitsVal a * bitsVal a % p) :
    bitsVal (sqFix p a s) = P2.d p (bitsVal a) := by
  have hp0 := Nat.pos_of_ne_zero (NeZero.ne p)
  unfold sqFix negL P2.d P2.square
  rw [← hs]
  have hsp : bitsVal s < p := hs ▸ Nat.mod_lt _ hp0
  by_cases ho : bitsVal a % 2 = 1
  · simp only [ho, ↓reduceIte, beq_self_eq_true]
    by_cases h0 : bitsVal s = 0
    · simp [h0]
    · simp only [h0, ↓reduceIte]
      rw [val_bitsOfNat, Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by omega)]
  · have : (bitsVal a % 2 == 1) = false := by simpa using ho
    simp [ho, this]

omit [NeZero p] in
theorem sigmaK_id {w : ℕ} (K r : Bits w) : bitsVal (sigmaK p K r) = P2.sigma p (bitsVal r) (bitsVal K) := by
  unfold sigmaK P2.sigma
  rw [bitsVal_xor]
  split <;> simp_all [bitsVal_xor]

/-- **The decoder tie**: at every `p ≤ 2^w`, every block's keys `(K, t)` and every canonical `c < p`, the ring model's
`decBlock` at the identity labeling reads `P2.decodeValue p K t c mod 2^b`, the value the executable's setup decodes.
So setup's `Decodes` is `p2ring`'s decoder at `φ = id` with the code's keys. -/
theorem decodeIsModel : PousVerifier.Properties.DecodeIsModel := by
  intro B w p b _ hp keys j K c hK hc hk
  have ht : ((keys j).2 : ℕ) < p := (keys j).2.isLt
  have hp0 := Nat.pos_of_ne_zero (NeZero.ne p)
  have hcw : bitsVal (bitsOfNat w c) = c := by rw [val_bitsOfNat, Nat.mod_eq_of_lt (by omega)]
  simp only [decBlock, OracleAlgorithm.run, List.map, nthAns, List.getD_cons_zero, List.getD_cons_succ, ringRO, hk]
  generalize ((keys j).2 : ℕ) = t at *
  have h1 : bitsVal (ringOp (idLabeling p) (fun x1 x2 => x1 * x2) (bitsOfNat w c) (bitsOfNat w c)) = c * c % p := by
    have hc' : bitsVal (bitsOfNat w c) < p := by rw [hcw]; exact hc
    rw [ringOp_id hp _ hc' hc', ZMod.val_mul, hcw, ZMod.val_natCast, Nat.mod_eq_of_lt hc]
  have h2 := sqFix_id (a := bitsOfNat w c) hp (by rw [h1, hcw])
  rw [hcw] at h2
  have hKw : bitsVal (bitsOfNat w K) = K := by rw [val_bitsOfNat, Nat.mod_eq_of_lt hK]
  generalize hu : sigmaK p (bitsOfNat w K) (sqFix p (bitsOfNat w c)
    (ringOp (idLabeling p) (fun x1 x2 => x1 * x2) (bitsOfNat w c) (bitsOfNat w c))) = u
  have h3 : bitsVal u = P2.sigma p (P2.d p c) K := by rw [← hu, sigmaK_id, h2, hKw]
  have hup : bitsVal u < p := h3 ▸ SecurityProofs.Accepts.sigma_lt K (d_lt c)
  have h4 : bitsVal (ringOp (idLabeling p) (fun x1 x2 => x1 * x2) u u) = bitsVal u * bitsVal u % p := by
    rw [ringOp_id hp _ hup hup, ZMod.val_mul, ZMod.val_natCast, Nat.mod_eq_of_lt hup]
  have h5 := sqFix_id (a := u) hp h4
  have h6 : bitsVal (negL p (bitsOfNat w t)) = if t = 0 then 0 else p - t := by
    have htw : bitsVal (bitsOfNat w t) = t := by rw [val_bitsOfNat, Nat.mod_eq_of_lt (by omega)]
    unfold negL
    rw [htw]
    split
    · simp_all
    · rw [val_bitsOfNat, Nat.mod_eq_of_lt (by omega)]
  have h6p : bitsVal (negL p (bitsOfNat w t)) < p := by rw [h6]; split <;> omega
  have h5p : bitsVal (sqFix p u (ringOp (idLabeling p) (fun x1 x2 => x1 * x2) u u)) < p := h5 ▸ d_lt _
  rw [val_bitsOfNat, ringOp_id hp _ h5p h6p, ZMod.val_add, ZMod.val_natCast, ZMod.val_natCast,
    Nat.mod_eq_of_lt h5p, Nat.mod_eq_of_lt h6p, h5, h6, h3]
  unfold P2.decodeValue
  congr 1
  have hd := d_lt (p := p) (P2.sigma p (P2.d p c) K)
  split
  · subst t; simp
  · rw [Nat.add_sub_assoc (by omega)]

end Decoder

end Verity.Constructions.Pous
