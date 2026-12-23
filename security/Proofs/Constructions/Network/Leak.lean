import Proofs.Certifier.MonitoringPeriod
import Proofs.Constructions.Network.Verifier

/-!
# Network accounting: what the period check's `K` bounds

The leak theorem (`NetTiming.Guarantees.MonitoringPeriodLeakAccepted`, imported) counts the secrets of a covert sender in
the server; the period check publishes `K`. `secrets_le` joins them.
-/

set_option autoImplicit false

namespace Verity.Constructions.Network

open Claims Claims.Sampling NetTiming
open Claims.SamplingGeneric (Arg Compiled)
open NetworkVerifier.Period

/-- The run the leak theorem is about: a compiled sampled verifier, the public layout of each statement, the windows'
registrations, the attester's code run on the server's state, and a covert sender's secrets with their decoder. -/
structure Run where
  {Coin : Type} [fin : Fintype Coin] [ne : Nonempty Coin] [inh : Inhabited Coin] {A : Arg Coin}
  H : Msg → Msg
  D : Compiled Coin A
  (L K S : ℕ)
  lay : AuditStatement → BoundaryGates L S
  k : AuditStatement → ℕ
  δ : ℝ
  reg : AuditStatement → Finset ℕ
  J : ℕ
  n : ℕ
  sw : Fin n → AuditStatement
  Pw : Fin n → Claims.Sampling.Partition
  ρ : Fin n → ℕ → Bool
  op : Fin n → List (List (Obs L K S)) → ℕ → List (Obs L K S) → List Bool
  β : Fin n → ℕ
  conns : ℕ
  (Cell Srv Dev Z : Type)
  arr : Srv → Fin conns → Arrivals Cell
  f : RecordFormat (Fin conns) Cell (Fin n → List (Obs L K S))
  tap : Dev
  run : Dev → CertifierSchedule (Fin conns) × Srv → (Fin conns → List (ℕ × CellView Cell)) × (Fin n → List (Obs L K S))
  cap : Fin conns → ℕ
  Ss : Set (CertifierSchedule (Fin conns))
  Zs : Set Z
  schedOf : Z → CertifierSchedule (Fin conns)
  srvOf : Z → Srv
  dec : (Fin conns → List (ℕ × CellView Cell)) → Z
  x : Z → Fin n → Msg
  wit : Z → Fin n → Wit
  tops : AuditStatement → List (Opening Bool)

attribute [instance] Run.fin Run.ne Run.inh

namespace Run
variable (R : Run)

/-- The attester's record of window `i` when the secret is `z`. -/
def seen (z : R.Z) (i : Fin R.n) : List (Obs R.L R.K R.S) := (R.run R.tap (R.schedOf z, R.srvOf z)).2 i

/-- The run's own shape: each window's partition, `β` over its possible incorrect sets, schedules within the caps and the
record format, and a decoder that recovers the secret from what the client receives. -/
structure Shaped : Prop where
  δ_nonneg : 0 ≤ R.δ
  parts : ∀ i, R.D.partition (R.sw i) = some (R.Pw i)
  bits : ∀ i, ∀ F ∈ incorrectSets (R.sw i).design (R.Pw i) R.δ, faultyBits (R.sw i).prog (R.Pw i) F ≤ R.β i
  caps : ∀ s ∈ R.Ss, ∀ c, s.cells c ≤ R.cap c
  fits : ∀ s ∈ R.Ss, R.f.fits s
  scheds : ∀ z ∈ R.Zs, R.schedOf z ∈ R.Ss
  decodes : ∀ z ∈ R.Zs, R.dec (R.run R.tap (R.schedOf z, R.srvOf z)).1 = z

/-- **Assumption: the attester runs its code** (`trusted-device`). -/
def Trusted : Prop := Verity.Assumptions.TrustedDevice R.tap R.run fun p => recordingCode R.f p.1 (R.arr p.2)

/-- **Assumption: the attester registers what it saw** at the statement's transfer gates (`CertifierRegisters`, open in the
lock). -/
def Registers : Prop := ∀ z ∈ R.Zs, ∀ i s, R.D.parse (R.x z i) = some s →
  CertifierRegisters R.H R.D.commit (R.lay s) (R.k s) (R.op i (runsBefore (R.run R.tap (R.schedOf z, R.srvOf z)).2 i)) s
    (R.tops s) (R.seen z i)

/-- Window `i` is good when the secret is `z`: the sampled audit's leak relation holds at the extracted witness, the
trace holds the registered values at the registered inputs, and the records are complete with jitter below `J`. -/
def Good (z : R.Z) (i : Fin R.n) : Prop :=
  ExecutionPhaseGood R.H R.D R.L R.K R.S R.lay R.k R.δ R.reg R.J (R.sw i) (R.ρ i) R.tops (R.x z i) (R.wit z i) (R.seen z i)

/-- **The gap: the check's numbers are at least the run's.** The period check takes its parameters' caps, jitter bound and
unregistered-input counts from its caller, and its counts of incorrect blocks from answers it does not verify. Each
clause bounds one factor of the leak theorem's count by the number the check read for it. -/
structure Counted (p : Params) (pub : Public) : Prop where
  windows : R.n = pub.units.size
  conns : p.cells = Array.ofFn R.cap
  schedules : R.Ss.encard ≤ ((∏ c, (R.cap c + 1) : ℕ) : ℕ∞)
  units : ∀ i : Fin R.n, ∀ t, pub.units[i.1]? = some t →
    (freeInputs (R.sw i).prog (R.lay (R.sw i)) (R.k (R.sw i)) \ R.reg (R.sw i)).card ≤ t.free ∧
    (incorrectSets (R.sw i).design (R.Pw i) R.δ).card ≤ atMost t.facts.units t.facts.wrong ∧
    R.β i ≤ t.faultyBits + t.faultyEntries ∧
    ∀ s sd scan, p.form = .rows s sd scan → R.J ^ R.k (R.sw i) ≤ p.jitter ^ scan.steps

end Run

/-- An accepted period's published terms: each unit's ceilings are of the counts it names, and the caps' term is counted
twice, for the schedules and for the lengths. -/
theorem public_terms {p : Params} {c : Commitment} {e : Evidence} {pub : Public} {prof : Profile}
    (h : periodCheck p c e = .accept pub prof) :
    pub.schedules = capsTerm p.cells ∧ pub.cells = capsTerm p.cells ∧
      ∀ s sd scan, p.form = .rows s sd scan → ∀ t ∈ pub.units,
        t.incorrectSets = clog2 (atMost t.facts.units t.facts.wrong) ∧ t.jitter = clog2 (p.jitter ^ scan.steps) := by
  obtain ⟨s, sd, scan, hform⟩ : ∃ s sd scan, p.form = .rows s sd scan := by
    cases hf : p.form with | rows s sd scan => exact ⟨s, sd, scan, rfl⟩
  obtain ⟨-, -, -, -, -, rfl⟩ := Properties.NetworkPeriod.check_rows hform h
  refine ⟨rfl, rfl, fun s' sd' scan' hf t ht => ?_⟩
  rw [hform] at hf
  cases hf
  obtain ⟨⟨f, u, b⟩, -, rfl⟩ := Array.mem_map.mp ht
  exact ⟨rfl, rfl⟩

theorem prod_bits (us : Array AuditTerms) :
    ∏ i : Fin us.size, 2 ^ us[i].bits = 2 ^ (us.map (·.bits)).foldl (· + ·) 0 := by
  have h : us.map (·.bits) = Array.ofFn fun i : Fin us.size => us[i].bits := by ext <;> simp
  rw [h, Properties.NetworkPeriod.foldl_ofFn, Finset.prod_pow_eq_pow_sum]

/-- **The leak theorem at the period check's `K`.** If the check accepts and publishes `pub`, and the run's quantities are
covered by the check's numbers, a covert sender's secrets whose every window is good number at most `2^K`. -/
theorem secrets_le {p : Params} {c : Commitment} {e : Evidence} {pub : Public} {prof : Profile}
    (h : periodCheck p c e = .accept pub prof) (R : Run) (shaped : R.Shaped) (trusted : R.Trusted)
    (registers : R.Registers) (sampled : R.D.KS R.H) (binds : R.D.commit.Binds R.H) (counted : R.Counted p pub) :
    {z | z ∈ R.Zs ∧ ∀ i, R.Good z i}.encard ≤ ((2 ^ pub.K : ℕ) : ℕ∞) := by
  obtain ⟨hs, hc, hu⟩ := public_terms h
  obtain ⟨s, sd, scan, hform⟩ : ∃ s sd scan, p.form = .rows s sd scan := by
    cases hf : p.form with | rows s sd scan => exact ⟨s, sd, scan, rfl⟩
  have hcaps : ∏ c, (R.cap c + 1) ≤ 2 ^ capsTerm p.cells := by
    rw [counted.conns, Properties.NetworkPeriod.capsTerm_ofFn]
    exact Properties.NetworkPeriod.caps_le _
  refine ((monitoringPeriodLeak R.H R.D sampled R.L R.K R.S R.lay R.k R.δ shaped.δ_nonneg R.reg R.J R.sw R.Pw shaped.parts
    R.ρ R.op R.β shaped.bits R.arr R.f R.tap R.run trusted R.cap R.Ss shaped.caps shaped.fits R.Zs R.schedOf R.srvOf
    shaped.scheds R.dec shaped.decodes R.x R.wit R.tops binds).2 registers).trans
    ((mul_le_mul' counted.schedules le_rfl).trans ?_)
  rw [← Nat.cast_mul, Nat.cast_le]
  have hunit : ∀ i : Fin R.n, 2 ^ (freeInputs (R.sw i).prog (R.lay (R.sw i)) (R.k (R.sw i)) \ R.reg (R.sw i)).card *
      (incorrectSets (R.sw i).design (R.Pw i) R.δ).card * 2 ^ R.β i * R.J ^ R.k (R.sw i) ≤
        2 ^ (pub.units[i.1]'(counted.windows ▸ i.2)).bits := by
    intro i
    have hi : i.1 < pub.units.size := counted.windows ▸ i.2
    obtain ⟨h1, h2, h3, h4⟩ := counted.units i _ (Array.getElem?_eq_getElem hi)
    obtain ⟨e1, e2⟩ := hu _ _ _ hform _ (Array.getElem_mem hi)
    have h5 := (h4 _ _ _ hform).trans (Properties.NetworkPeriod.le_two_pow_clog2 _)
    rw [← e2] at h5
    have h6 := h2.trans (Properties.NetworkPeriod.le_two_pow_clog2 _)
    rw [← e1] at h6
    calc _ ≤ 2 ^ _ * 2 ^ _ * 2 ^ (_ + _) * 2 ^ _ := Nat.mul_le_mul (Nat.mul_le_mul (Nat.mul_le_mul
          (Nat.pow_le_pow_right two_pos h1) h6) (Nat.pow_le_pow_right two_pos h3)) h5
      _ = _ := by rw [← pow_add, ← pow_add, ← pow_add]; congr 1; unfold AuditTerms.bits; omega
  have hprod : ∏ i : Fin R.n, 2 ^ (pub.units[i.1]'(counted.windows ▸ i.2)).bits =
      2 ^ (pub.units.map (·.bits)).foldl (· + ·) 0 := by
    rw [← prod_bits]
    exact Fintype.prod_equiv (finCongr counted.windows) _ _ fun _ => rfl
  calc _ ≤ 2 ^ capsTerm p.cells * (2 ^ capsTerm p.cells * 2 ^ (pub.units.map (·.bits)).foldl (· + ·) 0) :=
        Nat.mul_le_mul hcaps (Nat.mul_le_mul hcaps (hprod ▸ Finset.prod_le_prod fun i _ => hunit i))
    _ ≤ 2 ^ pub.K := by
        rw [← pow_add, ← pow_add]
        refine Nat.pow_le_pow_right two_pos ?_
        rw [Public.K, hs, hc]; omega

end Verity.Constructions.Network
