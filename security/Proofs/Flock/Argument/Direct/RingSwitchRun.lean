import Proofs.Flock.Argument.Direct.MaskedRun
import Proofs.Flock.Argument.Prover.RingSwitch
import evidence.Constructions.Flock.Verifier.MaskedEqual

/-!
# The verifier's ring switch accepts what the honest prover recorded

`switchPhase_mirror`: the prover's ring-switch phase (`Prover.switchPhase`, for any way of sending) passed its rank
check, records its rounds, and sends each claim's vector; the verifier's ring switch (`Flock.ringSwitch`) on any claims
at the same points, run on those rounds, reads each of them wherever its slice equations hold. `ringSwitch_complete`:
for any variant of the verifier, they hold on the claims it reads after its sumchecks (`sumcheckClaims`), where its
values read as the prover's (`sumchecks_complete`) and the prover's claims are met by their vectors, which is the
algebra of the honest witness (`Replay.claims_switch`). `plain_ringSwitch_accepts` and `masked_ringSwitch_accepts` are
its two instances.
-/

set_option autoImplicit false

namespace FlockArgument.Direct

open Flock Transcript
open Verity.Local (steps)
open InferenceOnlyVerifier.Properties.SecurityProofs.BodiesOk (getElem!_push_lt getElem!_push_eq)
open Verity.Flock.Argument
open FlockSoundness.Refine (wOf)

section Mirror

variable {C : Type} (ch : Prover.Channel C)

theorem go_liftTM {α : Type} {x : TM α} {s : Prover.Talk C} {v : α} {t : Transcript} {c : C}
    (h : Prover.go (liftTM x : Prover.PM C α) s = .ok ((v, t), c)) : x s.1 = .ok (v, t) := by
  have e : Prover.go (liftTM x : Prover.PM C α) s = (x s.1 >>= fun a => pure (a, s.2)) := rfl
  rw [e] at h
  cases ex : x s.1 with
  | error _ => rw [ex] at h; cases h
  | ok a =>
    rw [ex] at h
    have h' : (Except.ok (a, s.2) : Except String _) = .ok ((v, t), c) := h
    rw [(Prod.mk.inj (Except.ok.inj h')).1]

/-- An action on what has been absorbed only, lifted into the prover, is the verifier's own. -/
theorem mirror_pending {α : Type} {x : TM α} (f : ByteArray → ByteArray) (a : α)
    (hx : ∀ u : Transcript, x u = .ok (a, { u with pending := f u.pending })) {s : Prover.Talk C} {v : α}
    {t : Transcript} {c : C} (h : Prover.go (liftTM x : Prover.PM C α) s = .ok ((v, t), c)) : Mirrors x s.1 v t := by
  have e := go_liftTM h
  rw [hx] at e
  cases e
  exact fun hs => ⟨List.prefix_refl _, hs, fun R _ => hx _⟩

theorem mirror_absorbSlices (xs : Array F128) {s : Prover.Talk C} {v : Unit} {t : Transcript} {c : C}
    (h : Prover.go (liftTM (Verifier.absorbSlices xs) : Prover.PM C Unit) s = .ok ((v, t), c)) :
    Mirrors (Verifier.absorbSlices xs) s.1 v t :=
  mirror_pending (fun q => xs.foldl F128.pushBytes (q ++ header 2 0 "flock-ring-switch-v0".toUTF8.size ++
    padded "flock-ring-switch-v0".toUTF8 ++ header 3 2 xs.size)) () (fun _ => rfl) h

/-- **The claims' rounds, paired**: the prover's first `n` claims send their vectors and draw their coins, and the
verifier's, on vectors that are the prover's and claims at the prover's points whose slice equations hold, read them. -/
theorem switches_mirror (send : Prover.Sends) (tr : Prover.Trace) (claims claims' : Array Claim)
    (rs : Array (Array F128)) :
    ∀ n (s : Prover.Talk C) res t c,
      Prover.go (steps (Prover.switchClaim ch send tr claims) n (#[], #[], #[])) s = .ok ((res, t), c) →
      res.1.size = n ∧ (∀ k < n, res.1[k]! = send.vector k (Prover.switchVec tr claims[k]!)) ∧
      ((∀ k < n, rs[k]! = res.1[k]!) → (∀ k < n, claims'[k]!.x = claims[k]!.x) →
        (∀ k < n, Verifier.sliceEquation k claims'[k]! rs[k]! = .ok ()) →
        Mirrors (steps (Verifier.switchStep claims' rs) n (#[], #[])) s.1 res.2 t)
  | 0, s, res, t, c, h => by
    obtain ⟨rfl, rfl, -⟩ := go_pure_ok h
    exact ⟨rfl, fun _ h => absurd h (Nat.not_lt_zero _), fun _ _ _ => Mirrors.pure _ _⟩
  | n + 1, s, res, t, c, h => by
    rw [steps_succ] at h
    obtain ⟨mid, h₁, h⟩ := go_bind_ok h
    obtain ⟨hsz, hvec, hmir⟩ := switches_mirror send tr claims claims' rs n s _ _ _ h₁
    unfold Prover.switchClaim Prover.switchCoins at h
    obtain ⟨r₁, h₂, h⟩ := go_bind_ok h
    obtain ⟨rfl, rfl, -⟩ := go_pure_ok h
    obtain ⟨r₂, h₃, h₄⟩ := go_bind_ok h₂
    unfold Prover.sampleVecP at h₄
    have m₁ := mirror_absorbSlices _ h₃
    have m₂ := mirror_squeeze ch 2 7 h₄
    have hlast : (mid.1.1.1.push (send.vector n (Prover.switchVec tr claims[n]!)))[n]! =
        send.vector n (Prover.switchVec tr claims[n]!) := by
      rw [← hsz]
      exact getElem!_push_eq _ _
    refine ⟨by simp [hsz], fun k hk => ?_, fun hrs hx hse => ?_⟩
    · rcases Nat.lt_succ_iff_lt_or_eq.mp hk with hk | rfl
      · rw [getElem!_push_lt _ _ (by rw [hsz]; exact hk), hvec k hk]
      · exact hlast
    · have hrsn : rs[n]! = send.vector n (Prover.switchVec tr claims[n]!) := by rw [hrs n (by omega), hlast]
      rw [steps_succ]
      refine (hmir (fun k hk => by rw [hrs k (by omega), getElem!_push_lt _ _ (by rw [hsz]; exact hk)])
        (fun k hk => hx k (by omega)) (fun k hk => hse k (by omega))).bind ?_
      unfold Verifier.switchStep
      have hse' := hse n (by omega)
      rw [hrsn] at hse' ⊢
      refine m₁.bind (Mirrors.lift hse' (m₂.bind ?_))
      rw [hx n (by omega)]
      exact Mirrors.pure _ _

/-- **The ring switch, paired.** -/
theorem ringSwitch_mirror (send : Prover.Sends) (tr : Prover.Trace) (claims claims' : Array Claim) (m : ℕ)
    {s : Prover.Talk C} {out : Array (Array F128) × F128 × Array Switched} {t : Transcript} {c : C}
    (hrun : Prover.go (Prover.ringSwitch ch send tr claims) s = .ok ((out, t), c)) :
    out.1.size = claims.size ∧ (∀ k < claims.size, out.1[k]! = send.vector k (Prover.switchVec tr claims[k]!)) ∧
      ∀ rs : Array (Array F128), (∀ k < claims.size, rs[k]! = out.1[k]!) → claims'.size = claims.size →
        (∀ k < claims.size, claims'[k]!.x = claims[k]!.x) →
        (∀ k < claims.size, Verifier.sliceEquation k claims'[k]! rs[k]! = .ok ()) →
        Mirrors (_root_.Flock.ringSwitch m claims' rs) s.1 out.2 t := by
  unfold Prover.ringSwitch at hrun
  obtain ⟨r₁, h₁, hrun⟩ := go_bind_ok hrun
  obtain ⟨r₂, h₂, hrun⟩ := go_bind_ok hrun
  obtain ⟨r₃, h₃, hrun⟩ := go_bind_ok hrun
  obtain ⟨rfl, rfl, -⟩ := go_pure_ok hrun
  obtain ⟨hsz, hvec, -⟩ := switches_mirror ch send tr claims claims' #[] claims.size _ _ _ _ h₂
  refine ⟨hsz, hvec, fun rs hrs hn hx hse => ?_⟩
  obtain ⟨-, -, hmir⟩ := switches_mirror ch send tr claims claims' rs claims.size _ _ _ _ h₂
  unfold Prover.sampleVecP at h₃
  rw [Verifier.ringSwitch_eq, hn]
  exact (mirror_label _ h₁).bind ((hmir hrs hx hse).bind ((mirror_squeeze ch 2 _ h₃).bind (Mirrors.pure _ _)))

/-- **The ring-switch phase, paired**: its rank check passed on the rounds so far, and its ring switch is paired. -/
theorem switchPhase_mirror (send : Prover.Sends) (st : Verifier.Reducing) (full : Prover.RankTest)
    (prior : Array (List F128)) (tr : Prover.Trace) (r : Prover.Reduced) (extras : Array Claim) (claims' : Array Claim)
    (m : ℕ) {s : Prover.Talk C} {out : Array (Array F128) × F128 × Array Switched} {t : Transcript} {c : C}
    (hrun : Prover.go (Prover.switchPhase ch send st full prior tr r extras) s = .ok ((out, t), c)) :
    Prover.rankCheck full prior (Prover.roundPoints st.m st.kLog s.1.rounds) = .ok () ∧
      out.1.size = (Prover.claimsOf st r extras).size ∧
      (∀ k < (Prover.claimsOf st r extras).size,
        out.1[k]! = send.vector k (Prover.switchVec tr (Prover.claimsOf st r extras)[k]!)) ∧
      ∀ rs : Array (Array F128), (∀ k < (Prover.claimsOf st r extras).size, rs[k]! = out.1[k]!) →
        claims'.size = (Prover.claimsOf st r extras).size →
        (∀ k < (Prover.claimsOf st r extras).size, claims'[k]!.x = (Prover.claimsOf st r extras)[k]!.x) →
        (∀ k < (Prover.claimsOf st r extras).size, Verifier.sliceEquation k claims'[k]! rs[k]! = .ok ()) →
        Mirrors (_root_.Flock.ringSwitch m claims' rs) s.1 out.2 t := by
  unfold Prover.switchPhase at hrun
  obtain ⟨r₁, h₁, hrun⟩ := go_bind_ok hrun
  have e₁ : r₁ = ((s.1, s.1), s.2) := by cases h₁; rfl
  subst e₁
  obtain ⟨r₂, h₂, hrun⟩ := go_bind_ok hrun
  obtain ⟨hrank, ht, hc⟩ := mirror_liftM h₂
  have e₂ : Prover.after_ r₂ = s := by
    show (r₂.1.2, r₂.2) = s
    rw [ht, hc]
    rfl
  rw [e₂] at hrun
  exact ⟨hrank, ringSwitch_mirror ch send tr _ claims' m hrun⟩

end Mirror

/-! ## The slice equations hold -/

section Complete

open Verity.Flock.Argument.Verifier (Variant sumcheckClaims)

variable {C : Type} (ch : Prover.Channel C)

theorem sliceEquation_ok {k : ℕ} {c : Claim} {s : Array F128} (h : dot (wOf c) s = c.value) :
    Verifier.sliceEquation k c s = .ok () := by
  unfold Verifier.sliceEquation
  show (if (dot (wOf c) s == c.value) = true then pure () else throw _ : V Unit) = _
  rw [h, FlockComplete.f128_beq_self]
  rfl

theorem get_two_zero {a b : Claim} {e : Array Claim} : (#[a, b] ++ e)[0]! = a := by
  simp [getElem!_def]

theorem get_two_one {a b : Claim} {e : Array Claim} : (#[a, b] ++ e)[1]! = b := by
  simp [getElem!_def, Array.getElem?_append]

theorem get_two_add {a b : Claim} {e : Array Claim} (k : ℕ) : (#[a, b] ++ e)[k + 2]! = e[k]! := by
  simp [getElem!_def, Array.getElem?_append]

/-- **The verifier's ring switch accepts the honest prover's**, for any variant of the verifier and any way of sending
its vectors as they are: on the claims its sumchecks leave, at the prover's points (`hz`, `hl`), whose values it holds as
the prover's true ones up to `R` (`hw`, `hc`, which `sumchecks_complete` gives), where a value so held and met by a
vector is the one the variant tests (`hcl`), and where each claim the prover opens is met by its vector (`hsw`), it reads
every round the prover's ring switch recorded. -/
theorem ringSwitch_complete (v : Variant) (st : Setup) {send : Prover.Sends} {R : v.Value → F128 → Prop}
    (hcl : ∀ a x (c : Claim) s, R a x → dot (wOf c) s = x → dot (wOf c) s = v.claimed a c s)
    (hvec : ∀ k x, send.vector k x = x) (st' : Verifier.Reducing) (hm : st'.m = st.m) (hk : st'.kLog = st.kLog)
    (full : Prover.RankTest) (prior : Array (List F128)) (tr : Prover.Trace) (r : Prover.Reduced)
    (extras : Array Claim)
    (hsw : ∀ c ∈ Prover.claimsOf st' r extras, dot (wOf c) (Prover.switchVec tr c) = c.value)
    (red : Verifier.Reduced v.Value) (hz : red.zerocheck = ⟨r.zc.z, r.zc.rho, r.zc.rRest⟩)
    (hl : red.lincheck = ⟨r.lc.rPrime, r.lc.rIn⟩) (hw : R red.w r.lc.w) (hc : R red.c r.zc.vC)
    {s : Prover.Talk C} {out : Array (Array F128) × F128 × Array Switched} {t : Transcript} {c : C}
    (hrun : Prover.go (Prover.switchPhase ch send st' full prior tr r extras) s = .ok ((out, t), c))
    (p : v.Proof) (hp : (v.inner p).ringSwitches = out.1) :
    Mirrors (_root_.Flock.ringSwitch st.m (sumcheckClaims v st p red ++ extras) (v.inner p).ringSwitches) s.1 out.2 t := by
  set claims := Prover.claimsOf st' r extras
  set rs := (v.inner p).ringSwitches
  obtain ⟨-, hsz, hvecs, hmir⟩ :=
    switchPhase_mirror ch send st' full prior tr r extras (sumcheckClaims v st p red ++ extras) st.m hrun
  -- the claims, one by one
  set c₀ : Claim := { value := 0, skip := skipWeights r.lc.rPrime, x := r.lc.rIn ++ r.zc.rho.extract (st.kLog - 6) (st.m - 6) }
  set c₁ : Claim := { value := 0, skip := skipWeights r.zc.z, x := r.zc.rRest }
  have hC : sumcheckClaims v st p red =
      #[{ c₀ with value := v.claimed red.w c₀ rs[0]! }, { c₁ with value := v.claimed red.c c₁ rs[1]! }] := by
    unfold sumcheckClaims abcClaims
    rw [hz, hl]
    rfl
  have hP : claims = #[{ c₀ with value := r.lc.w }, { c₁ with value := r.zc.vC }] ++ extras := by
    simp only [claims, Prover.claimsOf, abcClaims, hm, hk, c₀, c₁]
  have hrs : ∀ k < claims.size, rs[k]! = Prover.switchVec tr claims[k]! := fun k hk => by
    rw [show rs = out.1 from hp, hvecs k hk, hvec]
  have hmem : ∀ k < claims.size, dot (wOf claims[k]!) (Prover.switchVec tr claims[k]!) = claims[k]!.value :=
    fun k hk => hsw _ (by rw [getElem!_pos claims k hk]; exact Array.getElem_mem hk)
  have hsize : (sumcheckClaims v st p red ++ extras).size = claims.size := by rw [hC, hP]; simp
  have key : ∀ k < claims.size, (sumcheckClaims v st p red ++ extras)[k]!.x = claims[k]!.x ∧
      dot (wOf (sumcheckClaims v st p red ++ extras)[k]!) rs[k]! = (sumcheckClaims v st p red ++ extras)[k]!.value := by
    intro k hk'
    have hv := hmem k hk'
    rw [← hrs k hk'] at hv
    rw [hC]
    rw [hP] at hv ⊢
    rcases k with _ | _ | k
    · simp only [get_two_zero] at hv ⊢
      exact ⟨trivial, hcl red.w r.lc.w c₀ rs[0]! hw hv⟩
    · simp only [Nat.zero_add, get_two_one] at hv ⊢
      exact ⟨trivial, hcl red.c r.zc.vC c₁ rs[1]! hc hv⟩
    · simp only [Nat.add_assoc, Nat.reduceAdd, get_two_add] at hv ⊢
      exact ⟨trivial, hv⟩
  exact hmir rs (fun k hk => by rw [show rs = out.1 from hp]) hsize (fun k hk => (key k hk).1)
    (fun k hk => sliceEquation_ok (key k hk).2)

/-- **Flock's ring switch accepts the honest prover's**, where its sumchecks held the prover's two values. -/
theorem plain_ringSwitch_accepts (st : Setup) (st' : Verifier.Reducing) (hm : st'.m = st.m) (hk : st'.kLog = st.kLog)
    (prior : Array (List F128)) (tr : Prover.Trace) (r : Prover.Reduced) (extras : Array Claim)
    (hsw : ∀ c ∈ Prover.claimsOf st' r extras, dot (wOf c) (Prover.switchVec tr c) = c.value)
    (red : Verifier.Reduced F128) (hz : red.zerocheck = ⟨r.zc.z, r.zc.rho, r.zc.rRest⟩)
    (hl : red.lincheck = ⟨r.lc.rPrime, r.lc.rIn⟩) (hw : red.w = r.lc.w) (hc : red.c = r.zc.vC)
    {s : Prover.Talk C} {out : Array (Array F128) × F128 × Array Switched} {t : Transcript} {c : C}
    (hrun : Prover.go (Prover.switchPhase ch Prover.clear st' none prior tr r extras) s = .ok ((out, t), c))
    (p : _root_.Flock.Proof) (hp : p.ringSwitches = out.1) :
    Mirrors (_root_.Flock.ringSwitch st.m (sumcheckClaims Verifier.plain st p red ++ extras) p.ringSwitches) s.1
      out.2 t :=
  ringSwitch_complete ch Verifier.plain st (R := Eq) (fun _ _ _ _ h h' => h'.trans h.symm) (fun _ _ => rfl) st' hm hk
    none prior tr r extras hsw red hz hl hw hc hrun p hp

/-- **Masked Flock's ring switch accepts the honest prover's** at the points its sumchecks read: each claim's value is
what its vector gives, so every slice equation holds on any vector, and the rank check is a step of the prover's that
passed. -/
theorem masked_ringSwitch_accepts (st : Setup) (lay : Zk.PadLayout) (h : Array F128) (st' : Verifier.Reducing)
    (hm : st'.m = st.m) (hk : st'.kLog = st.kLog) (full : Prover.RankTest) (prior : Array (List F128))
    (tr : Prover.Trace) (r : Prover.Reduced) (extras : Array Claim)
    (hsw : ∀ c ∈ Prover.claimsOf st' r extras, dot (wOf c) (Prover.switchVec tr c) = c.value)
    (red : Verifier.Reduced Zk.Lin) (hz : red.zerocheck = ⟨r.zc.z, r.zc.rho, r.zc.rRest⟩)
    (hl : red.lincheck = ⟨r.lc.rPrime, r.lc.rIn⟩)
    {s : Prover.Talk C} {out : Array (Array F128) × F128 × Array Switched} {t : Transcript} {c : C}
    (hrun : Prover.go (Prover.switchPhase ch (Prover.behind lay h) st' full prior tr r extras) s = .ok ((out, t), c))
    (p : Zk.ZkProof) (hp : p.proof.ringSwitches = out.1) :
    Mirrors (_root_.Flock.ringSwitch st.m (sumcheckClaims Verifier.masked st p red ++ extras) p.proof.ringSwitches) s.1
      out.2 t :=
  ringSwitch_complete ch Verifier.masked st (R := fun _ _ => True) (fun _ _ _ _ _ _ => rfl) (fun _ _ => rfl) st' hm hk
    full prior tr r extras hsw red hz hl trivial trivial hrun p hp

end Complete

end FlockArgument.Direct
