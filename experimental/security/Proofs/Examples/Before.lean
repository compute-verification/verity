import security.Proofs.Protocols.SPOT
import security.Proofs.Examples.Continuity
import verity.Semantics.Parties
import verity.Circuit.Growth

namespace Verity.Example
open Security Party
variable {Ω H : Type} {past : Ω → H}

section
variable {O : Inputs} {c b : Nat} {D W S : Type}
  (commit : D → W → Message c) (derive : D → Bits c → Bits b → S)
  (child : Schedule)
/-- Any child can follow the SPOT challenge, including a Flock exchange.
    Fix the prover's observation at publication. Subsequent inputs may vary. -/
theorem root_before :
    let s := (SPOT.level (O := O) c b commit derive).order.seq child
    ∀ (f : ∀ p, s.Sends O p) (t : Ω → s.Tape O),
      FixedBy past (fun w => (t w).1.1) →
      FixedBy past (fun w => (s.play f (t w)).1.1.get) := by
  intro s f t early
  exact (Schedule.before (a := .send Party.prover [verifier] c) (b := .challenge b)
    (O := O) (fun p => (f p).1) (fun w => (t w).1) early).map Message.get
end

/-- In PoUB the attester sends the query.
    The prover may be arbitrary. Its observation at this send is Unit.
    The rest of the attester's private audit may change with the query. -/
theorem receipt_before {Net : Type}
    (f : Ω → ∀ p, (Memory.bandwidth (Net := Net)).order.Sends (Memory.Obs Net) p)
    (t : Ω → (Memory.bandwidth (Net := Net)).order.Tape (Memory.Obs Net))
    (stable : FixedBy past (fun w => f w Party.prover)) :
    let s := (Memory.bandwidth (Net := Net)).order
    let history := fun w => s.visible Party.prover (s.play (f w) (t w))
    FixedBy (fun w => (past w, (history w).1)) (fun w => (history w).2.1) := by
  intro s history u v eq
  obtain ⟨h,seed⟩ := Prod.mk.inj eq
  have agree := congr (congrArg (fun (send : s.Sends (Memory.Obs Net) Party.prover) (bits : Bits 1) =>
    (send.2 bits |>.1 rfl ()).get) (stable h)) seed
  exact agree

/-- A new period cannot change earlier computed values. The wiring is
    the same in both runs. Only the earlier input gates must agree. -/
theorem circuit_before {Op : Nat → Type} (d e : CircuitDescription Op)
    (eval : ∀ {n}, Op n → (Fin n → Bool) → Bool) (growth : d.grows e)
    (x : Ω → e.Trace) :
    ∃ le : d.size ≤ e.size,
      (∀ i : d.Gate, d.computed i = false → FixedBy past (fun w => x w (i.castLE le))) →
      FixedBy past (fun w => e.evaluate eval (x w) ∘ Fin.castLE le) := by
  let le := growth.choose
  refine ⟨le,fun prior u v same => ?_⟩
  let early := x u ∘ Fin.castLE le
  obtain ⟨_,left⟩ := d.prefix_values e eval growth early (x u)
  obtain ⟨_,right⟩ := d.prefix_values e eval growth early (x v)
  exact (left fun _ _ => rfl).symm.trans (right fun i hi => prior i hi same)


/-- Same order of messages as SPOT and the same observation rule.
    This also covers plain Flock replies nested in a longer exchange. -/
theorem reply_before {O : Inputs} {S W : Type} {n : Nat}
    (reply : S → W → Message n) (bits : Nat) :
    let s := ((Parties.publish (O := O) n reply).andThen (Parties.random bits)).order
    ∀ (f : ∀ p, s.Sends O p) (t : Ω → s.Tape O),
      FixedBy past (fun w => (t w).1) → FixedBy past (fun w => (s.play f (t w)).1) := by
  intro s f t early
  exact Schedule.before (a := .send Party.prover [verifier] n) (b := .challenge bits)
    (O := O) f t early

section
variable {r k : Nat} (commit : Commit r k) (child : ProductProof (Obs k) r k)
    (send : H → ∀ p, (system commit child 2).order.Sends (Obs k) p)
    (salt : H → Bool)
    (later : H → Fin 4 → Bits child.order.challengeBits × Bits (13*k) × Memory.Clocks)

private def playSample (w : H × Fin 4) :=
  sample commit child (send w.1) (salt w.1) w.2 (later w.1 w.2)

local notation "run" => playSample commit child send salt later

/-- Same declaration across the four possible samples. Interior
    commitments can use the group. Changing just the member preserves them. -/
theorem stages :
    FixedBy Prod.fst (fun w => (Period.messages (run w)).declaration) ∧
    FixedBy (fun w => (w.1,(SPOT.messages (Period.messages (run w)).audit).group))
      (fun w => (SPOT.messages (Period.messages (run w)).audit).commitment) := by
  constructor
  · rintro ⟨h,i⟩ ⟨h',j⟩ (eq : h = h')
    subst h'
    exact (before_sample commit child (send h) (salt h) i j _ _).1
  · rintro ⟨h,i⟩ ⟨h',j⟩ eq
    obtain ⟨same,group⟩ := Prod.mk.inj eq
    change h = h' at same
    subst h'
    exact (before_sample commit child (send h) (salt h) i j _ _).2 group


/-- In this construction only M must be determined by the prefix and
    the declaration. We place no such restriction on the full trace.
    Support is exactly the binding and proof premise in readPeriod. -/
theorem one_of_four (histories : List H) (reg : H → Option (Bits k))
    (τ : H × Fin 4 → Bits 19)
    (bound : FixedBy (fun w => (w.1,(Period.messages (run w)).declaration)) (M ∘ τ))
    (support : ∀ w d, (system commit child 2).result verifier (reg w.1,()) (run w) = some d →
      supports commit child d (run w) (τ w)) :
    hits (histories.flatMap fun h => (List.finRange 4).map (Prod.mk h))
      (fun w => (system commit child 2).verify (reg w.1,()) (run w) = true ∧
        ∃ j, M (τ w) j) ≤ histories.length * 3 := by
  have early : FixedBy Prod.fst (M ∘ τ) := by
    intro u v same
    exact bound (Prod.ext same ((stages commit child send salt later).1 same))
  refine sampling histories (List.finRange 4) (M ∘ τ)
    (fun w => (system commit child 2).verify (reg w.1,()) (run w) = true)
    (fun w bad => ¬bad w.2) 3 early ?_ ?_
  · intro w ok
    obtain ⟨d,read,_,_,_,checked⟩ := readPeriod commit child _ _ ok
    have good := (checked (τ w) (support w d read)).2
    rw [show picked commit child (run w) = w.2 from picked_play ..] at good
    exact good
  · rintro h bad ⟨j,hj⟩
    refine Nat.le_trans (hits.mono _ (b := fun i => i ≠ j) ?_) ?_
    · exact fun i clean eq => clean (eq.symm ▸ hj)
    · rw [hits.count _ (fun i => i != j) (by intro i; simp)]
      clear hj
      revert j
      decide
end

section
private def encode : Commit 0 1 := Opening.encode
private def disclose : ProductProof (Obs 1) 0 1 := Opening.disclose (relation encode)
local notation "full" => system encode disclose 2

/-- Instantiate both premises for transparent commitments and direct
    disclosure. All senders can vary with the earlier history. -/
theorem transparent_four (histories : List H) (reg : H → Bits 1)
    (send : H → ∀ p, (full).order.Sends (Obs 1) p) (salt : H → Bool)
    (later : H → Fin 4 → Bits disclose.order.challengeBits × Bits 13 × Memory.Clocks) :
    let trial := playSample encode disclose send salt later
    let early := fun w => (Period.messages (trial w)).declaration
    let d := fun w => (⟨reg w.1,(early w).1 0,(early w).2⟩ : Declaration 1)
    hits (histories.flatMap fun h => (List.finRange 4).map (Prod.mk h))
      (fun w => (full).verify (some (reg w.1),()) (trial w) = true ∧
        ∃ j, M (readable (d w)).choose j) ≤ histories.length * 3 := by
  intro trial early d
  apply one_of_four encode disclose send salt later histories (fun h => some (reg h))
    (fun w => (readable (d w)).choose)
  · intro u v same
    have eq : d u = d v := by
      obtain ⟨h,a⟩ := Prod.mk.inj same
      change early u = early v at a
      simp only [d,h,a]
    exact congrArg (fun e : Declaration 1 => M (readable e).choose) eq
  · intro w e h
    change some (d w) = some e at h
    cases Option.some.inj h
    exact ⟨(readable _).choose_spec,Opening.disclose_establishes (O := Obs 1) (relation encode) _ _⟩
end

/-- An assignment chosen after the sample can always put the sole
    incorrect block elsewhere. The early premise rules this out. -/
theorem late_selection :
    let bad := fun i j : Fin 4 => j.val = (i.val + 1) % 4
    (∀ i, (∃ j, bad i j) ∧ ¬ bad i i) ∧ ¬ FixedBy (fun _ => ()) bad := by
  intro bad
  refine ⟨by decide, fun early => ?_⟩
  have impossible := congrFun (early (u := 0) (v := 1) rfl) 1
  exact (by decide : ¬bad 1 1) (impossible.mp (by decide))

/-- Simultaneous sends. Varying a challenge alone leaves the reply
    fixed. If the same bit has already been supplied as an observation,
    the prover can match it every time, even under this schedule. -/
theorem simultaneous :
    let s := (Schedule.send Party.prover [verifier] 1).par (.challenge 1)
    let f : ∀ p, s.Sends (fun _ => Bool) p := fun _ => (fun _ x => .pure fun _ => x, ())
    let msg := fun x c => (s.play f (x,fun _ => c)).1.get 0
    FixedBy Prod.fst (fun w : Bool × Bool => msg w.1 w.2) ∧
      (∀ c, msg c c = c) ∧ ¬FixedBy (fun _ => ()) (fun c => msg c c) := by
  intro s f msg
  exact ⟨fun _ _ same => same,fun _ => rfl,
    fun fixed => Bool.false_ne_true (fixed (u := false) (v := true) rfl)⟩

end Verity.Example
