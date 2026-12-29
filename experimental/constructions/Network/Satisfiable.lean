import constructions.Network.Headline
import constructions.Network.Honest
import constructions.Network.Open

/-! `headline` at digests of two bits, where collisions exist and anyone can sign: its hypotheses hold
    together, off its breaks two executions have different payloads, and each cheat below gives a break
    that is a pair of its own messages. Then an instance of `secrets`. -/
set_option autoImplicit false
namespace Constructions.Network
open Verity Verity.Accounting

namespace Small

/-- What a signature of a stamp adds to a digest. -/
def code (st : Stamp (Fin 4)) : Nat := st.session * 32 + (match st.end with | .ingress => 0 | .egress => 1 | .fails => 2) * 8 + st.window

/-- Every digest is two bits; the commitment is the number of true bits; anyone can compute a signature. -/
@[reducible] def scheme : Scheme where
  Word := Fin 4
  Key := Unit
  Sig := Nat
  Reg := List (Fin 4 × Fin 4)
  verify _ st digest sig := sig == code st * 4 + digest
  head _ _ wiring root := wiring + root
  domain st schedule := Fin.ofNat 4 (code st / 8) + schedule
  commit rows := Fin.ofNat 4 (rows.flatten.count true)
  id reg := Fin.ofNat 4 reg.length
  names reg root domain := reg.contains (root, domain)

/-- The period is window 4, the key's session 2 starting at window 3. -/
def params : Params scheme := ⟨[⟨(), 2, 3⟩], 4, 1, 1, 9⟩
def entry : Entry scheme := ⟨(), 2, 3⟩

/-- The ingress rows of a payload of two bits, one a tick, and the egress rows. -/
def rows (z : Bool × Bool) : List (List Bool) := [[z.1], [z.2]]
def egress : List (List Bool) := [[false]]

/-- The honest attester's report of a payload. -/
def report (z : Bool × Bool) : List (Phase scheme) :=
  (attest scheme params (fun _ st digest => code st * 4 + digest.val) 3 0 4 (rows z) egress).toList

/-- The attester's device where the payload is z: it signs its rows, and the digest 3 for each record. -/
def attester (z : Bool × Bool) : Attester scheme where
  issued _ := [.rows (entry.stamp .ingress 4) 0 (rows z), .rows (entry.stamp .egress 4) 0 egress] ++
    [.ingress, .egress, .fails].map fun d => .record (entry.stamp d 4) 3
  seen st := if st.end = .ingress then rows z else egress

/-- The registration names the roots of the report it reads. -/
def declaration (r : List (Phase scheme)) : Declaration scheme :=
  ⟨r.map fun x => (x.rows.zip [.ingress, .egress]).map fun (ρ, d) => (ρ.root, scheme.domain (entry.stamp d 4) 1), []⟩
def answers : Answers scheme := ⟨[⟨2, true, 9⟩], []⟩

/-- The two input bits, each delivered at its tick over the one link into the device `true`. -/
def circuit : CircuitDescription fun _ => Unit := ⟨2, fun _ => .input, 0, Fin.elim0, .empty⟩
def placement : Placement circuit Bool := ⟨fun _ => false, fun _ => 0, fun m => nomatch m⟩
def run : Pebbling placement where
  held _ := []
  moves t := if lt : t < 2 then [⟨false, true, (⟨t, lt⟩ : Fin 2)⟩] else []
def oneWay (x y : Bool) : Nat := if x = false ∧ y = true then 1 else 0
def trace (z : Bool × Bool) : circuit.Trace := fun g : Fin 2 => if g = 0 then z.1 else z.2

theorem honest (z : Bool × Bool) : (attester z).Honest := by
  intro _ st _ rs mem
  simp only [attester, List.map_cons, List.map_nil, List.cons_append, List.nil_append, List.mem_cons, Issue.rows.injEq,
    reduceCtorEq, List.not_mem_nil, or_false] at mem
  rcases mem with ⟨rfl, -, rfl⟩ | ⟨rfl, -, rfl⟩ <;> rfl

theorem observes (z : Bool × Bool) : (attester z).Observes run (trace z) false true (fun _ j => j) 2 := by
  intro st at_ j lt
  match j, lt with
  | 0, _ | 1, _ => simp [attester, at_, rows, Pebbling.link, run, trace]

theorem fits : run.Fits (fun _ => 0) oneWay := by
  refine ⟨fun _ _ => Nat.le_refl _, fun t x y => ?_⟩
  unfold Pebbling.link run oneWay
  by_cases lt : t < 2 <;> cases x <;> cases y <;> simp [lt]

theorem cut : Mediated (fun x => x = true) oneWay false true := by
  refine ⟨by decide, rfl, fun u v out in_ _ => ?_⟩
  cases u <;> cases v <;> simp_all

/-- The bits that entered the device at a tick. -/
theorem incoming (z : Bool × Bool) :
    (run.incoming (fun x => x = true) 0).map (trace z) = [z.1] ∧
      (run.incoming (fun x => x = true) 1).map (trace z) = [z.2] := by
  constructor <;> simp [Pebbling.incoming, run, trace]
  · exact ⟨(0 : Fin 2), rfl, fun h => absurd rfl h⟩
  · exact ⟨(1 : Fin 2), rfl, fun h => absurd h (by decide)⟩

/-- A signature anyone can compute on the head of rows with this wiring and root. -/
def signed (wiring root : Fin 4) : Rows scheme := ⟨root, wiring, code (entry.stamp .ingress 4) * 4 + (wiring + root).val⟩

/-- A report with other ingress rows. -/
def swap (r : List (Phase scheme)) (ρ : Rows scheme) : List (Phase scheme) := r.map fun x => { x with rows := x.rows.set 0 ρ }

end Small

open Small in
/-- **The hypotheses of `headline` hold together, with no break**, at each of the four payloads: accepted,
    trusted, observed, within the rates, and the report's rows give no break in either direction. -/
theorem satisfiable : Mediated (fun x => x = true) oneWay false true ∧ ∀ z : Bool × Bool,
    accepts params (declaration (report z)) (report z) answers = true ∧ (attester z).Honest ∧
      (attester z).Observes run (trace z) false true (fun _ j => j) 2 ∧ run.Fits (fun _ => 0) oneWay ∧
      ((report z).all fun x => (x.rows.zip [.ingress, .egress]).all fun (ρ, d) =>
        ((attester z).broken params entry 4 d ρ).isNone) = true :=
  ⟨cut, fun z => ⟨by rcases z with ⟨_ | _, _ | _⟩ <;> decide +kernel, honest z, observes z, fits, by rcases z with ⟨_ | _, _ | _⟩ <;> decide +kernel⟩⟩

open Small in
/-- **Two payloads off the breaks.** Two of `satisfiable`'s executions, under one set of parameters, whose
    devices received different bits: neither report gives a break and the rows the devices saw are no
    collision, though the commitment has collisions. The two roots differ: `payloads` needs them equal. -/
theorem distinct : (run.incoming (fun x => x = true) 0).map (trace (true, true)) ≠
      (run.incoming (fun x => x = true) 0).map (trace (false, false)) ∧
    ¬Collision scheme (rows (true, true)) (rows (false, false)) ∧
    Collision scheme (rows (true, false)) (rows (false, true)) ∧
    (ingressRows (report (true, true)) 0).map (·.root) ≠ (ingressRows (report (false, false)) 0).map (·.root) :=
  ⟨by rw [(incoming _).1, (incoming _).1]; decide, fun c => absurd c.2 (by decide), ⟨by decide, by decide⟩, by decide +kernel⟩

open Small in
/-- **Unaccepted, the conclusion fails.** The device saw (true, true); the report has another root under
    the signature of the device's. It is refused, its rows give no break that holds, and the rows that
    open its root are neither the payload nor in collision with what the device saw. -/
theorem refused : let ρ : Rows scheme := { signed 0 2 with root := 0 }
    let r := swap (report (true, true)) ρ
    accepts params (declaration r) r answers = false ∧ ingressRows r 0 = some ρ ∧
      ¬(attester (true, true)).Broken params entry 4 .ingress ρ ∧ scheme.commit (rows (false, false)) = ρ.root ∧
      ¬Collision scheme (rows (false, false)) (rows (true, true)) ∧ rows (false, false) ≠ rows (true, true) := by
  refine ⟨by decide +kernel, rfl, ?_, by decide, fun c => absurd c.2 (by decide), by decide⟩
  rintro ⟨b, is, holds⟩
  have none : ((attester (true, true)).broken params entry 4 .ingress { signed 0 2 with root := 0 }).any
    (·.holds (attester (true, true)) params) = false := by decide +kernel
  rw [is] at none
  exact Bool.false_ne_true (none.symm.trans holds)

open Small in
/-- **Each cheat's break is its own messages.** The device saw (true, true) and the run is accepted.
    `forged`: the report is another payload's, and the break is its signature on a head the device never
    signed. `collided`: the report moves two from the root to the wiring, and the break is the two heads. -/
theorem cheats :
    (accepts params (declaration (report (false, false))) (report (false, false)) answers = true ∧
      ingressRows (report (false, false)) 0 = some (signed 0 0) ∧
      (attester (true, true)).broken params entry 4 .ingress (signed 0 0) =
        some (.forged () (entry.stamp .ingress 4) 0 (signed 0 0).signature) ∧
      Break.holds (attester (true, true)) params (.forged () (entry.stamp .ingress 4) 0 (signed 0 0).signature) = true) ∧
    (accepts params (declaration (swap (report (true, true)) (signed 2 0))) (swap (report (true, true)) (signed 2 0))
        answers = true ∧
      (attester (true, true)).broken params entry 4 .ingress (signed 2 0) =
        some (.collided (entry.stamp .ingress 4) 0 2 2 0) ∧
      Break.holds (attester (true, true)) params (.collided (entry.stamp .ingress 4) 0 2 2 0) = true) :=
  ⟨⟨by decide +kernel, rfl, rfl, by decide +kernel⟩, by decide +kernel, rfl, by decide +kernel⟩

open Small in
/-- **Opened to other rows**: the honest report of (true, false), accepted with no break, and rows of
    another payload that open its root: they and the rows the device saw are the collision. -/
theorem opened : ingressRows (report (true, false)) 0 = some (signed 0 1) ∧
    scheme.commit (rows (false, true)) = (signed 0 1).root ∧
    Collision scheme (rows (false, true)) ((attester (true, false)).seen (entry.stamp .ingress 4)) :=
  ⟨rfl, by decide, by decide, by decide⟩

/-- **The hypotheses of `secrets` hold together** where the secrets are fewer than their type holds: the
    schedule, the lengths and one window's observation, a bit each, and a secret that is all three. K is 3,
    so at most 8 values, of a type with infinitely many. `Explained` and `Counted` are still to be proved of
    a real run. -/
theorem secrets_satisfiable :
    let E : Nat × Nat × Nat → Prop := fun w => w.1 < 2 ∧ w.2.1 < 2 ∧ w.2.2 < 2
    let units : List Terms := [⟨1, 1, 0, 1, 0⟩]
    Explained E id (·.1) (·.2.1) (fun _ => ()) (fun w _ => w.2.2) units.length ∧
      Counted E (·.1) (·.2.1) (fun _ => ()) (fun w _ => w.2.2) [1] 0 units ∧ E (1, 0, 1) ∧ K [1] 0 units = 3 := by
  refine ⟨fun u v _ _ s l _ o => Prod.ext s (Prod.ext l (o 0 (by decide))), ⟨?_, ?_, ?_, fun i lt => ?_⟩, by decide, by decide⟩
  · exact ⟨[0, 1], by decide, fun w h => by have := h.1; simp; omega⟩
  · exact ⟨[0, 1], by decide, fun w h => by have := h.2.1; simp; omega⟩
  · exact ⟨[()], by decide, fun _ _ => by simp⟩
  · obtain rfl : i = 0 := by simpa using lt
    exact ⟨[0, 1], (by decide : 2 ≤ Terms.count ⟨1, 1, 0, 1, 0⟩), fun w h => by have := h.2.2; simp; omega⟩

end Constructions.Network
