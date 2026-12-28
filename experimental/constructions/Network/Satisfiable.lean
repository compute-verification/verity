import constructions.Network.Headline
import constructions.Network.Open

/-! What `payload` says of a scheme, and an instance of its hypotheses.

    `Break` is that a verifying signature exists on a digest the device did not sign, and the last break
    that two sequences of rows with one commitment exist; neither is of the messages of a run. So a
    commitment with finitely many values meets `payload`'s conclusion with no hypothesis
    (`commit_collides`, `payload_of_finite`), and off the breaks an accepted report fixes the bits of
    every execution of the family, whatever its own report holds (`payload_without_roots`): the
    hypothesis that the ingress roots are the same is not used, and the family has one payload.
    `satisfiable` is an instance off the breaks: symbolic primitives and two executions of one payload. -/
set_option autoImplicit false
namespace Constructions.Network
open Verity Verity.Accounting

variable {S : Scheme} {Op : Nat → Type} {C : CircuitDescription Op} {L : Type} {pl : Placement C L}

/-- **A commitment with finitely many values has two sequences of rows with one commitment.** -/
theorem commit_collides (all : List S.Word) (finite : ∀ x, x ∈ all) :
    ∃ rows rows' : List (List Bool), rows ≠ rows' ∧ S.commit rows = S.commit rows' := by
  refine Classical.byContradiction fun none => ?_
  have inj : ∀ rows rows' : List (List Bool), S.commit rows = S.commit rows' → rows = rows' := fun rows rows' eq =>
    Classical.byContradiction fun ne => none ⟨rows, rows', ne, eq⟩
  let words := (List.range (all.length + 1)).map fun n => S.commit (List.replicate n [])
  have unique : words.Nodup := List.nodup_range.map _ fun a b ne eq => ne (by
    simpa using congrArg List.length (inj _ _ eq))
  have := unique.length_le_of_subset (l₂ := all) fun x _ => finite x
  simp [words] at this
  omega

/-- **`payload`'s conclusion, with none of its hypotheses**, at every scheme whose words are finitely many,
    such as any digest of a fixed width. -/
theorem payload_of_finite (all : List S.Word) (finite : ∀ x, x ∈ all) (D D' : Device S) (p : Params S) (same : Prop) :
    (Break D p ∨ Break D' p ∨ ∃ rows rows' : List (List Bool), rows ≠ rows' ∧ S.commit rows = S.commit rows') ∨ same :=
  .inl (.inr (.inr (commit_collides all finite)))

variable {devices : L → Prop} {space : L → Nat} {rate : L → L → Nat} {a b : L}

/-- **`payload` without the hypothesis on the roots**, and with one of the two periods accepted: off the
    breaks the two executions received the same bits. The signatures in u's report verify, so off v's break
    v's device signed the same digests. -/
theorem payload_without_roots (p : Params S) {d : Declaration S} {r : List (Phase S)} {x : Answers S} (D D' : Device S)
    (q q' : Pebbling pl) (τ τ' : C.Trace) (tick : Stamp S.Word → Nat → Nat) (T : Nat)
    (accepted : accepts p d r x = true) (honest : D.Honest) (honest' : D'.Honest)
    (observes : D.Observes q τ a b tick T) (observes' : D'.Observes q' τ' a b tick T)
    (fits : q.Fits space rate) (fits' : q'.Fits space rate) (cut : Mediated devices rate a b) :
    (Break D p ∨ Break D' p ∨ ∃ rows rows' : List (List Bool), rows ≠ rows' ∧ S.commit rows = S.commit rows') ∨
      ∀ i, i < p.windows → ∀ e, entryAt p (p.first + i) = some e → ∀ j, j < T →
        (q.incoming devices (tick (e.stamp .ingress (p.first + i)) j)).map τ =
          (q'.incoming devices (tick (e.stamp .ingress (p.first + i)) j)).map τ' := by
  refine Classical.byCases .inl fun whole => .inr fun i lt e he j hj => ?_
  simp only [accepts, Bool.and_eq_true, beq_iff_eq] at accepted
  obtain ⟨y, _, -, -, win⟩ := windowsFrom_at _ _ _ _ accepted.1.2 i _ (List.getElem?_eq_getElem (by rw [accepted.1.1]; exact lt))
  simp only [window, he, Option.any_some, Bool.and_eq_true] at win
  have rows := win.1.2
  split at rows
  · next ri ro _ =>
    simp only [Bool.and_eq_true] at rows
    have listed := entryAt_mem he
    obtain ⟨rs, issued, commits, -⟩ := (held_attested D listed rows.1).resolve_left fun br => whole (.inl br)
    obtain ⟨rs', issued', commits', -⟩ := (held_attested D' listed rows.1).resolve_left fun br => whole (.inr (.inl br))
    have same : rs = rs' := Classical.byContradiction fun ne =>
      whole (.inr (.inr ⟨rs, rs', ne, commits.trans commits'.symm⟩))
    have seen : D.seen (e.stamp .ingress (p.first + i)) = D'.seen (e.stamp .ingress (p.first + i)) :=
      (honest _ _ _ _ issued).symm.trans (same.trans (honest' _ _ _ _ issued'))
    have bits := (observes _ rfl j hj).symm.trans ((congrArg (·[j]?) seen).trans (observes' _ rfl j hj))
    rw [q.ingress devices τ fits cut rfl, q'.ingress devices τ' fits' cut rfl]
    exact Option.some.inj bits
  · cases rows

/-! ## An instance off the breaks -/

namespace Symbolic

/-- Words as terms: a name, the commitment to rows, a rows head and a domain, each its own data. -/
inductive Term where
  | name (n : Nat)
  | rows (r : List (List Bool))
  | head (session : Term) (d : End) (window : Nat) (schedule wiring root : Term)
  | domain (session : Term) (d : End) (window : Nat) (schedule : Term)
  deriving DecidableEq

def ingress : List (List Bool) := [[true], [true]]
def egress : List (List Bool) := [[false]]

/-- What the attester signs in the one window, of the key's session 2: the heads of both ends' rows and
    the digest 8 for each of the three records. -/
def signed (d : End) (window : Nat) (digest : Term) : Bool :=
  window == 1 && (digest == .name 8 || (d == .ingress && digest == .head (.name 2) .ingress 1 (.name 77) (.name 0) (.rows ingress)) ||
    (d == .egress && digest == .head (.name 2) .egress 1 (.name 77) (.name 0) (.rows egress)))

@[reducible] def scheme : Scheme where
  Word := Term
  Key := Unit
  Sig := Unit
  Reg := List (Term × Term)
  verify _ st digest _ := st.session == .name 2 && signed st.end st.window digest
  head st schedule wiring root := .head st.session st.end st.window schedule wiring root
  domain st schedule := .domain st.session st.end st.window schedule
  commit := .rows
  id reg := .name reg.length
  names reg root domain := reg.contains (root, domain)

/-- The period is window 4, the key's session starting at window 3. -/
def params : Params scheme := ⟨[⟨(), .name 2, 3⟩], 4, 1, .name 77, 9⟩

def stamp (d : End) : Stamp Term := ⟨.name 2, d, 1⟩

def device : Device scheme where
  issued _ x := x = .rows (stamp .ingress) (.name 0) ingress ∨ x = .rows (stamp .egress) (.name 0) egress ∨
    ∃ d, x = .record (stamp d) (.name 8)
  seen st := if st.end = .ingress then ingress else egress

def report : List (Phase scheme) :=
  [⟨[⟨.name 8, ()⟩, ⟨.name 8, ()⟩, ⟨.name 8, ()⟩], [⟨.rows ingress, .name 0, ()⟩, ⟨.rows egress, .name 0, ()⟩]⟩]
def registration : List (Term × Term) :=
  [(.rows ingress, scheme.domain (stamp .ingress) (.name 77)), (.rows egress, scheme.domain (stamp .egress) (.name 77))]
def declaration : Declaration scheme := ⟨[registration], []⟩
def answers : Answers scheme := ⟨[⟨.name 2, true, 9⟩], []⟩

/-- Two input bits; the first is delivered twice over the one link into the device `true`. -/
def circuit : CircuitDescription fun _ => Unit := ⟨2, fun _ => .input, 0, Fin.elim0, .empty⟩
def placement : Placement circuit Bool := ⟨fun _ => false, fun _ => 0, fun m => nomatch m⟩
def run : Pebbling placement where
  held _ := []
  moves t := if t < 2 then [⟨false, true, (0 : Fin 2)⟩] else []
def oneWay (x y : Bool) : Nat := if x = false ∧ y = true then 1 else 0
/-- The bit delivered is true; the other, which stays where it is, tells the executions apart. -/
def trace (w : Bool) : circuit.Trace := fun g : Fin 2 => if g = 0 then true else w

theorem whole : ¬Break device params := by
  rintro (⟨e, ⟨s, d, n⟩, dg, _, -, verifies, unsigned⟩ | ⟨_, st, w, r, -, issued⟩ | ⟨st, w, r, w', r', same, differ⟩)
  · simp only [signed, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at verifies
    obtain ⟨rfl, rfl, (rfl | ⟨rfl, rfl⟩) | ⟨rfl, rfl⟩⟩ := verifies
    · exact unsigned ⟨_, .inr (.inr ⟨d, rfl⟩), rfl, rfl⟩
    · exact unsigned ⟨_, .inl rfl, rfl, rfl⟩
    · exact unsigned ⟨_, .inr (.inl rfl), rfl, rfl⟩
  · rcases issued with e | e | ⟨_, e⟩ <;> cases e
  · exact differ (by cases same; exact ⟨rfl, rfl⟩)

theorem honest : device.Honest := by
  rintro _ st _ rows (e | e | ⟨_, e⟩) <;> cases e <;> rfl

theorem observes (w : Bool) : device.Observes run (trace w) false true (fun _ j => j) 2 := by
  intro st at_ j lt
  match j, lt with
  | 0, _ | 1, _ => simp [device, at_, ingress, Pebbling.link, run, trace]

theorem fits : run.Fits (fun _ => 0) oneWay := by
  refine ⟨fun _ _ => Nat.le_refl _, fun t x y => ?_⟩
  unfold Pebbling.link run oneWay
  by_cases lt : t < 2 <;> cases x <;> cases y <;> simp [lt]

theorem cut : Mediated (fun x => x = true) oneWay false true := by
  refine ⟨by decide, rfl, fun u v out in_ _ => ?_⟩
  cases u <;> cases v <;> simp_all

end Symbolic

open Symbolic in
/-- **The hypotheses of `payload` hold together off every break**, over two executions with one payload:
    accepted, trusted, observed, within the rates, with no signature on what was not signed and a
    commitment that binds. By `payload_without_roots` no such family has two payloads. -/
theorem satisfiable : (∀ w : Bool, accepts params declaration report answers = true ∧ device.Honest ∧
      device.Observes run (trace w) false true (fun _ j => j) 2 ∧ run.Fits (fun _ => 0) oneWay) ∧
    Mediated (fun x => x = true) oneWay false true ∧ ¬Break device params ∧
    (¬∃ rows rows' : List (List Bool), rows ≠ rows' ∧ scheme.commit rows = scheme.commit rows') ∧
    (run.incoming (fun x => x = true) 0).map (trace true) = [true] ∧ trace true ≠ trace false :=
  ⟨fun w => ⟨by decide +kernel, honest, observes w, fits⟩, cut, whole, fun ⟨_, _, ne, same⟩ => ne (by cases same; rfl),
    by simp [Pebbling.incoming, run, trace]; exact ⟨(0 : Fin 2), rfl⟩, fun e => by have := congrFun e (1 : Fin 2); revert this; decide⟩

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
