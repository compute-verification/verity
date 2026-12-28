import constructions.Network.Sound
import security.Proofs.Protocols.Network

/-! The headline: the bits that entered the devices behind the attested link are the rows the
    report's roots commit, which the declaration names. It is the `payload` premise of Core's
    `Verity.Pebbling.coverage`, with the report's ingress roots as the network record. -/
set_option autoImplicit false
namespace Constructions.Network
open Verity

variable {S : Scheme} {Op : Nat → Type} {C : CircuitDescription Op} {L : Type} {pl : Placement C L}

/-- **Trust in the attester's device**: the rows it signs are the rows it saw. -/
def Device.Honest (D : Device S) : Prop :=
  ∀ key st wiring rows, D.issued key (.rows st wiring rows) → rows = D.seen st

/-- **Hardware, what the device observes**: at an ingress stamp, row j of the T it saw is the bits
    the link a → b delivered at the tick the clock gives that row, in order. -/
def Device.Observes (D : Device S) (q : Pebbling pl) (τ : C.Trace) (a b : L) (tick : Stamp S.Word → Nat → Nat)
    (T : Nat) : Prop :=
  ∀ st, st.end = .ingress → ∀ j, j < T → (D.seen st)[j]? = some ((q.link a b (tick st j)).map fun d => τ d.gate)

/-- The network record of a report: each window's ingress root. -/
def roots (r : List (Phase S)) : List (Option S.Word) := r.map fun x => x.rows.head?.map (·.root)

variable {devices : L → Prop} {space : L → Nat} {rate : L → L → Nat} {a b : L}

/-- **The ingress of one window.** On an accepted period, with the attester's device trusted, its rows
    the link's bits, and the link the only route into the devices that fits the rates: the report's
    ingress root of the window is the commitment of rows the declaration names under the window's
    domain, and row j is the bits that entered the devices at its tick; or a break. ONE execution,
    error 0. -/
theorem ingress (D : Device S) {p : Params S} {d : Declaration S} {r : List (Phase S)} {x : Answers S}
    (ok : accepts p d r x = true) (honest : D.Honest) {q : Pebbling pl} {τ : C.Trace}
    {tick : Stamp S.Word → Nat → Nat} {T : Nat} (observes : D.Observes q τ a b tick T)
    (fits : q.Fits space rate) (cut : Mediated devices rate a b) {i : Nat} {reg : S.Reg}
    (at_ : d.windows[i]? = some reg) :
    ∃ e root, entryAt p (p.first + i) = some e ∧ (roots r)[i]? = some (some root) ∧
      (Break D p ∨ ∃ rows, S.commit rows = root ∧
        S.names reg root (S.domain (e.stamp .ingress (p.first + i)) p.schedule) = true ∧
        ∀ j, j < T → rows[j]? =
          some ((q.incoming devices (tick (e.stamp .ingress (p.first + i)) j)).map τ)) := by
  obtain ⟨e, y, ri, ro, he, hy, rows, signed, -⟩ := attested D ok at_
  refine ⟨e, ri.root, he, by simp [roots, hy, rows], signed.imp_right ?_⟩
  rintro ⟨rs, issued, commits, named⟩
  refine ⟨rs, commits, named, fun j lt => ?_⟩
  rw [honest _ _ _ _ issued, observes _ rfl j lt, q.ingress devices τ fits cut rfl]

/-- **Headline: the report's ingress roots fix the ingress payload.** Over a family of accepted
    periods under one set of parameters, each with a trusted device whose rows are the link's bits:
    two periods whose reports hold the same ingress roots received the same bits at every tick of
    every window; or a break in one of them, or two different sequences of rows with one commitment.
    ONE pair of executions, error 0. -/
theorem payload {W : Type} (E : W → Prop) (p : Params S) (d : W → Declaration S) (r : W → List (Phase S))
    (x : W → Answers S) (D : W → Device S) (run : W → Pebbling pl) (τ : W → C.Trace)
    (tick : Stamp S.Word → Nat → Nat) (T : Nat)
    (accepted : ∀ w, E w → accepts p (d w) (r w) (x w) = true)
    (honest : ∀ w, E w → (D w).Honest)
    (observes : ∀ w, E w → (D w).Observes (run w) (τ w) a b tick T)
    (fits : ∀ w, E w → (run w).Fits space rate) (cut : Mediated devices rate a b) :
    ∀ u v, E u → E v → roots (r u) = roots (r v) →
      (Break (D u) p ∨ Break (D v) p ∨ ∃ rows rows' : List (List Bool), rows ≠ rows' ∧ S.commit rows = S.commit rows') ∨
      ∀ i, i < p.windows → ∀ e, entryAt p (p.first + i) = some e → ∀ j, j < T →
        ((run u).incoming devices (tick (e.stamp .ingress (p.first + i)) j)).map (τ u) =
          ((run v).incoming devices (tick (e.stamp .ingress (p.first + i)) j)).map (τ v) := by
  intro u v hu hv same
  refine Classical.byCases .inl fun whole => .inr fun i lt e he j hj => ?_
  have binds : ∀ rows rows' : List (List Bool), S.commit rows = S.commit rows' → rows = rows' := fun rows rows' eq =>
    Classical.byContradiction fun ne => whole (.inr (.inr ⟨rows, rows', ne, eq⟩))
  have registered : ∀ w, E w → ∃ reg, (d w).windows[i]? = some reg := fun w hw => by
    have ok := accepted w hw
    simp only [accepts, Bool.and_eq_true, beq_iff_eq] at ok
    exact ⟨_, List.getElem?_eq_getElem (by rw [ok.1.1]; exact lt)⟩
  obtain ⟨regu, atu⟩ := registered u hu
  obtain ⟨regv, atv⟩ := registered v hv
  obtain ⟨eu, ru, heu, hru, resu⟩ := ingress (D u) (accepted u hu) (honest u hu) (observes u hu) (fits u hu) cut atu
  obtain ⟨ev, rv, hev, hrv, resv⟩ := ingress (D v) (accepted v hv) (honest v hv) (observes v hv) (fits v hv) cut atv
  obtain rfl : eu = e := Option.some.inj (heu.symm.trans he)
  obtain rfl : ev = eu := Option.some.inj (hev.symm.trans he)
  obtain ⟨rowsu, cu, -, bitsu⟩ := resu.resolve_left fun br => whole (.inl br)
  obtain ⟨rowsv, cv, -, bitsv⟩ := resv.resolve_left fun br => whole (.inr (.inl br))
  obtain rfl : ru = rv := by rw [same] at hru; exact Option.some.inj (Option.some.inj (hru.symm.trans hrv))
  obtain rfl : rowsu = rowsv := binds _ _ (cu.trans cv.symm)
  exact Option.some.inj ((bitsu j hj).symm.trans (bitsv j hj))

end Constructions.Network
