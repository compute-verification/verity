import Proofs.Constructions.Network.Sound
import Proofs.Properties.Hash.Lms

/-!
# Network accounting: the rows check, which the relay runs

`rowsCheck` (`network-rows`, `verity/network-rows/v1`) reads each window's requests, responses and fails records, raw and then
certified, and audits their grids. It takes no declaration: the schedule it compares the egress with is the one that egress
shows. So what it establishes is `RowsRelation`, that some lane schedule within the registered limits explains the traffic,
and not `Relation` at a given opening.

* `rows_accepts_iff`: the accept, exactly. Its certificate clause, `Certifies`, is the records check's.
* `rows_sound`: an accept, at an honest attester whose signatures are unforged, gives `RowsRelation`, or a named collision.
* `rows_explained`: `Relation` then holds at some opening, read off the traffic. `explained` says that of any left-packed traffic.

`RowsComplete.lean` has the converse, and `rows_not_relation`, which separates the two relations.
-/

set_option autoImplicit false

namespace Verity.Constructions.Network

open NetworkVerifier (Direction RecordHead recordHead)
open NetworkVerifier.Check (Certified)
open NetworkVerifier.Records (Published RawGrid)
open NetworkVerifier.RowsAudit (roles bound recordsOf rowsParams auditOf gridOf)
open NetworkAttester.Rows (BlockGrid Cell Schedule)
open Properties.Certifier hiding Decodes recordsOf
open Properties.Certifier.Tree (CF)
open Properties.Certifier.CheckProofs (ba_beq)
open Properties.NetworkRecords (CertificateVerifies)
open Properties.NetworkRecords.CheckProofs (verifies_cert)

/-! ## The check -/

/-- The rows check, as deployed. -/
def rowsCheck := NetworkVerifier.RowsAudit.protocol.check

/-- The relayed link as a unit of the records check: one egress and one ingress link of its name, on the schedule's grid.
The sync set is the unit's one field the rows check has no value for; nothing below reads it. -/
def wire (p : NetworkVerifier.RowsAudit.Params) : NetworkVerifier.Check.Params where
  egress := #[p.link]
  ingress := #[p.link]
  windows := p.windows
  grid := gridOf p.schedule false
  ingressGrid := gridOf p.schedule false
  syncSet := ⟨[0], [1], by decide, by decide, by simp, by simp, by simp⟩
  lms := p.lms
  key := p.key
  session := p.session

variable {p : NetworkVerifier.RowsAudit.Params} {c : NetworkVerifier.Records.Commitment}

/-- **A window's raw record `g` in one role, held to its certified record**: the pair names the role, its link, direction
and window, and the certified one certifies `g`'s grid and status under the schedule's grid and digest. -/
def Bound (p : NetworkVerifier.RowsAudit.Params) (w : ℕ) (role : String × String × Direction)
    (raw cert : Option Published) (g : BlockGrid) : Prop :=
  raw = some (.raw role.1 w g.status g.grid) ∧ ∃ r, cert = some (.certified r) ∧
    (r.head.direction = role.2.2 ∧ r.head.link = role.2.1 ∧ r.head.window = w) ∧
    Certifies (wire p) role.2.2 role.2.1 w (gridOf p.schedule (role.1 == "fails")) p.digest g.grid g.status r

theorem bound_iff {w : ℕ} {role : String × String × Direction} {raw cert : Option Published} {g : BlockGrid} :
    bound p w role raw cert = .ok g ↔ Bound p w role raw cert g := by
  obtain ⟨name, link, d⟩ := role
  have names : ∀ {r : Certified}, (r.head.link == link && r.head.direction == d && r.head.window == (w : Int) &&
      r.certificate.link == link && r.certificate.direction == d && r.certificate.window == w) = true ↔
      (r.head.direction = d ∧ r.head.link = link ∧ r.head.window = w) ∧
        r.certificate.link = link ∧ r.certificate.direction = d ∧ r.certificate.window = w := by
    intro r; simp only [Bool.and_eq_true, beq_iff_eq]; tauto
  constructor
  · intro h
    unfold bound at h
    simp only [bind, Except.bind, pure, Except.pure, throw, throwThe, MonadExceptOf.throw] at h
    repeat' split at h
    all_goals try cases h
    rename_i hraw _ r hn _ dg hd hdg hcd hs
    obtain ⟨hh, hcl, hcdir, hcw⟩ := names.mp hn
    simp only [Bool.and_eq_true, beq_iff_eq] at hraw
    obtain ⟨rfl, rfl⟩ := hraw
    obtain ⟨H, hH, hHd⟩ : ∃ H, recordHead link d _ _ _ (gridOf p.schedule (_ == "fails")) p.digest true = .ok H ∧
        H.digest = .ok dg := by
      split at hd
      · cases hd
      · rename_i H hH
        refine ⟨H, hH, ?_⟩
        cases hx : H.digest with
        | error _ => rw [hx] at hd; cases hd
        | ok x => rw [hx] at hd; exact congrArg _ (Except.ok.inj hd)
    have hrd : r.head.digest = .ok dg := by
      cases hx : r.head.digest with
      | error _ => rw [hx] at hdg; cases hdg
      | ok x => rw [hx] at hdg; exact congrArg _ (ba_beq.mp hdg)
    have hv : NetworkVerifier.Check.verifies (wire p) r = true := by
      unfold NetworkVerifier.Check.verifies
      simp only [hh, hcl, hcdir, hcw, hrd, hcd, beq_self_eq_true, Bool.true_and]
      exact hs
    obtain ⟨dg', hc⟩ := (verifies_cert hh).mp hv
    obtain rfl : dg = dg' := Except.ok.inj (hrd.symm.trans hc.1)
    exact ⟨rfl, r, rfl, hh, dg, H, hc, hH, hHd⟩
  · rintro ⟨rfl, r, rfl, hh, dg, H, hc, hH, hHd⟩
    have hv := (verifies_cert hh).mpr ⟨dg, hc⟩
    obtain ⟨hrd, hcd, -, hcl, hcdir, hcw, -⟩ := hc
    have hs : r.certificate.signs p.lms p.key p.session = true := by
      unfold NetworkVerifier.Check.verifies at hv
      simp only [Bool.and_eq_true] at hv
      exact hv.2
    dsimp only at hH hh hcl hcdir hcw
    unfold bound
    simp only [names.mpr ⟨hh, hcl, hcdir, hcw⟩, hs, hH, hHd, hrd, hcd, bind, Except.bind, pure, Except.pure,
      Except.mapError, Except.toOption, beq_self_eq_true, Bool.and_self, ↓reduceIte]
theorem mapM_ok {α β : Type} {f : α → Except String β} : ∀ {l : List α} {l' : List β},
    l.mapM f = .ok l' ↔ List.Forall₂ (fun a b => f a = .ok b) l l'
  | [], l' => by simp [pure, Except.pure, eq_comm]
  | a :: l, l' => by
    rw [List.mapM_cons]
    cases ha : f a with
    | error e => simp [bind, Except.bind, List.forall₂_cons_left_iff, ha]
    | ok b =>
      cases hl : l.mapM f with
      | error e =>
        simp only [bind, Except.bind, List.forall₂_cons_left_iff, ha, reduceCtorEq, false_iff]
        rintro ⟨_, u, -, h, -⟩
        rw [← mapM_ok, hl] at h; cases h
      | ok bs =>
        simp only [bind, Except.bind, pure, Except.pure, Except.ok.injEq, List.forall₂_cons_left_iff, ha]
        constructor
        · rintro rfl; exact ⟨b, bs, rfl, mapM_ok.mp hl, rfl⟩
        · rintro ⟨_, u, rfl, h, rfl⟩
          rw [← mapM_ok, hl] at h; cases h; rfl

theorem mapM_ok_array {α β : Type} {f : α → Except String β} {l : Array α} {l' : Array β} :
    l.mapM f = .ok l' ↔ List.Forall₂ (fun a b => f a = .ok b) l.toList l'.toList := by
  rw [← mapM_ok, Array.mapM_eq_mapM_toList]
  cases h : l.toList.mapM f with
  | error e => simp [Functor.map, Except.map]
  | ok x => simp [Functor.map, Except.map, ← Array.toList_inj]

theorem mapM_range {β : Type} {f : ℕ → Except String β} {n : ℕ} {l : Array β} :
    (Array.range n).mapM f = .ok l ↔ ∃ h : l.size = n, ∀ i (hi : i < n), f i = .ok (l[i]'(h ▸ hi)) := by
  rw [mapM_ok_array, List.forall₂_iff_get]
  simp only [Array.toList_range, List.length_range, Array.length_toList, List.get_eq_getElem, List.getElem_range,
    Array.getElem_toList]
  exact ⟨fun ⟨h, k⟩ => ⟨h.symm, fun i hi => k i hi (h ▸ hi)⟩, fun ⟨h, k⟩ => ⟨h.symm, fun i hi _ => k i hi⟩⟩

/-- **The commitment holds the run's records**: for each window its requests, responses and fails, in that order, each raw
and then certified. -/
structure RunRecords (p : NetworkVerifier.RowsAudit.Params) (c : NetworkVerifier.Records.Commitment)
    (ing eg fa : Array BlockGrid) : Prop where
  records : c.records.size = 6 * p.windows
  requests : ∃ h : ing.size = p.windows, ∀ w (hw : w < p.windows),
    Bound p w ("requests", p.link, .ingress) c.records[6 * w]? c.records[6 * w + 1]? (ing[w]'(h ▸ hw))
  responses : ∃ h : eg.size = p.windows, ∀ w (hw : w < p.windows),
    Bound p w ("responses", p.link, .egress) c.records[6 * w + 2]? c.records[6 * w + 3]? (eg[w]'(h ▸ hw))
  fails : ∃ h : fa.size = p.windows, ∀ w (hw : w < p.windows),
    Bound p w ("fails", p.link ++ "-fails", .egress) c.records[6 * w + 4]? c.records[6 * w + 5]? (fa[w]'(h ▸ hw))

theorem recordsOf_iff {rs : Array (Array BlockGrid)} :
    recordsOf p c = .ok rs ↔ ∃ ing eg fa, rs = #[ing, eg, fa] ∧ RunRecords p c ing eg fa := by
  have hr : (roles p.link).zipIdx.toList = [(("requests", p.link, .ingress), 0), (("responses", p.link, .egress), 1),
      (("fails", p.link ++ "-fails", .egress), 2)] := by
    simp [roles, NetworkVerifier.Period.records]
  unfold recordsOf
  by_cases hsz : c.records.size = 6 * p.windows
  · simp only [hsz, beq_self_eq_true, ↓reduceIte]
    rw [mapM_ok_array, hr]
    simp only [List.forall₂_cons_left_iff, List.forall₂_nil_left_iff, mapM_range, bound_iff]
    constructor
    · rintro ⟨ing, _, h1, ⟨eg, _, h2, ⟨fa, _, h3, rfl, rfl⟩, rfl⟩, h⟩
      exact ⟨ing, eg, fa, Array.toList_inj.mp h, hsz, h1, h2, h3⟩
    · rintro ⟨ing, eg, fa, rfl, -, h1, h2, h3⟩
      exact ⟨ing, _, h1, ⟨eg, _, h2, ⟨fa, _, h3, rfl, rfl⟩, rfl⟩, rfl⟩
  · simp only [show (c.records.size == 6 * p.windows) = false by simpa using hsz, Bool.false_eq_true, ↓reduceIte, bind,
      Except.bind, throw, throwThe, MonadExceptOf.throw, reduceCtorEq, false_iff]
    rintro ⟨_, _, _, -, h⟩
    exact hsz h.records

/-- **The rows check accepts exactly the commitments whose every record is certified and whose grids pass the rows audit**,
the deployed `NetworkAttester.Rows.audit`. What passing means of the grids is `audit_facts`. -/
theorem rows_accepts_iff : (∃ pub prof, rowsCheck p c () = .accept pub prof) ↔
    ∃ ing eg fa, RunRecords p c ing eg fa ∧ ∃ sm, NetworkAttester.Rows.audit (rowsParams p.schedule) ing eg fa = .ok sm := by
  have key : (∃ pub prof, rowsCheck p c () = .accept pub prof) ↔ ∃ sm, auditOf p c = .ok sm := by
    change (∃ pub prof, NetworkVerifier.RowsAudit.check p c () = .accept pub prof) ↔ _
    unfold NetworkVerifier.RowsAudit.check
    cases auditOf p c <;> simp
  rw [key]
  unfold auditOf
  constructor
  · rintro ⟨sm, h⟩
    cases hr : recordsOf p c with
    | error _ => rw [hr] at h; cases h
    | ok rs =>
      obtain ⟨ing, eg, fa, rfl, hrun⟩ := recordsOf_iff.mp hr
      rw [hr] at h
      exact ⟨ing, eg, fa, hrun, sm, h⟩
  · rintro ⟨ing, eg, fa, hrun, sm, h⟩
    rw [recordsOf_iff.mpr ⟨ing, eg, fa, rfl, hrun⟩]
    exact ⟨sm, h⟩

/-! ## What the rows audit establishes -/

/-- **A lane schedule within the registered limits**, over `H` buckets: connections admitted in order, each with at most
`egress_cells` cells of data, and one with none admitted so late that the run ended in its delay. -/
structure LaneSchedule (q : NetworkAttester.Rows.Params) (H : ℕ) (s : Schedule) (data : Array (Array ByteArray)) : Prop where
  lanes : s.adm.size = data.size
  cells : s.cells = data.map fun d => NetworkAttester.Rows.laneCells q.slots d.size
  ordered : ∀ i, i + 1 < data.size → s.adm.getD i 0 ≤ s.adm.getD (i + 1) 0
  limit : ∀ i < data.size, (data.getD i #[]).size ≤ q.egressCells
  cut : ∀ i < data.size, (data.getD i #[]).size = 0 → H ≤ s.adm.getD i 0 + q.delay

/-- **The ingress grids are the schedule's**, by the deployed reading: complete left-packed rows of cells, whole groups of
`r` a connection, each connection's in consecutive buckets from its admission to its `END`'s (`ingressHolds`). -/
def IngressHeld (q : NetworkAttester.Rows.Params) (adm : Array ℕ) (ing : Array BlockGrid) : Prop :=
  ∃ frames cells conns, NetworkAttester.Rows.framesOf q (q.lanes * q.slots) "ingress" ing = .ok frames ∧
    NetworkAttester.Rows.cellsOf q "ingress" frames = .ok cells ∧
    (cells.toList.zipIdx.toArray.mapM fun (row, b) => NetworkAttester.Rows.connsOf q.slots "ingress" b row) = .ok conns ∧
    NetworkAttester.Rows.ingressHolds q.slots adm cells conns = .ok ()

theorem forIn_ok {α : Type} {f : α → Except String (ForInStep PUnit)} (yields : ∀ a x, f a = .ok x → x = .yield ⟨⟩) :
    ∀ {l : List α} {u : PUnit}, (forIn l PUnit.unit fun a _ => f a) = .ok u → ∀ a ∈ l, f a = .ok (.yield ⟨⟩)
  | [], _, _, _, h => nomatch h
  | b :: l, u, h, a, ha => by
    rw [List.forIn_cons] at h
    cases hb : f b with
    | error _ => rw [hb] at h; cases h
    | ok x =>
      obtain rfl := yields b x hb
      rw [hb] at h
      rcases List.mem_cons.mp ha with rfl | ha
      · exact hb
      · exact forIn_ok yields h a ha

theorem mapM_some_length {α β : Type} {f : α → Option β} :
    ∀ {l : List α} {l' : List β}, l.mapM f = some l' → l'.length = l.length
  | [], _, h => by cases h; rfl
  | a :: l, l', h => by
    simp only [List.mapM_cons, Option.bind_eq_bind, Option.pure_def, Option.bind_eq_some_iff, Option.some.injEq] at h
    obtain ⟨_, _, _, ht, rfl⟩ := h
    simp [mapM_some_length ht]

theorem egressOf_size (N : ℕ) (rows : Array (Array Cell)) :
    (NetworkAttester.Rows.egressOf N rows).1.size = N ∧ (NetworkAttester.Rows.egressOf N rows).2.size = N := by
  unfold NetworkAttester.Rows.egressOf
  refine List.foldlRecOn (motive := fun (x : Array (Option ℕ) × Array (Array ByteArray)) => x.1.size = N ∧ x.2.size = N) _ _
    (by simp) fun x hx y _ => ?_
  refine Array.foldl_induction (motive := fun _ (x : Array (Option ℕ) × Array (Array ByteArray)) => x.1.size = N ∧ x.2.size = N)
    hx fun i x hx => ?_
  dsimp only
  split <;> simpa using hx

/-- **What a passed rows audit says of the grids**: some lane schedule and data within the limits render the egress rows
cell for cell, and the ingress is that schedule's. -/
theorem audit_facts {q : NetworkAttester.Rows.Params} {ing eg fa : Array BlockGrid} {sm : NetworkAttester.Rows.Summary}
    (h : NetworkAttester.Rows.audit q ing eg fa = .ok sm) :
    ∃ data frames cells, NetworkAttester.Rows.framesOf q (q.lanes * q.slots) "egress" eg = .ok frames ∧
      NetworkAttester.Rows.cellsOf q "egress" frames = .ok cells ∧
      LaneSchedule q (eg.size * q.window) sm.schedule data ∧
      (∀ b < eg.size * q.window, cells.getD b #[] =
        (NetworkAttester.Rows.expectedRows q sm.schedule data (eg.size * q.window)).getD b #[]) ∧
      IngressHeld q sm.schedule.adm ing := by
  unfold NetworkAttester.Rows.audit at h
  simp only [bind, Except.bind, pure, Except.pure, throw, throwThe, MonadExceptOf.throw,
    Std.Legacy.Range.forIn_eq_forIn_range'] at h
  repeat' split at h
  all_goals try cases h
  rename_i _ frames hfr _ cells hce _ inF hinF _ inC hinC _ _ _ _ _ _ _ _ _ _ _ _ _ conns hconns _ _ adm hadm _ _ hord
    _ _ hlim _ hfind _ _ hing
  generalize hN : Array.foldl _ 0 _ = N at hadm hord hlim hfind ⊢
  obtain ⟨h1, h2⟩ := egressOf_size N cells
  have hsz : adm.size = N := by
    rw [Array.mapM_eq_mapM_toList, Option.map_eq_map, Option.map_eq_some_iff] at hadm
    obtain ⟨l, hl, rfl⟩ := hadm
    simpa [h1] using (mapM_some_length hl)
  have hord := forIn_ok (fun a x h => by split at h <;> cases h; rfl) hord
  have hlim := forIn_ok (fun a x h => by split at h; · cases h
                                         split at h <;> cases h; rfl) hlim
  refine ⟨(NetworkAttester.Rows.egressOf N cells).2, frames, cells, hfr, hce, ⟨hsz.trans h2.symm, rfl, fun i hi => ?_,
    fun i hi => ?_, fun i hi h0 => ?_⟩, fun b hb => ?_, inF, inC, conns, hinF, hinC, hconns, hing⟩
  · have := hord (i + 1) (by simp [List.mem_range'_1, Std.Legacy.Range.size]; omega)
    by_contra hn
    rw [Nat.not_le] at hn
    rw [ite_eq_left (by exact hn)] at this
    cases this
  · have := hlim i (by simp [List.mem_range'_1, Std.Legacy.Range.size]; omega)
    by_contra hn
    rw [ite_eq_left (by omega)] at this
    cases this
  · have := hlim i (by simp [List.mem_range'_1, Std.Legacy.Range.size]; omega)
    by_contra hn
    rw [Nat.not_le] at hn
    rw [ite_eq_right (by omega), ite_eq_left (by rw [h0]; exact Bool.and_eq_true_iff.mpr ⟨rfl, decide_eq_true hn⟩)] at this
    cases this
  · have hf := List.find?_eq_none.mp (Option.eq_none_iff_forall_ne_some.mpr fun b h => hfind b h) b (List.mem_range.mpr hb)
    simpa using hf

theorem readCell_encode {B : ℕ} {f : ByteArray} {c : Cell} (h : NetworkAttester.Rows.readCell B f = .ok c) :
    c.encode B = f := by
  unfold NetworkAttester.Rows.readCell at h
  simp only [bind, Except.bind, pure, Except.pure, throw, throwThe, MonadExceptOf.throw] at h
  have eq : ∀ {a b : ByteArray}, ¬(a != b) = true → a = b := fun h => ba_beq.mp (by simpa [bne] using h)
  repeat' split at h
  all_goals try cases h
  all_goals exact eq (by assumption)

/-- What `framesOf` holds of an accepted direction. -/
theorem framesOf_ok {q : NetworkAttester.Rows.Params} {S : ℕ} {what : String} {rs : Array BlockGrid}
    {F : Array (Array ByteArray)} (h : NetworkAttester.Rows.framesOf q S what rs = .ok F) :
    ∀ w (hw : w < rs.size), rs[w].status = none ∧ rs[w].grid.size = q.window ∧
      ∀ i < q.window, ∃ row, rs[w].grid[i]? = some row ∧ row.size = S ∧
        F[w * q.window + i]? = some (row.filterMap id) ∧ ∀ s < S, row[s]? = some (row.filterMap id)[s]? := by
  unfold NetworkAttester.Rows.framesOf at h
  simp only [bind, Except.bind, pure, Except.pure, throw, throwThe, MonadExceptOf.throw] at h
  split at h
  · cases h
  rename_i _ L hL
  obtain rfl := Except.ok.inj h
  rw [mapM_ok, List.forall₂_iff_get] at hL
  obtain ⟨hl, hL⟩ := hL
  simp only [List.length_zipIdx, Array.length_toList] at hl
  have one : ∀ w (hw : w < rs.size), rs[w].status = none ∧ rs[w].grid.size = q.window ∧
      ∃ hl : (L[w]'(by omega)).length = q.window, ∀ i (hi : i < q.window), ∃ row, rs[w].grid[i]? = some row ∧ row.size = S ∧
        (L[w]'(by omega))[i]'(hl ▸ hi) = row.filterMap id ∧ (row.extract 0 (row.filterMap id).size).all Option.isSome = true := by
    intro w hw
    have h := hL w (by simpa using hw) (by omega)
    simp only [List.get_eq_getElem, List.getElem_zipIdx, Array.getElem_toList, Nat.zero_add] at h
    split at h
    · cases h
    rename_i hst
    split at h
    swap
    · cases h
    rename_i hT
    have hT : rs[w].grid.size = q.window := by simpa using hT
    rw [mapM_ok, List.forall₂_iff_get] at h
    obtain ⟨hl', h⟩ := h
    simp only [List.length_zipIdx, Array.length_toList] at hl'
    refine ⟨by cases hs : rs[w].status with | none => rfl | some x => exact (hst x hs).elim, hT, by omega, fun i hi => ?_⟩
    have h := h i (by simp; omega) (by omega)
    simp only [List.get_eq_getElem, List.getElem_zipIdx, Array.getElem_toList, Nat.zero_add] at h
    split at h
    swap
    · cases h
    rename_i hr
    simp only [Bool.and_eq_true, beq_iff_eq] at hr
    exact ⟨_, Array.getElem?_eq_getElem (by omega), hr.1, (Except.ok.inj h).symm, hr.2⟩
  intro w hw
  obtain ⟨hst, hT, hlen, h⟩ := one w hw
  refine ⟨hst, hT, fun i hi => ?_⟩
  obtain ⟨row, hrow, hsz, hLi, hp⟩ := h i hi
  refine ⟨row, hrow, hsz, ?_, fun s hs => ?_⟩
  · have hb := Properties.CertifierDevice.Proofs.Lms.block_get (N := q.window) L (fun x hx => by
      obtain ⟨k, hk, rfl⟩ := List.getElem_of_mem hx
      exact (one k (by omega)).2.2.1) w (by omega)
    have := congrArg (·[i]?) hb
    simp only [List.getElem?_take, hi, ↓reduceIte, List.getElem?_drop] at this
    rw [List.getElem?_toArray, Nat.mul_comm, this, List.getElem?_eq_getElem (hlen ▸ hi), hLi]
  · have hc : (row.filterMap id).size = GridProofs.count row := by
      rw [GridProofs.count_eq, ← GridProofs.filterMap_length, ← Array.length_toList, Array.toList_filterMap]
    rw [hc] at hp
    have e := GridProofs.row_eq hp
    rw [← Array.getElem?_toList, e]
    by_cases hk : s < (row.filterMap id).size
    · rw [List.getElem?_append_left (by rw [List.length_map, Array.length_toList]; exact hk), List.getElem?_map,
        Array.getElem?_toList, Array.getElem?_eq_getElem hk, Option.map_some]
    · rw [List.getElem?_append_right (by rw [List.length_map, Array.length_toList]; omega), Array.getElem?_eq_none (by omega)]
      simp only [List.length_map, Array.length_toList, List.getElem?_replicate]
      rw [ite_eq_left (by omega)]

theorem cellsOf_ok {q : NetworkAttester.Rows.Params} {what : String} {F : Array (Array ByteArray)} {C : Array (Array Cell)}
    (h : NetworkAttester.Rows.cellsOf q what F = .ok C) {b : ℕ} {fs : Array ByteArray} (hb : F[b]? = some fs) :
    ∃ cs, C[b]? = some cs ∧ cs.map (·.encode q.cellBytes) = fs := by
  unfold NetworkAttester.Rows.cellsOf at h
  rw [mapM_ok_array, List.forall₂_iff_get] at h
  obtain ⟨hl, h⟩ := h
  obtain ⟨hb', rfl⟩ := Array.getElem?_eq_some_iff.mp hb
  simp only [List.length_zipIdx, Array.length_toList] at hl
  have hc : b < C.size := by omega
  have := h b (by simpa using hb') (by simpa using hc)
  simp only [List.get_eq_getElem, List.getElem_zipIdx, Array.getElem_toList, Nat.zero_add] at this
  rw [mapM_ok_array] at this
  refine ⟨C[b], Array.getElem?_eq_getElem hc, Array.toList_inj.mp ?_⟩
  rw [Array.toList_map]
  rw [← List.forall₂_eq_eq_eq, List.forall₂_map_left_iff]
  refine this.flip.imp fun c f hf => ?_
  change (NetworkAttester.Rows.readCell q.cellBytes f).mapError _ = .ok c at hf
  cases hr : NetworkAttester.Rows.readCell q.cellBytes f with
  | error _ => rw [hr] at hf; cases hf
  | ok x => rw [hr] at hf; cases hf; exact readCell_encode hr

/-! ## Soundness -/

/-- The unit's two boundary links are the link's two directions. -/
theorem boundary_wire : (∀ ℓ, boundary (wire p) (Fin.castAdd _ ℓ) = (.egress, p.link)) ∧
    ∀ ℓ, boundary (wire p) (Fin.natAdd _ ℓ) = (.ingress, p.link) := by
  constructor <;> rintro ⟨i, hi⟩ <;> obtain rfl : i = 0 := by simpa [wire] using hi
  · rw [boundary, Fin.addCases_left]; rfl
  · rw [boundary, Fin.addCases_right]; rfl

/-- The attester of the relayed link. Beside what it saw of the unit (`wire`), it recorded what arrived: window `w`'s ingress
grid. -/
structure RowsDevice (p : NetworkVerifier.RowsAudit.Params) extends Device (wire p) where
  arrived : ℕ → RawGrid

/-- **Assumption: the attester is honest on both directions of the link**: `Device.Honest`, and each ingress record it signed
for the link in this session has the head of the grid that arrived. -/
structure RowsDevice.Honest (D : RowsDevice p) : Prop where
  device : D.toDevice.Honest
  arrivals : ∀ e ∈ D.log, e.session = p.session → e.direction = .ingress → e.link = p.link → ∀ w < p.windows,
    e.window = (w : Int) →
      ∃ par dl, recordHead p.link .ingress w (D.arrived w) e.head.status (gridOf p.schedule false) par dl = .ok e.head

/-- The ingress records of what arrived, each complete. -/
def RowsDevice.ingress (D : RowsDevice p) : Array BlockGrid := (Array.range p.windows).map fun w => ⟨none, D.arrived w⟩

/-- The cells the link carries out in bucket `t` when schedule `s` serves `data`. -/
def bucketCells (p : NetworkVerifier.RowsAudit.Params) (s : Schedule) (data : Array (Array ByteArray)) (t : ℕ) : Array Cell :=
  (NetworkAttester.Rows.expectedRows (rowsParams p.schedule) s data (buckets (wire p))).getD t #[]

/-- A cell's bits on the wire. -/
def cellBits (p : NetworkVerifier.RowsAudit.Params) (c : Cell) : List Bool :=
  NetworkVerifier.Check.bitsOfBytes (c.encode p.schedule.cellBytes)

/-- Bucket `t`'s row on the link when schedule `s` serves `data`: its cells' bits in the first slots. -/
def renderedRow (p : NetworkVerifier.RowsAudit.Params) (s : Schedule) (data : Array (Array ByteArray)) (t : ℕ) :
    NetTiming.Row (wire p).grid.allocation (List Bool) := fun σ => (bucketCells p s data t)[σ.1]?.map (cellBits p)

/-- **The rows relation**: some lane schedule within the registered limits, with some data, is what crossed the link. In
every bucket the egress row is that schedule's rendering, with no cell past the row's slots, and both directions' statuses
are complete; and what arrived is that schedule's ingress. It fixes no data and no admission beforehand. -/
def RowsRelation (p : NetworkVerifier.RowsAudit.Params) (D : RowsDevice p) : Prop :=
  ∃ s data, LaneSchedule (rowsParams p.schedule) (buckets (wire p)) s data ∧
    (∀ t < buckets (wire p), (bucketCells p s data t).size ≤ (wire p).grid.allocation ∧ ∃ h : t < D.seen.length,
      (∀ ℓ, D.seen[t].rows ℓ = renderedRow p s data t) ∧ ∀ κ, D.seen[t].status κ = NetTiming.Status.complete) ∧
    IngressHeld (rowsParams p.schedule) s.adm D.ingress

/-- The strings hashed in a run of the rows check: the certified records' and the attester's (`Device.Hashed`, at no
declared link), the trees of what arrived, and the tree and head the check recomputes of each raw record. -/
def RowsDevice.Hashed (D : RowsDevice p) (c : NetworkVerifier.Records.Commitment) (x : ByteArray) : Prop :=
  D.toDevice.Hashed (certifiedOf c) ⟨#[]⟩ .empty x ∨ (∃ w < p.windows, TreeString (wire p).grid (D.arrived w) x) ∨
    ∃ role ∈ roles p.link, ∃ w < p.windows, ∃ st grid, Published.raw role.1 w st grid ∈ c.records ∧
      (TreeString (gridOf p.schedule (role.1 == "fails")) grid x ∨
        ∃ H, recordHead role.2.1 role.2.2 w grid st (gridOf p.schedule (role.1 == "fails")) p.digest true = .ok H ∧
          HeadString H x)

/-- **The rows check is sound.** If it accepts, the attester is honest on both directions of the link and its signatures are
unforged, then what crossed the link is a lane schedule's within the registered limits (`RowsRelation`), or two distinct
strings of the run have one SHA-512 digest. Error 0. `AllCertified` is no premise: the check asks for every certificate. -/
theorem rows_sound {pub : Unit} {prof : NetworkVerifier.RowsAudit.Profile} (ok : rowsCheck p c () = .accept pub prof)
    {D : RowsDevice p} (honest : D.Honest) (unforged : D.Unforged (certifiedOf c)) :
    RowsRelation p D ∨ Collides (D.Hashed c) (D.Hashed c) := by
  obtain ⟨ing, eg, fa, run, sm, haud⟩ := rows_accepts_iff.mp ⟨pub, prof, ok⟩
  refine or_iff_not_imp_right.mpr fun hc => ?_
  have cf : CF (D.Hashed c) := collisionFree hc
  obtain ⟨hes, hE⟩ := run.responses
  obtain ⟨his, hI⟩ := run.requests
  -- what one bound record of the link gives: the attester's head is its grid's
  have one : ∀ {name : String} {d : Direction} {w i j : ℕ} {g : BlockGrid}, (name, p.link, d) ∈ roles p.link → (name == "fails") = false → w < p.windows →
      Bound p w (name, p.link, d) c.records[i]? c.records[j]? g →
      (∃ e ∈ D.log, e.session = p.session ∧ e.direction = d ∧ e.link = p.link ∧ e.window = (w : Int) ∧
        recordHead p.link d w g.grid g.status (gridOf p.schedule false) p.digest true = .ok e.head) ∧
      ∀ x, TreeString (wire p).grid g.grid x → D.Hashed c x := by
    intro name d w i j g hrole hn hw ⟨hraw, r, hcert, hh, hcf⟩
    dsimp only at hraw hh hcf
    rw [hn] at hcf
    have hraw := Array.mem_of_getElem? hraw
    exact ⟨hcf.logged cf (fun _ h => .inl h) honest.device unforged (Array.mem_of_getElem? hcert) hh.2.1 fun H hH x hx =>
      .inr (.inr ⟨_, hrole, w, hw, _, _, hraw, .inr ⟨H, by dsimp only; rw [hn]; exact hH, hx⟩⟩),
      fun x hx => .inr (.inr ⟨_, hrole, w, hw, _, _, hraw, .inl (by dsimp only; rw [hn]; exact hx)⟩)⟩
  have inRole : ("requests", p.link, Direction.ingress) ∈ roles p.link ∧ ("responses", p.link, Direction.egress) ∈ roles p.link := by
    simp [roles, NetworkVerifier.Period.records]
  obtain ⟨data, frames, cells, hfr, hce, lane, hrows, hin⟩ := audit_facts haud
  have hH : eg.size * (rowsParams p.schedule).window = buckets (wire p) := by rw [hes]; rfl
  rw [hH] at lane hrows
  have arrivals : D.ingress = ing := by
    refine Array.ext (by simp [RowsDevice.ingress, his]) fun w hw hw' => ?_
    have hw : w < p.windows := his ▸ hw'
    obtain ⟨⟨e, he, hs, hd, hl, hwin, hhead⟩, tree⟩ := one inRole.1 rfl hw (hI w hw)
    obtain ⟨par, dl, hrec⟩ := honest.arrivals e he hs hd hl w hw hwin
    obtain ⟨hgg, -⟩ := GridProofs.recordHead_grid_inj cf hrec hhead (fun x hx => .inr (.inl ⟨w, hw, hx⟩)) tree
    obtain ⟨_, _, _, hinF, -⟩ := hin
    have hst := (framesOf_ok hinF w hw').1
    simp only [RowsDevice.ingress, Array.getElem_map, Array.getElem_range]
    cases hg : ing[w] with
    | mk st g => rw [hg] at hst hgg; dsimp only at hst hgg; rw [hst, hgg]
  refine ⟨sm.schedule, data, lane, fun t ht => ?_, arrivals ▸ hin⟩
  have hT : 0 < p.schedule.window := Nat.pos_of_ne_zero fun h => by
    simp [buckets, wire, gridOf, h] at ht
  have hw : t / p.schedule.window < p.windows := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact ht)
  have hi : t % p.schedule.window < p.schedule.window := Nat.mod_lt _ hT
  have hti : t / p.schedule.window * p.schedule.window + t % p.schedule.window = t := by
    rw [Nat.mul_comm]; exact Nat.div_add_mod _ _
  have hlen : t < D.seen.length := honest.device.length ▸ ht
  have hseen : D.seen[t]? = some D.seen[t] := List.getElem?_eq_getElem hlen
  obtain ⟨⟨e, he, hs, hd, hl, hwin, hhead⟩, tree⟩ := one inRole.2 rfl hw (hE _ hw)
  obtain ⟨⟨e', he', hs', hd', hl', hwin', hhead'⟩, -⟩ := one inRole.1 rfl hw (hI _ hw)
  obtain ⟨hst, -, hrow⟩ := framesOf_ok hfr _ (hes ▸ hw)
  have hst' : (ing[t / p.schedule.window]'(his ▸ hw)).status = none := by
    obtain ⟨_, _, _, hinF, -⟩ := hin
    exact (framesOf_ok hinF _ (his ▸ hw)).1
  have complete : ∀ {κ e}, e ∈ D.log → e.session = p.session → (e.direction, e.link) = boundary (wire p) κ →
      e.window = ((t / p.schedule.window : ℕ) : Int) → e.head.status = none → D.seen[t].status κ = .complete :=
    fun he hs hb hw' hst => (honest.device.truthful _ he hs _ hb _ hw hw').1 hst _ hi _ (by
      change D.seen[t / p.schedule.window * p.schedule.window + t % p.schedule.window]? = _
      rw [hti]; exact hseen)
  have hq : t / p.schedule.window * (rowsParams p.schedule).window + t % p.schedule.window = t := hti
  obtain ⟨row, hr, hS, hF, hslot⟩ := hrow _ hi
  obtain ⟨cs, hcs, henc⟩ := cellsOf_ok hce hF
  rw [hq] at hcs
  have hcs' : cs = bucketCells p sm.schedule data t := by
    unfold bucketCells
    rw [← hrows t ht, Array.getD_eq_getD_getElem?, hcs]; rfl
  refine ⟨?_, hlen, fun ℓ => ?_, fun κ => ?_⟩
  · have := congrArg Array.size henc
    rw [Array.size_map] at this
    rw [← hcs', this]
    exact Array.size_filterMap_le.trans hS.le
  · obtain ⟨-, hgrid⟩ := honest.device.truthful e he hs (Fin.castAdd _ ℓ) (by rw [boundary_wire.1, hd, hl]) _ hw hwin
    obtain ⟨par, dl, hrec⟩ := hgrid ℓ rfl
    obtain ⟨hgg, -⟩ := GridProofs.recordHead_grid_inj cf hrec hhead (fun x hx => .inl (.inr (.inr ⟨ℓ, _, hw, hx⟩))) tree
    rw [← hgg] at hr
    simp only [Device.grid, bytesGrid] at hr
    rw [Array.getElem?_map, List.getElem?_toArray, List.getElem?_range (by exact hi), Option.map_some, Option.some.injEq] at hr
    rw [show t / p.schedule.window * (wire p).grid.buckets + t % p.schedule.window = t from hti] at hr
    funext σ
    have hσ := hslot σ.1 σ.2
    rw [← henc, ← hr] at hσ
    simp only [Array.getElem?_map, List.getElem?_toArray, List.getElem?_ofFn, σ.2, ↓reduceDIte, Option.map_some,
      Option.some.injEq] at hσ
    rw [← D.toDevice.row_seen hseen]
    unfold renderedRow
    rw [← hcs']
    cases hf : D.toDevice.row ℓ t σ with
    | none =>
      rw [hf] at hσ
      cases hc : cs[σ.1]? with
      | none => rfl
      | some c => rw [hc] at hσ; cases hσ
    | some f =>
      rw [hf] at hσ
      cases hc : cs[σ.1]? with
      | none => rw [hc] at hσ; cases hσ
      | some c =>
        rw [hc] at hσ
        have hσ : NetworkVerifier.Check.bytesOfBits f = c.encode p.schedule.cellBytes := Option.some.inj hσ
        rw [Option.map_some, cellBits, ← hσ, Bytes.bitsOfBytes_bytesOfBits (by have := honest.device.row_length hf; omega)]
  · induction κ using Fin.addCases with
    | left ℓ =>
      exact complete he hs (by rw [boundary_wire.1, hd, hl]) hwin ((GridProofs.recordHead_head hhead).2.2.2.1.trans hst)
    | right ℓ =>
      exact complete he' hs' (by rw [boundary_wire.2, hd', hl']) hwin'
        ((GridProofs.recordHead_head hhead').2.2.2.1.trans hst')

/-! ## What the relation bounds, and what it leaves to `Relation` -/

theorem getElem?_flatMap_range {α : Type} (g : ℕ → List α) {H t s : ℕ} (ht : t < H) (hs : s < (g t).length) :
    ((List.range H).flatMap g)[((List.range t).map fun u => (g u).length).sum + s]? = (g t)[s]? := by
  obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_lt ht
  rw [show t + m + 1 = t + (m + 1) by omega, List.range_add, List.flatMap_append,
    ← List.length_flatMap, List.getElem?_append_right (by omega), Nat.add_sub_cancel_left, List.range_succ_eq_map]
  simp only [List.map_cons, List.flatMap_cons, Nat.add_zero]
  rw [List.getElem?_append_left hs]

theorem handing_eq {T W : ℕ} {syncs : Fin W → NetworkAttester.ClockSync} (zero : ∀ v, (syncs v).delta = 0) :
    ∀ {fs : List NetworkAttester.LogicalFrame} {last : ℕ}, (∀ f ∈ fs, f.index = 0 ∧ f.anchor / T < W ∧ last ≤ f.anchor) →
      fs.Pairwise (·.anchor ≤ ·.anchor) → NetworkAttester.handingFrom T W syncs last fs = fs.map (·.anchor)
  | [], _, _, _ => rfl
  | f :: fs, last, h, hp => by
    obtain ⟨hi, hw, hl⟩ := h f List.mem_cons_self
    have hh : max (NetworkAttester.eligible f (syncs ⟨f.anchor / T, hw⟩)) last = f.anchor := by
      simp only [NetworkAttester.eligible, zero, hi, Nat.zero_mul, Nat.zero_div]; omega
    simp only [NetworkAttester.handingFrom, hw, ↓reduceDIte, hh, List.map_cons]
    rw [handing_eq zero (fun g hg => ⟨(h g (.tail _ hg)).1, (h g (.tail _ hg)).2.1, List.rel_of_pairwise_cons hp hg⟩) hp.of_cons]

/-- **Any left-packed traffic is some opening's**: the opening of its own frames, each declared for the bucket it left in.
So `Relation` bounds something only at an opening fixed before the traffic. -/
theorem explained {q : NetworkVerifier.Check.Params} {seen : List (Seen q)} (row : Fin q.egress.size → ℕ → List (List Bool))
    (short : ∀ ℓ, ∀ t < buckets q, (row ℓ t).length ≤ q.grid.allocation)
    (bytes : ∀ ℓ, ∀ t < buckets q, ∀ f ∈ row ℓ t, f.length = 8 * q.grid.frameBytes)
    (h : ∀ t < buckets q, ∃ h : t < seen.length, (∀ ℓ, seen[t].rows ℓ = fun σ => (row ℓ t)[σ.1]?) ∧
      ∀ κ, seen[t].status κ = NetTiming.Status.complete) :
    ∃ a, EvidenceFits q a ∧ Relation q a seen := by
  let F : Fin q.egress.size → List NetworkAttester.LogicalFrame := fun ℓ =>
    (List.range (buckets q)).flatMap fun t => (row ℓ t).map fun f => ⟨f, t, 0⟩
  let σ₀ : NetworkAttester.ClockSync := ⟨0, 1, by decide⟩
  let a : NetworkVerifier.Check.Evidence := ⟨Array.ofFn fun ℓ => ⟨F ℓ, Array.replicate q.windows σ₀⟩⟩
  have link : ∀ ℓ, declaredLink q a ℓ = ⟨F ℓ, Array.replicate q.windows σ₀⟩ := fun ℓ => by
    simp [declaredLink, a, Array.getD_eq_getD_getElem?]
  have fit : EvidenceFits q a := by
    refine ⟨by simp [a], fun l hl => ?_, fun l hl f hf => ?_⟩ <;>
      obtain ⟨ℓ, rfl⟩ := (Array.mem_ofFn).mp (Array.mem_toList_iff.mp hl)
    · simp
    · simp only [F, List.mem_flatMap, List.mem_range, List.mem_map] at hf
      obtain ⟨t, ht, f, hf, rfl⟩ := hf
      exact bytes ℓ t ht f hf
  refine ⟨a, fit, fun t ht => ?_⟩
  obtain ⟨hl, hr, hs⟩ := h t ht
  refine ⟨hl, fun ℓ => (hr ℓ).trans ?_, hs⟩
  have hT : 0 < q.grid.buckets := Nat.pos_of_ne_zero fun h => by simp [buckets, h] at ht
  have hand : NetworkAttester.handingBuckets q.grid.buckets q.windows (Properties.Certifier.declared q.windows
      (declaredLink q a ℓ)) (F ℓ) = (F ℓ).map (·.anchor) := by
    refine handing_eq (fun v => ?_) (fun f hf => ?_) ?_
    · rw [link]; simp [Properties.Certifier.declared, Array.getD_eq_getD_getElem?, σ₀]
    · simp only [F, List.mem_flatMap, List.mem_range, List.mem_map] at hf
      obtain ⟨t, ht, f, -, rfl⟩ := hf
      exact ⟨rfl, Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact ht), Nat.zero_le _⟩
    · refine List.pairwise_flatMap.mpr ⟨fun t _ => ?_, List.pairwise_lt_range.imp fun {t u} htu f hf g hg => ?_⟩
      · exact List.pairwise_map.mpr (List.pairwise_of_forall fun _ _ => le_rfl)
      · obtain ⟨_, -, rfl⟩ := List.mem_map.mp hf
        obtain ⟨_, -, rfl⟩ := List.mem_map.mp hg
        exact htu.le
  have enq : ∀ u < buckets q, NetworkAttester.enqueued q.grid.buckets q.windows (Properties.Certifier.declared q.windows
      (declaredLink q a ℓ)) (declaredLink q a ℓ).frames u = (row ℓ u).length := by
    intro u hu
    have hf : (declaredLink q a ℓ).frames = F ℓ := by rw [link]
    unfold NetworkAttester.enqueued
    rw [ite_eq_left (by exact hu), hf, hand]
    simp only [F, List.map_flatMap, List.map_map, Function.comp_def, List.map_const', List.count_flatMap, List.count_replicate]
    obtain ⟨m, hm⟩ := Nat.exists_eq_add_of_lt hu
    rw [show buckets q = u + 1 + m by omega, List.range_add, List.range_succ]
    simp only [List.map_append, List.sum_append, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, List.map_map]
    rw [List.sum_eq_zero, List.sum_eq_zero]
    · simp
    · intro x hx
      obtain ⟨v, -, rfl⟩ := List.mem_map.mp hx
      simp; omega
    · intro x hx
      obtain ⟨v, hv, rfl⟩ := List.mem_map.mp hx
      have := List.mem_range.mp hv
      simp; omega
  have queue : ∀ u ≤ buckets q, NetworkAttester.queue q.grid.allocation (NetworkAttester.enqueued q.grid.buckets q.windows
      (Properties.Certifier.declared q.windows (declaredLink q a ℓ)) (declaredLink q a ℓ).frames) u = 0 := by
    intro u hu
    induction u with
    | zero => rfl
    | succ u ih =>
      have := short ℓ u (by omega)
      rw [NetworkAttester.queue, ih (by omega), enq u (by omega)]
      omega
  have rel : ∀ u < buckets q, releases q a ℓ u = (row ℓ u).length := fun u hu => by
    have := short ℓ u hu
    simp only [releases, NetworkAttester.released, queue u hu.le, enq u hu]
    omega
  have sums : (List.range t).map (releases q a ℓ) = (List.range t).map fun u => (row ℓ u).length :=
    List.map_congr_left fun u hu => rel u ((List.mem_range.mp hu).trans ht)
  rw [declaredRow_eq, rel t ht, sums]
  funext σ
  split
  · rename_i hσ
    have := getElem?_flatMap_range (fun t => (row ℓ t).map fun f => (⟨f, t, 0⟩ : NetworkAttester.LogicalFrame)) (s := σ.1) ht
      (by simpa using hσ)
    simp only [List.length_map] at this
    rw [link, NetworkAttester.payloads, this, List.getElem?_map, List.getElem?_eq_getElem hσ]
    rfl
  · exact List.getElem?_eq_none (by omega)

/-- **An accepted rows run satisfies `Relation` for some opening, read off its own traffic**, so `traffic` and `bits_out`
hold of it at that opening. For no opening named beforehand does it follow (`rows_not_relation`). -/
theorem rows_explained {D : RowsDevice p} (honest : D.Honest) (h : RowsRelation p D) :
    ∃ a, EvidenceFits (wire p) a ∧ Relation (wire p) a D.seen := by
  obtain ⟨s, data, -, hrow, -⟩ := h
  have rows : ∀ t < buckets (wire p), ∃ h : t < D.seen.length,
      (∀ ℓ, D.seen[t].rows ℓ = fun σ => ((bucketCells p s data t).toList.map (cellBits p))[σ.1]?) ∧
      ∀ κ, D.seen[t].status κ = NetTiming.Status.complete := fun t ht => by
    obtain ⟨-, hl, hr, hs⟩ := hrow t ht
    exact ⟨hl, fun ℓ => (hr ℓ).trans (by funext σ; simp [renderedRow]), hs⟩
  refine explained (fun _ t => (bucketCells p s data t).toList.map (cellBits p)) (fun _ t ht => by simpa using (hrow t ht).1)
    (fun ℓ t ht f hf => ?_) rows
  obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hf
  obtain ⟨hl, hr, -⟩ := rows t ht
  refine honest.device.padded _ (List.getElem_mem hl) ℓ ⟨i, lt_of_lt_of_le (by simpa using hi) (hrow t ht).1⟩ _ ?_
  rw [hr]
  exact List.getElem?_eq_getElem hi

end Verity.Constructions.Network
