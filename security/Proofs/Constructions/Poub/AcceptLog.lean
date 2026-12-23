import Proofs.Constructions.Poub.AcceptSession
import Proofs.Constructions.Poub.Close
import Proofs.Flock.Bridge.QsRows.FirstReads

/-!
# PoUB (P2): the check accepts an honest log

`accept_ok`: a signed log of `windows_ok`'s requests that `verify` accepts, on `Presentable` alone. Its pieces are the
replay's loop (`replay_ok`), whole coins (`coins_ok`), a request that restates the session (`request_ok`), the draw on zero
coins (`sample_four`), a decoded line for each request (`line_of`) and a signature under some key (`signed`).
-/

set_option autoImplicit false

namespace Verity.Constructions.Poub.Accept

open _root_.Poub _root_.Poub.Session Properties.Poub Properties.Certifier.Bytes Merkle Properties.Challenger
open Lean (Json)
open Spot (sortedKeys)
open private hexOf? from Poub.P2Protocol

theorem replay_ok {p : P2Protocol.Params} {c : P2Protocol.Commitment} {e : P2Protocol.Evidence} {s : State}
    (hr : P2Session.requestOf c.held P2Session.SESSION p.request = .ok P2Session.SESSION.params) (h0 : p.notBeforeNs = 0)
    (h : (e.log.toList.map (·.op)).foldlM (P2Protocol.step c.held)
      (P2Session.init c.held P2Session.SESSION.params (Array.replicate 12 .empty) 0) = .ok s) :
    P2Protocol.replay p c e = .ok s := by
  unfold P2Protocol.replay
  rw [hr, h0]
  simp only [Std.Legacy.Range.forIn_eq_forIn_range', Std.Legacy.Range.size]
  have key : ∀ (m i : ℕ) (s0 : State), i + m = e.log.size →
      ((e.log.toList.map (·.op)).drop i).foldlM (P2Protocol.step c.held) s0 = .ok s →
      forIn (List.range' i m) s0 (fun k (x : State) => (do
        match P2Protocol.step c.held x e.log[k]!.op with
        | .ok s' => pure (.yield s')
        | .error why => throw s!"log entry {k}: {why}" : Except String (ForInStep State))) = .ok s := by
    intro m
    induction m with
    | zero =>
      intro i s0 hi h
      rw [List.drop_eq_nil_of_le (by simp; omega)] at h
      exact h
    | succ m ih =>
      intro i s0 hi h
      rw [List.drop_eq_getElem_cons (by simp; omega), List.foldlM_cons] at h
      have e1 : (e.log.toList.map (·.op))[i]'(by simp; omega) = e.log[i]!.op := by
        rw [getElem!_pos _ i (by omega)]; simp
      rw [e1] at h
      rw [List.range'_succ, List.forIn_cons]
      cases hs : P2Protocol.step c.held s0 e.log[i]!.op with
      | error w => rw [hs] at h; cases h
      | ok s1 => rw [hs] at h; exact ih (i + 1) s1 (by omega) h
  have := key e.log.size 0 _ (by omega) h
  simp only [Nat.sub_zero, Nat.add_sub_cancel, Nat.div_one]
  have h6 : 2 * P2Session.SESSION.params.windows = 12 := rfl
  simp only [pure_bind, h6]
  erw [this]
  rfl

theorem coins_ok {e : P2Protocol.Evidence} {blocks : ℕ → ByteArray} {C : ByteArray} (hC : C.size ≠ 0 ∧ C.size % 64 = 0)
    (h : ∀ l ∈ e.log, Fine blocks C l.op) : P2Protocol.coinRefusal e = none := by
  have loop : ∀ {l : List ℕ} {f : (k : ℕ) → k ∈ l → Option (Option String) × Unit → Id (ForInStep (Option (Option String) × Unit))},
      (∀ k hk, f k hk (none, ()) = pure (.yield (none, ()))) → forIn' l (none, ()) f = pure (none, ()) := by
    intro l
    induction l with
    | nil => intro f _; rfl
    | cons a l ih =>
      intro f hf
      rw [List.forIn'_cons, hf]
      exact ih fun k hk => hf k (List.mem_cons_of_mem _ hk)
  unfold P2Protocol.coinRefusal
  simp only [Id.run]
  rw [Std.Legacy.Range.forIn'_eq_forIn'_range', loop]
  · rfl
  intro k hk
  have hk' : k < e.log.size := by simp [Std.Legacy.Range.size, List.mem_range'_1] at hk; omega
  have hf := h _ (Array.getElem_mem hk')
  revert hf
  generalize e.log[k].op = o
  intro hf
  rcases o with ⟨ev, _ | c⟩ | _ | _ | _
  · rfl
  · cases ev with
    | start => simp only [Fine] at hf; simp [hf, P2Protocol.COIN_BYTES]
    | boundary => simp only [Fine] at hf; simp [hf c rfl, P2Protocol.COIN_BYTES]
    | close => obtain rfl := Option.some.inj hf; simp [hC, P2Protocol.COIN_BYTES]
    | _ => exact hf.elim
  all_goals rfl

/-- A request of node `n` that restates the auditor's session. -/
def request : Lean.Json :=
  Lean.Json.mkObj [("node", .str "6e"), ("deadline_ns", .num ⟨1000000000, 0⟩), ("passes", .num ⟨4, 0⟩),
    ("samples", .num ⟨1024, 0⟩), ("window_ns", .num ⟨20000000000, 0⟩), ("windows", .num ⟨6, 0⟩)]

theorem request_ok (held : P2Session.Held) (h : held.reg.node = "n".toUTF8) :
    P2Session.requestOf held P2Session.SESSION request = .ok P2Session.SESSION.params := by
  have hu : Flock.unhex "6e" = .ok held.reg.node := by rw [h]; exact Flock.Hex.unhex_hexOf "n".toUTF8
  have ha : P2Session.askedOf held request = .ok P2Session.SESSION := by
    unfold P2Session.askedOf request Lean.Json.mkObj
    dsimp only
    rw [ite_eq_right (by decide +kernel)]
    rw [show Flock.J.str _ "node" "request" = .ok "6e" from rfl]
    simp only [bind, Except.bind, hu, pure, Except.pure]
    simp
    rfl
  unfold P2Session.requestOf
  rw [ha]
  rfl

theorem u4 : ∀ i < 4, Flock.Draw.uniform (4 - i) (zeros 136) ((zeros 136).size + 1) (9 * i) = some (0, 9 * i + 9) := by
  decide +kernel

theorem subset_four : Flock.Draw.subset 4 4 (zeros 136) = some #[0, 1, 2, 3] := by
  unfold Flock.Draw.subset
  simp only [Std.Legacy.Range.forIn_eq_forIn_range', Std.Legacy.Range.size]
  have h0 : Flock.Draw.uniform 4 (zeros 136) ((zeros 136).size + 1) 0 = some (0, 9) := u4 0 (by decide)
  have h1 : Flock.Draw.uniform 3 (zeros 136) ((zeros 136).size + 1) 9 = some (0, 18) := u4 1 (by decide)
  have h2 : Flock.Draw.uniform 2 (zeros 136) ((zeros 136).size + 1) 18 = some (0, 27) := u4 2 (by decide)
  have h3 : Flock.Draw.uniform 1 (zeros 136) ((zeros 136).size + 1) 27 = some (0, 36) := u4 3 (by decide)
  have hq : (#[0, 1, 2, 3] : Array ℕ).qsort (fun a b => decide (a < b)) = #[0, 1, 2, 3] :=
    Verity.QSort.qsort_sorted _ _ (by decide)
  simp [List.range'_succ, h0, h1, h2, h3]
  rw [show Array.map _ (Array.range 4) = #[0, 1, 2, 3] by
    rw [show Array.range 4 = #[0, 1, 2, 3] from rfl]; simp [Std.HashMap.getD_insert]]
  exact hq

theorem sample_four : receiptSample 1024 (zeros (sampleBytes 1024 1)) #[1, 1, 1, 1] = some four := by
  have hw : Flock.Draw.width 4 = 9 := by decide +kernel
  have hs : (zeros (sampleBytes 1024 1)).size = 32832 := by simp [zeros, ← ByteArray.size_data]; decide +kernel
  have hz : (zeros (sampleBytes 1024 1)).extract 0 (0 + 136) = zeros 136 := by
    rw [show sampleBytes 1024 1 = 32832 by decide +kernel]
    refine ByteArray.ext ?_
    simp [zeros, ByteArray.data_extract]
  have h := Properties.Spot.SecurityProofs.onWith_take_first (zeros (sampleBytes 1024 1)) 136 (Flock.Draw.subset 4 4) 0
    #[0, 1, 2, 3] (by rw [hs]; decide) (by rw [hz, subset_four])
  have hu : Spot.Draw.sampleUnits (.subset 4) 4 (zeros (sampleBytes 1024 1)) = .ok (#[0, 1, 2, 3], 136) := by
    unfold Spot.Draw.sampleUnits Flock.Draw.drawWith
    simp only [hw]
    simp [h]
    rfl
  have hb : ∀ u < 4, bisectRight #[1, 2, 3, 4] u = u := by decide +kernel
  unfold receiptSample receiptSampleRead
  simp [hu, hb, four]
  exact ⟨136, rfl⟩

/-- A value the canonical form prints, sorted. -/
def Plain (j : Json) : Prop := sortedKeys j = true ∧ ∃ s, Flock.canon j = .ok s

theorem plain_str (s : String) : Plain (.str s) := ⟨by unfold sortedKeys; rfl, _, by rw [Flock.canon]; rfl⟩
theorem plain_null : Plain .null := ⟨by unfold sortedKeys; rfl, _, by rw [Flock.canon]; rfl⟩
theorem plain_num (n : ℤ) : Plain (.num ⟨n, 0⟩) := ⟨by unfold sortedKeys; rfl, _, by rw [Flock.canon]; rfl⟩

theorem plain_obj {m : Std.TreeMap.Raw String Json} {l : List (String × Json)} (ks : List String)
    (hl : m.toArray = l.toArray) (hks : l.map (·.1) = ks) (hk : Spot.increasing ks = true) (h : ∀ p ∈ l, Plain p.2) : Plain (.obj m) := by
  refine ⟨CanonRead.sortedKeys_obj.2 ⟨by rw [hl]; exact (congrArg _ hks).trans hk, fun p hp => (h p (by rw [hl] at hp; simpa using hp)).1⟩, ?_⟩
  have : ∃ ys, l.mapM (fun p => (do pure (p.1, ← Flock.canon p.2) : Flock.V (String × String))) = .ok ys := by
    clear hl hks
    induction l with
    | nil => exact ⟨[], rfl⟩
    | cons x l ih =>
      obtain ⟨-, s, hs⟩ := h x List.mem_cons_self
      obtain ⟨ys, hys⟩ := ih fun p hp => h p (List.mem_cons_of_mem _ hp)
      exact ⟨(x.1, s) :: ys, by rw [List.mapM_cons, hs, hys]; rfl⟩
  obtain ⟨ys, hys⟩ := this
  rw [CanonLine.canon_obj, hl, Array.mapM_eq_mapM_toList]
  simp only [hys]
  exact ⟨_, rfl⟩

/-- An object of one-field nodes under a root field. -/
abbrev node (k : String) (v : Json) (l r : Std.DTreeMap.Internal.Impl String fun _ => Json) :
    Std.DTreeMap.Internal.Impl String fun _ => Json := .inner 1 k v l r

abbrev hexJ (b : ByteArray) : Json := .str (Flock.hexOf b)

def coinJ : Option ByteArray → Json
  | none => .null
  | some c => hexJ c

/-- A log entry of an event. -/
def eventLine (ev : Std.DTreeMap.Internal.Impl String fun _ => Json) (c : Option ByteArray) : Json :=
  .obj ⟨⟨node "event" (.obj ⟨⟨ev⟩⟩) (node "coin" (coinJ c) .leaf .leaf) (node "op" (.str "p2_event") .leaf .leaf)⟩⟩

theorem hexOf?_ok (b : ByteArray) (ctx : String) : hexOf? (hexJ b) ctx = .ok b := by
  unfold hexOf?
  rw [show Flock.J.asStr (hexJ b) ctx = .ok (Flock.hexOf b) from rfl]
  show (match Flock.unhex (Flock.hexOf b) with | .ok b => _ | .error _ => _) = _
  rw [Flock.Hex.unhex_hexOf]; rfl

theorem event_line {ev : Std.DTreeMap.Internal.Impl String fun _ => Json} {e : Event} (c : Option ByteArray)
    (hp : Plain (.obj ⟨⟨ev⟩⟩)) (he : Difftest.eventOf (.obj ⟨⟨ev⟩⟩) = .ok e) :
    ∃ l : P2Protocol.Line, l.op = .event e c ∧ ∃ j, sortedKeys j = true ∧ P2Protocol.lineOf j = .ok l := by
  have hj : Plain (eventLine ev c) := by
    refine plain_obj (l := [("coin", coinJ c), ("event", .obj ⟨⟨ev⟩⟩), ("op", .str "p2_event")]) ["coin", "event", "op"] rfl rfl (by decide +kernel) ?_
    intro p hp'
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hp'
    rcases hp' with rfl | rfl | rfl
    · cases c
      exacts [plain_null, plain_str _]
    · exact hp
    · exact plain_str _
  obtain ⟨hs, s, hc⟩ := hj
  have ho : P2Protocol.opOf (eventLine ev c) = .ok (.event e c) := by
    have h : P2Protocol.opOf (eventLine ev c) = (do
        let e ← Difftest.eventOf (.obj ⟨⟨ev⟩⟩)
        let c ← match coinJ c with
          | .null => pure none
          | c => some <$> hexOf? c "log.coin"
        pure (.event e c)) := rfl
    rw [h, he]
    cases c with
    | none => rfl
    | some c =>
      show (some <$> hexOf? (hexJ c) _ >>= _ : Flock.V P2Protocol.Op) = _
      rw [hexOf?_ok]; rfl
  exact ⟨⟨s.toUTF8, .event e c⟩, rfl, _, hs, by unfold P2Protocol.lineOf; rw [hc, ho]; rfl⟩

def rootLine (t i : ℤ) (n : ℕ) (line : ByteArray) : Json :=
  .obj ⟨⟨node "now" (.num ⟨n, 0⟩) (node "i" (.num ⟨i, 0⟩) .leaf (node "line" (hexJ line) .leaf .leaf))
    (node "op" (.str "p2_root") .leaf (node "t" (.num ⟨t, 0⟩) .leaf .leaf))⟩⟩

def openLine (t : ℤ) (line : ByteArray) : Json :=
  .obj ⟨⟨node "op" (.str "p2_openings") (node "line" (hexJ line) .leaf .leaf)
    (node "t" (.num ⟨t, 0⟩) .leaf .leaf)⟩⟩

theorem line_of {blocks : ℕ → ByteArray} {C : ByteArray} : ∀ op : P2Protocol.Op, Fine blocks C op →
    ∃ l : P2Protocol.Line, l.op = op ∧ ∃ j, sortedKeys j = true ∧ P2Protocol.lineOf j = .ok l
  | .event (.start n) c, _ => event_line (ev := node "kind" (.str "start") .leaf (node "now" (.num ⟨n, 0⟩) .leaf .leaf)) c
      (plain_obj (l := [("kind", .str "start"), ("now", .num ⟨n, 0⟩)]) ["kind", "now"] rfl rfl (by decide +kernel) (by
        intro p hp; simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
        rcases hp with rfl | rfl; exacts [plain_str _, plain_num _])) rfl
  | .event (.boundary n) c, _ => event_line (ev := node "kind" (.str "boundary") .leaf (node "now" (.num ⟨n, 0⟩) .leaf .leaf)) c
      (plain_obj (l := [("kind", .str "boundary"), ("now", .num ⟨n, 0⟩)]) ["kind", "now"] rfl rfl (by decide +kernel) (by
        intro p hp; simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
        rcases hp with rfl | rfl; exacts [plain_str _, plain_num _])) rfl
  | .event (.close t n) c, _ => event_line (ev := node "now" (.num ⟨n, 0⟩) (node "kind" (.str "close") .leaf .leaf)
        (node "t" (.num ⟨t, 0⟩) .leaf .leaf)) c
      (plain_obj (l := [("kind", .str "close"), ("now", .num ⟨n, 0⟩), ("t", .num ⟨t, 0⟩)]) ["kind", "now", "t"] rfl rfl (by decide +kernel) (by
        intro p hp; simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
        rcases hp with rfl | rfl | rfl; exacts [plain_str _, plain_num _, plain_num _])) rfl
  | .root t i n line, _ => by
    obtain ⟨hs, s, hc⟩ : Plain (rootLine t i n line) := by
      refine plain_obj (l := [("i", .num ⟨i, 0⟩), ("line", hexJ line), ("now", .num ⟨n, 0⟩), ("op", .str "p2_root"),
        ("t", .num ⟨t, 0⟩)]) ["i", "line", "now", "op", "t"] rfl rfl (by decide +kernel) fun p hp => ?_
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
      rcases hp with rfl | rfl | rfl | rfl | rfl
      exacts [plain_num _, plain_str _, plain_num _, plain_str _, plain_num _]
    refine ⟨⟨s.toUTF8, .root t i n line⟩, rfl, _, hs, ?_⟩
    have h : P2Protocol.opOf (rootLine t i n line) = (do pure (.root t i n (← hexOf? (hexJ line) "log.line")) : Flock.V P2Protocol.Op) := rfl
    unfold P2Protocol.lineOf
    rw [hc, h, hexOf?_ok]; rfl
  | .openings t line, _ => by
    obtain ⟨hs, s, hc⟩ : Plain (openLine t line) := by
      refine plain_obj (l := [("line", hexJ line), ("op", .str "p2_openings"), ("t", .num ⟨t, 0⟩)]) ["line", "op", "t"]
        rfl rfl (by decide +kernel) fun p hp => ?_
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
      rcases hp with rfl | rfl | rfl
      exacts [plain_str _, plain_str _, plain_num _]
    refine ⟨⟨s.toUTF8, .openings t line⟩, rfl, _, hs, ?_⟩
    have h : P2Protocol.opOf (openLine t line) = (do pure (.openings t (← hexOf? (hexJ line) "log.line")) : Flock.V P2Protocol.Op) := rfl
    unfold P2Protocol.lineOf
    rw [hc, h, hexOf?_ok]; rfl

theorem climb_sizes {R : ByteArray} : ∀ (ps : List ByteArray) (fn sn : ℕ) (r : ByteArray), climb fn sn r ps = some R →
    ∀ q ∈ ps, q.size = 64
  | [], _, _, _, _, q, hq => by cases hq
  | q :: ps, fn, sn, r, h, x, hx => by
    unfold climb at h
    split at h
    · cases h
    rename_i hq
    simp only [not_or, not_not] at hq
    rcases List.mem_cons.1 hx with rfl | hx
    · exact hq.1
    · exact climb_sizes ps _ _ _ h x hx

/-- An accepted path's siblings are digests. -/
theorem path_sizes {reg : P2.Registration} {j : ℕ} {b : ByteArray} {path : Array ByteArray}
    (h : reg.checkPath j b path = true) : ∀ y ∈ path, y.size = 64 := by
  unfold P2.Registration.checkPath at h
  rw [verifyPath_eq] at h
  simp only [Bool.and_eq_true, beq_iff_eq] at h
  exact fun y hy => climb_sizes _ _ _ _ h.2.2 y (by simpa using hy)

/-- A session of six accepted windows is accepted. -/
theorem accepted_of_done {held : P2Session.Held} {s : State} (hb : Base held.reg 6 s) (hd : ∀ j < 6, Done s.windows[j]!) :
    ∃ sm, s.summary = some sm ∧ P2Session.drawsRefusal sm s.params.samples = none := by
  have ho : s.outcome = some "accepted" := by
    unfold State.outcome
    rw [hb.failed]
    dsimp only
    rw [ite_eq_left]
    rw [Bool.and_eq_true, Array.all_eq_true]
    refine ⟨by rw [hb.size, hb.params]; rfl, fun i hi => ?_⟩
    have := (hd i (hb.size ▸ hi)).2.2.2
    rw [getElem!_pos _ i hi] at this
    rw [this]; rfl
  obtain ⟨sm, hsm⟩ : ∃ sm, s.summary = some sm := by
    unfold State.summary; rw [ho]; exact ⟨_, rfl⟩
  refine ⟨sm, hsm, (drawsRefusal_iff _ _).2 fun w hw => ?_⟩
  obtain ⟨-, hz, hall⟩ := summary_windows hsm
  obtain ⟨t, ht, rfl⟩ := Array.mem_iff_getElem.1 hw
  obtain ⟨-, h2, h3, -⟩ := hd t (by rw [← hb.size, ← hz]; exact ht)
  rw [(hall t ht).1, (hall t ht).2, h3, lengths, h2, hb.params,
    show (Array.replicate 4 plan).map (·.length) = #[1, 1, 1, 1] by simp [plan, Plan.length, Array.replicate]]
  rfl

/-- **An accept, proved** on `Presentable`: over any registration of two units at node `n` whose first unit's blocks have
accepted paths, some key, close and log are accepted, its lines decoded and `Fine`, with four passes a window. -/
theorem accept_ok {blocks : ℕ → ByteArray} {held : P2Session.Held} {C b : ByteArray} (hr : Presentable)
    (hpl : held.plan = plan) (hu : held.reg.units = 2) (hn : held.reg.node = "n".toUTF8)
    (hb : ∀ j < 4, ∃ path, held.reg.checkPath j (blocks j) path = true) (hC : C.size = sampleBytes 1024 1)
    (hds : receiptSample 1024 C #[1, 1, 1, 1] = some four) :
    ∃ p e, (∃ out prof, verify p ⟨held, b⟩ e = .accept out prof) ∧ Decoded e.log ∧
      (∀ l ∈ e.log, Fine blocks C l.op) ∧ ∀ s, P2Protocol.replay p ⟨held, b⟩ e = .ok s → ∀ t < 6, (lengths s t).size = 4 := by
  choose! paths hpaths using hb
  have hc : (zeros 64).size = 64 := zeros_size 64
  obtain ⟨s0, h0, o0⟩ := start_ok (held := held) (blocks := blocks) hu hc
  obtain ⟨s, ⟨ops, hops, hfine⟩, hbase, hdone, -⟩ := windows_ok (c := zeros 64) hr hpl hu hpaths
    (fun j hj => path_sizes (hpaths j hj)) hC hc hds o0 5 (by omega)
  have hall : ∀ op ∈ P2Protocol.Op.event (.start 0) (some (zeros 64)) :: ops, Fine blocks C op := fun op hop => by
    rcases List.mem_cons.1 hop with rfl | h
    exacts [hc, hfine op h]
  obtain ⟨log, hlog, hdec⟩ : ∃ log : List P2Protocol.Line, log.map (·.op) = P2Protocol.Op.event (.start 0) (some (zeros 64)) :: ops ∧
      ∀ l ∈ log, ∃ j, sortedKeys j = true ∧ P2Protocol.lineOf j = .ok l := by
    revert hall
    generalize P2Protocol.Op.event (.start 0) (some (zeros 64)) :: ops = l
    intro hall
    induction l with
    | nil => exact ⟨[], rfl, by simp⟩
    | cons a l ih =>
      obtain ⟨log, h1, h2⟩ := ih fun op h => hall op (List.mem_cons_of_mem _ h)
      obtain ⟨x, hx, hj⟩ := line_of a (hall a List.mem_cons_self)
      exact ⟨x :: log, by rw [List.map_cons, hx, h1], fun y hy => (List.mem_cons.1 hy).elim (· ▸ hj) (h2 y)⟩
  let p0 : P2Protocol.Params := ⟨0, request, zeros 64, held.reg.root, #[]⟩
  let chain := P2Close.chainOf (#[P2Protocol.headOf p0 ⟨held, b⟩] ++ log.toArray.map (·.bytes))
  obtain ⟨pk, σ, -, hσ⟩ := signed (zeros 16) (zeros 64) (P2Close.closeRecord log.toArray.size chain) (zeros_size 16)
  have hf : ∀ l ∈ log.toArray, Fine blocks C l.op := fun l hl => hall _ (hlog ▸ List.mem_map.2 ⟨l, by simpa using hl, rfl⟩)
  obtain ⟨sm, hsm, hdr⟩ := accepted_of_done (by simpa using hbase) fun j hj => hdone j (by omega)
  have hrep : P2Protocol.replay { p0 with trusted := #[pk] } ⟨held, b⟩ ⟨log.toArray, ⟨pk, log.toArray.size, chain, σ⟩⟩ = .ok s := by
    refine replay_ok (request_ok _ hn) rfl ?_
    show List.foldlM _ _ (log.toArray.toList.map (·.op)) = _
    rw [hlog, List.foldlM_cons, h0]
    exact hops
  refine ⟨{ p0 with trusted := #[pk] }, ⟨log.toArray, ⟨pk, log.toArray.size, chain, σ⟩⟩, ⟨_, _, (verify_iff _ _ _ _ _).2
    ⟨rfl, ?_, coins_ok ?_ hf, s, sm, hrep, hbase.failed, hsm, hdr, rfl⟩⟩, ?_, hf, fun s' hs' t ht => ?_⟩
  · unfold P2Protocol.closeRefusal
    have hch : P2Close.chainOf (#[P2Protocol.headOf { p0 with trusted := #[pk] } ⟨held, b⟩] ++ log.toArray.map (·.bytes)) =
      chain := rfl
    have hbeq : ∀ x : ByteArray, (x != x) = false := fun x => by
      show (!(x.data == x.data)) = false; simp
    have hcon : #[pk].contains pk = true := by
      simp
    simp only [hcon, hch, hbeq]
    have : MemoryAttester.lmsVerify Lms.deployed pk p0.session (P2Close.closeRecord log.toArray.size chain) σ = .ok true := hσ
    rw [List.size_toArray] at this
    simp [this]
  · rw [hC]; decide +kernel
  · intro l hl
    exact hdec l (by simpa using hl)
  · cases hrep.symm.trans hs'
    rw [lengths, (hdone t (by omega)).2.1]; simp

end Verity.Constructions.Poub.Accept
