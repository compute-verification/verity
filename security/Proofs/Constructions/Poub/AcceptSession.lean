import Proofs.Constructions.Poub.Verifier
import Proofs.Properties.Poub.Remote.Schedule
import Proofs.Core.QSort

/-!
# PoUB (P2): an honest session, accepted

The six windows of a session whose passes each read one unit of a store of two, run through the replay's own steps with no
SHA-512 evaluated: every hash is read by its size alone. `Open`, `Ended` are the invariant between requests; `receive_ok`,
`boundary_ok`, `sampled_ok` are its steps; `windows_ok` is the session. The one premise is `Presentable`: the check's JSON
reader (`P2Session.messageOf`, over the opaque `Lean.Json.parse`) has a line for each root and each window's openings.
-/

set_option autoImplicit false

namespace Verity.Constructions.Poub.Accept

open _root_.Poub _root_.Poub.Session Properties.Poub Properties.Certifier.Bytes

theorem hash_dep (x : ByteArray) : (Lms.deployed.hash x).size = 64 := by
  unfold Lms.Params.hash
  rw [ByteArray.size_extract, hash_size]; rfl

theorem zeros_get (n i : ℕ) : (zeros n).get! i = 0 := by
  show ((zeros n).data)[i]! = 0
  unfold zeros
  by_cases h : i < n
  · rw [getElem!_pos _ i (by simpa using h)]; simp
  · rw [getElem!_neg _ i (by simpa using h)]; rfl

/-- Some signature gives a root of 64 bytes on any message. -/
theorem some_root (I : ByteArray) : ∃ σ s, Lms.Signature.decode Lms.deployed σ = .ok s ∧
    ∀ m, ∃ r, Lms.rootOf Lms.deployed I m s = .ok r ∧ r.size = 64 := by
  have hP : Lms.deployed.P = 522 := by decide +kernel
  have hd : ∃ s, Lms.Signature.decode Lms.deployed (zeros Lms.deployed.signatureBytes) = .ok s ∧ s.q = 0 ∧
      s.y.size = 522 ∧ s.path.size = 20 := by
    unfold Lms.Signature.decode
    rw [ite_eq_right (by unfold zeros; simp [← ByteArray.size_data])]
    refine ⟨_, rfl, ?_, ?_, ?_⟩
    · simp [zeros_get, List.range_succ]
    · simp [hP]
    · simp [Lms.deployed]
  obtain ⟨s, hs, hq, hy, hp⟩ := hd
  refine ⟨_, s, hs, fun m => ?_⟩
  unfold Lms.rootOf
  simp only [hq, hy, hp, hP]
  rw [ite_eq_right (by simp [Lms.deployed])]
  rw [← Array.forIn_toList]
  have key : ∀ (l : List ByteArray) (r : ℕ) (t : ByteArray), t.size = 64 → ∃ u : ByteArray × ℕ, u.1.size = 64 ∧
      (forIn l (t, r) fun sib (x : ByteArray × ℕ) => (pure (ForInStep.yield
        (if x.2 % 2 = 1 then Lms.interior Lms.deployed I (x.2 / 2) sib x.1 else Lms.interior Lms.deployed I (x.2 / 2) x.1 sib, x.2 / 2)) : Except String _)) = .ok u := by
    intro l
    induction l with
    | nil => exact fun r t h => ⟨_, h, rfl⟩
    | cons a l ih =>
      intro r t h
      rw [List.forIn_cons]
      exact ih _ _ (by dsimp only; split <;> exact hash_dep _)
  obtain ⟨u, hu, e⟩ := key s.path.toList _ (Lms.leaf Lms.deployed I 0 _) (hash_dep _)
  exact ⟨u.1, by erw [e]; rfl, hu⟩

theorem signed (I session record : ByteArray) (hI : I.size = 16) : ∃ pk σ, pk.extract 0 16 = I ∧
    MemoryAttester.lmsVerify Lms.deployed pk session record σ = .ok true := by
  obtain ⟨σ, s, hs, hr⟩ := some_root I
  obtain ⟨m, hm⟩ : ∃ m, MemoryAttester.memoryAttesterMessage I session record = .ok m :=
    ⟨_, P2Close.memoryAttesterMessage_eq hI⟩
  obtain ⟨r, hr, h64⟩ := hr m
  have e1 : (I ++ r).extract 0 16 = I := by rw [← hI]; exact ByteArray.extract_append_eq_left rfl
  have e2 : (I ++ r).extract 16 80 = r := by
    rw [← hI, show 80 = I.size + r.size by omega]; exact ByteArray.extract_append_eq_right rfl rfl
  have hz : (I ++ r).size = 80 := by rw [ByteArray.size_append]; omega
  refine ⟨I ++ r, σ, e1, ?_⟩
  unfold MemoryAttester.lmsVerify Lms.verify
  simp only [e1, hz, hs, hm, hr, e2, bind, Except.bind, show Lms.deployed.N = 64 from rfl]
  simp [pure, Except.pure]


/-- A check's loop none of whose steps returns goes on to `rest`. -/
theorem forIn_yields {α β σ : Type} (Inv : σ → Prop) {f : α → Option β × σ → Id (ForInStep (Option β × σ))}
    {rest : Option β × σ → Id β} {v : β} (hv : ∀ s, rest (none, s) = v) : ∀ {l : List α} {m : σ}, Inv m →
      (∀ a ∈ l, ∀ m, Inv m → ∃ m', Inv m' ∧ f a (none, m) = pure (.yield (none, m'))) →
      (forIn l (none, m) f >>= rest) = v
  | [], m, _, _ => hv m
  | a :: l, m, hm, h => by
    obtain ⟨m', hm', e⟩ := h a List.mem_cons_self m hm
    rw [List.forIn_cons, e]
    exact forIn_yields Inv hv hm' fun x hx => h x (List.mem_cons_of_mem _ hx)

theorem check_of_opens {reg : P2.Registration} {seed : ByteArray} {pass : PassRecord} {i p : Nat} {o : P2.Opening}
    (h : Opens reg seed pass i p o) (hb : ∀ x ∈ o.blocks, x.size = P2.BLOCK_BYTES) (hn : o.paths.size = P2.UNIT_BLOCKS)
    (hp : ∀ x ∈ o.paths, ∀ y ∈ x, y.size = DIGEST_BYTES) (hr : ∀ x ∈ o.receiptPath, x.size = DIGEST_BYTES) :
    P2.checkOpeningWith (P2.unitSigns seed reg.rows) reg seed pass.plan pass.root i p o = none := by
  unfold P2.checkOpeningWith
  simp only [Id.run]
  rw [ite_eq_right (by
    simp only [Bool.or_eq_true, decide_eq_true_eq, not_or, ne_eq, Decidable.not_not, Array.any_eq_true', not_exists,
      not_and]
    exact ⟨⟨⟨⟨⟨⟨⟨h.place.1, h.place.2⟩, h.blocks⟩, hb⟩, hn⟩, hp⟩, h.salt⟩, hr⟩)]
  rw [h.receipt]
  simp only [h.leaf, Bool.not_true, Bool.false_eq_true, ite_false]
  rw [Std.Legacy.Range.forIn_eq_forIn_range']
  refine forIn_yields (fun _ => True) (fun _ => ?_) trivial fun b hb m _ => ⟨(), trivial, ?_⟩
  · simp [receiptOf, unitOf]; rfl
  · rw [h.stored b (by simpa [Std.Legacy.Range.size] using hb)]; rfl

theorem accept_of_checks {reg : P2.Registration} {w : WindowRecord} {ds : Array (Nat × Nat)} {os : Array P2.Opening}
    (hs : os.size = ds.size) (h : ∀ k < ds.size, P2.checkOpeningWith (P2.unitSigns (w.seedOf ds[k]!.1) reg.rows) reg
      (w.seedOf ds[k]!.1) w.passes[ds[k]!.1]!.plan w.passes[ds[k]!.1]!.root ds[k]!.1 ds[k]!.2 os[k]! = none) :
    P2Session.checkOpenings reg w ds os = .accept := by
  unfold P2Session.checkOpenings
  simp only [Id.run]
  rw [ite_eq_right (by simpa using hs), Std.Legacy.Range.forIn_eq_forIn_range']
  refine forIn_yields (fun m : Std.HashMap Nat (ByteArray × Array ByteArray) => ∀ i x, m.get? i = some x →
      x = (w.seedOf i, P2.unitSigns (w.seedOf i) reg.rows)) (fun _ => rfl) (by intro i r hr; simp at hr) fun k hk m hm => ?_
  have hk : k < ds.size := by simp [Std.Legacy.Range.size, List.mem_range'_1] at hk; omega
  refine ⟨m.insert ds[k]!.1 (w.seedOf ds[k]!.1, P2.unitSigns (w.seedOf ds[k]!.1) reg.rows), ?_, ?_⟩
  rotate_left
  · cases hg : m.get? ds[k]!.1 with
    | none => simp only [h k hk]
    | some x => simp only [hm _ _ hg, h k hk]
  intro i r hi
  rw [Std.HashMap.get?_insert] at hi
  split at hi
  · rename_i heq
    simp only [beq_iff_eq] at heq
    subst heq; simpa using hi.symm
  · exact hm i r hi

/-- Few enough samples are one chunk. -/
theorem accept_chunked {reg : P2.Registration} {w : WindowRecord} {ds : Array (Nat × Nat)} {os : Array P2.Opening}
    {n : ℕ} (hs : os.size = ds.size) (h0 : 0 < ds.size) (hn : ds.size ≤ n) (h : P2Session.checkOpenings reg w ds os = .accept) :
    P2Session.checkOpeningsChunked n reg w ds os = .accept := by
  unfold P2Session.checkOpeningsChunked
  have h1 : max 1 n = n := by omega
  have h2 : (ds.size + n - 1) / n = 1 := Nat.div_eq_of_lt_le (by omega) (by omega)
  have e1 : ds.extract 0 n = ds := by rw [Array.extract_eq_self_iff]; omega
  have e2 : os.extract 0 n = os := by rw [Array.extract_eq_self_iff]; omega
  simp [Id.run, hs, h1, h2, List.range_succ, e1, e2, h]
  rw [ite_eq_left (by rfl)]; rfl

/-- One unit of a store of two. -/
def plan : Plan := ⟨2, #[(0, 1)], #[1]⟩

/-- A window done: ended, its four receipts drawn, accepted. -/
def Done (w : Win) : Prop :=
  w.boundaryNs.isSome ∧ w.plans = Array.replicate 4 plan ∧ w.drawn.map (·.size) = some 4 ∧ w.verdict = some .accept

/-- What every state of the honest session keeps. -/
structure Base (reg : P2.Registration) (n : ℕ) (s : State) : Prop where
  params : s.params = P2Session.SESSION.params
  reg : s.reg = P2Session.standIn reg
  failed : s.failed = none
  size : s.windows.size = n
  extent : s.extent = 2
  plain : s.appends = #[] ∧ s.joined = #[] ∧ s.gone = #[]
  head : s.head = none
  coins : s.coins.size = 12 ∧ (∀ j, n ≤ j → j < 6 → s.coins[j]! = .empty)

/-- Window `t` is open and holds `i` honest roots. -/
structure Open (root : WindowRecord → ℕ → ByteArray) (reg : P2.Registration) (t i : ℕ) (s : State) : Prop where
  base : Base reg (t + 1) s
  step : s.step = 4 * t + i - 1
  later : ∀ j, t ≤ j → j < 6 → s.coins[6 + j]! = .empty
  done : ∀ j < t, Done s.windows[j]!
  ended : s.windows[t]!.boundaryNs = none ∧ s.windows[t]!.final = false ∧ s.windows[t]!.drawn = none ∧
    s.windows[t]!.verdict = none
  passes : s.windows[t]!.plans = Array.replicate i plan ∧ s.windows[t]!.roots.size = i ∧
    s.windows[t]!.heads = Array.replicate i none
  filling : s.filling = if i = 0 then t - 1 else t
  honest : ∀ k < i, s.windows[t]!.roots[k]! = root (s.record t) k

open private live cover from Poub.Session
open private lexLt from Poub.Plan

theorem plan_make : Plan.make? #[(0, 1)] 2 = some plan := by
  have q : #[((0 : ℕ), (1 : ℕ))].qsort lexLt = #[(0, 1)] := Verity.QSort.qsort_sorted _ _ fun i hi j hj => by
    obtain rfl : i = 0 := by simpa using hi
    obtain rfl : j = 0 := by simpa using hj
    rfl
  have e : (#[((0 : ℤ), (1 : ℤ))].map fun (f, c) => (f.toNat, c.toNat)) = #[(0, 1)] := by simp
  unfold Plan.make?
  dsimp only
  rw [e, q]
  simp [storeBlocks]
  rw [show Array.range 0 = #[] from rfl]
  exact ⟨by simp, by simp, rfl⟩

/-- What `receive` leaves of a root it takes: the window's pass, and the window filling. -/
theorem receive_eq {reg : P2.Registration} {t i : ℕ} {s : State} {root : ByteArray} (hroot : root.size = 64)
    (hu : reg.units = 2) (h : Base reg (t + 1) s) (hst : s.step = 4 * t + i - 1) (hi : i < 4) (ht : t < 6)
    (e1 : s.windows[t]!.boundaryNs = none) (e2 : s.windows[t]!.final = false)
    (p1 : s.windows[t]!.plans = Array.replicate i plan) (p2 : s.windows[t]!.roots.size = i)
    (hfil : s.filling = if i = 0 then t - 1 else t) :
    receive s t i root (some #[(0, 1)]) none (some (s.step + 1)) 0 =
      (.ok, { s with
        filling := t, plan := plan, step := 4 * t + i, planned := cover s.planned
        windows := (if i = 0 ∧ t ≠ 0 then s.windows.modify (t - 1) ({· with final := true}) else s.windows).modify t fun w =>
          { w with
            roots := w.roots.push root, plans := w.plans.push plan, heads := w.heads.push s.head
            post := w.post.push 0, steps := w.steps.push (4 * t + i), stale := w.stale.push 2, arrived := w.arrived.push 0 } }) := by
  obtain ⟨hp, hreg, hf, hsz, hext, ⟨ha, hj, hg⟩, -, hc⟩ := h
  have hw : t < s.windows.size := by omega
  have hne : s.windows.isEmpty = false := by
    rw [Array.isEmpty_eq_false_iff]; intro h0; rw [h0] at hsz; simp at hsz
  have hpace : s.params.pace = none := by rw [hp]; rfl
  have href : s.params.refresh = false := by rw [hp]; rfl
  have hrec : s.windows[t]!.receipts = i := by
    unfold Win.receipts; rw [p1]; simp [plan, Plan.length]
  have hblocks : s.reg.blocks = 2 := by rw [hreg]; exact hu
  have hn : ∀ n, plan.length = n → n = 1 := fun n h => by rw [← h]; rfl
  have hb : ¬ (18446744073709551616 : ℤ) ≤ 4 * t + i := by omega
  have hb' : ¬ 18446744073709551615 ≤ i := by omega
  have hs : (4 * (t : ℤ) + i).toNat = 4 * t + i := by omega
  unfold receive
  by_cases hc : i = 0 ∧ t ≠ 0
  · obtain ⟨rfl, ht0⟩ := hc
    obtain ⟨t, rfl⟩ : ∃ u, t = u + 1 := ⟨t - 1, by omega⟩
    have h1 : ((t : ℤ) + 1 < s.windows.size) := by omega
    have h2 : ∀ f, (s.windows.modify t f)[t + 1]! = s.windows[t + 1]! := fun f => by
      rw [get!_modify, ite_eq_right (by omega)]
    simp only [ite_true, Nat.add_sub_cancel] at hfil
    have hb : ¬ (18446744073709551616 : ℤ) ≤ 4 * (t + 1) := by omega
    have hs : (4 * ((t : ℤ) + 1)).toNat = 4 * (t + 1) := by omega
    simp [Id.run, live, hf, hne, hroot, hfil, h1, h2, hrec, hb, State.deadline, e1, hst, hext,
      plan_make, hg, State.joinsAnother, href, ha, hj, State.staleBelow, hblocks, State.refreshRefusal, State.probationPush, STEP_LIMIT,
      RECEIPT_LIMIT, plan, Plan.length, DIGEST_BYTES, hs]
    rfl
  · have hfil : s.filling = t := by
      rw [hfil]; split
      · rename_i h0; subst h0; simp at hc; omega
      · rfl
    have hq : ¬ ((t : ℤ) = t + 1) := by omega
    simp [Id.run, live, hf, hne, hroot, hfil, p2, e2, hb, hb', hpace, State.deadline, e1, hst, hext, plan_make, hg, hrec,
      State.joinsAnother, href, ha, hj, State.staleBelow, hblocks, State.refreshRefusal, State.probationPush, STEP_LIMIT, RECEIPT_LIMIT,
      plan, Plan.length, DIGEST_BYTES, hs, hc]
    rfl

/-- **A root goes in**: the open window takes its next honest root. -/
theorem receive_ok {root : WindowRecord → ℕ → ByteArray} {reg : P2.Registration} {t i : ℕ} {s : State}
    (hroot : ∀ w k, (root w k).size = 64) (hu : reg.units = 2) (h : Open root reg t i s) (hi : i < 4) (ht : t < 6)
    (hpre : ∀ (w w' : WindowRecord) k, w.challenge = w'.challenge → w.previous = w'.previous →
      (∀ j < k, w.passes[j]! = w'.passes[j]!) → root w k = root w' k) :
    ∃ s', receive s t i (root (s.record t) i) (some #[(0, 1)]) none (some (s.step + 1)) 0 = (.ok, s') ∧
      Open root reg t (i + 1) s' := by
  obtain ⟨hb, hst, hl, hd, ⟨e1, e2, e3, e4⟩, ⟨p1, p2, p3⟩, hfil, hh⟩ := h
  have he := receive_eq (hroot (s.record t) i) hu hb hst hi ht e1 e2 p1 p2 hfil
  generalize hR : root (s.record t) i = r at he ⊢
  refine ⟨_, he, ?_⟩
  obtain ⟨hp, hreg, hf, hsz, hext, hpl, hhd, hc⟩ := hb
  have hw : t < s.windows.size := by omega
  generalize hW : (if i = 0 ∧ t ≠ 0 then s.windows.modify (t - 1) ({· with final := true}) else s.windows) = W
  have hWs : W.size = t + 1 := by rw [← hW]; split <;> simp [hsz]
  have hWt : W[t]! = s.windows[t]! := by
    rw [← hW]; split
    · rw [get!_modify, ite_eq_right (by omega)]
    · rfl
  have hWd : ∀ j < t, Done W[j]! := fun j hj => by
    rw [← hW]; split
    · rw [get!_modify]; split
      · exact hd j hj
      · exact hd j hj
    · exact hd j hj
  have hz : (W.modify t fun w => { w with
      roots := w.roots.push r, plans := w.plans.push plan, heads := w.heads.push s.head
      post := w.post.push 0, steps := w.steps.push (4 * t + i), stale := w.stale.push 2, arrived := w.arrived.push 0 })[t]! =
      { s.windows[t]! with
        roots := s.windows[t]!.roots.push r, plans := s.windows[t]!.plans.push plan
        heads := s.windows[t]!.heads.push s.head, post := s.windows[t]!.post.push 0
        steps := s.windows[t]!.steps.push (4 * t + i), stale := s.windows[t]!.stale.push 2
        arrived := s.windows[t]!.arrived.push 0 } := by
    rw [get!_modify, ite_eq_left ⟨rfl, by omega⟩, hWt]
  refine ⟨⟨hp, hreg, hf, by simpa using hWs, hext, hpl, hhd, hc⟩, by push_cast; omega, hl, fun j hj => ?_, ?_, ?_, ?_, ?_⟩
  · show Done (W.modify t _)[j]!
    rw [get!_modify, ite_eq_right (by omega)]; exact hWd j hj
  · simp only [hz]; exact ⟨e1, e2, e3, e4⟩
  · simp only [hz]; exact ⟨by rw [p1, Array.replicate_succ], by simp [p2], by rw [p3, hhd, Array.replicate_succ]⟩
  · simp
  · intro k hk
    have hr : ∀ j < i, (s.windows[t]!.roots.push r)[j]! = s.windows[t]!.roots[j]! := fun j hj => by
      rw [getElem!_pos _ j (by simp; omega), getElem!_pos _ j (by omega), Array.getElem_push_lt (by omega)]
    have hroots : ∀ m : ℕ, W[m]!.roots = s.windows[m]!.roots := fun m => by
      rw [← hW]; split
      · rw [get!_modify]; split <;> rfl
      · rfl
    simp only [hz]
    symm
    refine (hpre _ (s.record t) k ?_ ?_ fun j hj => ?_).trans ?_
    · show (W.modify t _)[t]!.challenge = s.windows[t]!.challenge
      rw [get!_modify, ite_eq_left ⟨rfl, by omega⟩, hWt]
    · simp only [State.record]
      split
      · rw [get!_modify, ite_eq_right (by omega), hroots]
      · rfl
    · have hji : j < i := by omega
      simp only [State.record, hz]
      rw [getElem!_pos _ j (by simp; omega), getElem!_pos _ j (by simp; omega)]
      simp only [Array.getElem_map, Array.getElem_range, hr j hji, p1, p3, hhd, ← Array.replicate_succ]
      simp [hji, Nat.lt_succ_of_lt hji]
    · rcases Nat.lt_succ_iff_lt_or_eq.1 hk with h | rfl
      · rw [hr k h]; exact (hh k h).symm
      · rw [getElem!_pos _ k (by simp [p2]), hR, Array.getElem_push]; simp [p2]

theorem find_open {ws : Array Win} {t : ℕ} (hs : ws.size = t + 1) (hd : ∀ j < t, Done ws[j]!)
    (h : ws[t]!.boundaryNs = none) : (Array.range ws.size).find? (fun j => ws[j]!.boundaryNs.isNone) = some t := by
  rw [Array.find?_eq_some_iff_getElem]
  refine ⟨by simp [h], t, by simp [hs], by simp, fun j hj => ?_⟩
  have := (hd j hj).1
  simp only [Array.getElem_range]
  cases hb : ws[j]!.boundaryNs with
  | none => rw [hb] at this; cases this
  | some => rfl

/-- The window ends, and the next opens with the coin just set. -/
theorem boundary_eq {s : State} {t : ℕ} (hf : s.failed = none) (hp : s.params = P2Session.SESSION.params)
    (hs : s.windows.size = t + 1) (hd : ∀ j < t, Done s.windows[j]!) (h : s.windows[t]!.boundaryNs = none) :
    ∃ b, boundary s b = if t < 5 then (.released (some (t + 1)), { s with
        windows := (s.windows.modify t ({· with boundaryNs := some b})).push { challenge := s.coins[t + 1]!, releasedNs := b } })
      else (.released none, { s with windows := s.windows.modify t ({· with boundaryNs := some b}) }) := by
  refine ⟨s.windows[t]!.releasedNs + s.params.windowNs, ?_⟩
  have h6 : s.params.windows = 6 := by rw [hp]; rfl
  unfold boundary
  simp only [Id.run, live, hf, Option.map_none]
  rw [find_open hs hd h]
  simp only [lt_irrefl, ite_false, h6, State.releaseCoin]
  by_cases ht : t < 5
  · simp only [ht, ite_true, show t + 1 < 6 by omega]; rfl
  · simp only [ht, ite_false, show ¬ t + 1 < 6 by omega]; rfl

/-- A coin set in an empty slot. -/
theorem close_eq {s : State} {t b : ℕ} {ds : Array (ℕ × ℕ)} (hf : s.failed = none) (hp : s.params = P2Session.SESSION.params)
    (hs : t < s.windows.size) (hd : ∀ j < t, Done s.windows[j]!) (h : s.windows[t]!.boundaryNs = some b)
    (hdr : s.windows[t]!.drawn = none) (hr : s.windows[t]!.roots.size = 4) (hj : s.joined = #[]) (ha : s.appends = #[])
    (hds : receiptSample 1024 s.coins[6 + t]! (s.windows[t]!.plans.map (·.length)) = some ds) :
    ∃ now, close s t now = .ok (.sampled ds, { s with
      windows := (s.windows.modify t ({· with final := true})).modify t ({· with drawn := some ds, openedNs := some now}) }) := by
  refine ⟨b + s.params.deadlineNs + 1, ?_⟩
  have h6 : s.params.windows = 6 := by rw [hp]; rfl
  have h4 : s.params.minPasses = 4 := by rw [hp]; rfl
  have hk : s.params.samples = 1024 := by rw [hp]; rfl
  have hpace : s.params.pace = none := by rw [hp]; rfl
  have hany : (s.windows.extract 0 t).any (·.drawn.isNone) = false := by
    rw [Array.any_eq_false]
    intro j hj
    have hj' : j < t := by simp at hj; omega
    have := (hd j hj').2.2.1
    rw [getElem!_pos _ j (by omega)] at this
    simp only [Array.getElem_extract, Nat.zero_add]
    cases hb : s.windows[j].drawn with
    | none => rw [hb] at this; cases this
    | some => simp
  have h0 : ¬ ((t : ℤ) < 0) := by omega
  have h1 : ¬ ((s.windows.size : ℤ) ≤ t) := by omega
  unfold close
  simp only [live, hf, Option.map_none, Int.toNat_natCast, hdr, hany, State.deadline, h, hpace, hr, h4, h6, hk, hj, ha, hds]
  simp [h1, pure, Except.pure]

theorem push_get! {α : Type} [Inhabited α] (xs : Array α) (x : α) {j : ℕ} (h : j < xs.size) :
    (xs.push x)[j]! = xs[j]! := by
  rw [getElem!_pos _ j (by simp; omega), getElem!_pos xs j h, Array.getElem_push_lt h]

theorem event_ok {held : P2Session.Held} {s s1 s2 : State} {e : Event} {c c' : ByteArray} {r : Session.Result}
    (he : (∃ n, e = .start n) ∨ (∃ n, e = .boundary n) ∨ ∃ t n, e = .close t n)
    (hc : (match e with | .close .. => c | _ => c.extract 0 Codec.COIN_BYTES) = c')
    (h1 : Verifier.withCoin 1 s e c' = .ok s1) (h2 : Session.step s1 e = .ok (r, s2))
    (h3 : Verifier.unset 1 s2 e (some r) = none) (hr : ∀ why, r ≠ .refused why) :
    P2Protocol.step held s (.event e (some c)) = .ok s2 := by
  have hk : Verifier.kept s r s2 = s2 := by cases r <;> first | rfl | exact absurd rfl (hr _)
  rcases he with ⟨n, rfl⟩ | ⟨n, rfl⟩ | ⟨t, n, rfl⟩ <;> dsimp only at hc <;> subst hc <;>
    simp [P2Protocol.step, Verifier.eventOn, h1, Flight.step_two, Shared.step_one, h2, h3, hk, bind, Except.bind, pure,
      Except.pure]

theorem event_none {held : P2Session.Held} {s s2 : State} {n : ℕ} {r : Session.Result}
    (h2 : Session.step s (.boundary n) = .ok (r, s2))
    (h3 : Verifier.unset 1 s2 (.boundary n) (some r) = none) (hr : ∀ why, r ≠ .refused why) :
    P2Protocol.step held s (.event (.boundary n) none) = .ok s2 := by
  have hk : Verifier.kept s r s2 = s2 := by cases r <;> first | rfl | exact absurd rfl (hr _)
  simp [P2Protocol.step, Verifier.eventOn, Flight.step_two, Shared.step_one, h2, h3, hk, bind, Except.bind, pure,
    Except.pure]

/-- A challenge's coin set in its empty slot. -/
theorem withCoin_ok {s : State} {e : Event} {c : ByteArray} (he : (∃ n, e = .start n) ∨ ∃ n, e = .boundary n)
    (hc : c.size = Codec.COIN_BYTES) (hp : s.params = P2Session.SESSION.params) (h6 : s.windows.size < 6)
    (h12 : s.coins.size = 12) (h0 : s.coins[s.windows.size]! = .empty) :
    Verifier.withCoin 1 s e c = .ok { s with coins := s.coins.set! s.windows.size c } := by
  have hw : s.params.windows = 6 := by rw [hp]; rfl
  have hg : s.coins[s.windows.size]? = some .empty := by
    rw [getElem!_pos _ _ (by omega)] at h0; rw [Array.getElem?_eq_getElem (by omega), h0]
  rcases he with ⟨n, rfl⟩ | ⟨n, rfl⟩ <;>
    (simp [Verifier.withCoin, hc, hw, h6, hg, ByteArray.isEmpty]; rfl)

theorem withCoin_close {s : State} {t now : ℕ} {c : ByteArray}
    (hc : c.size = Session.sampleBytes 1024 1) (hp : s.params = P2Session.SESSION.params) (h6 : t < 6)
    (h12 : s.coins.size = 12) (h0 : s.coins[6 + t]! = .empty) :
    Verifier.withCoin 1 s (.close t now) c = .ok { s with coins := s.coins.set! (6 + t) c } := by
  have hw : s.params.windows = 6 := by rw [hp]; rfl
  have hk : s.params.samples = 1024 := by rw [hp]; rfl
  have hg : s.coins[6 + t]? = some .empty := by
    rw [getElem!_pos _ _ (by omega)] at h0; rw [Array.getElem?_eq_getElem (by omega), h0]
  simp [Verifier.withCoin, hc, hw, hk, h6, hg, ByteArray.isEmpty]
  rfl

/-! ## The honest pass -/

variable (reg : P2.Registration) (blocks : ℕ → ByteArray) (paths : ℕ → Array ByteArray)

/-- Pass `k`'s seed, off the passes before it. -/
def seedAt (w : WindowRecord) (k : ℕ) : ByteArray :=
  seed w.challenge k (if k = 0 then w.previous else w.passes[k - 1]!.root)

def leafAt (w : WindowRecord) (k : ℕ) : ByteArray := receiptOf reg (seedAt w k) 0 (storeUnit blocks 0)

/-- Pass `k`'s root over its one receipt. -/
def rootAt (w : WindowRecord) (k : ℕ) : ByteArray :=
  zeroRoot (treeDomain (seedAt w k) plan) 0 (hidden (leafAt reg blocks w k) (zeros SALT_BYTES))

def openAt (w : WindowRecord) (k : ℕ) : P2.Opening :=
  ⟨k, 0, (Array.range 4).map blocks, (Array.range 4).map paths, leafAt reg blocks w k, zeros SALT_BYTES,
    zeroPath (treeDomain (seedAt w k) plan)⟩

theorem rootAt_congr (w w' : WindowRecord) (k : ℕ) (h1 : w.challenge = w'.challenge) (h2 : w.previous = w'.previous)
    (h3 : ∀ j < k, w.passes[j]! = w'.passes[j]!) : rootAt reg blocks w k = rootAt reg blocks w' k := by
  have : seedAt w k = seedAt w' k := by
    unfold seedAt
    rw [h1, h2]
    split
    · rfl
    · rw [h3 _ (by omega)]
  unfold rootAt leafAt
  rw [this]

theorem rootAt_size (w : WindowRecord) (k : ℕ) : (rootAt reg blocks w k).size = 64 := climb_size _ _ _ _ _

variable {reg blocks paths}

/-- The honest opening passes the check. -/
theorem check_openAt (hc : ∀ j < 4, reg.checkPath j (blocks j) (paths j) = true)
    (hp : ∀ j < 4, ∀ y ∈ paths j, y.size = 64) {w : WindowRecord} {k : ℕ}
    (hw : w.passes[k]! = ⟨rootAt reg blocks w k, plan, none⟩) :
    P2.checkOpeningWith (P2.unitSigns (w.seedOf k) reg.rows) reg (w.seedOf k) w.passes[k]!.plan w.passes[k]!.root k 0
      (openAt reg blocks paths w k) = none := by
  have hs : w.seedOf k = seedAt w k := by
    unfold WindowRecord.seedOf WindowRecord.previousOf seedAt; rw [hw]; rfl
  have hl : (leafAt reg blocks w k).size = 64 := hash_size _
  have hpl : plan.length = 1 := rfl
  have hb0 : plan.block 0 = 0 := by decide +kernel
  have hz : ∀ x ∈ zeroPath (treeDomain (seedAt w k) plan), x.size = DIGEST_BYTES := fun x hx => by
    obtain ⟨-, rfl⟩ := Array.mem_replicate.1 hx; exact zeros_size 64
  refine check_of_opens ⟨⟨rfl, rfl⟩, by simp [openAt, P2.UNIT_BLOCKS], fun b hb => ?_, zeros_size _, ?_, ?_⟩ ?_ ?_ ?_ hz
  · rw [hw]
    show reg.checkPath (4 * plan.block 0 + b) ((Array.range 4).map blocks)[b]! ((Array.range 4).map paths)[b]! = true
    have hb : b < 4 := hb
    rw [hb0, getElem!_pos _ b (by simpa using hb), getElem!_pos _ b (by simpa using hb)]
    simpa using hc b hb
  · rw [hs, hw]
    exact verifyOpening_zeroRoot _ 0 _ (Nat.le_refl 0) (by show 0 < 0 + leaves plan.length; rw [hpl]; decide)
  · rw [hs, hw]
    show leafReceipt (leafAt reg blocks w k) 0 plan.length = some (receiptOf reg (seedAt w k) (plan.block 0) _)
    rw [hpl, hb0]
    have hu : unitOf (openAt reg blocks paths w k) = storeUnit blocks 0 := by
      simp [unitOf, openAt, storeUnit, P2.UNIT_BLOCKS]
    rw [hu]
    unfold leafReceipt
    simp [hl, PER_LEAF, DIGEST_BYTES]
    rw [← hl, ByteArray.extract_zero_size]
    rfl
  · intro x hx
    obtain ⟨j, hj, rfl⟩ := Array.mem_map.1 hx
    have := hc j (by simpa using hj)
    unfold P2.Registration.checkPath at this
    simp only [Bool.and_eq_true, beq_iff_eq] at this
    exact this.1
  · simp [openAt, P2.UNIT_BLOCKS]
  · intro x hx y hy
    obtain ⟨j, hj, rfl⟩ := Array.mem_map.1 hx
    exact hp j (by simpa using hj) y hy

/-! ## A window -/

/-- Window `t` has ended with its four roots, and the next, if there is one, is open and empty. -/
structure Ended (reg : P2.Registration) (blocks : ℕ → ByteArray) (t : ℕ) (s : State) : Prop where
  base : Base reg (if t < 5 then t + 2 else t + 1) s
  step : s.step = 4 * t + 3
  later : ∀ j, t ≤ j → j < 6 → s.coins[6 + j]! = .empty
  done : ∀ j < t, Done s.windows[j]!
  ended : (∃ b, s.windows[t]!.boundaryNs = some b) ∧ s.windows[t]!.drawn = none ∧ s.windows[t]!.verdict = none
  passes : s.windows[t]!.plans = Array.replicate 4 plan ∧ s.windows[t]!.roots.size = 4 ∧
    s.windows[t]!.heads = Array.replicate 4 none
  filling : s.filling = t
  honest : ∀ k < 4, s.windows[t]!.roots[k]! = rootAt reg blocks (s.record t) k
  next : t < 5 → ∃ c b, s.windows[t + 1]! = { challenge := c, releasedNs := b }

/-- A window's record reads its challenge, its passes and the root before them. -/
theorem record_congr {s s' : State} {t : ℕ} (h0 : s'.digest = s.digest) (h1 : s'.windows[t]!.challenge = s.windows[t]!.challenge)
    (h2 : s'.windows[t]!.roots = s.windows[t]!.roots) (h3 : s'.windows[t]!.plans = s.windows[t]!.plans)
    (h4 : s'.windows[t]!.heads = s.windows[t]!.heads) (h5 : 0 < t → s'.windows[t - 1]!.roots = s.windows[t - 1]!.roots) :
    s'.record t = s.record t := by
  unfold State.record
  dsimp only
  rw [h0, h1, h2, h3, h4]
  congr 1
  split
  · rw [h5 ‹_›]
  · rfl

theorem ended_of {t b : ℕ} {s : State} {W : Array Win} {C : Array ByteArray} (h : Open (rootAt reg blocks) reg t 4 s)
    (hs : W.size = if t < 5 then t + 2 else t + 1) (hj : ∀ j < t, W[j]! = s.windows[j]!)
    (hW : W[t]! = { s.windows[t]! with boundaryNs := some b })
    (hn : t < 5 → ∃ c b, W[t + 1]! = { challenge := c, releasedNs := b }) (h12 : C.size = 12)
    (hC : ∀ j, (if t < 5 then t + 2 else t + 1) ≤ j → j < 12 → j ≠ t + 1 → C[j]! = s.coins[j]!) :
    Ended reg blocks t { s with coins := C, windows := W } := by
  obtain ⟨⟨hp, hreg, hf, hsz, hext, hpl, hhd, h12', hcs⟩, hst, hl, hd, ⟨e1, e2, e3, e4⟩, ⟨p1, p2, p3⟩, hfil, hh⟩ := h
  have hr : State.record { s with coins := C, windows := W } t = s.record t :=
    record_congr rfl (by simp only [hW]) (by simp only [hW]) (by simp only [hW]) (by simp only [hW])
      fun _ => by simp only [hj (t - 1) (by omega)]
  refine ⟨⟨hp, hreg, hf, hs, hext, hpl, hhd, h12, fun j h1 h2 => ?_⟩, by show s.step = _; rw [hst]; push_cast; omega, fun j h1 h2 => ?_, fun j h => ?_,
    by simp only [hW]; exact ⟨⟨b, rfl⟩, e3, e4⟩, by simp only [hW]; exact ⟨p1, p2, p3⟩, by simpa using hfil, ?_, hn⟩
  · show C[j]! = _
    rw [hC j h1 (by omega) (by split at h1 <;> omega)]
    exact hcs j (by split at h1 <;> omega) h2
  · show C[6 + j]! = _
    rw [hC (6 + j) (by split <;> omega) (by omega) (by omega)]; exact hl j h1 h2
  · simp only [hj j h]; exact hd j h
  · intro k hk
    rw [hr]; simp only [hW]; exact hh k hk

theorem boundary_ok {held : P2Session.Held} {t : ℕ} {s : State} {c : ByteArray} (hc : c.size = 64) (ht : t < 6)
    (h : Open (rootAt held.reg blocks) held.reg t 4 s) :
    ∃ b s', P2Protocol.step held s (.event (.boundary b) (if t < 5 then some c else none)) = .ok s' ∧
      Ended held.reg blocks t s' := by
  obtain ⟨⟨hp, hreg, hf, hsz, hext, hpl, hhd, h12, hcs⟩, hst, hl, hd, ⟨e1, e2, e3, e4⟩, ⟨p1, p2, p3⟩, hfil, hh⟩ := id h
  simp only [show ¬ (4 = 0) by omega, ite_false] at hfil
  by_cases h5 : t < 5
  · set c' := c.extract 0 Codec.COIN_BYTES with hc'
    have hs' : c'.size = 32 := by rw [hc', ByteArray.size_extract, hc]; rfl
    have h1 := fun n => withCoin_ok (s := s) (e := .boundary n) (.inr ⟨n, rfl⟩) hs' hp (by omega) h12
      (hcs _ (by omega) (by omega))
    obtain ⟨b, hb⟩ := boundary_eq (s := { s with coins := s.coins.set! s.windows.size c' }) hf hp hsz hd e1
    simp only [h5, ite_true] at hb ⊢
    have hget : (s.coins.set! s.windows.size c')[t + 1]! = c' := by
      rw [hsz, getElem!_pos _ _ (by simp; omega)]; simp
    refine ⟨b, _, event_ok (.inr (.inl ⟨b, rfl⟩)) rfl (h1 b) (r := .released (some (t + 1))) (congrArg Except.ok hb) ?_ (by simp), ?_⟩
    · have : s.coins.set! s.windows.size c' = s.coins.set! (t + 1) c' := by rw [hsz]
      simp [Verifier.unset, hsz, h12, hs', Codec.COIN_BYTES, show t + 1 < 12 by omega]
    · refine ended_of h (by simp [hsz, h5]) (fun j hj => ?_) (b := b) ?_ (fun _ => ⟨(s.coins.set! s.windows.size c')[t + 1]!, b, ?_⟩) (by simpa using h12)
        fun j h1 h2 h3 => ?_
      · rw [push_get! _ _ (by simp; omega), get!_modify, ite_eq_right (by omega)]
      · rw [push_get! _ _ (by simp; omega), get!_modify, ite_eq_left ⟨rfl, by omega⟩]
      · rw [getElem!_pos _ _ (by simp [hsz]), Array.getElem_push]; simp [hsz]
      · rw [getElem!_pos _ j (by simp; omega), getElem!_pos _ j (by omega)]
        rw [hsz]; grind
  · obtain ⟨b, hb⟩ := boundary_eq hf hp hsz hd e1
    simp only [h5, ite_false] at hb ⊢
    refine ⟨b, _, event_none (r := .released none) (congrArg Except.ok hb) rfl (by simp), ?_⟩
    refine ended_of h (by simp [hsz, h5]) (fun j hj => ?_) (b := b) ?_ (fun h => absurd h h5) h12
        fun j h1 h2 h3 => rfl
    · rw [get!_modify, ite_eq_right (by omega)]
    · rw [get!_modify, ite_eq_left ⟨rfl, by omega⟩]

/-! ## The sample and its openings -/

/-- What a window that `verify` accepts leaves. -/
theorem verifyBy_eq {s : State} {t : ℕ} {ds : Array (ℕ × ℕ)} {check : Array (ℕ × ℕ) → Verdict} (hf : s.failed = none)
    (ht : t < s.windows.size) (hd : s.windows[t]!.drawn = some ds) (hv : s.windows[t]!.verdict = none)
    (h0 : ds.isEmpty = false) (hc : check ds = .accept) :
    verifyBy s t check = (.accepted t, { s with windows := s.windows.modify t ({· with verdict := some .accept}) }) := by
  have h1 : ¬ ((s.windows.size : ℤ) ≤ t) := by omega
  unfold verifyBy
  simp [Id.run, live, hf, h1, hd, hv, h0, hc, show ¬ ((t : ℤ) < 0) by omega]
  rfl

/-- The window's four receipts, its sample. -/
def four : Array (ℕ × ℕ) := #[(0, 0), (1, 0), (2, 0), (3, 0)]

theorem close_ok {held : P2Session.Held} {t : ℕ} {s : State} {c : ByteArray} (hc : c.size = sampleBytes 1024 1)
    (hds : receiptSample 1024 c #[1, 1, 1, 1] = some four) (ht : t < 6) (h : Ended held.reg blocks t s) :
    ∃ now W C, P2Protocol.step held s (.event (.close t now) (some c)) = .ok { s with coins := C, windows := W } ∧
      W = (s.windows.modify t ({· with final := true})).modify t ({· with drawn := some four, openedNs := some now}) ∧
      C = s.coins.set! (6 + t) c := by
  obtain ⟨⟨hp, hreg, hf, hsz, hext, hpl, hhd, h12, hcs⟩, hst, hl, hd, ⟨⟨b, e1⟩, e3, e4⟩, ⟨p1, p2, p3⟩, hfil, hh, hn⟩ := h
  have hw : t < s.windows.size := by rw [hsz]; split <;> omega
  have hlen : (Array.replicate 4 plan).map (·.length) = #[1, 1, 1, 1] := by simp [plan, Plan.length, Array.replicate]
  have hg : (s.coins.set! (6 + t) c)[6 + t]! = c := by rw [getElem!_pos _ _ (by simp; omega)]; simp
  obtain ⟨now, hn⟩ := close_eq (s := { s with coins := s.coins.set! (6 + t) c }) (ds := four) hf hp hw hd e1 e3 p2 hpl.2.1
    hpl.1 (by simp only [hg, p1, hlen, hds])
  refine ⟨now, _, _, event_ok (.inr (.inr ⟨t, now, rfl⟩)) rfl
    (withCoin_close hc hp ht h12 (hl t le_rfl ht)) hn ?_ (by simp), rfl, rfl⟩
  have hw6 : s.params.windows = 6 := by rw [hp]; rfl
  have hk : s.params.samples = 1024 := by rw [hp]; rfl
  simp [Verifier.unset, hw6, hk, h12, hc, show 6 + t < 12 by omega]

/-- Some line presents these openings, as the check's JSON reader reads it. -/
def Presents (os : Array P2.Opening) (line : ByteArray) : Prop :=
  ∃ v, P2Session.messageOf line "openings" = some v ∧ P2Session.openingsOf v = os

/-- A line whose openings hold the store's first four blocks. -/
def Shows (blocks : ℕ → ByteArray) (line : ByteArray) : Prop :=
  ∀ v, P2Session.messageOf line "openings" = some v → ∀ o ∈ P2Session.openingsOf v, ∀ b < 4, o.blocks[b]! = blocks b

/-- **A window ends accepted**: the close and the openings line. -/
theorem sampled_ok {held : P2Session.Held} {t : ℕ} {s : State} {c : ByteArray} (hc : c.size = sampleBytes 1024 1)
    (hds : receiptSample 1024 c #[1, 1, 1, 1] = some four) (ht : t < 6)
    (hb : ∀ j < 4, held.reg.checkPath j (blocks j) (paths j) = true) (hp : ∀ j < 4, ∀ y ∈ paths j, y.size = 64)
    (hline : ∀ os : Array P2.Opening, ∃ line, Presents os line) (h : Ended held.reg blocks t s) :
    ∃ now line s', [P2Protocol.Op.event (.close t now) (some c), .openings t line].foldlM (P2Protocol.step held) s = .ok s' ∧
      Shows blocks line ∧ Base held.reg (if t < 5 then t + 2 else t + 1) s' ∧ (∀ j ≤ t, Done s'.windows[j]!) ∧
      (t < 5 → Open (rootAt held.reg blocks) held.reg (t + 1) 0 s') := by
  obtain ⟨now, W, C, hcl, hW, hC⟩ := close_ok hc hds ht h
  obtain ⟨⟨hp', hreg, hf, hsz, hext, hpl, hhd, h12, hcs⟩, hst, hl, hd, ⟨⟨b, e1⟩, e3, e4⟩, ⟨p1, p2, p3⟩, hfil, hh, hn⟩ := h
  have hw : t < s.windows.size := by rw [hsz]; split <;> omega
  have hWs : W.size = s.windows.size := by rw [hW]; simp
  have hWj : ∀ j, j ≠ t → W[j]! = s.windows[j]! := fun j hj => by
    rw [hW, get!_modify, ite_eq_right (by omega), get!_modify, ite_eq_right (by omega)]
  have hWt : W[t]! = { s.windows[t]! with final := true, drawn := some four, openedNs := some now } := by
    rw [hW, get!_modify, ite_eq_left ⟨rfl, by simpa using hw⟩, get!_modify, ite_eq_left ⟨rfl, hw⟩]
  set s2 : State := { s with coins := C, windows := W } with hs2
  have hr : s2.record t = s.record t := record_congr rfl (by simp only [hs2, hWt]) (by simp only [hs2, hWt])
    (by simp only [hs2, hWt]) (by simp only [hs2, hWt]) fun _ => by simp only [hs2, hWj (t - 1) (by omega)]
  have hpass : ∀ k < 4, (s2.record t).passes[k]! = ⟨rootAt held.reg blocks (s2.record t) k, plan, none⟩ := fun k hk => by
    rw [hr, ← hh k hk]
    unfold State.record
    simp only [p1, p2, p3]
    rw [getElem!_pos _ k (by simpa using hk)]
    simp [hk]
  obtain ⟨line, v, hv, hos⟩ := hline (Array.ofFn fun k : Fin 4 => openAt held.reg blocks paths (s2.record t) k)
  have hver : P2Session.verify P2Protocol.CHUNK held s2 t line =
      (.accepted t, { s2 with windows := W.modify t ({· with verdict := some .accept}) }) := by
    unfold P2Session.verify
    rw [hv]
    dsimp only
    refine verifyBy_eq (ds := four) hf (by rw [hWs]; exact hw) (by simp only [hs2, hWt]) (by simp only [hs2, hWt]; exact e4) rfl ?_
    have haw : s2.awaiting t = some (s2.record t, four) := by
      have h1 : ¬ ((W.size : ℤ) ≤ t) := by omega
      unfold State.awaiting
      simp [hs2, hf, h1, hWt, e4]
    rw [haw, hos]
    refine accept_chunked (by simp [four]) (by decide) (by decide) (accept_of_checks (by simp [four]) fun k hk => ?_)
    have hk : k < 4 := hk
    have hf4 : four[k]! = (k, 0) := match k, hk with | 0, _ | 1, _ | 2, _ | 3, _ => rfl
    have ho : (Array.ofFn fun k : Fin 4 => openAt held.reg blocks paths (s2.record t) k)[k]! =
        openAt held.reg blocks paths (s2.record t) k := by
      rw [getElem!_pos _ k (by simpa using hk), Array.getElem_ofFn]
    rw [hf4, ho]
    exact check_openAt hb hp (hpass k hk)
  have hbase : Base held.reg (if t < 5 then t + 2 else t + 1)
      { s2 with windows := W.modify t ({· with verdict := some .accept}) } := by
    refine ⟨hp', hreg, hf, by simpa [hWs] using hsz, hext, hpl, hhd, by simpa [hs2, hC] using h12, fun j h1 h2 => ?_⟩
    show C[j]! = _
    rw [← hcs j h1 h2, hC]; grind
  have hdone : ∀ j ≤ t, Done (W.modify t ({· with verdict := some .accept}))[j]! := by
    intro j hj
    rw [get!_modify]
    by_cases hjt : t = j
    · subst hjt
      rw [ite_eq_left ⟨rfl, by omega⟩, hWt]
      exact ⟨by simp only [e1]; rfl, p1, rfl, rfl⟩
    · rw [ite_eq_right (by omega), hWj j (by omega)]; exact hd j (by omega)
  refine ⟨now, line, { s2 with windows := W.modify t ({· with verdict := some .accept}) }, ?_, ?_, hbase, hdone, ?_⟩
  · rw [List.foldlM_cons, hcl]
    show (List.foldlM _ s2 _ : Except String State) = _
    rw [List.foldlM_cons]
    simp only [P2Protocol.step, hver]
    rfl
  · intro v' hv' o ho b hb4
    cases hv.symm.trans hv'
    rw [hos] at ho
    obtain ⟨k, rfl⟩ := Array.mem_ofFn.1 ho
    show ((Array.range 4).map blocks)[b]! = _
    rw [getElem!_pos _ b (by simpa using hb4)]; simp
  · intro h5
    obtain ⟨c0, b0, hnx⟩ := hn h5
    have hx : (W.modify t ({· with verdict := some .accept}))[t + 1]! = { challenge := c0, releasedNs := b0 } := by
      rw [get!_modify, ite_eq_right (by omega), hWj (t + 1) (by omega), hnx]
    rw [ite_eq_left h5] at hbase
    refine ⟨hbase, by show s.step = _; rw [hst]; push_cast; omega, fun j h1 h2 => ?_, fun j hj => hdone j (by omega),
      by simp only [hx]; exact ⟨trivial, trivial, trivial, trivial⟩, by simp only [hx]; exact ⟨rfl, rfl, rfl⟩, by simpa using hfil,
      fun k hk => by omega⟩
    show C[6 + j]! = _
    rw [← hl j (by omega) h2, hC]; grind

/-! ## The session -/

/-- The requests the honest log is of: challenges of 64 bytes, and closes that release `C`. -/
def Fine (blocks : ℕ → ByteArray) (C : ByteArray) : P2Protocol.Op → Prop
  | .event (.start _) (some c) => c.size = 64
  | .event (.boundary _) c => ∀ x, c = some x → x.size = 64
  | .event (.close _ _) c => c = some C
  | .root .. => True
  | .openings _ line => Shows blocks line
  | _ => False

/-- The check's JSON reader can present any root and any openings. -/
def Presentable : Prop :=
  (∀ r : ByteArray, ∃ line, P2Session.messageOf line "root" = some (.str (Flock.hexOf r))) ∧
    ∀ os : Array P2.Opening, ∃ line, Presents os line

theorem root_ok {held : P2Session.Held} {t i : ℕ} {s : State} (hr : Presentable) (hpl : held.plan = plan)
    (hu : held.reg.units = 2) (hi : i < 4) (ht : t < 6) (h : Open (rootAt held.reg blocks) held.reg t i s) :
    ∃ line s', P2Protocol.step held s (.root t i 0 line) = .ok s' ∧ Open (rootAt held.reg blocks) held.reg t (i + 1) s' := by
  obtain ⟨line, hl⟩ := hr.1 (rootAt held.reg blocks (s.record t) i)
  obtain ⟨s', hs, h'⟩ := receive_ok (rootAt_size held.reg blocks) hu h hi ht (rootAt_congr held.reg blocks)
  refine ⟨line, s', ?_, h'⟩
  have hx : (Flock.unhex (Flock.hexOf (rootAt held.reg blocks (s.record t) i))).toOption.getD .empty =
      rootAt held.reg blocks (s.record t) i := by rw [Flock.Hex.unhex_hexOf]; rfl
  have hruns : (held.plan.runs.map fun (f, c) => ((f : ℤ), (c : ℤ))) = #[(0, 1)] := by rw [hpl]; simp [plan]
  unfold P2Protocol.step P2Session.receive
  simp only [hl, hx, hruns, hs]
  rfl

theorem foldlM_append_ok {held : P2Session.Held} {a b : List P2Protocol.Op} {s s' s'' : State}
    (h : a.foldlM (P2Protocol.step held) s = .ok s') (h' : b.foldlM (P2Protocol.step held) s' = .ok s'') :
    (a ++ b).foldlM (P2Protocol.step held) s = .ok s'' := by
  rw [List.foldlM_append, h]; exact h'

/-- A run of fine requests from `s` to `s'`. -/
def Leads (held : P2Session.Held) (blocks : ℕ → ByteArray) (C : ByteArray) (s s' : State) : Prop :=
  ∃ ops : List P2Protocol.Op, ops.foldlM (P2Protocol.step held) s = .ok s' ∧ ∀ op ∈ ops, Fine blocks C op

theorem Leads.trans {held : P2Session.Held} {C : ByteArray} {s s' s'' : State} (h : Leads held blocks C s s')
    (h' : Leads held blocks C s' s'') : Leads held blocks C s s'' := by
  obtain ⟨a, ha, fa⟩ := h
  obtain ⟨b, hb, fb⟩ := h'
  exact ⟨a ++ b, foldlM_append_ok ha hb, fun op hop => (List.mem_append.1 hop).elim (fa op) (fb op)⟩

theorem Leads.one {held : P2Session.Held} {C : ByteArray} {s s' : State} {op : P2Protocol.Op}
    (h : P2Protocol.step held s op = .ok s') (hf : Fine blocks C op) : Leads held blocks C s s' :=
  ⟨[op], by rw [List.foldlM_cons, h]; rfl, fun o ho => List.mem_singleton.1 ho ▸ hf⟩

theorem roots_ok {held : P2Session.Held} {C : ByteArray} {t : ℕ} {s : State} (hr : Presentable) (hpl : held.plan = plan)
    (hu : held.reg.units = 2) (ht : t < 6) (h : Open (rootAt held.reg blocks) held.reg t 0 s) :
    ∀ i ≤ 4, ∃ s', Leads held blocks C s s' ∧ Open (rootAt held.reg blocks) held.reg t i s'
  | 0, _ => ⟨s, ⟨[], rfl, by simp⟩, h⟩
  | i + 1, hi => by
    obtain ⟨s1, h1, ho⟩ := roots_ok hr hpl hu ht h i (by omega)
    obtain ⟨line, s2, h2, ho'⟩ := root_ok hr hpl hu (by omega) ht ho
    exact ⟨s2, h1.trans (.one h2 trivial), ho'⟩

/-- **The six windows, accepted.** -/
theorem windows_ok {held : P2Session.Held} {C c : ByteArray} {s : State} (hr : Presentable) (hpl : held.plan = plan)
    (hu : held.reg.units = 2) (hb : ∀ j < 4, held.reg.checkPath j (blocks j) (paths j) = true)
    (hp : ∀ j < 4, ∀ y ∈ paths j, y.size = 64) (hC : C.size = sampleBytes 1024 1) (hc : c.size = 64)
    (hds : receiptSample 1024 C #[1, 1, 1, 1] = some four) (h : Open (rootAt held.reg blocks) held.reg 0 0 s) :
    ∀ t < 6, ∃ s', Leads held blocks C s s' ∧ Base held.reg (if t < 5 then t + 2 else t + 1) s' ∧
      (∀ j ≤ t, Done s'.windows[j]!) ∧ (t < 5 → Open (rootAt held.reg blocks) held.reg (t + 1) 0 s') := by
  have one : ∀ {t s}, t < 6 → Open (rootAt held.reg blocks) held.reg t 0 s → ∃ s', Leads held blocks C s s' ∧
      Base held.reg (if t < 5 then t + 2 else t + 1) s' ∧ (∀ j ≤ t, Done s'.windows[j]!) ∧
      (t < 5 → Open (rootAt held.reg blocks) held.reg (t + 1) 0 s') := by
    intro t s ht h
    obtain ⟨s1, l1, h1⟩ := roots_ok (C := C) hr hpl hu ht h 4 le_rfl
    obtain ⟨b, s2, l2, h2⟩ := boundary_ok hc ht h1
    obtain ⟨now, line, s3, l3, hsh, h3⟩ := sampled_ok hC hds ht hb hp hr.2 h2
    refine ⟨s3, (l1.trans (.one l2 ?_)).trans ⟨_, l3, ?_⟩, h3⟩
    · intro x hx; split at hx <;> cases hx; exact hc
    · intro op hop
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hop
      rcases hop with rfl | rfl
      exacts [rfl, hsh]
  intro t
  induction t with
  | zero => exact fun ht => one ht h
  | succ t ih =>
    intro ht
    obtain ⟨s1, l1, -, -, h1⟩ := ih (by omega)
    obtain ⟨s2, l2, h2⟩ := one ht (h1 (by omega))
    exact ⟨s2, l1.trans l2, h2⟩

/-- The session starts. -/
theorem start_ok {held : P2Session.Held} {c : ByteArray} (hu : held.reg.units = 2) (hc : c.size = 64) :
    ∃ s', P2Protocol.step held (P2Session.init held P2Session.SESSION.params (Array.replicate 12 .empty) 0)
      (.event (.start 0) (some c)) = .ok s' ∧ Open (rootAt held.reg blocks) held.reg 0 0 s' := by
  set s0 := P2Session.init held P2Session.SESSION.params (Array.replicate 12 .empty) 0 with hs0
  have hw0 : s0.windows = #[] := rfl
  have hc0 : s0.coins = Array.replicate 12 .empty := rfl
  have hp : s0.params = P2Session.SESSION.params := rfl
  have hs' : (c.extract 0 Codec.COIN_BYTES).size = 32 := by rw [ByteArray.size_extract, hc]; rfl
  have he : ∀ j < 12, s0.coins[j]! = .empty := fun j hj => by
    rw [hc0, getElem!_pos _ j (by simpa using hj)]; simp
  have h1 := withCoin_ok (s := s0) (e := .start 0) (.inl ⟨0, rfl⟩) hs' hp (by rw [hw0]; decide) (by rw [hc0]; simp)
    (he _ (by rw [hw0]; decide))
  refine ⟨_, event_ok (.inl ⟨0, rfl⟩) rfl h1 (r := .released (some 0)) rfl ?_ (by simp), ?_⟩
  · simp [Verifier.unset, State.releaseCoin, hw0, hc0, Codec.COIN_BYTES]; omega
  · refine ⟨⟨hp, rfl, rfl, by simp [State.releaseCoin, hw0], hu, ⟨rfl, rfl, rfl⟩, rfl, by simp [State.releaseCoin, hc0],
      fun j h1 h2 => ?_⟩, rfl, fun j h1 h2 => ?_, fun j hj => by omega, ⟨rfl, rfl, rfl, rfl⟩, ⟨rfl, rfl, rfl⟩, rfl,
      fun k hk => by omega⟩
    · rw [← he j (by omega)]
      show (s0.coins.set! 0 _)[j]! = _
      grind
    · rw [← he (6 + j) (by omega)]
      show (s0.coins.set! 0 _)[6 + j]! = _
      grind

end Verity.Constructions.Poub.Accept
