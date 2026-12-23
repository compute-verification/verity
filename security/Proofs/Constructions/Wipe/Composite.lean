import CoreOnsiteComposition
import Proofs.Constructions.Core
import Proofs.Constructions.Wipe.Counted
import Proofs.Properties.Composition

/-!
# The counted wipe inside `onsite-counted`

`composite_accepts`: an accept of `Core.Onsite.counted` gives an accepted counted wipe, an accepted span and every tie
`counted_span` takes, read off the composite's own code, with the link the count is on the host's one link (`OneLink`);
`sound_of_run` is the same for an accepted run of Core's period.
-/

set_option autoImplicit false

namespace Verity.Constructions.Wipe.Composite

open _root_.Core
open _root_.Core.Composition hiding bind
open MemoryAttester MemoryAttester.Properties
open _root_.Properties.Composition (triples Fits DecodedAccepted)
open Verity.Constructions.Network (Sized spanCount)

/-- **The registered site has one link on the span's host besides the memory attesters'**, and it is the span's. What a site
leaves out, or a link nobody registered, is not covered. -/
def OneLink (S : Core.Site) (host link : String) : Prop :=
  S.kind? host = some .host ∧ ∀ k ∈ S.links, (k.ends.1 = host ∨ k.ends.2 = host) → ¬ S.Joins k .challenger .host → k.id = link

theorem wipeLink_one {S : Core.Site} {host l : String} (h : Onsite.wipeLink S host = .ok l) : OneLink S host l := by
  unfold Onsite.wipeLink at h
  by_cases hk : S.kind? host = some .host
  swap
  · simp [hk, throw, throwThe, MonadExceptOf.throw, bind, Except.bind] at h
  simp only [hk, ↓reduceIte, bind, Except.bind, pure, Except.pure] at h
  refine ⟨hk, fun k mem ends free => ?_⟩
  split at h
  · cases h
  · rename_i k' only
    have : k ∈ [k'] := only ▸ List.mem_filter.2 ⟨mem, decide_eq_true ⟨ends, free⟩⟩
    rw [List.mem_singleton.1 this]
    by_cases joins : S.Joins k' .certifier .host
    · simp only [joins, ↓reduceIte] at h
      exact Except.ok.inj h
    · simp [joins, throw, throwThe, MonadExceptOf.throw] at h
  · cases h

/-- A registered link is one of the site's, joins a network attester and a host, and `host` is an end of it. -/
theorem registered_own {S : Core.Site} {head link key : String} {r : NetworkVerifier.Registered}
    (h : NetworkVerifier.Registered.registered S head link key = .ok r) :
    ∃ k ∈ S.links, k.id = link ∧ (k.ends.1 = r.host ∨ k.ends.2 = r.host) ∧ ¬ S.Joins k .challenger .host := by
  unfold NetworkVerifier.Registered.registered at h
  cases hk : S.links.find? (·.id == link) with
  | none => simp [hk, throw, throwThe, MonadExceptOf.throw] at h
  | some k =>
    have name : k.id = link := by simpa using List.find?_some hk
    by_cases joins : S.Joins k .certifier .host
    swap
    · simp [hk, joins, throw, throwThe, MonadExceptOf.throw, bind, Except.bind] at h
    have free : ¬ S.Joins k .challenger .host := by
      unfold Core.Site.Joins at joins ⊢
      rcases joins with e | e <;> rw [e] <;> decide
    refine ⟨k, List.mem_of_find?_eq_some hk, name, ?_, free⟩
    simp only [hk, joins, ↓reduceIte, bind, Except.bind, pure, Except.pure] at h
    repeat' split at h
    all_goals first | (cases h; done) | skip
    all_goals (cases h; simp_all)

theorem guard_ok {α : Type} {P : Prop} [Decidable P] {m : String} {a : Unit → Flock.V α} {b : α}
    (h : (if P then a () else (throw m : Flock.V Unit) >>= a) = .ok b) : a () = .ok b := by
  split at h
  · exact h
  · cases h

/-- What `paramsOf` holds registered is read off the site beside it. -/
theorem params_registered {j : Lean.Json} {q : NetworkVerifier.Span.Params} {r : NetworkVerifier.Registered}
    (h : NetworkVerifier.Span.paramsOf j = .ok q) (hr : q.registered = some r) : ∃ sj S head key,
      Flock.J.get j "site" "the object" = .ok sj ∧ NetworkVerifier.Registered.siteOf sj = .ok S ∧
        NetworkVerifier.Registered.registered S head q.link key = .ok r := by
  unfold NetworkVerifier.Span.paramsOf at h
  obtain ⟨site, -, h⟩ := bind_iff.1 h
  obtain ⟨l, -, h⟩ := bind_iff.1 h
  replace h := guard_ok h
  iterate 7 obtain ⟨_, -, h⟩ := bind_iff.1 h
  obtain ⟨key, -, h⟩ := bind_iff.1 h
  obtain ⟨_, -, h⟩ := bind_iff.1 h
  replace h := guard_ok h
  iterate 2 obtain ⟨_, -, h⟩ := bind_iff.1 h
  replace h := guard_ok h
  iterate 2 obtain ⟨_, -, h⟩ := bind_iff.1 h
  cases site with
  | false =>
    obtain ⟨_, h₀, h⟩ := bind_iff.1 h
    obtain ⟨_, -, h⟩ := bind_iff.1 h
    cases h₀; cases h; cases hr
  | true =>
    obtain ⟨head, -, h⟩ := bind_iff.1 h
    obtain ⟨sj, hj, h⟩ := bind_iff.1 h
    obtain ⟨S, hS, h⟩ := bind_iff.1 h
    obtain ⟨o, ho, h⟩ := bind_iff.1 h
    obtain ⟨_, -, h⟩ := bind_iff.1 h
    cases h
    cases e : NetworkVerifier.Registered.registered S head l key with
    | error _ => rw [e] at ho; cases ho
    | ok r' =>
      rw [e] at ho
      cases ho
      cases hr
      exact ⟨sj, S, head, key, hj, hS, e⟩

/-- The span's parameters, as the composite decodes them, hold a registered site whose one link on the host is the span's. -/
theorem spanParams_one {j : Lean.Json} {q : NetworkVerifier.Span.Params} (h : Onsite.spanParams j = .ok q) :
    NetworkVerifier.Span.paramsOf j = .ok q ∧ ∃ S r, q.registered = some r ∧ OneLink S r.host q.link := by
  unfold Onsite.spanParams at h
  obtain ⟨p, hp, h⟩ := bind_iff.1 h
  cases hr : p.registered with
  | none => simp [hr, throw, throwThe, MonadExceptOf.throw] at h
  | some r =>
    simp only [hr] at h
    obtain ⟨sj, hj, h⟩ := bind_iff.1 h
    obtain ⟨S, hS, h⟩ := bind_iff.1 h
    obtain ⟨l, hl, h⟩ := bind_iff.1 h
    cases h
    have one := wipeLink_one hl
    have own : ∃ k ∈ S.links, k.id = q.link ∧ (k.ends.1 = r.host ∨ k.ends.2 = r.host) ∧ ¬ S.Joins k .challenger .host := by
      obtain ⟨sj', S', _, _, h₁, h₂, h₃⟩ := params_registered hp hr
      cases hj.symm.trans h₁
      cases hS.symm.trans h₂
      exact registered_own h₃
    obtain ⟨k, mem, name, ends, free⟩ := own
    exact ⟨hp, S, r, hr, by rw [← name, one.2 k mem ends free]; exact one⟩

/-- A fitting composition's first case under a component's id is the one that component accepted. -/
theorem case_at {cs : List Protocol} {ps : List Named} {ev : List Case} (fits : Fits cs ps ev) (ids : (cs.map (·.id)).Nodup)
    (each : ∀ x ∈ triples cs ps ev, DecodedAccepted x.1 x.2.1.params.toUTF8 x.2.2.commitment x.2.2.evidence) {P : Protocol}
    (mem : P ∈ cs) : ∃ k, ev.find? (fun k => k.id == P.id) = some k ∧ DecodedAccepted P k.params.toUTF8 k.commitment k.evidence := by
  obtain ⟨-, h₂, h₃, h₄⟩ := fits
  rw [← h₃] at mem
  obtain ⟨x, hx, rfl⟩ := List.mem_map.1 mem
  refine ⟨x.2.2, ?_, by rw [h₄ x hx]; exact each x hx⟩
  obtain ⟨i, hi, at_⟩ := List.mem_iff_getElem.1 hx
  simp only [triples, List.length_zip] at hi
  have hc : i < cs.length := by omega
  have he : i < ev.length := by omega
  have e₁ : x.1 = cs[i] := by rw [← at_]; simp [triples]
  have e₂ : x.2.2 = ev[i] := by rw [← at_]; simp [triples]
  have same : ∀ j (h : j < ev.length) (h' : j < cs.length), ev[j].id = cs[j].id := fun j h h' => by
    have := congrArg (·[j]?) h₂
    simpa [h, h'] using this
  rw [e₁, e₂, List.find?_eq_some_iff_getElem]
  refine ⟨by simp [same i he hc], i, he, rfl, fun j hj => ?_⟩
  simp only [Bool.not_eq_true', beq_eq_false_iff_ne]
  rw [same j (by omega) (by omega)]
  intro h
  have := (List.nodup_iff_injective_get.1 ids) (a₁ := ⟨j, by simpa using by omega⟩)
    (a₂ := ⟨i, by simpa using hc⟩) (by simpa using h)
  simp only [Fin.mk.injEq] at this
  omega

/-- A held tie of two components, each naming one value, is an equality. -/
theorem tie_eq {ev : List Case} {what : String} {a b : String} {f g : Case → Option (List ByteArray)} {k l : Case} {x y : ByteArray}
    (h : _root_.Properties.Composition.Tied ⟨what, [(a, f), (b, g)]⟩ ev) (ha : ev.find? (fun k => k.id == a) = some k)
    (hb : ev.find? (fun k => k.id == b) = some l)
    (hx : f k = some [x]) (hy : g l = some [y]) : x = y := by
  have na : _root_.Properties.Composition.named ev (a, f) = some [x] := by simp [_root_.Properties.Composition.named, ha, hx]
  have nb : _root_.Properties.Composition.named ev (b, g) = some [y] := by simp [_root_.Properties.Composition.named, hb, hy]
  rcases h with ⟨n, hn, none⟩ | ⟨d, all⟩
  · rcases List.mem_cons.1 hn with rfl | hn
    · rw [na] at none; cases none
    · rw [List.mem_singleton.1 hn, nb] at none; cases none
  · obtain ⟨_, h₁, e₁⟩ := all _ List.mem_cons_self
    obtain ⟨_, h₂, e₂⟩ := all _ (.tail _ List.mem_cons_self)
    rw [na] at h₁; rw [nb] at h₂
    cases h₁; cases h₂
    exact (e₁ x List.mem_cons_self).trans (e₂ y List.mem_cons_self).symm

theorem wipe_names {k : Case} {c : StreamedWipe.Commitment} {e : WipeProtocol.Evidence} {s : StreamedWipe.Signed} {i : ℤ}
    {l : ByteArray} (hc : WipeProtocol.decodeCommitment k.commitment = .ok c) (he : WipeProtocol.decodeEvidence k.evidence = .ok e)
    (signed : e.signed = some s) (given : e.egressMib = some i) (hl : StreamedWipe.endMessage s = .ok l) :
    Onsite.wipeNamed k = some ⟨s.startMark, StreamedWipe.startMessage c, l, i⟩ := by
  unfold Onsite.wipeNamed
  rw [hc, he]
  simp only [WipeProtocol.named, signed, given, hl]; rfl

theorem span_names {k : Case} {j : Lean.Json} {q : NetworkVerifier.Span.Params} {c : NetworkVerifier.Span.Commitment}
    (hj : canonicalJson k.params.toUTF8 = .ok j) (hq : NetworkVerifier.Span.paramsOf j = .ok q)
    (hc : NetworkVerifier.Span.commitmentOf k.commitment = .ok c) : Onsite.spanNamed k = some (NetworkVerifier.Span.named q c) := by
  unfold Onsite.spanNamed NetworkVerifier.Span.namedOf
  rw [hc, hj]
  simp only [Bind.bind, Except.bind, hq]

theorem host_named {j : Lean.Json} {q : NetworkVerifier.Span.Params} {r : NetworkVerifier.Registered}
    (hq : Onsite.spanParams j = .ok q) (hr : q.registered = some r) :
    (((Except.ok j : Flock.V Lean.Json) >>= Onsite.spanParams).toOption.bind (·.registered)).map ([·.host.toUTF8]) =
      some [r.host.toUTF8] := by
  simp only [Bind.bind, Except.bind, hq, Except.toOption, Option.bind, hr, Option.map]

theorem egress_named {k : Case} {q : NetworkVerifier.Span.Params} {c : NetworkVerifier.Span.Commitment}
    (hn : Onsite.spanNamed k = some (NetworkVerifier.Span.named q c))
    (order : c.startMark.certificate.window ≤ c.endMark.certificate.window) :
    ((Onsite.spanNamed k).bind fun n => n.egressBits.map fun b => [Onsite.mibBytes (StreamedWipe.egressUnits b)]) =
      some [Onsite.mibBytes (StreamedWipe.egressUnits ((c.endMark.certificate.window + NetworkVerifier.Span.tail q.schedule -
        c.startMark.certificate.window + 1) * NetworkVerifier.Span.capacityBits q.schedule : ℕ))] := by
  rw [hn]
  simp [NetworkVerifier.Span.named, order]

/-- Two counts with one text are one count. -/
theorem mib_inj {a b : ℤ} (h : Onsite.mibBytes a = Onsite.mibBytes b) : a = b :=
  SecurityProofs.WipeJson.intStr_inj (congrArg String.toList (String.toByteArray_inj.1 h))

/-- The span an accepted case names, as `wipe_of_span` reads it. -/
def countSpan (q : NetworkVerifier.Span.Params) (c : NetworkVerifier.Span.Commitment) : SpanCount :=
  ⟨(NetworkVerifier.Span.named q c).startMark, (NetworkVerifier.Span.named q c).startMessage,
    (NetworkVerifier.Span.named q c).endMessage, c.startMark.certificate.window, c.endMark.certificate.window,
    NetworkVerifier.Span.tail q.schedule, NetworkVerifier.Span.capacityBits q.schedule⟩

theorem count_of {q : NetworkVerifier.Span.Params} {c : {c // Sized c}} {e : NetworkVerifier.Span.Evidence}
    {n : NetworkVerifier.Span.Count} {prof : NetworkVerifier.Span.Profile} (h : Network.spanCheck q c.1 e = .accept n prof)
    (hn : n = Network.countOf q c.1) : spanCount q c e = .accept (countSpan q c.1) prof := by
  subst hn
  unfold spanCount
  rw [h]; rfl

theorem count_eq {q : NetworkVerifier.Span.Params} {c : NetworkVerifier.Span.Commitment}
    (order : c.startMark.certificate.window ≤ c.endMark.certificate.window) : ((countSpan q c).egressBits : ℤ) =
      ((c.endMark.certificate.window + NetworkVerifier.Span.tail q.schedule - c.startMark.certificate.window + 1) *
        NetworkVerifier.Span.capacityBits q.schedule : ℕ) := by
  simp only [SpanCount.egressBits, countSpan]
  congr 2
  omega

theorem certify_mib (w : StreamedWipe.Params) (n : ℤ) : (WipeProtocol.certify w n).egressMib = n := by
  unfold WipeProtocol.certify
  dsimp only
  split <;> rfl

/-- What the ties say of two accepted cases, once decoded. -/
theorem cases_tied {ev : List Case} (held : ∀ t ∈ Onsite.countedTies, _root_.Properties.Composition.Tied t ev) {kw ks : Case}
    (hkw : ev.find? (fun k => k.id == Onsite.countedWipe.id) = some kw) (hks : ev.find? (fun k => k.id == Onsite.hostSpan.id) = some ks)
    {pw : WipeProtocol.Params} {cw : StreamedWipe.Commitment} {ew : WipeProtocol.Evidence} {out : WipeProtocol.Public}
    {profw : StreamedWipe.Params × ℤ} {q : NetworkVerifier.Span.Params} {cn : NetworkVerifier.Span.Commitment}
    (hpw : (canonicalJson kw.params.toUTF8 >>= WipeProtocol.decodeParams) = .ok pw)
    (hcw : WipeProtocol.decodeCommitment kw.commitment = .ok cw) (hew : WipeProtocol.decodeEvidence kw.evidence = .ok ew)
    (hq : (canonicalJson ks.params.toUTF8 >>= Onsite.spanParams) = .ok q)
    (hcn : NetworkVerifier.Span.commitmentOf ks.commitment = .ok cn) (okw : counted.check pw cw ew = .accept out profw)
    (order : cn.startMark.certificate.window ≤ cn.endMark.certificate.window) :
    ∃ s S r, ew.signed = some s ∧ q.registered = some r ∧ pw.server = r.host.toUTF8 ∧ OneLink S r.host q.link ∧
      (NetworkVerifier.Span.named q cn).startMark = s.startMark ∧
      (NetworkVerifier.Span.named q cn).startMessage = StreamedWipe.startMessage cw ∧
      StreamedWipe.endMessage s = .ok (NetworkVerifier.Span.named q cn).endMessage ∧
      StreamedWipe.egressUnits ((cn.endMark.certificate.window + NetworkVerifier.Span.tail q.schedule -
        cn.startMark.certificate.window + 1) * NetworkVerifier.Span.capacityBits q.schedule : ℕ) = out.egressMib := by
  obtain ⟨s, i, checked, signed, given, -, rfl, rfl⟩ := counted_accepts_iff.1 okw
  obtain ⟨s', hs', ⟨-, -, -, m, hm, -⟩, -⟩ := SecurityProofs.Wipe.accepted_of checked
  obtain rfl : s = s' := Option.some.inj (signed.symm.trans hs')
  obtain ⟨j, hj, hq⟩ := bind_iff.1 hq
  obtain ⟨hq', S, r, registered, one⟩ := spanParams_one hq
  obtain ⟨last, -, hlast⟩ := endMessage_ok hm
  have nw := wipe_names hcw hew signed given hlast
  have ns := span_names hj hq' hcn
  have node := tie_eq (held Onsite.wipeNode (by simp [Onsite.countedTies])) hkw hks
    (x := pw.server) (y := r.host.toUTF8) (by
      rw [show (canonicalJson kw.params.toUTF8 >>= WipeProtocol.decodeParams) = _ from hpw]; rfl)
    (by rw [hj]; exact host_named hq registered)
  have tie (t : Tie) (ht : t ∈ Onsite.wipeCount) : _root_.Properties.Composition.Tied t ev := held t (by simp [Onsite.countedTies, ht])
  have t₁ := tie_eq (tie _ List.mem_cons_self) hkw hks (by rw [nw]; rfl) (by rw [ns]; rfl)
  have t₂ := tie_eq (tie _ (.tail _ List.mem_cons_self)) hkw hks (by rw [nw]; rfl) (by rw [ns]; rfl)
  have t₃ := tie_eq (tie _ (.tail _ (.tail _ List.mem_cons_self))) hkw hks (by rw [nw]; rfl) (by rw [ns]; rfl)
  have t₄ := tie_eq (tie _ (.tail _ (.tail _ (.tail _ List.mem_cons_self)))) hkw hks (by rw [nw]; rfl) (egress_named ns order)
  exact ⟨s, S, r, signed, registered, node, one, t₁.symm, t₂.symm,
    hlast.trans (congrArg _ t₃), (mib_inj t₄).symm.trans (certify_mib _ _).symm⟩

/-- The check of `Core.Onsite.counted`, which the executable `onsite-counted` runs, on the caller's blobs. -/
abbrev checkedBy (blobs : Array ByteArray) : List Named → ByteArray → List Case → Outcome Keyed Keyed :=
  (Onsite.counted.on blobs).check

/-- **What `onsite-counted`'s accept gives the counted wipe**, of the cases `ev`, from their bytes: the wipe's case and the
span's decode, to the verifier's parameters `pw` and `q` and the case `x`; both checks accept; and the composite's code holds
every tie of `Tied`, the wipe's server to the span's host, and that host to one registered link, the span's. -/
def Holds (ev : List Case) : Prop :=
  ∃ kw ∈ ev, ∃ ks ∈ ev, ∃ pw cw q, ∃ x : CountedCase, ∃ out profw s n profn S r,
    (canonicalJson kw.params.toUTF8 >>= WipeProtocol.decodeParams) = .ok pw ∧
    WipeProtocol.decodeCommitment kw.commitment = .ok cw ∧ WipeProtocol.decodeEvidence kw.evidence = .ok x.evidence ∧
    (canonicalJson ks.params.toUTF8 >>= Onsite.spanParams) = .ok q ∧
    NetworkVerifier.Span.commitmentOf ks.commitment = .ok x.marks.1 ∧ NetworkVerifier.Span.evidenceOf ks.evidence = .ok x.phases ∧
    counted.check pw cw x.evidence = .accept out profw ∧ x.evidence.signed = some s ∧
    spanCount q x.marks x.phases = .accept n profn ∧ Wipe.Tied cw s n out.egressMib ∧
    q.registered = some r ∧ pw.server = r.host.toUTF8 ∧ OneLink S r.host q.link

/-- **An accept of `onsite-counted` holds all of it**, on any blobs. -/
theorem composite_accepts {blobs : Array ByteArray} {ps : List Named} {c : ByteArray} {ev : List Case} {pub prof : Keyed}
    (ok : checkedBy blobs ps c ev = .accept pub prof) : Holds ev := by
  let bs := Blobs.ofArray blobs
  let cs := Onsite.countedComponents.map (·.onBlobs bs)
  obtain ⟨same, held⟩ := _root_.Properties.Composition.acceptTied _ _ _ _ _ ok
  obtain ⟨⟨fits, each, -⟩, -⟩ := _root_.Properties.Composition.acceptSame _ _ _ _ _ _ _ _ same
  have ids : (cs.map (·.id)).Nodup := by
    have : cs.map (·.id) = Onsite.countedComponents.map (·.id) := by simp [cs, BlobProtocol.onBlobs]
    rw [this]; decide +kernel
  obtain ⟨kw, hkw, pj, cw, ew, hpw, hcw, hew, out, profw, okw⟩ := case_at (P := Onsite.countedWipe) fits ids each (by
    simp only [List.mem_map]; exact ⟨(Onsite.countedWipe : BlobProtocol), by simp [Onsite.countedComponents], rfl⟩)
  obtain ⟨ks, hks, q, cn, en, hq, hcn, hen, count, profn, oks⟩ := case_at (P := Onsite.hostSpan) fits ids each (by
    simp only [List.mem_map]; exact ⟨(Onsite.hostSpan : BlobProtocol), by simp [Onsite.countedComponents], rfl⟩)
  have accepted := Network.span_accepts_iff.1 ⟨profn, oks⟩
  obtain ⟨s, S, r, signed, registered, node, one, t₁, t₂, t₃, t₄⟩ :=
    cases_tied held hkw hks hpw hcw hew hq hcn okw accepted.1.order
  exact ⟨kw, List.mem_of_find?_eq_some hkw, ks, List.mem_of_find?_eq_some hks, pj, cw, q,
    ⟨ew, ⟨cn, Network.sized_of_commitmentOf hcn⟩, en⟩, _, _, s, _, profn, S, r, hpw, hcw, hew, hq, hcn, hen, okw, signed,
    count_of oks accepted.2, ⟨t₁, t₂, t₃, (congrArg _ (count_eq accepted.1.order)).trans t₄⟩, registered, node, one⟩

/-- **An accepted run of Core's period holds cases `onsite-counted` accepts** (`Core.AcceptedRun.report`): where the period has
this composite as an accounting child, on the parameters the declaration states and a report of its blobs, commitment and
cases. Core reads one report of one party, where the cases come from the prover alone and the devices are named only inside. -/
theorem sound_of_run {I : Rounds.Inputs} {W : Type} {p v reporter : Rounds.Party} {policy : Rounds.Message → Bool}
    {accounting : List (Rounds.Graph I 1)} {input : I reporter W} {observe : W → Rounds.Message}
    {select : Rounds.Message → Option (List Named)}
    {read : Rounds.Message → Option (Array ByteArray × ByteArray × List Case)}
    (run : Verity.Constructions.Core.AcceptedRun I p v policy accounting)
    (mem : Rounds.network reporter v input observe select (fun s m => (read m).any fun x =>
      Verity.Constructions.Core.accepted (checkedBy x.1 s x.2.1 x.2.2)) ∈ accounting) :
    ∃ m d s i r x, run.Declared m d ∧ select d = some s ∧ run.SentBy reporter m i r ∧ read r = some x ∧ Holds x.2.2 := by
  obtain ⟨m, d, s, i, r, x, hd, hs, hr, hx, ok⟩ := run.report mem
  obtain ⟨_, _, ok⟩ := Verity.Constructions.Core.accepted_iff.1 ok
  exact ⟨m, d, s, i, r, x, hd, hs, hr, hx, composite_accepts ok⟩

end Verity.Constructions.Wipe.Composite
