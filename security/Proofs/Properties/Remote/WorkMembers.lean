module

public import Properties.Remote.Work
public import Proofs.Properties.Remote.Work
public import Proofs.Properties.Spec.Moved
public import Proofs.Properties.Spec.Nested
public import Proofs.Properties.Spec.Weaken
public import Proofs.Properties.Remote.Entries

/-!
# Pearl+'s run after serving is sound for each matrix multiplication inside: the proofs

The verifier's move inside the run of `forEach(matmul)` read the messages before it, which decode to the plan and the
claim, and is that run's own move on its log (`after_under`). Over the family, a move is a member's own or the last
round's (`forEach_walk`, from `Properties.Spec.Loop.each_walk`); the unit's own move is no message (`unit_send`). In an
accepted run, the verifier's accept of the run inside is in its log (`walk_accept`), and each of the verifier's entries
inside was its move then (`Core.Spec.moved`; `entry_over`): that accept is the last round's check on the members' bits,
so each member's bit is accept (`forEach_ok`), and that accept in turn was the member's own accepting move
(`member_ok`), so its check accepts the files it read (`unit_walk`). What the verifier held at each of those moves holds
the log's messages at the same places, so both moves decode the same members (`decoded_unique`), which is
`MembersHeld` (`membersHold`).
-/

@[expose] public section

namespace Properties.Remote.Work

open Core Core.Spec Properties.Spec.Loop PouwVerifier.PearlPlus
open Lean (Json)

/-- **A move of the run after serving inside the run of `forEach(matmul)` read the messages before it**, which decode,
and is that run's own move on its log. -/
theorem after_under {pp : RunSpec.After} {x : Json} {M : Log} {d : Capabilities} {mv : Move}
    (h : build spec pp .verifier x () M d = mv) (ht : mv.position.head? = some RunSpec.MATMULS)
    (hn : ∀ q res, mv ≠ .output [] q res) :
    ∃ kept sent coins opening claimed : Entry,
      M.message RunSpec.KEPT = some kept ∧ M.message RunSpec.RUN = some sent ∧
      M.message RunSpec.SAMPLE_COINS = some coins ∧ M.message RunSpec.SAMPLE_OPEN = some opening ∧
      M.message RunSpec.CLAIMS = some claimed ∧
      ∃ salt p c pl claims, RunSpec.commitmentOf kept.bytes = .ok salt ∧
        RunSpec.planOf pp salt sent.bytes coins.bytes opening.bytes = .ok (p, c, pl) ∧
        RunSpec.claimsOf pl claimed.bytes = .ok claims ∧
        ∃ mv', build MatmulSpec.forEach () .verifier (RunSpec.members c pl claims) () (M.inside RunSpec.MATMULS) d = mv' ∧
          mv'.under RunSpec.MATMULS = mv := by
  simp only [build, spec, RunSpec.afterServing, RunSpec.spec, RunSpec.order, RunSpec.afterOrder] at h
  have hout : ∀ {W : Type} {why : String} {M' : Log} {h' : Held},
      (Order.last (fun _ => throw why) : Order W).walk .verifier d RunSpec.spec.id RunSpec.spec.parties () M' h'
        none ≠ mv := fun hw => by
    obtain ⟨res, rfl⟩ := last_position hw ht
    exact hn _ _ rfl
  obtain ⟨-, kept, hk, h⟩ := walk_past_read h rfl rfl ht (by simp [RunSpec.MATMULS])
  simp only [Option.getD_some] at h
  cases hs : RunSpec.commitmentOf kept.bytes with
  | error why => rw [hs] at h; exact absurd h hout
  | ok salt =>
  rw [hs] at h
  obtain ⟨-, sent, hsent, h⟩ := walk_past_read h rfl rfl ht (by simp [RunSpec.MATMULS])
  obtain ⟨-, fresh, -, h⟩ := walk_past h rfl ht (by simp [RunSpec.MATMULS])
  obtain ⟨-, coins, hcoins, h⟩ := walk_past_read h rfl rfl ht (by simp [RunSpec.MATMULS])
  obtain ⟨-, opening, hopen, h⟩ := walk_past_read h rfl rfl ht (by simp [RunSpec.MATMULS])
  simp only [Option.getD_some] at h
  cases hpl : RunSpec.planOf pp salt sent.bytes coins.bytes opening.bytes with
  | error why => rw [hpl] at h; exact absurd h hout
  | ok pcl =>
  obtain ⟨p, c, pl⟩ := pcl
  rw [hpl] at h
  obtain ⟨-, claimed, hclaimed, h⟩ := walk_past_read h rfl rfl ht (by simp [RunSpec.MATMULS])
  simp only [Option.getD_some] at h
  cases hcl : RunSpec.claimsOf pl claimed.bytes with
  | error why => rw [hcl] at h; exact absurd h hout
  | ok claims =>
  rw [hcl] at h
  dsimp only at h
  obtain ⟨mv', hb, hu⟩ := run_under rfl h (by simpa [RunSpec.MATMULS] using ht)
  simp only [Array.size_push, List.size_toArray, List.length_nil] at hsent hcoins hopen hclaimed hb hu
  simp (disch := decide) only [message_without_ne, Log.inside_without] at hsent hcoins hopen hclaimed hb
  exact ⟨kept, sent, coins, opening, claimed, hk, hsent, hcoins, hopen, hclaimed, salt, p, c, pl, claims, hs, hpl,
    hcl, mv', hb, hu⟩

/-- The unit's verifier sends nothing. -/
theorem unit_send {x : MatmulSpec.Statement} {M : Log} {d : Capabilities} {r : Path} {q : Nat} {rs : List Party}
    {b : ByteArray} {s : String} {pg : Option String} {kp : Bool} :
    build MatmulSpec.spec () .verifier x () M d ≠ .send r q rs b s pg kp := by
  simp only [build, MatmulSpec.spec, MatmulSpec.order]
  exact round_last_send rfl (by simp)

/-- `each_walk` of `forEach(matmul)`: a member's own move, or the last round's on the members' bits. -/
theorem forEach_walk {ms : List MatmulSpec.Statement} {N : Log} {d : Capabilities} {mv : Move}
    (h : build MatmulSpec.forEach () .verifier ms () N d = mv) :
    (∃ j, ∃ hj : j < ms.length, ∃ mv', build MatmulSpec.spec () .verifier ms[j] () (N.inside j) d = mv' ∧
      mv'.under j = mv) ∨
    (∃ (bits : List (Option Stamped)) (M' : Log) (w' : Option Waits), bits.length = ms.length ∧
      (w' = none → ∀ j (hj : j < ms.length) (hb : j < bits.length),
        build MatmulSpec.spec () .verifier ms[j] () (N.inside j) d = .done bits[j]) ∧
      (Order.last (fun view => if view.held.accepts then pure () else throw FOR_EACH) : Order (Nat → Unit)).walk
        .verifier d MatmulSpec.forEach.id MatmulSpec.forEach.parties () M' bits.toArray w' = mv) := by
  rcases each_walk (S := MatmulSpec.spec) (W := Nat → Unit) (input := fun w k => w k)
      (check := fun view => if view.held.accepts then pure () else throw FOR_EACH) (d := d) (id := MatmulSpec.forEach.id)
      (parties := MatmulSpec.forEach.parties) rfl ms 0 N #[] none mv rfl h with
    ⟨j, hj, mv', hb, hu⟩ | ⟨bits, M', w', hl, hd, hlast⟩
  · simp only [Nat.zero_add] at hb hu
    exact .inl ⟨j, hj, mv', hb, hu⟩
  · simp only [Array.empty_append] at hlast
    refine .inr ⟨bits, M', w', hl, fun hw j hj hb => ?_, hlast⟩
    have := (hd hw).2 j hj hb
    simp only [Nat.zero_add] at this
    exact this

/-- **Where `forEach(matmul)`'s verifier sends or outputs accept in its run itself, each member's run ended with
accept.** -/
theorem forEach_ok {ms : List MatmulSpec.Statement} {N : Log} {d : Capabilities} {mv : Move} {q : Nat}
    (h : build MatmulSpec.forEach () .verifier ms () N d = mv)
    (hmv : (∃ rs b s pg kp, mv = .send [] q rs b s pg kp) ∨ ∃ res, mv = .output [] q res ∧ res.isOk = true) :
    ∀ j (hj : j < ms.length), ∃ b, build MatmulSpec.spec () .verifier ms[j] () (N.inside j) d = .done (some b) ∧
      b.bytes = ACCEPT := by
  rcases forEach_walk h with ⟨j, hj, mv', -, hu⟩ | ⟨bits, M', w', hl, hd, hlast⟩
  · exfalso
    rcases hmv with ⟨rs, b, s, pg, kp, rfl⟩ | ⟨res, rfl, -⟩
    · obtain ⟨r', hr', -⟩ := under_send hu; cases hr'
    · obtain ⟨r', hr', -⟩ := under_output hu; cases hr'
  · rcases hmv with ⟨rs, b, s, pg, kp, rfl⟩ | ⟨res, rfl, hok⟩
    · exact absurd hlast last_send
    · cases w' with
      | some w => exact absurd hlast last_wait
      | none =>
        cases res with
        | error why => cases hok
        | ok u =>
        obtain ⟨-, hc⟩ := last_ok hlast
        have hacc : Held.accepts bits.toArray = true := by
          dsimp only at hc
          split at hc
          · assumption
          · cases hc
        intro j hj
        obtain ⟨b, hb, hbb⟩ := accepts_get hacc (j := j) (by simp [hl, hj])
        refine ⟨b, ?_, hbb⟩
        rw [hd rfl j hj (by rw [hl]; exact hj)]
        simpa using hb

/-- **Where `forEach(matmul)`'s verifier sends or outputs accept in member `j`'s run, that is the member's accept.** -/
theorem member_ok {ms : List MatmulSpec.Statement} {N : Log} {d : Capabilities} {mv : Move} {j q : Nat}
    (h : build MatmulSpec.forEach () .verifier ms () N d = mv)
    (hmv : (∃ rs b s pg kp, mv = .send [j] q rs b s pg kp) ∨ ∃ res, mv = .output [j] q res ∧ res.isOk = true) :
    ∃ hj : j < ms.length, build MatmulSpec.spec () .verifier ms[j] () (N.inside j) d = .output [] q (.ok ()) := by
  rcases forEach_walk h with ⟨j', hj, mv', hb, hu⟩ | ⟨bits, M', w', -, -, hlast⟩
  · rcases hmv with ⟨rs, b, s, pg, kp, rfl⟩ | ⟨res, rfl, hok⟩
    · obtain ⟨r', -, rfl⟩ := under_send hu
      exact absurd hb unit_send
    · obtain ⟨r', hr', rfl⟩ := under_output hu
      obtain ⟨rfl, rfl⟩ := List.cons.inj hr'
      cases res with
      | error why => cases hok
      | ok u => exact ⟨hj, hb⟩
  · rcases hmv with ⟨rs, b, s, pg, kp, rfl⟩ | ⟨res, rfl, -⟩
    · exact absurd hlast last_send
    · exact absurd hlast last_under

/-- The verifier's messages of a log before the run of `forEach(matmul)` decode to `p`, `c`, `pl` and `claims`. -/
def Decoded (pp : RunSpec.After) (L : Log) (p : PouwVerifier.PearlPlus.Protocol.Params)
    (c : PouwVerifier.PearlPlus.Protocol.Commitment) (pl : Plan) (claims : List (Nat × Nat)) : Prop :=
  PlanHeld pp { log := L } p c pl ∧ ∃ claimed : Entry, (L.of .verifier).message RunSpec.CLAIMS = some claimed ∧
    RunSpec.claimsOf pl claimed.bytes = .ok claims

theorem decoded_unique {pp : RunSpec.After} {L : Log} {p p' : PouwVerifier.PearlPlus.Protocol.Params}
    {c c' : PouwVerifier.PearlPlus.Protocol.Commitment} {pl pl' : Plan} {claims claims' : List (Nat × Nat)}
    (h : Decoded pp L p c pl claims) (h' : Decoded pp L p' c' pl' claims') : c' = c ∧ pl' = pl ∧ claims' = claims := by
  obtain ⟨⟨k, s, co, o, hk, hs, hc, ho, salt, hsalt, hpl⟩, cl, hcl, hcls⟩ := h
  obtain ⟨⟨k', s', co', o', hk', hs', hc', ho', salt', hsalt', hpl'⟩, cl', hcl', hcls'⟩ := h'
  rw [hk] at hk'; rw [hs] at hs'; rw [hc] at hc'; rw [ho] at ho'; rw [hcl] at hcl'
  cases hk'; cases hs'; cases hc'; cases ho'; cases hcl'
  rw [hsalt] at hsalt'; cases hsalt'
  rw [hpl] at hpl'; cases hpl'
  rw [hcls] at hcls'; cases hcls'
  exact ⟨rfl, rfl, rfl⟩

/-- **The verifier's accept inside the run of `forEach(matmul)`, where each was its move then**, was the move of that run
on the log it held, whose messages are the log's, after messages that decode. -/
theorem entry_over {pp : RunSpec.After} {x : Json} {L : Log} (hM : MovedAll spec pp x L) {g : Entry} (hg : g ∈ L)
    (hs : g.sender = .verifier) {r : Path} (hr : g.run = RunSpec.MATMULS :: r) (hb : g.bytes = ACCEPT) :
    ∃ p c pl claims, Decoded pp L p c pl claims ∧ ∃ (H : Log) (d : Capabilities),
      (∀ a b q (e : Entry), ((H.inside a).inside b).message q = some e →
        ∃ e', (((L.inside a).inside b).of .verifier).message q = some e' ∧ e'.bytes = e.bytes) ∧
      (∀ e ∈ H, ∃ e' ∈ L, untimed e' = untimed e) ∧
      ∃ mv, build MatmulSpec.forEach () .verifier (RunSpec.members c pl claims) () (H.inside RunSpec.MATMULS) d = mv ∧
        ((∃ rs b s pg kp, mv = .send r g.place rs b s pg kp) ∨
          ∃ res, mv = .output r g.place res ∧ res.isOk = true) := by
  obtain ⟨i, hi, rfl⟩ := Array.mem_iff_getElem.mp hg
  obtain ⟨d, τ, hmv⟩ := hM i hi hs (by rw [hr]; simp)
  have key : ∃ mv, build spec pp .verifier x () (heldBefore L i τ) d = mv ∧
      mv.position.head? = some RunSpec.MATMULS ∧ (∀ q res, mv ≠ .output [] q res) ∧
      ∀ mv' : Move, mv'.under RunSpec.MATMULS = mv → (∃ rs b s pg kp, mv' = .send r L[i].place rs b s pg kp) ∨
        ∃ res, mv' = .output r L[i].place res ∧ res.isOk = true := by
    rcases hmv with ⟨rs, b, s, pg, kp, hm⟩ | ⟨res, hm, hbytes⟩
    · refine ⟨_, hm, by simp [Move.position, hr], fun q res h => (by cases h), fun mv' hu => ?_⟩
      rw [hr] at hu
      obtain ⟨r', hr', rfl⟩ := under_send hu
      obtain ⟨-, rfl⟩ := List.cons.inj hr'
      exact .inl ⟨rs, b, s, pg, kp, rfl⟩
    · refine ⟨_, hm, by simp [Move.position, hr], fun q res' h => ?_, fun mv' hu => ?_⟩
      · obtain ⟨h1, -⟩ := Move.output.inj h
        rw [hr] at h1
        cases h1
      · rw [hr] at hu
        obtain ⟨r', hr', rfl⟩ := under_output hu
        obtain ⟨-, rfl⟩ := List.cons.inj hr'
        refine .inr ⟨res, rfl, ?_⟩
        cases hres : res.isOk
        · rw [hres, hb] at hbytes
          have := congrArg ByteArray.data hbytes
          simp [ACCEPT, REJECT] at this
        · rfl
  obtain ⟨mv, hm, ht, hn, hu⟩ := key
  obtain ⟨kept, sent, coins, opening, claimed, hk, hse, hco, hop, hcl, salt, p, c, pl, claims, hsalt, hpl, hcls, mv',
    hb', hu'⟩ := after_under hm ht hn
  obtain ⟨k', hk', hkb⟩ := message_before hk
  obtain ⟨s', hs', hsb⟩ := message_before hse
  obtain ⟨co', hc', hcb⟩ := message_before hco
  obtain ⟨o', ho', hob⟩ := message_before hop
  obtain ⟨cl', hcl', hclb⟩ := message_before hcl
  refine ⟨p, c, pl, claims, ⟨⟨k', s', co', o', hk', hs', hc', ho', salt, by rw [hkb]; exact hsalt,
    by rw [hsb, hcb, hob]; exact hpl⟩, cl', hcl', by rw [hclb]; exact hcls⟩, heldBefore L i τ, d,
    fun a b q e he => message_before_inside he, fun e he => mem_before he, mv', hb', hu mv' hu'⟩

/-- **Where the verifier's accept of the run of `forEach(matmul)` is in a log whose verifier's entries inside are each
its move then, each member of that run has `UnitHeld`.** -/
theorem membersHeld_at {pp : RunSpec.After} {x : Json} {L : Log} (hM : MovedAll spec pp x L) {e : Entry} (he : e ∈ L)
    (her : e.run = [RunSpec.MATMULS]) (hes : e.sender = .verifier) (heb : e.bytes = ACCEPT) :
    MembersHeld pp { log := L } := by
  obtain ⟨p, c, pl, claims, ⟨hP, claimed, hcl, hcls⟩, H, d', -, hHL, mv, hb, hmv⟩ := entry_over hM he hes her heb
  refine ⟨p, c, pl, hP, claimed, claims, hcl, hcls, fun j hj => ?_⟩
  obtain ⟨b, hbj, hbb⟩ := forEach_ok hb hmv j hj
  unfold build at hbj
  obtain ⟨f, hf, ⟨hfr, hfs, -⟩, hfb⟩ := walk_done_bytes d' _ _ _ _ _ _ _ hbj
  have hf1 := mem_inside_run (mem_inside_run hf)
  obtain ⟨g, hg, hgu⟩ := hHL _ hf1
  have hgr : g.run = RunSpec.MATMULS :: [j] := by
    have := congrArg Entry.run hgu
    simpa [untimed, hfr] using this
  have hgs : g.sender = .verifier := by
    have := congrArg Entry.sender hgu
    simpa [untimed, hfs] using this
  have hgb : g.bytes = ACCEPT := by
    have := congrArg Entry.bytes hgu
    simp only [untimed] at this
    rw [this, hfb, hbb]
  obtain ⟨p₂, c₂, pl₂, claims₂, hD₂, H₂, d₂, hmsg₂, -, mv₂, hb₂, hmv₂⟩ := entry_over hM hg hgs hgr hgb
  obtain ⟨rfl, rfl, rfl⟩ := decoded_unique ⟨hP, claimed, hcl, hcls⟩ hD₂
  obtain ⟨hj₂, hu⟩ := member_ok hb₂ hmv₂
  obtain ⟨u, hu0, huc⟩ := unit_walk hu
  obtain ⟨u', hu', hub⟩ := hmsg₂ _ _ _ _ hu0
  exact unitHeld_of_check hu' (by rw [hub]; exact huc)

/-- **In an accepted run of the run after serving, where each of the verifier's entries inside was its move then,
each member of the run of `forEach(matmul)` has `UnitHeld`.** -/
theorem membersHeld_of {pp : RunSpec.After} {x : Json} {L : Log} (hA : Accepted spec pp x (resultOf L).log)
    (hM : MovedAll spec pp x L) : MembersHeld pp { log := L } := by
  obtain ⟨held, d, place, τ, rfl, h⟩ := hA
  obtain ⟨-, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, ⟨e, he, her, hes, -, heb⟩, -, -⟩ :=
    walk_accept h
  obtain ⟨e', he', rfl⟩ := mem_held he
  have hL : e' ∈ L := by
    have h1 := (Array.mem_filter.mp he').1
    obtain ⟨C, hC⟩ := Properties.Remote.toBit_prefix (shared L)
    have h2 : e' ∈ shared L := hC ▸ Array.mem_append_left C h1
    exact (Array.mem_filter.mp h2).1
  exact membersHeld_at hM hL her hes heb

/-- `membersHeld_of` of the run up to its bit. -/
theorem membersHeld_result {pp : RunSpec.After} {x : Json} {L : Log} (hA : Accepted spec pp x (resultOf L).log)
    (hM : MovedAll spec pp x (resultOf L).log) : MembersHeld pp (resultOf L) := by
  obtain ⟨held, d, place, τ, rfl, h⟩ := hA
  obtain ⟨-, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, ⟨e, he, her, hes, -, heb⟩, -, -⟩ :=
    walk_accept h
  obtain ⟨e', he', rfl⟩ := mem_held he
  exact membersHeld_at hM (Array.mem_filter.mp he').1 her hes heb

theorem membersHold : MembersHold := fun pp x device fuel =>
  soundForMono spec pp x device fuel
    (fun run => Accepted spec pp x (resultOf run.log).log ∧ MovedAll spec pp x run.log)
    (fun run => MembersHeld pp run) (0 + 0) 0 (fun run h => membersHeld_of h.1 h.2) (by simp)
    (soundForAnd spec pp x device fuel _ _ 0 0 (bitAccepted spec pp x device fuel) (moved spec pp x device fuel))

/-- **The run after serving is sound at 0 for `MembersHeld` of its run up to its bit**, on every device family and for
every fuel. -/
theorem membersHold_result (pp : RunSpec.After) (x : Json) (device : Party → Nat → Capabilities) (fuel : Nat) :
    spec.SoundFor pp x device fuel (fun run => MembersHeld pp (resultOf run.log)) 0 :=
  soundForMono spec pp x device fuel
    (fun run => Accepted spec pp x (resultOf run.log).log ∧ MovedAll spec pp x run.log)
    (fun run => MembersHeld pp (resultOf run.log)) (0 + 0) 0
    (fun run h => membersHeld_result h.1 (movedAll_result h.2)) (by simp)
    (soundForAnd spec pp x device fuel _ _ 0 0 (bitAccepted spec pp x device fuel) (moved spec pp x device fuel))

end Properties.Remote.Work
