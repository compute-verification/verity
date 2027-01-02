module

public import Proofs.Constructions.FlockTyped.SessionChecks
public import Proofs.Constructions.FlockTyped.BitChannel
public import Proofs.Constructions.FlockTyped.FieldBits

/-! A fixed-width verifier can follow the projected delivery order directly.
It takes all incoming bits from the peer, including replies that disagree
with the run used to calculate the order. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Phase
open Verity Endpoint Rounds

theorem request_append (ts us : List Move) (ds es : List Message) (hd : ds.length = drawCount ts) :
    request (ts ++ us) (ds ++ es) = (request ts ds >>= fun _ => request us es) := by
  induction ts generalizing ds with
  | nil =>
    have h : ds = [] := List.length_eq_zero_iff.mp hd
    subst ds
    rfl
  | cons t ts ih =>
    cases t with
    | send => rw [List.cons_append,request,ih ds hd]; rfl
    | draw w =>
      rw [drawCount_draw] at hd
      cases ds with
      | nil => simp at hd
      | cons d ds => rw [List.cons_append,List.cons_append,request,ih ds (Nat.succ.inj hd)]; rfl

variable {R C U V : Type}

def template (p : Phase R C) (c : C) := request p.turns (p.draws c)

theorem template_append (p : Phase R C) (q : Phase U V) (c : C) (d : V) (fit : p.Fits c) :
    (p.append q).template (c,d) = (p.template c >>= fun _ => q.template d) := by
  simp only [template,turns_append,draws]
  exact request_append _ _ _ _ (p.length_draws c fit)

theorem template_via (p : Phase R C) (r : R → U) (s : U → R)
    (c : C → V) (d : V → C) (hr : ∀ a, s (r a) = a) (hc : ∀ a, d (c a) = a) (v : V) :
    (p.via r s c d hr hc).template v = p.template (d v) := rfl

/-- Composing before or after framing gives identical endpoints.
Only the first part must be supplied exactly its readers and challenges. -/
theorem requestBits_append (ts us : List Move)
    (fs gs : List (Endpoint Party Bool (Option Message))) (ds es : List Message)
    (nf : fs.length = sendCount ts) (nd : ds.length = drawCount ts) :
    requestBits (ts ++ us) (fs ++ gs) (ds ++ es) =
      appendFrames (requestBits ts fs ds) (requestBits us gs es) := by
  induction ts generalizing fs ds with
  | nil =>
    have e : fs = [] := List.length_eq_zero_iff.mp nf
    have d : ds = [] := List.length_eq_zero_iff.mp nd
    subst fs ds
    change requestBits us gs es = (requestBits us gs es >>= fun ns => .done (ns.map ([] ++ ·)))
    have eq : (fun ns : Option (List Message) =>
        (Endpoint.done (ns.map ([] ++ ·)) : Endpoint Party Bool _)) = pure := by
      funext ns; cases ns <;> rfl
    rw [eq,bind_pure]
  | cons t ts ih =>
    cases t with
    | draw n =>
      rw [sendCount_draw] at nf
      rw [drawCount_draw] at nd
      cases ds with
      | nil => simp at nd
      | cons d ds =>
        rw [List.cons_append,List.cons_append,requestBits_draw,requestBits_draw,
          ih fs ds nf (Nat.succ.inj nd),appendFrames,appendFrames,bind_assoc]
    | send =>
      rw [sendCount_send] at nf
      rw [drawCount_send] at nd
      cases fs with
      | nil => simp at nf
      | cons f fs =>
        rw [List.cons_append,List.cons_append,requestBits_send,requestBits_send,
          ih fs ds (Nat.succ.inj nf) nd,appendFrames,appendFrames,bind_assoc]
        congr 1
        funext x
        cases x with
        | none => rfl
        | some m =>
          dsimp only
          rw [bind_assoc,bind_assoc]
          congr 1
          funext a
          cases a with
          | none => rfl
          | some ms =>
            dsimp only
            rw [bind_assoc]
            change _ = (requestBits us gs es >>= fun ns => .done (ns.map ((m :: ms) ++ ·)))
            congr 1
            funext b
            cases b <;> rfl

/-- A list of fixed-width items still needs a parser. The first bit
may terminate an empty list or begin a nonempty length. -/
theorem block_ne_fixed (w limit n : Nat) :
    receiveFrame (Frame.skipBlock w) limit [] ≠ receiveFixed prover some n := by
  intro eq
  have all := ((receiveUntil_fixed_iff prover _ _ _).mp eq).2
  cases n with
  | zero => simpa [Frame.skipBlock, Frame.read_nil] using all [] (by simp)
  | succ n =>
    have short := all [false] (by simp)
    have more := all [true] (by simp)
    simp [Frame.skipBlock, Frame.read_stop] at short
    simp [Frame.skipBlock, Frame.read_more, Frame.read_nil, short] at more

end Constructions.FlockTyped.Phase

namespace Constructions.FlockTyped.Network
open Verity Endpoint Rounds Phase

variable {A : Type}
local notation "Peer" => Endpoint Party Bool A
local notation "Plan" => List (Delivery Nat Bool)

/-- The verifier's side of a two-party delivery plan, with a continuation
on the incoming stream. No received value is fixed by the plan. -/
def receivePlan : Plan → (Message → Peer) → Peer
  | [], k => k []
  | e :: es, k =>
    if e.src = Linear.prover then
      .recv prover fun b => receivePlan es (fun bs => k (b :: bs))
    else .send prover e.value (receivePlan es k)

private theorem plan_draw (d : Message) (es : Plan) (k : Message → Peer) :
    receivePlan ((d.map fun x => ⟨Linear.verifier,Linear.prover,x⟩) ++ es) k =
      (sendAll prover d >>= fun _ => receivePlan es k) := by
  induction d with
  | nil => rfl
  | cons b bs ih =>
    rw [List.map_cons,List.cons_append,receivePlan,ite_eq_right (show Linear.verifier ≠ Linear.prover by decide),ih]
    rfl

private theorem plan_reply (xs m : Message) (es : Plan) (k : Message → Peer)
    (f : Option Message → Peer)
    (cont : ∀ a : Message, a.length = xs.length + m.length → f (some a) = receivePlan es (fun ys => k (a ++ ys))) :
    (receiveFixed prover (fun ys => some (xs ++ ys)) m.length >>= f) =
      receivePlan ((m.map fun b => ⟨Linear.prover,Linear.verifier,b⟩) ++ es)
        (fun ys => k (xs ++ ys)) := by
  induction m generalizing xs with
  | nil => simpa [receiveFixed,show ∀ a, (Endpoint.done a >>= f) = f a from fun _ => rfl] using cont xs (by simp)
  | cons b bs ih =>
    simp only [List.length_cons,receiveFixed,List.map_cons,List.cons_append,receivePlan,ite_true]
    apply congrArg (Endpoint.recv prover)
    funext x
    simpa only [List.append_assoc,List.singleton_append] using! ih (xs ++ [x]) (fun a ha => cont a (by
      simp only [List.length_append,List.length_cons,List.length_nil] at ha ⊢
      omega))

def fixedFrames (limit : Nat) (ms : List Message) :=
  ms.map fun m => Frame.receiveChecked prover limit (Frame.checkWidth m.length)

/-- A continuation may use the individual reply boundaries or just the
stream. It only has to agree on the prescribed public lengths. -/
theorem request_plan (ts : List Move) (ms ds : List Message) (limit : Nat)
    (hm : ms.length = sendCount ts) (hd : ds.length = drawCount ts)
    (fit : ∀ m ∈ ms, m.length ≤ limit) (k : Option (List Message) → Peer) (g : Message → Peer)
    (agree : ∀ xs : List Message, xs.map List.length = ms.map List.length → k (some xs) = g xs.flatten) :
    (requestBits ts (fixedFrames limit ms) ds >>= k) =
      receivePlan (packets Linear.prover Linear.verifier id id ts ms ds) g := by
  induction ts generalizing ms ds k g with
  | nil =>
    have eq : ms = [] := List.length_eq_zero_iff.mp hm
    subst ms
    exact agree [] rfl
  | cons t ts ih =>
    cases t with
    | draw w =>
      rw [sendCount_draw] at hm
      rw [drawCount_draw] at hd
      cases ds with
      | nil => simp at hd
      | cons d ds =>
        rw [requestBits_draw,bind_assoc,ih ms ds hm (Nat.succ.inj hd) fit k g agree]
        exact (plan_draw d _ _).symm
    | send =>
      rw [sendCount_send] at hm
      rw [drawCount_send] at hd
      cases ms with
      | nil => simp at hm
      | cons m ms =>
        rw [fixedFrames,List.map_cons,requestBits_send,bind_assoc,Frame.receiveChecked]
        rw [receiveUntil_eq prover _ (fun a => decide (a.length = m.length)) _ _ (by
          intro a h
          rw [Frame.runCheck_eq,Frame.checkWidth_eq _ _ _ (by simpa using h)])]
        rw [(receiveUntil_fixed_iff prover _ _ m.length).mpr ⟨fit m (by simp), by simp⟩]
        refine plan_reply [] m
          (packets Linear.prover Linear.verifier id id ts ms ds) g _ ?_
        intro a size
        dsimp only
        rw [bind_assoc]
        apply ih ms ds (Nat.succ.inj hm) hd (fun y h => fit y (by simp [h]))
        intro xs lengths
        exact agree (a :: xs) (by simp [lengths,show a.length = m.length by simpa using size])

/-- The endpoint is determined by the projected plan alone, whenever the
checks only test widths and the public budget accommodates every frame. -/
theorem FieldTrace.endpoint {E R C : Type} (c : Codec E) (bits : Nat) (pos : 0 < bits)
    (width : ∀ x, (c.encode x).length = bits) (back : ∀ x, c.decode (c.encode x) = some x)
    {phase : Phase R C} {r : R} {ch : C} {sizes : List Nat} {log : List (Delivery Nat E)}
    (trace : FieldTrace c bits phase r ch sizes log)
    (limit : Nat)
    (fixed : phase.frames limit =
      (sizes.map fun n => Frame.checkWidth (n * bits)).map (Frame.receiveChecked prover limit))
    (fit : ∀ n ∈ sizes, n * bits ≤ limit)
    (k : Option (List Message) → Peer) (g : Message → Peer)
    (agree : ∀ xs : List Message, xs.map List.length = sizes.map (· * bits) → k (some xs) = g xs.flatten) :
    (requestBits phase.turns (phase.frames limit) (phase.draws ch) >>= k) =
      receivePlan (log.flatMap (Delivery.expand c.encode)) g := by
  obtain ⟨ms,ds,hm,hd,rfl,_,draws,rfl⟩ := trace
  rw [← draws, fieldLog_bits c bits pos width back _ _ _ hm hd]
  have h : phase.frames limit = fixedFrames limit (ms.map (pack c)) := by
    rw [fixed,fixedFrames]
    simp only [List.map_map,Function.comp_def,pack_length c bits width]
  rw [h]
  refine request_plan _ _ _ _ (by simpa using hm) (by simpa using hd) ?_ k g ?_
  case refine_2 =>
    intro xs lens
    apply agree
    simpa only [List.map_map,Function.comp_def,pack_length c bits width] using lens
  intro m mem
  obtain ⟨xs,hxs,rfl⟩ := List.mem_map.mp mem
  rw [pack_length c bits width]
  exact fit xs.length (List.mem_map_of_mem hxs)

end Constructions.FlockTyped.Network

namespace Constructions.FlockTyped.Network
open Verity Endpoint Rounds

/-- Between distinct replies the verifier sends at least one bit. -/
def Separated : List Move → Bool → Prop
  | [], _ => True
  | .send :: ts, inside => inside = false ∧ Separated ts true
  | .draw n :: ts, inside => Separated ts (inside && n == 0)

local notation "route" => receiveRuns Linear.prover prover (fun b : Bool => [b]) (Endpoint.done true)

-- Probe with empty inputs to count receive nodes. These two plans ignore
-- payloads, so a missing boundary strictly reduces the count.
private def reads : Endpoint Party Message Bool → Nat
  | .done _ => 0
  | .recv _ k => reads (k []) + 1
  | .send _ _ q => reads q

private theorem reads_send (d : Message) (q : Endpoint Party Message Bool) :
    reads (d.foldr (fun b => Endpoint.send prover [b]) q) = reads q := by
  induction d <;> simp [reads, *]

private theorem routes (ts : List Move) (ms ds : List Message) (inside : Bool)
    (hm : ms.length = sendCount ts) (hd : ds.map List.length = drawWidths ts) :
    let p := route (packets Linear.prover Linear.verifier id id ts ms ds) inside
    let q := fragment (Phase.request ts ds)
    (p = q ∧ (∀ m ∈ ms, m ≠ []) ∧ Separated ts inside) ∨
      (reads p < reads q ∧ ¬ ((∀ m ∈ ms, m ≠ []) ∧ Separated ts inside)) := by
  dsimp only
  induction ts generalizing ms ds inside with
  | nil =>
    have empty : ms = [] := List.eq_nil_of_length_eq_zero hm
    exact .inl ⟨rfl,by simp [empty],trivial⟩
  | cons t ts ih =>
    cases t with
    | draw n =>
      rw [sendCount_draw] at hm
      cases ds with
      | nil => contradiction
      | cons d ds =>
        simp only [List.map_cons,drawWidths,List.cons.injEq] at hd
        rw [Phase.request,fragment]
        have step : route (packets Linear.prover Linear.verifier id id (.draw n :: ts) ms (d :: ds))
            inside = _ := receiveRuns_send (d := Linear.prover)
              (show Linear.verifier ≠ Linear.prover by decide) d
              (packets Linear.prover Linear.verifier id id ts ms ds) inside
        rw [step,hd.1,reads_send,reads_send]
        rcases ih ms ds (inside && n == 0) hm hd.2 with ⟨e,a,b⟩|lt
        · exact .inl ⟨by rw [e],a,b⟩
        · exact .inr lt
    | send =>
      rw [sendCount_send] at hm
      cases ms with
      | nil => simp at hm
      | cons m ms =>
        rw [Phase.request,fragment,reads]
        have tail := fun flag => ih ms ds flag (Nat.succ.inj hm) hd
        have bound (flag) : reads (route (packets Linear.prover Linear.verifier id id ts ms ds) flag) ≤
            reads (fragment (Phase.request ts ds)) := by
          rcases tail flag with ⟨e,_⟩|lt
          · exact le_of_eq (congrArg reads e)
          · exact Nat.le_of_lt lt.1
        have skip (bs : Message) := receiveRuns_skip (sender := Linear.prover) (d := Linear.verifier)
          (peer := prover) (next := Endpoint.done true) bs (packets Linear.prover Linear.verifier id id ts ms ds)
        cases m with
        | nil => exact .inr ⟨Nat.lt_succ_of_le (bound inside),fun h => h.1 [] (by simp) rfl⟩
        | cons b bs =>
          cases inside
          · rcases tail true with ⟨e,a,s⟩|lt
            · refine .inl ⟨?_,by rw [List.forall_mem_cons]; exact ⟨List.cons_ne_nil _ _,a⟩,rfl,s⟩
              rw [← e]
              exact congrArg (fun q => Endpoint.recv prover fun _ : Message => q) (skip bs)
            · refine .inr ⟨?_,fun h => lt.2 ⟨fun m hm => h.1 m (by simp [hm]),h.2.2⟩⟩
              exact Nat.succ_lt_succ (lt_of_eq_of_lt (congrArg reads (skip bs)) lt.1)
          · refine .inr ⟨?_,by simp [Separated]⟩
            exact Nat.lt_succ_of_le (Nat.le_trans (Nat.le_of_eq (congrArg reads (skip (b::bs)))) (bound true))

/-- Maximal runs recover exactly one receive per reply precisely when each
reply contributes bits and successive replies have a challenge bit between them. -/
theorem request_runs (ts : List Move) (ms ds : List Message) (inside : Bool)
    (hm : ms.length = sendCount ts) (hd : ds.map List.length = drawWidths ts) :
    route (packets Linear.prover Linear.verifier id id ts ms ds) inside =
      fragment (Phase.request ts ds) ↔ (∀ m ∈ ms, m ≠ []) ∧ Separated ts inside := by
  rcases routes ts ms ds inside hm hd with ⟨e,ok⟩|⟨lt,bad⟩
  · exact iff_of_true e ok
  · exact iff_of_false (fun e => (Nat.ne_of_lt lt) (congrArg reads e)) bad

/-- A projected field trace gives the request for both parties. When
replies are nonempty and separated, direction changes recover boundaries.
The length and contents of later replies are never supplied to a peer. -/
theorem FieldTrace.request {E R C : Type} (c : Codec E) (bits : Nat) (pos : 0 < bits)
    (width : ∀ x, (c.encode x).length = bits) (back : ∀ x, c.decode (c.encode x) = some x)
    {p : Phase R C} {r : R} {ch : C} {sizes : List Nat} {log : List (Delivery Nat E)}
    (trace : FieldTrace c bits p r ch sizes log) (sep : Separated p.turns false)
    (ne : ∀ n ∈ sizes, 0 < n) (lens : (p.draws ch).map List.length = drawWidths p.turns) :
    route (log.flatMap (Delivery.expand c.encode)) false =
      fragment (Phase.request p.turns (p.draws ch)) := by
  obtain ⟨ms,ds,hm,hd,rfl,_,draws,rfl⟩ := trace
  rw [← draws, fieldLog_bits c bits pos width back _ _ _ hm hd]
  refine (request_runs _ _ _ false (by simpa using hm) (by rw [draws,lens])).mpr ⟨?_,sep⟩
  intro m mem
  obtain ⟨xs,hxs,rfl⟩ := List.mem_map.mp mem
  intro h
  have len := pack_length c bits width xs
  rw [h,List.length_nil] at len
  exact (Nat.mul_pos (ne _ (List.mem_map_of_mem hxs)) pos).ne len

end Constructions.FlockTyped.Network

namespace Constructions.FlockTyped.Deployed
open Verity Rounds

/-- Framing the projected request gives the reference receiver at every
budget, even when a message is malformed or never completed. -/
private theorem fold_frames (m l limit : Nat) :
    (foldPhase numberCodec 128 digestCodec 512 m l).frames limit =
      (foldFrames m l).tests.map (Frame.receiveChecked prover limit) := by
  dsimp +instances only [foldFrames,id,inferInstance,Format.Framed.map,Format.Framed.pair,Format.Framed.many,Format.Framed.one]
  simp only [foldPhase,lanesPhase,closePhase,samplePhase,Phase.rounds,Phase.frames,Phase.readers,
    List.map_append,List.map_flatten,List.map_replicate,List.map_cons,List.map_nil,
    List.nil_append,List.append_nil,List.append_assoc,Phase.receiveFrame,Format.Framing.receive_eq]

theorem front_frames (S : Constraints) (limit : Nat) :
    (frontPhase numberCodec 128 S).frames limit =
      (frontFrames S).tests.map (Frame.receiveChecked prover limit) := by
  dsimp +instances only [frontFrames,id,inferInstance,Format.Framed.map,Format.Framed.pair,Format.Framed.many,Format.Framed.one]
  simp only [frontPhase,zerocheckPhase,lincheckPhase,ringSwitchPhase,Phase.rounds,Phase.frames,Phase.readers,
    List.map_append,List.map_flatten,List.map_replicate,List.map_cons,List.map_nil,
    List.nil_append,List.append_nil,Phase.receiveFrame,Format.Framing.receive_eq]

theorem session_frames (S : Constraints) (limit : Nat) :
    (sessionPhase numberCodec 128 digestCodec 512 S).frames limit =
      (plainFraming S).tests.map (Frame.receiveChecked prover limit) := by
  have front := front_frames S limit
  have fold := fun l => fold_frames S.m l limit
  unfold Phase.frames Phase.receiveFrame at front fold
  dsimp +instances only [plainFraming,levelFrames,id,inferInstance,Format.Framed.map,Format.Framed.pair,
    Format.Framed.many,Format.Framed.one,Format.Framed.indexed]
  simp only [sessionPhase,twicePhase,repetitionPhase,openingPhase,lastPhase,lanesPhase,Phase.rounds,
    Phase.frames,Phase.readers,List.map_append,List.map_flatten,List.map_replicate,List.map_cons,List.map_nil,
    List.map_flatMap,List.nil_append,List.append_nil,List.append_assoc,Phase.receiveFrame,Format.Framing.receive_eq,front,fold]

theorem masked_session_frames (S : Constraints) (limit : Nat) :
    (maskedSessionPhase numberCodec 128 digestCodec 512 S).frames limit =
      (maskedFraming S).tests.map (Frame.receiveChecked prover limit) := by
  have front := front_frames S limit
  have fold := fun l => fold_frames S.m l limit
  unfold Phase.frames Phase.receiveFrame at front fold
  dsimp +instances only [maskedFraming,maskedRepFrames,hiddenFrames,levelFrames,id,inferInstance,
    Format.Framed.map,Format.Framed.pair,Format.Framed.many,Format.Framed.one,Format.Framed.indexed]
  simp only [maskedSessionPhase,twicePhase,maskedRepetitionPhase,innerPhase,hiddenOpeningPhase,
    closePhase,samplePhase,lastPhase,lanesPhase,Phase.rounds,Phase.frames,Phase.readers,
    List.map_append,List.map_flatten,List.map_replicate,List.map_cons,List.map_nil,
    List.map_flatMap,List.nil_append,List.append_nil,List.append_assoc,Phase.receiveFrame,Format.Framing.receive_eq,front,fold]

end Constructions.FlockTyped.Deployed
