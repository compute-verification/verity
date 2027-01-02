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

namespace Constructions.FlockTyped.Frame
open Verity Endpoint

/-- Replacing a width check with a fixed receive preserves the entire
endpoint exactly when the public budget fits the reply. -/
theorem receiveChecked_width_iff {L : Type} (peer : L) (limit n : Nat) :
    receiveChecked peer limit (checkWidth n) = receiveFixed peer some n ↔ n ≤ limit := by
  rw [receiveChecked, receiveUntil_fixed_iff]
  refine ⟨And.left, fun fit => ⟨fit, ?_⟩⟩
  intro m h
  rw [runCheck_eq,checkWidth_eq _ _ _ (h.trans fit),decide_eq_true_eq]

end Constructions.FlockTyped.Frame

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
private theorem inputCount_send (d : Message) (q : Endpoint Party Message Bool) :
    inputCount [] (d.foldr (fun b => Endpoint.send prover [b]) q) = inputCount [] q := by
  induction d <;> simp [inputCount, *]

private theorem routes (ts : List Move) (ms ds : List Message) (inside : Bool)
    (hm : ms.length = sendCount ts) (hd : ds.map List.length = drawWidths ts) :
    let p := route (packets Linear.prover Linear.verifier id id ts ms ds) inside
    let q := fragment (Phase.request ts ds)
    (p = q ∧ (∀ m ∈ ms, m ≠ []) ∧ Separated ts inside) ∨
      (inputCount [] p < inputCount [] q ∧ ¬ ((∀ m ∈ ms, m ≠ []) ∧ Separated ts inside)) := by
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
        rw [step,hd.1,inputCount_send,inputCount_send]
        rcases ih ms ds (inside && n == 0) hm hd.2 with ⟨e,a,b⟩|lt
        · exact .inl ⟨by rw [e],a,b⟩
        · exact .inr lt
    | send =>
      rw [sendCount_send] at hm
      cases ms with
      | nil => simp at hm
      | cons m ms =>
        rw [Phase.request,fragment,inputCount]
        have tail := fun flag => ih ms ds flag (Nat.succ.inj hm) hd
        have bound (flag) : inputCount [] (route (packets Linear.prover Linear.verifier id id ts ms ds) flag) ≤
            inputCount [] (fragment (Phase.request ts ds)) := by
          rcases tail flag with ⟨e,_⟩|lt
          · exact le_of_eq (congrArg (inputCount []) e)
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
              exact Nat.succ_lt_succ (lt_of_eq_of_lt (congrArg (inputCount []) (skip bs)) lt.1)
          · refine .inr ⟨?_,by simp [Separated]⟩
            exact Nat.lt_succ_of_le (Nat.le_trans (Nat.le_of_eq (congrArg (inputCount []) (skip (b::bs)))) (bound true))

/-- Maximal runs recover exactly one receive per reply precisely when each
reply contributes bits and successive replies have a challenge bit between them. -/
theorem request_runs (ts : List Move) (ms ds : List Message) (inside : Bool)
    (hm : ms.length = sendCount ts) (hd : ds.map List.length = drawWidths ts) :
    route (packets Linear.prover Linear.verifier id id ts ms ds) inside =
      fragment (Phase.request ts ds) ↔ (∀ m ∈ ms, m ≠ []) ∧ Separated ts inside := by
  rcases routes ts ms ds inside hm hd with ⟨e,ok⟩|⟨lt,bad⟩
  · exact iff_of_true e ok
  · exact iff_of_false (fun e => (Nat.ne_of_lt lt) (congrArg (inputCount []) e)) bad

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
  dsimp +instances only [plainFraming,plainRepFrames,levelFrames,id,inferInstance,Format.Framed.map,Format.Framed.pair,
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
