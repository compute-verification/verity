import constructions.PoUS.Honest
import security.Proofs.Dataflow
import security.Definitions.Causality

/-! What acceptance establishes for any prover, on Core's execution. ONE execution throughout; no
    assumption: what a law of the digest or of the commitment would exclude is returned.

    First the run of a chain as its turns one after another; then the accepted run's messages, read
    into the values `checks` accepts; then what `checks` establishes. -/
set_option autoImplicit false
namespace Constructions.PoUS
open Verity Rounds Rounds.Execution Verity.Security

variable {I : Inputs}

/-- The replies a log records, in order. -/
def said (h : Log) : List (Option Message) := h.filterMap fun
  | .turn _ _ _ y => some y
  | .choice .. => none

/-- One turn of a chain against a strategy: the action reads the graph's input and every reply so far. -/
def turn (σ : Strategy) (p : Party) (input : Nat → Provider I Id) (d : Message) (h : Log)
    (a : ∀ n, Action I n) : Log :=
  ((σ.record p input (a (h.length + 1)) ((some d :: said h).mapM id)).run h).2

/-- The reply of a turn. -/
def reply (σ : Strategy) (p : Party) (input : Nat → Provider I Id) (d : Message) (h : Log)
    (a : ∀ n, Action I n) : Option Message :=
  ((σ.record p input (a (h.length + 1)) ((some d :: said h).mapM id)).run h).1

private def snoc {k : Nat} (x : Fin (k+1) → Option Message) (y : Option Message) : Fin (k+2) → Option Message :=
  fun j => if h : j.val < k+1 then x ⟨j.val,h⟩ else y

private theorem ofFn_snoc {k : Nat} (x : Fin (k+1) → Option Message) (y : Option Message) :
    List.ofFn (snoc x y) = List.ofFn x ++ [y] := by
  rw [List.ofFn_succ_last]
  congr 1
  · congr 1; funext i; simp [snoc]
  · simp [snoc]

variable (σ : Strategy) (p : Party) (input : Nat → Provider I Id) (d : Message)

theorem said_turn (h : Log) (a : ∀ n, Action I n) :
    said (turn σ p input d h a) = said h ++ [reply σ p input d h a] := by
  simp [turn,reply,Strategy.record,StateT.run,said,List.filterMap_append]

theorem length_turn (h : Log) (a : ∀ n, Action I n) : (turn σ p input d h a).length = h.length + 1 := by
  simp [turn,Strategy.record,StateT.run]

private theorem play_chain (acts : List (∀ n, Action I n)) : ∀ (k : Nat) (h : Log) (x : Fin (k+1) → Option Message),
    k = h.length → List.ofFn x = some d :: said h →
    ((σ.play p input (chain k acts) x).run h).2 = acts.foldl (turn σ p input d) h ∧
    ((σ.play p input (chain k acts) x).run h).1 () =
      ((some d :: said (acts.foldl (turn σ p input d) h))[h.length + acts.length]?).join := by
  induction acts with
  | nil =>
    intro k h x hk inv
    subst hk
    refine ⟨rfl,?_⟩
    simp only [List.foldl_nil,List.length_nil,Nat.add_zero]
    rw [← inv]
    show x (Fin.last _) = ((List.ofFn x)[h.length]?).join
    rw [List.getElem?_ofFn]
    simp [Fin.last]
  | cons a as ih =>
    intro k h x hk inv
    subst hk
    have args : (fun i => x ((Vector.ofFn id).get i)) = x := by funext i; simp [Vector.get]; rfl
    have step : ((σ.play p input (chain h.length (a :: as)) x).run h) =
        ((σ.play p input (chain (h.length + 1) as) (snoc x (reply σ p input d h a))).run
            (turn σ p input d h a)) := by
      simp only [Strategy.play,interactFlow,chain,Dataflow.step,Dataflow.foldM,Dataflow.foldM_rewire]
      rw [show (x ∘ (Vector.ofFn id).get) = x from args]
      have env : ∀ y : Option Message, ((Sum.elim x fun _ => y) ∘ fun j : Fin (h.length + 1 + 1) =>
          if c : j.val < h.length + 1 then Sum.inl ⟨j.val,c⟩ else Sum.inr ()) = snoc x y := by
        intro y; funext j
        simp only [snoc,Function.comp]
        split <;> rfl
      simp only [turn,reply,inv,StateT.run_bind,env]
      rfl
    have next := ih (h.length + 1) (turn σ p input d h a) (snoc x (reply σ p input d h a))
      (length_turn σ p input d h a).symm (by rw [ofFn_snoc,inv,said_turn]; rfl)
    rw [step]
    refine ⟨next.1,?_⟩
    rw [next.2,length_turn]
    simp [List.foldl_cons,Nat.add_assoc,Nat.add_comm 1]

/-- The replies of a chain's turns after a log, in order. -/
def rest : Log → List (∀ n, Action I n) → List (Option Message)
  | _, [] => []
  | h, a :: as => reply σ p input d h a :: rest (turn σ p input d h a) as

theorem said_foldl (acts : List (∀ n, Action I n)) : ∀ h : Log,
    said (acts.foldl (turn σ p input d) h) = said h ++ rest σ p input d h acts := by
  induction acts with
  | nil => intro h; simp [rest]
  | cons a as ih => intro h; rw [List.foldl_cons,ih,said_turn,rest,List.append_assoc]; rfl

theorem length_rest (acts : List (∀ n, Action I n)) : ∀ h : Log, (rest σ p input d h acts).length = acts.length := by
  induction acts with
  | nil => intro h; rfl
  | cons a as ih => intro h; simp [rest,ih]

/-- Turn t of a chain: its reply is the action's on the log of the turns before it, whose replies are
    the first t. -/
theorem rest_at (acts : List (∀ n, Action I n)) : ∀ (h : Log) (t : Nat) (lt : t < acts.length),
    ∃ g : Log, g.length = h.length + t ∧ said g = said h ++ (rest σ p input d h acts).take t ∧
      (rest σ p input d h acts)[t]? = some (reply σ p input d g acts[t]) := by
  induction acts with
  | nil => intro h t lt; cases lt
  | cons a as ih =>
    intro h t lt
    cases t with
    | zero => exact ⟨h,rfl,by simp,by simp [rest]⟩
    | succ t =>
      obtain ⟨g,len,sd,at_⟩ := ih (turn σ p input d h a) t (by simpa using lt)
      refine ⟨g,by rw [len,length_turn]; omega,?_,by simpa [rest] using at_⟩
      rw [sd,said_turn,rest,List.take_succ_cons,List.append_assoc]; rfl

theorem record_fst {n : Nat} (op : Action I n) (args : Option (List Message)) (h : Log) :
    (σ.record p input op args h).1 = args.bind fun xs =>
      if op.party == p then σ (delivered p h ++ [xs]) else op.respond (input (nextTurn h op.party)) xs := rfl

theorem rest_append (acts : List (∀ n, Action I n)) (b : ∀ n, Action I n) : ∀ h : Log,
    rest σ p input d h (acts ++ [b]) =
      rest σ p input d h acts ++ [reply σ p input d (acts.foldl (turn σ p input d) h) b] := by
  induction acts with
  | nil => intro h; rfl
  | cons a as ih => intro h; simp [rest,ih]

theorem mapM_some {α : Type} : ∀ (l : List (Option α)) (ms : List α), l.mapM id = some ms → l = ms.map some
  | [], ms, e => by cases ms <;> simp_all
  | none :: l, ms, e => by simp at e
  | some x :: l, ms, e => by
    simp only [List.mapM_cons,id,Option.pure_def,Option.bind_eq_bind,Option.bind_some] at e
    cases r : l.mapM id with
    | none => simp [r] at e
    | some ys =>
      simp only [r,Option.bind_some,Option.some.injEq] at e
      subst e
      rw [List.map_cons,← mapM_some l ys r]

theorem mapM_map_some (ms : List Message) : (ms.map some).mapM id = some ms := by
  induction ms with
  | nil => rfl
  | cons x xs ih => simp [ih]

/-- **An accepted run of a chain closed by a test.** Its messages pass the test, and each is its turn's:
    the strategy's on what the prover's turns were delivered, or the action's on the messages before it
    and an input of its party. For any strategy and any inputs. -/
theorem chain_accepted {v : Party} (hv : v ≠ p) (acts : List (∀ n, Action I n)) (check : List Message → Bool)
    (ok : ((σ.play p input (chain 0 (acts ++ [fun _ => .test v check])) (fun _ => some d)).run []).1 () = some [true]) :
    ∃ ms : List Message, ms.length = acts.length ∧ check (d :: ms) = true ∧
      ∀ (t : Nat) (a : ∀ n, Action I n), acts[t]? = some a → ∃ g : Log, g.length = t ∧
        ms[t]? = if (a (t+1)).party == p then σ (delivered p g ++ [d :: ms.take t])
          else (a (t+1)).respond (input (nextTurn g (a (t+1)).party)) (d :: ms.take t) := by
  have run := (play_chain σ p input d (acts ++ [fun _ => .test v check]) 0 [] (fun _ => some d) rfl (by simp [said])).2
  rw [run,said_foldl,rest_append] at ok
  have len := length_rest σ p input d acts []
  have at_ : (some d :: (said [] ++ (rest σ p input d [] acts ++
      [reply σ p input d (acts.foldl (turn σ p input d) []) fun _ => .test v check])))[
      ([] : Log).length + (acts ++ [fun _ => Action.test (I := I) v check]).length]? =
      some (reply σ p input d (acts.foldl (turn σ p input d) []) fun _ => .test v check) := by
    simp only [said,List.filterMap_nil,List.nil_append,List.length_nil,Nat.zero_add,List.length_append,
      List.length_singleton,List.getElem?_cons_succ]
    rw [List.getElem?_append_right (by rw [len]; exact Nat.le_refl _),len,Nat.sub_self]
    rfl
  rw [at_] at ok
  have sd0 : said (acts.foldl (turn σ p input d) []) = rest σ p input d [] acts := by rw [said_foldl]; rfl
  simp only [Option.join_some,reply,StateT.run,record_fst,sd0] at ok
  cases all : (rest σ p input d [] acts).mapM id with
  | none => simp [all] at ok
  | some ms =>
    have eq := mapM_some _ _ all
    have vp : (v == p) = false := beq_eq_false_iff_ne.mpr hv
    simp [all,Action.test,Action.respond,PrivateInput.respond,vp] at ok
    refine ⟨ms,by rw [← len,eq,List.length_map],?_,fun t a at_ => ?_⟩
    · have ok' : some [check (d :: ms)] = some [true] := ok
      simpa using ok'
    · obtain ⟨lt,rfl⟩ := List.getElem?_eq_some_iff.mp at_
      obtain ⟨g,gl,sd,get⟩ := rest_at σ p input d acts [] t lt
      simp only [List.length_nil,Nat.zero_add] at gl
      subst gl
      simp only [said,List.filterMap_nil,List.nil_append] at sd
      change said g = _ at sd
      refine ⟨g,rfl,?_⟩
      rw [eq,List.getElem?_map] at get
      have args : (some d :: said g).mapM id = some (d :: ms.take g.length) := by
        rw [sd,eq,← List.map_take]
        exact mapM_map_some (d :: ms.take g.length)
      cases m : ms[g.length]? with
      | none => rw [m] at get; cases get
      | some x =>
        rw [m] at get
        simp only [Option.map_some,Option.some.injEq] at get
        rw [get,reply,StateT.run,record_fst,args]
        rfl

/-! The run of the protocol. -/

theorem triple_at {α : Type 1} (x y z : α) : ∀ (k j : Nat), j < k →
    ((List.replicate k [x,y,z]).flatten)[3*j]? = some x ∧ ((List.replicate k [x,y,z]).flatten)[3*j+1]? = some y ∧
      ((List.replicate k [x,y,z]).flatten)[3*j+2]? = some z
  | 0, _, h => absurd h (Nat.not_lt_zero _)
  | _+1, 0, _ => by simp [List.replicate_succ]
  | k+1, j+1, h => by
    have ih := triple_at x y z k j (Nat.lt_of_succ_lt_succ h)
    have e : ∀ i, (x :: y :: z :: (List.replicate k [x,y,z]).flatten)[3*(j+1)+i]? =
        ((List.replicate k [x,y,z]).flatten)[3*j+i]? := fun i => by
      rw [show 3*(j+1)+i = (3*j+i)+1+1+1 by omega]; rfl
    show (x :: y :: z :: (List.replicate k [x,y,z]).flatten)[3*(j+1)]? = some x ∧
      (x :: y :: z :: (List.replicate k [x,y,z]).flatten)[3*(j+1)+1]? = some y ∧
      (x :: y :: z :: (List.replicate k [x,y,z]).flatten)[3*(j+1)+2]? = some z
    exact ⟨(e 0).trans ih.1,(e 1).trans ih.2.1,(e 2).trans ih.2.2⟩

theorem dec_bit (w : Nat) (b : Bool) (h : dec w [b] = [1]) : b = true := by
  cases w <;> cases b <;> simp [dec,decN,unword] at h ⊢

theorem exists_list {α : Type} (P : Nat → α → Prop) : ∀ k : Nat, (∀ j, j < k → ∃ x, P j x) →
    ∃ l : List α, l.length = k ∧ ∀ j (lt : j < l.length), P j l[j]
  | 0, _ => ⟨[],rfl,fun _ lt => absurd lt (Nat.not_lt_zero _)⟩
  | k+1, h => by
    obtain ⟨l,len,all⟩ := exists_list P k fun j lt => h j (Nat.lt_succ_of_lt lt)
    obtain ⟨x,px⟩ := h k (Nat.lt_succ_self k)
    refine ⟨l ++ [x],by simp [len],fun j lt => ?_⟩
    by_cases c : j < l.length
    · rw [List.getElem_append_left c]; exact all j c
    · have : j = l.length := by simp at lt; omega
      subst this
      simpa [len] using px

/-- **An accepted run.** ONE execution, any prover, any inputs of the attester; no assumption. The
    prover's first message, its reply to the declaration alone, is a salt and a memory; `checks`
    accepts them with the run's probes; each probe's address and clock reading are inputs of the
    attester, the address sent before the reply, and its reply is the prover's on the messages before
    it. -/
theorem accepted (S : Scheme Nat) (σ : Strategy) (d : Message) (input : Nat → Provider Ask Id)
    (ok : ((σ.play "prover" input (graph S "prover" "attester" "verifier") (fun _ => some d)).run []).1 () =
      some [true]) :
    ∃ (c salt : Nat) (M : List Nat) (ps : List (Probe Nat)) (ms : List Message) (setup : Message),
      dec S.width d = [c] ∧ σ [[d]] = some setup ∧ dec S.width setup = salt :: M ∧ checks S c salt M ps = true ∧
      ∀ j (lt : j < ps.length),
        (∃ i bits, input i (.address "attester") = some bits ∧ ms[2+3*j]? = some bits ∧
          dec S.width bits = [ps[j].address]) ∧
        (∃ i, input i (.clock "attester") = some ps[j].clock) ∧
        ∃ seen r, σ (seen ++ [d :: ms.take (3+3*j)]) = some r ∧ dec S.width r = [ps[j].reply] := by
  obtain ⟨ms,len,chk,each⟩ := chain_accepted σ "prover" input d (v := "verifier") (by decide)
    (turns S "prover" "attester" "verifier") (fun xs => verdict S (xs.map (dec S.width))) ok
  have tlen : (turns S "prover" "attester" "verifier").length = 2 + 3 * S.probes := by
    simp [turns,List.length_flatten,Nat.mul_comm]; omega
  rw [tlen] at len
  -- the setup and its check
  obtain ⟨g0,l0,m0⟩ := each 0 (proverTurn S "prover") (by simp [turns])
  have g0nil : g0 = [] := List.length_eq_zero_iff.mp l0
  subst g0nil
  simp only [proverTurn,BEq.rfl,ite_true,delivered,List.filterMap_nil,List.nil_append,List.take_zero] at m0
  obtain ⟨g1,-,m1⟩ := each 1 (admitTurn S "verifier") (by simp [turns])
  have ne : ("verifier" == "prover") = false := by decide
  simp only [admitTurn,ne,Action.respond,PrivateInput.respond] at m1
  have m0' : ms[0]? = some ms[0] := List.getElem?_eq_getElem (by omega)
  have m1' : ms[1]? = some ms[1] := List.getElem?_eq_getElem (by omega)
  have take1 : ms.take 1 = [ms[0]] := by
    rw [List.take_one]; cases ms with
    | nil => simp at len; omega
    | cons x xs => rfl
  rw [m1',take1] at m1
  have adm : admit S [dec S.width d,dec S.width ms[0]] = some ms[1] := m1.symm
  unfold admit at adm
  split at adm
  case h_2 => cases adm
  rename_i c salt M eq
  simp only [List.cons.injEq,and_true] at eq
  obtain ⟨dc,sm⟩ := eq
  split at adm
  case isFalse => cases adm
  rename_i setup
  -- the verdict
  simp only [verdict,Bool.and_eq_true,beq_iff_eq,List.all_eq_true,List.mem_range] at chk
  have probe : ∀ j, j < S.probes → ∃ q : Probe Nat, probeOk S (M.map S.digest) q.address q.reply q.clock = true ∧
      (∃ i bits, input i (.address "attester") = some bits ∧ ms[2+3*j]? = some bits ∧
        dec S.width bits = [q.address]) ∧
      (∃ i, input i (.clock "attester") = some q.clock) ∧
      ∃ seen r, σ (seen ++ [d :: ms.take (3+3*j)]) = some r ∧ dec S.width r = [q.reply] := by
    intro j lt
    obtain ⟨ta,tr,tt⟩ := triple_at (α := ∀ n, Action Ask n) (addressTurn S "attester") (proverTurn S "prover") (testTurn S "attester") S.probes j lt
    have ia : (turns S "prover" "attester" "verifier")[2+3*j]? = some (addressTurn S "attester") := by
      rw [show 2+3*j = (3*j)+1+1 by omega]; simpa [turns] using ta
    have ir : (turns S "prover" "attester" "verifier")[3+3*j]? = some (proverTurn S "prover") := by
      rw [show 3+3*j = (3*j+1)+1+1 by omega]; simpa [turns] using tr
    have it : (turns S "prover" "attester" "verifier")[4+3*j]? = some (testTurn S "attester") := by
      rw [show 4+3*j = (3*j+2)+1+1 by omega]; simpa [turns] using tt
    obtain ⟨ga,-,ma⟩ := each _ _ ia
    obtain ⟨gr,-,mr⟩ := each _ _ ir
    obtain ⟨gt,-,mt⟩ := each _ _ it
    have na : ("attester" == "prover") = false := by decide
    simp only [addressTurn,na,Action.respond,PrivateInput.respond,Bool.false_eq_true,↓reduceIte] at ma
    simp only [proverTurn,BEq.rfl,ite_true] at mr
    simp only [testTurn,na,Action.respond,PrivateInput.respond,Bool.false_eq_true,↓reduceIte] at mt
    have ea : ms[2+3*j]? = some ms[2+3*j] := List.getElem?_eq_getElem (by omega)
    have er : ms[3+3*j]? = some ms[3+3*j] := List.getElem?_eq_getElem (by omega)
    have et : ms[4+3*j]? = some ms[4+3*j] := List.getElem?_eq_getElem (by omega)
    have bit := chk.2 j lt
    rw [show 5+3*j = (4+3*j)+1 by omega,List.map_cons,List.getElem?_cons_succ,List.getElem?_map,et] at bit
    simp only [Option.map_some,Option.some.injEq] at bit
    have mt2 : ms[4+3*j]? = (input (nextTurn gt "attester") (Ask.clock "attester") : Option (Nat × Nat)).bind
        fun y => some [timely S y ((d :: ms.take (4+3*j)).map (dec S.width))] := mt
    have ma2 : ms[2+3*j]? = (input (nextTurn ga "attester") (Ask.address "attester") : Option Message).bind
        fun x => if x.length = S.width then some x else none := ma
    rw [et] at mt2
    rw [ea] at ma2
    cases cl : (input (nextTurn gt "attester") (Ask.clock "attester") : Option (Nat × Nat)) with
    | none => rw [cl] at mt2; cases mt2
    | some y =>
      rw [cl,Option.bind_some,Option.some.injEq] at mt2
      rw [mt2] at bit
      have tm := dec_bit _ _ bit
      unfold timely at tm
      have x1 : ((d :: ms.take (4+3*j)).map (dec S.width))[1]? = some (salt :: M) := by
        rw [List.map_cons,List.getElem?_cons_succ,List.getElem?_map,List.getElem?_take_of_lt (by omega),m0',
          Option.map_some,sm]
      have xl : ((d :: ms.take (4+3*j)).map (dec S.width)).length = (3+3*j) + 2 := by
        simp [List.length_take]; omega
      have x2 : ((d :: ms.take (4+3*j)).map (dec S.width))[3+3*j]? = some (dec S.width ms[2+3*j]) := by
        rw [show 3+3*j = (2+3*j)+1 by omega,List.map_cons,List.getElem?_cons_succ,List.getElem?_map,
          List.getElem?_take_of_lt (by omega),ea,Option.map_some]
      have x3 : ((d :: ms.take (4+3*j)).map (dec S.width))[3+3*j+1]? = some (dec S.width ms[3+3*j]) := by
        rw [List.map_cons,List.getElem?_cons_succ,List.getElem?_map,List.getElem?_take_of_lt (by omega),er,
          Option.map_some]
      rw [xl,show 3+3*j+2-2 = 3+3*j by omega,show 3+3*j+2-1 = 3+3*j+1 by omega,x1,x2,x3] at tm
      split at tm
      case h_2 => cases tm
      rename_i M' a r e1 e2 e3
      simp only [Option.some.injEq,List.cons.injEq] at e1 e2 e3
      obtain ⟨-,rfl⟩ := e1
      cases ad : (input (nextTurn ga "attester") (Ask.address "attester") : Option Message) with
      | none => rw [ad] at ma2; cases ma2
      | some bits =>
        rw [ad,Option.bind_some] at ma2
        split at ma2
        case isFalse => cases ma2
        rw [Option.some.injEq] at ma2
        exact ⟨⟨a,r,y⟩,tm,⟨_,bits,ad,ma2 ▸ ea,ma2 ▸ e2⟩,⟨_,cl⟩,_,_,(er ▸ mr).symm,e3⟩
  obtain ⟨ps,plen,pall⟩ := exists_list _ S.probes probe
  refine ⟨c,salt,M,ps,ms,ms[0],dc,(m0' ▸ m0).symm,sm,?_,fun j lt => (pall j lt).2⟩
  simp only [checks,Bool.and_eq_true,beq_iff_eq,List.all_eq_true]
  refine ⟨⟨setup,plen⟩,fun q mem => ?_⟩
  obtain ⟨j,lt,rfl⟩ := List.getElem_of_mem mem
  exact (pall j lt).1

/-! What the check establishes, and what is fixed before the addresses. -/

/-- **What the check establishes.** ONE execution; no assumption. The memory has the declared number of
    words and decodes to a payload that the declared commitment opens to; and each probe's reply came within
    the limit on the attester's clock and is the memory's word at the address, or the two are returned
    as a collision of the digest. -/
theorem checks_sound {α : Type} [DecidableEq α] (S : Scheme α) (c salt : α) (M : List α) (ps : List (Probe α))
    (ok : checks S c salt M ps = true) :
    M.length = S.blocks ∧ ps.length = S.probes ∧ (∃ W, payload S salt M = some W ∧ S.opens c W = true) ∧
    ∀ q ∈ ps, q.clock.1 ≤ q.clock.2 ∧ q.clock.2 ≤ q.clock.1 + S.limit ∧
      ∃ x, M[q.address]? = some x ∧ (x = q.reply ∨ (x ≠ q.reply ∧ S.digest x = S.digest q.reply)) := by
  simp only [checks,setupOk,Bool.and_eq_true,beq_iff_eq,List.all_eq_true] at ok
  obtain ⟨⟨⟨len,pay⟩,pl⟩,all⟩ := ok
  refine ⟨len,pl,?_,fun q mem => ?_⟩
  · cases pw : payload S salt M with
    | none => simp [pw] at pay
    | some W => exact ⟨W,rfl,by simpa [pw] using pay⟩
  · have h := all q mem
    simp only [probeOk,Bool.and_eq_true,beq_iff_eq,decide_eq_true_eq,List.getElem?_map] at h
    obtain ⟨⟨dg,a⟩,b⟩ := h
    cases mx : M[q.address]? with
    | none => rw [mx] at dg; cases dg
    | some x =>
      rw [mx,Option.map_some,Option.some.injEq] at dg
      exact ⟨a,b,x,rfl,Classical.byCases (fun e : x = q.reply => .inl e) fun e => .inr ⟨e,dg⟩⟩

/-- **A payload and a salt have ONE encoded memory**: a memory that decodes to the payload is its
    encoding. -/
theorem one_memory {α : Type} {S : Scheme α} (E : Encoder S) (salt : α) (M W : List α)
    (h : payload S salt M = some W) :
    M = E.memory salt W := by
  have eq := mapM_some _ _ h
  apply List.ext_getElem?
  intro i
  have at_ := congrArg (·[i]?) eq
  simp only [List.getElem?_mapIdx,List.getElem?_map,Encoder.memory] at at_ ⊢
  cases m : M[i]? <;> cases w : W[i]? <;> simp [m,w] at at_ ⊢
  exact (E.encode_decode salt i _ _ at_).symm

theorem turn_append (h : Log) (a : ∀ n, Action I n) : ∃ e, turn σ p input d h a = h ++ [e] := ⟨_,rfl⟩

theorem foldl_append (acts : List (∀ n, Action I n)) : ∀ h : Log, ∃ t, acts.foldl (turn σ p input d) h = h ++ t := by
  induction acts with
  | nil => intro h; exact ⟨[],by simp⟩
  | cons a as ih =>
    intro h
    obtain ⟨e,eq⟩ := turn_append σ p input d h a
    obtain ⟨t,et⟩ := ih (turn σ p input d h a)
    exact ⟨e :: t,by rw [List.foldl_cons,et,eq,List.append_assoc]; rfl⟩

/-- **The salt and the memory are fixed before every address and clock reading.** Over the executions
    of one prover as the attester's inputs vary, the prover's first message is its reply to the
    declaration alone; no assumption. Each later reply is fixed by what the prover has been delivered
    up to it (`Rounds.Execution.Strategy.fixed`), the address of its probe last. -/
theorem setup_fixed {Ω : Type} (inputs : Ω → Nat → Provider Ask Id) (S : Scheme Nat) (σ : Strategy) (d : Message) :
    (fun (_ : Ω) => ()) ⟶[∞,0] fun ω =>
      (σ.answers "prover" (inputs ω) (graph S "prover" "attester" "verifier") (fun _ => some d)).reply 0 := by
  have first : ∀ input : Nat → Provider Ask Id,
      (σ.answers "prover" input (graph S "prover" "attester" "verifier") (fun _ => some d)).reply 0 = σ [[d]] := by
    intro input
    rw [Strategy.answers_reply]
    have log := (play_chain σ "prover" input d (turns S "prover" "attester" "verifier" ++
      [fun _ => .test "verifier" fun xs => verdict S (xs.map (dec S.width))]) 0 [] (fun _ => some d) rfl
        (by simp [said])).1
    obtain ⟨t,et⟩ := foldl_append σ "prover" input d ((admitTurn S "verifier" :: (List.replicate S.probes
      [addressTurn S "attester",proverTurn S "prover",testTurn S "attester"]).flatten) ++
        [fun _ => .test "verifier" fun xs => verdict S (xs.map (dec S.width))])
      (turn σ "prover" input d [] (proverTurn S "prover"))
    have whole : ((σ.play "prover" input (graph S "prover" "attester" "verifier") (fun _ => some d)).run []).2 =
        turn σ "prover" input d [] (proverTurn S "prover") ++ t := by
      rw [← et]; exact log
    have one : delivered "prover" (turn σ "prover" input d [] (proverTurn S "prover")) = [[d]] := by
      simp [turn,Strategy.record,StateT.run,delivered,said,proverTurn]
    simp [whole,Strategy.delivered_append,one]
  intro u w _
  show (σ.answers "prover" (inputs u) _ _).reply 0 = (σ.answers "prover" (inputs w) _ _).reply 0
  rw [first (inputs u),first (inputs w)]

end Constructions.PoUS
