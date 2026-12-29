import constructions.PoUS.Honest
import security.Definitions.Causality

/-! What acceptance establishes for any prover, on Core's execution. ONE execution throughout; no
    assumption: what a law of the digest or of the commitment would exclude is returned.

    First each message of a chain's run as its turn's; then the accepted run's messages, read into the
    values `accepts` accepts; then what `accepts` establishes. -/
set_option autoImplicit false
namespace Constructions.PoUS
open Common Verity Rounds Rounds.Execution Verity.Security

variable {I : Inputs}

/-- Each message of a chain's run is its turn's: the prover's reply to all it was delivered, or the
    action's on the messages before. ONE execution, any prover, any inputs. -/
theorem message_at (σ : Strategy) (p : Party) (input : Nat → Provider I Id) (d : Message) {as : List (∀ n, Action I n)}
    {ms : List Message} (all : said (as.foldl (turn σ p input d) []) = ms.map some) (t : Nat) (a : ∀ n, Action I n)
    (at_ : as[t]? = some a) : ∃ g : Log, g.length = t ∧
      ms[t]? = if (a (t+1)).party == p then σ (delivered p g ++ [d :: ms.take t])
        else (a (t+1)).respond (input (nextTurn g (a (t+1)).party)) (d :: ms.take t) := by
  obtain ⟨lt,rfl⟩ := List.getElem?_eq_some_iff.mp at_
  have get := said_at σ p input d as lt
  have before := said_take σ p input d as t
  have len := length_turns σ p input d (as.take t) []
  rw [List.length_nil,Nat.zero_add,List.length_take,Nat.min_eq_left (Nat.le_of_lt lt)] at len
  generalize (as.take t).foldl (turn σ p input d) [] = g at get before len
  have args : (some d :: said g).mapM id = some (d :: ms.take t) := by
    rw [← before,all,← List.map_take]; exact mapM_map_some (d :: ms.take t)
  rw [all,List.getElem?_map,reply,StateT.run,record_fst,args,len] at get
  refine ⟨g,len,?_⟩
  cases m : ms[t]? with
  | none => rw [m] at get; cases get
  | some x => rw [m] at get; exact Option.some.inj get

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

theorem exists_list {α : Type} (P : Nat → α → Prop) (k : Nat) (h : ∀ j, j < k → ∃ x, P j x) :
    ∃ l : List α, l.length = k ∧ ∀ j (lt : j < l.length), P j l[j] :=
  ⟨List.ofFn fun j : Fin k => (h j j.isLt).choose,List.length_ofFn,fun j lt => by
    rw [List.getElem_ofFn]; exact (h j (by simpa using lt)).choose_spec⟩

/-- **An accepted run.** ONE execution, any prover, any inputs of the attester; no assumption. The
    prover's first message is a salt and a memory, which `accepts` accepts with the run's probes; each
    address and clock reading is the attester's input, and each address is sent before its reply. -/
theorem accepted (S : Scheme Nat) (σ : Strategy) (d : Message) (input : Nat → Provider Ask Id)
    (ok : outcome σ "prover" input d (graph S "prover" "attester" "verifier") = some [true]) :
    ∃ (c salt : Nat) (M : List Nat) (ps : List (Probe Nat)) (ms : List Message) (setup : Message),
      dec S.width d = [c] ∧ σ [[d]] = some setup ∧ dec S.width setup = salt :: M ∧ accepts S c salt M ps = true ∧
      ∀ j (lt : j < ps.length),
        (∃ i bits, input i (.address "attester") = some bits ∧ ms[2+3*j]? = some bits ∧
          dec S.width bits = [ps[j].address]) ∧
        (∃ i, input i (.clock "attester") = some ps[j].clock) ∧
        ∃ seen r, σ (seen ++ [d :: ms.take (3+3*j)]) = some r ∧ dec S.width r = [ps[j].reply] := by
  obtain ⟨ms,all,chk⟩ := chain_accepted (v := "verifier") (by decide)
    (turns S "prover" "attester" "verifier") (fun xs => allTimely S (xs.map (dec S.width))) ok
  have each := message_at σ "prover" input d all
  have len := length_said_turns σ "prover" input d (turns S "prover" "attester" "verifier")
  rw [all,List.length_map] at len
  have tlen : (turns S "prover" "attester" "verifier").length = 2 + 3 * S.probes := by
    simp [turns,List.length_flatten,Nat.mul_comm]; omega
  rw [tlen] at len
  -- the setup and its check
  obtain ⟨g0,l0,m0⟩ := each 0 (proverTurn S "prover") (by simp [turns])
  obtain rfl := List.length_eq_zero_iff.mp l0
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
  simp only [allTimely,Bool.and_eq_true,beq_iff_eq,List.all_eq_true,List.mem_range] at chk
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
  simp only [accepts,Bool.and_eq_true,beq_iff_eq,List.all_eq_true]
  refine ⟨⟨setup,plen⟩,fun q mem => ?_⟩
  obtain ⟨j,lt,rfl⟩ := List.getElem_of_mem mem
  exact (pall j lt).1

/-! What the check establishes, and what is fixed before the addresses. -/

/-- **What the check establishes.** ONE execution; no assumption. The memory decodes to a payload the
    declaration opens to; each reply came within the limit and is the memory's word at its address, or
    a collision of the digest is returned. -/
theorem accepts_sound {α : Type} [DecidableEq α] (S : Scheme α) (c salt : α) (M : List α) (ps : List (Probe α))
    (ok : accepts S c salt M ps = true) :
    M.length = S.blocks ∧ ps.length = S.probes ∧ (∃ W, payload S salt M = some W ∧ S.opens c W = true) ∧
    ∀ q ∈ ps, q.clock.1 ≤ q.clock.2 ∧ q.clock.2 ≤ q.clock.1 + S.limit ∧
      ∃ x, M[q.address]? = some x ∧ (x = q.reply ∨ (x ≠ q.reply ∧ S.digest x = S.digest q.reply)) := by
  simp only [accepts,setupOk,Bool.and_eq_true,beq_iff_eq,List.all_eq_true] at ok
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
  have eq := eq_map_some h
  apply List.ext_getElem?
  intro i
  have at_ := congrArg (·[i]?) eq
  simp only [List.getElem?_mapIdx,List.getElem?_map,Encoder.memory] at at_ ⊢
  cases m : M[i]? <;> cases w : W[i]? <;> simp [m,w] at at_ ⊢
  exact (E.encode_decode salt i _ _ at_).symm

/-- A chain's turns only add to the log. -/
theorem turns_append (σ : Strategy) (p : Party) (input : Nat → Provider I Id) (d : Message)
    (as : List (∀ n, Action I n)) : ∀ h : Log, ∃ t, as.foldl (turn σ p input d) h = h ++ t := by
  induction as with
  | nil => intro h; exact ⟨[],(List.append_nil h).symm⟩
  | cons a as ih =>
    intro h
    obtain ⟨t,eq⟩ := ih (turn σ p input d h a)
    exact ⟨_ :: t,by rw [List.foldl_cons,eq,turn_eq,List.append_assoc]; rfl⟩

/-- **The salt and the memory are fixed before every address and clock reading.** Over the executions
    of one prover as the attester's inputs vary; no assumption. -/
theorem setup_fixed {Ω : Type} (inputs : Ω → Nat → Provider Ask Id) (S : Scheme Nat) (σ : Strategy) (d : Message) :
    (fun (_ : Ω) => ()) ⟶[∞,0] fun ω =>
      (σ.answers "prover" (inputs ω) (graph S "prover" "attester" "verifier") (fun _ => some d)).reply 0 := by
  have first : ∀ input : Nat → Provider Ask Id,
      (delivered "prover" ((σ.play "prover" input (graph S "prover" "attester" "verifier") fun _ => some d).run []).2).take 1 =
        [[d]] := by
    intro input
    obtain ⟨t,eq⟩ := turns_append σ "prover" input d (admitTurn S "verifier" :: (List.replicate S.probes
      [addressTurn S "attester",proverTurn S "prover",testTurn S "attester"]).flatten ++
        [fun _ => .test "verifier" fun xs => allTimely S (xs.map (dec S.width))])
      (turn σ "prover" input d [] (proverTurn S "prover"))
    have one : delivered "prover" (turn σ "prover" input d [] (proverTurn S "prover")) = [[d]] := by
      simp [turn_eq,delivered,said,proverTurn]
    rw [graph,show ((σ.play "prover" input _ _).run []).2 = _ from
        (play_chain σ "prover" input d (turns S "prover" "attester" "verifier" ++ _)).1.trans eq,
      Strategy.delivered_append,one]
    rfl
  exact fun u w _ => Strategy.fixed σ "prover" inputs _ (fun _ _ => some d) 0 ((first _).trans (first _).symm)

end Constructions.PoUS
