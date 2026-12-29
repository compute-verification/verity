import constructions.PoUS.Honest
import constructions.Common.Break
import security.Definitions.Causality

/-! What acceptance establishes for any prover, on Core's execution. ONE execution throughout; no
    assumption: what a law of the digest or of the commitment would exclude is returned.

    First each message of a chain's run as its turn's; then the accepted run's messages, read into the
    values `accepts` accepts; then what `accepts` establishes. -/
set_option autoImplicit false
namespace Constructions.PoUS
open Common Verity Rounds Rounds.Execution Verity.Security

variable {I : Inputs}

/-! The run of the protocol. -/

theorem triple_at {α : Type 1} (l : List α) (three : l.length = 3) (i : Nat) (small : i < 3) : ∀ (k j : Nat), j < k →
    ((List.replicate k l).flatten)[3*j+i]? = l[i]?
  | 0, _, h => absurd h (Nat.not_lt_zero _)
  | _+1, 0, _ => by simp [List.replicate_succ,List.getElem?_append_left (three ▸ small)]
  | k+1, j+1, h => by
    rw [← triple_at l three i small k j (Nat.lt_of_succ_lt_succ h),List.replicate_succ,List.flatten_cons,
      List.getElem?_append_right (by omega),three]
    congr 1; omega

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
  have seen : ∀ k j, j < k → ((d :: ms.take k).map (dec S.width))[j+1]? = ms[j]?.map (dec S.width) := fun k j lt => by
    simp [List.getElem?_take_of_lt lt]
  -- the setup and its check
  obtain ⟨g0,s,l0,e0,m0⟩ := message_at all 0 (proverTurn S "prover") (by simp [turns])
  obtain ⟨_,b,-,-,m1⟩ := message_at all 1 (admitTurn S "verifier") (by simp [turns])
  obtain rfl := List.length_eq_zero_iff.mp l0
  have m0 : σ [[d]] = some s := m0
  rw [List.take_one,List.head?_eq_getElem?,e0] at m1
  have m1 : admit S [dec S.width d,dec S.width s] = some b := m1
  unfold admit at m1
  split at m1
  case h_2 => cases m1
  rename_i c salt M eq
  simp only [List.cons.injEq,and_true] at eq
  split at m1
  case isFalse => cases m1
  rename_i setup
  -- the verdict
  simp only [allTimely,Bool.and_eq_true,beq_iff_eq,List.all_eq_true,List.mem_range] at chk
  have probe : ∀ j, j < S.probes → ∃ q : Probe Nat, probeOk S (M.map S.digest) q.address q.reply q.clock = true ∧
      (∃ i bits, input i (.address "attester") = some bits ∧ ms[2+3*j]? = some bits ∧
        dec S.width bits = [q.address]) ∧
      (∃ i, input i (.clock "attester") = some q.clock) ∧
      ∃ seen r, σ (seen ++ [d :: ms.take (3+3*j)]) = some r ∧ dec S.width r = [q.reply] := by
    intro j lt
    have turn_at : ∀ i a, i < 3 → [addressTurn S "attester",proverTurn S "prover",testTurn S "attester"][i]? = some a →
        (turns S "prover" "attester" "verifier")[2+3*j+i]? = some a := fun i a small at_ => by
      rw [show 2+3*j+i = (3*j+i)+1+1 by omega,← at_,← triple_at _ rfl i small S.probes j lt]; rfl
    obtain ⟨_,bits,-,ea,ma⟩ := message_at all _ _ (turn_at 0 _ (by decide) rfl)
    obtain ⟨_,r,-,er,mr⟩ := message_at all _ _ (turn_at 1 _ (by decide) rfl)
    obtain ⟨_,t,-,et,mt⟩ := message_at all _ _ (turn_at 2 _ (by decide) rfl)
    rw [Nat.add_zero] at ea
    obtain ⟨a',ad,fresh⟩ := Option.bind_eq_some_iff.mp ma
    obtain ⟨y,cl,test⟩ := Option.bind_eq_some_iff.mp mt
    have fresh : (if List.length a' = S.width then some a' else none) = some bits := fresh
    split at fresh <;> cases fresh
    cases test
    have bit := chk.2 j lt
    rw [show 5+3*j = (2+3*j+2)+1 by omega,List.map_cons,List.getElem?_cons_succ,List.getElem?_map,et] at bit
    have tm := dec_bit _ _ (Option.some.inj bit)
    have size : ((d :: ms.take (2+3*j+2)).map (dec S.width)).length = 2+3*j+3 := by
      have := (List.getElem?_eq_some_iff.mp et).1
      simp; omega
    unfold timely at tm
    rw [size,show 2+3*j+3-2 = (2+3*j)+1 by omega,show 2+3*j+3-1 = (2+3*j+1)+1 by omega,seen _ 0 (by omega),
      seen _ _ (by omega),seen _ _ (by omega),e0,ea,er,Option.map_some,eq.2] at tm
    split at tm
    case h_2 => cases tm
    rename_i M' a r' e1 e2 e3
    cases e1
    exact ⟨⟨a,r',y⟩,tm,⟨_,bits,ad,ea,Option.some.inj e2⟩,⟨_,cl⟩,_,r,show 3+3*j = 2+3*j+1 by omega ▸ mr,Option.some.inj e3⟩
  obtain ⟨ps,plen,pall⟩ := exists_list _ S.probes probe
  refine ⟨c,salt,M,ps,ms,s,eq.1,m0,eq.2,?_,fun j lt => (pall j lt).2⟩
  simp only [accepts,Bool.and_eq_true,beq_iff_eq,List.all_eq_true]
  refine ⟨⟨setup,plen⟩,fun q mem => ?_⟩
  obtain ⟨j,lt,rfl⟩ := List.getElem_of_mem mem
  exact (pall j lt).1

/-! What the check establishes, and what is fixed before the addresses. -/

/-- **The finder of a probe's break**: the memory's word at the address and the reply, where they differ
    and have one digest. -/
def findProbeBreak {α : Type} [DecidableEq α] (S : Scheme α) (M : List α) (q : Probe α) : Option (HashCollision S.digest) :=
  HashCollision.find S.digest M[q.address]?.toList [q.reply]

/-- A word and a reply that differ and have one digest make the finder return a break. -/
theorem findProbeBreak_isSome {α : Type} [DecidableEq α] {S : Scheme α} {M : List α} {q : Probe α} {x : α}
    (at_ : M[q.address]? = some x) (ne : x ≠ q.reply) (eq : S.digest x = S.digest q.reply) :
    (findProbeBreak S M q).isSome = true :=
  HashCollision.find_isSome (by simp [at_]) List.mem_cons_self ne eq

/-- **What the check establishes.** ONE execution; no assumption. The memory decodes to a payload the
    declaration opens to; each reply came within the limit and is the memory's word at its address, or
    the finder `findProbeBreak` returns a collision of the digest at that probe. -/
theorem accepts_holds {α : Type} [DecidableEq α] (S : Scheme α) (c salt : α) (M : List α) (ps : List (Probe α))
    (ok : accepts S c salt M ps = true) :
    M.length = S.blocks ∧ ps.length = S.probes ∧ (∃ W, payload S salt M = some W ∧ S.opens c W = true) ∧
    ∀ q ∈ ps, q.clock.1 ≤ q.clock.2 ∧ q.clock.2 ≤ q.clock.1 + S.limit ∧
      (M[q.address]? = some q.reply ∨ (findProbeBreak S M q).isSome = true) := by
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
      exact ⟨a,b,Classical.byCases (fun e : x = q.reply => .inl (congrArg some e)) fun e => .inr (findProbeBreak_isSome mx e dg)⟩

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
