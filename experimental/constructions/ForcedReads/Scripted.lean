import constructions.ForcedReads.Sound

/-! A prover that answers from the words of the messages so far, and its run on Core's graph: the
    log's messages are the script that follows from its answers and the verifier's coins. Words on the
    wire are 64 bits (`Protocol.word`). -/
set_option autoImplicit false
namespace Verity.ForcedReads
open Rounds Rounds.Execution

/-! The wire. -/

private theorem unword_bits (k : Nat) : ∀ x : Nat, unword ((List.range k).map x.testBit) = x % 2^k := by
  induction k with
  | zero => intro x; simp [unword,Nat.mod_one]
  | succ k ih =>
    intro x
    have shift : (List.range k).map (x.testBit ∘ Nat.succ) = (List.range k).map (x/2).testBit :=
      List.map_congr_left fun i _ => by simp [Nat.testBit_succ]
    have low : (x.testBit 0).toNat = x % 2 := by
      rw [Nat.testBit_zero]; rcases Nat.mod_two_eq_zero_or_one x with h | h <;> simp [h]
    rw [List.range_succ_eq_map,List.map_cons,List.map_map,shift]
    show 2 * unword ((List.range k).map (x/2).testBit) + (x.testBit 0).toNat = _
    rw [ih,low,Nat.pow_succ,Nat.mul_comm (2^k),Nat.mod_mul]
    omega

theorem unword_word {x : Nat} (lt : x < 2^64) : unword (word x) = x := by
  rw [word,unword_bits,Nat.mod_eq_of_lt lt]

private theorem decN_enc : ∀ (ws : List Nat) (f : Nat), (∀ x ∈ ws, x < 2^64) → ws.length ≤ f →
    decN f (enc ws) = ws
  | [], f, _, _ => by cases f <;> rfl
  | x :: ws, f+1, small, le => by
    have len : (word x).length = 64 := by simp [word]
    have e : enc (x :: ws) = word x ++ enc ws := rfl
    obtain ⟨b,bs,cons⟩ := List.exists_cons_of_ne_nil (l := word x ++ enc ws) fun h => by
      have := congrArg List.length h
      simp [len] at this
    have step : decN (f+1) (b :: bs) = unword ((b :: bs).take 64) :: decN f ((b :: bs).drop 64) := rfl
    rw [e,cons,step,← cons,List.take_left' len,List.drop_left' len,unword_word (small x (by simp)),
      decN_enc ws f (fun y m => small y (by simp [m])) (by simpa using le)]

/-- A message of 64-bit words is read back as sent. -/
theorem dec_enc (ws : List Nat) (small : ∀ x ∈ ws, x < 2^64) : dec (enc ws) = ws :=
  decN_enc ws _ small (by
    have : ∀ ws : List Nat, (enc ws).length = 64 * ws.length := fun ws => by
      induction ws with
      | nil => rfl
      | cons x ws ih => show (word x ++ enc ws).length = _; simp [word,ih]; omega
    rw [this]; omega)

/-! A prover that answers from the messages so far, and its run. -/

/-- The strategy that sends `answer` of the words of every message so far. -/
def scripted (answer : List (List Nat) → List Nat) : Strategy :=
  fun d => d.getLast?.bind fun xs => some (enc (answer (xs.tail.map dec)))

/-- The messages L follow the messages `pre` in the run: each prover's message is `answer` of those
    before it, each coin is the verifier's next, and every word fits the wire. -/
def Follows (answer : List (List Nat) → List Nat) (ω : Nat → Nat) :
    List (List Nat) → Nat → List Bool → List (List Nat) → Prop
  | _, _, [], [] => True
  | pre, k, true :: bs, m :: L => answer pre = m ∧ (∀ x ∈ m, x < 2^64) ∧ Follows answer ω (pre ++ [m]) k bs L
  | pre, k, false :: bs, m :: L => m = [ω k] ∧ ω k < 2^64 ∧ Follows answer ω (pre ++ [m]) (k+1) bs L
  | _, _, _, _ => False

theorem Follows.append {answer : List (List Nat) → List Nat} {ω : Nat → Nat} : ∀ {bs bs' : List Bool}
    {pre L L' : List (List Nat)} {k : Nat}, Follows answer ω pre k bs L →
    Follows answer ω (pre ++ L) (k + bs.count false) bs' L' → Follows answer ω pre k (bs ++ bs') (L ++ L')
  | [], _, _, [], _, _, _, b => by simpa using b
  | [], _, _, _ :: _, _, _, a, _ => a.elim
  | _ :: _, _, _, [], _, _, a, _ => by cases ‹Bool› <;> exact a.elim
  | true :: bs, _, pre, m :: L, _, k, a, b =>
    ⟨a.1,a.2.1,Follows.append a.2.2 (by simpa using b)⟩
  | false :: bs, _, pre, m :: L, _, k, a, b =>
    ⟨a.1,a.2.1,Follows.append a.2.2 (by simpa [Nat.add_assoc,Nat.add_comm 1] using b)⟩

theorem count_rounds (bs : List Bool) : ∀ j : Nat,
    ((List.range j).flatMap fun _ => bs).count false = j * bs.count false
  | 0 => by simp
  | j+1 => by simp [List.range_succ,List.flatMap_append,List.count_append,Nat.succ_mul,count_rounds bs j]

theorem Follows.small {answer : List (List Nat) → List Nat} {ω : Nat → Nat} : ∀ {bs : List Bool}
    {pre L : List (List Nat)} {k : Nat}, Follows answer ω pre k bs L → ∀ m ∈ L, ∀ x ∈ m, x < 2^64
  | [], _, [], _, _ => by simp
  | [], _, _ :: _, _, a => a.elim
  | _ :: _, _, [], _, a => by cases ‹Bool› <;> exact a.elim
  | true :: _, _, m :: L, _, a => fun m' mem => by
    rcases List.mem_cons.mp mem with rfl | mem
    · exact a.2.1
    · exact Follows.small a.2.2 m' mem
  | false :: _, _, m :: L, _, a => fun m' mem => by
    rcases List.mem_cons.mp mem with rfl | mem
    · rw [a.1]; simpa using a.2.1
    · exact Follows.small a.2.2 m' mem

/-- A loop: j rounds of the same senders, round i sending `f i`. -/
theorem Follows.loop {answer : List (List Nat) → List Nat} {ω : Nat → Nat} (bs : List Bool)
    (f : Nat → List (List Nat)) (pre : List (List Nat)) (k : Nat) : ∀ j : Nat,
    (∀ i, i < j → Follows answer ω (pre ++ (List.range i).flatMap f) (k + i * bs.count false) bs (f i)) →
    Follows answer ω pre k ((List.range j).flatMap fun _ => bs) ((List.range j).flatMap f)
  | 0, _ => trivial
  | j+1, each => by
    rw [List.range_succ,List.flatMap_append,List.flatMap_append]
    refine (Follows.loop bs f pre k j fun i lt => each i (by omega)).append ?_
    simpa [count_rounds] using each j (by omega)

private theorem mapM_some {A : Type} : ∀ l : List A, (l.map some).mapM id = some l
  | [] => rfl
  | a :: l => by simp [List.mapM_cons,mapM_some l]

/-- **The run of a scripted prover.** If L follows, the log's messages are L, as sent. One execution. -/
theorem follows_said (S : Scheme) (events : List Event) (answer : List (List Nat) → List Nat) (ω : Nat → Nat) :
    ∀ (bs : List Bool) (L pre : List (List Nat)) (h : Log), said h = pre.map (fun m => some (enc m)) →
      (∀ m ∈ pre, ∀ x ∈ m, x < 2^64) → Follows answer ω pre (nextTurn h "verifier") bs L →
      said ((moves S events bs).foldl (turn (scripted answer) "prover" (coins ω)) h) =
        (pre ++ L).map fun m => some (enc m)
  | [], [], pre, h, inv, _, _ => by simpa [moves] using inv
  | [], _ :: _, _, _, _, _, f => f.elim
  | _ :: _, [], _, _, _, _, f => by cases ‹Bool› <;> exact f.elim
  | true :: bs, m :: L, pre, h, inv, small, f => by
    have args : (some [] :: said h).mapM id = some ([] :: pre.map enc) := by
      rw [inv,show (some [] :: pre.map fun m => some (enc m)) = ([] :: pre.map enc).map some by simp]
      exact mapM_some _
    have back : (pre.map enc).map dec = pre := by
      rw [List.map_map]; conv => rhs; rw [← List.map_id pre]
      exact List.map_congr_left fun m mem => dec_enc m (small m mem)
    have rep : reply (scripted answer) "prover" (coins ω) h (proverTurn S events "prover") = some (enc m) := by
      simp [reply,StateT.run,record_fst,args,proverTurn,scripted,back,f.1]
    have next := follows_said S events answer ω bs L (pre ++ [m])
      (turn (scripted answer) "prover" (coins ω) h (proverTurn S events "prover"))
      (by rw [said_turn,rep,inv]; simp)
      (fun m' mem => by
        rcases List.mem_append.mp mem with mem | mem
        · exact small m' mem
        · rw [List.mem_singleton.mp mem]; exact f.2.1)
      (by
        have : nextTurn (turn (scripted answer) "prover" (coins ω) h (proverTurn S events "prover"))
            "verifier" = nextTurn h "verifier" := by
          simp [turn_eq,nextTurn,List.countP_append,args,proverTurn]
        rw [this]; exact f.2.2)
    simpa [moves] using next
  | false :: bs, m :: L, pre, h, inv, small, f => by
    have args : (some [] :: said h).mapM id = some ([] :: pre.map enc) := by
      rw [inv,show (some [] :: pre.map fun m => some (enc m)) = ([] :: pre.map enc).map some by simp]
      exact mapM_some _
    have rep : reply (scripted answer) "prover" (coins ω) h (coinTurn "verifier") = some (enc m) := by
      simp [reply,StateT.run,record_fst,args,coinTurn,Action.respond,PrivateInput.respond,coins,f.1,enc,word,Functor.map]
    have next := follows_said S events answer ω bs L (pre ++ [m])
      (turn (scripted answer) "prover" (coins ω) h (coinTurn "verifier"))
      (by rw [said_turn,rep,inv]; simp)
      (fun m' mem => by
        rcases List.mem_append.mp mem with mem | mem
        · exact small m' mem
        · rw [List.mem_singleton.mp mem,f.1]; simpa using f.2.1)
      (by
        have : nextTurn (turn (scripted answer) "prover" (coins ω) h (coinTurn "verifier"))
            "verifier" = nextTurn h "verifier" + 1 := by
          simp [turn_eq,nextTurn,List.countP_append,args,coinTurn]
        rw [this]; exact f.2.2)
    simpa [moves] using next

/-- **An accepted run of a scripted prover passes the check on its script.** One execution. -/
theorem scripted_accepted (S : Scheme) (events : List Event) (answer : List (List Nat) → List Nat)
    (ω : Nat → Nat) (L : List (List Nat)) (follows : Follows answer ω [] 0 (turns events) L)
    (ok : verdict S events (scripted answer) ω = some [true]) : accepts S events L = true := by
  obtain ⟨ms,said,pass⟩ := accepted S events (scripted answer) ω ok
  have run := follows_said S events answer ω (turns events) L [] [] rfl (by simp) follows
  rw [transcript,logAt,List.take_length,run,List.nil_append,
    show (L.map fun m => some (enc m)) = (L.map enc).map some by simp,mapM_some] at said
  have back : (L.map enc).map dec = L := by
    rw [List.map_map]; conv => rhs; rw [← List.map_id L]
    exact List.map_congr_left fun m mem => dec_enc m (follows.small m mem)
  rw [← Option.some.inj said,back] at pass
  exact pass

end Verity.ForcedReads
