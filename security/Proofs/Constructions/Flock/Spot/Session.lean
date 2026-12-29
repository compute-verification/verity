module

public import Proofs.Constructions.Flock.Spot.Run
public import Proofs.Constructions.Flock.Spot.Stages

/-!
# An accepted run of SPOT over Flock, leaf by leaf

ONE execution of the graph Core compiles from `Constructions.Spot.spot` with Flock's session for every request, against
any prover `τ`, for any stages: `session_run` reads an accepted run as the head's challenges and replies (`tapeOf`,
`headReply`), then each copy's coins and its session prover's replies (`sessionOf`).
-/

@[expose] public section

set_option autoImplicit false

namespace FlockArgument.Spot

open Verity Rounds Rounds.Execution Verity.Flock.Argument
open Constructions.Spot (Stage)

/-! ## Lists of copies -/

section Copies

variable {α : Type}

theorem flatMap_const (n : Nat) (L : List α) :
    ((List.finRange n).flatMap fun _ => L) = (List.replicate n L).flatten := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.finRange_succ, List.flatMap_cons, List.flatMap_map, List.replicate_succ, List.flatten_cons]
    exact congrArg (L ++ ·) ih

theorem copies_length (L : List α) (j : Nat) : ((List.replicate j L).flatten).length = j * L.length := by simp

theorem copies_count (P : α → Bool) (L : List α) (j : Nat) :
    ((List.replicate j L).flatten).countP P = j * L.countP P := by simp [List.countP_flatten]

theorem copies_take (L : List α) : ∀ (n j i : Nat), j < n → i ≤ L.length →
    ((List.replicate n L).flatten).take (j * L.length + i) = (List.replicate j L).flatten ++ L.take i
  | 0, _, _, h, _ => absurd h (Nat.not_lt_zero _)
  | n + 1, 0, i, _, le => by
    rw [List.replicate_succ, List.flatten_cons, Nat.zero_mul, Nat.zero_add, List.take_append_of_le_length le]
    rfl
  | n + 1, j + 1, i, h, le => by
    rw [List.replicate_succ, List.flatten_cons, Nat.succ_mul,
      show j * L.length + L.length + i = L.length + (j * L.length + i) by omega, List.take_length_add_append,
      copies_take L n j i (by omega) le, List.replicate_succ, List.flatten_cons, List.append_assoc]

theorem copies_get (L : List α) (n j i : Nat) (hj : j < n) (hi : i < L.length) :
    ((List.replicate n L).flatten)[j * L.length + i]? = L[i]? := by
  have t := copies_take L n j (i + 1) hj hi
  have short : ((List.replicate n L).flatten)[j * L.length + i]? =
      (((List.replicate n L).flatten).take (j * L.length + (i + 1)))[j * L.length + i]? := by
    rw [List.getElem?_take_of_lt (by omega)]
  rw [short, t, List.getElem?_append_right (by rw [copies_length]; omega), copies_length, Nat.add_sub_cancel_left,
    List.getElem?_take_of_lt (by omega)]

theorem count_take_lt (P : α → Bool) {l : List α} {k : Nat} {a : α} (at_ : l[k]? = some a) (yes : P a = true) :
    (l.take k).countP P < l.countP P := by
  obtain ⟨lt, rfl⟩ := List.getElem?_eq_some_iff.mp at_
  conv_rhs =>
    rw [← List.take_append_drop k l, List.countP_append, List.drop_eq_getElem_cons lt, List.countP_cons, ite_eq_left yes]
  omega

theorem split_index {T n m : Nat} (lt : m < n * T) : ∃ j i, j < n ∧ i < T ∧ m = j * T + i :=
  ⟨m / T, m % T, Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm] at lt),
    Nat.mod_lt _ (Nat.pos_of_ne_zero (by rintro rfl; simp at lt)), (Nat.div_add_mod' m T).symm⟩

theorem before_index {T j i j' i' : Nat} (hi : i < T) (lt : j' * T + i' < j * T + i) :
    j' < j ∨ (j' = j ∧ i' < i) := by
  rcases Nat.lt_trichotomy j' j with less | same | more
  · exact .inl less
  · subst same; exact .inr ⟨rfl, by omega⟩
  · have := Nat.mul_le_mul_right T (show j + 1 ≤ j' from more)
    rw [Nat.succ_mul] at this
    omega

end Copies

/-! ## The turns of SPOT over Flock's session -/

variable {I : Inputs} {p v : Party} {X Wit : Type}

theorem stageKinds_some : ∀ ss : List (Stage I v X), (stageKinds ss).countP Option.isSome = ss.length
  | [] => rfl
  | ⟨_, none⟩ :: rest => by simp [stageKinds, stageKinds_some rest]
  | ⟨_, some _⟩ :: rest => by simp [stageKinds, stageKinds_some rest]

theorem kinds_stages (witness : I p X) : ∀ (ss : List (Stage I v X)) (i : Nat) (latest : Fin i),
    kinds (Constructions.Spot.stages witness ss i latest) = stageKinds ss
  | [], _, _ => rfl
  | ⟨c, none⟩ :: rest, i, latest => by
    show kinds (Dataflow.step (.challenge c) #v[latest] (Constructions.Spot.stages witness rest (i + 1) (Fin.last i))) = _
    unfold Dataflow.step
    rw [kinds_challenge, kinds_rewire, kinds_stages witness rest]
    rfl
  | ⟨c, some r⟩ :: rest, i, latest => by
    show kinds (Dataflow.step (.challenge c) #v[latest] <|
      Dataflow.step (.reply r.width witness fun x xs => r.message x (List.ofFn xs)) (Constructions.Spot.wires (i + 1)) <|
        Constructions.Spot.stages witness rest (i + 1 + 1) (Fin.last (i + 1))) = _
    unfold Dataflow.step
    rw [kinds_challenge, kinds_rewire, kinds_reply, kinds_rewire, kinds_stages witness rest]
    rfl

/-- **The turns of SPOT over Flock's session**: the stages' turns, then Flock's turns once for each of the `n`
copies of the argument. -/
theorem kinds_spot_stages (witness : Ask "prover" Wit) (ss : List (Stage Ask "verifier" Wit))
    (select : List Message → Option (List Message)) (widths : Nat → Nat) (turns : List Turn)
    (check : List Message → Bool) (n : Nat) :
    kinds (Constructions.Spot.spot witness ss select n fun _ => moves widths turns check) =
      stageKinds ss ++ (List.replicate n (kindsOf 0 turns)).flatten := by
  rw [← flatMap_const]
  simp only [Constructions.Spot.spot, checkStatements, Move.map, Move.enabled, Dataflow.scan, Dataflow.atom,
    kinds_comp, kinds_rewire, kinds_compute, kinds_cond, kinds_loop, kinds_ret,
    kinds_local, moves, List.append_nil, kinds_stages]
  rw [kinds_movesWired widths check turns 0]

/-- The deliveries before a turn that is delivered `xs` are as many as the replies among the turns before it. -/
theorem slots_count (xs : List Message) : ∀ (turns : List Turn) (start : Nat),
    ((turns.zipIdx start).filterMap (slot xs)).length =
      ((kindsOf start turns).take (xs.length - start)).countP Option.isNone
  | [], _ => by simp [kindsOf]
  | t :: turns, start => by
    rw [List.zipIdx_cons, List.filterMap_cons,
      show kindsOf start (t :: turns) = turnKind start t :: kindsOf (start + 1) turns from rfl]
    by_cases lt : start < xs.length
    · rw [show xs.length - start = (xs.length - (start + 1)) + 1 by omega, List.take_succ_cons, List.countP_cons,
        ← slots_count xs turns (start + 1)]
      cases t <;> simp [slot, turnKind, lt]
    · rw [show xs.length - start = 0 by omega, slots_short (xs := xs) (start + 1) turns (by omega)]
      cases t <;> simp [slot, lt]

theorem earlier_count (turns : List Turn) (xs : List Message) :
    (earlier turns xs).length = ((kindsOf 0 turns).take xs.length).countP Option.isNone :=
  slots_count xs turns 0

/-! ## The verifier's tape and the prover's parts -/

/-- The position a request names. -/
def asked : {q : Party} → {α : Type} → Ask q α → Nat
  | _, _, .reply i => i
  | _, _, .coins i => i

/-- A request of the verifier's is for coins. -/
theorem ask_is_coins (c : Ask "verifier" Message) : c = Ask.coins (asked c) := by
  have all : ∀ {q : Party} {α : Type} (c : Ask q α), q = "verifier" → HEq c (Ask.coins (asked c)) := by
    intro q α c
    cases c with
    | reply i => exact fun h => absurd h (by decide)
    | coins i => exact fun _ => HEq.rfl
  exact eq_of_heq (all c rfl)

/-- The verifier's inputs of ONE run of the composed graph, by turn: the head's challenge messages `heads` first, then,
in the copy a turn falls in when each copy has `c` coins turns, that copy's coin at the position asked. -/
def tapeOf (heads : List Message) (c : Nat) (coin : Nat → Nat → Option Message) (turn : Nat) : Provider Ask Id
  | _, _, .reply _ => none
  | _, _, .coins i => if turn < heads.length then heads[turn]? else coin ((turn - heads.length) / c) i

theorem tapeOf_head (heads : List Message) (c : Nat) (coin : Nat → Nat → Option Message) {turn : Nat}
    (lt : turn < heads.length) (a : Ask "verifier" Message) :
    (tapeOf heads c coin turn a : Option Message) = heads[turn]? := by
  rw [ask_is_coins a]
  simp [tapeOf, lt]

theorem tapeOf_leaf (heads : List Message) (c : Nat) (coin : Nat → Nat → Option Message) {turn : Nat}
    (ge : heads.length ≤ turn) (i : Nat) :
    (tapeOf heads c coin turn (Ask.coins i) : Option Message) = coin ((turn - heads.length) / c) i := by
  simp [tapeOf, Nat.not_lt.mpr ge]

/-- The coins turns of Flock's session, and its reply turns. -/
def coinTurns (turns : List Turn) : Nat := (kindsOf 0 turns).countP Option.isSome

def replyTurns (turns : List Turn) : Nat := (kindsOf 0 turns).countP Option.isNone

/-- The reply of the prover `τ` of the composed graph `g` at its head turn `k`, after the head's challenge messages
`heads`: its reply on a tape that holds them and nothing else. -/
def headReply (g : Protocol Ask 1) (d : Message) (τ : Strategy) (heads : List Message) (k : Nat) : Message :=
  ((τ.answers "prover" (tapeOf heads 1 fun _ _ => none) g fun _ => some d).reply k).getD []

/-- The messages of the turns `ks` in order: at the `j`-th challenge `chall j`, at the `j`-th reply `reply j`. -/
def headMessages (ks : List (Kind I v)) (chall reply : Nat → Message) : List Message :=
  ks.zipIdx.map fun c => match c.1 with
    | some _ => chall ((ks.take c.2).countP Option.isSome)
    | none => reply ((ks.take c.2).countP Option.isNone)

theorem head_messages (chall reply : Nat → Message) (ks : List (Kind I v)) (xs : List Message)
    (len : xs.length = ks.length)
    (coins : ∀ k slot, ks[k]? = some (some slot) → xs[k]? = some (chall ((ks.take k).countP Option.isSome)))
    (replies : ∀ k, ks[k]? = some none → xs[k]? = some (reply ((ks.take k).countP Option.isNone))) :
    xs = headMessages ks chall reply := by
  refine List.ext_getElem? fun k => ?_
  rw [headMessages, List.getElem?_map, List.getElem?_zipIdx]
  cases is_ : ks[k]? with
  | none => simpa [len] using is_
  | some kind =>
    cases kind with
    | none => simpa using replies k is_
    | some slot => simpa using coins k slot is_

/-- **The session prover of copy `j`** of `τ` after `heads`: on the deliveries `D`, `τ`'s reply at `base + (D.length -
1)` on a tape of `heads`, the earlier copies' coins and copy `j`'s shown messages; it reads no coin of `j` or later. -/
def sessionOf (g : Protocol Ask 1) (d : Message) (τ : Strategy) (heads : List Message) (c base : Nat)
    (coin : Nat → Nat → Option Message) (j : Nat) : Strategy := fun D =>
  (τ.answers "prover" (tapeOf heads c fun j' i => if j' < j then coin j' i else D.getLast?.bind (·[i]?)) g
    fun _ => some d).reply (base + (D.length - 1))

/-- The session prover of copy `j` reads the coins of the copies before `j` alone. -/
theorem sessionOf_congr (g : Protocol Ask 1) (d : Message) (τ : Strategy) (heads : List Message) (c base : Nat)
    {coin coin' : Nat → Nat → Option Message} (j : Nat) (same : ∀ j' i, j' < j → coin j' i = coin' j' i) :
    sessionOf g d τ heads c base coin j = sessionOf g d τ heads c base coin' j := by
  funext D
  unfold sessionOf
  have : (fun j' i => if j' < j then coin j' i else D.getLast?.bind (·[i]?)) =
      fun j' i => if j' < j then coin' j' i else D.getLast?.bind (·[i]?) := by
    funext j' i
    split
    · next lt => exact same j' i lt
    · rfl
  rw [this]

/-! ## An accepted run, leaf by leaf -/

/-- **ONE accepted run of SPOT over Flock's session, message by message.** If the run against any prover `τ` returns
one, its padded transcript is the head's challenges and `headReply`, then each copy's coins and `sessionOf` replies. -/
theorem session_run (witness : Ask "prover" Wit) (ss : List (Stage Ask "verifier" Wit))
    (select : List Message → Option (List Message)) (widths : Nat → Nat) (turns : List Turn)
    (check : List Message → Bool) (n : Nat) {g : Protocol Ask 1}
    (prepared : (normalize (Constructions.Spot.spot witness ss select n fun _ => moves widths turns check)).graph = .ok g)
    (τ : Strategy) (d : Message) (heads : List Message) (full : heads.length = ss.length)
    (coin : Nat → Nat → Option Message)
    (yes : ((play (τ.answers "prover" (tapeOf heads (coinTurns turns) coin) g fun _ => some d) g
      fun _ => some d).run []).1 () = some [true]) :
    ∃ xs : List Message,
      (normalize (Constructions.Spot.spot witness ss select n fun _ => moves widths turns check)).canonical (d :: xs) =
        true ∧
      (normalize (Constructions.Spot.spot witness ss select n fun _ => moves widths turns check)).decide (d :: xs) =
        true ∧
      xs.take (stageKinds ss).length =
        headMessages (stageKinds ss) (fun k => heads[k]?.getD []) (headReply g d τ heads) ∧
      ∀ j, j < n → let ms := (xs.drop ((stageKinds ss).length + j * turns.length)).take turns.length
        ms.length = turns.length ∧ ∀ (i : Nat) (t : Turn), turns[i]? = some t → match t with
          | .coins bits => ((coin j i).bind fun c => if c.length = bits then some c else none) = ms[i]?
          | .reply => sessionOf g d τ heads (coinTurns turns) ((stageKinds ss).countP Option.isNone + j * replyTurns turns)
              coin j (earlier turns (ms.take i) ++ [ms.take i]) = ms[i]? := by
  obtain ⟨xs, canonical, decided, len, coins, replies⟩ := read_run prepared τ d _ yes
  rw [kinds_spot_stages] at len coins replies
  have hT : (kindsOf 0 turns).length = turns.length := kindsOf_length 0 turns
  have total : xs.length = (stageKinds ss).length + n * turns.length := by
    rw [len, List.length_append, copies_length, hT]
  -- the turns of the head and of each copy
  have headAt : ∀ k, k < (stageKinds ss).length →
      (stageKinds ss ++ (List.replicate n (kindsOf 0 turns)).flatten)[k]? = (stageKinds ss)[k]? ∧
      (stageKinds ss ++ (List.replicate n (kindsOf 0 turns)).flatten).take k = (stageKinds ss).take k :=
    fun k lt => ⟨List.getElem?_append_left lt, List.take_append_of_le_length (Nat.le_of_lt lt)⟩
  have leafAt : ∀ j i, j < n → i < turns.length →
      (stageKinds ss ++ (List.replicate n (kindsOf 0 turns)).flatten)[(stageKinds ss).length +
        (j * turns.length + i)]? = turns[i]?.map (turnKind i) := by
    intro j i hj hi
    rw [List.getElem?_append_right (Nat.le_add_right _ _), Nat.add_sub_cancel_left, ← hT,
      copies_get _ n j i hj (by rw [hT]; exact hi), kindsOf_at, Nat.zero_add]
  have leafTake : ∀ j i, j < n → i ≤ turns.length →
      (stageKinds ss ++ (List.replicate n (kindsOf 0 turns)).flatten).take ((stageKinds ss).length +
        (j * turns.length + i)) =
        stageKinds ss ++ ((List.replicate j (kindsOf 0 turns)).flatten ++ (kindsOf 0 turns).take i) := by
    intro j i hj hi
    rw [List.take_length_add_append, ← hT, copies_take _ n j i hj (by rw [hT]; exact hi)]
  have someAt : ∀ j i, j < n → i ≤ turns.length →
      ((stageKinds ss ++ (List.replicate n (kindsOf 0 turns)).flatten).take ((stageKinds ss).length +
        (j * turns.length + i))).countP Option.isSome =
        heads.length + (j * coinTurns turns + ((kindsOf 0 turns).take i).countP Option.isSome) := by
    intro j i hj hi
    rw [leafTake j i hj hi, List.countP_append, List.countP_append, copies_count, stageKinds_some, full]
    rfl
  have noneAt : ∀ j i, j < n → i ≤ turns.length →
      ((stageKinds ss ++ (List.replicate n (kindsOf 0 turns)).flatten).take ((stageKinds ss).length +
        (j * turns.length + i))).countP Option.isNone =
        (stageKinds ss).countP Option.isNone +
          (j * replyTurns turns + ((kindsOf 0 turns).take i).countP Option.isNone) := by
    intro j i hj hi
    rw [leafTake j i hj hi, List.countP_append, List.countP_append, copies_count]
    rfl
  have headTurn : ∀ k (slot : Ask "verifier" Message × Nat), (stageKinds ss)[k]? = some (some slot) →
      ((stageKinds ss).take k).countP Option.isSome < heads.length := fun k slot is_ => by
    rw [full, ← stageKinds_some ss]
    exact count_take_lt Option.isSome is_ rfl
  have inLeaf : ∀ j i bits, j < n → turns[i]? = some (.coins bits) →
      (heads.length + (j * coinTurns turns + ((kindsOf 0 turns).take i).countP Option.isSome) - heads.length) /
        coinTurns turns = j := by
    intro j i bits hj is_
    have at_ : (kindsOf 0 turns)[i]? = some (some (Ask.coins i, bits)) := by
      rw [kindsOf_at, is_, Nat.zero_add]; rfl
    have lt := count_take_lt Option.isSome at_ rfl
    rw [Nat.add_sub_cancel_left]
    exact Nat.div_eq_of_lt_le (Nat.le_add_right _ _) (by rw [Nat.succ_mul]; exact Nat.add_lt_add_left lt _)
  refine ⟨xs, canonical, decided, ?_, ?_⟩
  · -- the head's messages
    have short : (xs.take (stageKinds ss).length).length = (stageKinds ss).length := by
      rw [List.length_take, total]; omega
    have := head_messages (fun k => heads[k]?.getD []) (headReply g d τ heads) (stageKinds ss)
      (xs.take (stageKinds ss).length) short
      (fun k slot is_ => by
        have lt : k < (stageKinds ss).length := (List.getElem?_eq_some_iff.mp is_).1
        obtain ⟨z, vz, cz, -⟩ := coins k slot (by rw [(headAt k lt).1]; exact is_)
        rw [(headAt k lt).2, tapeOf_head _ _ _ (headTurn k slot is_)] at cz
        rw [List.getElem?_take_of_lt lt, vz, cz]
        rfl)
      (fun k is_ => by
        have lt : k < (stageKinds ss).length := (List.getElem?_eq_some_iff.mp is_).1
        have r := replies k (by rw [(headAt k lt).1]; exact is_) (tapeOf heads 1 fun _ _ => none)
          (fun k' slot klt is_k => by
            have lt' : k' < (stageKinds ss).length := by omega
            rw [(headAt k' lt').1] at is_k
            rw [(headAt k' lt').2, tapeOf_head _ _ _ (headTurn k' slot is_k),
              tapeOf_head _ _ _ (headTurn k' slot is_k)])
        rw [(headAt k lt).2] at r
        obtain ⟨z, vz⟩ : ∃ z, xs[k]? = some z := ⟨xs[k]'(by rw [total]; omega), List.getElem?_eq_getElem _⟩
        rw [List.getElem?_take_of_lt lt, vz]
        unfold headReply
        rw [r, vz]
        rfl)
    exact this
  · intro j hj ms
    have room : (stageKinds ss).length + j * turns.length + turns.length ≤ xs.length := by
      have := Nat.mul_le_mul_right turns.length (show j + 1 ≤ n from hj)
      rw [Nat.succ_mul] at this
      rw [total]; omega
    have mlen : ms.length = turns.length := by rw [List.length_take, List.length_drop]; omega
    have mat : ∀ i, i < turns.length → ms[i]? = xs[(stageKinds ss).length + (j * turns.length + i)]? := fun i lt => by
      rw [List.getElem?_take_of_lt lt, List.getElem?_drop, Nat.add_assoc]
    refine ⟨mlen, fun i t is_ => ?_⟩
    have hi : i < turns.length := (List.getElem?_eq_some_iff.mp is_).1
    cases t with
    | coins bits =>
      obtain ⟨z, vz, cz, zlen⟩ := coins _ (Ask.coins i, bits) (by rw [leafAt j i hj hi, is_]; rfl)
      rw [someAt j i hj (Nat.le_of_lt hi), tapeOf_leaf _ _ _ (Nat.le_add_right _ _),
        inLeaf j i bits hj is_] at cz
      show ((coin j i).bind fun c => if c.length = bits then some c else none) = _
      rw [mat i hi, vz, cz]
      simp [zlen]
    | reply =>
      have short : (ms.take i).length = i := by rw [List.length_take, mlen]; omega
      have r := replies _ (by rw [leafAt j i hj hi, is_]; rfl)
        (tapeOf heads (coinTurns turns) fun j' i' => if j' < j then coin j' i' else (some (ms.take i)).bind (·[i']?))
        (fun k' slot klt is_k => by
          rcases Nat.lt_or_ge k' (stageKinds ss).length with lt' | ge'
          · rw [(headAt k' lt').1] at is_k
            rw [(headAt k' lt').2, tapeOf_head _ _ _ (headTurn k' slot is_k),
              tapeOf_head _ _ _ (headTurn k' slot is_k)]
          · have inside : k' - (stageKinds ss).length < n * turns.length := by
              have := (List.getElem?_eq_some_iff.mp is_k).1
              rw [List.length_append, copies_length, hT] at this
              omega
            obtain ⟨j', i', hj', hi', eq⟩ := split_index inside
            obtain rfl : k' = (stageKinds ss).length + (j' * turns.length + i') := by omega
            rw [leafAt j' i' hj' hi'] at is_k
            obtain ⟨t', ht', hk⟩ := Option.map_eq_some_iff.mp is_k
            cases t' with
            | reply => simp [turnKind] at hk
            | coins bits' =>
              simp only [turnKind, Option.some.injEq] at hk
              subst hk
              obtain ⟨z', vz', cz', -⟩ := coins _ (Ask.coins i', bits') (by rw [leafAt j' i' hj' hi', ht']; rfl)
              rw [someAt j' i' hj' (Nat.le_of_lt hi'), tapeOf_leaf _ _ _ (Nat.le_add_right _ _),
                tapeOf_leaf _ _ _ (Nat.le_add_right _ _), inLeaf j' i' bits' hj' ht']
              rw [someAt j' i' hj' (Nat.le_of_lt hi'), tapeOf_leaf _ _ _ (Nat.le_add_right _ _),
                inLeaf j' i' bits' hj' ht'] at cz'
              rcases before_index hi (show j' * turns.length + i' < j * turns.length + i by omega) with
                less | ⟨rfl, less⟩
              · rw [ite_eq_left less]
              · rw [ite_eq_right (Nat.lt_irrefl _), cz']
                show (((xs.drop ((stageKinds ss).length + j' * turns.length)).take turns.length).take i)[i']? = _
                rw [List.getElem?_take_of_lt less, mat i' hi', vz'])
      rw [noneAt j i hj (Nat.le_of_lt hi)] at r
      show sessionOf g d τ heads (coinTurns turns) ((stageKinds ss).countP Option.isNone + j * replyTurns turns)
        coin j _ = _
      rw [mat i hi, ← r]
      unfold sessionOf
      rw [List.getLast?_concat, List.length_append, earlier_count, short, Nat.add_assoc]
      rfl

end FlockArgument.Spot
