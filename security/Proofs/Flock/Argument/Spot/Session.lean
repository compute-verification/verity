import Proofs.Flock.Argument.Spot.Run
import Proofs.Flock.Argument.Spot.Stages

/-!
# An accepted run of SPOT over Flock, leaf by leaf

Statements about ONE execution of the graph Core compiles from `Spot.spot` with Flock's session for every request,
against any prover `τ` of that graph, for any sequence of stages.

* `tapeOf`: the verifier's coins of one run, by its turn: the head's challenge messages, then each copy's coins.
* `headReply`: the prover's reply at a head turn, on a tape that holds the head's challenges and nothing else.
* `sessionOf`: the session prover of copy `j`, `τ` replayed on a tape that holds the head's challenges, the coins of
  the copies before `j`, and what copy `j`'s session has shown.
* `session_run`: an accepted run's padded transcript starts with the head's challenges and `τ`'s head replies, and
  each copy's messages are its coins at each coins turn and its session prover's reply at each reply turn.
-/

set_option autoImplicit false

namespace FlockArgument.Spot

open Verity Rounds Rounds.Execution Verity.Flock.Argument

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

theorem copies_length (L : List α) : ∀ j, ((List.replicate j L).flatten).length = j * L.length
  | 0 => by simp
  | j + 1 => by
    rw [List.replicate_succ, List.flatten_cons, List.length_append, copies_length L j, Nat.succ_mul]; omega

theorem copies_count (P : α → Bool) (L : List α) : ∀ j, ((List.replicate j L).flatten).countP P = j * L.countP P
  | 0 => by simp
  | j + 1 => by
    rw [List.replicate_succ, List.flatten_cons, List.countP_append, copies_count P L j, Nat.succ_mul]; omega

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

theorem count_take_lt (P : α → Bool) : ∀ {l : List α} {k : Nat} {a : α}, l[k]? = some a → P a = true →
    (l.take k).countP P < l.countP P
  | [], _, _, at_, _ => by simp at at_
  | b :: l, 0, a, at_, yes => by
    obtain rfl : b = a := by simpa using at_
    rw [List.take_zero, List.countP_nil, List.countP_cons, if_pos yes]; omega
  | b :: l, k + 1, a, at_, yes => by
    have := count_take_lt P (l := l) (k := k) (by simpa using at_) yes
    rw [List.take_succ_cons, List.countP_cons, List.countP_cons]; omega

theorem split_index {T n m : Nat} (lt : m < n * T) : ∃ j i, j < n ∧ i < T ∧ m = j * T + i := by
  have pos : 0 < T := by
    rcases Nat.eq_zero_or_pos T with z | pos
    · subst z; simp at lt
    · exact pos
  exact ⟨m / T, m % T, Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm] at lt), Nat.mod_lt _ pos, by
    rw [Nat.mul_comm]; exact (Nat.div_add_mod m T).symm⟩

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

theorem stageKinds_some : ∀ ss : List (Constructions.Spot.Stage I v X), (stageKinds ss).countP Option.isSome = ss.length
  | [] => rfl
  | ⟨_, none⟩ :: rest => by simp [stageKinds, stageKinds_some rest]
  | ⟨_, some _⟩ :: rest => by simp [stageKinds, stageKinds_some rest]

theorem kinds_stages (witness : I p X) : ∀ (ss : List (Constructions.Spot.Stage I v X)) (i : Nat) (latest : Fin i),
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
theorem kinds_spot_stages (witness : Ask "prover" Wit) (ss : List (Constructions.Spot.Stage Ask "verifier" Wit))
    (select : List Message → Option (List Message)) (widths : Nat → Nat) (turns : List Turn)
    (check : List Message → Bool) (n : Nat) :
    kinds (Constructions.Spot.spot witness ss select n fun _ => moves widths turns check) =
      stageKinds ss ++ (List.replicate n (kindsOf 0 turns)).flatten := by
  rw [← flatMap_const]
  simp only [Constructions.Spot.spot, Constructions.Spot.check, Move.map, Move.enabled, Dataflow.scanIndexed,
    kinds_plug, kinds_rewire, kinds_compute, kinds_reply, kinds_challenge, kinds_cond, kinds_loop, kinds_ret,
    kinds_letMany, moves, List.append_nil, List.nil_append, kinds_stages]
  rw [kinds_movesWired widths check turns 0]

/-- The turn of the compiled graph a turn of Flock's session at position `pos` is. -/
def turnKind (pos : Nat) : Turn → Kind Ask "verifier"
  | .reply => none
  | .coins bits => some (Ask.coins pos, bits)

theorem kindsOf_at : ∀ (turns : List Turn) (i j : Nat), (kindsOf i turns)[j]? = turns[j]?.map (turnKind (i + j))
  | [], _, _ => by simp [kindsOf]
  | .reply :: turns, i, 0 => by simp [kindsOf, turnKind]
  | .coins bits :: turns, i, 0 => by simp [kindsOf, turnKind]
  | .reply :: turns, i, j + 1 => by
    simp only [kindsOf, List.getElem?_cons_succ, kindsOf_at turns (i + 1) j]
    rw [show i + 1 + j = i + (j + 1) by omega]
  | .coins bits :: turns, i, j + 1 => by
    simp only [kindsOf, List.getElem?_cons_succ, kindsOf_at turns (i + 1) j]
    rw [show i + 1 + j = i + (j + 1) by omega]

/-- The deliveries before a turn that is delivered `xs` are as many as the replies among the turns before it. -/
theorem slots_count (xs : List Message) : ∀ (turns : List Turn) (start : Nat),
    ((turns.zipIdx start).filterMap (slot xs)).length =
      ((kindsOf start turns).take (xs.length - start)).countP Option.isNone
  | [], _ => by simp [kindsOf]
  | .coins bits :: turns, start => by
    rw [List.zipIdx_cons, List.filterMap_cons]
    simp only [slot, kindsOf]
    rw [slots_count xs turns (start + 1)]
    by_cases lt : start < xs.length
    · rw [show xs.length - start = (xs.length - (start + 1)) + 1 by omega, List.take_succ_cons]
      simp
    · rw [show xs.length - start = 0 by omega, show xs.length - (start + 1) = 0 by omega]
      simp
  | .reply :: turns, start => by
    rw [List.zipIdx_cons, List.filterMap_cons]
    simp only [slot, kindsOf]
    by_cases lt : start < xs.length
    · rw [ite_eq_left_of_eq_true _ _ (eq_true lt), List.length_cons, slots_count xs turns (start + 1),
        show xs.length - start = (xs.length - (start + 1)) + 1 by omega, List.take_succ_cons]
      simp
    · rw [ite_eq_right_of_eq_false _ _ (eq_false lt), slots_short (start + 1) turns (by omega),
        show xs.length - start = 0 by omega]
      simp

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

/-- The verifier's inputs of ONE run of the composed graph, by its turn: the head's challenge messages `heads` at
its first turns, and at a later turn, in the copy that turn falls in when each copy has `c` coins turns, the coin
that copy holds for the position asked. -/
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
def headReply (g : Graph Ask 1) (d : Message) (τ : Strategy) (heads : List Message) (k : Nat) : Message :=
  ((τ.answers "prover" (tapeOf heads 1 fun _ _ => none) g fun _ => some d).reply k).getD []

/-- The messages of turns `ks` in order: challenge `ci`, `ci + 1`, … at the challenges and reply `ri`, `ri + 1`, …
at the replies. -/
def headMessages : List (Kind I v) → (Nat → Message) → (Nat → Message) → Nat → Nat → List Message
  | [], _, _, _, _ => []
  | some _ :: ks, chall, reply, ci, ri => chall ci :: headMessages ks chall reply (ci + 1) ri
  | none :: ks, chall, reply, ci, ri => reply ri :: headMessages ks chall reply ci (ri + 1)

theorem head_messages (chall reply : Nat → Message) : ∀ (ks : List (Kind I v)) (xs : List Message) (ci ri : Nat),
    xs.length = ks.length →
    (∀ k slot, ks[k]? = some (some slot) → xs[k]? = some (chall (ci + (ks.take k).countP Option.isSome))) →
    (∀ k, ks[k]? = some none → xs[k]? = some (reply (ri + (ks.take k).countP Option.isNone))) →
    xs = headMessages ks chall reply ci ri
  | [], xs, _, _, len, _, _ => List.eq_nil_of_length_eq_zero len
  | _ :: _, [], _, _, len, _, _ => absurd len (by simp)
  | some s :: ks, m :: xs, ci, ri, len, hc, hr => by
    have h0 := hc 0 s rfl
    rw [List.take_zero, List.countP_nil, Nat.add_zero] at h0
    have hm : m = chall ci := by simpa using h0
    have ec : ∀ a : Nat, ci + (a + if (some s : Kind I v).isSome = true then 1 else 0) = ci + 1 + a := fun a => by
      simp <;> omega
    have er : ∀ a : Nat, ri + (a + if (some s : Kind I v).isNone = true then 1 else 0) = ri + a := fun a => by
      rw [if_neg (by simp)]; rfl
    rw [headMessages, hm, ← head_messages chall reply ks xs (ci + 1) ri (by simpa using len)
      (fun k slot is_ => by
        have := hc (k + 1) slot (by simpa using is_)
        rw [List.take_succ_cons, List.countP_cons, ec] at this
        simpa using this)
      (fun k is_ => by
        have := hr (k + 1) (by simpa using is_)
        rw [List.take_succ_cons, List.countP_cons, er] at this
        simpa using this)]
  | none :: ks, m :: xs, ci, ri, len, hc, hr => by
    have h0 := hr 0 rfl
    rw [List.take_zero, List.countP_nil, Nat.add_zero] at h0
    have hm : m = reply ri := by simpa using h0
    have ec : ∀ a : Nat, ci + (a + if (none : Kind I v).isSome = true then 1 else 0) = ci + a := fun a => by
      rw [if_neg (by simp)]; rfl
    have er : ∀ a : Nat, ri + (a + if (none : Kind I v).isNone = true then 1 else 0) = ri + 1 + a := fun a => by
      simp <;> omega
    rw [headMessages, hm, ← head_messages chall reply ks xs ci (ri + 1) (by simpa using len)
      (fun k slot is_ => by
        have := hc (k + 1) slot (by simpa using is_)
        rw [List.take_succ_cons, List.countP_cons, ec] at this
        simpa using this)
      (fun k is_ => by
        have := hr (k + 1) (by simpa using is_)
        rw [List.take_succ_cons, List.countP_cons, er] at this
        simpa using this)]

/-- **The session prover of copy `j`** of the prover `τ` of the composed graph `g`, after the head's challenge
messages `heads`: on the deliveries `D` of Flock's session, `τ`'s reply at its turn `base + (D.length - 1)` of the
composed graph, on a tape that holds `heads`, the coins `coin` of the copies before `j`, and at copy `j` the
session's messages the last delivery shows. It reads no coin of copy `j` or of a later copy. -/
def sessionOf (g : Graph Ask 1) (d : Message) (τ : Strategy) (heads : List Message) (c base : Nat)
    (coin : Nat → Nat → Option Message) (j : Nat) : Strategy := fun D =>
  (τ.answers "prover" (tapeOf heads c fun j' i => if j' < j then coin j' i else D.getLast?.bind (·[i]?)) g
    fun _ => some d).reply (base + (D.length - 1))

/-- The session prover of copy `j` reads the coins of the copies before `j` alone. -/
theorem sessionOf_congr (g : Graph Ask 1) (d : Message) (τ : Strategy) (heads : List Message) (c base : Nat)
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

/-- **ONE accepted run of SPOT over Flock's session, for any stages, read message by message.** `τ` is any prover of
the graph Core compiles from `Spot.spot` with `moves` for each of `n` requests. If Core's run of that graph against
`τ`, on the tape of the head's challenge messages `heads` and each copy's coins `coin`, returns the verdict one, its
padded transcript `xs` is canonical and decided; its first messages are the head's challenges and `τ`'s head replies
(`headReply`); and the messages of every copy `j`, one for each of Flock's turns, are copy `j`'s coins at each coins
turn and its session prover's reply (`sessionOf`) at each reply turn. -/
theorem session_run (witness : Ask "prover" Wit) (ss : List (Constructions.Spot.Stage Ask "verifier" Wit))
    (select : List Message → Option (List Message)) (widths : Nat → Nat) (turns : List Turn)
    (check : List Message → Bool) (n : Nat) {g : Graph Ask 1}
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
        headMessages (stageKinds ss) (fun k => heads[k]?.getD []) (headReply g d τ heads) 0 0 ∧
      ∀ j, j < n →
        ((xs.drop ((stageKinds ss).length + j * turns.length)).take turns.length).length = turns.length ∧
        ∀ (i : Nat) (t : Turn), turns[i]? = some t → match t with
          | .coins bits => ((coin j i).bind fun c => if c.length = bits then some c else none) =
              ((xs.drop ((stageKinds ss).length + j * turns.length)).take turns.length)[i]?
          | .reply => sessionOf g d τ heads (coinTurns turns)
                ((stageKinds ss).countP Option.isNone + j * replyTurns turns) coin j
                (earlier turns (((xs.drop ((stageKinds ss).length + j * turns.length)).take turns.length).take i) ++
                  [((xs.drop ((stageKinds ss).length + j * turns.length)).take turns.length).take i]) =
              ((xs.drop ((stageKinds ss).length + j * turns.length)).take turns.length)[i]? := by
  obtain ⟨xs, -, canonical, decided, len, coins, replies⟩ := read_run prepared τ d _ yes
  rw [kinds_spot_stages] at len coins replies
  have hT : (kindsOf 0 turns).length = turns.length := kindsOf_length' turns 0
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
      (xs.take (stageKinds ss).length) 0 0 short
      (fun k slot is_ => by
        have lt : k < (stageKinds ss).length := (List.getElem?_eq_some_iff.mp is_).1
        obtain ⟨z, vz, cz, -⟩ := coins k slot (by rw [(headAt k lt).1]; exact is_)
        rw [(headAt k lt).2, tapeOf_head _ _ _ (headTurn k slot is_)] at cz
        rw [List.getElem?_take_of_lt lt, vz, Nat.zero_add, cz]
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
        rw [List.getElem?_take_of_lt lt, vz, Nat.zero_add]
        unfold headReply
        rw [r, vz]
        rfl)
    exact this
  · intro j hj
    have room : (stageKinds ss).length + j * turns.length + turns.length ≤ xs.length := by
      have := Nat.mul_le_mul_right turns.length (show j + 1 ≤ n from hj)
      rw [Nat.succ_mul] at this
      rw [total]; omega
    have mlen : ((xs.drop ((stageKinds ss).length + j * turns.length)).take turns.length).length =
        turns.length := by
      rw [List.length_take, List.length_drop]; omega
    have mat : ∀ i, i < turns.length →
        ((xs.drop ((stageKinds ss).length + j * turns.length)).take turns.length)[i]? =
          xs[(stageKinds ss).length + (j * turns.length + i)]? := by
      intro i lt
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
      have short : (((xs.drop ((stageKinds ss).length + j * turns.length)).take turns.length).take i).length =
          i := by
        rw [List.length_take, mlen]; omega
      have r := replies _ (by rw [leafAt j i hj hi, is_]; rfl)
        (tapeOf heads (coinTurns turns) fun j' i' => if j' < j then coin j' i' else
          (some (((xs.drop ((stageKinds ss).length + j * turns.length)).take turns.length).take i)).bind
            (·[i']?))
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
              · rw [if_pos less]
              · rw [if_neg (Nat.lt_irrefl _), cz']
                show (((xs.drop ((stageKinds ss).length + j' * turns.length)).take turns.length).take i)[i']? = _
                rw [List.getElem?_take_of_lt less, mat i' hi', vz'])
      rw [noneAt j i hj (Nat.le_of_lt hi)] at r
      show sessionOf g d τ heads (coinTurns turns) ((stageKinds ss).countP Option.isNone + j * replyTurns turns)
        coin j _ = _
      rw [mat i hi, ← r]
      unfold sessionOf
      rw [show (earlier turns (((xs.drop ((stageKinds ss).length + j * turns.length)).take turns.length).take i) ++
          [((xs.drop ((stageKinds ss).length + j * turns.length)).take turns.length).take i]).getLast? =
          some (((xs.drop ((stageKinds ss).length + j * turns.length)).take turns.length).take i) by simp,
        show (earlier turns (((xs.drop ((stageKinds ss).length + j * turns.length)).take turns.length).take i) ++
          [((xs.drop ((stageKinds ss).length + j * turns.length)).take turns.length).take i]).length - 1 =
          ((kindsOf 0 turns).take i).countP Option.isNone by
            rw [List.length_append, earlier_count, short]; rfl,
        Nat.add_assoc]

end FlockArgument.Spot
