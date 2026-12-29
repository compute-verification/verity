import Poub.P2RunSpec
import Proofs.Constructions.PoUB.RefinesDecoded
import Proofs.Constructions.PoUB.ReceiptProver

/-!
# PoUB: the deployed interaction, against any prover

`P2RunSpec` is the deployed run: the memory attester drives the session place by place (`P2RunSpec.layout`), sends the
prover a line at each pass and at each sample, takes its line back, and steps its session (`P2RunSpec.advance`) on each
logged request. `drive` is that interaction with the attester's coins given and an arbitrary `LineProver`.

Who learns what before what, in the deployed order (window `t`, six windows of four passes):

* window `t + 1`'s challenge leaves with its first pass, after window `t`'s last root;
* window `t`'s closing coins reach the prover as the sample they draw, after window `t + 1`'s FIRST root and before its
  second; its openings follow at once.

The library's graph sends window `t`'s closing coin before window `t + 1`'s first root, whole, and takes a window's roots
in one message. So a deployed prover knows less at each of its messages than the library's at the matching one, and no
message of it comes after a coin the library's prover has not seen (`roots_blind`, `openings_blind`).
-/

set_option autoImplicit false

namespace Verity.Constructions.PoUB.Library

open _root_.Poub _root_.Poub.P2 _root_.Poub.Session Properties.Poub
open _root_.Constructions
open Flock (V hexOf)
open Lean (Json toJson)

/-- The attester's coins: each window's 64-byte challenge and the bytes its close releases. The deployed device expands
them from one secret (`P2RunSpec.challenge`, `P2RunSpec.sample`). -/
structure Coins where
  challenge : ℕ → ByteArray
  close : ℕ → ByteArray

/-- **Any deployed prover**: its next line, from every line the attester has sent it. `clock` is the attester's clock at
the next event it logs: when a message arrives is the prover's to choose, so it is any function of the same lines. Not
Core's `Strategy`, which has no clock; `induce` makes it one. -/
structure LineProver where
  reply : List ByteArray → ByteArray
  clock : List ByteArray → ℕ

/-- The interaction at one point: the lines sent to the prover, the requests logged, the attester's session. -/
structure At where
  sent : List ByteArray
  log : List P2Protocol.Op
  state : State

/-- The line that asks for pass `i` of window `t` (`P2RunSpec.run`). -/
def runLine (held : P2Session.Held) (κ : Coins) (t i : ℕ) (s : State) : ByteArray :=
  P2RunSpec.line "run" (Json.mkObj [("challenge", Json.mkObj
      [("after", .str (hexOf (if t == 0 then P2RunSpec.windowRoot held.reg.digest
          else (s.windows[t - 1]?.bind (·.roots.back?)).getD .empty))),
        ("coin", .str (hexOf (κ.challenge t))), ("epoch", toJson (0 : ℕ)), ("index", toJson t),
        ("label", "poub/challenge")]),
    ("i", toJson i), ("previous", .str (hexOf (if t == 0 && i == 0 then held.reg.digest else P2RunSpec.lastRoot s))),
    ("t", toJson t)])

/-- The line that asks for window `t`'s openings: its sample (`P2RunSpec.opening`). -/
def openLine (t : ℕ) (s : State) : ByteArray :=
  P2RunSpec.line "open" (Json.mkObj [("draws", .arr ((s.windows[t]!.drawn.getD #[]).map fun (i, p) =>
    .arr #[toJson i, toJson p])), ("t", toJson t)])

/-- A request logged and stepped (`P2RunSpec.advance`); once the session has rejected one, none is. -/
def At.take (held : P2Session.Held) (x : At) (op : P2Protocol.Op) : V At :=
  if x.state.failed.isSome then .ok x
  else match P2RunSpec.advance held x.state op with
    | .ok s => .ok { x with log := x.log ++ [op], state := s }
    | .error w => .error w

/-- A line sent to the prover; an empty one once the session has rejected a request. -/
def At.tell (x : At) (line : State → ByteArray) : At :=
  { x with sent := x.sent ++ [if x.state.failed.isSome then .empty else line x.state] }

/-- What a place of the order does (`P2RunSpec.message`, `P2RunSpec.entries`). -/
def place (held : P2Session.Held) (P : LineProver) (κ : Coins) (x : At) : P2RunSpec.Kind → V At
  | .run 0 0 => match x.take held (.event (.start (P.clock x.sent)) (some (κ.challenge 0))) with
    | .ok y => .ok (y.tell (runLine held κ 0 0))
    | .error w => .error w
  | .run t i => .ok (x.tell (runLine held κ t i))
  | .root t i => x.take held (.root t i (P.clock x.sent) (P.reply x.sent))
  | .boundary t => x.take held (.event (.boundary (P.clock x.sent))
      (if t + 1 < P2Session.SESSION.windows then some (κ.challenge (t + 1)) else none))
  | .opening t => match x.take held (.event (.close t (P.clock x.sent)) (some (κ.close t))) with
    | .ok y => .ok (y.tell (openLine t))
    | .error w => .error w
  | .openings t => x.take held (.openings t (P.reply x.sent))
  | _ => .ok x

/-- The places of the deployed order that involve the prover or the log. -/
def windowOrder (t : ℕ) : List P2RunSpec.Kind :=
  [.run t 0, .root t 0] ++ (if t = 0 then [] else [.opening (t - 1), .openings (t - 1)]) ++
    [.run t 1, .root t 1, .run t 2, .root t 2, .run t 3, .root t 3, .boundary t]

def order : List P2RunSpec.Kind := (List.range 6).flatMap windowOrder ++ [.opening 5, .openings 5]

deriving instance DecidableEq for P2RunSpec.Kind

/-- **`order` is the deployed one**: `P2RunSpec`'s layout at the pinned session, between the attester's commitment and
its record, which the prover's messages here don't touch. -/
theorem layout_eq : (P2RunSpec.layout P2Session.SESSION).toList =
    [.id, .coins, .hold, .commit] ++ order ++ [.record, .signature, .evidence, .opened] := by
  decide +kernel

/-- The attester's session before its first event. -/
def At.init (held : P2Session.Held) (notBefore : ℕ) : At :=
  ⟨[], [], P2Session.init held P2Session.SESSION.params
    (Array.replicate (2 * P2Session.SESSION.params.windows) ByteArray.empty) notBefore⟩

/-- **The deployed interaction** over the places `ks`, from its start. -/
def drive (held : P2Session.Held) (notBefore : ℕ) (P : LineProver) (κ : Coins) (ks : List P2RunSpec.Kind) : V At :=
  ks.foldlM (place held P κ) (At.init held notBefore)

/-! ## What a place reads of the coins -/

/-- The coins a place reads: challenges below `a`, closes below `b`. -/
def reads (a b : ℕ) : P2RunSpec.Kind → Bool
  | .run t _ => t < a
  | .boundary t => 6 ≤ t + 1 || t + 1 < a
  | .opening t => t < b
  | _ => true

/-- Two coin strings that agree on the challenges below `a` and the closes below `b`. -/
def Coins.Agree (a b : ℕ) (κ κ' : Coins) : Prop :=
  (∀ t < a, κ.challenge t = κ'.challenge t) ∧ ∀ t < b, κ.close t = κ'.close t

theorem place_blind {held : P2Session.Held} {P : LineProver} {κ κ' : Coins} {a b : ℕ} (h : κ.Agree a b κ') (x : At)
    {k : P2RunSpec.Kind} (hk : reads a b k = true) : place held P κ x k = place held P κ' x k := by
  cases k with
  | run t i =>
    have e := h.1 t (by simpa [reads] using hk)
    have l : runLine held κ t i = runLine held κ' t i := by funext s; unfold runLine; rw [e]
    cases t <;> cases i <;> simp only [place, l]
    rw [e]
  | boundary t =>
    simp only [place]
    split
    · rename_i lt
      have lt : t + 1 < 6 := lt
      rw [h.1 _ (by simp only [reads, Bool.or_eq_true, decide_eq_true_eq] at hk; omega)]
    · rfl
  | opening t => simp only [place]; rw [h.2 t (by simpa [reads] using hk)]
  | _ => rfl

theorem fold_blind {held : P2Session.Held} {P : LineProver} {κ κ' : Coins} {a b : ℕ} (h : κ.Agree a b κ') :
    ∀ (ks : List P2RunSpec.Kind) (x : At), (∀ k ∈ ks, reads a b k = true) →
      ks.foldlM (place held P κ) x = ks.foldlM (place held P κ') x := by
  intro ks
  induction ks with
  | nil => intro _ _; simp only [List.foldlM_nil]
  | cons k ks ih =>
    intro x hk
    simp only [List.foldlM_cons]
    rw [place_blind h x (hk k List.mem_cons_self)]
    cases place held P κ' x k with
    | error w => simp only [bind, Except.bind]
    | ok y => simp only [bind, Except.bind]; exact ih y fun k' m => hk k' (List.mem_cons_of_mem _ m)

/-- The deployed order up to window `t`'s last root. -/
def toRoots (t : ℕ) : List P2RunSpec.Kind := order.takeWhile (· ≠ .boundary t)

/-- The deployed order through window `t`'s openings. -/
def toOpenings (t : ℕ) : List P2RunSpec.Kind := order.takeWhile (· ≠ .openings t) ++ [.openings t]

/-- **A window's roots are blind to its closing coin** and to every later coin: they read the challenges up to its own
and the closes before it. -/
theorem roots_blind {held : P2Session.Held} {n : ℕ} {P : LineProver} {κ κ' : Coins} {t : ℕ} (lt : t < 6)
    (h : κ.Agree (t + 1) t κ') : drive held n P κ (toRoots t) = drive held n P κ' (toRoots t) :=
  fold_blind h (toRoots t) (At.init held n) (by
    have : ∀ t < 6, (toRoots t).all (reads (t + 1) t) = true := by decide +kernel
    exact List.all_eq_true.1 (this t lt))

/-- **A window's openings are blind to every later closing coin**: they read the challenges up to the next window's and
the closes up to its own. -/
theorem openings_blind {held : P2Session.Held} {n : ℕ} {P : LineProver} {κ κ' : Coins} {t : ℕ} (lt : t < 6)
    (h : κ.Agree (t + 2) (t + 1) κ') : drive held n P κ (toOpenings t) = drive held n P κ' (toOpenings t) :=
  fold_blind h (toOpenings t) (At.init held n) (by
    have : ∀ t < 6, (toOpenings t).all (reads (t + 2) (t + 1)) = true := by decide +kernel
    exact List.all_eq_true.1 (this t lt))

/-- **The whole interaction, and a window's openings, read the six challenges and closes alone.** -/
theorem order_blind {held : P2Session.Held} {n : ℕ} {P : LineProver} {κ κ' : Coins} (h : κ.Agree 6 6 κ') :
    drive held n P κ order = drive held n P κ' order :=
  fold_blind h order (At.init held n) (by
    have : order.all (reads 6 6) = true := by decide +kernel
    exact List.all_eq_true.1 this)

theorem openings_blind6 {held : P2Session.Held} {n : ℕ} {P : LineProver} {κ κ' : Coins} {t : ℕ} (lt : t < 6)
    (h : κ.Agree 6 6 κ') : drive held n P κ (toOpenings t) = drive held n P κ' (toOpenings t) :=
  fold_blind h (toOpenings t) (At.init held n) (by
    have : ∀ t < 6, (toOpenings t).all (reads 6 6) = true := by decide +kernel
    exact List.all_eq_true.1 (this t lt))

end Verity.Constructions.PoUB.Library
