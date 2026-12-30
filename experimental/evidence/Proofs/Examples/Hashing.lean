module

public import security.Proofs.Protocols.Hashing
public import security.Proofs.Complexity.Subtract

/-! Recursing a hashed response. An accepting opening identifies the
    committed digest. A one-query restriction on the actual commitment
    port then identifies inputs to the prover's real query. -/

@[expose] public section
set_option autoImplicit false
namespace Rounds.Examples.Hashed
open Verity Verity.Security Verity.Security.Hashing Recursion Recursion.Evidence

abbrev Challenge := Bool × Bool × Bool
def challenges : List Challenge :=
  [(false,false,false),(false,false,true),(false,true,false),(false,true,true),
   (true,false,false),(true,false,true),(true,true,false),(true,true,true)]

inductive Input : Inputs where
  | challenge : Input "V" Message
  | send : Input "P" Unit
  | mask (i : Nat) : Input "P" Message

def issue (x : Challenge) : Message := [x.1,x.2.1,x.2.2]

def node (width : Nat) (expected : Challenge → Message) : Protocol (Send Input "P" "V") (Fin 0) Unit :=
  Protocol.challenged (.challenge,3) .send width fun c _ =>
    ([true],match c with | [s,t,u] => expected (s,t,u) | _ => [])

def hidden (width : Nat) (expected : Challenge → Message) (commit : Commit) :=
  ((Normalize.schedule (node width expected)).conceal .mask commit).toOption.get (by rfl)

def answers (x : Challenge) (r : Nat → Option Message) : Execution.Answers Input :=
  ⟨"P",fun _ {_ _} req => match req with
    | .challenge => some (issue x)
    | _ => none,r⟩

variable {width : Nat} {expected : Challenge → Message} {commit : Commit}
  {x : Challenge} {r : Nat → Option Message}

private theorem layout :
    ∃ (a b : List Message → Bool) (f : Unit → List Message → Option Message),
    (Normalize.schedule (node width expected)).slots = [.challenge (.challenge,3) a,
      .reply width .send b f] := by
  exact ⟨_,_,_,rfl⟩

private theorem checked {m : Message}
    (ok : (Normalize.schedule (node width expected)).decide [issue x,m] = true) :
    m = expected x := by
  have valid := Normalize.erase _ _ ((Normalize.schedule (node width expected)).canonical_of_decide _ ok) ok
  have eq : (Normalize.schedule (node width expected)).project [issue x,m] =
      [(some (.challenge,3),issue x),(none,m)] := by rfl
  rw [eq,node,Normalize.replay_challenged] at valid
  change (if (issue x).length = 3 ∧ m.length = width ∧ m = expected x then
    some ((fun _ => [true]),[]) else none) = _ at valid
  split at valid
  · rename_i test; exact test.2.2
  · contradiction

/-- When the actual commitment was d, any sound acceptance gives a
    valid opening to the expected digest, regardless of the raw reply. -/
private theorem committed {d : Message}
    (input : statement (hidden width expected commit) (answers x r) Fin.elim0 =
      some [issue x,d])
    (ok : Opened (hidden width expected commit) (answers x r) Fin.elim0) :
    ∃ b, commit 0 (expected x) b = d := by
  obtain ⟨s,w,pub,check⟩ := ok
  rw [input] at pub
  cases pub
  have built : (Normalize.schedule (node width expected)).conceal .mask commit =
      .ok (hidden width expected commit) := by rfl
  rw [check_graph built,Option.any_eq_true] at check
  obtain ⟨xs,opened,valid⟩ := check
  obtain ⟨a,b,f,slots⟩ := layout (width := width) (expected := expected)
  match w with
  | [] | [_] => simp [Normalized.openTranscript,slots,restore,Normalized.Slot.challenge?,guard] at opened
  | m :: z :: rest =>
    simp [Normalized.openTranscript,slots,restore,Normalized.Slot.challenge?,guard] at opened
    obtain ⟨_,⟨eq,_,rfl⟩,rfl⟩ := opened
    exact ⟨z,by rw [← checked (x := x) (expected := expected) valid]; exact eq⟩

private theorem compiled (a : Protocol.Concealed Input "P" "V" 0)
    (built : (Normalize.schedule (node width expected)).conceal .mask commit = .ok a) :
    statement a (answers x r) Fin.elim0 =
      (List.mapM id [some (issue x), (r 0).bind fun _ => (r 1).bind fun _ => r 2]) := by
  obtain ⟨u,v,f,slots⟩ := layout (width := width) (expected := expected)
  simp only [Normalized.conceal,slots,Bind.bind,Except.bind,pure,Except.pure] at built
  cases built
  have shape : ∃ m b tail, r = (fun n => Nat.casesOn n m (fun i => Nat.casesOn i b tail)) := by
    exact ⟨r 0,r 1,fun i => r (i+2),by funext i; match i with | 0 | 1 | _+2 => rfl⟩
  obtain ⟨m,b,tail,rfl⟩ := shape
  cases m <;> cases b <;> rfl

/-- The third reached prover action is the actual commitment. A missing
    raw reply, mask or commitment prevents a complete statement. -/
theorem port (ok : Opened (hidden width expected commit) (answers x r) Fin.elim0) :
    ∃ d, r 2 = some d ∧ ∃ b, commit 0 (expected x) b = d := by
  have built : (Normalize.schedule (node width expected)).conceal .mask commit =
      .ok (hidden width expected commit) := by rfl
  obtain ⟨s,w,pub,_⟩ := id ok
  have eq := compiled (x := x) (r := r) _ built
  rw [eq] at pub
  simp [List.mapM_cons,Option.bind_eq_some_iff] at pub
  obtain ⟨_,⟨d,ready,rfl⟩,rfl⟩ := pub
  refine ⟨d,ready.2.2,committed ?_ ok⟩
  rw [eq]
  simpa [List.mapM_cons,Option.bind_eq_some_iff] using ready

variable {D H G J : Type} {N δ k : Nat} {hs : List H} {hash : H → D → Fin N}
    {encode : Fin N → Message} {target : Challenge → D}
    {query : Challenge → Option D} {reply : Challenge × H → Nat → Option Message}
    {τ : Challenge × H → G → Bool} {eligible : G → Prop} {src : J → Option G}

def hasOpening (width : Nat) (commit : Commit) (encode : Fin N → Message)
    (hash : H → D → Fin N) (target : Challenge → D)
    (reply : Challenge × H → Nat → Option Message) (w : Challenge × H) :=
  Opened (hidden width (encode ∘ hash w.2 ∘ target) commit) (answers w.1 (reply w)) Fin.elim0

/-- Even a malicious prover may change the raw answer. It suffices that
    its commitment is determined by the one available oracle observation.
    Later actions may depend on the entire seed. A is the final verdict
    event, possibly with additional surrounding checks. -/
theorem hashed {A B : Challenge × H → Prop} (bits : D → J → Bool)
    (positive : 0 < N) (fresh : Fresh hs hash)
    (injective : ∀ i j, encode i = encode j → i = j)
    (binding : Commitment.Binding (fun d m => ∃ b, commit 0 m b = d))
    (sound : Transfers (trials challenges hs) δ A B)
    (opens : ∀ w, B w → hasOpening width commit encode hash target reply w)
    (one : ∀ x h h', (query x).map (hash h) = (query x).map (hash h') →
      reply (x,h) 2 = reply (x,h') 2)
    (inside : ∀ i g, src i = some g → eligible g)
    (seen : ∀ w ∈ trials challenges hs, A w → B w → ∀ q, query w.1 = some q →
      Materialized (τ w) (bits q) src)
    (many : N * δ + (8 + (N-1) * k) * hs.length < N * hits (trials challenges hs) A) :
    ∃ E : Challenge × H → Prop,
      (∀ w, E w → w ∈ trials challenges hs ∧ A w ∧
        B w ∧ query w.1 = some (target w.1)) ∧
      k < hits challenges (fun x => ∃ h, E (x,h)) ∧
      Matches E τ (fun w => bits (target w.1)) eligible (fun _ => True) := by
  refine of_observation bits positive fresh sound ?_ inside seen many
  intro x h h' _ _ _ _ ok ok' obs
  obtain ⟨d,atD,val⟩ := port (opens _ ok)
  obtain ⟨d',atD',val'⟩ := port (opens _ ok')
  have same := one x h h' obs
  rw [atD,atD'] at same
  cases same
  exact injective _ _ (binding d _ _ val val')

namespace Products
open Verity.Complexity
abbrev Pair := Bool × Bool

def products (a b d : Bool) (c : Challenge) : Pair :=
  let left := a ^^ c.1
  (left && (b ^^ c.2.1), left && (d ^^ c.2.2))

def bits (p : Pair) (j : Bool) := if j then p.2 else p.1

abbrev Wire := Bool ⊕ Option Bool
def available (x : Challenge) : Wire → Bool :=
  Sum.elim id (fun i => match i with | none => x.1 | some false => x.2.1 | some true => x.2.2)

private theorem novel (a b d j : Bool) (i : Wire) :
    hits challenges (fun x => available x i = bits (products a b d x) j) ≤ 6 := by
  rw [hits.count _ (fun x => available x i == bits (products a b d x) j) (by simp)]
  rcases i with t | (_ | t)
  · cases t <;> cases j <;> cases a <;> cases b <;> cases d <;> decide
  · cases j <;> cases a <;> cases b <;> cases d <;> decide
  · cases t <;> cases j <;> cases a <;> cases b <;> cases d <;> decide

private theorem separate (a b d : Bool) :
    hits challenges (fun x => bits (products a b d x) false = bits (products a b d x) true) ≤ 6 := by
  rw [hits.count _ (fun x => bits (products a b d x) false == bits (products a b d x) true)
    (by simp)]
  cases a <;> cases b <;> cases d <;> decide

variable {Op : Nat → Type} {eval : ∀ {n}, Op n → Bits n → Bool} {g l : Nat}
    {a b d : Bool} {E : Challenge × H → Prop}

def targets (a b d : Bool) (w : Challenge × H) := bits (products a b d w.1)
def base (w : Challenge × H) := available w.1

/-- A single decoder reproduces the trace across the whole family.
    Give both products for free. Their uses can share the left operand. -/
theorem saving (many : 6 < hits challenges (fun x => ∃ h, E (x,h)))
    (located : Matches E τ (targets a b d) eligible (fun _ => True))
    (run : base ⟶[eval, E, g, l] τ) :
    ∃ u v, u ≤ g ∧ v ≤ l ∧ u + v + 2 ≤ g + l ∧
      joint base (targets a b d) ⟶[eval, E, u, v] τ := by
  apply Complexity.subtract (Y := targets a b d) run [false,true]
  · intro j _
    obtain ⟨i,_,eq⟩ := located j trivial
    exact ⟨i,trivial,eq⟩
  · refine List.Pairwise.cons ?_ (by simp)
    intro j mem
    obtain rfl := List.mem_singleton.mp mem
    apply Classical.byContradiction
    intro no
    refine Nat.not_le_of_gt many (Nat.le_trans (hits.mono _ ?_) (separate a b d))
    rintro x ⟨h,inE⟩
    exact Classical.byContradiction (fun ne => no ⟨(x,h),inE,ne⟩)
  · rintro j _ ⟨i,equal⟩
    refine Nat.not_le_of_gt many (Nat.le_trans (hits.mono _ ?_) (novel a b d j i))
    rintro x ⟨h,inE⟩
    exact equal (x,h) inE

open Verity.Properties

/-- Fix the program, its inputs and its random tape across both draws.
    The operation semantics may include access to the sampled oracle.
    The experiment must separately enforce the one-query restriction. -/
def experiment {n : Nat} (sem : H → ∀ {j}, Op j → Bits j → Bool)
    (P : Program Op n) (z : Program.Input n) (tape : Program.Coins)
    (width : Nat) (commit : Commit) (outer : H → Protocol.Outer Input)
    (encode : Fin N → Message) (hash : H → Pair → Fin N) (target : Challenge → Pair)
    (reply : Challenge × H → Nat → Option Message) (w : Challenge × H) :
    Outcome (Option (Computation Op)) :=
  let pre := hidden width (encode ∘ hash w.2 ∘ target) commit
  match pre.recurse (outer w.2) with
  | .error _ => ⟨none,none⟩
  | .ok graph =>
    let stream := answers w.1 (reply w)
    Verity.Properties.observe (sem w.2) graph "P" "V" P ⟨z,tape,stream.input,stream.reply⟩

/-- Index the actual unrolled circuit by gate number. Padding cannot
    witness materialization because Present requires every index to exist. -/
def trace (sem : H → ∀ {j}, Op j → Bits j → Bool)
    (out : Challenge × H → Outcome (Option (Computation Op))) (w : Challenge × H) (i : Nat) :=
  match (out w).actual with
  | none => false
  | some C => if h : i < C.circuit.size then C.trace (sem w.2) ⟨i,h⟩ else false

def Present (sem : H → ∀ {j}, Op j → Bits j → Bool)
    (out : Challenge × H → Outcome (Option (Computation Op)))
    (pos : Bool → Nat) (q : Challenge → Option Pair) (w : Challenge × H) :=
  ∃ C, (out w).actual = some C ∧ ∀ y, q w.1 = some y → ∀ i,
    ∃ h : pos i < C.circuit.size, C.trace (sem w.2) ⟨pos i,h⟩ = bits y i

/-- End to end. All error counts refer to the full product experiment.
    Charge every false outer acceptance or missing query evidence. The
    decoder is priced separately from the oracle and the supplied bits. -/
theorem recursed {n : Nat} (sem : H → ∀ {j}, Op j → Bits j → Bool)
    (P : Program Op n) (z : Program.Input n) (tape : Program.Coins)
    (outer : H → Protocol.Outer Input)
    {hash : H → Pair → Fin N} {query : Challenge → Option Pair}
    {pos : Bool → Nat} {eligible : Nat → Prop}
    (positive : 0 < N) (fresh : Fresh hs hash)
    (injective : ∀ i j, encode i = encode j → i = j)
    (binding : Commitment.Binding (fun d m => ∃ t, commit 0 m t = d))
    (one : ∀ x h h', (query x).map (hash h) = (query x).map (hash h') →
      reply (x,h) 2 = reply (x,h') 2)
    (inside : ∀ i, eligible (pos i)) :
    let out := experiment sem P z tape width commit outer encode hash (products a b d) reply
    let pass := fun w => (out w).verdict = some true
    let good := fun w => hasOpening width commit encode hash (products a b d) reply w ∧
      Present sem out pos query w
    let actual := trace sem out
    Transfers (trials challenges hs) δ pass good →
    N * δ + (8 + (N-1) * 6) * hs.length < N * hits (trials challenges hs) pass →
    ∃ E : Challenge × H → Prop,
      (∀ w, E w → w ∈ trials challenges hs ∧ pass w ∧ good w ∧
        query w.1 = some (products a b d w.1)) ∧
      6 < hits challenges (fun x => ∃ h, E (x,h)) ∧
      Matches E actual (targets a b d) eligible (fun _ => True) ∧
      ∀ (cost : ∀ {j}, Op j → Bits j → Bool) (g l : Nat),
        (base ⟶[cost, E, g, l] actual) →
        ∃ u v, u ≤ g ∧ v ≤ l ∧ u + v + 2 ≤ g + l ∧
          joint base (targets a b d) ⟶[cost, E, u, v] actual := by
  intro out pass good actual sound many
  have seen : ∀ w ∈ trials challenges hs, pass w → good w → ∀ y, query w.1 = some y →
      Materialized (actual w) (bits y) (some ∘ pos) := by
    rintro w _ _ ⟨_,C,eq,seen⟩ y q i
    obtain ⟨h,value⟩ := seen y q i
    simp [actual,trace,eq,h,value]
  obtain ⟨E,sub,lots,located⟩ := hashed bits (target := products a b d) positive fresh
    injective binding sound (fun _ t => t.1) one
    (fun i _ eq => Option.some.inj eq ▸ inside i) seen many
  exact ⟨E,sub,lots,located,fun _ _ _ run => saving lots located run⟩

/-! Sharpness with real finite hash seeds. Use all eight affine functions
    on a pair of bits. They are pairwise independent. -/
namespace Test

def affine (h : Challenge) (p : Pair) : Fin 2 :=
  if h.1 ^^ (h.2.1 && p.1) ^^ (h.2.2 && p.2) then 1 else 0

theorem fresh : Fresh challenges affine := by
  constructor
  · rintro ⟨u,v⟩ d
    rw [hits.count _ (fun h => affine h (u,v) == d) (by simp)]
    have casesD : d = 0 ∨ d = 1 := by omega
    rcases casesD with rfl | rfl <;> cases u <;> cases v <;> decide
  · rintro ⟨u,v⟩ ⟨s,t⟩ ne d e
    rw [hits.count _ (fun h => affine h (u,v) == d && affine h (s,t) == e) (by simp),
      hits.count _ (fun h => affine h (u,v) == d) (by simp)]
    have casesD : d = 0 ∨ d = 1 := by omega
    have casesE : e = 0 ∨ e = 1 := by omega
    rcases casesD with rfl | rfl <;> rcases casesE with rfl | rfl <;>
      cases u <;> cases v <;> cases s <;> cases t <;> first | contradiction | decide

def want := products false false false
def repeatFirst (c : Challenge) : Pair := ((want c).1,(want c).1)

/-- At equality the one-query strategy can use the very same source
    twice. Only six challenges ever have a target query. -/
theorem tight :
    hits (trials challenges challenges)
      (Correct affine want (some ∘ repeatFirst) (fun _ => id)) = 56 ∧
    hits challenges (fun x => repeatFirst x = want x) = 6 := by
  constructor
  · rw [hits.count _ (fun w => affine w.2 (repeatFirst w.1) == affine w.2 (want w.1))
      (by simp [Correct,answer])]
    decide
  · rw [hits.count _ (fun x => repeatFirst x == want x) (by simp)]
    decide

/-- Transparent, perfectly binding commitments isolate soundness here.
    The public verifier can reconstruct the opening with empty blinding. -/
def reveal : Commit := fun _ m _ => m

theorem binding : Commitment.Binding (fun d m => ∃ b, reveal 0 m b = d) := by
  rintro _ _ _ ⟨_,rfl⟩ ⟨_,rfl⟩
  rfl

def verify : Protocol.Outer Input := fun s _ check =>
  .letOp (.action (n := s) (.test "V" fun xs => check xs [xs[1]?.getD [],[]]))
    Sum.inl (.ret Sum.inr)

def send (m d : Message) : Nat → Option Message
  | 0 => some m
  | 1 => some []
  | 2 => some d
  | _ => none

def code (d : Fin 2) : Message := [d == 1]
def digest (h : Challenge) := code ∘ affine h ∘ want

set_option maxHeartbeats 650000 in
def protocol (h : Challenge) :=
  ((hidden 1 (digest h) reveal).recurse verify).toOption.get (by rfl)

def execution (x h : Challenge) (m d : Message) :=
  (Execution.play (answers x (send m d)) (protocol h) Fin.elim0).run []

def zero : Challenge := (false,false,false)

/-- A genuine recursive acceptance with a wrong private answer.
    The public statement has a unique digest. Replay of the actual raw
    answer fails. No opening collision or outer proof error is involved. -/
theorem wrong_wire :
    let result := execution zero zero [true] [false]
    decision "P" "V" result.1 result.2 = some true ∧
    Opened (hidden 1 (digest zero) reveal) (answers zero (send [true] [false])) Fin.elim0 ∧
    ¬ Accepted (Normalize.schedule (node 1 (digest zero))) Fin.elim0 result.2 := by
  intro result
  refine ⟨?_,⟨[issue zero,[false]],[[false],[]],?_,?_⟩,?_⟩
  · rfl
  · rfl
  · rfl
  · rintro ⟨ms,read,ok⟩
    change some [issue zero,[true]] = some ms at read
    cases read
    exact Bool.false_ne_true ok

/-- The duplicate strategy achieves exactly 7/8 on the compiled graph.
    Passing the uncompressed threshold of 3/4 would be insufficient. -/
theorem recursive_tight :
    hits (trials challenges challenges) (fun w =>
      let r := execution w.1 w.2 [] (code (affine w.2 (repeatFirst w.1)))
      decision "P" "V" r.1 r.2 = some true) = 56 := by
  rw [hits.count _ (fun w =>
    let r := execution w.1 w.2 [] (code (affine w.2 (repeatFirst w.1)))
    decision "P" "V" r.1 r.2 == some true) (by simp)]
  decide +kernel

/-- On the same graph all 64 honest commitments pass. -/
theorem recursive_complete :
    hits (trials challenges challenges) (fun w =>
      let r := execution w.1 w.2 (digest w.2 w.1) (digest w.2 w.1)
      decision "P" "V" r.1 r.2 = some true) = 64 := by
  rw [hits.count _ (fun w =>
    let r := execution w.1 w.2 (digest w.2 w.1) (digest w.2 w.1)
    decision "P" "V" r.1 r.2 == some true) (by simp)]
  decide +kernel

end Test
end Products
end Rounds.Examples.Hashed
