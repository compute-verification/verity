import re
inner=open('Flock/Soundness/Discharge/ZkSession/Inner.lean').read()
snd=open('Flock/Soundness/Discharge/ZkSession/InnerSound.lean').read()
def between(s,a,b): i=s.index(a); return s[i:s.index(b,i)]
rows=between(inner,'/-- An affine form','/-! ## The pads code -/')
check=between(inner,'/-- The verifier\'s final check','/-- The inner proof (§5)')
rowlem=between(inner,'theorem sum_single_mul','end FlockSoundness')
queries=between(snd,'omit [DecidableEq F] in\n/-- `q` independent query','omit [Fintype F] [DecidableEq F] in\n/-- The unique-decoding radius')
queries=queries.replace('theorem prCoin_false {C : Type} [Fintype C] : prCoin (fun _ : C => False) = 0 := by\n  simp [prCoin, avg]\n\n','')
queries=queries.replace('FlockSoundness.prCoin_forall_fin','prCoin_forall_fin')
cases=between(snd,'omit [Field F] [DecidableEq F] in\ntheorem εInner_caseA','omit [DecidableEq F] in\ntheorem card_le_of_real')
internals=between(snd,'/-- **The coin `β` and the queries, decoded case.**','/-- **The inner proof is sound.**')
P1='{N : ℕ} [NeZero N] (dom : Fin N ↪ F) (s nP q : ℕ) (pos : F → Fin N)\n    (hpos : ∀ D : Finset (Fin N), prCoin (fun x => pos x ∈ D) ≤ (D.card : ℝ≥0∞) / N)'
def fixstmt(st):
    st=st.replace(P1,'{s : ℕ} (C : PadCode F s) [NeZero C.N]\n    (hpos : ∀ D : Finset (Fin C.N), prCoin (fun x => C.pos x ∈ D) ≤ (D.card : ℝ≥0∞) / C.N)')
    st=re.sub(r'innerGame dom s nP q pos','innerGame C',st)
    st=st.replace('InnerGood dom s nP','InnerGood C')
    st=st.replace('εInner N F q δ','C.error δ')
    # token replacements after binders
    head,_,rest=st.partition('(hpos : ∀ D : Finset (Fin C.N), prCoin (fun x => C.pos x ∈ D) ≤ (D.card : ℝ≥0∞) / C.N)')
    for a,b in [('dom','C.dom'),('nP','C.nP'),('q','C.q'),('pos','C.pos'),('N','C.N')]:
        rest=re.sub(r'(?<![\w.])'+a+r'(?![\w])',b,rest)
    return head+'(hpos : ∀ D : Finset (Fin C.N), prCoin (fun x => C.pos x ∈ D) ≤ (D.card : ℝ≥0∞) / C.N)'+rest
out=[];
for blk in re.split(r'(?=/-- \*\*)',internals):
    if ':= by\n' not in blk: out.append(blk); continue
    st,_,body=blk.partition(':= by\n')
    body='  obtain ⟨N, dom, nP, q, pos⟩ := C\n  dsimp only at *\n'+body
    body=re.sub(r'(step_beta_close|inner_close|inner_far) dom s nP q pos hpos',r'\1 ⟨N, dom, nP, q, pos⟩ hpos',body)
    body=body.replace('εInner_caseA N q δ','εInner_caseA ⟨N, dom, nP, q, pos⟩ δ').replace('εInner_caseB N q δ','εInner_caseB ⟨N, dom, nP, q, pos⟩ δ')
    body=body.replace('FlockSoundness.prCoin_linear_le','prCoin_linear_le').replace('FlockSoundness.prCoin_batch_le','prCoin_batch_le')
    out.append(fixstmt(st)+':= by\n'+body)
internals=''.join(out)
cases=cases.replace('theorem εInner_caseA (N : ℕ) (q : ℕ) (δ : ℝ≥0) :','theorem εInner_caseA {s : ℕ} (C : PadCode F s) (δ : ℝ≥0) :')
cases=cases.replace('theorem εInner_caseB (N : ℕ) (q : ℕ) (δ : ℝ≥0) :','theorem εInner_caseB {s : ℕ} (C : PadCode F s) (δ : ℝ≥0) :')
cases=cases.replace('εInner N F q δ','C.error δ').replace('unfold εInner','unfold PadCode.error').replace('^ q','^ C.q').replace('(N : ℝ≥0∞) / Fintype','(C.N : ℝ≥0∞) / Fintype')
src='''module

public import Proofs.Veil.Code
public import Mathlib.Data.Fin.VecNotation
import Proofs.Core.Game.Basic
import Proofs.Core.Game.Coins
import Proofs.Core.Game.Prob

/-!
# VEIL's inner proof

VEIL commits to its pads `h` before the first masked value, with a Reed–Solomon code (`PadCode`) over `(h ‖ pad_h)` and
`(mu ‖ pad_mu)`. Every check the verifier would make on the masked transcript becomes an affine form in `h` (`Lin`), and
the inner proof shows they all vanish:

1. `ε` ← V; P sends `ρ, σ` (the sacrifice's two openings);
2. `γ` ← V (one coin per row); both sides form the batch `(c, t)`; P sends `τ = ⟨c, mu⟩`;
3. `β` ← V; P sends `y = (h ‖ pad_h) + β·(mu ‖ pad_mu)`;
4. `q` query words ← V, each read as a position; V accepts iff `⟨c, y[..s]⟩ = t + βτ` and
   `C(y)_j = C_h[j] + β·C_mu[j]` at every queried `j`.

`inner_sound`: unless some message within relative distance `δ` of `C_h` has every row vanish at its pads and
`h_ab = h_fa·h_fb` (`InnerGood`), the verifier accepts with probability at most `C.error δ = (N + 3)/|F| + (1 − δ)^q`:

* if `C_h, C_mu` are jointly `δ`-close to the code, the decoded pads fail some row; the sacrifice (`ε`), the batch (`γ`)
  and `β` each miss with probability at most `1/|F|`, and then any `y` but the decoded one disagrees with
  `C_h + β·C_mu` on more than a `δ` fraction of positions;
* if not, BCIKS20 makes `C_h + β·C_mu` `δ`-far from the code except with probability `N/|F|`, and then every `y` fails a
  query with probability at least `δ`.
-/

@[expose] public section

namespace Veil

open Verity Verity.Game
open scoped ENNReal NNReal

variable {F : Type} [Field F]

/-! ## The rows and the batch -/

'''+rows+'''/-! ## The pads code -/

/-- The pads commitment: a Reed–Solomon code of length `N` over `dom` on `s` pads and `nP` random padding symbols, with
`q` queries at positions `pos`. -/
structure PadCode (F : Type) (s : ℕ) where
  N : ℕ
  dom : Fin N ↪ F
  nP : ℕ
  q : ℕ
  pos : F → Fin N

/-- Query positions are no likelier than uniform, the code fits, and the analysis radius `δ` is within the
unique-decoding radius, so the inner proof names one pad vector. -/
structure PadCode.Valid {s : ℕ} (C : PadCode F s) (δ : ℝ≥0) : Prop where
  uniform : ∀ D : Finset (Fin C.N), prCoin (fun x => C.pos x ∈ D) ≤ (D.card : ℝ≥0∞) / C.N
  fits : s + C.nP ≤ C.N
  unique : δ ≤ Code.relativeUniqueDecodingRadius (ReedSolomon.code C.dom (s + C.nP) : Set (Fin C.N → F))

/-- The inner proof's soundness error at radius `δ`: BCIKS20's `N/|F|` (or the sacrifice, the batch and `β`, `1/|F|`
each) plus `q` queries at distance `δ`. -/
noncomputable def PadCode.error [Fintype F] {s : ℕ} (C : PadCode F s) (δ : ℝ≥0) : ℝ≥0∞ :=
  (C.N + 3 : ℝ≥0∞) / Fintype.card F + ((1 - δ : ℝ≥0) : ℝ≥0∞) ^ C.q

/-! ## The inner proof -/

'''+check+'''/-- **The inner proof** on the rows `rows` (every row but the sacrifice's three, fixed by the transcript before it)
and the sacrifice's indices `tr`, against the committed pads words `Ch, Cμ`. -/
def innerGame [Fintype F] [DecidableEq F] {s : ℕ} (C : PadCode F s) {nA : ℕ} (rows : Fin nA → Lin F s)
    (tr : Triple s) (Ch Cμ : Fin C.N → F) : Game Bool := do
  let ε ← draw F
  let ρσ ← recv (F × F)
  let γ ← draw (Fin (nA + 3) → F)
  let τ ← recv F
  let β ← draw F
  let y ← recv (Fin (s + C.nP) → F)
  let w ← draw (Fin C.q → F)
  pure (decide (innerCheck C.dom C.pos rows tr Ch Cμ ε ρσ γ τ β y w))

/-- What the inner proof establishes: some pads message within relative distance `δ` of the committed word `Ch` has
pads at which every row vanishes, and its product pad is the product, `h_ab = h_fa·h_fb`. -/
def InnerGood [DecidableEq F] {s : ℕ} (C : PadCode F s) {nA : ℕ} (rows : Fin nA → Lin F s) (tr : Triple s)
    (δ : ℝ≥0) (Ch : Fin C.N → F) : Prop :=
  ∃ m : Fin (s + C.nP) → F, Agree δ Ch (enc C.dom m) ∧ (∀ k, (rows k).eval (head m) = 0) ∧
    head m tr.ab = head m tr.fa * head m tr.fb

/-! ## Rows -/

'''+rowlem+'''/-! ## Soundness -/

section Sound

variable [Fintype F] [DecidableEq F]

open Code ProximityGap

'''+queries+cases+'''theorem innerGame_eq {s : ℕ} (C : PadCode F s) {nA : ℕ} (rows : Fin nA → Lin F s) (tr : Triple s)
    (Ch Cμ : Fin C.N → F) :
    innerGame C rows tr Ch Cμ =
      .coin F fun ε => .send (F × F) fun ρσ => .coin (Fin (nA + 3) → F) fun γ => .send F fun τ =>
        .coin F fun β => .send (Fin (s + C.nP) → F) fun y => .coin (Fin C.q → F) fun w =>
          .ret (decide (innerCheck C.dom C.pos rows tr Ch Cμ ε ρσ γ τ β y w)) := rfl

'''+internals+'''/-- **The inner proof is sound.** Against committed pads words `Ch, Cμ`, unless some pads message within relative
distance `δ` of `Ch` has every row vanish at its pads and `h_ab = h_fa·h_fb`, the verifier accepts with probability at
most `C.error δ`. -/
theorem inner_sound [CharP F 2] {s : ℕ} (C : PadCode F s) [NeZero (s + C.nP)] (δ : ℝ≥0) (hC : C.Valid δ)
    {nA : ℕ} (rows : Fin nA → Lin F s) (tr : Triple s) (Ch Cμ : Fin C.N → F) (h : ¬ InnerGood C rows tr δ Ch) :
    value (· = true) (innerGame C rows tr Ch Cμ) ≤ C.error δ := by
  obtain ⟨hpos, hL, hδ⟩ := hC
  have : NeZero C.N := ⟨by have := NeZero.ne (s + C.nP); omega⟩
  have hud := udr_bound C.dom hL δ hδ
  have hNpos : (0 : ℝ) < C.N := by exact_mod_cast Nat.pos_of_ne_zero (NeZero.ne C.N)
  have hδ1 : δ ≤ 1 := by
    rw [← NNReal.coe_le_coe, NNReal.coe_one]
    nlinarith
  by_cases hJ : jointAgreement (ReedSolomon.code C.dom (s + C.nP) : Set (Fin C.N → F)) δ ![Ch, Cμ]
  · exact inner_close C hpos rows tr Ch Cμ δ hL hδ1 (by exact_mod_cast hud) hJ h
  · exact inner_far C hpos rows tr Ch Cμ δ hδ hJ

end Sound

end Veil
'''
open('Veil/Inner.lean','w').write(src)
