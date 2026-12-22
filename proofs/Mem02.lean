import Std

/-!
Formal verification for Issue #14 (MEM-02 [P0]):
1. Saturated addition `satAdd bound a b = min bound (a + b)` associativity,
   monotonicity, and closed-form equivalence `satScore bound evs x = min bound (score evs x)`.
2. Threshold-decision equivalence for any threshold `T ≤ bound`:
   `satScore bound evs x ≥ T ↔ score evs x ≥ T` (covering 16-bit saturated scores, bound = 65535).
3. Two-stage single-buffer bitmap filtering equivalence:
   evaluating side 1 into a pass bitmap and then refining with side 0 on the reused score buffer
   yields the exact same surviving bit set as simultaneous two-score evaluation.

Lean 4.19.0; Std only. No Mathlib, no sorryAx.
-/
namespace GNFSMem02

/-- Saturated natural-number addition clamped at `bound` (e.g. 65535 for uint16). -/
def satAdd (bound a b : Nat) : Nat :=
  min bound (a + b)

private theorem satAdd_eq_min_add_right (bound a b c : Nat) :
    satAdd bound (satAdd bound a b) c = min bound (a + b + c) := by
  unfold satAdd
  by_cases h : a + b ≤ bound
  · rw [Nat.min_eq_right h]
  · have hle : bound ≤ a + b := Nat.le_of_not_le h
    rw [Nat.min_eq_left hle]
    have h1 : bound ≤ bound + c := Nat.le_add_right bound c
    have h2 : bound ≤ a + b + c := Nat.le_trans hle (Nat.le_add_right (a + b) c)
    rw [Nat.min_eq_left h1, Nat.min_eq_left h2]

private theorem satAdd_eq_min_add_left (bound a b c : Nat) :
    satAdd bound a (satAdd bound b c) = min bound (a + (b + c)) := by
  unfold satAdd
  by_cases h : b + c ≤ bound
  · rw [Nat.min_eq_right h]
  · have hle : bound ≤ b + c := Nat.le_of_not_le h
    rw [Nat.min_eq_left hle]
    have h1 : bound ≤ a + bound := Nat.le_add_left bound a
    have h2 : bound ≤ a + (b + c) := Nat.le_trans hle (Nat.le_add_left (b + c) a)
    rw [Nat.min_eq_left h1, Nat.min_eq_left h2]

/-- Associativity of saturated addition. -/
theorem satAdd_assoc (bound a b c : Nat) :
    satAdd bound (satAdd bound a b) c = satAdd bound a (satAdd bound b c) := by
  rw [satAdd_eq_min_add_right, satAdd_eq_min_add_left, Nat.add_assoc]

/-- Monotonicity of saturated addition. -/
theorem satAdd_mono {bound a₁ a₂ b₁ b₂ : Nat} (ha : a₁ ≤ a₂) (hb : b₁ ≤ b₂) :
    satAdd bound a₁ b₁ ≤ satAdd bound a₂ b₂ := by
  unfold satAdd
  apply Nat.le_min.mpr
  constructor
  · exact Nat.min_le_left bound (a₁ + b₁)
  · exact Nat.le_trans (Nat.min_le_right bound (a₁ + b₁)) (Nat.add_le_add ha hb)

/-- Abstract sieve hit event. -/
structure Event (α : Type) where
  hit    : α → Bool
  weight : Nat

/-- Unbounded exact score accumulation. -/
def score {α : Type} (evs : List (Event α)) (x : α) : Nat :=
  evs.foldl (fun acc e => if e.hit x then acc + e.weight else acc) 0

/-- Saturated score accumulation (e.g. uint16 with `bound = 65535`). -/
def satScore {α : Type} (bound : Nat) (evs : List (Event α)) (x : α) : Nat :=
  evs.foldl (fun acc e => if e.hit x then satAdd bound acc e.weight else acc) 0

private theorem foldl_sat_eq_min {α : Type} (bound : Nat) (evs : List (Event α))
    (x : α) (acc : Nat) :
    evs.foldl (fun s e => if e.hit x then satAdd bound s e.weight else s) (min bound acc)
      = min bound (evs.foldl (fun s e => if e.hit x then s + e.weight else s) acc) := by
  induction evs generalizing acc with
  | nil => rfl
  | cons e es ih =>
    simp only [List.foldl_cons]
    cases e.hit x with
    | false => exact ih acc
    | true =>
      have hstep : satAdd bound (min bound acc) e.weight = min bound (acc + e.weight) := by
        unfold satAdd
        by_cases h : acc ≤ bound
        · rw [Nat.min_eq_right h]
        · have hle : bound ≤ acc := Nat.le_of_not_le h
          rw [Nat.min_eq_left hle]
          rw [Nat.min_eq_left (Nat.le_add_right bound e.weight)]
          rw [Nat.min_eq_left (Nat.le_trans hle (Nat.le_add_right acc e.weight))]
      rw [hstep]
      exact ih (acc + e.weight)

/-- Per-step saturation equals a single final clamp at `bound`. -/
theorem satScore_eq_min_score {α : Type} (bound : Nat) (evs : List (Event α)) (x : α) :
    satScore bound evs x = min bound (score evs x) := by
  unfold satScore score
  have h0 : min bound 0 = 0 := Nat.min_eq_right (Nat.zero_le bound)
  have h := foldl_sat_eq_min bound evs x 0
  rw [h0] at h
  exact h

/-- Threshold predicate equivalence for any threshold `T ≤ bound`. -/
theorem satScore_ge_iff {α : Type} (bound T : Nat) (hT : T ≤ bound)
    (evs : List (Event α)) (x : α) :
    satScore bound evs x ≥ T ↔ score evs x ≥ T := by
  rw [satScore_eq_min_score]
  constructor
  · intro h
    exact Nat.le_trans h (Nat.min_le_right bound (score evs x))
  · intro h
    exact Nat.le_min.mpr ⟨hT, h⟩

/-- Simultaneous two-score predicate (baseline unfused wide_mark). -/
def passBoth {α : Type} (evs0 evs1 : List (Event α)) (bias0 bias1 margin : Nat)
    (normBits0 normBits1 : α → Nat) (x : α) : Bool :=
  decide (score evs0 x + bias0 + margin ≥ 44 * normBits0 x ∧
          score evs1 x + bias1 + margin ≥ 44 * normBits1 x)

/-- Two-stage single-buffer bitmap refinement (stage 1: side 1 -> bitmap; stage 2: side 0 clears failures)
    is bit-for-bit equivalent to simultaneous two-score evaluation. -/
theorem two_stage_bitmap_equiv {α : Type}
    (bound : Nat) (evs0 evs1 : List (Event α)) (bias0 bias1 margin : Nat)
    (normBits0 normBits1 : α → Nat)
    (h0 : ∀ x, 44 * normBits0 x ≤ bound + bias0 + margin)
    (h1 : ∀ x, 44 * normBits1 x ≤ bound + bias1 + margin)
    (x : α) :
    (decide (satScore bound evs1 x + bias1 + margin ≥ 44 * normBits1 x) &&
     decide (satScore bound evs0 x + bias0 + margin ≥ 44 * normBits0 x))
      = passBoth evs0 evs1 bias0 bias1 margin normBits0 normBits1 x := by
  unfold passBoth
  have heq0 :
      satScore bound evs0 x + bias0 + margin ≥ 44 * normBits0 x ↔
      score evs0 x + bias0 + margin ≥ 44 * normBits0 x := by
    rw [satScore_eq_min_score]
    constructor
    · intro h
      have hle : min bound (score evs0 x) + bias0 + margin ≤ score evs0 x + bias0 + margin :=
        Nat.add_le_add_right
          (Nat.add_le_add_right (Nat.min_le_right bound (score evs0 x)) bias0) margin
      exact Nat.le_trans h hle
    · intro h
      by_cases hs : score evs0 x ≤ bound
      · rwa [Nat.min_eq_right hs]
      · rw [Nat.min_eq_left (Nat.le_of_not_le hs)]
        exact h0 x
  have heq1 :
      satScore bound evs1 x + bias1 + margin ≥ 44 * normBits1 x ↔
      score evs1 x + bias1 + margin ≥ 44 * normBits1 x := by
    rw [satScore_eq_min_score]
    constructor
    · intro h
      have hle : min bound (score evs1 x) + bias1 + margin ≤ score evs1 x + bias1 + margin :=
        Nat.add_le_add_right
          (Nat.add_le_add_right (Nat.min_le_right bound (score evs1 x)) bias1) margin
      exact Nat.le_trans h hle
    · intro h
      by_cases hs : score evs1 x ≤ bound
      · rwa [Nat.min_eq_right hs]
      · rw [Nat.min_eq_left (Nat.le_of_not_le hs)]
        exact h1 x
  apply Bool.eq_iff_iff.mpr
  simp only [Bool.and_eq_true, decide_eq_true_eq, heq0, heq1, and_comm]

#print axioms satAdd_assoc
#print axioms satAdd_mono
#print axioms satScore_eq_min_score
#print axioms satScore_ge_iff
#print axioms two_stage_bitmap_equiv

end GNFSMem02
