import Std

/-!
Exact score semantics for GPU-oriented GNFS sieving.
Lean 4.19.0; Std only. No floating-point, CUDA, or smoothness claims.
-/
namespace GNFSGPU

-- Pull back an affine factor-base root through a special-q basis.
theorem lattice_pullback (a0 a1 b0 b1 r i j : Int) :
    (a0*i+a1*j)-r*(b0*i+b1*j) =
      (a0-r*b0)*i+(a1-r*b1)*j := by
  simp only [Int.mul_add, Int.sub_mul, Int.mul_assoc]
  omega

theorem lattice_hit_iff (p a0 a1 b0 b1 r i j : Int) :
    p ∣ (a0*i+a1*j)-r*(b0*i+b1*j) ↔
    p ∣ (a0-r*b0)*i+(a1-r*b1)*j := by
  rw [lattice_pullback]

private theorem scale_dvd {p z : Int} (h : p ∣ z) (c : Int) : p ∣ c*z := by
  rcases h with ⟨k, hk⟩
  refine ⟨c*k, ?_⟩
  rw [hk]
  simp [Int.mul_assoc, Int.mul_comm, Int.mul_left_comm]

-- The inverse is certified by a Bezout identity, not assumed correct code.
theorem linear_row_iff (p A B u v i j : Int)
    (inverse : u*A = 1+p*v) :
    (p ∣ A*i+B*j) ↔ (p ∣ i+u*B*j) := by
  constructor
  · intro h
    have hs := scale_dvd h u
    have hid : u*(A*i+B*j) = (i+u*B*j)+p*(v*i) := by
      rw [Int.mul_add, ← Int.mul_assoc u A i, inverse]
      simp only [Int.add_mul, Int.one_mul, Int.mul_assoc]
      omega
    rw [hid] at hs
    simpa using hs
  · intro h
    have hs := scale_dvd h A
    have hid : A*(i+u*B*j) = (A*i+B*j)+p*(v*(B*j)) := by
      have hi : A*u = 1+p*v := by simpa [Int.mul_comm] using inverse
      simp only [Int.mul_add, ← Int.mul_assoc] at ⊢
      rw [hi]
      simp only [Int.add_mul, Int.one_mul, Int.mul_assoc]
      omega
    rw [hid] at hs
    simpa using hs

theorem linear_row_residue (p A B u v i j : Int)
    (inverse : u*A = 1+p*v) :
    (p ∣ A*i+B*j) ↔ i % p = (-(u*B*j)) % p := by
  rw [linear_row_iff p A B u v i j inverse]
  rw [Int.emod_eq_emod_iff_emod_sub_eq_zero, Int.dvd_iff_emod_eq_zero]
  simp

theorem degenerate_row (p k B i j : Int) :
    (p ∣ (p*k)*i+B*j) ↔ (p ∣ B*j) := by
  simp [Int.mul_assoc]

-- All nonnegative positions with residue r are exactly r + k*p.
-- This covers a row after translating its left endpoint to zero.
theorem progression_exact (p r x : Nat) (hr : r < p) :
    x % p = r ↔ ∃ k : Nat, x = r + k*p := by
  constructor
  · intro h
    exact ⟨x / p, by simpa [h, Nat.mul_comm] using (Nat.mod_add_div x p).symm⟩
  · rintro ⟨k, rfl⟩
    simp [Nat.add_mod, Nat.mod_eq_of_lt hr]

theorem progression_unique (p r k l : Nat) (hp : 0 < p)
    (h : r+k*p = r+l*p) : k = l := by
  have h' : k*p = l*p := Nat.add_left_cancel h
  exact Nat.eq_of_mul_eq_mul_right hp h'

-- At most one extra out-of-range element is filtered when r < p.
def rowHits (p r width : Nat) : List Nat :=
  (List.range' r (width / p + 1) p).filter (fun x => x < width)

theorem rowHits_exact (p r width x : Nat) (hr : r < p) :
    x ∈ rowHits p r width ↔ x < width ∧ x % p = r := by
  simp only [rowHits, List.mem_filter, List.mem_range', decide_eq_true_eq]
  constructor
  · rintro ⟨⟨k, _, hk⟩, hx⟩
    exact ⟨hx, (progression_exact p r x hr).mpr ⟨k, by simpa [Nat.mul_comm] using hk⟩⟩
  · rintro ⟨hx, hm⟩
    refine ⟨⟨x / p, ?_, ?_⟩, hx⟩
    · have hp : 0 < p := Nat.lt_of_le_of_lt (Nat.zero_le r) hr
      have h : x / p ≤ width / p := (Nat.le_div_iff_mul_le hp).mpr
        (Nat.le_trans (Nat.div_mul_le_self x p) (Nat.le_of_lt hx))
      omega
    · simpa [hm] using (Nat.mod_add_div x p).symm

theorem rowHits_nodup (p r width : Nat) (hp : 0 < p) :
    (rowHits p r width).Nodup := by
  exact List.Pairwise.filter _ (List.nodup_range' p hp)

structure Event where
  pos : Nat
  weight : Nat
  deriving DecidableEq, Repr

def contribution (e : Event) (x : Nat) : Nat :=
  if e.pos = x then e.weight else 0

def score (es : List Event) (x : Nat) : Nat :=
  match es with
  | [] => 0
  | e :: rest => contribution e x + score rest x

def eventsOf (positions : List Nat) (weight : Nat) : List Event :=
  positions.map (fun x => ⟨x, weight⟩)

theorem unique_positions_score (positions : List Nat) (weight x : Nat)
    (hn : positions.Nodup) :
    score (eventsOf positions weight) x = if x ∈ positions then weight else 0 := by
  induction positions with
  | nil => simp [eventsOf, score]
  | cons a rest ih =>
    have hh := List.nodup_cons.mp hn
    have hi := ih hh.2
    by_cases ha : a = x
    · subst a
      simp [eventsOf, score, contribution, hh.1] at hi ⊢
      exact hi
    · simpa [eventsOf, score, contribution, ha, Ne.symm ha] using hi

-- Connects the concrete arithmetic-progression emitter to the sieve score.
theorem row_score_exact (p r width weight x : Nat) (hr : r < p) :
    score (eventsOf (rowHits p r width) weight) x =
      if x < width ∧ x % p = r then weight else 0 := by
  rw [unique_positions_score _ weight x
    (rowHits_nodup p r width (Nat.lt_of_le_of_lt (Nat.zero_le r) hr))]
  simp only [rowHits_exact p r width x hr]

theorem score_append (xs ys : List Event) (x : Nat) :
    score (xs ++ ys) x = score xs x + score ys x := by
  induction xs with
  | nil => simp [score]
  | cons e es ih => simp [score, ih, Nat.add_assoc]

-- Arbitrary sorting / scheduling preserves multiplicities and score.
theorem score_perm {xs ys : List Event} (h : xs.Perm ys) (x : Nat) :
    score xs x = score ys x := by
  induction h with
  | nil => rfl
  | cons e h ih => simp [score, ih]
  | swap a b es => simp [score, Nat.add_left_comm]
  | trans h1 h2 ih1 ih2 => exact ih1.trans ih2

def bucket (tileSize tile : Nat) (es : List Event) : List Event :=
  es.filter (fun e => e.pos / tileSize == tile)

-- Every position sees precisely its events in its own bucket.
theorem bucket_exact (es : List Event) (tileSize x : Nat) :
    score (bucket tileSize (x / tileSize) es) x = score es x := by
  induction es with
  | nil => simp [bucket, score]
  | cons e es ih =>
    by_cases h : e.pos / tileSize = x / tileSize
    · simp [bucket, List.filter_cons, h, score, bucket] at ih ⊢
      exact ih
    · have hx : e.pos ≠ x := by intro he; exact h (congrArg (fun n => n / tileSize) he)
      simp [bucket, List.filter_cons, h, score, contribution, hx, bucket] at ih ⊢
      exact ih

def sortedBucket (es : List Event) (tileSize x : Nat) : List Event :=
  (bucket tileSize (x / tileSize) es).mergeSort (fun a b => a.pos ≤ b.pos)

theorem sortedBucket_exact (es : List Event) (tileSize x : Nat) :
    score (sortedBucket es tileSize x) x = score es x := by
  exact (score_perm (List.mergeSort_perm _ _) x).trans (bucket_exact es tileSize x)

-- A concrete binary reduction tree, not merely a renamed sequential sum.
inductive Reduction where
  | empty
  | leaf (event : Event)
  | node (left right : Reduction)

def leaves : Reduction → List Event
  | .empty => []
  | .leaf e => [e]
  | .node l r => leaves l ++ leaves r

def reduce : Reduction → Nat → Nat
  | .empty, _ => 0
  | .leaf e, x => contribution e x
  | .node l r, x => reduce l x + reduce r x

theorem reduction_exact (t : Reduction) (x : Nat) :
    reduce t x = score (leaves t) x := by
  induction t with
  | empty => rfl
  | leaf e => simp [reduce, leaves, score]
  | node l r ihl ihr => simp [reduce, leaves, score_append, ihl, ihr]

-- Complete specification of sorting, bucket ownership and tree reduction.
-- h says the tree contains every event of this bucket once (with multiplicity).
theorem gpu_score_exact (es : List Event) (tileSize x : Nat)
    (t : Reduction)
    (h : (leaves t).Perm (bucket tileSize (x / tileSize) es)) :
    reduce t x = score es x := by
  rw [reduction_exact, score_perm h, bucket_exact]

theorem gpu_threshold_exact (es : List Event) (tileSize x threshold : Nat)
    (t : Reduction)
    (h : (leaves t).Perm (bucket tileSize (x / tileSize) es)) :
    (threshold ≤ reduce t x) ↔ (threshold ≤ score es x) := by
  rw [gpu_score_exact es tileSize x t h]

-- A budget bound useful for choosing an accumulator width.
def weightBudget (es : List Event) : Nat :=
  match es with
  | [] => 0
  | e :: es => e.weight + weightBudget es

theorem score_le_budget (es : List Event) (x : Nat) :
    score es x ≤ weightBudget es := by
  induction es with
  | nil => simp [score, weightBudget]
  | cons e es ih =>
    simp only [score, weightBudget, contribution]
    split <;> omega

theorem accumulator_bound (es : List Event) (x limit : Nat)
    (h : weightBudget es < limit) : score es x < limit := by
  exact Nat.lt_of_le_of_lt (score_le_budget es x) h

#print axioms lattice_hit_iff
#print axioms linear_row_residue
#print axioms progression_exact
#print axioms progression_unique
#print axioms rowHits_exact
#print axioms rowHits_nodup
#print axioms row_score_exact
#print axioms sortedBucket_exact
#print axioms gpu_score_exact
#print axioms gpu_threshold_exact
#print axioms accumulator_bound

#guard rowHits 7 3 25 == [3, 10, 17, 24]
#guard rowHits 7 6 4 == []
#guard score [⟨3, 5⟩, ⟨10, 7⟩, ⟨3, 11⟩] 3 == 16
#guard score (sortedBucket [⟨3, 5⟩, ⟨10, 7⟩, ⟨3, 11⟩] 8 3) 3 == 16

end GNFSGPU
