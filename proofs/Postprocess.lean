import Std

/-! GPU-oriented post-sieve reference semantics. Lean 4.19.0 + Std.
    Unbounded exact integers; no CUDA refinement or ECM success claim. -/
namespace GNFSPost

-- Exclusive-prefix rank + stable scatter, expressed as an executable list model.
def packFrom {α : Type} (keep : α → Bool) (offset : Nat) :
    List α → List (Nat × α)
  | [] => []
  | a :: rest =>
    if keep a then (offset, a) :: packFrom keep (offset+1) rest
    else packFrom keep offset rest

theorem pack_values {α : Type} (keep : α → Bool) (xs : List α) (offset : Nat) :
    (packFrom keep offset xs).map Prod.snd = xs.filter keep := by
  induction xs generalizing offset with
  | nil => rfl
  | cons a xs ih =>
    cases h : keep a <;> simp [packFrom, h, ih]

theorem pack_indices {α : Type} (keep : α → Bool) (xs : List α) (offset : Nat) :
    (packFrom keep offset xs).map Prod.fst =
      List.range' offset (xs.filter keep).length := by
  induction xs generalizing offset with
  | nil => rfl
  | cons a xs ih =>
    cases h : keep a <;> simp [packFrom, h, ih, List.range'_succ]

theorem pack_no_collisions {α : Type} (keep : α → Bool) (xs : List α) (offset : Nat) :
    ((packFrom keep offset xs).map Prod.fst).Nodup := by
  rw [pack_indices]
  exact List.nodup_range'

theorem both_sides_exact {α : Type} (left right : α → Bool) (xs : List α) :
    (xs.filter left).filter right = xs.filter (fun x => left x && right x) := by
  induction xs with
  | nil => rfl
  | cons a xs ih =>
    cases hl : left a <;> cases hr : right a <;> simp [hl, hr, ih]

-- Reordering a work queue cannot change multiplicities of accepted candidates.
theorem queue_filter_perm {α : Type} (keep : α → Bool)
    {xs ys : List α} (h : xs.Perm ys) :
    (xs.filter keep).Perm (ys.filter keep) := by
  exact h.filter keep

theorem two_queues_preserve {α : Type} (classify : α → Bool) (xs : List α) :
    ((xs.filter classify) ++ (xs.filter (fun x => !(classify x)))).Perm xs := by
  exact List.filter_append_perm classify xs

-- Remove copies of p, recording exponent and residual. The fuel stops safely.
def strip : Nat → Nat → Nat → Nat × Nat
  | 0, _, n => (0, n)
  | fuel+1, p, n =>
    if 1 < p ∧ 0 < n ∧ n % p = 0 then
      let t := strip fuel p (n / p)
      (t.1+1, t.2)
    else (0, n)

theorem strip_product (fuel p n : Nat) :
    n = p ^ (strip fuel p n).1 * (strip fuel p n).2 := by
  induction fuel generalizing n with
  | zero => simp [strip]
  | succ fuel ih =>
    simp only [strip]
    split
    · rename_i h
      have hd : n = p * (n / p) := by
        have hm := Nat.mod_add_div n p
        omega
      calc
        n = p * (n / p) := hd
        _ = p * (p ^ (strip fuel p (n / p)).1 * (strip fuel p (n / p)).2) :=
          congrArg (fun z => p*z) (ih (n/p))
        _ = _ := by simp [Nat.pow_succ, Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm]
    · simp

-- n units of fuel suffice; the actual iteration count is logarithmic for p>=2.
theorem strip_complete (fuel p n : Nat) (hp : 1 < p) (hn : 0 < n)
    (hf : n ≤ fuel) :
    0 < (strip fuel p n).2 ∧ (strip fuel p n).2 % p ≠ 0 := by
  induction fuel generalizing n with
  | zero => omega
  | succ fuel ih =>
    simp only [strip]
    split
    · rename_i h
      have hd : n / p < n := Nat.div_lt_self hn hp
      have he : n = p * (n / p) := by
        have hm := Nat.mod_add_div n p
        omega
      have hpos : 0 < n / p := by
        by_cases hz : n / p = 0
        · simp [hz] at he
          omega
        · exact Nat.pos_of_ne_zero hz
      exact ih (n / p) hpos (by omega)
    · rename_i h
      exact ⟨hn, by simpa [hp, hn] using h⟩

def factorProduct : List (Nat × Nat) → Nat
  | [] => 1
  | pe :: rest => pe.1 ^ pe.2 * factorProduct rest

def trialDivision : List Nat → Nat → List (Nat × Nat) × Nat
  | [], n => ([], n)
  | p :: ps, n =>
    let t := strip n p n
    let tail := trialDivision ps t.2
    ((p, t.1) :: tail.1, tail.2)

theorem trial_product (ps : List Nat) (n : Nat) :
    n = factorProduct (trialDivision ps n).1 * (trialDivision ps n).2 := by
  induction ps generalizing n with
  | nil => simp [trialDivision, factorProduct]
  | cons p ps ih =>
    simp only [trialDivision, factorProduct]
    calc
      n = p ^ (strip n p n).1 * (strip n p n).2 := strip_product n p n
      _ = p ^ (strip n p n).1 *
          (factorProduct (trialDivision ps (strip n p n).2).1 *
            (trialDivision ps (strip n p n).2).2) := by rw [← ih]
      _ = _ := by simp [Nat.mul_assoc]

-- A splitter (rho/ECM/CPU fallback) proposes d; this gate checks it exactly.
def checkedSplit (n d : Nat) : Option (Nat × Nat) :=
  if 1 < d ∧ d < n ∧ n % d = 0 then some (d, n/d) else none

theorem checkedSplit_sound (n d a b : Nat)
    (h : checkedSplit n d = some (a,b)) :
    n = a*b ∧ 1 < a ∧ a < n ∧ 1 < b ∧ b < n := by
  unfold checkedSplit at h
  split at h
  · rename_i hc
    cases h
    have he : n = d * (n/d) := by
      have hm := Nat.mod_add_div n d
      omega
    have hd : n / d < n := Nat.div_lt_self (by omega) hc.1
    have hb : 1 < n / d := by
      by_cases hle : 1 < n / d
      · exact hle
      · have hn0 : 0 ≤ n / d := Nat.zero_le _
        have hz : n / d = 0 ∨ n / d = 1 := by omega
        rcases hz with hz | hz <;> simp [hz] at he <;> omega
    exact ⟨he, hc.1, hc.2.1, hb, hd⟩
  · contradiction

-- Exact elementary primality definition; no probable-prime assumption.
def PrimeSpec (p : Nat) : Prop :=
  2 ≤ p ∧ ∀ d : Nat, 2 ≤ d → d < p → p % d ≠ 0

-- Deliberately slow reference checker, not a production GPU primality kernel.
def primeCheck (p : Nat) : Bool :=
  decide (2 ≤ p) && (List.range p).all (fun d => decide (d < 2 ∨ p % d ≠ 0))

theorem primeCheck_exact (p : Nat) : primeCheck p = true ↔ PrimeSpec p := by
  simp only [primeCheck, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true,
    List.mem_range, PrimeSpec]
  constructor
  · rintro ⟨hp, hs⟩
    exact ⟨hp, fun d hd hlt => (hs d hlt).resolve_left (by omega)⟩
  · rintro ⟨hp, hs⟩
    refine ⟨hp, fun d hd => ?_⟩
    by_cases h : d < 2
    · exact Or.inl h
    · exact Or.inr (hs d (by omega) hd)

def product : List Nat → Nat
  | [] => 1
  | p :: ps => p * product ps

theorem product_append (xs ys : List Nat) :
    product (xs ++ ys) = product xs * product ys := by
  induction xs with
  | nil => simp [product]
  | cons p ps ih => simp [product, ih, Nat.mul_assoc]

-- A successful split preserves the whole pending-factor multiset's product.
theorem split_preserves_product (front back : List Nat) (n d a b : Nat)
    (h : checkedSplit n d = some (a,b)) :
    product (front ++ n :: back) = product (front ++ a :: b :: back) := by
  have he := (checkedSplit_sound n d a b h).1
  simp only [product_append, product, he, Nat.mul_assoc]

def ResidualSpec (n limit maxFactors : Nat) (fs : List Nat) : Prop :=
  0 < n ∧ product fs = n ∧ fs.length ≤ maxFactors ∧
    ∀ p ∈ fs, PrimeSpec p ∧ p ≤ limit

def verifyResidual (n limit maxFactors : Nat) (fs : List Nat) : Bool :=
  decide (0 < n) && (product fs == n) && decide (fs.length ≤ maxFactors) &&
    fs.all (fun p => primeCheck p && decide (p ≤ limit))

theorem verifyResidual_exact (n limit maxFactors : Nat) (fs : List Nat) :
    verifyResidual n limit maxFactors fs = true ↔ ResidualSpec n limit maxFactors fs := by
  simp [verifyResidual, ResidualSpec, List.all_eq_true, primeCheck_exact, and_assoc]

-- Compose exact trial division with a verified complete cofactor decomposition.
theorem accepted_side_product (ps : List Nat) (n limit maxFactors : Nat)
    (fs : List Nat)
    (h : verifyResidual (trialDivision ps n).2 limit maxFactors fs = true) :
    n = factorProduct (trialDivision ps n).1 * product fs := by
  have hc := (verifyResidual_exact _ _ _ _).mp h
  rw [hc.2.1]
  exact trial_product ps n

theorem product_le_power (fs : List Nat) (limit : Nat)
    (h : ∀ p ∈ fs, p ≤ limit) : product fs ≤ limit ^ fs.length := by
  induction fs with
  | nil => simp [product]
  | cons p ps ih =>
    have hp := h p (by simp)
    have ht : ∀ q ∈ ps, q ≤ limit := fun q hq => h q (by simp [hq])
    simpa [product, Nat.pow_succ, Nat.mul_comm] using Nat.mul_le_mul hp (ih ht)

-- Rejecting C > limit^k is sound for the stated k-factor policy.
theorem residual_bound (n limit maxFactors : Nat) (fs : List Nat)
    (hl : 0 < limit) (h : ResidualSpec n limit maxFactors fs) :
    n ≤ limit ^ maxFactors := by
  rw [← h.2.1]
  exact Nat.le_trans (product_le_power fs limit (fun p hp => (h.2.2.2 p hp).2))
    (Nat.pow_le_pow_right hl h.2.2.1)

theorem reject_too_large (n limit maxFactors : Nat) (hl : 0 < limit)
    (hbig : limit ^ maxFactors < n) :
    ∀ fs, verifyResidual n limit maxFactors fs = false := by
  intro fs
  cases h : verifyResidual n limit maxFactors fs with
  | false => rfl
  | true =>
    have hb := residual_bound n limit maxFactors fs hl ((verifyResidual_exact _ _ _ _).mp h)
    omega

-- Explicit certificate checker: base factors and residual factors kept separate.
def SideSpec (base : List Nat) (n limit maxFactors : Nat)
    (small large : List Nat) : Prop :=
  0 < n ∧ product small * product large = n ∧
    (∀ p ∈ small, PrimeSpec p ∧ p ∈ base) ∧
    ResidualSpec (product large) limit maxFactors large

def verifySide (base : List Nat) (n limit maxFactors : Nat)
    (small large : List Nat) : Bool :=
  decide (0 < n) && (product small * product large == n) &&
    small.all (fun p => primeCheck p && base.contains p) &&
    verifyResidual (product large) limit maxFactors large

theorem verifySide_exact (base : List Nat) (n limit maxFactors : Nat)
    (small large : List Nat) :
    verifySide base n limit maxFactors small large = true ↔
      SideSpec base n limit maxFactors small large := by
  simp [verifySide, SideSpec, List.all_eq_true, primeCheck_exact,
    verifyResidual_exact, and_assoc]

structure RelationCert where
  a : Int
  b : Int
  small0 : List Nat
  large0 : List Nat
  small1 : List Nat
  large1 : List Nat
  deriving Repr

-- norm0/norm1 are the exact homogeneous polynomial evaluations supplied by caller.
def verifyRelation (norm0 norm1 : Int → Int → Int)
    (base0 base1 : List Nat) (limit0 limit1 k0 k1 : Nat) (c : RelationCert) : Bool :=
  decide (Nat.gcd c.a.natAbs c.b.natAbs = 1) &&
    verifySide base0 (norm0 c.a c.b).natAbs limit0 k0 c.small0 c.large0 &&
    verifySide base1 (norm1 c.a c.b).natAbs limit1 k1 c.small1 c.large1

theorem verifyRelation_sound (norm0 norm1 : Int → Int → Int)
    (base0 base1 : List Nat) (limit0 limit1 k0 k1 : Nat) (c : RelationCert)
    (h : verifyRelation norm0 norm1 base0 base1 limit0 limit1 k0 k1 c = true) :
    Nat.gcd c.a.natAbs c.b.natAbs = 1 ∧
    SideSpec base0 (norm0 c.a c.b).natAbs limit0 k0 c.small0 c.large0 ∧
    SideSpec base1 (norm1 c.a c.b).natAbs limit1 k1 c.small1 c.large1 := by
  simpa [verifyRelation, Bool.and_eq_true, verifySide_exact, and_assoc] using h

#guard packFrom (fun x : Nat => x % 2 == 0) 0 [4,5,6,7] == [(0,4),(1,6)]
#guard strip 360 2 360 == (3,45)
#guard trialDivision [2,3,5] 2520 == ([(2,3),(3,2),(5,1)],7)
#guard checkedSplit 77 7 == some (7,11)
#guard checkedSplit 77 6 == none
#guard checkedSplit 77 1 == none
#guard checkedSplit 77 77 == none
#guard verifyResidual 77 11 2 [7,11]
#guard !(verifyResidual 77 100 2 [77])
#guard !(verifyResidual 77 7 2 [7,11])
#guard verifyResidual 1 11 0 []
#guard !(verifyResidual 0 11 0 [])
#guard verifyResidual 121 11 2 [11,11]
#guard !(verifyResidual 121 11 1 [11,11])
#guard verifySide [2,3,5] 2520 11 1 [2,2,2,3,3,5] [7]
#guard !(verifySide [2,3,5] 2520 11 1 [2,2,3,3,5] [7])
#guard !(verifySide [2,3,5] 2520 11 1 [2,2,2,3,3,5,7] [])

#print axioms pack_values
#print axioms pack_indices
#print axioms pack_no_collisions
#print axioms both_sides_exact
#print axioms queue_filter_perm
#print axioms two_queues_preserve
#print axioms strip_product
#print axioms strip_complete
#print axioms trial_product
#print axioms checkedSplit_sound
#print axioms split_preserves_product
#print axioms primeCheck_exact
#print axioms verifyResidual_exact
#print axioms accepted_side_product
#print axioms residual_bound
#print axioms reject_too_large
#print axioms verifySide_exact
#print axioms verifyRelation_sound

end GNFSPost
