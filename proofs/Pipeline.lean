import GNFS
import Postprocess

namespace GNFSPipeline

-- Links the earlier sieve proof to stable two-sided candidate compaction.
-- Thresholds may depend on position (e.g. a fixed-point log-norm threshold).
theorem sieve_to_compact_exact
    (events0 events1 : List GNFSGPU.Event) (tileSize : Nat)
    (threshold0 threshold1 : Nat → Nat) (positions : List Nat) :
    (GNFSPost.packFrom (fun x => decide
      (threshold0 x ≤ GNFSGPU.score (GNFSGPU.sortedBucket events0 tileSize x) x ∧
       threshold1 x ≤ GNFSGPU.score (GNFSGPU.sortedBucket events1 tileSize x) x))
      0 positions).map Prod.snd =
    positions.filter (fun x => decide
      (threshold0 x ≤ GNFSGPU.score events0 x ∧
       threshold1 x ≤ GNFSGPU.score events1 x)) := by
  rw [GNFSPost.pack_values]
  simp only [GNFSGPU.sortedBucket_exact]

#print axioms sieve_to_compact_exact

end GNFSPipeline
