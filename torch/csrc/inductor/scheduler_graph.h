#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace torch::inductor {

// Dense bitset backed by a flat array of 64-bit words.
// All set operations are O(n/64) where n = number of bits.
class DynBitset {
 public:
  explicit DynBitset(size_t n_bits);
  DynBitset(const DynBitset&) = default;
  DynBitset(DynBitset&&) noexcept = default;
  DynBitset& operator=(const DynBitset&) = default;
  DynBitset& operator=(DynBitset&&) noexcept = default;

  void set(size_t bit);
  bool test(size_t bit) const;

  // this |= other
  void union_with(const DynBitset& other);

  // this &= ~other
  void subtract(const DynBitset& other);

  // Returns true if (this & other) != 0
  bool intersects(const DynBitset& other) const;

  // Returns true if (this & ~other) == 0
  bool is_subset_of(const DynBitset& other) const;

  bool any() const;
  size_t count() const;

  // Return sorted vector of set bit positions
  std::vector<int32_t> to_indices() const;

  size_t num_words() const {
    return words_.size();
  }
  size_t num_bits() const {
    return n_bits_;
  }

 private:
  std::vector<uint64_t> words_;
  size_t n_bits_;
};

// Precomputed transitive closure over a DAG in topological order.
// Each node gets a DynBitset of its ancestors. Operations on the
// ancestor index are O(n/64) per query, with excellent cache locality.
class AncestorIndex {
 public:
  explicit AncestorIndex(size_t n);

  // Build transitive closure from adjacency list.
  // deps[i] = list of direct dependency node IDs for node i.
  // Nodes must be in topological order (all deps of i have id < i).
  void build(const std::vector<std::vector<int32_t>>& deps);

  // True if ancestors of node_a and ops of node_b share any bit
  bool ancestors_intersect_ops(int32_t node_a, int32_t node_b) const;

  // True if ancestors of node_a and ops of node_b share no bits
  bool ancestors_disjoint_ops(int32_t node_a, int32_t node_b) const;

  // Union ancestor bitsets of the given node IDs
  DynBitset fuse_ancestors(const std::vector<int32_t>& node_ids) const;

  // Cycle detection for fusion.
  //
  // Checks whether fusing two groups (identified by their op sets and
  // ancestor sets) would create a cycle through intermediate fused nodes.
  //
  // This replicates the Python will_fusion_create_cycle DFS:
  //   combined_names = ops_a | ops_b
  //   combined_ancestors = (ancestors_a | ancestors_b) - combined_names
  //   For each fused node F reachable through combined_ancestors:
  //     If F.max_order < min(min_order_a, min_order_b): skip
  //     If combined_names intersects F.ancestors: CYCLE
  //     If F.ops is subset of combined_ancestors: skip
  //     Recurse into F.ancestors - combined_ancestors
  bool would_create_cycle(
      const DynBitset& ops_a,
      const DynBitset& ops_b,
      const DynBitset& ancestors_a,
      const DynBitset& ancestors_b,
      int32_t min_order_a,
      int32_t min_order_b,
      // Per-fused-node data (indexed by fused node ID):
      const std::vector<DynBitset>& fused_ops,
      const std::vector<DynBitset>& fused_ancestors,
      const std::vector<int32_t>& fused_max_orders,
      // Maps each op to its enclosing fused node ID (-1 if not fused)
      const std::vector<int32_t>& op_to_fused) const;

  // Materialize ancestor set as sorted vector of indices
  std::vector<int32_t> get_ancestors(int32_t node_id) const;

  // Get reference to the raw ancestor bitset
  const DynBitset& get_ancestor_bitset(int32_t node_id) const;

  size_t size() const {
    return n_;
  }

 private:
  std::vector<DynBitset> ancestors_;
  size_t n_;
};

} // namespace torch::inductor
