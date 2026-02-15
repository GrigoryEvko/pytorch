#include <torch/csrc/inductor/scheduler_graph.h>

#include <algorithm>
#include <stdexcept>

#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace torch::inductor {

namespace {

inline size_t words_for_bits(size_t n) {
  return (n + 63) / 64;
}

inline int ctz64(uint64_t v) {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_ctzll(v);
#elif defined(_MSC_VER)
  unsigned long idx;
  _BitScanForward64(&idx, v);
  return static_cast<int>(idx);
#else
  // Fallback: de Bruijn
  static constexpr int table[64] = {
      0,  1,  2,  7,  3,  13, 8,  19, 4,  25, 14, 28, 9,  34, 20, 40,
      5,  17, 26, 38, 15, 46, 29, 48, 10, 31, 35, 54, 21, 50, 41, 57,
      63, 6,  12, 18, 24, 27, 33, 39, 16, 37, 45, 47, 30, 53, 49, 56,
      62, 11, 23, 32, 36, 44, 52, 55, 61, 22, 43, 51, 60, 42, 59, 58,
  };
  return table[((v & -v) * 0x0218A392CD3D5DBFULL) >> 58];
#endif
}

inline int popcount64(uint64_t v) {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_popcountll(v);
#elif defined(_MSC_VER)
  return static_cast<int>(__popcnt64(v));
#else
  v = v - ((v >> 1) & 0x5555555555555555ULL);
  v = (v & 0x3333333333333333ULL) + ((v >> 2) & 0x3333333333333333ULL);
  return static_cast<int>(
      (((v + (v >> 4)) & 0x0F0F0F0F0F0F0F0FULL) * 0x0101010101010101ULL) >>
      56);
#endif
}

} // namespace

// --- DynBitset ---

DynBitset::DynBitset(size_t n_bits)
    : words_(words_for_bits(n_bits), 0), n_bits_(n_bits) {}

void DynBitset::set(size_t bit) {
  words_[bit / 64] |= (1ULL << (bit % 64));
}

bool DynBitset::test(size_t bit) const {
  return (words_[bit / 64] & (1ULL << (bit % 64))) != 0;
}

void DynBitset::union_with(const DynBitset& other) {
  size_t n = std::min(words_.size(), other.words_.size());
  for (size_t i = 0; i < n; ++i) {
    words_[i] |= other.words_[i];
  }
}

void DynBitset::subtract(const DynBitset& other) {
  size_t n = std::min(words_.size(), other.words_.size());
  for (size_t i = 0; i < n; ++i) {
    words_[i] &= ~other.words_[i];
  }
}

bool DynBitset::intersects(const DynBitset& other) const {
  size_t n = std::min(words_.size(), other.words_.size());
  for (size_t i = 0; i < n; ++i) {
    if (words_[i] & other.words_[i]) {
      return true;
    }
  }
  return false;
}

bool DynBitset::is_subset_of(const DynBitset& other) const {
  size_t n = std::min(words_.size(), other.words_.size());
  for (size_t i = 0; i < n; ++i) {
    if (words_[i] & ~other.words_[i]) {
      return false;
    }
  }
  // Check remaining words in this (if this is wider than other)
  for (size_t i = n; i < words_.size(); ++i) {
    if (words_[i]) {
      return false;
    }
  }
  return true;
}

bool DynBitset::any() const {
  for (uint64_t w : words_) {
    if (w) {
      return true;
    }
  }
  return false;
}

size_t DynBitset::count() const {
  size_t c = 0;
  for (uint64_t w : words_) {
    c += static_cast<size_t>(popcount64(w));
  }
  return c;
}

std::vector<int32_t> DynBitset::to_indices() const {
  std::vector<int32_t> result;
  for (size_t wi = 0; wi < words_.size(); ++wi) {
    uint64_t w = words_[wi];
    int32_t base = static_cast<int32_t>(wi * 64);
    while (w) {
      int32_t bit = ctz64(w);
      result.push_back(base + bit);
      w &= w - 1; // clear lowest set bit
    }
  }
  return result;
}

// --- AncestorIndex ---

AncestorIndex::AncestorIndex(size_t n) : n_(n) {
  ancestors_.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    ancestors_.emplace_back(n);
  }
}

void AncestorIndex::build(const std::vector<std::vector<int32_t>>& deps) {
  if (deps.size() != n_) {
    throw std::invalid_argument(
        "deps size must equal number of nodes passed to constructor");
  }
  for (size_t i = 0; i < n_; ++i) {
    DynBitset& anc = ancestors_[i];
    for (int32_t dep_id : deps[i]) {
      anc.set(static_cast<size_t>(dep_id));
      anc.union_with(ancestors_[static_cast<size_t>(dep_id)]);
    }
  }
}

bool AncestorIndex::ancestors_intersect_ops(
    int32_t node_a,
    int32_t node_b) const {
  // "ops of node_b" is just {node_b} for non-fused nodes
  return ancestors_[static_cast<size_t>(node_a)].test(
      static_cast<size_t>(node_b));
}

bool AncestorIndex::ancestors_disjoint_ops(
    int32_t node_a,
    int32_t node_b) const {
  return !ancestors_intersect_ops(node_a, node_b);
}

DynBitset AncestorIndex::fuse_ancestors(
    const std::vector<int32_t>& node_ids) const {
  DynBitset result(n_);
  for (int32_t id : node_ids) {
    result.union_with(ancestors_[static_cast<size_t>(id)]);
  }
  return result;
}

bool AncestorIndex::would_create_cycle(
    const DynBitset& ops_a,
    const DynBitset& ops_b,
    const DynBitset& ancestors_a,
    const DynBitset& ancestors_b,
    int32_t min_order_a,
    int32_t min_order_b,
    const std::vector<DynBitset>& fused_ops,
    const std::vector<DynBitset>& fused_ancestors,
    const std::vector<int32_t>& fused_max_orders,
    const std::vector<int32_t>& op_to_fused) const {
  int32_t merged_min = std::min(min_order_a, min_order_b);

  // combined_names = ops_a | ops_b
  DynBitset combined_names(n_);
  combined_names.union_with(ops_a);
  combined_names.union_with(ops_b);

  // combined_ancestors = (ancestors_a | ancestors_b) - combined_names
  DynBitset combined_ancestors(n_);
  combined_ancestors.union_with(ancestors_a);
  combined_ancestors.union_with(ancestors_b);
  combined_ancestors.subtract(combined_names);

  // Collect the set of fused node IDs reachable from combined_ancestors
  // by mapping each ancestor op to its fused node ID.
  size_t n_fused = fused_ops.size();

  // visited[fused_id] = true if already processed
  std::vector<bool> visited(n_fused, false);

  // Worklist-based DFS (avoids recursion stack overflow on deep graphs)
  std::vector<int32_t> worklist;

  // Seed the worklist from combined_ancestors
  auto seed_from_bitset = [&](const DynBitset& bits) {
    std::vector<int32_t> indices = bits.to_indices();
    for (int32_t op_id : indices) {
      if (static_cast<size_t>(op_id) < op_to_fused.size()) {
        int32_t fid = op_to_fused[static_cast<size_t>(op_id)];
        if (fid >= 0 && static_cast<size_t>(fid) < n_fused &&
            !visited[static_cast<size_t>(fid)]) {
          visited[static_cast<size_t>(fid)] = true;
          worklist.push_back(fid);
        }
      }
    }
  };

  seed_from_bitset(combined_ancestors);

  while (!worklist.empty()) {
    int32_t fid = worklist.back();
    worklist.pop_back();

    // Early exit: skip fused nodes ordered entirely before the merged min
    if (fused_max_orders[static_cast<size_t>(fid)] < merged_min) {
      continue;
    }

    const DynBitset& f_ops = fused_ops[static_cast<size_t>(fid)];
    const DynBitset& f_ancestors = fused_ancestors[static_cast<size_t>(fid)];

    // Check cycle condition BEFORE the subset skip. A fused node whose
    // ops are entirely within combined_ancestors can still have ancestors
    // that reach back to the candidate pair, creating a cycle.  The Python
    // version (found_path) checks intersects first for exactly this reason.
    if (combined_names.intersects(f_ancestors)) {
      return true;
    }

    // If this fused node's ops are all in combined_ancestors, skip
    if (f_ops.is_subset_of(combined_ancestors)) {
      continue;
    }

    // Recurse: look at f_ancestors - combined_ancestors
    DynBitset diff(n_);
    diff.union_with(f_ancestors);
    diff.subtract(combined_ancestors);

    std::vector<int32_t> diff_indices = diff.to_indices();
    for (int32_t op_id : diff_indices) {
      if (static_cast<size_t>(op_id) < op_to_fused.size()) {
        int32_t next_fid = op_to_fused[static_cast<size_t>(op_id)];
        if (next_fid >= 0 && static_cast<size_t>(next_fid) < n_fused &&
            !visited[static_cast<size_t>(next_fid)]) {
          visited[static_cast<size_t>(next_fid)] = true;
          worklist.push_back(next_fid);
        }
      }
    }
  }

  return false;
}

std::vector<int32_t> AncestorIndex::get_ancestors(int32_t node_id) const {
  return ancestors_[static_cast<size_t>(node_id)].to_indices();
}

const DynBitset& AncestorIndex::get_ancestor_bitset(int32_t node_id) const {
  return ancestors_[static_cast<size_t>(node_id)];
}

} // namespace torch::inductor
