# mypy: allow-untyped-defs
import copy
import itertools
import logging
from collections.abc import Callable
from typing import TYPE_CHECKING

from torch.utils._ordered_set import OrderedSet

from ..utils import get_max_numwarps
from .hints import TRITON_MAX_BLOCK
from .runtime_utils import red_text, triton_config_to_hashable


if TYPE_CHECKING:
    from .triton_compat import triton


log = logging.getLogger(__name__)

# Fields that interact: changing one often shifts the optimum for its neighbors.
# Used by the stale-field-skip optimization to re-check related fields when one
# improves. For example, increasing XBLOCK may change the optimal num_warps.
_RELATED_FIELDS: dict[str, list[str]] = {
    "XBLOCK": ["num_warps", "YBLOCK", "R0_BLOCK"],
    "YBLOCK": ["num_warps", "XBLOCK", "ZBLOCK"],
    "ZBLOCK": ["num_warps", "YBLOCK"],
    "R0_BLOCK": ["num_warps", "XBLOCK", "R1_BLOCK"],
    "R1_BLOCK": ["num_warps", "R0_BLOCK"],
    "BLOCK_M": ["num_warps", "BLOCK_K", "num_stages"],
    "BLOCK_N": ["num_warps", "BLOCK_K", "num_stages"],
    "BLOCK_K": ["num_warps", "BLOCK_M", "BLOCK_N", "num_stages"],
    "num_warps": [
        "XBLOCK",
        "YBLOCK",
        "ZBLOCK",
        "R0_BLOCK",
        "BLOCK_M",
        "BLOCK_N",
        "BLOCK_K",
    ],
    "num_stages": ["BLOCK_M", "BLOCK_N", "BLOCK_K", "num_warps"],
    "NUM_STAGES": ["XBLOCK", "R0_BLOCK", "num_warps"],
    "waves_per_eu": ["num_warps"],
}

# Cross-kernel tuning result cache. Keyed by a tuple of (sorted tunable field
# names present in the config, device capability string). Stores the best config
# found so far so that kernels with identical block structure can skip early
# iterations of coordinate descent.
_TUNING_RESULT_CACHE_MAX = 256
_tuning_result_cache: dict[tuple, "triton.Config"] = {}


def get_field(config, name):
    if name == "num_warps":
        return config.num_warps
    elif name == "num_stages":
        return config.num_stages
    elif name == "waves_per_eu":
        return config.kwargs.get(name, int(8 // config.num_warps))
    else:
        return config.kwargs.get(name, None)


def set_field(config, name, value):
    if name == "num_warps":
        config.num_warps = value
    elif name == "num_stages":
        config.num_stages = value
    else:
        config.kwargs[name] = value


def _make_cache_key(config, tunable_fields, inductor_meta, size_hints=None):
    """Build a cache key from the fields present in config, device, and size hints."""
    present = tuple(
        sorted(f for f in tunable_fields if get_field(config, f) is not None)
    )
    device_cap = inductor_meta.get("device_capability", "")
    # Include size_hints so kernels with different size constraints don't share
    # cached configs that would violate their bounds.
    hints = tuple(sorted(size_hints.items())) if size_hints else ()
    return (present, device_cap, hints)


class CoordescTuner:
    """
    The coordinate descent tuner. Tune one field/coordinate at a time.

    TODO will it be necessary to tune multiple fields simultaneously.


    TODO: what if both increasing and decreasing a field can improve perf.
          i.e., there are multiple local optima..
    """

    def __init__(
        self,
        is_mm=False,
        is_native_matmul=False,
        is_mix_order_reduction=False,
        name="unknown",
        size_hints=None,
        inductor_meta=None,
        frozen_fields=None,
    ):
        self.is_mm = is_mm  # we will tune num_stages for mm

        # Native matmul codegen assumes ZBLOCK=1 always.
        # This is because 3d tl.dot is slow and so we want to tile y and x only.
        # tl.dot also does not support size smaller than 16; we put this restriction.
        self.is_native_matmul = is_native_matmul
        assert not (self.is_mm and self.is_native_matmul)
        self.is_mix_order_reduction = is_mix_order_reduction
        self.cached_benchmark_results = {}
        self.name = name
        self.size_hints = size_hints
        self.inductor_meta = inductor_meta or {}
        self.frozen_fields: OrderedSet[str] = (
            OrderedSet(frozen_fields) if frozen_fields is not None else OrderedSet()
        )

    def get_config_max(self, prefix: str) -> int:
        max_block = TRITON_MAX_BLOCK[prefix.upper()]
        size_hint = self.size_hints.get(prefix) if self.size_hints is not None else None
        return min(max_block, size_hint) if size_hint is not None else max_block

    def get_warpsmax(self):
        # Avoid querying device directly if device properties are populated in inductor_meta
        warp_size = self.inductor_meta.get("warp_size")
        max_threads_per_block = self.inductor_meta.get("max_threads_per_block")
        if warp_size and max_threads_per_block:
            return max_threads_per_block // warp_size
        else:
            return get_max_numwarps()

    def cache_benchmark_result(self, config, timing):
        self.cached_benchmark_results[triton_config_to_hashable(config)] = timing

    def lookup_in_cache(self, config):
        return self.cached_benchmark_results.get(triton_config_to_hashable(config))

    def call_func(self, func, config):
        found = self.lookup_in_cache(config)
        if found is not None:
            log.debug("  CACHED")
            return found
        timing = func(config)
        self.cache_benchmark_result(config, timing)
        return timing

    @property
    def tunable_fields(self):
        out = [
            "XBLOCK",
            "YBLOCK",
            "ZBLOCK",
            # NOTE: we should not tune R0_BLOCK for persistent reduction.
            # We rely on the fact that persistent reduction's triton.Config
            # does not have the R0_BLOCK field to guarantee that.
            "R0_BLOCK",
            "R1_BLOCK",
            # the following 3 are for mm
            "BLOCK_M",
            "BLOCK_N",
            "BLOCK_K",
            "num_warps",
        ]
        if self.is_mm:
            out.append("num_stages")
        if self.inductor_meta.get("is_hip") is True:
            out.append("waves_per_eu")
        if self.is_native_matmul:
            out.append("num_stages")
            out.remove("ZBLOCK")  # ZBLOCK=1 always in native matmul

        if self.is_mix_order_reduction:
            # unlike TritonConfig.num_stages, this one is
            # put in TritonConfig.kwargs["NUM_STAGES"] and is used to
            # control the stage of pipelining of tl.range.
            out.append("NUM_STAGES")

        return [f for f in out if f not in self.frozen_fields]

    def value_too_large(self, name: str, val: int) -> bool:
        block_suffix = "BLOCK"
        if name.endswith(block_suffix):
            prefix = name.strip(block_suffix).lower()
            return val > self.get_config_max(prefix)
        if name == "num_warps":
            return val > self.get_warpsmax()
        if name == "waves_per_eu":
            return val > 8

        return False

    def value_too_small(self, name: str, val: int) -> bool:
        # In native matmul, block size should be >= 16 for tl.dot
        if self.is_native_matmul:
            if name in ["YBLOCK", "XBLOCK", "R0_BLOCK"]:
                return val < 16

        # Break if value becomes 0/neg
        return val <= 0

    def get_neighbour_values(self, name, orig_val, radius=None, include_self=False):
        """
        Get neighbour values in 'radius' steps. The original value is not
        returned as it's own neighbour.
        """
        if radius is None:
            radius = 1
        if name == "NUM_STAGES":
            # we see cases that
            # NUM_STAGES=1 is better than NUM_STAGES=2
            # while NUM_STAGES=1 is worse than NUM_STAGES=3
            radius = max(radius, 2)

        assert radius >= 1

        def update(cur_val, inc=True):
            if name in ["num_stages", "NUM_STAGES"]:
                if inc:
                    return cur_val + 1
                else:
                    return cur_val - 1
            else:
                if inc:
                    return cur_val * 2
                else:
                    return cur_val // 2

        out = []
        # increment loop
        cur_val = orig_val
        for _ in range(radius):
            cur_val = update(cur_val, True)
            if self.value_too_large(name, cur_val):
                break
            out.append(cur_val)

        # decrement loop
        cur_val = orig_val
        for _ in range(radius):
            cur_val = update(cur_val, False)
            if self.value_too_small(name, cur_val):
                break
            out.append(cur_val)

        if include_self:
            out.append(orig_val)
        return out

    @staticmethod
    def has_improvement(baseline, test):
        threshold = 0.001  # 0.1%
        return test is not None and test < baseline * (1 - threshold)

    def is_valid_config(self, config) -> bool:
        if self.is_mix_order_reduction:
            # Mix order reduction has an extra constraint that
            # we should not tune XBLOCK beyond RSPLIT_SIZE
            xblock = config.kwargs["XBLOCK"]
            split_size = config.kwargs["RSPLIT_SIZE"]
            return xblock <= split_size
        return True

    def check_all_tuning_directions(
        self,
        # pyrefly: ignore [missing-attribute]
        func: Callable[["triton.Config"], float],
        best_config,
        best_timing,
        productive_fields=None,
    ):
        """
        Check multi-field combinations. Only fields that showed individual
        improvement (productive_fields) are varied; the rest are held at their
        current value. When the full product would exceed
        coordinate_descent_max_combinations, fall back to pairwise
        combinations of productive fields to keep the search tractable.
        """
        max_combinations = self.inductor_meta.get(
            "coordinate_descent_max_combinations", 32
        )
        radius = self.inductor_meta.get("coordinate_descent_search_radius", 1)

        candidate_values_list = []
        effective_fields = []
        for field in self.tunable_fields:
            old_value = get_field(best_config, field)
            if old_value is None:
                continue
            # Only vary fields that were individually productive (if we have
            # that information). Others are held constant (include_self only).
            if productive_fields is not None and field not in productive_fields:
                continue
            candidate_values = self.get_neighbour_values(
                field,
                old_value,
                radius=radius,
                include_self=True,
            )
            candidate_values_list.append(candidate_values)
            effective_fields.append(field)

        if not effective_fields:
            return False, best_config, best_timing

        # Estimate total combinations from the full product
        total = 1
        for vals in candidate_values_list:
            total *= len(vals)

        if total <= max_combinations:
            # Small enough: evaluate the full product
            choices = itertools.product(*candidate_values_list)
        else:
            # Too large: evaluate pairwise combinations only. For each pair of
            # fields, try their joint product while holding others at current.
            choices = self._pairwise_combinations(
                best_config, effective_fields, candidate_values_list, max_combinations
            )

        improved = False
        evaluated = 0
        for choice in choices:
            if evaluated >= max_combinations:
                break
            assert len(choice) == len(effective_fields)
            candidate_config = copy.deepcopy(best_config)
            for new_val, field in zip(choice, effective_fields):
                set_field(candidate_config, field, new_val)
            if not self.is_valid_config(candidate_config):
                continue
            evaluated += 1
            cmp_res, candidate_timing = self.compare_config(
                func, candidate_config, best_config, best_timing
            )
            if cmp_res:
                improved = True
                best_config = candidate_config
                best_timing = candidate_timing

        return improved, best_config, best_timing

    def _pairwise_combinations(
        self, best_config, effective_fields, candidate_values_list, max_combinations
    ):
        """
        Generate combinations that vary at most two fields at a time while
        keeping all others at their current (best) value. Yields tuples of
        length len(effective_fields).
        """
        n = len(effective_fields)
        current_vals = [get_field(best_config, f) for f in effective_fields]
        seen = set()
        count = 0
        for i in range(n):
            for j in range(i, n):
                for vi in candidate_values_list[i]:
                    vals_j = candidate_values_list[j] if j != i else [vi]
                    for vj in vals_j:
                        combo = list(current_vals)
                        combo[i] = vi
                        combo[j] = vj
                        key = tuple(combo)
                        if key in seen:
                            continue
                        seen.add(key)
                        count += 1
                        if count > max_combinations:
                            return
                        yield key

    def compare_config(self, func, candidate_config, best_config, best_timing):
        """
        Check if candidate_config is better than best_config.

        Return a tuple of (compare_result, candidate_timing).
        compare_result is true iff candidate_config is better.
        """
        log.debug("Try config %s", candidate_config)
        try:
            candidate_timing = self.call_func(func, candidate_config)
        except Exception as e:
            log.debug("Got exception %s", e)  # noqa: G200
            return False, float("inf")

        if self.has_improvement(best_timing, candidate_timing):
            log.debug(
                "Tune from %s %f -> %s %f",
                best_config,
                best_timing,
                candidate_config,
                candidate_timing,
            )

            return True, candidate_timing
        return False, candidate_timing

    def _get_starting_config(self, baseline_config):
        """
        Check the kernel similarity cache for a previously tuned config with
        the same block structure and device. If found, use it as the starting
        point instead of the heuristic baseline -- this lets similar kernels
        skip redundant early iterations.
        """
        tunable_fields = self.tunable_fields
        cache_key = _make_cache_key(
            baseline_config, tunable_fields, self.inductor_meta, self.size_hints
        )
        cached = _tuning_result_cache.get(cache_key)
        if cached is None:
            return baseline_config, cache_key

        # Build a candidate from the cache: take the cached field values but
        # only for fields that exist in the current baseline config.
        candidate = copy.deepcopy(baseline_config)
        usable = False
        for field in tunable_fields:
            cached_val = get_field(cached, field)
            baseline_val = get_field(baseline_config, field)
            if cached_val is not None and baseline_val is not None:
                set_field(candidate, field, cached_val)
                usable = True

        if usable and self.is_valid_config(candidate):
            log.debug(
                "%s: Using cached starting config %s", self.name, candidate
            )
            return candidate, cache_key
        return baseline_config, cache_key

    def autotune(
        self,
        # pyrefly: ignore [missing-attribute]
        func: Callable[["triton.Config"], float],
        # pyrefly: ignore [missing-attribute]
        baseline_config: "triton.Config",
        baseline_timing: float | None = None,
    ) -> "triton.Config":  # pyrefly: ignore  # missing-attribute
        if baseline_timing is None:
            baseline_timing = self.call_func(func, baseline_config)

        log.debug("= Do coordinate descent tuning for %s =", self.name)
        log.debug(
            "%s: Baseline Config %s, baseline timing %f",
            self.name,
            baseline_config,
            baseline_timing,
        )

        best_config = baseline_config
        best_timing = baseline_timing
        tunable_fields = self.tunable_fields

        # (5) Kernel similarity cache: try a previously tuned config as the
        # starting point if one exists for this block structure + device.
        starting_config, cache_key = self._get_starting_config(baseline_config)
        if starting_config is not baseline_config:
            try:
                starting_timing = self.call_func(func, starting_config)
            except Exception:
                starting_timing = float("inf")
            if self.has_improvement(best_timing, starting_timing):
                log.debug(
                    "%s: Cached start config improved %f -> %f",
                    self.name,
                    best_timing,
                    starting_timing,
                )
                best_config = starting_config
                best_timing = starting_timing

        # (1) Configurable iteration limit
        max_iters = self.inductor_meta.get(
            "coordinate_descent_max_iterations", 10
        )

        # (3) Track which fields produced improvement; only re-check
        # productive fields and their neighbors in subsequent rounds.
        productive_fields: set[str] = set(tunable_fields)

        for iteration in range(max_iters):
            round_start_timing = best_timing
            improved = False
            next_productive: set[str] = set()

            for name in tunable_fields:
                # (3) Skip fields that didn't improve and aren't related to
                # one that did, after the first iteration.
                if iteration > 0 and name not in productive_fields:
                    continue

                cur_val = get_field(best_config, name)
                # some kernel don't have R0_BLOCK/YBLOCK/ZBLOCK. So cur_val may be None
                if cur_val is None:
                    continue

                # It's possible that candidate_values is empty.
                # E.g., if XBLOCK is 1 initially and size_hint for x is also 1.
                # We would not try either larger or smaller XBLOCK in this case.
                candidate_values = self.get_neighbour_values(name, cur_val)

                for next_val in candidate_values:
                    candidate_config = copy.deepcopy(best_config)
                    set_field(candidate_config, name, next_val)

                    if not self.is_valid_config(candidate_config):
                        continue
                    cmp_res, candidate_timing = self.compare_config(
                        func, candidate_config, best_config, best_timing
                    )
                    if cmp_res:
                        improved = True
                        best_config, best_timing = candidate_config, candidate_timing
                        next_productive.add(name)
                        # Mark related fields as worth re-checking
                        for related in _RELATED_FIELDS.get(name, ()):
                            next_productive.add(related)

            if not improved:
                # (4) Smarter check_all_directions: only vary productive fields
                if self.inductor_meta.get(
                    "coordinate_descent_check_all_directions"
                ):
                    old_best_timing = best_timing
                    (
                        dir_improved,
                        best_config,
                        best_timing,
                    ) = self.check_all_tuning_directions(
                        func, best_config, best_timing, productive_fields
                    )

                    if dir_improved:
                        msg = red_text(
                            "%s: Coordinate descend tuning found improvement of %.3fx by looking in all directions."
                        )
                        log.debug(
                            msg,
                            self.name,
                            old_best_timing / best_timing if best_timing > 0 else float("inf"),
                        )
                        # Multi-field combo improved: re-check all fields
                        # next round since we don't know which contributed.
                        next_productive = set(tunable_fields)
                    else:
                        break
                else:
                    break

            # (2) Improvement threshold with early stopping: if the round's
            # total improvement is below 0.5%, further rounds are unlikely to
            # be worthwhile given the benchmarking cost.
            if round_start_timing > 0:
                improvement_ratio = (
                    (round_start_timing - best_timing) / round_start_timing
                )
                if improvement_ratio < 0.005:
                    log.debug(
                        "%s: Stopping early, improvement ratio %.4f < 0.005",
                        self.name,
                        improvement_ratio,
                    )
                    break

            # (3) Narrow the set of fields for the next round
            productive_fields = next_productive if next_productive else set()

        log.debug(
            "%s: Improve from %s %f -> %s %f, %.3fx",
            self.name,
            baseline_config,
            baseline_timing,
            best_config,
            best_timing,
            baseline_timing / best_timing if best_timing > 0 else float("inf"),
        )

        # (5) Update the kernel similarity cache with the best result.
        # Evict oldest entries when the cache grows too large.
        if len(_tuning_result_cache) >= _TUNING_RESULT_CACHE_MAX:
            # Remove the oldest quarter to amortize eviction cost.
            for k in list(itertools.islice(_tuning_result_cache, _TUNING_RESULT_CACHE_MAX // 4)):
                del _tuning_result_cache[k]
        _tuning_result_cache[cache_key] = copy.deepcopy(best_config)

        return best_config

    @staticmethod
    def autotune_single_field(fn, init_val, min_val=None, max_val=None):
        """
        fn is a function that takes the field value and returns the benchmarking result
        init_val is the starting point of autotuning.

        Should work well for parabola like curve. Here is a real example
        for split-size of mix-order-reduction: https://github.com/pytorch/pytorch/pull/166461
        """
        cache = {}

        def _bench(val):
            if val not in cache:
                cache[val] = fn(val)
                # print(f"split size {val} -> {cache[val]:.3f} ms")
            return cache[val]

        if min_val is None:
            min_val = 1
        if max_val is None:
            max_val = 2**30  # some arbitrary large value

        best_val = init_val
        improved = True
        while improved:
            improved = False
            candlist = [best_val // 2, best_val * 2]
            for cand in candlist:
                cand = max(cand, min_val)
                cand = min(cand, max_val)

                if _bench(cand) < _bench(best_val):
                    best_val = cand
                    improved = True

        return best_val
