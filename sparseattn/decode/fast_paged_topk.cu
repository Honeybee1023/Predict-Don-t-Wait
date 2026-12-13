// Hopper (sm_90a) Fast Paged Top-K v4.0 (`sparseattn/decode/fast_paged_topk.cu`).
//
// First-principles upgrades over v3.2:
//  1. 4x `float4` Unrolled Prefetch + Hardware `__syncthreads_or` Empty-Tile Skip:
//     - Issues 4 back-to-back 128-bit `float4` loads (4,096 floats/CTA step, 4x MLP) before any
//       shared-memory atomic or barrier.
//     - During Pass-0 compaction (`< 1%` hit density at 128K), `if (!__syncthreads_or(any != 0))`
//       skips empty 4,096-token tiles and 1,024-token sub-tiles in 1 hardware barrier instruction,
//       eliminating >90% of warp prefix-sums and `__syncthreads()` stalls while compacting hits
//       directly from registers in strictly ascending index order.
//  2. Full `{1, 2, 4, 8, 16}` CTA-per-Row Specialization (including Zero-`cluster.sync()` `cb=1`):
//     - At medium/high row counts (`B_local * 8 >= 32`, e.g. `B_local=6 -> 48` rows), `cb=1` (zero
//       cross-SM GPC cluster barriers!) or `cb=2` (`96` CTAs = 1 single wave on 132 H200 SMs!)
//       eliminates multi-wave GPC cluster scheduling stalls that previously throttled `cb in {8,16}`.
//  3. Single-CTA 16-Register Hier Fine Selector (`4096 -> 1024`, `2.6 KB` SMEM).

#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cub/block/block_scan.cuh>
#include <stdint.h>

namespace cg = cooperative_groups;
using Scan256 = cub::BlockScan<unsigned int, 256>;

static constexpr int RADIX_BINS = 2048;
static constexpr int FLAT_COMPACT_CAP = 2048;

__device__ __forceinline__ unsigned int ordered_fp32(float x) {
    if (x == 0.0f) x = 0.0f;
    unsigned int u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ void load_ordered_vec4(
    const float* __restrict__ row_ptr,
    int base_idx,
    int row_end,
    unsigned int out_v[4],
    bool out_valid[4]
) {
    if (base_idx + 3 < row_end && ((((uintptr_t)(row_ptr + base_idx)) & 15u) == 0u)) {
        float4 vec = __ldg(reinterpret_cast<const float4*>(row_ptr + base_idx));
        out_v[0] = ordered_fp32(vec.x);
        out_v[1] = ordered_fp32(vec.y);
        out_v[2] = ordered_fp32(vec.z);
        out_v[3] = ordered_fp32(vec.w);
        out_valid[0] = true;
        out_valid[1] = true;
        out_valid[2] = true;
        out_valid[3] = true;
    } else {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int idx = base_idx + c;
            bool ok = idx < row_end;
            out_valid[c] = ok;
            out_v[c] = ok ? ordered_fp32(__ldg(row_ptr + idx)) : 0u;
        }
    }
}

template <typename IdxT>
__device__ __forceinline__ int lower_bound_sorted(const IdxT* arr, int len, IdxT val) {
    int lo = 0, hi = len;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (arr[mid] < val) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

template <int CLUSTER_BLOCKS>
__device__ __forceinline__ void group_sync() {
    if constexpr (CLUSTER_BLOCKS == 1) {
        __syncthreads();
    } else {
        cg::this_cluster().sync();
    }
}

template <int CLUSTER_BLOCKS>
__device__ __forceinline__ unsigned int* map_rank_smem(unsigned int* ptr, int target_rank) {
    if constexpr (CLUSTER_BLOCKS == 1) {
        (void)target_rank;
        return ptr;
    } else {
        return cg::this_cluster().map_shared_rank(ptr, target_rank);
    }
}

template <int CLUSTER_BLOCKS, int NBINS>
__device__ __forceinline__ void reduce_and_select_radix(
    int rank,
    unsigned int* hist,
    unsigned int* state,
    typename Scan256::TempStorage& scan_temp,
    unsigned int old_prefix,
    int shift
) {
    const int t = threadIdx.x;
    if constexpr (CLUSTER_BLOCKS == 1) {
        __syncthreads();
        unsigned int cnt[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int desc_idx = t * 8 + i;
            cnt[i] = (desc_idx < NBINS) ? hist[(NBINS - 1) - desc_idx] : 0u;
        }
        const unsigned int rem = state[1];
        unsigned int cum[8];
        Scan256(scan_temp).InclusiveSum(cnt, cum);
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int desc_idx = t * 8 + i;
            if (desc_idx < NBINS) {
                unsigned int c = cnt[i];
                unsigned int cu = cum[i];
                if (cu >= rem && (cu - c) < rem) {
                    state[0] = old_prefix | ((unsigned int)((NBINS - 1) - desc_idx) << shift);
                    state[1] = rem - (cu - c);
                }
            }
        }
        __syncthreads();
    } else {
        cg::cluster_group cluster = cg::this_cluster();
        cluster.sync();
        if (rank != 0) {
            unsigned int* dst_hist0 = cluster.map_shared_rank(hist, 0);
            #pragma unroll
            for (int i = 0; i < (NBINS / 256); ++i) {
                int idx = t + i * 256;
                unsigned int c = hist[idx];
                if (c > 0u) {
                    atomicAdd(dst_hist0 + idx, c);
                }
            }
        }
        cluster.sync();
        if (rank == 0) {
            unsigned int cnt[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int desc_idx = t * 8 + i;
                cnt[i] = (desc_idx < NBINS) ? hist[(NBINS - 1) - desc_idx] : 0u;
            }
            const unsigned int rem = state[1];
            unsigned int cum[8];
            Scan256(scan_temp).InclusiveSum(cnt, cum);
            __syncthreads();
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int desc_idx = t * 8 + i;
                if (desc_idx < NBINS) {
                    unsigned int c = cnt[i];
                    unsigned int cu = cum[i];
                    if (cu >= rem && (cu - c) < rem) {
                        state[0] = old_prefix | ((unsigned int)((NBINS - 1) - desc_idx) << shift);
                        state[1] = rem - (cum[i] - c);
                    }
                }
            }
        }
        cluster.sync();
    }
}

static constexpr unsigned int ZERO_ZOOM_BIN = 1024u;

// v6.3 Symmetric Signed Zoomed-Exponent 2048-bin monotonic map on `u = ordered_fp32(x)`:
//  - `zb == 1024u` iff `u == 0x80000000u` (exact `0.0f` / `-0.0f`), enabling O(K) exact zero-floor fast path!
//  - `zb in [31u, 1022u]` (`992` bins): 1-to-1 with `q14 = u >> 18` (`3616..4607`) on `(-65536.0f, -3.0517578e-5f]`.
//  - `zb == 1023u`: tiny strictly negative floats `(-3.0517578e-5f, 0.0f)`.
//  - `zb == 1025u`: tiny strictly positive floats `(0.0f, +3.0517578e-5f)`.
//  - `zb in [1026u, 2017u]` (`992` bins): 1-to-1 with `q14 = u >> 18` (`11776..12767`) on `[+3.0517578e-5f, +65536.0f)`.
__device__ __forceinline__ unsigned int zoom_bin2048(unsigned int u) {
    if (u == 0x80000000u) {
        return ZERO_ZOOM_BIN;            // exact +0.0f / -0.0f ONLY (1024u)
    }
    unsigned int q = u >> 18;            // 0 .. 16383 (top 14 bits of ordered_fp32)
    if (q >= 11776u && q < 12768u) {
        return 1026u + (q - 11776u);     // bins 1026 .. 2017 (positive zoomed, 1-to-1 with `q`)
    }
    if (q >= 3616u && q < 4608u) {
        return 31u + (q - 3616u);        // bins 31 .. 1022 (negative zoomed, 1-to-1 with `q`)
    }
    if (q < 3616u) {
        return q >> 7;                   // bins 0 .. 28 (<= -65536.0f, -inf -> 0u)
    }
    if (q < 8192u) {
        return 1023u;                    // tiny strictly negative (-2^-15, 0)
    }
    if (q < 11776u) {
        return 1025u;                    // tiny strictly positive (0, +2^-15)
    }
    return 2018u + ((q - 12768u) >> 7);  // bins 2018 .. 2046 ([+65536.0f, +inf])
}

// Exact O(K) ReLU-Zero Floor Merger when `b0 == ZERO_ZOOM_BIN` (`threshold == 0x80000000u`, `total_gt < k`):
// `sure_idx[0 .. sure_len - 1]` on each CTA `rank` already holds ALL strictly positive (`v > 0x80000000u`)
// indices in `[begin, row_end)` sorted ascending, with `state[3] = sure_len` synced across the cluster.
template <int CLUSTER_BLOCKS, bool WRITE_PAGED_I32>
__device__ __forceinline__ void emit_exact_zero_threshold_topk(
    int rank,
    int row,
    int b_idx,
    int g_idx,
    int groups,
    int kv_capacity,
    int n,
    int k,
    int begin,
    int row_end,
    int sure_len,
    const float* __restrict__ row_ptr,
    const unsigned int* sure_idx,
    unsigned int* chosen_idx,
    unsigned int* state,
    typename Scan256::TempStorage& scan_temp,
    int* __restrict__ paged_indices_out,
    long long* __restrict__ ids_i64_out
) {
    const int t = threadIdx.x;
    unsigned int total_gt = 0u;
    unsigned int before_gt = 0u;
    if constexpr (CLUSTER_BLOCKS == 1) {
        total_gt = state[3];
    } else {
        #pragma unroll
        for (int b = 0; b < CLUSTER_BLOCKS; ++b) {
            unsigned int b_gt = map_rank_smem<CLUSTER_BLOCKS>(state, b)[3];
            total_gt += b_gt;
            if (b < rank) {
                before_gt += b_gt;
            }
        }
    }
    const unsigned int rem_zero = ((unsigned int)k > total_gt) ? ((unsigned int)k - total_gt) : 0u;

    if (t == 0) state[4] = 0u;
    __syncthreads();
    for (int scan_base = 0; scan_base < n; scan_base += 1024) {
        unsigned int prev_z = state[4];
        if (prev_z >= rem_zero) {
            break;
        }
        int idx0 = scan_base + (t << 2);
        unsigned int v[4];
        bool ok[4];
        load_ordered_vec4(row_ptr, idx0, n, v, ok);
        unsigned int z_mask = 0u;
        unsigned int z_cnt = 0u;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (ok[c] && v[c] == 0x80000000u) {
                z_mask |= (1u << c);
                ++z_cnt;
            }
        }
        if (!__syncthreads_or(z_cnt != 0u)) {
            continue;
        }
        unsigned int z_exc, z_tot;
        Scan256(scan_temp).ExclusiveSum(z_cnt, z_exc, z_tot);
        __syncthreads();
        unsigned int cur_z = prev_z + z_exc;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (z_mask & (1u << c)) {
                if (cur_z < rem_zero) {
                    chosen_idx[cur_z] = (unsigned int)(idx0 + c);
                }
                ++cur_z;
            }
        }
        if (t == 0) {
            state[4] = prev_z + z_tot;
        }
        __syncthreads();
    }

    const int nb = (int)((state[4] < rem_zero) ? state[4] : rem_zero);
    const int na = sure_len;
    const int batch_page_base = b_idx * kv_capacity;

    for (int i = t; i < na; i += 256) {
        unsigned int pos_val = sure_idx[i];
        int rank_b = lower_bound_sorted<unsigned int>(chosen_idx, nb, pos_val);
        unsigned int dst = before_gt + (unsigned int)(i + rank_b);
        if (dst < (unsigned int)k) {
            if constexpr (WRITE_PAGED_I32) {
                paged_indices_out[row * k + dst] = (batch_page_base + (int)pos_val) * groups + g_idx;
            }
            if (ids_i64_out != nullptr) {
                ids_i64_out[(size_t)row * (size_t)k + dst] = (long long)pos_val;
            }
        }
    }
    for (int j = t; j < nb; j += 256) {
        unsigned int pos_val = chosen_idx[j];
        if ((int)pos_val >= begin && (int)pos_val < row_end) {
            int rank_a = lower_bound_sorted<unsigned int>(sure_idx, na, pos_val);
            unsigned int dst = before_gt + (unsigned int)(j + rank_a);
            if (dst < (unsigned int)k) {
                if constexpr (WRITE_PAGED_I32) {
                    paged_indices_out[row * k + dst] = (batch_page_base + (int)pos_val) * groups + g_idx;
                }
                if (ids_i64_out != nullptr) {
                    ids_i64_out[(size_t)row * (size_t)k + dst] = (long long)pos_val;
                }
            }
        }
    }
    group_sync<CLUSTER_BLOCKS>();
}

template <int CLUSTER_BLOCKS>
__device__ __forceinline__ void refine_zoom_threshold(
    int rank,
    unsigned int b0,
    bool any_overflow,
    int cand_len,
    const unsigned int* cand_val,
    const float* __restrict__ row_ptr,
    int begin,
    int row_end,
    int active_tile,
    unsigned int* hist,
    unsigned int* state,
    typename Scan256::TempStorage& scan_temp
) {
    const int t = threadIdx.x;
    const int lane = t & 31;

    const bool is_pos_zoom = (b0 >= 1026u && b0 <= 2017u);
    const bool is_neg_zoom = (b0 >= 31u && b0 <= 1022u);
    if (is_pos_zoom || is_neg_zoom) {
        // Fast path (`(-65536, -3.05e-5]` AND `[+3.05e-5, +65536)`): top 14 bits `q0` are exact -> 9 + 9 = 18 bits left!
        const unsigned int q0 = is_pos_zoom ? ((b0 - 1026u) + 11776u) : ((b0 - 31u) + 3616u);
        const unsigned int prefix14 = q0 << 18;

        // Pass 1 (bits 17..9, 512 bins)
        #pragma unroll
        for (int i = 0; i < 2; ++i) hist[t + i * 256] = 0u;
        __syncthreads();
        if (!any_overflow) {
            for (int j = t; j < cand_len; j += 256) {
                atomicAdd(hist + ((cand_val[j] >> 9) & 511u), 1u);
            }
        } else {
            for (int base = 0; base < active_tile; base += 1024) {
                int idx0 = begin + base + (t << 2);
                unsigned int v[4];
                bool ok[4];
                load_ordered_vec4(row_ptr, idx0, row_end, v, ok);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (ok[c] && ((v[c] >> 18) == q0)) {
                        atomicAdd(hist + ((v[c] >> 9) & 511u), 1u);
                    }
                }
            }
        }
        reduce_and_select_radix<CLUSTER_BLOCKS, 512>(rank, hist, state, scan_temp, prefix14, 9);

        // Pass 2 (bits 8..0, 512 bins)
        const unsigned int prefix23 = *map_rank_smem<CLUSTER_BLOCKS>(state, 0);
        #pragma unroll
        for (int i = 0; i < 2; ++i) hist[t + i * 256] = 0u;
        __syncthreads();
        if (!any_overflow) {
            for (int j = t; j < cand_len; j += 256) {
                unsigned int v = cand_val[j];
                if ((v & 0xfffffe00u) == prefix23) {
                    atomicAdd(hist + (v & 511u), 1u);
                }
            }
        } else {
            for (int base = 0; base < active_tile; base += 1024) {
                int idx0 = begin + base + (t << 2);
                unsigned int v[4];
                bool ok[4];
                load_ordered_vec4(row_ptr, idx0, row_end, v, ok);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (ok[c] && ((v[c] & 0xfffffe00u) == prefix23)) {
                        atomicAdd(hist + (v[c] & 511u), 1u);
                    }
                }
            }
        }
        reduce_and_select_radix<CLUSTER_BLOCKS, 512>(rank, hist, state, scan_temp, prefix23, 0);
    } else {
        // Edge bins (`< 3.05e-5f` or `>= 65536.0f`): exact 11 + 11 + 10 = 32-bit refinement on `zoom_bin2048 == b0`
        #pragma unroll
        for (int i = 0; i < 8; ++i) hist[t + i * 256] = 0u;
        __syncthreads();
        if (!any_overflow) {
            for (int j = t; j < cand_len; j += 256) {
                atomicAdd(hist + (cand_val[j] >> 21), 1u);
            }
        } else {
            unsigned int zero_c1 = 0u;
            for (int base = 0; base < active_tile; base += 1024) {
                int idx0 = begin + base + (t << 2);
                unsigned int v[4];
                bool ok[4];
                load_ordered_vec4(row_ptr, idx0, row_end, v, ok);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (ok[c] && (zoom_bin2048(v[c]) == b0)) {
                        if (v[c] == 0x80000000u) ++zero_c1;
                        else atomicAdd(hist + (v[c] >> 21), 1u);
                    }
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) zero_c1 += __shfl_down_sync(0xffffffffu, zero_c1, off);
            if (lane == 0 && zero_c1 > 0u) atomicAdd(hist + 0x400u, zero_c1);
        }
        reduce_and_select_radix<CLUSTER_BLOCKS, 2048>(rank, hist, state, scan_temp, 0u, 21);

        unsigned int prefix11 = *map_rank_smem<CLUSTER_BLOCKS>(state, 0);
        #pragma unroll
        for (int i = 0; i < 8; ++i) hist[t + i * 256] = 0u;
        __syncthreads();
        if (!any_overflow) {
            for (int j = t; j < cand_len; j += 256) {
                unsigned int v = cand_val[j];
                if ((v & 0xffe00000u) == prefix11) {
                    atomicAdd(hist + ((v >> 10) & 2047u), 1u);
                }
            }
        } else {
            unsigned int zero_c2 = 0u;
            for (int base = 0; base < active_tile; base += 1024) {
                int idx0 = begin + base + (t << 2);
                unsigned int v[4];
                bool ok[4];
                load_ordered_vec4(row_ptr, idx0, row_end, v, ok);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (ok[c] && (zoom_bin2048(v[c]) == b0) && ((v[c] & 0xffe00000u) == prefix11)) {
                        if (v[c] == 0x80000000u) ++zero_c2;
                        else atomicAdd(hist + ((v[c] >> 10) & 2047u), 1u);
                    }
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) zero_c2 += __shfl_down_sync(0xffffffffu, zero_c2, off);
            if (lane == 0 && zero_c2 > 0u) atomicAdd(hist + 0u, zero_c2);
        }
        reduce_and_select_radix<CLUSTER_BLOCKS, 2048>(rank, hist, state, scan_temp, prefix11, 10);

        unsigned int prefix22 = *map_rank_smem<CLUSTER_BLOCKS>(state, 0);
        #pragma unroll
        for (int i = 0; i < 4; ++i) hist[t + i * 256] = 0u;
        __syncthreads();
        if (!any_overflow) {
            for (int j = t; j < cand_len; j += 256) {
                unsigned int v = cand_val[j];
                if ((v & 0xfffffc00u) == prefix22) {
                    atomicAdd(hist + (v & 1023u), 1u);
                }
            }
        } else {
            unsigned int zero_c3 = 0u;
            for (int base = 0; base < active_tile; base += 1024) {
                int idx0 = begin + base + (t << 2);
                unsigned int v[4];
                bool ok[4];
                load_ordered_vec4(row_ptr, idx0, row_end, v, ok);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (ok[c] && (zoom_bin2048(v[c]) == b0) && ((v[c] & 0xfffffc00u) == prefix22)) {
                        if (v[c] == 0x80000000u) ++zero_c3;
                        else atomicAdd(hist + (v[c] & 1023u), 1u);
                    }
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) zero_c3 += __shfl_down_sync(0xffffffffu, zero_c3, off);
            if (lane == 0 && zero_c3 > 0u) atomicAdd(hist + 0u, zero_c3);
        }
        reduce_and_select_radix<CLUSTER_BLOCKS, 1024>(rank, hist, state, scan_temp, prefix22, 0);
    }
}

template <int CLUSTER_BLOCKS, int MAX_K, bool WRITE_PAGED_I32>
__device__ __forceinline__ void fast_topk_core_body(
    const float* __restrict__ scores,
    const long long* __restrict__ positions,
    int* __restrict__ paged_indices_out,
    long long* __restrict__ ids_i64_out,
    int groups,
    int score_stride,
    int default_n,
    int k,
    int kv_capacity
) {
    int rank = 0;
    if constexpr (CLUSTER_BLOCKS > 1) {
        rank = cg::this_cluster().block_rank();
    }
    const int row = blockIdx.x / CLUSTER_BLOCKS;
    const int b_idx = row / groups;
    const int g_idx = row % groups;
    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;

    int n = positions ? ((int)positions[b_idx] + 1) : default_n;
    if (n > score_stride) n = score_stride;
    if (k > n) k = n;

    const int total_vec4 = (n + 3) >> 2;
    const int tile_vec4 = (((total_vec4 + CLUSTER_BLOCKS - 1) / CLUSTER_BLOCKS) + 255) & ~255;
    const int tile = tile_vec4 << 2;
    const int begin = rank * tile;
    const int row_end = (begin + tile < n) ? (begin + tile) : n;
    const int active_tile = (row_end > begin) ? (row_end - begin) : 0;
    const float* __restrict__ row_ptr = scores + (size_t)row * (size_t)score_stride;

    extern __shared__ unsigned int smem[];
    unsigned int* hist = smem;
    unsigned int* state = hist + RADIX_BINS;
    unsigned int* warp_totals = state + 8;
    unsigned int* warp_bases = warp_totals + 8;
    unsigned int* sure_idx = warp_bases + 8;
    unsigned int* cand_val = sure_idx + MAX_K;
    unsigned int* cand_idx = cand_val + FLAT_COMPACT_CAP;
    unsigned int* chosen_idx = cand_idx + FLAT_COMPACT_CAP;
    __shared__ typename Scan256::TempStorage scan_temp;

    #pragma unroll
    for (int i = 0; i < 8; ++i) hist[t + i * 256] = 0u;
    if (t < 8) state[t] = 0u;
    if (t == 0) state[1] = (unsigned int)k;
    __syncthreads();

    // Pass 0 (v6.1 Zoomed-Exponent 2048-bin histogram with 4x float4 prefetch & zero-conflict direct SMEM atomicAdd)
    unsigned int zero_cnt0 = 0u;
    unsigned int neg_cnt0 = 0u;
    for (int base = 0; base < active_tile; base += 4096) {
        unsigned int v[4][4];
        bool ok[4][4];
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            load_ordered_vec4(row_ptr, begin + base + s * 1024 + (t << 2), row_end, v[s], ok[s]);
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (ok[s][c]) {
                    unsigned int zb = zoom_bin2048(v[s][c]);
                    if (zb == ZERO_ZOOM_BIN) {
                        ++zero_cnt0;
                    } else if (zb == 0u) {
                        ++neg_cnt0;
                    } else {
                        atomicAdd(hist + zb, 1u);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        zero_cnt0 += __shfl_down_sync(0xffffffffu, zero_cnt0, off);
        neg_cnt0 += __shfl_down_sync(0xffffffffu, neg_cnt0, off);
    }
    if (lane == 0) {
        if (zero_cnt0 > 0u) atomicAdd(hist + ZERO_ZOOM_BIN, zero_cnt0);
        if (neg_cnt0 > 0u) atomicAdd(hist + 0u, neg_cnt0);
    }

    reduce_and_select_radix<CLUSTER_BLOCKS, 2048>(rank, hist, state, scan_temp, 0u, 0);
    const unsigned int b0 = *map_rank_smem<CLUSTER_BLOCKS>(state, 0);

    // v6.3 ReLU-Zero Exact Fast Path (`b0 == ZERO_ZOOM_BIN` => `threshold == 0x80000000u`, `< k` strictly positive scores)
    if (b0 == ZERO_ZOOM_BIN) {
        const unsigned int low_m = (1u << lane) - 1u;
        if (t == 0) state[3] = 0u;
        __syncthreads();
        for (int base = 0; base < active_tile; base += 4096) {
            unsigned int v[4][4];
            bool ok[4][4];
            unsigned int pos_cnt[4];
            unsigned int any_pos = 0u;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                load_ordered_vec4(row_ptr, begin + base + s * 1024 + (t << 2), row_end, v[s], ok[s]);
            }
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                unsigned int pc = 0u;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (ok[s][c] && v[s][c] > 0x80000000u) ++pc;
                }
                pos_cnt[s] = pc;
                any_pos |= pc;
            }
            if (!__syncthreads_or(any_pos != 0u)) {
                continue;
            }
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                unsigned int pc = pos_cnt[s];
                if (!__syncthreads_or(pc != 0u)) {
                    continue;
                }
                unsigned int inc = pc;
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    unsigned int up = __shfl_up_sync(0xffffffffu, inc, off);
                    if (lane >= off) inc += up;
                }
                unsigned int exc = inc - pc;
                if (lane == 31) warp_totals[warp] = inc;
                __syncthreads();
                if (warp == 0) {
                    unsigned int wt = (lane < 8) ? warp_totals[lane] : 0u;
                    unsigned int winc = wt;
                    #pragma unroll
                    for (int off = 1; off < 8; off <<= 1) {
                        unsigned int up = __shfl_up_sync(0xffffffffu, winc, off);
                        if (lane >= off) winc += up;
                    }
                    unsigned int prev_gt = state[3];
                    if (lane < 8) warp_bases[lane] = prev_gt + (winc - wt);
                    if (lane == 7) state[3] = prev_gt + winc;
                }
                __syncthreads();
                unsigned int s_dst = warp_bases[warp] + exc;
                int idx0 = begin + base + s * 1024 + (t << 2);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (ok[s][c] && v[s][c] > 0x80000000u) {
                        if (s_dst < (unsigned int)MAX_K) {
                            sure_idx[s_dst] = (unsigned int)(idx0 + c);
                        }
                        ++s_dst;
                    }
                }
                __syncthreads();
            }
        }
        (void)low_m;
        group_sync<CLUSTER_BLOCKS>();
        emit_exact_zero_threshold_topk<CLUSTER_BLOCKS, WRITE_PAGED_I32>(
            rank, row, b_idx, g_idx, groups, kv_capacity, n, k,
            begin, row_end, (int)state[3], row_ptr, sure_idx, chosen_idx,
            state, scan_temp, paged_indices_out, ids_i64_out
        );
        return;
    }

    // Ordered Pass-0 Compaction with 4x `float4` prefetch + `__syncthreads_or` empty-tile skip!
    if (t == 0) state[2] = 0u;
    __syncthreads();

    for (int base = 0; base < active_tile; base += 4096) {
        unsigned int v[4][4];
        unsigned int zb[4][4];
        bool ok[4][4];
        unsigned int sub_packed[4];
        unsigned int any_4k = 0u;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            load_ordered_vec4(row_ptr, begin + base + s * 1024 + (t << 2), row_end, v[s], ok[s]);
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            unsigned int s_cnt = 0u, c_cnt = 0u;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                unsigned int bin = ok[s][c] ? zoom_bin2048(v[s][c]) : 0u;
                zb[s][c] = bin;
                if (ok[s][c] && bin >= b0) {
                    if (bin > b0) ++s_cnt;
                    else ++c_cnt;
                }
            }
            sub_packed[s] = (s_cnt << 16) | c_cnt;
            any_4k |= sub_packed[s];
        }

        // Skip entire 4,096-element tile in 1 cycle when no element reaches `b0`!
        if (!__syncthreads_or(any_4k != 0u)) {
            continue;
        }

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            unsigned int packed = sub_packed[s];
            if (!__syncthreads_or(packed != 0u)) {
                continue;
            }
            unsigned int inc = packed;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                unsigned int up = __shfl_up_sync(0xffffffffu, inc, off);
                if (lane >= off) inc += up;
            }
            unsigned int exc = inc - packed;
            if (lane == 31) warp_totals[warp] = inc;
            __syncthreads();

            if (warp == 0) {
                unsigned int wt = (lane < 8) ? warp_totals[lane] : 0u;
                unsigned int winc = wt;
                #pragma unroll
                for (int off = 1; off < 8; off <<= 1) {
                    unsigned int up = __shfl_up_sync(0xffffffffu, winc, off);
                    if (lane >= off) winc += up;
                }
                unsigned int prev = state[2];
                unsigned int clamped_prev = ((prev & 0xffffu) > (unsigned int)FLAT_COMPACT_CAP)
                    ? ((prev & 0xffff0000u) | ((unsigned int)FLAT_COMPACT_CAP + 1u))
                    : prev;
                if (lane < 8) warp_bases[lane] = clamped_prev + (winc - wt);
                if (lane == 7) state[2] = clamped_prev + winc;
            }
            __syncthreads();

            unsigned int my_base = warp_bases[warp] + exc;
            unsigned int s_dst = my_base >> 16;
            unsigned int c_dst = my_base & 0xffffu;
            int idx0 = begin + base + s * 1024 + (t << 2);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                unsigned int bin = zb[s][c];
                if (ok[s][c] && bin > b0) {
                    if (s_dst < (unsigned int)MAX_K) {
                        sure_idx[s_dst] = (unsigned int)(idx0 + c);
                    }
                    ++s_dst;
                } else if (ok[s][c] && bin == b0) {
                    if (c_dst < (unsigned int)FLAT_COMPACT_CAP) {
                        cand_val[c_dst] = v[s][c];
                        cand_idx[c_dst] = (unsigned int)(idx0 + c);
                    }
                    ++c_dst;
                }
            }
            __syncthreads();
        }
    }
    group_sync<CLUSTER_BLOCKS>();

    bool any_overflow = false;
    if constexpr (CLUSTER_BLOCKS == 1) {
        any_overflow = (state[2] & 0xffffu) > (unsigned int)FLAT_COMPACT_CAP;
    } else {
        #pragma unroll
        for (int b = 0; b < CLUSTER_BLOCKS; ++b) {
            if ((map_rank_smem<CLUSTER_BLOCKS>(state, b)[2] & 0xffffu) > (unsigned int)FLAT_COMPACT_CAP) {
                any_overflow = true;
            }
        }
    }

    const int sure_len = (int)(state[2] >> 16);
    const int cand_len = (int)(state[2] & 0xffffu);

    refine_zoom_threshold<CLUSTER_BLOCKS>(
        rank, b0, any_overflow, cand_len, cand_val,
        row_ptr, begin, row_end, active_tile,
        hist, state, scan_temp
    );

    const unsigned int threshold = *map_rank_smem<CLUSTER_BLOCKS>(state, 0);

    if (!any_overflow) {
        unsigned int my_gt = 0u, my_eq = 0u;
        for (int j = t; j < cand_len; j += 256) {
            unsigned int v = cand_val[j];
            if (v > threshold) ++my_gt;
            else if (v == threshold) ++my_eq;
        }
        unsigned int dummy_exc, block_ge_sum;
        Scan256(scan_temp).ExclusiveSum((my_gt << 16) | my_eq, dummy_exc, block_ge_sum);
        if (t == 0) {
            state[3] = (((unsigned int)sure_len + (block_ge_sum >> 16)) << 16) | (block_ge_sum & 0xffffu);
            state[4] = 0u;
            state[5] = 0u;
        }
        group_sync<CLUSTER_BLOCKS>();

        unsigned int total_gt = 0u, before_gt = 0u, before_eq = 0u;
        if constexpr (CLUSTER_BLOCKS == 1) {
            total_gt = state[3] >> 16;
        } else {
            #pragma unroll
            for (int b = 0; b < CLUSTER_BLOCKS; ++b) {
                unsigned int cnts = map_rank_smem<CLUSTER_BLOCKS>(state, b)[3];
                total_gt += cnts >> 16;
                if (b < rank) {
                    before_gt += cnts >> 16;
                    before_eq += cnts & 0xffffu;
                }
            }
        }
        const unsigned int eq_budget_global = ((unsigned int)k > total_gt) ? ((unsigned int)k - total_gt) : 0u;
        const unsigned int block_eq_quota = (before_eq < eq_budget_global) ? (eq_budget_global - before_eq) : 0u;

        for (int base = 0; base < cand_len; base += 256) {
            unsigned int prev_eq = state[4];
            unsigned int prev_chosen = state[5];

            int j = base + t;
            bool valid = j < cand_len;
            unsigned int v = valid ? cand_val[j] : 0u;
            bool is_gt = valid && (v > threshold);
            bool is_eq = valid && (v == threshold);

            unsigned int eq_exc, eq_tot;
            Scan256(scan_temp).ExclusiveSum(is_eq ? 1u : 0u, eq_exc, eq_tot);
            __syncthreads();
            bool take = is_gt || (is_eq && (prev_eq + eq_exc < block_eq_quota));

            unsigned int take_exc, take_tot;
            Scan256(scan_temp).ExclusiveSum(take ? 1u : 0u, take_exc, take_tot);
            __syncthreads();
            if (take && (prev_chosen + take_exc < (unsigned int)MAX_K)) {
                chosen_idx[prev_chosen + take_exc] = cand_idx[j];
            }
            if (t == 0) {
                state[4] = prev_eq + eq_tot;
                state[5] = prev_chosen + take_tot;
            }
            __syncthreads();
        }

        const int nb = (int)state[5];
        const int na = sure_len;
        const unsigned int eq_taken_before = (before_eq < eq_budget_global) ? before_eq : eq_budget_global;
        const unsigned int block_out_base = before_gt + eq_taken_before;
        const int batch_page_base = b_idx * kv_capacity;

        for (int i = t; i < na; i += 256) {
            unsigned int pos_val = sure_idx[i];
            int rank_b = lower_bound_sorted<unsigned int>(chosen_idx, nb, pos_val);
            unsigned int dst = block_out_base + (unsigned int)(i + rank_b);
            if (dst < (unsigned int)k) {
                if constexpr (WRITE_PAGED_I32) {
                    paged_indices_out[row * k + dst] = (batch_page_base + (int)pos_val) * groups + g_idx;
                }
                if (ids_i64_out != nullptr) {
                    ids_i64_out[(size_t)row * (size_t)k + dst] = (long long)pos_val;
                }
            }
        }
        for (int j = t; j < nb; j += 256) {
            unsigned int pos_val = chosen_idx[j];
            int rank_a = lower_bound_sorted<unsigned int>(sure_idx, na, pos_val);
            unsigned int dst = block_out_base + (unsigned int)(j + rank_a);
            if (dst < (unsigned int)k) {
                if constexpr (WRITE_PAGED_I32) {
                    paged_indices_out[row * k + dst] = (batch_page_base + (int)pos_val) * groups + g_idx;
                }
                if (ids_i64_out != nullptr) {
                    ids_i64_out[(size_t)row * (size_t)k + dst] = (long long)pos_val;
                }
            }
        }
    } else {
        // Exact fallback for synthetic >2048-tie overflow
        unsigned int my_gt = 0u, my_eq = 0u;
        for (int base = 0; base < active_tile; base += 1024) {
            int idx0 = begin + base + (t << 2);
            unsigned int v[4];
            bool ok[4];
            load_ordered_vec4(row_ptr, idx0, row_end, v, ok);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (ok[c] && v[c] > threshold) ++my_gt;
                else if (ok[c] && v[c] == threshold) ++my_eq;
            }
        }
        unsigned int gt_exc, gt_tot, eq_exc_b, eq_tot_b;
        Scan256(scan_temp).ExclusiveSum(my_gt, gt_exc, gt_tot);
        __syncthreads();
        Scan256(scan_temp).ExclusiveSum(my_eq, eq_exc_b, eq_tot_b);
        if (t == 0) {
            state[3] = gt_tot;
            state[4] = eq_tot_b;
            state[5] = 0u;
            state[6] = 0u;
        }
        group_sync<CLUSTER_BLOCKS>();

        unsigned int total_gt = 0u, before_gt = 0u, before_eq = 0u;
        if constexpr (CLUSTER_BLOCKS == 1) {
            total_gt = state[3];
        } else {
            #pragma unroll
            for (int b = 0; b < CLUSTER_BLOCKS; ++b) {
                unsigned int b_gt = map_rank_smem<CLUSTER_BLOCKS>(state, b)[3];
                unsigned int b_eq = map_rank_smem<CLUSTER_BLOCKS>(state, b)[4];
                total_gt += b_gt;
                if (b < rank) {
                    before_gt += b_gt;
                    before_eq += b_eq;
                }
            }
        }
        const unsigned int eq_budget_global = ((unsigned int)k > total_gt) ? ((unsigned int)k - total_gt) : 0u;
        const unsigned int block_eq_quota = (before_eq < eq_budget_global) ? (eq_budget_global - before_eq) : 0u;
        const unsigned int eq_taken_before = (before_eq < eq_budget_global) ? before_eq : eq_budget_global;
        const unsigned int block_out_base = before_gt + eq_taken_before;
        const int batch_page_base = b_idx * kv_capacity;

        for (int base = 0; base < active_tile; base += 1024) {
            unsigned int prev_eq = state[5];
            unsigned int prev_out = state[6];

            int idx0 = begin + base + (t << 2);
            unsigned int v[4];
            bool ok[4];
            load_ordered_vec4(row_ptr, idx0, row_end, v, ok);

            unsigned int loc_eq = 0u;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (ok[c] && v[c] == threshold) ++loc_eq;
            }
            unsigned int e_exc, e_tot;
            Scan256(scan_temp).ExclusiveSum(loc_eq, e_exc, e_tot);
            __syncthreads();

            unsigned int take_mask = 0u, take_cnt = 0u, cur_eq = prev_eq + e_exc;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                bool take = false;
                if (ok[c] && v[c] > threshold) {
                    take = true;
                } else if (ok[c] && v[c] == threshold) {
                    if (cur_eq < block_eq_quota) take = true;
                    ++cur_eq;
                }
                if (take) {
                    take_mask |= (1u << c);
                    ++take_cnt;
                }
            }
            unsigned int o_exc, o_tot;
            Scan256(scan_temp).ExclusiveSum(take_cnt, o_exc, o_tot);
            __syncthreads();
            unsigned int dst = block_out_base + prev_out + o_exc;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if ((take_mask & (1u << c)) && dst < (unsigned int)k) {
                    int pos_val = idx0 + c;
                    if constexpr (WRITE_PAGED_I32) {
                        paged_indices_out[row * k + dst] = (batch_page_base + pos_val) * groups + g_idx;
                    }
                    if (ids_i64_out != nullptr) {
                        ids_i64_out[(size_t)row * (size_t)k + dst] = (long long)pos_val;
                    }
                    ++dst;
                }
            }
            if (t == 0) {
                state[5] = prev_eq + e_tot;
                state[6] = prev_out + o_tot;
            }
            __syncthreads();
        }
    }
    group_sync<CLUSTER_BLOCKS>();
}

template <int MAX_K, bool WRITE_PAGED_I32>
__global__ void __launch_bounds__(256, 4)
fast_single_cta_topk_kernel(
    const float* __restrict__ scores,
    const long long* __restrict__ positions,
    int* __restrict__ paged_indices_out,
    long long* __restrict__ ids_i64_out,
    int groups,
    int score_stride,
    int default_n,
    int k,
    int kv_capacity
) {
    fast_topk_core_body<1, MAX_K, WRITE_PAGED_I32>(
        scores, positions, paged_indices_out, ids_i64_out,
        groups, score_stride, default_n, k, kv_capacity
    );
}

template <int CLUSTER_BLOCKS, int MAX_K, bool WRITE_PAGED_I32>
__global__ void __cluster_dims__(CLUSTER_BLOCKS, 1, 1) __launch_bounds__(256, 4)
fast_cluster_topk_kernel(
    const float* __restrict__ scores,
    const long long* __restrict__ positions,
    int* __restrict__ paged_indices_out,
    long long* __restrict__ ids_i64_out,
    int groups,
    int score_stride,
    int default_n,
    int k,
    int kv_capacity
) {
    fast_topk_core_body<CLUSTER_BLOCKS, MAX_K, WRITE_PAGED_I32>(
        scores, positions, paged_indices_out, ids_i64_out,
        groups, score_stride, default_n, k, kv_capacity
    );
}

// ============================================================================
// 2. Single-CTA 16-Register Hier Fine Selector (`4096 -> 1024`, 2.6 KB SMEM)
// ============================================================================
template <int M_CANDS, int K_OUT, bool WRITE_PAGED_I32>
__global__ void __launch_bounds__(256, 6)
fast_hier_fine_paged_kernel(
    const float* __restrict__ scores,         // [B * groups, M_CANDS]
    const long long* __restrict__ candidates, // [B, M_CANDS] sorted ascending
    int* __restrict__ paged_indices_out,      // [B * groups * K_OUT] int32
    long long* __restrict__ ids_i64_out,      // optional [B * groups, K_OUT] int64
    int groups,
    int kv_capacity
) {
    static_assert(M_CANDS == 4096, "M_CANDS must be 4096");

    const int row = blockIdx.x;
    const int b_idx = row / groups;
    const int g_idx = row % groups;
    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;

    __shared__ unsigned int hist[256];
    __shared__ unsigned int offsets[128];
    __shared__ unsigned int s_state[4];
    __shared__ typename Scan256::TempStorage scan_temp;

    const float* __restrict__ row_ptr = scores + (size_t)row * (size_t)M_CANDS;
    unsigned int rv[16];

    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        int shift = 24 - pass * 8;
        unsigned int mask = (pass == 0) ? 0u : (0xffffffffu << (shift + 8));
        unsigned int prefix = (pass == 0) ? 0u : s_state[0];
        hist[t] = 0u;
        __syncthreads();

        unsigned int zero_cnt = 0u;
        #pragma unroll
        for (int c = 0; c < 16; ++c) {
            if (pass == 0) {
                int j = ((c * 8 + warp) << 5) + lane;
                rv[c] = ordered_fp32(__ldg(row_ptr + j));
            }
            unsigned int v = rv[c];
            if ((v & mask) == prefix) {
                if (v == 0x80000000u) {
                    ++zero_cnt;
                } else {
                    atomicAdd(hist + ((v >> shift) & 255u), 1u);
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            zero_cnt += __shfl_down_sync(0xffffffffu, zero_cnt, off);
        }
        if (lane == 0 && zero_cnt > 0u) {
            atomicAdd(hist + ((0x80000000u >> shift) & 255u), zero_cnt);
        }
        __syncthreads();

        unsigned int count = hist[255 - t];
        const unsigned int rem = (pass == 0) ? (unsigned int)K_OUT : s_state[1];
        unsigned int cum;
        Scan256(scan_temp).InclusiveSum(count, cum);
        __syncthreads();
        if (cum >= rem && (cum - count) < rem) {
            s_state[0] = prefix | ((255u - (unsigned int)t) << shift);
            s_state[1] = rem - (cum - count);
        }
        __syncthreads();
    }

    const unsigned int threshold = s_state[0];
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
        unsigned int v = rv[c];
        unsigned int g = __ballot_sync(0xffffffffu, v > threshold);
        unsigned int e = __ballot_sync(0xffffffffu, v == threshold);
        if (lane == 0) {
            offsets[c * 8 + warp] = ((unsigned int)__popc(g) << 16) | (unsigned int)__popc(e);
        }
    }
    __syncthreads();

    unsigned int item = (t < 128) ? offsets[t] : 0u;
    unsigned int exc_item, agg_item;
    Scan256(scan_temp).ExclusiveSum(item, exc_item, agg_item);
    __syncthreads();
    if (t < 128) offsets[t] = exc_item;
    if (t == 0) s_state[2] = agg_item >> 16;
    __syncthreads();

    const unsigned int total_gt = s_state[2];
    const unsigned int budget = (unsigned int)K_OUT - total_gt;
    const unsigned int low = (1u << lane) - 1u;
    const long long* __restrict__ cand_row = candidates + (size_t)b_idx * (size_t)M_CANDS;
    const int batch_page_base = b_idx * kv_capacity;

    #pragma unroll
    for (int c = 0; c < 16; ++c) {
        int chunk = c * 8 + warp;
        int j = (chunk << 5) + lane;
        unsigned int v = rv[c];
        bool gt = v > threshold;
        bool eq = v == threshold;
        unsigned int g = __ballot_sync(0xffffffffu, gt);
        unsigned int e = __ballot_sync(0xffffffffu, eq);
        unsigned int off = offsets[chunk];
        unsigned int dest_unord = gt
            ? ((off >> 16) + (unsigned int)__popc(g & low))
            : (total_gt + (off & 65535u) + (unsigned int)__popc(e & low));
        bool selected = (gt || eq) && (dest_unord < (unsigned int)K_OUT);
        unsigned int chosen = __ballot_sync(0xffffffffu, selected);
        if (selected) {
            unsigned int eq_before = off & 65535u;
            unsigned int dest = (off >> 16)
                + (eq_before < budget ? eq_before : budget)
                + (unsigned int)__popc(chosen & low);
            long long pos_val = __ldg(cand_row + j);
            if constexpr (WRITE_PAGED_I32) {
                paged_indices_out[row * K_OUT + dest] = (batch_page_base + (int)pos_val) * groups + g_idx;
            }
            if (ids_i64_out != nullptr) {
                ids_i64_out[(size_t)row * (size_t)K_OUT + dest] = pos_val;
            }
        }
    }
}

static constexpr int SUBTILE_SIZE = 8;
static constexpr int SUBTILE_ACTIVE_CAP = 4096;

static constexpr size_t stream_cluster_smem_bytes(int max_k) {
    return (size_t)(RADIX_BINS + 24 + 2 * max_k + 2 * FLAT_COMPACT_CAP) * sizeof(unsigned int);
}

static constexpr size_t subtile_cluster_smem_bytes(int max_k) {
    return (size_t)(RADIX_BINS + 24 + 2 * max_k + 2 * FLAT_COMPACT_CAP + SUBTILE_ACTIVE_CAP) * sizeof(unsigned int);
}

// ============================================================================
// 3. Hopper v5.0 Online 8-Token Subtile-Max Exact Pruning Top-K (`100%` Exact)
// ============================================================================
template <int CLUSTER_BLOCKS, int MAX_K, bool WRITE_PAGED_I32>
__device__ __forceinline__ void fast_subtile_topk_core_body(
    const float* __restrict__ scores,
    const uint16_t* __restrict__ subtile_max,
    const long long* __restrict__ positions,
    int* __restrict__ paged_indices_out,
    long long* __restrict__ ids_i64_out,
    int groups,
    int score_stride,
    int subtile_stride,
    int default_n,
    int k,
    int kv_capacity
) {
    int rank = 0;
    if constexpr (CLUSTER_BLOCKS > 1) {
        rank = cg::this_cluster().block_rank();
    }
    const int row = blockIdx.x / CLUSTER_BLOCKS;
    const int b_idx = row / groups;
    const int g_idx = row % groups;
    const int t = threadIdx.x;
    const int lane = t & 31;

    int n = positions ? ((int)positions[b_idx] + 1) : default_n;
    if (n > score_stride) n = score_stride;
    if (k > n) k = n;

    const int num_subtiles = (n + (SUBTILE_SIZE - 1)) >> 3;
    const int tile_st = (((num_subtiles + CLUSTER_BLOCKS - 1) / CLUSTER_BLOCKS) + 31) & ~31;
    const int st_begin = rank * tile_st;
    const int st_end = (st_begin + tile_st < num_subtiles) ? (st_begin + tile_st) : num_subtiles;
    const int active_st_tile = (st_end > st_begin) ? (st_end - st_begin) : 0;

    // Exact corresponding token partition `[begin, row_end)` for overflow fallback parity
    const int begin = st_begin << 3;
    const int raw_end = st_end << 3;
    const int row_end = (raw_end < n) ? raw_end : n;
    const int active_tile = (row_end > begin) ? (row_end - begin) : 0;

    const float* __restrict__ row_ptr = scores + (size_t)row * (size_t)score_stride;
    const uint16_t* __restrict__ smax_ptr = subtile_max + (size_t)row * (size_t)subtile_stride;

    extern __shared__ unsigned int smem[];
    unsigned int* hist = smem;
    unsigned int* state = hist + RADIX_BINS;
    unsigned int* warp_totals = state + 8;
    unsigned int* warp_bases = warp_totals + 8;
    unsigned int* sure_idx = warp_bases + 8;
    unsigned int* cand_val = sure_idx + MAX_K;
    unsigned int* cand_idx = cand_val + FLAT_COMPACT_CAP;
    unsigned int* chosen_idx = cand_idx + FLAT_COMPACT_CAP;
    unsigned int* active_st = chosen_idx + MAX_K;  // `[SUBTILE_ACTIVE_CAP]`, packs `(m_st << 16) | st`
    __shared__ typename Scan256::TempStorage scan_temp;

    // Step A: Find exact zoomed subtile-max lower-bound bucket `b_lo_bin = m_{(k)}` in 1 L2 pass (`32 KB/row` total!)
    unsigned int b_lo_bin = 0u;
    if (num_subtiles >= k) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) hist[t + i * 256] = 0u;
        if (t < 8) state[t] = 0u;
        if (t == 0) state[1] = (unsigned int)k;
        __syncthreads();

        unsigned int zero_cnt_m = 0u;
        unsigned int neg_cnt_m = 0u;
        for (int base_st = 0; base_st < active_st_tile; base_st += 2048) {
            int st0 = st_begin + base_st + (t << 3);
            if (st0 + 7 < st_end && ((((uintptr_t)(smax_ptr + st0)) & 15u) == 0u)) {
                uint4 vec = __ldg(reinterpret_cast<const uint4*>(smax_ptr + st0));
                const uint16_t* u16 = reinterpret_cast<const uint16_t*>(&vec);
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    unsigned int zb = (unsigned int)u16[c] & 2047u;
                    if (zb == ZERO_ZOOM_BIN) ++zero_cnt_m;
                    else if (zb == 0u) ++neg_cnt_m;
                    else atomicAdd(hist + zb, 1u);
                }
            } else {
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    int st = st0 + c;
                    if (st < st_end) {
                        unsigned int zb = (unsigned int)__ldg(smax_ptr + st) & 2047u;
                        if (zb == ZERO_ZOOM_BIN) ++zero_cnt_m;
                        else if (zb == 0u) ++neg_cnt_m;
                        else atomicAdd(hist + zb, 1u);
                    }
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            zero_cnt_m += __shfl_down_sync(0xffffffffu, zero_cnt_m, off);
            neg_cnt_m += __shfl_down_sync(0xffffffffu, neg_cnt_m, off);
        }
        if (lane == 0) {
            if (zero_cnt_m > 0u) atomicAdd(hist + ZERO_ZOOM_BIN, zero_cnt_m);
            if (neg_cnt_m > 0u) atomicAdd(hist + 0u, neg_cnt_m);
        }
        reduce_and_select_radix<CLUSTER_BLOCKS, 2048>(rank, hist, state, scan_temp, 0u, 0);
        b_lo_bin = *map_rank_smem<CLUSTER_BLOCKS>(state, 0);
    }

    const int warp = t >> 5;
    const unsigned int low_mask = (1u << lane) - 1u;
    // When `b_lo_bin == ZERO_ZOOM_BIN` (`num_subtiles >= k`), `< k` subtiles have `m[st] >= ZERO_ZOOM_BIN + 1` (strictly positive),
    // and `# {e : zb(e) >= ZERO_ZOOM_BIN} >= k` (`b0 >= ZERO_ZOOM_BIN`). Pruning `m[st] == ZERO_ZOOM_BIN` guarantees `active_cnt < k`!
    const bool zero_floor_prune = (num_subtiles >= k) && (b_lo_bin == ZERO_ZOOM_BIN);
    const unsigned int st_keep_min = zero_floor_prune ? (ZERO_ZOOM_BIN + 1u) : b_lo_bin;

    // Step B: 4x-unrolled warp-ballot compaction of `{st : m[st] >= st_keep_min}` (`1024` subtiles / CTA step!)
    if (t == 0) state[6] = 0u;
    __syncthreads();
    for (int base_st = 0; base_st < active_st_tile; base_st += 1024) {
        unsigned int m_s[4];
        int st_s[4];
        bool keep_s[4];
        unsigned int kmask[4];
        unsigned int any_keep = 0u;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int st = st_begin + base_st + s * 256 + t;
            st_s[s] = st;
            bool valid_st = (st < st_end);
            m_s[s] = valid_st ? ((unsigned int)__ldg(smax_ptr + st) & 2047u) : 0u;
            keep_s[s] = valid_st && (m_s[s] >= st_keep_min);
            kmask[s] = __ballot_sync(0xffffffffu, keep_s[s]);
            any_keep |= kmask[s];
        }
        if (!__syncthreads_or(any_keep != 0u)) {
            continue;
        }
        if (lane == 0) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                hist[s * 8 + warp] = (unsigned int)__popc(kmask[s]);
            }
        }
        __syncthreads();
        if (warp == 0) {
            unsigned int wt = hist[lane];
            unsigned int winc = wt;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                unsigned int up = __shfl_up_sync(0xffffffffu, winc, off);
                if (lane >= off) winc += up;
            }
            unsigned int prev_cnt = state[6];
            hist[32 + lane] = prev_cnt + (winc - wt);
            if (lane == 31) state[6] = prev_cnt + winc;
        }
        __syncthreads();
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (keep_s[s]) {
                unsigned int dst = hist[32 + s * 8 + warp] + (unsigned int)__popc(kmask[s] & low_mask);
                if (dst < (unsigned int)SUBTILE_ACTIVE_CAP) {
                    active_st[dst] = (m_s[s] << 16) | (unsigned int)st_s[s];
                }
            }
        }
        __syncthreads();
    }
    __syncthreads();
    const int active_cnt = (int)state[6];
    const bool st_overflow = (active_cnt > SUBTILE_ACTIVE_CAP);

    // Step C: Pruned Zoomed Pass 0 on surviving subtiles ONLY (4x unrolled 32B coalesced quarter-warp loads!)
    #pragma unroll
    for (int i = 0; i < 8; ++i) hist[t + i * 256] = 0u;
    if (t == 0) {
        state[0] = 0u;
        state[1] = (unsigned int)k;
    }
    __syncthreads();

    {
        unsigned int zero_cnt0 = 0u;
        unsigned int neg_cnt0 = 0u;
        const int sub_lane = t >> 3;   // 0..31 subtiles per CTA step
        const int elem_lane = t & 7;   // 0..7 element inside 8-token subtile
        if (!st_overflow) {
            for (int base_sub = 0; base_sub < active_cnt; base_sub += 128) {
                unsigned int vals[4];
                bool oks[4];
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    int si = base_sub + s * 32 + sub_lane;
                    if (si < active_cnt) {
                        int st = (int)(active_st[si] & 0xffffu);
                        int idx = (st << 3) + elem_lane;
                        oks[s] = (idx < row_end);
                        vals[s] = oks[s] ? ordered_fp32(__ldg(row_ptr + idx)) : 0u;
                    } else {
                        oks[s] = false;
                        vals[s] = 0u;
                    }
                }
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    if (oks[s]) {
                        unsigned int zb = zoom_bin2048(vals[s]);
                        if (zb == ZERO_ZOOM_BIN) ++zero_cnt0;
                        else if (zb == 0u) ++neg_cnt0;
                        else atomicAdd(hist + zb, 1u);
                    }
                }
            }
        } else {
            for (int base_st = 0; base_st < active_st_tile; base_st += 32) {
                int st = st_begin + base_st + sub_lane;
                bool keep_st = (st < st_end) && (((unsigned int)__ldg(smax_ptr + st) & 2047u) >= st_keep_min);
                int idx = (st << 3) + elem_lane;
                if (keep_st && idx < row_end) {
                    unsigned int zb = zoom_bin2048(ordered_fp32(__ldg(row_ptr + idx)));
                    if (zb == ZERO_ZOOM_BIN) ++zero_cnt0;
                    else if (zb == 0u) ++neg_cnt0;
                    else atomicAdd(hist + zb, 1u);
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            zero_cnt0 += __shfl_down_sync(0xffffffffu, zero_cnt0, off);
            neg_cnt0 += __shfl_down_sync(0xffffffffu, neg_cnt0, off);
        }
        if (lane == 0) {
            if (zero_cnt0 > 0u) atomicAdd(hist + ZERO_ZOOM_BIN, zero_cnt0);
            if (neg_cnt0 > 0u) atomicAdd(hist + 0u, neg_cnt0);
        }
        if (zero_floor_prune && rank == 0 && t == 0) {
            atomicAdd(hist + ZERO_ZOOM_BIN, (unsigned int)k);
        }
    }

    reduce_and_select_radix<CLUSTER_BLOCKS, 2048>(rank, hist, state, scan_temp, 0u, 0);
    const unsigned int b0 = *map_rank_smem<CLUSTER_BLOCKS>(state, 0);

    // v6.3 ReLU-Zero Exact Fast Path (`b0 == ZERO_ZOOM_BIN` => `threshold == 0x80000000u`, `< k` strictly positive scores)
    if (b0 == ZERO_ZOOM_BIN && !st_overflow) {
        if (t == 0) state[3] = 0u;
        __syncthreads();
        const int sub_lane = t >> 3;
        const int elem_lane = t & 7;
        for (int base_sub = 0; base_sub < active_cnt; base_sub += 128) {
            int idx_s[4];
            bool gt_s[4];
            unsigned int gmask[4];
            unsigned int any_gt = 0u;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                int si = base_sub + s * 32 + sub_lane;
                if (si < active_cnt) {
                    int st = (int)(active_st[si] & 0xffffu);
                    int idx = (st << 3) + elem_lane;
                    idx_s[s] = idx;
                    gt_s[s] = (idx < row_end) && (ordered_fp32(__ldg(row_ptr + idx)) > 0x80000000u);
                } else {
                    idx_s[s] = 0;
                    gt_s[s] = false;
                }
                gmask[s] = __ballot_sync(0xffffffffu, gt_s[s]);
                any_gt |= gmask[s];
            }
            if (!__syncthreads_or(any_gt != 0u)) {
                continue;
            }
            if (lane == 0) {
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    hist[s * 8 + warp] = (unsigned int)__popc(gmask[s]);
                }
            }
            __syncthreads();
            if (warp == 0) {
                unsigned int wt = hist[lane];
                unsigned int winc = wt;
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    unsigned int up = __shfl_up_sync(0xffffffffu, winc, off);
                    if (lane >= off) winc += up;
                }
                unsigned int prev_gt = state[3];
                hist[32 + lane] = prev_gt + (winc - wt);
                if (lane == 31) state[3] = prev_gt + winc;
            }
            __syncthreads();
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                if (gt_s[s]) {
                    unsigned int s_dst = hist[32 + s * 8 + warp] + (unsigned int)__popc(gmask[s] & low_mask);
                    if (s_dst < (unsigned int)MAX_K) {
                        sure_idx[s_dst] = (unsigned int)idx_s[s];
                    }
                }
            }
            __syncthreads();
        }
        group_sync<CLUSTER_BLOCKS>();
        emit_exact_zero_threshold_topk<CLUSTER_BLOCKS, WRITE_PAGED_I32>(
            rank, row, b_idx, g_idx, groups, kv_capacity, n, k,
            begin, row_end, (int)state[3], row_ptr, sure_idx, chosen_idx,
            state, scan_temp, paged_indices_out, ids_i64_out
        );
        return;
    }

    // Step D: 4x-unrolled Warp-Ballot Ordered Pass-0 Compaction (`128` subtiles = `1024` floats / CTA step!)
    if (t == 0) {
        state[2] = 0u;
        state[7] = 0u;
    }
    __syncthreads();

    if (!st_overflow) {
        for (int base = 0; base < active_cnt; base += 256) {
            int i = base + t;
            unsigned int entry = (i < active_cnt) ? active_st[i] : 0u;
            bool hit = (i < active_cnt) && ((entry >> 16) >= b0);
            unsigned int hmask = __ballot_sync(0xffffffffu, hit);
            if (!__syncthreads_or(hmask != 0u)) {
                continue;
            }
            if (lane == 0) hist[warp] = (unsigned int)__popc(hmask);
            __syncthreads();
            if (warp == 0) {
                unsigned int wt = (lane < 8) ? hist[lane] : 0u;
                unsigned int winc = wt;
                #pragma unroll
                for (int off = 1; off < 8; off <<= 1) {
                    unsigned int up = __shfl_up_sync(0xffffffffu, winc, off);
                    if (lane >= off) winc += up;
                }
                unsigned int prev_c = state[7];
                if (lane < 8) hist[8 + lane] = prev_c + (winc - wt);
                if (lane == 7) state[7] = prev_c + winc;
            }
            __syncthreads();
            if (hit) {
                active_st[hist[8 + warp] + (unsigned int)__popc(hmask & low_mask)] = entry;
            }
            __syncthreads();
        }
        const int cand_st_cnt = (int)state[7];
        const int sub_lane = t >> 3;
        const int elem_lane = t & 7;
        for (int base_sub = 0; base_sub < cand_st_cnt; base_sub += 128) {
            unsigned int v_s[4];
            int idx_s[4];
            bool gt_s[4], eq_s[4];
            unsigned int gmask[4], emask[4];
            unsigned int any_hit = 0u;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                int si = base_sub + s * 32 + sub_lane;
                if (si < cand_st_cnt) {
                    int st = (int)(active_st[si] & 0xffffu);
                    int idx = (st << 3) + elem_lane;
                    idx_s[s] = idx;
                    if (idx < row_end) {
                        unsigned int v = ordered_fp32(__ldg(row_ptr + idx));
                        v_s[s] = v;
                        unsigned int zb = zoom_bin2048(v);
                        gt_s[s] = (zb > b0);
                        eq_s[s] = (zb == b0);
                    } else {
                        v_s[s] = 0u;
                        gt_s[s] = false;
                        eq_s[s] = false;
                    }
                } else {
                    idx_s[s] = 0;
                    v_s[s] = 0u;
                    gt_s[s] = false;
                    eq_s[s] = false;
                }
                gmask[s] = __ballot_sync(0xffffffffu, gt_s[s]);
                emask[s] = __ballot_sync(0xffffffffu, eq_s[s]);
                any_hit |= (gmask[s] | emask[s]);
            }
            if (!__syncthreads_or(any_hit != 0u)) {
                continue;
            }
            if (lane == 0) {
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    hist[s * 8 + warp] = ((unsigned int)__popc(gmask[s]) << 16) | (unsigned int)__popc(emask[s]);
                }
            }
            __syncthreads();
            if (warp == 0) {
                unsigned int wt = hist[lane];
                unsigned int winc = wt;
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    unsigned int up = __shfl_up_sync(0xffffffffu, winc, off);
                    if (lane >= off) winc += up;
                }
                unsigned int prev = state[2];
                unsigned int clamped_prev = ((prev & 0xffffu) > (unsigned int)FLAT_COMPACT_CAP)
                    ? ((prev & 0xffff0000u) | ((unsigned int)FLAT_COMPACT_CAP + 1u))
                    : prev;
                hist[32 + lane] = clamped_prev + (winc - wt);
                if (lane == 31) state[2] = clamped_prev + winc;
            }
            __syncthreads();
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                unsigned int wb = hist[32 + s * 8 + warp];
                if (gt_s[s]) {
                    unsigned int s_dst = (wb >> 16) + (unsigned int)__popc(gmask[s] & low_mask);
                    if (s_dst < (unsigned int)MAX_K) {
                        sure_idx[s_dst] = (unsigned int)idx_s[s];
                    }
                } else if (eq_s[s]) {
                    unsigned int c_dst = (wb & 0xffffu) + (unsigned int)__popc(emask[s] & low_mask);
                    if (c_dst < (unsigned int)FLAT_COMPACT_CAP) {
                        cand_val[c_dst] = v_s[s];
                        cand_idx[c_dst] = (unsigned int)idx_s[s];
                    }
                }
            }
        }
    } else {
        const int sub_lane = t >> 3;
        const int elem_lane = t & 7;
        for (int base_st = 0; base_st < active_st_tile; base_st += 32) {
            int st = st_begin + base_st + sub_lane;
            bool keep_st = (st < st_end) && (((unsigned int)__ldg(smax_ptr + st) & 2047u) >= b0);
            if (!__syncthreads_or(keep_st)) {
                continue;
            }
            int idx = (st << 3) + elem_lane;
            bool ok_elem = keep_st && (idx < row_end);
            unsigned int v = ok_elem ? ordered_fp32(__ldg(row_ptr + idx)) : 0u;
            unsigned int zb = ok_elem ? zoom_bin2048(v) : 0u;
            bool is_gt = ok_elem && (zb > b0);
            bool is_eq = ok_elem && (zb == b0);
            unsigned int packed = (is_gt ? (1u << 16) : 0u) | (is_eq ? 1u : 0u);
            if (!__syncthreads_or(packed != 0u)) {
                continue;
            }
            unsigned int exc, tot;
            Scan256(scan_temp).ExclusiveSum(packed, exc, tot);
            __syncthreads();
            unsigned int prev = state[2];
            if (is_gt) {
                unsigned int s_dst = (prev >> 16) + (exc >> 16);
                if (s_dst < (unsigned int)MAX_K) {
                    sure_idx[s_dst] = (unsigned int)idx;
                }
            } else if (is_eq) {
                unsigned int c_dst = (prev & 0xffffu) + (exc & 0xffffu);
                if (c_dst < (unsigned int)FLAT_COMPACT_CAP) {
                    cand_val[c_dst] = v;
                    cand_idx[c_dst] = (unsigned int)idx;
                }
            }
            if (t == 0) {
                unsigned int clamped_prev = ((prev & 0xffffu) > (unsigned int)FLAT_COMPACT_CAP)
                    ? ((prev & 0xffff0000u) | ((unsigned int)FLAT_COMPACT_CAP + 1u))
                    : prev;
                state[2] = clamped_prev + tot;
            }
            __syncthreads();
        }
    }
    group_sync<CLUSTER_BLOCKS>();

    bool any_overflow = false;
    unsigned int total_sure = 0u;
    unsigned int before_sure = 0u;
    unsigned int total_cand = 0u;
    unsigned int b_cand_len[CLUSTER_BLOCKS];
    if constexpr (CLUSTER_BLOCKS == 1) {
        unsigned int st2 = state[2];
        total_sure = st2 >> 16;
        total_cand = st2 & 0xffffu;
        b_cand_len[0] = total_cand;
        any_overflow = total_cand > (unsigned int)FLAT_COMPACT_CAP;
    } else {
        #pragma unroll
        for (int b = 0; b < CLUSTER_BLOCKS; ++b) {
            unsigned int st2 = map_rank_smem<CLUSTER_BLOCKS>(state, b)[2];
            unsigned int bs = st2 >> 16;
            unsigned int bc = st2 & 0xffffu;
            b_cand_len[b] = bc;
            total_sure += bs;
            total_cand += bc;
            if (b < rank) before_sure += bs;
            if (bc > (unsigned int)FLAT_COMPACT_CAP) any_overflow = true;
        }
    }

    const int sure_len = (int)(state[2] >> 16);
    const int cand_len = (int)(state[2] & 0xffffu);

    // Fast Single-Step Exact Bypass when `total_cand <= 1024` (100% of real Qwen3-4B rows with 6-bit zoomed bins!)
    if (!any_overflow && total_cand <= 1024u) {
        const unsigned int rem_need = ((unsigned int)k > total_sure) ? ((unsigned int)k - total_sure) : 0u;
        for (int idx_t = t; idx_t < (int)total_cand; idx_t += 256) {
            unsigned int gv = 0u, gi = 0u;
            if constexpr (CLUSTER_BLOCKS == 1) {
                gv = cand_val[idx_t];
                gi = cand_idx[idx_t];
            } else {
                unsigned int cur = 0u;
                #pragma unroll
                for (int b = 0; b < CLUSTER_BLOCKS; ++b) {
                    unsigned int bc = b_cand_len[b];
                    if ((unsigned int)idx_t >= cur && (unsigned int)idx_t < cur + bc) {
                        unsigned int loc = (unsigned int)idx_t - cur;
                        gv = map_rank_smem<CLUSTER_BLOCKS>(cand_val, b)[loc];
                        gi = map_rank_smem<CLUSTER_BLOCKS>(cand_idx, b)[loc];
                    }
                    cur += bc;
                }
            }
            hist[idx_t] = gv;
            hist[1024 + idx_t] = gi;
        }
        __syncthreads();

        if (t == 0) state[7] = 0u;
        __syncthreads();
        for (int base_c = 0; base_c < (int)total_cand; base_c += 256) {
            int ci = base_c + t;
            bool win = false;
            unsigned int my_gi = 0u;
            if (ci < (int)total_cand && rem_need > 0u) {
                unsigned int my_gv = hist[ci];
                my_gi = hist[1024 + ci];
                unsigned int better = 0u;
                for (int j = 0; j < (int)total_cand; ++j) {
                    unsigned int ov = hist[j];
                    if (ov > my_gv || (ov == my_gv && j < ci)) {
                        ++better;
                    }
                }
                win = (better < rem_need);
            }
            unsigned int wmask = __ballot_sync(0xffffffffu, win);
            if (!__syncthreads_or(wmask != 0u)) {
                continue;
            }
            if (lane == 0) warp_totals[warp] = (unsigned int)__popc(wmask);
            __syncthreads();
            if (warp == 0) {
                unsigned int wt = (lane < 8) ? warp_totals[lane] : 0u;
                unsigned int winc = wt;
                #pragma unroll
                for (int off = 1; off < 8; off <<= 1) {
                    unsigned int up = __shfl_up_sync(0xffffffffu, winc, off);
                    if (lane >= off) winc += up;
                }
                unsigned int prev_w = state[7];
                if (lane < 8) warp_bases[lane] = prev_w + (winc - wt);
                if (lane == 7) state[7] = prev_w + winc;
            }
            __syncthreads();
            if (win) {
                unsigned int cdst = warp_bases[warp] + (unsigned int)__popc(wmask & low_mask);
                chosen_idx[cdst] = my_gi;
            }
            __syncthreads();
        }

        const int nb = (int)rem_need;
        const int na = sure_len;
        const int batch_page_base = b_idx * kv_capacity;
        for (int i = t; i < na; i += 256) {
            unsigned int pos_val = sure_idx[i];
            int rank_b = lower_bound_sorted<unsigned int>(chosen_idx, nb, pos_val);
            unsigned int dst = before_sure + (unsigned int)(i + rank_b);
            if (dst < (unsigned int)k) {
                if constexpr (WRITE_PAGED_I32) {
                    paged_indices_out[row * k + dst] = (batch_page_base + (int)pos_val) * groups + g_idx;
                }
                if (ids_i64_out != nullptr) {
                    ids_i64_out[(size_t)row * (size_t)k + dst] = (long long)pos_val;
                }
            }
        }
        for (int j = t; j < nb; j += 256) {
            unsigned int pos_val = chosen_idx[j];
            if ((int)pos_val >= begin && (int)pos_val < row_end) {
                int rank_a = lower_bound_sorted<unsigned int>(sure_idx, na, pos_val);
                unsigned int dst = before_sure + (unsigned int)(j + rank_a);
                if (dst < (unsigned int)k) {
                    if constexpr (WRITE_PAGED_I32) {
                        paged_indices_out[row * k + dst] = (batch_page_base + (int)pos_val) * groups + g_idx;
                    }
                    if (ids_i64_out != nullptr) {
                        ids_i64_out[(size_t)row * (size_t)k + dst] = (long long)pos_val;
                    }
                }
            }
        }
        group_sync<CLUSTER_BLOCKS>();
        return;
    }

    refine_zoom_threshold<CLUSTER_BLOCKS>(
        rank, b0, any_overflow, cand_len, cand_val,
        row_ptr, begin, row_end, active_tile,
        hist, state, scan_temp
    );

    const unsigned int threshold = *map_rank_smem<CLUSTER_BLOCKS>(state, 0);

    if (!any_overflow) {
        unsigned int my_gt = 0u, my_eq = 0u;
        for (int j = t; j < cand_len; j += 256) {
            unsigned int v = cand_val[j];
            if (v > threshold) ++my_gt;
            else if (v == threshold) ++my_eq;
        }
        unsigned int dummy_exc, block_ge_sum;
        Scan256(scan_temp).ExclusiveSum((my_gt << 16) | my_eq, dummy_exc, block_ge_sum);
        if (t == 0) {
            state[3] = (((unsigned int)sure_len + (block_ge_sum >> 16)) << 16) | (block_ge_sum & 0xffffu);
            state[4] = 0u;
            state[5] = 0u;
        }
        group_sync<CLUSTER_BLOCKS>();

        unsigned int total_gt = 0u, before_gt = 0u, before_eq = 0u;
        if constexpr (CLUSTER_BLOCKS == 1) {
            total_gt = state[3] >> 16;
        } else {
            #pragma unroll
            for (int b = 0; b < CLUSTER_BLOCKS; ++b) {
                unsigned int cnts = map_rank_smem<CLUSTER_BLOCKS>(state, b)[3];
                total_gt += cnts >> 16;
                if (b < rank) {
                    before_gt += cnts >> 16;
                    before_eq += cnts & 0xffffu;
                }
            }
        }
        const unsigned int eq_budget_global = ((unsigned int)k > total_gt) ? ((unsigned int)k - total_gt) : 0u;
        const unsigned int block_eq_quota = (before_eq < eq_budget_global) ? (eq_budget_global - before_eq) : 0u;

        for (int base = 0; base < cand_len; base += 256) {
            unsigned int prev_eq = state[4];
            unsigned int prev_chosen = state[5];

            int j = base + t;
            bool valid = j < cand_len;
            unsigned int v = valid ? cand_val[j] : 0u;
            bool is_gt = valid && (v > threshold);
            bool is_eq = valid && (v == threshold);

            unsigned int eq_exc, eq_tot;
            Scan256(scan_temp).ExclusiveSum(is_eq ? 1u : 0u, eq_exc, eq_tot);
            __syncthreads();
            bool take = is_gt || (is_eq && (prev_eq + eq_exc < block_eq_quota));

            unsigned int take_exc, take_tot;
            Scan256(scan_temp).ExclusiveSum(take ? 1u : 0u, take_exc, take_tot);
            __syncthreads();
            if (take && (prev_chosen + take_exc < (unsigned int)MAX_K)) {
                chosen_idx[prev_chosen + take_exc] = cand_idx[j];
            }
            if (t == 0) {
                state[4] = prev_eq + eq_tot;
                state[5] = prev_chosen + take_tot;
            }
            __syncthreads();
        }

        const int nb = (int)state[5];
        const int na = sure_len;
        const unsigned int eq_taken_before = (before_eq < eq_budget_global) ? before_eq : eq_budget_global;
        const unsigned int block_out_base = before_gt + eq_taken_before;
        const int batch_page_base = b_idx * kv_capacity;

        for (int i = t; i < na; i += 256) {
            unsigned int pos_val = sure_idx[i];
            int rank_b = lower_bound_sorted<unsigned int>(chosen_idx, nb, pos_val);
            unsigned int dst = block_out_base + (unsigned int)(i + rank_b);
            if (dst < (unsigned int)k) {
                if constexpr (WRITE_PAGED_I32) {
                    paged_indices_out[row * k + dst] = (batch_page_base + (int)pos_val) * groups + g_idx;
                }
                if (ids_i64_out != nullptr) {
                    ids_i64_out[(size_t)row * (size_t)k + dst] = (long long)pos_val;
                }
            }
        }
        for (int j = t; j < nb; j += 256) {
            unsigned int pos_val = chosen_idx[j];
            int rank_a = lower_bound_sorted<unsigned int>(sure_idx, na, pos_val);
            unsigned int dst = block_out_base + (unsigned int)(j + rank_a);
            if (dst < (unsigned int)k) {
                if constexpr (WRITE_PAGED_I32) {
                    paged_indices_out[row * k + dst] = (batch_page_base + (int)pos_val) * groups + g_idx;
                }
                if (ids_i64_out != nullptr) {
                    ids_i64_out[(size_t)row * (size_t)k + dst] = (long long)pos_val;
                }
            }
        }
    } else {
        unsigned int my_gt = 0u, my_eq = 0u;
        for (int base = 0; base < active_tile; base += 1024) {
            int idx0 = begin + base + (t << 2);
            unsigned int v[4];
            bool ok[4];
            load_ordered_vec4(row_ptr, idx0, row_end, v, ok);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (ok[c] && v[c] > threshold) ++my_gt;
                else if (ok[c] && v[c] == threshold) ++my_eq;
            }
        }
        unsigned int gt_exc, gt_tot, eq_exc_b, eq_tot_b;
        Scan256(scan_temp).ExclusiveSum(my_gt, gt_exc, gt_tot);
        __syncthreads();
        Scan256(scan_temp).ExclusiveSum(my_eq, eq_exc_b, eq_tot_b);
        if (t == 0) {
            state[3] = gt_tot;
            state[4] = eq_tot_b;
            state[5] = 0u;
            state[6] = 0u;
        }
        group_sync<CLUSTER_BLOCKS>();

        unsigned int total_gt = 0u, before_gt = 0u, before_eq = 0u;
        if constexpr (CLUSTER_BLOCKS == 1) {
            total_gt = state[3];
        } else {
            #pragma unroll
            for (int b = 0; b < CLUSTER_BLOCKS; ++b) {
                unsigned int b_gt = map_rank_smem<CLUSTER_BLOCKS>(state, b)[3];
                unsigned int b_eq = map_rank_smem<CLUSTER_BLOCKS>(state, b)[4];
                total_gt += b_gt;
                if (b < rank) {
                    before_gt += b_gt;
                    before_eq += b_eq;
                }
            }
        }
        const unsigned int eq_budget_global = ((unsigned int)k > total_gt) ? ((unsigned int)k - total_gt) : 0u;
        const unsigned int block_eq_quota = (before_eq < eq_budget_global) ? (eq_budget_global - before_eq) : 0u;
        const unsigned int eq_taken_before = (before_eq < eq_budget_global) ? before_eq : eq_budget_global;
        const unsigned int block_out_base = before_gt + eq_taken_before;
        const int batch_page_base = b_idx * kv_capacity;

        for (int base = 0; base < active_tile; base += 1024) {
            unsigned int prev_eq = state[5];
            unsigned int prev_out = state[6];

            int idx0 = begin + base + (t << 2);
            unsigned int v[4];
            bool ok[4];
            load_ordered_vec4(row_ptr, idx0, row_end, v, ok);

            unsigned int loc_eq = 0u;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (ok[c] && v[c] == threshold) ++loc_eq;
            }
            unsigned int e_exc, e_tot;
            Scan256(scan_temp).ExclusiveSum(loc_eq, e_exc, e_tot);
            __syncthreads();

            unsigned int take_mask = 0u, take_cnt = 0u, cur_eq = prev_eq + e_exc;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                bool take = false;
                if (ok[c] && v[c] > threshold) {
                    take = true;
                } else if (ok[c] && v[c] == threshold) {
                    if (cur_eq < block_eq_quota) take = true;
                    ++cur_eq;
                }
                if (take) {
                    take_mask |= (1u << c);
                    ++take_cnt;
                }
            }
            unsigned int o_exc, o_tot;
            Scan256(scan_temp).ExclusiveSum(take_cnt, o_exc, o_tot);
            __syncthreads();
            unsigned int dst = block_out_base + prev_out + o_exc;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if ((take_mask & (1u << c)) && dst < (unsigned int)k) {
                    int pos_val = idx0 + c;
                    if constexpr (WRITE_PAGED_I32) {
                        paged_indices_out[row * k + dst] = (batch_page_base + pos_val) * groups + g_idx;
                    }
                    if (ids_i64_out != nullptr) {
                        ids_i64_out[(size_t)row * (size_t)k + dst] = (long long)pos_val;
                    }
                    ++dst;
                }
            }
            if (t == 0) {
                state[5] = prev_eq + e_tot;
                state[6] = prev_out + o_tot;
            }
            __syncthreads();
        }
    }
    group_sync<CLUSTER_BLOCKS>();
}

template <int MAX_K, bool WRITE_PAGED_I32>
__global__ void __launch_bounds__(256, 3)
fast_single_cta_subtile_topk_kernel(
    const float* __restrict__ scores,
    const uint16_t* __restrict__ subtile_max,
    const long long* __restrict__ positions,
    int* __restrict__ paged_indices_out,
    long long* __restrict__ ids_i64_out,
    int groups,
    int score_stride,
    int subtile_stride,
    int default_n,
    int k,
    int kv_capacity
) {
    fast_subtile_topk_core_body<1, MAX_K, WRITE_PAGED_I32>(
        scores, subtile_max, positions, paged_indices_out, ids_i64_out,
        groups, score_stride, subtile_stride, default_n, k, kv_capacity
    );
}

template <int CLUSTER_BLOCKS, int MAX_K, bool WRITE_PAGED_I32>
__global__ void __cluster_dims__(CLUSTER_BLOCKS, 1, 1) __launch_bounds__(256, 3)
fast_cluster_subtile_topk_kernel(
    const float* __restrict__ scores,
    const uint16_t* __restrict__ subtile_max,
    const long long* __restrict__ positions,
    int* __restrict__ paged_indices_out,
    long long* __restrict__ ids_i64_out,
    int groups,
    int score_stride,
    int subtile_stride,
    int default_n,
    int k,
    int kv_capacity
) {
    fast_subtile_topk_core_body<CLUSTER_BLOCKS, MAX_K, WRITE_PAGED_I32>(
        scores, subtile_max, positions, paged_indices_out, ids_i64_out,
        groups, score_stride, subtile_stride, default_n, k, kv_capacity
    );
}

template <int CB>
static cudaError_t init_cb_attrs(size_t smem_1024, size_t smem_4096, size_t sub_1024, size_t sub_4096) {
    cudaError_t e;
    if constexpr (CB == 16) {
        e = cudaFuncSetAttribute(fast_cluster_topk_kernel<16, 1024, true>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        if (e != cudaSuccess) return e;
        e = cudaFuncSetAttribute(fast_cluster_topk_kernel<16, 1024, false>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        if (e != cudaSuccess) return e;
        e = cudaFuncSetAttribute(fast_cluster_topk_kernel<16, 4096, false>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        if (e != cudaSuccess) return e;
        e = cudaFuncSetAttribute(fast_cluster_topk_kernel<16, 4096, true>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        if (e != cudaSuccess) return e;
        e = cudaFuncSetAttribute(fast_cluster_subtile_topk_kernel<16, 1024, true>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        if (e != cudaSuccess) return e;
        e = cudaFuncSetAttribute(fast_cluster_subtile_topk_kernel<16, 1024, false>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        if (e != cudaSuccess) return e;
        e = cudaFuncSetAttribute(fast_cluster_subtile_topk_kernel<16, 4096, false>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        if (e != cudaSuccess) return e;
        e = cudaFuncSetAttribute(fast_cluster_subtile_topk_kernel<16, 4096, true>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        if (e != cudaSuccess) return e;
    }
    e = cudaFuncSetAttribute(fast_cluster_topk_kernel<CB, 1024, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_1024);
    if (e != cudaSuccess) return e;
    e = cudaFuncSetAttribute(fast_cluster_topk_kernel<CB, 1024, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_1024);
    if (e != cudaSuccess) return e;
    e = cudaFuncSetAttribute(fast_cluster_topk_kernel<CB, 4096, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_4096);
    if (e != cudaSuccess) return e;
    e = cudaFuncSetAttribute(fast_cluster_topk_kernel<CB, 4096, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_4096);
    if (e != cudaSuccess) return e;
    e = cudaFuncSetAttribute(fast_cluster_subtile_topk_kernel<CB, 1024, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sub_1024);
    if (e != cudaSuccess) return e;
    e = cudaFuncSetAttribute(fast_cluster_subtile_topk_kernel<CB, 1024, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sub_1024);
    if (e != cudaSuccess) return e;
    e = cudaFuncSetAttribute(fast_cluster_subtile_topk_kernel<CB, 4096, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sub_4096);
    if (e != cudaSuccess) return e;
    e = cudaFuncSetAttribute(fast_cluster_subtile_topk_kernel<CB, 4096, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sub_4096);
    return e;
}

// ---------------------------------------------------------------------------------------------------------------
// v8 sample-filtered deterministic cluster top-k "sr3" (replaces the v7 smem-resident kernel).
// Same selection and order as the kernels above: per row every key above the k-th largest ordered key, plus the
// earliest-index keys equal to it until k are taken, written in ascending position order.
// The chunk is not kept in shared memory (v7 kept it, which capped residency at 2 CTAs/SM and forced ~3 waves at
// b_local 12). Per row, NC CTAs of a cluster (256 / 512 / 1024 threads) each own a contiguous chunk:
//  1. sample: 8 consecutive keys every 128 positions (1/16) -> zoom-bin histogram pushed to every CTA of the cluster;
//     lo_s = lower edge of the highest bin whose sampled count x16 reaches 1.3k + 128 (an estimate only);
//  2. filter: one streaming read of the chunk; keys >= lo_s go to the exact candidate histogram and, while there is room,
//     to a (key, index) list in shared memory (capacity cap, one segment of cap / warps entries per warp). The tests run on
//     raw bits with no per-key branch, list stores are predicated, steps whose keys are all in range skip the bounds tests,
//     and the histogram is built from the list afterwards (11-14 v14/v15). Exact zeros (ReLU scores; most of a row in late layers)
//     never enter the list: they are recorded in a zero bit mask over the chunk (warp-ballot layout) and counted from it, so a row whose k-th key
//     is 0 no longer overflows the list and re-reads its chunk (11-14 v9);
//  3. the crossing bin of the candidate histogram is exact. If fewer than k keys are >= lo_s over the cluster, the keys
//     below lo_s are histogrammed in a second read and added. Refine passes (<= 3, digits <= 10 bits, early exit when
//     the remaining band holds one value) run on the list; a CTA whose list overflowed (whole-chunk ties, e.g. rows that
//     are mostly exact zeros) re-reads its chunk from global memory (mostly L2) instead;
//  4. output: GT / BAND bit masks over the chunk (from the list plus the zero mask, which is the band when the threshold
//     is 0 and part of GT when it is negative, or by ballot from a re-read); one pair scan of their
//     popcounts gives every selected key its slot; the (above, band) counts of lower ranks come over DSMEM.
// Every decision reads cluster-wide values only, so all CTAs of a cluster take the same path.
// Checked against the flat kernel: scripts/check_sr_topk.py (synthetic edge cases + dumped real indexer scores).
// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ unsigned int s3_ordered_bits(unsigned int b) { return ordered_fp32(__uint_as_float(b)); }


// Exact key interval [lo, hi] of zoom_bin2048 bin b.
__device__ __forceinline__ void s3_zoom_interval(unsigned int b, unsigned int& lo, unsigned int& hi) {
    if (b == ZERO_ZOOM_BIN) { lo = hi = 0x80000000u; return; }
    unsigned int qlo, qhi;
    if (b >= 1026u && b <= 2017u) { qlo = qhi = 11776u + (b - 1026u); }
    else if (b >= 31u && b <= 1022u) { qlo = qhi = 3616u + (b - 31u); }
    else if (b <= 30u) { qlo = 128u * b; qhi = min(128u * b + 127u, 3615u); }
    else if (b == 1023u) { qlo = 4608u; qhi = 8191u; }
    else if (b == 1025u) { qlo = 8192u; qhi = 11775u; }
    else { qlo = 12768u + 128u * (b - 2018u); qhi = min(qlo + 127u, 16383u); }
    lo = qlo << 18;
    hi = (qhi << 18) | 0x3ffffu;
    if (b == 1025u) lo = 0x80000001u;
}

static constexpr int S3_BINS = 2048;
static constexpr int S3_MAX_REFINE = 3;     // widest zoom bin spans 30 key bits, refine digits have <= 10 bits
// shared memory layout (32-bit words): L | H0 | H1 | st | list[cap] of uint2 (raw bits, index), one segment per warp
//                                      [| masks when 2 x chunk/32 > 6144 words]
//                                      | ZM[4 x chunk/128] (zero mask, ballot layout; 16-byte aligned)
static constexpr int S3_MASK_IN_HIST = 3 * S3_BINS;   // output masks (2 x chunk/32 words) reuse L | H0 | H1 when they fit
static constexpr int S3_OFF_L = 0;
static constexpr int S3_OFF_H0 = 2048;
static constexpr int S3_OFF_H1 = 4096;
static constexpr int S3_OFF_ST = 6144;
static constexpr int S3_OFF_CK = 6336;   // st = 192 words
static_assert((S3_OFF_CK % 4) == 0, "list must be 16-byte aligned");
// st[] slots
static constexpr int S3_ST_SCAN = 128, S3_ST_SCAN2 = 160;   // warp totals of a pair scan (up to 32 warps each)
static constexpr int S3_ST_D = 32, S3_ST_ABOVE = 33, S3_ST_CNT = 34, S3_ST_LABOVE = 35, S3_ST_LIN = 36, S3_ST_NCAND = 37;
static constexpr int S3_ST_LOR = 38, S3_ST_LAND = 39, S3_ST_GOR = 40, S3_ST_GAND = 43, S3_ST_FOUND = 46;
static constexpr int S3_ST_XG = 48, S3_ST_XB = 64;   // above / band counts written by lower ranks (16 each)
static constexpr int S3_ST_NDQ = 80;                   // >=3-bit output words queued for CTA-wide SMEM unpack

template <int NC> __device__ __forceinline__ void s3_cl_arrive() {
    if (NC == 1) __syncthreads(); else asm volatile("barrier.cluster.arrive.aligned;\n" ::: "memory");
}
template <int NC> __device__ __forceinline__ void s3_cl_wait() {
    if (NC > 1) asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
}
template <int NC> __device__ __forceinline__ unsigned int* s3_rank_ptr(unsigned int* p, int r) {
    if (NC == 1) return p;
    return cg::this_cluster().map_shared_rank(p, r);
}

__device__ __forceinline__ unsigned int s3_warp_incl(unsigned int v, int lane) {
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        unsigned int u = __shfl_up_sync(0xffffffffu, v, o);
        if (lane >= o) v += u;
    }
    return v;
}

template <bool B> struct s3_bool { static constexpr bool value = B; };

// Zero-mask word i (keys 32i .. 32i+31, bit b = key 32i + b) from the ballot layout written by the filter:
// ZT[4 * blk + c] bit l = key 128 * blk + 4 * l + c. Gather byte i&3 of the four ballots (g bit 8c + l = key 4l + c of
// the word), then move bit 8c + l to bit 4l + c with four delta swaps (a left rotation of the 5 index bits by 2).
__device__ __forceinline__ unsigned int s3_zt_word(const unsigned int* ZT, int i) {
    const uint4 z = *reinterpret_cast<const uint4*>(ZT + 4 * (i >> 2));
    const unsigned int m = (unsigned int)(i & 3);
    const unsigned int sel = m | ((m + 4u) << 4);
    unsigned int g = __byte_perm(__byte_perm(z.x, z.y, sel), __byte_perm(z.z, z.w, sel), 0x5410);
    unsigned int d;
    d = ((g >> 1) ^ g) & 0x22222222u; g ^= d ^ (d << 1);
    d = ((g >> 7) ^ g) & 0x00aa00aau; g ^= d ^ (d << 7);
    d = ((g >> 2) ^ g) & 0x0c0c0c0cu; g ^= d ^ (d << 2);
    d = ((g >> 14) ^ g) & 0x0000ccccu; g ^= d ^ (d << 14);
    return g;
}

// Exclusive block prefix of a single value a in thread order. Caller provides any subsequent barrier before reusing S3_ST_SCAN.
template <int THREADS>
__device__ __forceinline__ void s3_block_excl1(unsigned int a, unsigned int* st, unsigned int& ea) {
    constexpr int WARPS = THREADS / 32;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    unsigned int ia = s3_warp_incl(a, lane);
    if (lane == 31) st[S3_ST_SCAN + warp] = ia;
    __syncthreads();
    unsigned int wa = (lane < WARPS) ? st[S3_ST_SCAN + lane] : 0u;
    unsigned int xa = s3_warp_incl(wa, lane);
    ea = __shfl_sync(0xffffffffu, xa - wa, warp) + ia - a;
}

// Exclusive block prefix of the pair (a, b) in thread order. Caller provides any subsequent barrier before reusing S3_ST_SCAN.
template <int THREADS>
__device__ __forceinline__ void s3_block_excl2(unsigned int a, unsigned int b, unsigned int* st, unsigned int& ea, unsigned int& eb) {
    constexpr int WARPS = THREADS / 32;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    unsigned int ia = s3_warp_incl(a, lane), ib = s3_warp_incl(b, lane);
    if (lane == 31) { st[S3_ST_SCAN + warp] = ia; st[S3_ST_SCAN2 + warp] = ib; }
    __syncthreads();
    unsigned int wa = (lane < WARPS) ? st[S3_ST_SCAN + lane] : 0u;
    unsigned int wb = (lane < WARPS) ? st[S3_ST_SCAN2 + lane] : 0u;
    unsigned int xa = s3_warp_incl(wa, lane), xb = s3_warp_incl(wb, lane);
    ea = __shfl_sync(0xffffffffu, xa - wa, warp) + ia - a;
    eb = __shfl_sync(0xffffffffu, xb - wb, warp) + ib - b;
}

// Push non-empty local bins L[0..nbins) into the histogram at word offset goff of every CTA of the cluster.
template <int NC, int THREADS>
__device__ __forceinline__ void s3_push_all(unsigned int* L, int nbins, unsigned int* sm, int goff, bool zero_after) {
    for (int i = threadIdx.x; i < nbins; i += THREADS) {
        const unsigned int c = L[i];
        if (c != 0u) {
            #pragma unroll
            for (int r = 0; r < NC; ++r) atomicAdd(s3_rank_ptr<NC>(sm + goff + i, r), c);
            if (zero_after) L[i] = 0u;
        }
    }
}

// Single-histogram crossing bin (used for sample search and all NC==1 searches where L == G).
// When ZERO_G is true, zeroes G[0..nbins) after all threads have loaded G into registers and before the final barrier.
template <int THREADS, bool ZERO_G>
__device__ __forceinline__ void s3_find_crossing1(unsigned int* G, int nbins, unsigned int rem, unsigned int* st) {
    constexpr int MAXPER = (S3_BINS / THREADS) > 0 ? (S3_BINS / THREADS) : 1;
    const int t = threadIdx.x;
    const int per = max(1, nbins / THREADS);
    if (t == 0) st[S3_ST_FOUND] = 0u;
    unsigned int g[MAXPER];
    unsigned int sg = 0u;
    #pragma unroll
    for (int i = 0; i < MAXPER; ++i) {
        const int di = t * per + i;
        const bool ok = (i < per) && (di < nbins);
        g[i] = ok ? G[nbins - 1 - di] : 0u;
        sg += g[i];
    }
    unsigned int rg;
    s3_block_excl1<THREADS>(sg, st, rg);   // internal __syncthreads() guarantees all G loads above have completed
    if constexpr (ZERO_G) {
        for (int i = t; i < nbins; i += THREADS) G[i] = 0u;
    }
    #pragma unroll
    for (int i = 0; i < MAXPER; ++i) {
        const int di = t * per + i;
        if (i < per && di < nbins && rg < rem && rg + g[i] >= rem) {
            st[S3_ST_D] = (unsigned int)(nbins - 1 - di);
            st[S3_ST_ABOVE] = rg;
            st[S3_ST_CNT] = g[i];
            st[S3_ST_LABOVE] = rg;
            st[S3_ST_LIN] = g[i];
            st[S3_ST_FOUND] = 1u;
        }
        rg += g[i];
    }
    __syncthreads();
}

// Crossing bin of histogram G (descending cumulative count reaches rem) and, from the same scan, this CTA's count above
// it and inside it (local histogram L, may be null). Results in st[S3_ST_D..S3_ST_LIN], st[S3_ST_FOUND]; ends with __syncthreads.
template <int THREADS>
__device__ __forceinline__ void s3_find_crossing(const unsigned int* G, const unsigned int* L, int nbins, unsigned int rem,
                                              unsigned int* st) {
    constexpr int MAXPER = (S3_BINS / THREADS) > 0 ? (S3_BINS / THREADS) : 1;
    const int t = threadIdx.x;
    const int per = max(1, nbins / THREADS);
    if (t == 0) st[S3_ST_FOUND] = 0u;
    unsigned int g[MAXPER], l[MAXPER];
    unsigned int sg = 0u, sl = 0u;
    #pragma unroll
    for (int i = 0; i < MAXPER; ++i) {
        const int di = t * per + i;
        const bool ok = (i < per) && (di < nbins);
        g[i] = ok ? G[nbins - 1 - di] : 0u;
        l[i] = (ok && L) ? L[nbins - 1 - di] : 0u;
        sg += g[i];
        sl += l[i];
    }
    unsigned int rg, rl;
    s3_block_excl2<THREADS>(sg, sl, st, rg, rl);
    #pragma unroll
    for (int i = 0; i < MAXPER; ++i) {
        const int di = t * per + i;
        if (i < per && di < nbins && rg < rem && rg + g[i] >= rem) {
            st[S3_ST_D] = (unsigned int)(nbins - 1 - di);
            st[S3_ST_ABOVE] = rg;
            st[S3_ST_CNT] = g[i];
            st[S3_ST_LABOVE] = rl;
            st[S3_ST_LIN] = l[i];
            st[S3_ST_FOUND] = 1u;
        }
        rg += g[i];
        rl += l[i];
    }
    __syncthreads();
}

__device__ __forceinline__ uint4 s3_ldg_v4_nc(const uint4* ptr) {
    uint4 r;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr));
    return r;
}

#ifdef SR3_PROFILE
__device__ unsigned long long g_sr3_prof[2048 * 16];
#define S3_PROF(i) do { if (threadIdx.x == 0 && blockIdx.x < 2048) g_sr3_prof[blockIdx.x * 16 + (i)] = clock64(); } while (0)
#else
#define S3_PROF(i) do { } while (0)
#endif

static constexpr int S3_LPT = 4;   // uint4 loads per thread per streaming step

// Score loads for the sr3 kernel. BF = false: fp32 scores, one 16-byte load = 4 keys. BF = true: bf16 scores, one 8-byte
// load = 4 keys, each widened to its exact fp32 bit pattern (bf16 = upper 16 bits of fp32), so every later stage is the
// fp32 code unchanged and the bf16 kernel selects exactly what the fp32 kernel selects on the same (bf16-valued) scores.
template <bool BF>
__device__ __forceinline__ uint4 s3_ld4(const void* base, int j) {
    if constexpr (BF) {
        const uint2 h = __ldg(reinterpret_cast<const uint2*>(base) + j);
        return make_uint4(h.x << 16, h.x & 0xffff0000u, h.y << 16, h.y & 0xffff0000u);
    } else {
        return __ldg(reinterpret_cast<const uint4*>(base) + j);
    }
}

template <bool BF>
__device__ __forceinline__ float s3_ld1(const void* base, int i) {
    if constexpr (BF) {
        return __uint_as_float(((unsigned int)__ldg(reinterpret_cast<const unsigned short*>(base) + i)) << 16);
    } else {
        return __ldg(reinterpret_cast<const float*>(base) + i);
    }
}

template <int NC, int THREADS, bool BF = false>
__global__ void __cluster_dims__(NC, 1, 1) __launch_bounds__(THREADS, (THREADS == 256) ? 4 : ((THREADS == 512) ? 2 : 1))
fast_sr3_cluster_topk_kernel(const void* __restrict__ scores, const float* __restrict__ sample_scores,
           const long long* __restrict__ positions, int* __restrict__ paged_out,
           long long* __restrict__ ids_out, int groups, int score_stride, int sample_stride, int default_n,
           int k_req, int kv_capacity, int cap, int pdl) {
#if __CUDA_ARCH__ >= 900
    if (pdl) cudaGridDependencySynchronize();
#endif
    constexpr int WARPS = THREADS / 32;
    constexpr int STEP4 = THREADS * S3_LPT;
    const int rank = (NC == 1) ? 0 : (int)cg::this_cluster().block_rank();
    const int row = blockIdx.x / NC;
    const int b_idx = row / groups;
    const int g_idx = row % groups;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    S3_PROF(0);

    int n = positions ? ((int)positions[b_idx] + 1) : default_n;
    n = max(0, min(n, score_stride));
    // Round chunk to 128 when NC > 1 so begin is always 128-aligned (matching 8-key-per-128 sample_scores tiles).
    const int chunk = (NC == 1) ? ((n + 3) & ~3) : ((((n + NC - 1) / NC) + 127) & ~127);
    const int begin = rank * chunk;
    const int len = max(0, min(n - begin, chunk));
    const int batch_page_base = b_idx * kv_capacity;
    if (n <= k_req) {
        // Every active key is selected: slot = position. n is uniform over the cluster, so no CTA touches remote memory.
        for (int i = t; i < len; i += THREADS) {
            const int pos = begin + i;
            if (paged_out) paged_out[(size_t)row * k_req + pos] = (batch_page_base + pos) * groups + g_idx;
            if (ids_out) ids_out[(size_t)row * k_req + pos] = (long long)pos;
        }
        return;
    }
    const size_t row_off = (size_t)row * (size_t)score_stride + begin;
    const void* __restrict__ src = BF ? (const void*)(reinterpret_cast<const unsigned short*>(scores) + row_off)
                                      : (const void*)(reinterpret_cast<const float*>(scores) + row_off);
    const uint4* __restrict__ s_src = sample_scores
        ? (reinterpret_cast<const uint4*>(sample_scores + (size_t)row * (size_t)sample_stride) + (begin >> 6))
        : nullptr;
    const int len4 = (len + 3) >> 2;

    extern __shared__ __align__(16) unsigned int sm[];
    unsigned int* L = sm + S3_OFF_L;
    unsigned int* H0 = sm + S3_OFF_H0;
    unsigned int* H1 = sm + S3_OFF_H1;
    unsigned int* st = sm + S3_OFF_ST;
    unsigned int* CK = sm + S3_OFF_CK;
    unsigned int* CI = CK + cap;
    const int max_chunk = (NC == 1) ? ((score_stride + 3) & ~3) : ((((score_stride + NC - 1) / NC) + 127) & ~127);
    const int nwk = (max_chunk + 31) >> 5;
    unsigned int* ZM = CI + cap + ((2 * nwk > S3_MASK_IN_HIST) ? ((2 * nwk + 3) & ~3) : 0);   // zeros, see s3_zt_word
    const int nw = (len + 31) >> 5;

    uint4 q[S3_LPT];
    #pragma unroll
    for (int s = 0; s < S3_LPT; ++s) {
        const int j = s * THREADS + t;
        q[s] = (j < len4) ? s3_ld4<BF>(src, j) : make_uint4(0u, 0u, 0u, 0u);
    }

    const bool gtm_prezeroed = (NC == 1) && (nwk <= S3_MASK_IN_HIST);
    const int zero_words = (NC == 1) ? max(S3_BINS, gtm_prezeroed ? nw : 0) : (3 * S3_BINS);
    for (int i = t; i < zero_words; i += THREADS) sm[i] = 0u;
    if (t < 128) st[t] = (t == S3_ST_LAND || (t >= S3_ST_GAND && t < S3_ST_GAND + 3)) ? 0xffffffffu : 0u;
    __syncthreads();
    if constexpr (NC > 1) s3_cl_arrive<NC>();
    S3_PROF(1);

    // ---- 1. sample: uint4 j covers site j/2 (positions 128*(j/2) + 4*(j&1) .. +3) ----
    {
        const int nsu = 2 * ((len + 127) >> 7);
        unsigned int zs = 0u;
        if (s_src) {
            for (int j = t; j < nsu; j += THREADS) {
                const int off4 = (j >> 1) * 32 + (j & 1);
                if (off4 < len4) {
                    const uint4 w = __ldg(s_src + j);
                    const unsigned int v[4] = {s3_ordered_bits(w.x), s3_ordered_bits(w.y), s3_ordered_bits(w.z), s3_ordered_bits(w.w)};
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (off4 * 4 + c < len) {
                            if (v[c] == 0x80000000u) ++zs;
                            else atomicAdd(L + zoom_bin2048(v[c]), 1u);
                        }
                    }
                }
            }
        } else {
            for (int j = t; j < nsu; j += THREADS) {
                const int off4 = (j >> 1) * 32 + (j & 1);
                if (off4 < len4) {
                    const uint4 w = s3_ld4<BF>(src, off4);
                    const unsigned int v[4] = {s3_ordered_bits(w.x), s3_ordered_bits(w.y), s3_ordered_bits(w.z), s3_ordered_bits(w.w)};
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (off4 * 4 + c < len) {
                            if (v[c] == 0x80000000u) ++zs;
                            else atomicAdd(L + zoom_bin2048(v[c]), 1u);
                        }
                    }
                }
            }
        }
        zs = __reduce_add_sync(0xffffffffu, zs);
        if (lane == 0 && zs) atomicAdd(L + ZERO_ZOOM_BIN, zs);
    }
    __syncthreads();
    S3_PROF(2);
    const unsigned int need_s = (13u * (unsigned int)k_req + 1439u) / 160u;   // (1.3k + 128) / 16, rounded up
    if constexpr (NC == 1) {
        S3_PROF(3);
        s3_find_crossing1<THREADS, true>(L, S3_BINS, need_s, st);   // zeroes L[0..2048) before final barrier
    } else {
        s3_cl_wait<NC>();
        s3_push_all<NC, THREADS>(L, S3_BINS, sm, S3_OFF_H0, true);   // L is zero again afterwards
        s3_cl_arrive<NC>();
        s3_cl_wait<NC>();
        S3_PROF(3);
        s3_find_crossing1<THREADS, true>(H0, S3_BINS, need_s, st);   // zeroes H0[0..2048) for refine pass 0
    }
    unsigned int lo_s = 0u;
    if (st[S3_ST_FOUND]) {
        unsigned int h;
        s3_zoom_interval(st[S3_ST_D], lo_s, h);
    }
    S3_PROF(4);

    // ---- 2. filter: one streaming read; keys >= lo_s -> SOA (CK=ordered_bits, CI=idx) shared list, zeros -> zero mask ----
    const bool pos_thr = lo_s > 0x80000000u;   // cluster-uniform
    const int lo_i = (int)(lo_s ^ 0x80000000u);
    const unsigned int nlo = ~lo_s;
    const int nfull4 = len >> 2;   // uint4s whose four keys are all < len
    auto filter_step = [&](const int b4, const uint4 (&cur)[S3_LPT], auto full_c, auto pos_c) {
        constexpr bool FULL = decltype(full_c)::value;
        constexpr bool POS = decltype(pos_c)::value;
        unsigned int keepm = 0u;
        #pragma unroll
        for (int s = 0; s < S3_LPT; ++s) {
            const int j = b4 + s * THREADS + t;
            const unsigned int w[4] = {cur[s].x, cur[s].y, cur[s].z, cur[s].w};
            unsigned int zb[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const bool ok = FULL || (j * 4 + c < len);
                bool kp;
                if constexpr (POS) {
                    kp = (int)w[c] >= lo_i;
                } else {
                    const bool z = (w[c] & 0x7fffffffu) == 0u;
                    kp = !z && w[c] <= nlo;
                    zb[c] = __ballot_sync(0xffffffffu, z && ok);
                }
                if (kp && ok) keepm |= 1u << (4 * s + c);
            }
            if constexpr (!POS) {
                const int blk = ((b4 + s * THREADS) >> 5) + warp;
                if (lane == 0 && (FULL || blk * 32 < len4))
                    *reinterpret_cast<uint4*>(ZM + 4 * blk) = make_uint4(zb[0], zb[1], zb[2], zb[3]);
            }
        }
        const unsigned int cnt = __popc(keepm);
        const unsigned int incl = s3_warp_incl(cnt, lane);
        const unsigned int tot = __shfl_sync(0xffffffffu, incl, 31);
        if (tot != 0u) {
            unsigned int wbase = 0u;
            if (lane == 0) wbase = atomicAdd(st + S3_ST_NCAND, tot);
            wbase = __shfl_sync(0xffffffffu, wbase, 0);
            if (wbase + tot <= (unsigned int)cap) {
                unsigned int pos_out = wbase + incl - cnt;
                #pragma unroll
                for (int s = 0; s < S3_LPT; ++s) {
                    const unsigned int i0 = (unsigned int)(b4 + s * THREADS + t) * 4u;
                    const unsigned int w[4] = {cur[s].x, cur[s].y, cur[s].z, cur[s].w};
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if ((keepm >> (4 * s + c)) & 1u) {
                            CK[pos_out] = s3_ordered_bits(w[c]);
                            CI[pos_out] = i0 + (unsigned int)c;
                            ++pos_out;
                        }
                    }
                }
            }
        }
    };
    auto filter_all = [&](auto pos_c) {
        int b4 = 0;
        for (; b4 + STEP4 <= nfull4; b4 += STEP4) {
            uint4 cur[S3_LPT];
            #pragma unroll
            for (int s = 0; s < S3_LPT; ++s) cur[s] = q[s];
            if (b4 + STEP4 < len4) {
                #pragma unroll
                for (int s = 0; s < S3_LPT; ++s) q[s] = s3_ld4<BF>(src, min(b4 + STEP4 + s * THREADS + t, len4 - 1));
            }
            filter_step(b4, cur, s3_bool<true>{}, pos_c);
        }
        if (b4 < len4) filter_step(b4, q, s3_bool<false>{}, pos_c);
    };
    if (pos_thr) filter_all(s3_bool<true>{});
    else filter_all(s3_bool<false>{});
    __syncthreads();
    const unsigned int ncand = st[S3_ST_NCAND];
    bool spill = ncand > (unsigned int)cap;
    {
        unsigned int z0 = 0u;
        if (!pos_thr) {
            unsigned int zc = 0u;
            const int nzt = 4 * ((len4 + 31) >> 5);
            for (int i = t; i < nzt; i += THREADS) zc += __popc(ZM[i]);
            zc = __reduce_add_sync(0xffffffffu, zc);
            if (lane == 0 && zc) atomicAdd(L + ZERO_ZOOM_BIN, zc);
        }
        if (!spill) {
            for (int i = t; i < (int)ncand; i += THREADS) {
                const unsigned int zb = zoom_bin2048(CK[i]);
                if (zb == 0u) ++z0;
                else atomicAdd(L + zb, 1u);
            }
        } else {
            for (int j = t; j < len4; j += THREADS) {
                const uint4 w4 = s3_ld4<BF>(src, j);
                const unsigned int w[4] = {w4.x, w4.y, w4.z, w4.w};
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const bool kp = pos_thr ? ((int)w[c] >= lo_i) : (((w[c] << 1) != 0u) && w[c] <= nlo);
                    if (j * 4 + c < len && kp) {
                        const unsigned int zb = zoom_bin2048(s3_ordered_bits(w[c]));
                        if (zb == 0u) ++z0;
                        else atomicAdd(L + zb, 1u);
                    }
                }
            }
        }
        z0 = __reduce_add_sync(0xffffffffu, z0);
        if (lane == 0 && z0) atomicAdd(L + 0, z0);
    }
    __syncthreads();
    S3_PROF(5);

    // ---- 3. threshold search ----
    unsigned int rem = (unsigned int)k_req;
    if constexpr (NC == 1) {
        S3_PROF(6);
        s3_find_crossing1<THREADS, true>(L, S3_BINS, rem, st);
        if (!st[S3_ST_FOUND]) {
            spill = true;
            unsigned int z2 = 0u, z3 = 0u;
            for (int j = t; j < len4; j += THREADS) {
                const uint4 w = s3_ld4<BF>(src, j);
                const unsigned int v[4] = {s3_ordered_bits(w.x), s3_ordered_bits(w.y), s3_ordered_bits(w.z), s3_ordered_bits(w.w)};
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (j * 4 + c < len) {
                        const unsigned int zb = zoom_bin2048(v[c]);
                        if (zb == ZERO_ZOOM_BIN) ++z2;
                        else if (zb == 0u) ++z3;
                        else atomicAdd(L + zb, 1u);
                    }
                }
            }
            z2 = __reduce_add_sync(0xffffffffu, z2);
            z3 = __reduce_add_sync(0xffffffffu, z3);
            if (lane == 0 && z2) atomicAdd(L + ZERO_ZOOM_BIN, z2);
            if (lane == 0 && z3) atomicAdd(L + 0, z3);
            __syncthreads();
            s3_find_crossing1<THREADS, true>(L, S3_BINS, rem, st);
            lo_s = 0u;
        }
    } else {
        s3_push_all<NC, THREADS>(L, S3_BINS, sm, S3_OFF_H1, false);
        s3_cl_arrive<NC>();
        s3_cl_wait<NC>();
        S3_PROF(6);
        s3_find_crossing<THREADS>(H1, L, S3_BINS, rem, st);
        if (!st[S3_ST_FOUND]) {
            spill = true;
            unsigned int* X = CK;   // list is abandoned; needs cap >= 2048
            for (int i = t; i < S3_BINS; i += THREADS) X[i] = 0u;
            __syncthreads();
            unsigned int z2 = 0u, z3 = 0u;
            for (int j = t; j < len4; j += THREADS) {
                const uint4 w = s3_ld4<BF>(src, j);
                const unsigned int v[4] = {s3_ordered_bits(w.x), s3_ordered_bits(w.y), s3_ordered_bits(w.z), s3_ordered_bits(w.w)};
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (j * 4 + c < len && v[c] < lo_s) {
                        const unsigned int zb = zoom_bin2048(v[c]);
                        if (zb == ZERO_ZOOM_BIN) ++z2;
                        else if (zb == 0u) ++z3;
                        else atomicAdd(X + zb, 1u);
                    }
                }
            }
            z2 = __reduce_add_sync(0xffffffffu, z2);
            z3 = __reduce_add_sync(0xffffffffu, z3);
            if (lane == 0 && z2) atomicAdd(X + ZERO_ZOOM_BIN, z2);
            if (lane == 0 && z3) atomicAdd(X + 0, z3);
            __syncthreads();
            s3_cl_arrive<NC>();
            s3_cl_wait<NC>();
            s3_push_all<NC, THREADS>(X, S3_BINS, sm, S3_OFF_H1, false);
            for (int i = t; i < S3_BINS; i += THREADS) L[i] += X[i];
            s3_cl_arrive<NC>();
            s3_cl_wait<NC>();
            s3_find_crossing<THREADS>(H1, L, S3_BINS, rem, st);
            lo_s = 0u;
        }
        for (int i = t; i < S3_BINS; i += THREADS) H1[i] = 0u;   // refine pass 1's buffer
    }
    unsigned int d = st[S3_ST_D], cnt = st[S3_ST_CNT];
    rem -= st[S3_ST_ABOVE];
    unsigned int my_gt = st[S3_ST_LABOVE], my_band = st[S3_ST_LIN];
    unsigned int lo, hi;
    s3_zoom_interval(d, lo, hi);
    int shift = (hi > lo) ? (32 - __clz(hi - lo)) : 0;
    bool done = (cnt == rem) || (shift == 0);
    S3_PROF(7);
    int n_ref_passes = 0;
    for (int p = 0; p < S3_MAX_REFINE && !done; ++p) {
        ++n_ref_passes;
        const int npass = (shift + 9) / 10;
        const int D = (shift + npass - 1) / npass;
        const int nbins = 1 << D;
        const int sh = shift - D;
        const unsigned int span = hi - lo;
        if constexpr (NC > 1) {
            for (int i = t; i < nbins; i += THREADS) L[i] = 0u;
            __syncthreads();
        }
        unsigned int xo = 0u, xa = 0xffffffffu;
        if (!spill) {
            for (int i = t; i < (int)ncand; i += THREADS) {
                const unsigned int v = CK[i];
                if (v - lo <= span) {
                    atomicAdd(L + ((v - lo) >> sh), 1u);
                    xo |= v;
                    xa &= v;
                }
            }
        } else {
            for (int j = t; j < len4; j += THREADS) {
                const uint4 w = s3_ld4<BF>(src, j);
                const unsigned int v[4] = {s3_ordered_bits(w.x), s3_ordered_bits(w.y), s3_ordered_bits(w.z), s3_ordered_bits(w.w)};
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (j * 4 + c < len && v[c] - lo <= span) {
                        atomicAdd(L + ((v[c] - lo) >> sh), 1u);
                        xo |= v[c];
                        xa &= v[c];
                    }
                }
            }
        }
        xo = __reduce_or_sync(0xffffffffu, xo);
        xa = __reduce_and_sync(0xffffffffu, xa);
        if constexpr (NC == 1) {
            if (lane == 0) {
                atomicOr(st + S3_ST_GOR + p, xo);
                atomicAnd(st + S3_ST_GAND + p, xa);
            }
            __syncthreads();
            if (p == 0) { S3_PROF(8); S3_PROF(9); }
            else if (p == 1) { S3_PROF(10); S3_PROF(11); }
            s3_find_crossing1<THREADS, true>(L, nbins, rem, st);
        } else {
            unsigned int* Hp = (p & 1) ? H1 : H0;
            const int goff = (p & 1) ? S3_OFF_H1 : S3_OFF_H0;
            if (lane == 0) {
                atomicOr(st + S3_ST_LOR, xo);
                atomicAnd(st + S3_ST_LAND, xa);
            }
            __syncthreads();
            if (p == 0) S3_PROF(8);
            else if (p == 1) S3_PROF(10);
            s3_push_all<NC, THREADS>(L, nbins, sm, goff, false);
            if (t < NC) {
                atomicOr(s3_rank_ptr<NC>(st + S3_ST_GOR + p, t), st[S3_ST_LOR]);
                atomicAnd(s3_rank_ptr<NC>(st + S3_ST_GAND + p, t), st[S3_ST_LAND]);
            }
            s3_cl_arrive<NC>();
            s3_cl_wait<NC>();
            if (p == 0) S3_PROF(9);
            else if (p == 1) S3_PROF(11);
            s3_find_crossing<THREADS>(Hp, L, nbins, rem, st);
            for (int i = t; i < nbins; i += THREADS) Hp[i] = 0u;
            if (t == 0) { st[S3_ST_LOR] = 0u; st[S3_ST_LAND] = 0xffffffffu; }
            __syncthreads();
        }
        d = st[S3_ST_D];
        cnt = st[S3_ST_CNT];
        rem -= st[S3_ST_ABOVE];
        my_gt += st[S3_ST_LABOVE];
        my_band = st[S3_ST_LIN];
        const unsigned int nlo_p = lo + (d << sh);
        const unsigned long long nhi = (unsigned long long)nlo_p + ((1ull << sh) - 1ull);
        lo = nlo_p;
        hi = (nhi < (unsigned long long)hi) ? (unsigned int)nhi : hi;
        shift = sh;
        const unsigned int lowmask = (sh >= 32) ? 0xffffffffu : ((1u << sh) - 1u);
        const unsigned int diff = st[S3_ST_GOR + p] ^ st[S3_ST_GAND + p];
        done = (cnt == rem) || (shift == 0) || ((diff & lowmask) == 0u);
    }

    // ---- 4. output ----
    const bool all_band = (cnt == rem);   // cluster-uniform: every key >= lo is selected, no BM mask needed
    if constexpr (NC > 1) {
        if (t > rank && t < NC) {
            if (all_band) {
                *s3_rank_ptr<NC>(st + S3_ST_XG + rank, t) = my_gt + my_band;
            } else {
                *s3_rank_ptr<NC>(st + S3_ST_XG + rank, t) = my_gt;
                *s3_rank_ptr<NC>(st + S3_ST_XB + rank, t) = my_band;
            }
        }
        s3_cl_arrive<NC>();
    }
    const unsigned int span = hi - lo;
    const int need_mask_words = all_band ? nwk : (2 * nwk);
    unsigned int* GTM = (need_mask_words <= S3_MASK_IN_HIST) ? L : (CI + cap);
    unsigned int* BM = GTM + nw;
    if (all_band) {
        if (!spill) {
            const bool zero_sel = (lo <= 0x80000000u);
            if (zero_sel || !gtm_prezeroed || (GTM != L)) {
                for (int i = t; i < nw; i += THREADS) GTM[i] = zero_sel ? s3_zt_word(ZM, i) : 0u;
                __syncthreads();
            }
            for (int i = t; i < (int)ncand; i += THREADS) {
                if (CK[i] >= lo) {
                    const unsigned int idx = CI[i];
                    atomicOr(GTM + (idx >> 5), 1u << (idx & 31));
                }
            }
        } else {
            for (int w = warp; w < nw; w += WARPS) {
                const int idx = w * 32 + lane;
                const bool valid = idx < len;
                const unsigned int v = valid ? ordered_fp32(s3_ld1<BF>(src, idx)) : 0u;
                const unsigned int mg = __ballot_sync(0xffffffffu, valid && (v >= lo));
                if (lane == 0) GTM[w] = mg;
            }
        }
    } else {
        if (!spill) {
            const bool zero_gt = hi < 0x80000000u, zero_band = (lo <= 0x80000000u) && (0x80000000u <= hi);
            for (int i = t; i < nw; i += THREADS) {
                const unsigned int z = (zero_gt || zero_band) ? s3_zt_word(ZM, i) : 0u;
                GTM[i] = zero_gt ? z : 0u;
                BM[i] = zero_band ? z : 0u;
            }
            __syncthreads();
            for (int i = t; i < (int)ncand; i += THREADS) {
                const unsigned int v = CK[i];
                const unsigned int idx = CI[i];
                if (v > hi) atomicOr(GTM + (idx >> 5), 1u << (idx & 31));
                else if (v - lo <= span) atomicOr(BM + (idx >> 5), 1u << (idx & 31));
            }
        } else {
            for (int w = warp; w < nw; w += WARPS) {
                const int idx = w * 32 + lane;
                const bool valid = idx < len;
                const unsigned int v = valid ? ordered_fp32(s3_ld1<BF>(src, idx)) : 0u;
                const unsigned int mg = __ballot_sync(0xffffffffu, valid && v > hi);
                const unsigned int mb = __ballot_sync(0xffffffffu, valid && (v - lo <= span));
                if (lane == 0) { GTM[w] = mg; BM[w] = mb; }
            }
        }
    }
    __syncthreads();
    S3_PROF(12);

    const int wpt = (nw + THREADS - 1) / THREADS;
    const int w0 = min(nw, t * wpt), w1 = min(nw, w0 + wpt);
    const bool fast_smem_out = (paged_out != nullptr) && (ids_out == nullptr) && (k_req <= 2 * cap) &&
                               (nw <= 65536) && (k_req <= 65536);

    if (fast_smem_out && all_band) {
        unsigned int cg_ = 0u;
        for (int w = w0; w < w1; ++w) cg_ += __popc(GTM[w]);
        unsigned int eg;
        s3_block_excl1<THREADS>(cg_, st, eg);
        S3_PROF(13);
        int* OUT = reinterpret_cast<int*>(CK);   // disjoint from GTM, ZM, st in all configs
        unsigned int* DQ = ZM;                   // capacity >= nw words; ZM is dead after S3_PROF(12)
        for (int step = 0; step < wpt; ++step) {
            const int w = w0 + step;
            unsigned int sel = 0u, lslot = 0u;
            if (w < w1) {
                sel = GTM[w];
                lslot = eg;
                eg += __popc(sel);
            }
            const int w_paged_base = (batch_page_base + begin + w * 32) * groups + g_idx;
            if (sel) {
                const int b0 = __ffs(sel) - 1;
                sel &= sel - 1u;
                OUT[lslot++] = w_paged_base + b0 * groups;
                if (sel) {
                    const int b1 = __ffs(sel) - 1;
                    sel &= sel - 1u;
                    OUT[lslot++] = w_paged_base + b1 * groups;
                }
            }
            const unsigned int m = __ballot_sync(0xffffffffu, sel != 0u);
            if (m) {
                if (sel) GTM[w] = sel;
                unsigned int qbase = 0u;
                if (lane == 0) qbase = atomicAdd(st + S3_ST_NDQ, __popc(m));
                qbase = __shfl_sync(0xffffffffu, qbase, 0);
                if (sel) DQ[qbase + __popc(m & ((1u << lane) - 1u))] = ((unsigned int)w << 16) | lslot;
            }
        }
        unsigned int block_base = 0u;
        if constexpr (NC > 1) {
            s3_cl_wait<NC>();
            const unsigned int xg = (lane < rank) ? st[S3_ST_XG + lane] : 0u;
            block_base = __reduce_add_sync(0xffffffffu, xg);
        }
        __syncthreads();
        const unsigned int ndq = st[S3_ST_NDQ];
        for (unsigned int qi = (unsigned int)warp; qi < ndq; qi += WARPS) {
            const unsigned int packed = DQ[qi];
            const int w = (int)(packed >> 16);
            const unsigned int wl = packed & 0xffffu;
            const unsigned int ws = GTM[w];
            if ((ws >> lane) & 1u) {
                OUT[wl + __popc(ws & ((1u << lane) - 1u))] = (batch_page_base + begin + w * 32 + lane) * groups + g_idx;
            }
        }
        if (ndq) __syncthreads();
        const int cta_count = (int)(my_gt + my_band);
        int* dst = paged_out + (size_t)row * k_req + block_base;
        const int mis = (int)((reinterpret_cast<uintptr_t>(dst) >> 2) & 3u);
        const int head = (mis == 0) ? 0 : min(cta_count, 4 - mis);
        if (t < head) dst[t] = OUT[t];
        const int rem_n = cta_count - head;
        const int n4 = rem_n >> 2;
        uint4* dst4 = reinterpret_cast<uint4*>(dst + head);
        for (int i = t; i < n4; i += THREADS) {
            const int o = head + (i << 2);
            dst4[i] = make_uint4((unsigned int)OUT[o], (unsigned int)OUT[o + 1],
                                 (unsigned int)OUT[o + 2], (unsigned int)OUT[o + 3]);
        }
        const int tail_o = head + (n4 << 2);
        if (tail_o + t < cta_count) dst[tail_o + t] = OUT[tail_o + t];
    } else if (fast_smem_out) {
        unsigned int cg_ = 0u, cb_ = 0u;
        for (int w = w0; w < w1; ++w) { cg_ += __popc(GTM[w]); cb_ += __popc(BM[w]); }
        unsigned int eg, eb;
        s3_block_excl2<THREADS>(cg_, cb_, st, eg, eb);
        unsigned int before_gt = 0u, before_band = 0u;
        if constexpr (NC > 1) {
            s3_cl_wait<NC>();
            const unsigned int xg = (lane < rank) ? st[S3_ST_XG + lane] : 0u;
            const unsigned int xb = (lane < rank) ? st[S3_ST_XB + lane] : 0u;
            before_gt = __reduce_add_sync(0xffffffffu, xg);
            before_band = __reduce_add_sync(0xffffffffu, xb);
        }
        S3_PROF(13);
        const unsigned int quota = (rem > before_band) ? (rem - before_band) : 0u;
        const unsigned int block_base = before_gt + min(before_band, rem);
        int* OUT = reinterpret_cast<int*>(CK);
        unsigned int* DQ = ZM;
        for (int step = 0; step < wpt; ++step) {
            const int w = w0 + step;
            unsigned int sel = 0u, lslot = 0u;
            if (w < w1) {
                const unsigned int gw = GTM[w], bw = BM[w];
                const unsigned int nb = __popc(bw);
                const unsigned int keepn = (quota > eb) ? min(quota - eb, nb) : 0u;
                unsigned int kb = 0u;
                if (keepn == nb) kb = bw;
                else {
                    unsigned int tmp = bw;
                    for (unsigned int j = 0; j < keepn; ++j) { const unsigned int lb = tmp & (0u - tmp); kb |= lb; tmp ^= lb; }
                }
                sel = gw | kb;
                lslot = eg + min(quota, eb);
                eg += __popc(gw);
                eb += nb;
            }
            const int w_paged_base = (batch_page_base + begin + w * 32) * groups + g_idx;
            if (sel) {
                const int b0 = __ffs(sel) - 1;
                sel &= sel - 1u;
                OUT[lslot++] = w_paged_base + b0 * groups;
                if (sel) {
                    const int b1 = __ffs(sel) - 1;
                    sel &= sel - 1u;
                    OUT[lslot++] = w_paged_base + b1 * groups;
                }
            }
            const unsigned int m = __ballot_sync(0xffffffffu, sel != 0u);
            if (m) {
                if (sel) GTM[w] = sel;
                unsigned int qbase = 0u;
                if (lane == 0) qbase = atomicAdd(st + S3_ST_NDQ, __popc(m));
                qbase = __shfl_sync(0xffffffffu, qbase, 0);
                if (sel) DQ[qbase + __popc(m & ((1u << lane) - 1u))] = ((unsigned int)w << 16) | lslot;
            }
        }
        __syncthreads();
        const unsigned int ndq = st[S3_ST_NDQ];
        for (unsigned int qi = (unsigned int)warp; qi < ndq; qi += WARPS) {
            const unsigned int packed = DQ[qi];
            const int w = (int)(packed >> 16);
            const unsigned int wl = packed & 0xffffu;
            const unsigned int ws = GTM[w];
            if ((ws >> lane) & 1u) {
                OUT[wl + __popc(ws & ((1u << lane) - 1u))] = (batch_page_base + begin + w * 32 + lane) * groups + g_idx;
            }
        }
        if (ndq) __syncthreads();
        const int cta_count = (int)(my_gt + min(quota, my_band));
        int* dst = paged_out + (size_t)row * k_req + block_base;
        const int mis = (int)((reinterpret_cast<uintptr_t>(dst) >> 2) & 3u);
        const int head = (mis == 0) ? 0 : min(cta_count, 4 - mis);
        if (t < head) dst[t] = OUT[t];
        const int rem_n = cta_count - head;
        const int n4 = rem_n >> 2;
        uint4* dst4 = reinterpret_cast<uint4*>(dst + head);
        for (int i = t; i < n4; i += THREADS) {
            const int o = head + (i << 2);
            dst4[i] = make_uint4((unsigned int)OUT[o], (unsigned int)OUT[o + 1],
                                 (unsigned int)OUT[o + 2], (unsigned int)OUT[o + 3]);
        }
        const int tail_o = head + (n4 << 2);
        if (tail_o + t < cta_count) dst[tail_o + t] = OUT[tail_o + t];
    } else {
        // Fallback when ids_out != nullptr or k_req > 2 * cap.
        unsigned int cg_ = 0u, cb_ = 0u;
        for (int w = w0; w < w1; ++w) { cg_ += __popc(GTM[w]); cb_ += (all_band ? 0u : __popc(BM[w])); }
        unsigned int eg, eb;
        s3_block_excl2<THREADS>(cg_, cb_, st, eg, eb);
        unsigned int before_gt = 0u, before_band = 0u;
        if constexpr (NC > 1) {
            s3_cl_wait<NC>();
            const unsigned int xg = (lane < rank) ? st[S3_ST_XG + lane] : 0u;
            const unsigned int xb = (!all_band && lane < rank) ? st[S3_ST_XB + lane] : 0u;
            before_gt = __reduce_add_sync(0xffffffffu, xg);
            before_band = __reduce_add_sync(0xffffffffu, xb);
        }
        S3_PROF(13);
        const unsigned int quota = all_band ? 0u : ((rem > before_band) ? (rem - before_band) : 0u);
        const unsigned int block_base = all_band ? before_gt : (before_gt + min(before_band, rem));
        for (int w = w0; w < w1; ++w) {
            const unsigned int gw = GTM[w];
            const unsigned int bw = all_band ? 0u : BM[w];
            const unsigned int nb = all_band ? 0u : __popc(bw);
            const unsigned int keepn = (!all_band && quota > eb) ? min(quota - eb, nb) : 0u;
            unsigned int kb = 0u;
            if (keepn == nb) kb = bw;
            else {
                unsigned int tmp = bw;
                for (unsigned int j = 0; j < keepn; ++j) { const unsigned int lb = tmp & (0u - tmp); kb |= lb; tmp ^= lb; }
            }
            unsigned int sel = gw | kb;
            unsigned int slot = block_base + eg + (all_band ? 0u : min(quota, eb));
            while (sel) {
                const int b = __ffs(sel) - 1;
                sel &= sel - 1u;
                if (slot < (unsigned int)k_req) {
                    const int pos = begin + w * 32 + b;
                    if (paged_out) paged_out[(size_t)row * k_req + slot] = (batch_page_base + pos) * groups + g_idx;
                    if (ids_out) ids_out[(size_t)row * k_req + slot] = (long long)pos;
                }
                ++slot;
            }
            eg += __popc(gw);
            eb += nb;
        }
    }
    S3_PROF(14);
#ifdef SR3_PROFILE
    if (t == 0 && blockIdx.x < 2048)
        g_sr3_prof[blockIdx.x * 16 + 15] = (unsigned long long)ncand | ((unsigned long long)spill << 32) |
                                           ((unsigned long long)(lo_s == 0u) << 33) | ((unsigned long long)n_ref_passes << 40);
#endif
}

static int g_s3_max_smem = 0;

static size_t s3_smem_bytes(int score_stride, int nc, int cap) {
    const int chunk = (nc == 1) ? ((score_stride + 3) & ~3) : ((((score_stride + nc - 1) / nc) + 127) & ~127);
    const int masks = 2 * ((chunk + 31) >> 5);
    return (size_t)(S3_OFF_CK + 2 * cap + (masks > S3_MASK_IN_HIST ? ((masks + 3) & ~3) : 0) + 4 * ((chunk + 127) >> 7)) *
           sizeof(unsigned int);
}

template <int NC, int THREADS, bool BF>
static cudaError_t s3_init_one_t(int max_smem) {
    cudaError_t e = cudaFuncSetAttribute(fast_sr3_cluster_topk_kernel<NC, THREADS, BF>, cudaFuncAttributeMaxDynamicSharedMemorySize, max_smem);
    if (e != cudaSuccess) return e;
    if (NC > 8) e = cudaFuncSetAttribute(fast_sr3_cluster_topk_kernel<NC, THREADS, BF>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    return e;
}

template <int NC, int THREADS>
static cudaError_t s3_init_one(int max_smem) {
    cudaError_t e = s3_init_one_t<NC, THREADS, false>(max_smem);
    if (e != cudaSuccess) return e;
    return s3_init_one_t<NC, THREADS, true>(max_smem);
}

template <int NC>
static cudaError_t s3_init_nc(int optin) {
    cudaError_t e;
    if ((e = s3_init_one<NC, 256>(optin)) != cudaSuccess) return e;
    if ((e = s3_init_one<NC, 512>(optin)) != cudaSuccess) return e;
    return s3_init_one<NC, 1024>(optin);
}

static cudaError_t s3_init_all() {
    int device = 0, optin = 0;
    cudaError_t e = cudaGetDevice(&device);
    if (e != cudaSuccess) return e;
    e = cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    if (e != cudaSuccess) return e;
    g_s3_max_smem = optin;
    if ((e = s3_init_nc<1>(optin)) != cudaSuccess) return e;
    if ((e = s3_init_nc<2>(optin)) != cudaSuccess) return e;
    if ((e = s3_init_nc<4>(optin)) != cudaSuccess) return e;
    if ((e = s3_init_nc<8>(optin)) != cudaSuccess) return e;
    return s3_init_nc<16>(optin);
}

template <int NC, int THREADS, bool BF>
static cudaError_t s3_launch_one(dim3 grid, size_t smem, cudaStream_t s, int pdl, const void* sc, const float* ssc,
                                 const long long* pos, int* po, long long* io, int groups, int stride, int sstride,
                                 int dn, int k, int kvc, int cap) {
    if (!pdl) {
        fast_sr3_cluster_topk_kernel<NC, THREADS, BF><<<grid, THREADS, smem, s>>>(
            sc, ssc, pos, po, io, groups, stride, sstride, dn, k, kvc, cap, 0);
        return cudaGetLastError();
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(THREADS, 1, 1);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = s;
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attrs;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, fast_sr3_cluster_topk_kernel<NC, THREADS, BF>,
                              sc, ssc, pos, po, io, groups, stride, sstride, dn, k, kvc, cap, 1);
}

template <int NC, bool BF>
static cudaError_t s3_launch_nc(int threads, size_t smem, cudaStream_t s, int pdl, const void* sc, const float* ssc,
                                const long long* pos, int* po, long long* io, int rows, int groups, int stride,
                                int sstride, int dn, int k, int kvc, int cap) {
    const dim3 grid(rows * NC);
    if (threads == 256) return s3_launch_one<NC, 256, BF>(grid, smem, s, pdl, sc, ssc, pos, po, io, groups, stride, sstride, dn, k, kvc, cap);
    if (threads == 512) return s3_launch_one<NC, 512, BF>(grid, smem, s, pdl, sc, ssc, pos, po, io, groups, stride, sstride, dn, k, kvc, cap);
    return s3_launch_one<NC, 1024, BF>(grid, smem, s, pdl, sc, ssc, pos, po, io, groups, stride, sstride, dn, k, kvc, cap);
}

// sr3 launcher, scores fp32 or bf16 (score_bf16), optional L2-resident fp32 sample_scores [rows, sample_stride]
// (8 keys per 128-key tile) and Hopper PDL.
extern "C" int fast_paged_sr_dtype_launch(const void* scores, int score_bf16, const float* sample_scores,
                          const long long* positions, int* paged_out, long long* ids_out, int rows, int groups,
                          int score_stride, int sample_stride, int default_n, int k, int kv_capacity, int cluster_blocks,
                          int threads, int cap, int pdl, void* stream) {
    if (rows < 1 || groups < 1 || (rows % groups) != 0 || k < 1 || score_stride < 1) return cudaErrorInvalidValue;
    if (paged_out == nullptr && ids_out == nullptr) return cudaErrorInvalidValue;
    if ((score_stride & 3) != 0 || (((uintptr_t)scores) & 15u) != 0) return cudaErrorInvalidValue;
    if (sample_scores != nullptr && ((sample_stride & 3) != 0 || (((uintptr_t)sample_scores) & 15u) != 0)) {
        return cudaErrorInvalidValue;
    }
    if (threads != 256 && threads != 512 && threads != 1024) return cudaErrorInvalidValue;
    if (cap < 2048 || (cap & 3) != 0) return cudaErrorInvalidValue;
    if (cluster_blocks < 1) return cudaErrorInvalidValue;
    const size_t smem = s3_smem_bytes(score_stride, cluster_blocks, cap);
    if (g_s3_max_smem <= 0 || smem > (size_t)g_s3_max_smem) return cudaErrorInvalidConfiguration;
    cudaStream_t s = (cudaStream_t)stream;
    switch (cluster_blocks) {
        case 1: return (int)(score_bf16 ? s3_launch_nc<1, true>(threads, smem, s, pdl, scores, sample_scores, positions, paged_out, ids_out, rows, groups, score_stride, sample_stride, default_n, k, kv_capacity, cap)
                                          : s3_launch_nc<1, false>(threads, smem, s, pdl, scores, sample_scores, positions, paged_out, ids_out, rows, groups, score_stride, sample_stride, default_n, k, kv_capacity, cap));
        case 2: return (int)(score_bf16 ? s3_launch_nc<2, true>(threads, smem, s, pdl, scores, sample_scores, positions, paged_out, ids_out, rows, groups, score_stride, sample_stride, default_n, k, kv_capacity, cap)
                                          : s3_launch_nc<2, false>(threads, smem, s, pdl, scores, sample_scores, positions, paged_out, ids_out, rows, groups, score_stride, sample_stride, default_n, k, kv_capacity, cap));
        case 4: return (int)(score_bf16 ? s3_launch_nc<4, true>(threads, smem, s, pdl, scores, sample_scores, positions, paged_out, ids_out, rows, groups, score_stride, sample_stride, default_n, k, kv_capacity, cap)
                                          : s3_launch_nc<4, false>(threads, smem, s, pdl, scores, sample_scores, positions, paged_out, ids_out, rows, groups, score_stride, sample_stride, default_n, k, kv_capacity, cap));
        case 8: return (int)(score_bf16 ? s3_launch_nc<8, true>(threads, smem, s, pdl, scores, sample_scores, positions, paged_out, ids_out, rows, groups, score_stride, sample_stride, default_n, k, kv_capacity, cap)
                                          : s3_launch_nc<8, false>(threads, smem, s, pdl, scores, sample_scores, positions, paged_out, ids_out, rows, groups, score_stride, sample_stride, default_n, k, kv_capacity, cap));
        case 16: return (int)(score_bf16 ? s3_launch_nc<16, true>(threads, smem, s, pdl, scores, sample_scores, positions, paged_out, ids_out, rows, groups, score_stride, sample_stride, default_n, k, kv_capacity, cap)
                                          : s3_launch_nc<16, false>(threads, smem, s, pdl, scores, sample_scores, positions, paged_out, ids_out, rows, groups, score_stride, sample_stride, default_n, k, kv_capacity, cap));
        default: return cudaErrorInvalidValue;
    }
}

// Extended sr3 launcher supporting optional L2-resident sample_scores [rows, sample_stride] (8 keys per 128-key tile) and Hopper PDL.
extern "C" int fast_paged_sr_sample_launch(const float* scores, const float* sample_scores, const long long* positions,
                          int* paged_out, long long* ids_out, int rows, int groups, int score_stride, int sample_stride,
                          int default_n, int k, int kv_capacity, int cluster_blocks, int threads, int cap, int pdl,
                          void* stream) {
    return fast_paged_sr_dtype_launch(scores, 0, sample_scores, positions, paged_out, ids_out, rows, groups, score_stride,
                                      sample_stride, default_n, k, kv_capacity, cluster_blocks, threads, cap, pdl, stream);
}

// threads: 256, 512 or 1024. cluster_blocks: 1, 2, 4, 8 or 16. cap: candidate list capacity per CTA (>= 2048, multiple of 4). Needs 16-byte aligned rows.
extern "C" int fast_paged_sr_launch(const float* scores, const long long* positions, int* paged_out, long long* ids_out, int rows,
                          int groups, int score_stride, int default_n, int k, int kv_capacity, int cluster_blocks,
                          int threads, int cap, void* stream) {
    return fast_paged_sr_sample_launch(scores, nullptr, positions, paged_out, ids_out, rows, groups, score_stride, 0,
                                       default_n, k, kv_capacity, cluster_blocks, threads, cap, 0, stream);
}

// Capability bits so Python can tell builds apart (older builds: paged int32 output for k <= 1024 only):
// bit 0 = fast_paged_subtile_flat_launch writes paged int32 for k <= 4096; bit 1 = fast_paged_flat_launch does too;
// bit 2 (v7 smem-resident fast_paged_sr_launch, removed); bit 3 = fast_paged_sr_launch is the sr3 kernel and takes
// (cluster_blocks 1/2/4/8/16, threads 256/512/1024, cap) after kv_capacity; bit 4 = fast_paged_sr_sample_launch
// (optional L2 sample_scores + Hopper PDL); bit 5 = fast_paged_sr_dtype_launch (sr3 on bf16 scores).
extern "C" int fast_paged_topk_caps() { return 59; }

extern "C" int fast_paged_topk_init() {
    int device = 0, supported = 0;
    cudaError_t e = cudaGetDevice(&device);
    if (e != cudaSuccess) return e;
    e = cudaDeviceGetAttribute(&supported, cudaDevAttrClusterLaunch, device);
    if (e != cudaSuccess) return e;
    if (!supported) return cudaErrorNotSupported;

    size_t smem_1024 = stream_cluster_smem_bytes(1024);
    size_t smem_4096 = stream_cluster_smem_bytes(4096);
    size_t sub_1024 = subtile_cluster_smem_bytes(1024);
    size_t sub_4096 = subtile_cluster_smem_bytes(4096);

    e = cudaFuncSetAttribute(fast_single_cta_topk_kernel<1024, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_1024);
    if (e != cudaSuccess) return e;
    e = cudaFuncSetAttribute(fast_single_cta_topk_kernel<1024, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_1024);
    if (e != cudaSuccess) return e;
    e = cudaFuncSetAttribute(fast_single_cta_topk_kernel<4096, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_4096);
    if (e != cudaSuccess) return e;
    e = cudaFuncSetAttribute(fast_single_cta_topk_kernel<4096, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_4096);
    if (e != cudaSuccess) return e;

    e = cudaFuncSetAttribute(fast_single_cta_subtile_topk_kernel<1024, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sub_1024);
    if (e != cudaSuccess) return e;
    e = cudaFuncSetAttribute(fast_single_cta_subtile_topk_kernel<1024, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sub_1024);
    if (e != cudaSuccess) return e;
    e = cudaFuncSetAttribute(fast_single_cta_subtile_topk_kernel<4096, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sub_4096);
    if (e != cudaSuccess) return e;
    e = cudaFuncSetAttribute(fast_single_cta_subtile_topk_kernel<4096, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sub_4096);
    if (e != cudaSuccess) return e;

    e = init_cb_attrs<2>(smem_1024, smem_4096, sub_1024, sub_4096);
    if (e != cudaSuccess) return e;
    e = init_cb_attrs<4>(smem_1024, smem_4096, sub_1024, sub_4096);
    if (e != cudaSuccess) return e;
    e = init_cb_attrs<8>(smem_1024, smem_4096, sub_1024, sub_4096);
    if (e != cudaSuccess) return e;
    e = init_cb_attrs<16>(smem_1024, smem_4096, sub_1024, sub_4096);
    if (e != cudaSuccess) return e;
    return s3_init_all();
}

template <int MAX_K, bool WRITE_PAGED_I32>
static void dispatch_topk_by_cb(
    int cb,
    int rows,
    size_t smem,
    cudaStream_t s,
    const float* scores,
    const long long* positions,
    int* paged_indices_out,
    long long* ids_i64_out,
    int groups,
    int score_stride,
    int default_n,
    int k,
    int kv_capacity
) {
    switch (cb) {
        case 1:
            fast_single_cta_topk_kernel<MAX_K, WRITE_PAGED_I32><<<rows, 256, smem, s>>>(
                scores, positions, paged_indices_out, ids_i64_out,
                groups, score_stride, default_n, k, kv_capacity
            );
            break;
        case 2:
            fast_cluster_topk_kernel<2, MAX_K, WRITE_PAGED_I32><<<rows * 2, 256, smem, s>>>(
                scores, positions, paged_indices_out, ids_i64_out,
                groups, score_stride, default_n, k, kv_capacity
            );
            break;
        case 4:
            fast_cluster_topk_kernel<4, MAX_K, WRITE_PAGED_I32><<<rows * 4, 256, smem, s>>>(
                scores, positions, paged_indices_out, ids_i64_out,
                groups, score_stride, default_n, k, kv_capacity
            );
            break;
        case 16:
            fast_cluster_topk_kernel<16, MAX_K, WRITE_PAGED_I32><<<rows * 16, 256, smem, s>>>(
                scores, positions, paged_indices_out, ids_i64_out,
                groups, score_stride, default_n, k, kv_capacity
            );
            break;
        default:
            fast_cluster_topk_kernel<8, MAX_K, WRITE_PAGED_I32><<<rows * 8, 256, smem, s>>>(
                scores, positions, paged_indices_out, ids_i64_out,
                groups, score_stride, default_n, k, kv_capacity
            );
            break;
    }
}

template <int MAX_K, bool WRITE_PAGED_I32>
static void dispatch_subtile_topk_by_cb(
    int cb,
    int rows,
    size_t smem,
    cudaStream_t s,
    const float* scores,
    const uint16_t* subtile_max,
    const long long* positions,
    int* paged_indices_out,
    long long* ids_i64_out,
    int groups,
    int score_stride,
    int subtile_stride,
    int default_n,
    int k,
    int kv_capacity
) {
    switch (cb) {
        case 1:
            fast_single_cta_subtile_topk_kernel<MAX_K, WRITE_PAGED_I32><<<rows, 256, smem, s>>>(
                scores, subtile_max, positions, paged_indices_out, ids_i64_out,
                groups, score_stride, subtile_stride, default_n, k, kv_capacity
            );
            break;
        case 2:
            fast_cluster_subtile_topk_kernel<2, MAX_K, WRITE_PAGED_I32><<<rows * 2, 256, smem, s>>>(
                scores, subtile_max, positions, paged_indices_out, ids_i64_out,
                groups, score_stride, subtile_stride, default_n, k, kv_capacity
            );
            break;
        case 4:
            fast_cluster_subtile_topk_kernel<4, MAX_K, WRITE_PAGED_I32><<<rows * 4, 256, smem, s>>>(
                scores, subtile_max, positions, paged_indices_out, ids_i64_out,
                groups, score_stride, subtile_stride, default_n, k, kv_capacity
            );
            break;
        case 16:
            fast_cluster_subtile_topk_kernel<16, MAX_K, WRITE_PAGED_I32><<<rows * 16, 256, smem, s>>>(
                scores, subtile_max, positions, paged_indices_out, ids_i64_out,
                groups, score_stride, subtile_stride, default_n, k, kv_capacity
            );
            break;
        default:
            fast_cluster_subtile_topk_kernel<8, MAX_K, WRITE_PAGED_I32><<<rows * 8, 256, smem, s>>>(
                scores, subtile_max, positions, paged_indices_out, ids_i64_out,
                groups, score_stride, subtile_stride, default_n, k, kv_capacity
            );
            break;
    }
}

extern "C" int fast_paged_flat_launch(
    const float* scores,
    const long long* positions,
    int* paged_indices_out,
    long long* ids_i64_out,
    int rows,
    int groups,
    int score_stride,
    int default_n,
    int k,
    int kv_capacity,
    int cluster_blocks,
    void* stream
) {
    if (rows < 1 || groups < 1 || (rows % groups) != 0 || k < 1 || k > 4096) {
        return cudaErrorInvalidValue;
    }
    cudaStream_t s = (cudaStream_t)stream;
    int cb = cluster_blocks;
    if (cb != 1 && cb != 2 && cb != 4 && cb != 8 && cb != 16) {
        cb = 8;
    }
    if (paged_indices_out != nullptr) {
        if (k <= 1024) {
            size_t smem = stream_cluster_smem_bytes(1024);
            dispatch_topk_by_cb<1024, true>(
                cb, rows, smem, s, scores, positions, paged_indices_out, ids_i64_out,
                groups, score_stride, default_n, k, kv_capacity
            );
        } else {
            size_t smem = stream_cluster_smem_bytes(4096);
            dispatch_topk_by_cb<4096, true>(
                cb, rows, smem, s, scores, positions, paged_indices_out, ids_i64_out,
                groups, score_stride, default_n, k, kv_capacity
            );
        }
    } else {
        if (ids_i64_out == nullptr) return cudaErrorInvalidValue;
        if (k <= 1024) {
            size_t smem = stream_cluster_smem_bytes(1024);
            dispatch_topk_by_cb<1024, false>(
                cb, rows, smem, s, scores, positions, nullptr, ids_i64_out,
                groups, score_stride, default_n, k, kv_capacity
            );
        } else {
            size_t smem = stream_cluster_smem_bytes(4096);
            dispatch_topk_by_cb<4096, false>(
                cb, rows, smem, s, scores, positions, nullptr, ids_i64_out,
                groups, score_stride, default_n, k, kv_capacity
            );
        }
    }
    return (int)cudaGetLastError();
}

extern "C" int fast_paged_subtile_flat_launch(
    const float* scores,
    const uint16_t* subtile_max,
    const long long* positions,
    int* paged_indices_out,
    long long* ids_i64_out,
    int rows,
    int groups,
    int score_stride,
    int subtile_stride,
    int default_n,
    int k,
    int kv_capacity,
    int cluster_blocks,
    void* stream
) {
    if (rows < 1 || groups < 1 || (rows % groups) != 0 || k < 1 || k > 4096 || subtile_max == nullptr) {
        return cudaErrorInvalidValue;
    }
    cudaStream_t s = (cudaStream_t)stream;
    int cb = cluster_blocks;
    if (cb != 1 && cb != 2 && cb != 4 && cb != 8 && cb != 16) {
        cb = 2;
    }
    if (paged_indices_out != nullptr) {
        // k in (1024, 4096] uses the MAX_K=4096 instance: same core body, paged int32 written in-kernel (no int64
        // round trip + torch conversion; 11-14 decode-throughput work).
        if (k <= 1024) {
            size_t smem = subtile_cluster_smem_bytes(1024);
            dispatch_subtile_topk_by_cb<1024, true>(
                cb, rows, smem, s, scores, subtile_max, positions, paged_indices_out, ids_i64_out,
                groups, score_stride, subtile_stride, default_n, k, kv_capacity
            );
        } else {
            size_t smem = subtile_cluster_smem_bytes(4096);
            dispatch_subtile_topk_by_cb<4096, true>(
                cb, rows, smem, s, scores, subtile_max, positions, paged_indices_out, ids_i64_out,
                groups, score_stride, subtile_stride, default_n, k, kv_capacity
            );
        }
    } else {
        if (ids_i64_out == nullptr) return cudaErrorInvalidValue;
        if (k <= 1024) {
            size_t smem = subtile_cluster_smem_bytes(1024);
            dispatch_subtile_topk_by_cb<1024, false>(
                cb, rows, smem, s, scores, subtile_max, positions, nullptr, ids_i64_out,
                groups, score_stride, subtile_stride, default_n, k, kv_capacity
            );
        } else {
            size_t smem = subtile_cluster_smem_bytes(4096);
            dispatch_subtile_topk_by_cb<4096, false>(
                cb, rows, smem, s, scores, subtile_max, positions, nullptr, ids_i64_out,
                groups, score_stride, subtile_stride, default_n, k, kv_capacity
            );
        }
    }
    return (int)cudaGetLastError();
}

extern "C" int fast_paged_hier_fine_launch(
    const float* scores,
    const long long* candidates,
    int* paged_indices_out,
    long long* ids_i64_out,
    int rows,
    int groups,
    int m_cands,
    int k_out,
    int kv_capacity,
    void* stream
) {
    if (rows < 1 || groups < 1 || (rows % groups) != 0 || m_cands != 4096 || k_out != 1024) {
        return cudaErrorInvalidValue;
    }
    cudaStream_t s = (cudaStream_t)stream;
    if (paged_indices_out != nullptr) {
        fast_hier_fine_paged_kernel<4096, 1024, true><<<rows, 256, 0, s>>>(
            scores, candidates, paged_indices_out, ids_i64_out, groups, kv_capacity
        );
    } else {
        if (ids_i64_out == nullptr) return cudaErrorInvalidValue;
        fast_hier_fine_paged_kernel<4096, 1024, false><<<rows, 256, 0, s>>>(
            scores, candidates, nullptr, ids_i64_out, groups, kv_capacity
        );
    }
    return (int)cudaGetLastError();
}
