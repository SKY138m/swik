// NemoChonk (Nano) sparse-attention kernels.
//
// The eight sparse-attention layers use one KV head with 256-wide K and V,
// and a four-head lightning indexer with 128-wide keys.  KV rows are kept in
// FP16 chunks of 4096 tokens.  A kernel receives a table of chunk addresses,
// so the Rust host can append chunks lazily without copying existing rows.

#include "kernels.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int32_t kKeyDim = 256;
constexpr int32_t kValDim = 256;
constexpr int32_t kIdxDim = 128;
constexpr int32_t kIndexerHeads = 4;
constexpr int32_t kTopK = 2048;
constexpr int32_t kMaxQueries = 16;
constexpr int32_t kKeyBlock = 512;
constexpr int32_t kTopKBlock = 256;
constexpr int32_t kSortBlock = 1024;

// LayerNorm for the indexer query (3072 wide) and key (128 wide).  The mean
// and variance sums use f64 and are cast to f32, matching the CPU reference's
// f64 accumulation and f32 mean/variance.
__global__ void __launch_bounds__(256) nano_sparse_layernorm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int32_t rows,
    int32_t n,
    float eps
) {
    const int32_t row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const int32_t tid = threadIdx.x;
    const float* xr = x + static_cast<size_t>(row) * n;
    float* yr = out + static_cast<size_t>(row) * n;

    __shared__ double s_red[256];
    double sum = 0.0;
    for (int32_t i = tid; i < n; i += blockDim.x) {
        sum += static_cast<double>(xr[i]);
    }
    s_red[tid] = sum;
    __syncthreads();
    for (int32_t s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_red[tid] += s_red[tid + s];
        }
        __syncthreads();
    }
    const float mean = static_cast<float>(s_red[0] / static_cast<double>(n));
    // All threads must read the mean before any warp overwrites s_red for
    // the variance reduction.
    __syncthreads();

    double var_sum = 0.0;
    for (int32_t i = tid; i < n; i += blockDim.x) {
        const float d = xr[i] - mean;
        var_sum += static_cast<double>(d * d);
    }
    s_red[tid] = var_sum;
    __syncthreads();
    for (int32_t s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_red[tid] += s_red[tid + s];
        }
        __syncthreads();
    }
    const float variance = static_cast<float>(s_red[0] / static_cast<double>(n));
    const float scale = 1.0f / sqrtf(variance + eps);
    for (int32_t i = tid; i < n; i += blockDim.x) {
        yr[i] = ((xr[i] - mean) * scale) * weight[i] + bias[i];
    }
}

// Convert one token's K/V/indexer-key rows to FP16 and write them into the
// chunk selected by the absolute token position.
__global__ void __launch_bounds__(256) nano_sparse_store_kv_kernel(
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ idx_k,
    const uint64_t* __restrict__ k_table,
    const uint64_t* __restrict__ v_table,
    const uint64_t* __restrict__ idx_table,
    int32_t token_start,
    int32_t t,
    int32_t chunk_size
) {
    const int32_t local_token = blockIdx.x;
    if (local_token >= t) {
        return;
    }
    const int32_t tid = threadIdx.x;
    const int32_t pos = token_start + local_token;
    const int32_t chunk = pos / chunk_size;
    const int32_t off = pos - chunk * chunk_size;

    if (tid < kKeyDim) {
        __half* dst = reinterpret_cast<__half*>(k_table[chunk]) +
                      static_cast<size_t>(off) * kKeyDim;
        dst[tid] = __float2half_rn(k[static_cast<size_t>(local_token) * kKeyDim + tid]);
    }
    if (tid < kValDim) {
        __half* dst = reinterpret_cast<__half*>(v_table[chunk]) +
                      static_cast<size_t>(off) * kValDim;
        dst[tid] = __float2half_rn(v[static_cast<size_t>(local_token) * kValDim + tid]);
    }
    if (tid < kIdxDim) {
        __half* dst = reinterpret_cast<__half*>(idx_table[chunk]) +
                      static_cast<size_t>(off) * kIdxDim;
        dst[tid] = __float2half_rn(idx_k[static_cast<size_t>(local_token) * kIdxDim + tid]);
    }
}

__device__ __forceinline__ uint64_t nano_sparse_make_key(float score, uint32_t index) {
    const uint32_t bits = __float_as_uint(score);
    const uint32_t ordered =
        (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    // Higher score is better; for equal scores a lower token index is better.
    return (static_cast<uint64_t>(ordered) << 32) |
           static_cast<uint64_t>(0xFFFFFFFFu - index);
}

// Exact top-k for one query per block, using an 8-bit radix selection over a
// 64-bit key (ordered score, inverted token index).  The selected cells are
// written unordered; the host launch sorts them by cell index afterwards.
__global__ void __launch_bounds__(256) nano_sparse_topk_kernel(
    const float* __restrict__ scores,
    const int32_t* __restrict__ n_allowed,
    int32_t fixed_n,
    uint32_t* __restrict__ out,
    int32_t queries,
    int32_t score_stride,
    int32_t k
) {
    const int32_t q = blockIdx.x;
    if (q >= queries) {
        return;
    }
    const int32_t tid = threadIdx.x;
    const int32_t n = (n_allowed != nullptr) ? n_allowed[q] : fixed_n;
    const float* row = scores + static_cast<size_t>(q) * score_stride;
    uint32_t* dst = out + static_cast<size_t>(q) * k;
    if (n <= k) {
        // Dense queries are filled by the separate dense-index kernel.
        return;
    }

    __shared__ unsigned int s_hist[256];
    __shared__ uint64_t s_prefix;
    __shared__ int32_t s_remaining;
    __shared__ unsigned int s_written;

    if (tid == 0) {
        s_prefix = 0;
        s_remaining = k;
    }
    __syncthreads();

    for (int32_t digit = 7; digit >= 0; --digit) {
        const int32_t shift = digit * 8;
        for (int32_t i = tid; i < 256; i += blockDim.x) {
            s_hist[i] = 0;
        }
        __syncthreads();

        const uint64_t prefix = s_prefix;
        const uint64_t high_mask =
            (digit == 7) ? 0ULL : (~0ULL << (shift + 8));
        const uint64_t high_prefix = prefix & high_mask;
        for (int32_t i = tid; i < n; i += blockDim.x) {
            const uint64_t key =
                nano_sparse_make_key(row[i], static_cast<uint32_t>(i));
            if ((key & high_mask) == high_prefix) {
                atomicAdd(&s_hist[static_cast<uint32_t>((key >> shift) & 0xFFu)], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int32_t remaining = s_remaining;
            int32_t chosen = 0;
            for (int32_t d = 255; d >= 0; --d) {
                const int32_t count = static_cast<int32_t>(s_hist[d]);
                if (remaining > count) {
                    remaining -= count;
                } else {
                    chosen = d;
                    break;
                }
            }
            s_prefix = prefix | (static_cast<uint64_t>(chosen) << shift);
            s_remaining = remaining;
        }
        __syncthreads();
    }

    const uint64_t threshold = s_prefix;
    if (tid == 0) {
        s_written = 0;
    }
    __syncthreads();
    for (int32_t i = tid; i < n; i += blockDim.x) {
        const uint64_t key =
            nano_sparse_make_key(row[i], static_cast<uint32_t>(i));
        if (key >= threshold) {
            const unsigned int pos = atomicAdd(&s_written, 1u);
            if (pos < static_cast<unsigned int>(k)) {
                dst[pos] = static_cast<uint32_t>(i);
            }
        }
    }
}

// Sampled lower-bound top-k.  For long contexts, the k-th largest score among
// every sample_stride-th score is a lower bound for the global k-th largest
// score.  The block keeps the keys at or above that bound, then selects top-k
// from that smaller candidate set.  If too few or too many candidates remain
// (for example because many scores tie), it falls back to the full radix
// selection inside the same block.  Candidate keys are (ordered score,
// inverted token index), so the result is identical to the full selection.
__global__ void __launch_bounds__(256) nano_sparse_prefilter_topk_kernel(
    const float* __restrict__ scores,
    const int32_t* __restrict__ n_allowed,
    int32_t fixed_n,
    uint64_t* __restrict__ candidate_keys,
    int32_t candidate_capacity,
    uint32_t* __restrict__ out,
    int32_t queries,
    int32_t score_stride,
    int32_t k,
    int32_t sample_stride,
    uint32_t* __restrict__ candidate_counts
) {
    const int32_t q = blockIdx.x;
    if (q >= queries) {
        return;
    }
    const int32_t tid = threadIdx.x;
    const int32_t n = (n_allowed != nullptr) ? n_allowed[q] : fixed_n;
    if (n <= k || sample_stride <= 0 || candidate_capacity <= 0) {
        return;
    }
    const float* row = scores + static_cast<size_t>(q) * score_stride;
    uint32_t* dst = out + static_cast<size_t>(q) * k;
    uint64_t* cand =
        candidate_keys + static_cast<size_t>(q) * candidate_capacity;

    __shared__ unsigned int s_hist[256];
    __shared__ uint64_t s_prefix;
    __shared__ int32_t s_remaining;
    __shared__ unsigned int s_written;
    __shared__ unsigned int s_candidates;
    __shared__ float s_bound;

    const int32_t sample_count = (n + sample_stride - 1) / sample_stride;
    bool use_prefilter = false;

    if (sample_count >= k) {
        if (tid == 0) {
            s_prefix = 0;
            s_remaining = k;
        }
        __syncthreads();
        for (int32_t digit = 7; digit >= 0; --digit) {
            const int32_t shift = digit * 8;
            for (int32_t i = tid; i < 256; i += blockDim.x) {
                s_hist[i] = 0;
            }
            __syncthreads();
            const uint64_t prefix = s_prefix;
            const uint64_t high_mask =
                (digit == 7) ? 0ULL : (~0ULL << (shift + 8));
            const uint64_t high_prefix = prefix & high_mask;
            for (int32_t si = tid; si < sample_count; si += blockDim.x) {
                const uint64_t key = nano_sparse_make_key(
                    row[si * sample_stride], static_cast<uint32_t>(si));
                if ((key & high_mask) == high_prefix) {
                    atomicAdd(
                        &s_hist[static_cast<uint32_t>((key >> shift) & 0xFFu)],
                        1u);
                }
            }
            __syncthreads();
            if (tid == 0) {
                int32_t remaining = s_remaining;
                int32_t chosen = 0;
                for (int32_t d = 255; d >= 0; --d) {
                    const int32_t count = static_cast<int32_t>(s_hist[d]);
                    if (remaining > count) {
                        remaining -= count;
                    } else {
                        chosen = d;
                        break;
                    }
                }
                s_prefix = prefix | (static_cast<uint64_t>(chosen) << shift);
                s_remaining = remaining;
            }
            __syncthreads();
        }
        if (tid == 0) {
            const uint32_t sample_index =
                0xFFFFFFFFu - static_cast<uint32_t>(s_prefix);
            s_bound = row[static_cast<int32_t>(sample_index) * sample_stride];
            s_candidates = 0;
        }
        __syncthreads();
        for (int32_t i = tid; i < n; i += blockDim.x) {
            if (row[i] >= s_bound) {
                const unsigned int pos = atomicAdd(&s_candidates, 1u);
                if (pos < static_cast<unsigned int>(candidate_capacity)) {
                    cand[pos] = nano_sparse_make_key(
                        row[i], static_cast<uint32_t>(i));
                }
            }
        }
        __syncthreads();
        const unsigned int count = s_candidates;
        use_prefilter =
            count >= static_cast<unsigned int>(k) &&
            count <= static_cast<unsigned int>(candidate_capacity);
        if (tid == 0 && candidate_counts != nullptr) {
            candidate_counts[q] = count;
        }
    } else {
        if (tid == 0 && candidate_counts != nullptr) {
            candidate_counts[q] = 0;
        }
        __syncthreads();
    }

    if (tid == 0) {
        s_prefix = 0;
        s_remaining = k;
    }
    __syncthreads();
    const int32_t source_n =
        use_prefilter ? static_cast<int32_t>(s_candidates) : n;
    for (int32_t digit = 7; digit >= 0; --digit) {
        const int32_t shift = digit * 8;
        for (int32_t i = tid; i < 256; i += blockDim.x) {
            s_hist[i] = 0;
        }
        __syncthreads();
        const uint64_t prefix = s_prefix;
        const uint64_t high_mask =
            (digit == 7) ? 0ULL : (~0ULL << (shift + 8));
        const uint64_t high_prefix = prefix & high_mask;
        for (int32_t i = tid; i < source_n; i += blockDim.x) {
            const uint64_t key = use_prefilter
                ? cand[i]
                : nano_sparse_make_key(row[i], static_cast<uint32_t>(i));
            if ((key & high_mask) == high_prefix) {
                atomicAdd(
                    &s_hist[static_cast<uint32_t>((key >> shift) & 0xFFu)],
                    1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int32_t remaining = s_remaining;
            int32_t chosen = 0;
            for (int32_t d = 255; d >= 0; --d) {
                const int32_t count = static_cast<int32_t>(s_hist[d]);
                if (remaining > count) {
                    remaining -= count;
                } else {
                    chosen = d;
                    break;
                }
            }
            s_prefix = prefix | (static_cast<uint64_t>(chosen) << shift);
            s_remaining = remaining;
        }
        __syncthreads();
    }

    const uint64_t threshold = s_prefix;
    if (tid == 0) {
        s_written = 0;
    }
    __syncthreads();
    for (int32_t i = tid; i < source_n; i += blockDim.x) {
        uint64_t key;
        uint32_t index;
        if (use_prefilter) {
            key = cand[i];
            index = 0xFFFFFFFFu - static_cast<uint32_t>(key);
        } else {
            key = nano_sparse_make_key(row[i], static_cast<uint32_t>(i));
            index = static_cast<uint32_t>(i);
        }
        if (key >= threshold) {
            const unsigned int pos = atomicAdd(&s_written, 1u);
            if (pos < static_cast<unsigned int>(k)) {
                dst[pos] = index;
            }
        }
    }
}

// Ascending bitonic sort of one power-of-two-sized index array per block.
__global__ void __launch_bounds__(1024) nano_sparse_sort_u32_kernel(
    uint32_t* __restrict__ data,
    int32_t n
) {
    const int32_t tid = threadIdx.x;
    uint32_t* row = data + static_cast<size_t>(blockIdx.x) * n;
    for (int32_t len = 2; len <= n; len <<= 1) {
        for (int32_t step = len >> 1; step > 0; step >>= 1) {
            for (int32_t i = tid; i < n; i += blockDim.x) {
                const int32_t j = i ^ step;
                if (j > i) {
                    const uint32_t a = row[i];
                    const uint32_t b = row[j];
                    const bool ascending = ((i & len) == 0);
                    if ((ascending && a > b) || (!ascending && a < b)) {
                        row[i] = b;
                        row[j] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ float nano_sparse_warp_sum(float v) {
    v += __shfl_xor(v, 16);
    v += __shfl_xor(v, 8);
    v += __shfl_xor(v, 4);
    v += __shfl_xor(v, 2);
    v += __shfl_xor(v, 1);
    return v;
}

// Four-head lightning indexer score for up to eight query tokens.  Each block
// keeps the query projections in shared memory and scans one 512-key range of
// the indexer cache; each key row is read once and reused by all query tokens.
__global__ void __launch_bounds__(256) nano_sparse_indexer_scores_kernel(
    const float* __restrict__ q,
    const float* __restrict__ weights,
    const uint64_t* __restrict__ idx_table,
    float* __restrict__ scores,
    int32_t queries,
    int32_t score_stride,
    int32_t n_total,
    int32_t chunk_size,
    float weight_scale
) {
    __shared__ float s_q[kMaxQueries * kIndexerHeads * kIdxDim];
    __shared__ float s_w[kMaxQueries * kIndexerHeads];

    const int32_t tid = threadIdx.x;
    const int32_t qn = queries * kIndexerHeads * kIdxDim;
    for (int32_t i = tid; i < qn; i += blockDim.x) {
        s_q[i] = q[i];
    }
    const int32_t wn = queries * kIndexerHeads;
    for (int32_t i = tid; i < wn; i += blockDim.x) {
        s_w[i] = weights[i] * weight_scale;
    }
    __syncthreads();

    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t nwarps = blockDim.x >> 5;
    const int32_t start = blockIdx.x * kKeyBlock;
    int32_t end = start + kKeyBlock;
    if (end > n_total) {
        end = n_total;
    }

    for (int32_t key = start + warp; key < end; key += nwarps) {
        const int32_t chunk = key / chunk_size;
        const int32_t off = key - chunk * chunk_size;
        const __half* krow =
            reinterpret_cast<const __half*>(idx_table[chunk]) +
            static_cast<size_t>(off) * kIdxDim;
        const float k0 = __half2float(krow[lane]);
        const float k1 = __half2float(krow[lane + 32]);
        const float k2 = __half2float(krow[lane + 64]);
        const float k3 = __half2float(krow[lane + 96]);

        for (int32_t qi = 0; qi < queries; ++qi) {
            float score = 0.0f;
            for (int32_t h = 0; h < kIndexerHeads; ++h) {
                const float* qh =
                    s_q + (qi * kIndexerHeads + h) * kIdxDim;
                const float partial =
                    qh[lane] * k0 +
                    qh[lane + 32] * k1 +
                    qh[lane + 64] * k2 +
                    qh[lane + 96] * k3;
                const float dot = nano_sparse_warp_sum(partial);
                score += fmaxf(dot, 0.0f) *
                         s_w[qi * kIndexerHeads + h];
            }
            if (lane == 0) {
                scores[static_cast<size_t>(qi) * score_stride + key] =
                    score;
            }
        }
    }
}

// Fill the first n_allowed cells for dense queries (n <= k).  Rows for
// top-k queries are left untouched.
__global__ void __launch_bounds__(256) nano_sparse_fill_indices_kernel(
    const int32_t* __restrict__ n_allowed,
    int32_t fixed_n,
    uint32_t* __restrict__ out,
    int32_t queries,
    int32_t stride,
    int32_t k
) {
    const int32_t q = blockIdx.x;
    if (q >= queries) {
        return;
    }
    const int32_t n = (n_allowed != nullptr) ? n_allowed[q] : fixed_n;
    if (n > k) {
        return;
    }
    uint32_t* dst = out + static_cast<size_t>(q) * stride;
    for (int32_t i = threadIdx.x; i < n; i += blockDim.x) {
        dst[i] = static_cast<uint32_t>(i);
    }
}

// Causal attention over selected cache cells.  One block owns one (query,
// head).  Warps compute the scaled dot scores, the block softmaxes in shared
// memory, and each thread accumulates one value dimension over the selected
// cells in ascending cell order.
__global__ void __launch_bounds__(256) nano_sparse_attention_kernel(
    const float* __restrict__ q,
    const uint32_t* __restrict__ indices,
    const int32_t* __restrict__ n_selected,
    int32_t fixed_n_selected,
    const uint64_t* __restrict__ k_table,
    const uint64_t* __restrict__ v_table,
    float* __restrict__ out,
    int32_t queries,
    int32_t n_head,
    int32_t index_stride,
    int32_t chunk_size,
    float scale
) {
    const int32_t head = blockIdx.x;
    const int32_t qid = blockIdx.y;
    const int32_t tid = threadIdx.x;
    const int32_t n_sel =
        (n_selected != nullptr) ? n_selected[qid] : fixed_n_selected;
    if (n_sel <= 0 || n_sel > kTopK) {
        return;
    }

    __shared__ float s_q[256];
    __shared__ float s_scores[kTopK];
    __shared__ uint64_t s_vptr[kTopK];
    __shared__ float s_red[256];

    const size_t q_base =
        (static_cast<size_t>(qid) * n_head + head) * 256;
    s_q[tid] = q[q_base + tid];
    __syncthreads();

    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t nwarps = blockDim.x >> 5;
    const uint32_t* q_indices =
        indices + static_cast<size_t>(qid) * index_stride;
    for (int32_t s = warp; s < n_sel; s += nwarps) {
        const uint32_t cell = q_indices[s];
        const int32_t chunk = cell / chunk_size;
        const int32_t off = cell - chunk * chunk_size;
        const __half* krow =
            reinterpret_cast<const __half*>(k_table[chunk]) +
            static_cast<size_t>(off) * 256;
        float partial = 0.0f;
#pragma unroll
        for (int32_t j = 0; j < 8; ++j) {
            const int32_t d = lane + 32 * j;
            partial += s_q[d] * __half2float(krow[d]);
        }
        const float dot = nano_sparse_warp_sum(partial);
        if (lane == 0) {
            s_scores[s] = dot * scale;
            s_vptr[s] = v_table[chunk] +
                        static_cast<size_t>(off) * 256 * sizeof(__half);
        }
    }
    __syncthreads();

    float local_max = -INFINITY;
    for (int32_t s = tid; s < n_sel; s += blockDim.x) {
        local_max = fmaxf(local_max, s_scores[s]);
    }
    s_red[tid] = local_max;
    __syncthreads();
    for (int32_t off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            s_red[tid] = fmaxf(s_red[tid], s_red[tid + off]);
        }
        __syncthreads();
    }
    const float maxv = s_red[0];
    __syncthreads();

    float local_sum = 0.0f;
    for (int32_t s = tid; s < n_sel; s += blockDim.x) {
        const float e = expf(s_scores[s] - maxv);
        s_scores[s] = e;
        local_sum += e;
    }
    s_red[tid] = local_sum;
    __syncthreads();
    for (int32_t off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            s_red[tid] += s_red[tid + off];
        }
        __syncthreads();
    }
    const float inv_sum = 1.0f / s_red[0];
    for (int32_t s = tid; s < n_sel; s += blockDim.x) {
        s_scores[s] *= inv_sum;
    }
    __syncthreads();

    float acc = 0.0f;
    for (int32_t s = 0; s < n_sel; ++s) {
        const __half* vrow = reinterpret_cast<const __half*>(s_vptr[s]);
        acc += s_scores[s] * __half2float(vrow[tid]);
    }
    out[q_base + tid] = acc;
}

// Read-only prompt attention over the indexer-selected cells.  The layout
// follows the RDNA4 prompt-attention design used by Strata's QSA path, adapted
// to this model's geometry (16 query heads sharing one 256-wide KV head):
// one block per query, four waves each owning 64 dimensions, and the 16 query
// heads in one 16x16 WMMA tile.  A 32-cell tile is scored by q.k WMMA, an
// online softmax produces p, and p.v WMMA accumulates the output.  q and p are
// split into FP16 hi+lo parts so the result keeps about 22 bits; K/V are the
// cache's existing FP16 rows.  The selected-cell list and the K/V tables are
// read only.
constexpr int32_t kPromptCells = 32;
typedef _Float16 nano_pa_h8_t __attribute__((ext_vector_type(8)));
typedef float nano_pa_f8_t __attribute__((ext_vector_type(8)));

struct alignas(16) NanoPromptAttnSmem {
    float part[4][16][kPromptCells + 1];
    float p[16][kPromptCells + 1];
    _Float16 v[4][kPromptCells][64];
    int32_t valid[kPromptCells];
    float qmax[4];
    float alpha[16];
    float lsum[16];
    float mrow[16];
};

__device__ __forceinline__ nano_pa_f8_t nano_pa_wmma(
    nano_pa_h8_t a,
    nano_pa_h8_t b,
    nano_pa_f8_t c
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    __builtin_trap();
    return c;
#endif
}

__global__ __launch_bounds__(128) void nano_sparse_prompt_attention_wmma_kernel(
    const float* __restrict__ q,
    const uint32_t* __restrict__ indices,
    const int32_t* __restrict__ n_selected,
    const uint64_t* __restrict__ k_table,
    const uint64_t* __restrict__ v_table,
    float* __restrict__ out,
    int32_t index_stride,
    int32_t chunk_size,
    int32_t top_k,
    float scale_log2
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int64_t qi = static_cast<int64_t>(blockIdx.x);
    const int32_t tid = threadIdx.x;
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;
    const int32_t col16 = lane & 15;
    const int32_t half = lane >> 4;
    const int32_t dim0 = warp * 64;
    int32_t n = __ldg(n_selected + qi);
    if (n > top_k) {
        n = top_k;
    }
    const size_t q_base = static_cast<size_t>(qi) * 16 * 256;
    const float* qp = q + q_base;
    if (n <= 0) {
        for (int32_t i = tid; i < 16 * 256; i += 128) {
            out[q_base + i] = 0.0f;
        }
        return;
    }

    __shared__ NanoPromptAttnSmem S;
    float qm = 0.0f;
    for (int32_t i = tid; i < 16 * 256; i += 128) {
        qm = fmaxf(qm, fabsf(qp[i]));
    }
    for (int32_t o = 16; o > 0; o >>= 1) {
        qm = fmaxf(qm, __shfl_xor(qm, o));
    }
    if (lane == 0) {
        S.qmax[warp] = qm;
    }
    if (tid < 16) {
        S.mrow[tid] = -INFINITY;
        S.lsum[tid] = 0.0f;
    }
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int32_t qe = 0;
    if (qm > 0.0f) {
        frexpf(qm, &qe);
    }
    const float qup = ldexpf(1.0f, 14 - qe);
    const float qdown = ldexpf(scale_log2, qe - 14);

    nano_pa_h8_t qh[4];
    nano_pa_h8_t ql[4];
#pragma unroll
    for (int32_t kk = 0; kk < 4; ++kk) {
        float x[8];
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            x[i] = qp[col16 * 256 + dim0 + kk * 16 + half * 8 + i];
        }
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            const float v = x[i] * qup;
            const _Float16 hi = (_Float16) v;
            qh[kk][i] = hi;
            ql[kk][i] = (_Float16) (v - static_cast<float>(hi));
        }
    }

    nano_pa_f8_t acc[4];
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
        acc[j] = nano_pa_f8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    const int32_t n_chunks = (n + kPromptCells - 1) / kPromptCells;
    for (int32_t ci = 0; ci < n_chunks; ++ci) {
        const int32_t c0 = ci * kPromptCells;
        const uint32_t* ids = indices + static_cast<size_t>(qi) * index_stride + c0;

        // Stage this wave's 64 V values for all 32 cells.
        {
            const int32_t c = c0 + lane;
            const bool valid = c < n;
            if (warp == 0) {
                S.valid[lane] = valid ? 1 : 0;
            }
            uint4* dst = reinterpret_cast<uint4*>(&S.v[warp][lane][0]);
            if (valid) {
                const uint32_t cell = ids[lane];
                const int32_t chunk = static_cast<int32_t>(cell) / chunk_size;
                const int32_t off = static_cast<int32_t>(cell) - chunk * chunk_size;
                const __half* vrow =
                    reinterpret_cast<const __half*>(v_table[chunk]) +
                    static_cast<size_t>(off) * 256 + dim0;
                const uint4* src = reinterpret_cast<const uint4*>(vrow);
#pragma unroll
                for (int32_t j = 0; j < 8; ++j) {
                    dst[j] = src[j];
                }
            } else {
                const uint4 zero = make_uint4(0, 0, 0, 0);
#pragma unroll
                for (int32_t j = 0; j < 8; ++j) {
                    dst[j] = zero;
                }
            }
        }

        // Fetch this lane's K fragments for the two 16-cell halves.
        nano_pa_h8_t kf[2][4];
#pragma unroll
        for (int32_t nt = 0; nt < 2; ++nt) {
            const int32_t c = c0 + nt * 16 + col16;
            const bool valid = c < n;
            const __half* krow = nullptr;
            if (valid) {
                const uint32_t cell = indices[static_cast<size_t>(qi) * index_stride + c];
                const int32_t chunk = static_cast<int32_t>(cell) / chunk_size;
                const int32_t off = static_cast<int32_t>(cell) - chunk * chunk_size;
                krow = reinterpret_cast<const __half*>(k_table[chunk]) +
                       static_cast<size_t>(off) * 256 + dim0;
            }
#pragma unroll
            for (int32_t kk = 0; kk < 4; ++kk) {
                nano_pa_h8_t kv;
                if (valid) {
                    union {
                        uint4 u;
                        nano_pa_h8_t h;
                    } tmp;
                    tmp.u = *reinterpret_cast<const uint4*>(krow + kk * 16 + half * 8);
                    kv = tmp.h;
                } else {
#pragma unroll
                    for (int32_t i = 0; i < 8; ++i) {
                        kv[i] = 0;
                    }
                }
                kf[nt][kk] = kv;
            }
        }

        // q.k, per wave (64 dimensions), with q hi+lo splitting.
#pragma unroll
        for (int32_t nt = 0; nt < 2; ++nt) {
            nano_pa_f8_t s = nano_pa_f8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int32_t kk = 0; kk < 4; ++kk) {
                s = nano_pa_wmma(qh[kk], kf[nt][kk], s);
                s = nano_pa_wmma(ql[kk], kf[nt][kk], s);
            }
#pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                S.part[warp][half * 8 + i][nt * 16 + col16] = s[i];
            }
        }
        __syncthreads();

        // Online softmax over the 32 cells for the 16 query heads.
        {
            const int32_t r = tid >> 3;
            const int32_t sub = tid & 7;
            float x[4];
            float mx = -INFINITY;
#pragma unroll
            for (int32_t j = 0; j < 4; ++j) {
                const int32_t c = sub * 4 + j;
                x[j] = S.valid[c]
                    ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) +
                       S.part[3][r][c]) * qdown
                    : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int32_t o = 1; o < 8; o <<= 1) {
                mx = fmaxf(mx, __shfl_xor(mx, o));
            }
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int32_t j = 0; j < 4; ++j) {
                const float e = (x[j] == -INFINITY) ? 0.0f : exp2f(x[j] - m_new);
                S.p[r][sub * 4 + j] = e;
                sum += e;
            }
#pragma unroll
            for (int32_t o = 1; o < 8; o <<= 1) {
                sum += __shfl_xor(sum, o);
            }
            if (sub == 0) {
                const float a = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();

        // p.v: p hi+lo against the FP16 V rows, four 16-dim tiles.
        nano_pa_f8_t tmp[4];
#pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
            tmp[j] = nano_pa_f8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
#pragma unroll
        for (int32_t ks = 0; ks < 2; ++ks) {
            const int32_t cb = ks * 16 + half * 8;
            nano_pa_h8_t ah;
            nano_pa_h8_t al;
#pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                const float pv = S.p[col16][cb + i];
                const _Float16 hi = (_Float16) pv;
                ah[i] = hi;
                al[i] = (_Float16) (pv - static_cast<float>(hi));
            }
#pragma unroll
            for (int32_t j = 0; j < 4; ++j) {
                const int32_t d = j * 16 + col16;
                nano_pa_h8_t b;
#pragma unroll
                for (int32_t i = 0; i < 8; ++i) {
                    b[i] = S.v[warp][cb + i][d];
                }
                tmp[j] = nano_pa_wmma(ah, b, tmp[j]);
                tmp[j] = nano_pa_wmma(al, b, tmp[j]);
            }
        }
        float a[8];
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            a[i] = S.alpha[half * 8 + i];
        }
#pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
#pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                acc[j][i] = fmaf(acc[j][i], a[i], tmp[j][i]);
            }
        }
    }

    float inv[8];
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
        const float l = S.lsum[half * 8 + i];
        inv[i] = (l > 0.0f) ? (1.0f / l) : 0.0f;
    }
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            const int32_t row = half * 8 + i;
            out[q_base + static_cast<size_t>(row) * 256 + dim0 + j * 16 + col16] =
                acc[j][i] * inv[i];
        }
    }
#endif
}

// Read-only WMMA indexer scores for a 16-query tile.  Each block scores 128
// keys (eight 16-key WMMA tiles); four waves own the four indexer heads, so
// the same staged FP16 key tile feeds all heads.  Scores have the exact
// reLU-per-head-weighted-sum form of the scalar indexer; q is split into FP16
// hi+lo parts and the FP16 indexer-key cache is read as is.
struct alignas(16) NanoIndexerPromptSmem {
    float part[4][16][17];
    float w[16][4];
    _Float16 k[16][128];
    float qmax[4];
};

__global__ __launch_bounds__(128) void nano_sparse_indexer_scores_prompt_wmma_kernel(
    const float* __restrict__ iq,
    const float* __restrict__ iw,
    const uint64_t* __restrict__ idx_table,
    float* __restrict__ scores,
    int32_t queries,
    int32_t score_stride,
    int32_t n_total,
    int32_t chunk_size,
    float indexer_scale
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    if (queries <= 0 || queries > 16) {
        return;
    }
    const int32_t tid = threadIdx.x;
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;
    const int32_t col16 = lane & 15;
    const int32_t half = lane >> 4;

    __shared__ NanoIndexerPromptSmem S;
    float qm = 0.0f;
    for (int32_t i = tid; i < queries * 4 * 128; i += 128) {
        qm = fmaxf(qm, fabsf(iq[i]));
    }
    for (int32_t o = 16; o > 0; o >>= 1) {
        qm = fmaxf(qm, __shfl_xor(qm, o));
    }
    if (lane == 0) {
        S.qmax[warp] = qm;
    }
    if (tid < 64) {
        S.w[tid >> 2][tid & 3] = (tid >> 2 < queries) ? iw[tid] : 0.0f;
    }
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int32_t qe = 0;
    if (qm > 0.0f) {
        frexpf(qm, &qe);
    }
    const float qup = ldexpf(1.0f, 14 - qe);
    const float qdown = ldexpf(indexer_scale, qe - 14);

    nano_pa_h8_t qh[8];
    nano_pa_h8_t ql[8];
    const int32_t head = warp;
#pragma unroll
    for (int32_t kk = 0; kk < 8; ++kk) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            float v = 0.0f;
            if (col16 < queries) {
                v = iq[(static_cast<size_t>(col16) * 4 + head) * 128 +
                       kk * 16 + half * 8 + i];
            }
            v *= qup;
            const _Float16 hi = (_Float16) v;
            qh[kk][i] = hi;
            ql[kk][i] = (_Float16) (v - static_cast<float>(hi));
        }
    }

    const int32_t key_base0 = static_cast<int32_t>(blockIdx.x) * 128;
    for (int32_t tile = 0; tile < 8; ++tile) {
        const int32_t base = key_base0 + tile * 16;
        if (base >= n_total) {
            break;
        }
        // Vectorized stage of 16 FP16 key rows (128 dims each).
        {
            const int32_t key = tid >> 3;
            const int32_t part = tid & 7;
            const int32_t gkey = base + key;
            _Float16* dst0 = &S.k[key][part * 16];
            _Float16* dst1 = &S.k[key][part * 16 + 8];
            if (gkey < n_total) {
                const int32_t chunk = gkey / chunk_size;
                const int32_t off = gkey - chunk * chunk_size;
                const __half* src =
                    reinterpret_cast<const __half*>(idx_table[chunk]) +
                    static_cast<size_t>(off) * 128 + part * 16;
                const uint4 v0 = *reinterpret_cast<const uint4*>(src);
                const uint4 v1 = *reinterpret_cast<const uint4*>(src + 8);
                *reinterpret_cast<uint4*>(dst0) = v0;
                *reinterpret_cast<uint4*>(dst1) = v1;
            } else {
                const uint4 zero = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(dst0) = zero;
                *reinterpret_cast<uint4*>(dst1) = zero;
            }
        }
        __syncthreads();
        nano_pa_f8_t s = nano_pa_f8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int32_t kk = 0; kk < 8; ++kk) {
            union {
                uint4 u;
                nano_pa_h8_t h;
            } kt;
            kt.u = *reinterpret_cast<const uint4*>(
                &S.k[col16][kk * 16 + half * 8]
            );
            s = nano_pa_wmma(qh[kk], kt.h, s);
            s = nano_pa_wmma(ql[kk], kt.h, s);
        }
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            S.part[head][half * 8 + i][col16] = s[i];
        }
        __syncthreads();
        for (int32_t idx = tid; idx < 256; idx += 128) {
            const int32_t qr = idx >> 4;
            const int32_t kc = idx & 15;
            if (qr < queries && base + kc < n_total) {
                float score = 0.0f;
#pragma unroll
                for (int32_t h = 0; h < 4; ++h) {
                    score += fmaxf(S.part[h][qr][kc], 0.0f) * S.w[qr][h];
                }
                scores[static_cast<size_t>(qr) * score_stride + base + kc] =
                    score * qdown;
            }
        }
        __syncthreads();
    }
#endif
}

} // namespace

extern "C" {

int32_t my_hip_nano_sparse_layernorm_f32(
    const float* x,
    const float* weight,
    const float* bias,
    float*       out,
    int32_t      rows,
    int32_t      n,
    float        eps,
    void*        stream
) {
    if (rows <= 0 || n <= 0 || eps < 0.0f) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const dim3 block(256);
    const dim3 grid(rows);
    hipLaunchKernelGGL(
        nano_sparse_layernorm_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        x, weight, bias, out, rows, n, eps
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_sparse_store_kv_f16(
    const float* k,
    const float* v,
    const float* idx_k,
    const uint64_t* k_table,
    const uint64_t* v_table,
    const uint64_t* idx_table,
    int32_t token_start,
    int32_t t,
    int32_t chunk_size,
    void*   stream
) {
    if (token_start < 0 || t <= 0 || chunk_size <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const dim3 block(256);
    const dim3 grid(t);
    hipLaunchKernelGGL(
        nano_sparse_store_kv_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        k, v, idx_k, k_table, v_table, idx_table,
        token_start, t, chunk_size
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_sparse_topk_f32(
    const float* scores,
    const int32_t* n_allowed,
    int32_t fixed_n,
    uint32_t* out_indices,
    int32_t   queries,
    int32_t   score_stride,
    int32_t   k,
    void*     stream
) {
    if (queries <= 0 || score_stride <= 0 || k <= 0 ||
        (k & (k - 1)) != 0 || score_stride < k) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    if (n_allowed == nullptr && (fixed_n < k || fixed_n > score_stride)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const dim3 topk_block(kTopKBlock);
    const dim3 topk_grid(queries);
    hipLaunchKernelGGL(
        nano_sparse_topk_kernel,
        topk_grid, topk_block, 0, static_cast<hipStream_t>(stream),
        scores, n_allowed, fixed_n, out_indices, queries, score_stride, k
    );
    if (hipGetLastError() != hipSuccess) {
        return static_cast<int32_t>(hipGetLastError());
    }
    const dim3 sort_block(kSortBlock);
    const dim3 sort_grid(queries);
    hipLaunchKernelGGL(
        nano_sparse_sort_u32_kernel,
        sort_grid, sort_block, 0, static_cast<hipStream_t>(stream),
        out_indices, k
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_sparse_topk_prefilter_f32(
    const float* scores,
    const int32_t* n_allowed,
    int32_t fixed_n,
    uint64_t* candidate_keys,
    int32_t candidate_capacity,
    uint32_t* out_indices,
    int32_t queries,
    int32_t score_stride,
    int32_t k,
    int32_t sample_stride,
    uint32_t* candidate_counts,
    void* stream
) {
    if (queries <= 0 || score_stride < k || k <= 0 ||
        (k & (k - 1)) != 0 || candidate_capacity <= 0 ||
        sample_stride <= 0 || candidate_keys == nullptr) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    if (n_allowed == nullptr && fixed_n <= k) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const dim3 block(kTopKBlock);
    const dim3 grid(queries);
    hipLaunchKernelGGL(
        nano_sparse_prefilter_topk_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        scores, n_allowed, fixed_n, candidate_keys, candidate_capacity,
        out_indices, queries, score_stride, k, sample_stride,
        candidate_counts
    );
    if (hipGetLastError() != hipSuccess) {
        return static_cast<int32_t>(hipGetLastError());
    }
    const dim3 sort_block(kSortBlock);
    const dim3 sort_grid(queries);
    hipLaunchKernelGGL(
        nano_sparse_sort_u32_kernel,
        sort_grid, sort_block, 0, static_cast<hipStream_t>(stream),
        out_indices, k
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_sparse_indexer_scores_f32(
    const float* q,
    const float* weights,
    const uint64_t* idx_table,
    float* scores,
    int32_t queries,
    int32_t score_stride,
    int32_t n_total,
    int32_t chunk_size,
    float weight_scale,
    void* stream
) {
    if (queries <= 0 || queries > kMaxQueries || n_total <= 0 ||
        score_stride < n_total || chunk_size <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const dim3 block(256);
    const dim3 grid((n_total + kKeyBlock - 1) / kKeyBlock);
    hipLaunchKernelGGL(
        nano_sparse_indexer_scores_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        q, weights, idx_table, scores,
        queries, score_stride, n_total, chunk_size, weight_scale
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_sparse_fill_dense_indices_u32(
    const int32_t* n_allowed,
    int32_t fixed_n,
    uint32_t* out,
    int32_t queries,
    int32_t stride,
    int32_t k,
    void* stream
) {
    if (queries <= 0 || stride < k || k <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const dim3 block(256);
    const dim3 grid(queries);
    hipLaunchKernelGGL(
        nano_sparse_fill_indices_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        n_allowed, fixed_n, out, queries, stride, k
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_sparse_attention_f32(
    const float* q,
    const uint32_t* indices,
    const int32_t* n_selected,
    int32_t fixed_n_selected,
    const uint64_t* k_table,
    const uint64_t* v_table,
    float* out,
    int32_t queries,
    int32_t n_head,
    int32_t index_stride,
    int32_t chunk_size,
    float scale,
    void* stream
) {
    if (queries <= 0 || n_head <= 0 || index_stride < kTopK ||
        chunk_size <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    if (n_selected == nullptr &&
        (fixed_n_selected <= 0 || fixed_n_selected > kTopK)) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const dim3 block(256);
    const dim3 grid(n_head, queries);
    hipLaunchKernelGGL(
        nano_sparse_attention_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        q, indices, n_selected, fixed_n_selected,
        k_table, v_table, out,
        queries, n_head, index_stride, chunk_size, scale
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_sparse_prompt_attention_f32(
    const float* q,
    const uint32_t* indices,
    const int32_t* n_selected,
    const uint64_t* k_table,
    const uint64_t* v_table,
    float* out,
    int32_t queries,
    int32_t n_head,
    int32_t index_stride,
    int32_t chunk_size,
    float scale_log2,
    void* stream
) {
    if (q == nullptr || indices == nullptr || n_selected == nullptr ||
        k_table == nullptr || v_table == nullptr || out == nullptr ||
        queries <= 0 || n_head != 16 || index_stride < kTopK ||
        chunk_size <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const dim3 block(128);
    const dim3 grid(static_cast<unsigned int>(queries));
    hipLaunchKernelGGL(
        nano_sparse_prompt_attention_wmma_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        q, indices, n_selected, k_table, v_table, out,
        index_stride, chunk_size, kTopK, scale_log2
    );
    return static_cast<int32_t>(hipGetLastError());
}

int32_t my_hip_nano_sparse_indexer_scores_prompt_wmma_f32(
    const float* iq,
    const float* iw,
    const uint64_t* idx_table,
    float* scores,
    int32_t queries,
    int32_t score_stride,
    int32_t n_total,
    int32_t chunk_size,
    float indexer_scale,
    void* stream
) {
    if (iq == nullptr || iw == nullptr || idx_table == nullptr ||
        scores == nullptr || queries <= 0 || queries > 16 ||
        score_stride < n_total || n_total <= 0 || chunk_size <= 0) {
        return static_cast<int32_t>(hipErrorInvalidValue);
    }
    const dim3 block(128);
    const dim3 grid(static_cast<unsigned int>((n_total + 127) / 128));
    hipLaunchKernelGGL(
        nano_sparse_indexer_scores_prompt_wmma_kernel,
        grid, block, 0, static_cast<hipStream_t>(stream),
        iq, iw, idx_table, scores, queries, score_stride, n_total,
        chunk_size, indexer_scale
    );
    return static_cast<int32_t>(hipGetLastError());
}

} // extern "C"
