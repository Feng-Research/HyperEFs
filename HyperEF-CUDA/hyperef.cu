/**
 * HyperEF CUDA - multi-GPU hypergraph coarsening pipeline.
 *
 * Pipeline (repeated for each of L coarsening levels):
 *   1. Run 4 distinct CliqueSampling variants (different sample_num formulas).
 *   2. Filter each variant separately, producing SV1..SV4 (each n x Ntot).
 *   3. Concatenate SV = [SV1 SV2 SV3 SV4] (n x 4*Ntot).
 *   4. QR + HSC + Eratio + Evec + Coarsening + Local Clustering on SV.
 *   5. Feed the coarsened hypergraph (ar, W, Neff) into the next level.
 *
 * Acceleration strategy:
 *   - The 4 (sampler + filter) legs run concurrently, one per GPU, driven by
 *     OpenMP. Each leg owns its CUDA stream, cuSPARSE/cuBLAS handles, and
 *     device buffers, so there is no cross-leg sync until the merge step.
 *   - SV1..SV4 are then gathered onto the master GPU (P2P when available,
 *     otherwise staged through host) and concatenated column-wise.
 *   - QR + HSC + Evec + Coarsening + Local Clustering run on the master GPU.
 *   - With fewer than 4 GPUs, variants are distributed round-robin and still
 *     launched concurrently as streams on the available devices.
 *
 * Usage:
 *   ./hyperef <input.hgr> <R> <L> <num_gpus>
 *   e.g.  ./hyperef data/sample.hgr 1.0 1 4
 */

#include <cuda_runtime.h>
#include <nvToolsExt.h>
#include <cublas_v2.h>
#include <cusparse.h>
#include <cusolverDn.h>

#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/sort.h>
#include <thrust/reduce.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/tuple.h>
#include <thrust/execution_policy.h>
#include <thrust/unique.h>
#include <thrust/binary_search.h>
#include <thrust/sequence.h>
#include <thrust/transform.h>
#include <thrust/fill.h>
#include <thrust/gather.h>
#include <thrust/copy.h>

#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <cfloat>
#include <numeric>
#include <algorithm>
#include <mutex>
#include <memory>
#include <atomic>
#ifdef _OPENMP
#include <omp.h>
#endif

#define CUDA_CHECK(call) do { cudaError_t e = call; if (e != cudaSuccess) { \
    printf("CUDA Error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); }} while(0)

#define CUBLAS_CHECK(call) do { cublasStatus_t s = call; if (s != CUBLAS_STATUS_SUCCESS) { \
    fprintf(stderr, "cuBLAS Error %s:%d: %s (%d)\n", __FILE__, __LINE__, cublasGetStatusName(s), (int)s); \
    exit(1); }} while(0)

#define CUSPARSE_CHECK(call) do { cusparseStatus_t s = call; if (s != CUSPARSE_STATUS_SUCCESS) { \
    printf("cuSPARSE Error %s:%d: %d\n", __FILE__, __LINE__, s); exit(1); }} while(0)

#define CUSOLVER_CHECK(call) do { cusolverStatus_t s = call; if (s != CUSOLVER_STATUS_SUCCESS) { \
    printf("cuSOLVER Error %s:%d: %d\n", __FILE__, __LINE__, s); exit(1); }} while(0)

#define BLOCK_SIZE 256

// ============================================================================
// Wall-clock timer (host) and event-based GPU timer
// ============================================================================

struct GpuTimer {
    cudaEvent_t start, stop;
    int device_id;
    GpuTimer() : device_id(-1) {
        CUDA_CHECK(cudaGetDevice(&device_id));
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
    }
    ~GpuTimer() {
        int cur; cudaGetDevice(&cur);
        cudaSetDevice(device_id);
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        cudaSetDevice(cur);
    }
    void Start(cudaStream_t s = 0) { cudaEventRecord(start, s); }
    float Stop(cudaStream_t s = 0) {
        float ms;
        cudaEventRecord(stop, s);
        cudaEventSynchronize(stop);
        cudaEventElapsedTime(&ms, start, stop);
        return ms;
    }
};

static inline double wall_ms(const std::chrono::steady_clock::time_point& t0) {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
}

// ============================================================================
// Stateless RNG
// ============================================================================

__device__ __forceinline__
float fast_random(uint64_t seed) {
    seed ^= seed >> 12;
    seed ^= seed << 25;
    seed ^= seed >> 27;
    seed *= 0x2545F4914F6CDD1DULL;
    return (seed >> 40) * 0x1.0p-24f;
}

// ============================================================================
// Per-variant sample_num formulas (must match Julia CliqueSampling1..4)
//   variant 1: sample_num = 1 always
//   variant 2: ax < 5000 ? max(1, ceil(0.02*ax)) : 100
//   variant 3: ax < 2500 ? max(1, ceil(0.04*ax)) : 100
//   variant 4: ax < 1250 ? max(1, ceil(0.08*ax)) : 100
// ============================================================================

// IMPORTANT: host and device MUST produce the same value for every (len, variant)
// pair. Mixing float/double here can disagree by 1 for boundary cases
// (e.g. variant 2 with len = 50: float -> 1, double -> 2). The host uses this
// count to size each edge's slot in d_I/d_J/d_V and the device uses it to
// decide how many samples to write into that slot. If they disagree, the
// device either writes past its slot (host underestimate) or leaves garbage
// in the unused tail (host overestimate). Either way the sampled COO ends up
// wrong, which silently corrupts the CSR. Force both paths through ceilf()
// so they evaluate identically.
__device__ __host__ __forceinline__
int compute_sample_num(int len, int variant) {
    if (variant == 1) return 1;
    float rate   = 0.0f;
    int   thresh = 0;
    if      (variant == 2) { rate = 0.02f; thresh = 5000; }
    else if (variant == 3) { rate = 0.04f; thresh = 2500; }
    else if (variant == 4) { rate = 0.08f; thresh = 1250; }
    else return 1;
    if (len >= thresh) return 100;
    int s = (int)ceilf(rate * (float)len);
    return s < 1 ? 1 : s;
}

// ============================================================================
// Sampling kernels (parameterized by variant + per-edge weight W)
// ============================================================================

__global__ void kernelSampleAllEdgesV(
    const int*     __restrict__ offsets,
    const int*     __restrict__ vertices,
    const int*     __restrict__ edge_ids,
    const int64_t* __restrict__ output_offsets,
    const float*   __restrict__ edge_w,
    int            num_edges,
    int            variant,
    uint64_t       seed,
    int*           __restrict__ out_I,
    int*           __restrict__ out_J,
    float*         __restrict__ out_V
) {
    int edge_idx = blockIdx.x;
    if (edge_idx >= num_edges) return;

    int edge_id    = edge_ids[edge_idx];
    int edge_start = offsets[edge_id];
    int edge_end   = offsets[edge_id + 1];
    int len        = edge_end - edge_start;
    if (len < 2) return;

    int tid = threadIdx.x;
    int64_t base_out = output_offsets[edge_idx];

    int sample_num    = compute_sample_num(len, variant);
    float W_e         = edge_w[edge_id];
    float equiv_w     = 2.0f * W_e / (len - 1);
    float total_w     = equiv_w * len;

    if (len == 2) {
        if (tid == 0) {
            int v0 = vertices[edge_start];
            int v1 = vertices[edge_start + 1];
            if (v0 > v1) { int t = v0; v0 = v1; v1 = t; }
            out_I[base_out] = v0;
            out_J[base_out] = v1;
            out_V[base_out] = equiv_w * equiv_w / total_w;
        }
        return;
    }

    int64_t total_samples = (int64_t)sample_num * (len - 1);
    uint64_t thread_seed  = seed ^ ((uint64_t)edge_idx << 32) ^ ((uint64_t)tid << 16);

    for (int64_t s = tid; s < total_samples; s += blockDim.x) {
        int i = s % (len - 1);

        float cumsum_i = equiv_w * (i + 1);
        float remaining = total_w - cumsum_i;
        float new_w    = equiv_w * remaining / total_w / sample_num;

        uint64_t local_seed = thread_seed ^ (s * 0x9E3779B97F4A7C15ULL);
        float r = fast_random(local_seed) * remaining + cumsum_i;

        int j = (int)ceilf(r / equiv_w) - 1;
        j = max(i + 1, min(j, len - 1));

        int vi = vertices[edge_start + i];
        int vj = vertices[edge_start + j];
        if (vi > vj) { int t = vi; vi = vj; vj = t; }

        int64_t out_idx = base_out + s;
        out_I[out_idx] = vi;
        out_J[out_idx] = vj;
        out_V[out_idx] = new_w;
    }
}

__global__ void kernelSampleLargeEdgeV(
    const int* __restrict__ offsets,
    const int* __restrict__ vertices,
    int        edge_id,
    int        sample_num,
    float      equiv_w,
    float      total_w,
    uint64_t   seed,
    int*       __restrict__ out_I,
    int*       __restrict__ out_J,
    float*     __restrict__ out_V,
    int64_t    base_offset,
    int        len
) {
    int edge_start = offsets[edge_id];
    int64_t total_samples = (int64_t)sample_num * (len - 1);

    int64_t tid    = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x  * blockDim.x;
    uint64_t thread_seed = seed ^ (tid * 0x9E3779B97F4A7C15ULL);

    for (int64_t s = tid; s < total_samples; s += stride) {
        int i = s % (len - 1);

        float cumsum_i  = equiv_w * (i + 1);
        float remaining = total_w - cumsum_i;
        float new_w     = equiv_w * remaining / total_w / sample_num;

        uint64_t local_seed = thread_seed ^ (s * 0xBB67AE8584CAA73BULL);
        float r = fast_random(local_seed) * remaining + cumsum_i;

        int j = (int)ceilf(r / equiv_w) - 1;
        j = max(i + 1, min(j, len - 1));

        int vi = vertices[edge_start + i];
        int vj = vertices[edge_start + j];
        if (vi > vj) { int t = vi; vi = vj; vj = t; }

        int64_t out_idx = base_offset + s;
        out_I[out_idx] = vi;
        out_J[out_idx] = vj;
        out_V[out_idx] = new_w;
    }
}

__global__ void kernelSymmetrize(
    const int*   __restrict__ in_I,
    const int*   __restrict__ in_J,
    const float* __restrict__ in_V,
    int64_t      n_in,
    int*         __restrict__ out_I,
    int*         __restrict__ out_J,
    float*       __restrict__ out_V
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_in) return;
    int   i = in_I[idx];
    int   j = in_J[idx];
    float v = in_V[idx];
    out_I[idx * 2]     = i;
    out_J[idx * 2]     = j;
    out_V[idx * 2]     = v;
    out_I[idx * 2 + 1] = j;
    out_J[idx * 2 + 1] = i;
    out_V[idx * 2 + 1] = v;
}

// ============================================================================
// CSR helper + Filter kernels
// ============================================================================

struct SparseMatrixCSR {
    thrust::device_vector<int>   rowptr;
    thrust::device_vector<int>   colind;
    thrust::device_vector<float> values;
    thrust::device_vector<float> degree_inv_sqrt;
    int     n_rows = 0;
    int     n_cols = 0;
    int64_t nnz    = 0;
    cusparseSpMatDescr_t descr = nullptr;
};

__global__ void kernelAddDiagonalCSR(
    const int*   __restrict__ rowptr,
    const int*   __restrict__ colind,
    float*       __restrict__ values,
    float        add_value,
    int          n
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;
    int start = rowptr[row];
    int end   = rowptr[row + 1];
    for (int i = start; i < end; i++) {
        if (colind[i] == row) { values[i] += add_value; break; }
    }
}

__global__ void kernelComputeRowSums(
    const int*   __restrict__ rowptr,
    const float* __restrict__ values,
    float*       __restrict__ row_sums,
    int          n
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;
    int start = rowptr[row];
    int end   = rowptr[row + 1];
    float sum = 0.0f;
    for (int i = start; i < end; i++) sum += values[i];
    row_sums[row] = sum;
}

__global__ void kernelComputeDegreeInvSqrt(
    const float* __restrict__ sums,
    float*       __restrict__ dinv,
    int          n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = sums[i];
    dinv[i] = (s > 1e-10f) ? rsqrtf(s) : 0.0f;
}

__global__ void kernelDiagonalScale(
    const float* __restrict__ diag,
    const float* __restrict__ in,
    float*       __restrict__ out,
    int          n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = diag[i] * in[i];
}

__global__ void kernelSubtractMean(float* __restrict__ v, float mean, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    v[i] -= mean;
}

__global__ void kernelNormalize(float* __restrict__ v, float inv_norm, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    v[i] *= inv_norm;
}

__global__ void kernelOrthogonalizeNormalize(
    float* __restrict__ v, float mean, float inv_norm, int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    v[i] = (v[i] - mean) * inv_norm;
}

__global__ void kernelCopyToMatrix(
    const float* __restrict__ v,
    float*       __restrict__ mat,
    int          vec_size,
    int          col_idx,
    int          n_rows
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= vec_size) return;
    mat[(int64_t)col_idx * n_rows + i] = v[i];
}

__global__ void kernelGenerateRandomVector(float* __restrict__ v, int n, uint64_t seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t local_seed = seed ^ ((uint64_t)i * 0x9E3779B97F4A7C15ULL);
    v[i] = (fast_random(local_seed) - 0.5f) * 2.0f;
}

// ============================================================================
// HSC + Coarsening + Local-clustering kernels
// ============================================================================

__global__ void kernelHSC(
    const float* __restrict__ Q,
    const int*   __restrict__ he_offsets,
    const int*   __restrict__ he_vertices,
    int          num_edges,
    int          n_rows,
    int          col_idx,
    float*       __restrict__ scores
) {
    int edge_idx = blockIdx.x;
    if (edge_idx >= num_edges) return;
    int start = he_offsets[edge_idx];
    int end   = he_offsets[edge_idx + 1];
    int len   = end - start;
    int tid   = threadIdx.x;

    float local_max = -FLT_MAX;
    float local_min =  FLT_MAX;
    const float* col_ptr = Q + (int64_t)col_idx * n_rows;
    for (int i = tid; i < len; i += blockDim.x) {
        int   node = he_vertices[start + i];
        float val  = col_ptr[node];
        local_max  = fmaxf(local_max, val);
        local_min  = fminf(local_min, val);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xFFFFFFFF, local_max, offset));
        local_min = fminf(local_min, __shfl_down_sync(0xFFFFFFFF, local_min, offset));
    }
    __shared__ float s_max[8];
    __shared__ float s_min[8];
    int lane    = tid & 31;
    int warp_id = tid >> 5;
    if (lane == 0) { s_max[warp_id] = local_max; s_min[warp_id] = local_min; }
    __syncthreads();
    if (tid == 0) {
        int num_warps = (blockDim.x + 31) / 32;
        float fmax = s_max[0], fmin = s_min[0];
        for (int w = 1; w < num_warps; w++) {
            fmax = fmaxf(fmax, s_max[w]);
            fmin = fminf(fmin, s_min[w]);
        }
        float diff = fmax - fmin;
        scores[edge_idx] = diff * diff;
    }
}

__global__ void kernelMaxRatioPerRow(
    const float* __restrict__ Eratio_p,
    int          num_edges,
    int          Ntot,
    float*       __restrict__ Evec
) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= num_edges) return;
    float m = -FLT_MAX;
    const float* row = Eratio_p + (int64_t)e * Ntot;
    for (int j = 0; j < Ntot; j++) m = fmaxf(m, row[j]);
    Evec[e] = m;
}

__global__ void kernelAddNeff(
    float*       __restrict__ Evec,
    const float* __restrict__ Neff,
    const int*   __restrict__ he_offsets,
    const int*   __restrict__ he_vertices,
    int          num_edges
) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= num_edges) return;
    int s = he_offsets[e];
    int t = he_offsets[e + 1];
    float acc = 0.0f;
    for (int i = s; i < t; i++) {
        acc += Neff[he_vertices[i]];
    }
    Evec[e] += acc;
}

__global__ void kernelNormalizeAndThreshold(
    const float* __restrict__ Evec,
    float*       __restrict__ P,
    float        inv_max_evec,
    float        RT,
    int*         __restrict__ below_threshold,
    int          num_edges
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_edges) return;
    float ev = Evec[i];
    P[i] = ev * inv_max_evec;
    below_threshold[i] = (ev <= RT) ? 1 : 0;
}

__global__ void kernelUpdateWeights(
    float*       __restrict__ W,
    const float* __restrict__ P,
    const int*   __restrict__ PosP,
    int          Nsample
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Nsample) return;
    int   e   = PosP[i];
    float p_v = P[e];
    W[e] *= (1.0f + 1.0f / p_v);
}

__global__ void kernelRemapVertices(
    const int* __restrict__ he_offsets,
    const int* __restrict__ he_vertices,
    const int* __restrict__ idx_map,
    int        num_edges,
    int*       __restrict__ remapped
) {
    int eid = blockIdx.x * blockDim.x + threadIdx.x;
    if (eid >= num_edges) return;
    int s = he_offsets[eid];
    int t = he_offsets[eid + 1];
    for (int i = s; i < t; i++) remapped[i] = idx_map[he_vertices[i]];
}

#define SMALL_EDGE_LIMIT 128

__global__ void kernelComputeEdgeSignatureSmall(
    const int* __restrict__ offsets,
    const int* __restrict__ remapped_verts,
    int        num_edges,
    unsigned long long* __restrict__ hashes,
    int*       __restrict__ cards
) {
    int eid = blockIdx.x * blockDim.x + threadIdx.x;
    if (eid >= num_edges) return;
    int s = offsets[eid];
    int t = offsets[eid + 1];
    int len = t - s;
    if (len > SMALL_EDGE_LIMIT) return;
    unsigned long long hash = 0;
    int card = 0;
    for (int i = s; i < t; i++) {
        int v = remapped_verts[i];
        bool dup = false;
        for (int j = s; j < i; j++) {
            if (remapped_verts[j] == v) { dup = true; break; }
        }
        if (!dup) {
            unsigned long long vh = (unsigned long long)(v + 1) * 0x9E3779B97F4A7C15ULL;
            vh ^= vh >> 33; vh *= 0xFF51AFD7ED558CCDULL; vh ^= vh >> 33;
            hash += vh;
            card++;
        }
    }
    hashes[eid] = hash;
    cards[eid]  = card;
}

__global__ void kernelComputeEdgeSignatureLarge(
    const int* __restrict__ offsets,
    const int* __restrict__ remapped_verts,
    const int* __restrict__ large_edge_ids,
    int        num_large,
    unsigned long long* __restrict__ hashes,
    int*       __restrict__ cards
) {
    int pos = blockIdx.x;
    if (pos >= num_large) return;
    int eid = large_edge_ids[pos];
    int s   = offsets[eid];
    int t   = offsets[eid + 1];
    int len = t - s;

    extern __shared__ int s_ht[];
    int capacity = 1;
    while (capacity < len * 2) capacity <<= 1;
    for (int i = threadIdx.x; i < capacity; i += blockDim.x) s_ht[i] = 0;

    __shared__ unsigned long long s_hash;
    __shared__ int                s_card;
    if (threadIdx.x == 0) { s_hash = 0; s_card = 0; }
    __syncthreads();

    for (int i = threadIdx.x; i < len; i += blockDim.x) {
        int v   = remapped_verts[s + i];
        int key = v + 1;
        unsigned int h = (unsigned int)(v * 2654435761u) & (capacity - 1);
        while (true) {
            int existing = atomicCAS(&s_ht[h], 0, key);
            if (existing == 0) {
                unsigned long long vh = (unsigned long long)key * 0x9E3779B97F4A7C15ULL;
                vh ^= vh >> 33; vh *= 0xFF51AFD7ED558CCDULL; vh ^= vh >> 33;
                atomicAdd(&s_hash, vh);
                atomicAdd(&s_card, 1);
                break;
            } else if (existing == key) {
                break;
            } else {
                h = (h + 1) & (capacity - 1);
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        hashes[eid] = s_hash;
        cards[eid]  = s_card;
    }
}

__global__ void kernelComputeCentroids(
    const float* __restrict__ d_SV,
    const int*   __restrict__ d_idx,
    float*       __restrict__ centroids,
    int*         __restrict__ counts,
    int          n,
    int          dims
) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n) return;
    int c = d_idx[v] - 1;
    atomicAdd(&counts[c], 1);
    for (int d = 0; d < dims; d++) {
        atomicAdd(&centroids[c * dims + d], d_SV[(long long)d * n + v]);
    }
}

__global__ void kernelDivideCentroids(
    float*       __restrict__ centroids,
    const int*   __restrict__ counts,
    int          nclusters,
    int          dims
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nclusters * dims) return;
    int c = i / dims;
    float cnt = (float)counts[c];
    if (cnt > 0.0f) centroids[i] /= cnt;
}

__global__ void kernelLocalClustering(
    const int*   __restrict__ d_fdz,
    int          n_fdz,
    int*         __restrict__ d_idx,
    const float* __restrict__ d_SV,
    const float* __restrict__ centroids,
    const float* __restrict__ d_invQH,
    int          n,
    int          dims,
    const int*   __restrict__ nbr_offsets,
    const int*   __restrict__ nbr_ids,
    int          val,
    float*       __restrict__ d_Neff
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_fdz) return;
    int v       = d_fdz[t];
    int iso_id  = d_idx[v];
    int iso_loc = iso_id - val;
    int ns = nbr_offsets[iso_loc];
    int ne = nbr_offsets[iso_loc + 1];
    if (ns == ne) return;

    float best_dist = FLT_MAX;
    int   best_id   = iso_id;
    for (int ni = ns; ni < ne; ni++) {
        int neigh = nbr_ids[ni];
        float dist = -FLT_MAX;
        for (int d = 0; d < dims; d++) {
            float sv_v  = d_SV[(long long)d * n + v];
            float cent  = centroids[(neigh - 1) * dims + d];
            float delta = fabsf(cent - sv_v);
            float scaled = delta * d_invQH[d];
            if (scaled > dist) dist = scaled;
        }
        if (dist < best_dist) { best_dist = dist; best_id = neigh; }
    }
    float inc = d_Neff[iso_id - 1];
    d_idx[v] = best_id;
    atomicAdd(&d_Neff[best_id - 1], inc);
}

// ============================================================================
// COO -> CSR conversion (stream-aware via thrust execution policy)
// Note: caller is expected to have set the correct device before calling.
// ============================================================================

static void convertCOOtoCSR(
    thrust::device_vector<int>&   d_row,
    thrust::device_vector<int>&   d_col,
    thrust::device_vector<float>& d_val,
    int                           n_rows,
    int                           n_cols,
    SparseMatrixCSR&              csr
) {
    int64_t nnz = d_row.size();
    auto keys = thrust::make_zip_iterator(thrust::make_tuple(d_row.begin(), d_col.begin()));
    thrust::sort_by_key(thrust::device, keys, keys + nnz, d_val.begin());

    csr.rowptr.resize(n_rows + 1);
    csr.colind.resize(nnz);
    csr.values.resize(nnz);
    csr.degree_inv_sqrt.resize(n_rows, 0.0f);
    csr.n_rows = n_rows;
    csr.n_cols = n_cols;
    csr.nnz    = nnz;

    thrust::transform(d_row.begin(), d_row.end(), d_row.begin(),
                      [] __device__ (int x) { return x - 1; });
    thrust::transform(d_col.begin(), d_col.end(), csr.colind.begin(),
                      [] __device__ (int x) { return x - 1; });
    thrust::copy(d_val.begin(), d_val.end(), csr.values.begin());

    thrust::device_vector<int> row_indices(n_rows);
    thrust::sequence(row_indices.begin(), row_indices.end(), 0);
    thrust::lower_bound(d_row.begin(), d_row.end(),
                        row_indices.begin(), row_indices.end(),
                        csr.rowptr.begin());
    csr.rowptr[n_rows] = nnz;
}

// ============================================================================
// File I/O
// ============================================================================

static void readHypergraph(const std::string& filename,
                           std::vector<int>& offsets,
                           std::vector<int>& vertices,
                           int& max_vertex_id) {
    std::ifstream file(filename);
    std::string line;
    bool first = true;
    offsets.push_back(0);
    max_vertex_id = 0;
    while (std::getline(file, line)) {
        if (first) { first = false; continue; }
        if (line.empty()) continue;
        std::istringstream iss(line);
        int v;
        while (iss >> v) {
            vertices.push_back(v);
            max_vertex_id = std::max(max_vertex_id, v);
        }
        offsets.push_back((int)vertices.size());
    }
}

// ============================================================================
// Per-variant sample budget (host side, must mirror compute_sample_num exactly)
// ============================================================================

static inline int64_t host_sample_count(int len, int variant) {
    int sample_num = compute_sample_num(len, variant);
    return (len == 2) ? 1 : (int64_t)sample_num * (len - 1);
}

// ============================================================================
// SamplerVariant: encapsulates the per-leg GPU context + handles
// ============================================================================

struct SamplerVariant {
    int             variant_id   = 0;  // 1..4
    int             device_id    = 0;  // physical GPU
    cudaStream_t    stream       = nullptr;
    cusparseHandle_t cusparse    = nullptr;
    cublasHandle_t   cublas      = nullptr;

    // Output (lives on `device_id`)
    float*          d_SV         = nullptr;
    int             n            = 0;
    int             Ntot         = 0;

    // Per-leg timing
    float           t_alloc_h2d  = 0.0f;
    float           t_sampling   = 0.0f;
    float           t_aggregate  = 0.0f;
    float           t_symm_agg   = 0.0f;
    float           t_csr        = 0.0f;
    float           t_filter     = 0.0f;
    float           t_total      = 0.0f;
};

static void setupVariant(SamplerVariant& v, int variant_id, int device_id) {
    v.variant_id = variant_id;
    v.device_id  = device_id;
    CUDA_CHECK(cudaSetDevice(device_id));
    CUDA_CHECK(cudaStreamCreateWithFlags(&v.stream, cudaStreamNonBlocking));
    CUSPARSE_CHECK(cusparseCreate(&v.cusparse));
    CUSPARSE_CHECK(cusparseSetStream(v.cusparse, v.stream));
    cublasStatus_t cb = cublasCreate(&v.cublas);
    if (cb != CUBLAS_STATUS_SUCCESS) {
        std::cerr << "cublasCreate failed for CliqueSampling variant " << variant_id
                  << " on CUDA device " << device_id << ": "
                  << cublasGetStatusName(cb) << " (" << (int)cb << ")\n"
                  << "  Common fixes: (1) nvidia-smi — check another job is not holding GPU "
                  << device_id << "; (2) try CUDA_VISIBLE_DEVICES=0,2,3,4 to skip a bad GPU;\n"
                  << "  (3) conda deactivate — mixed conda CUDA libs often break multi-GPU cuBLAS.\n";
        exit(1);
    }
    CUBLAS_CHECK(cublasSetStream(v.cublas, v.stream));
}

static void destroyVariant(SamplerVariant& v) {
    CUDA_CHECK(cudaSetDevice(v.device_id));
    if (v.d_SV) { CUDA_CHECK(cudaFree(v.d_SV)); v.d_SV = nullptr; }
    if (v.cublas)   { CUBLAS_CHECK(cublasDestroy(v.cublas));     v.cublas   = nullptr; }
    if (v.cusparse) { CUSPARSE_CHECK(cusparseDestroy(v.cusparse)); v.cusparse = nullptr; }
    if (v.stream)   { CUDA_CHECK(cudaStreamDestroy(v.stream));    v.stream   = nullptr; }
}

// ============================================================================
// runSamplingAndFilter: executes one (sampling + filter) leg on its own GPU.
// On entry, expects the caller to have set the correct device.
// On exit, v.d_SV is a freshly cudaMalloc'd n*Ntot float buffer on v.device_id.
// ============================================================================

static void runSamplingAndFilter(
    SamplerVariant&               v,
    const std::vector<int>&       h_offsets,
    const std::vector<int>&       h_vertices,
    const std::vector<float>&     h_W,
    int                           max_vertex_id,
    int                           SmS,
    int                           initial,
    int                           interval,
    uint64_t                      base_seed
) {
    auto t0 = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaSetDevice(v.device_id));

    const int num_edges  = (int)h_offsets.size() - 1;
    const int total_refs = (int)h_vertices.size();
    cudaStream_t s = v.stream;

    // --- Partition edges into small (block-per-edge) and large (multi-block) -------
    std::vector<int> small_ids, large_ids;
    const int large_threshold = 32768;
    for (int i = 0; i < num_edges; i++) {
        int len = h_offsets[i + 1] - h_offsets[i];
        if (len <= large_threshold) small_ids.push_back(i);
        else                        large_ids.push_back(i);
    }
    std::vector<int64_t> small_offsets_vec(small_ids.size());
    std::vector<int64_t> large_offsets_vec(large_ids.size());
    int64_t total_small = 0, total_large = 0;
    for (size_t i = 0; i < small_ids.size(); i++) {
        int len = h_offsets[small_ids[i] + 1] - h_offsets[small_ids[i]];
        small_offsets_vec[i] = total_small;
        total_small += host_sample_count(len, v.variant_id);
    }
    for (size_t i = 0; i < large_ids.size(); i++) {
        int len = h_offsets[large_ids[i] + 1] - h_offsets[large_ids[i]];
        large_offsets_vec[i] = total_small + total_large;
        total_large += host_sample_count(len, v.variant_id);
    }
    int64_t total_samples = total_small + total_large;

    // --- Allocate + H2D ------------------------------------------------------------
    auto ta = std::chrono::steady_clock::now();
    int*     d_offsets        = nullptr;
    int*     d_vertices       = nullptr;
    int*     d_small_ids      = nullptr;
    int64_t* d_small_offsets  = nullptr;
    float*   d_W              = nullptr;
    CUDA_CHECK(cudaMallocAsync(&d_offsets,       (num_edges + 1) * sizeof(int),       s));
    CUDA_CHECK(cudaMallocAsync(&d_vertices,      total_refs      * sizeof(int),       s));
    CUDA_CHECK(cudaMallocAsync(&d_small_ids,     small_ids.size() * sizeof(int),      s));
    CUDA_CHECK(cudaMallocAsync(&d_small_offsets, small_ids.size() * sizeof(int64_t),  s));
    CUDA_CHECK(cudaMallocAsync(&d_W,             num_edges        * sizeof(float),    s));

    thrust::device_vector<int>   d_I(total_samples);
    thrust::device_vector<int>   d_J(total_samples);
    thrust::device_vector<float> d_V(total_samples);

    CUDA_CHECK(cudaMemcpyAsync(d_offsets,       h_offsets.data(),
                               (num_edges + 1) * sizeof(int), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(d_vertices,      h_vertices.data(),
                               total_refs      * sizeof(int), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(d_small_ids,     small_ids.data(),
                               small_ids.size() * sizeof(int), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(d_small_offsets, small_offsets_vec.data(),
                               small_ids.size() * sizeof(int64_t), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(d_W,             h_W.data(),
                               num_edges       * sizeof(float), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    v.t_alloc_h2d = (float)wall_ms(ta);

    // --- Sample --------------------------------------------------------------------
    auto ts = std::chrono::steady_clock::now();
    uint64_t seed = base_seed ^ (0xA5A5A5A5A5A5A5A5ULL * (uint64_t)v.variant_id);

    if (!small_ids.empty()) {
        kernelSampleAllEdgesV<<<(int)small_ids.size(), 256, 0, s>>>(
            d_offsets, d_vertices, d_small_ids, d_small_offsets, d_W,
            (int)small_ids.size(), v.variant_id, seed,
            thrust::raw_pointer_cast(d_I.data()),
            thrust::raw_pointer_cast(d_J.data()),
            thrust::raw_pointer_cast(d_V.data()));
    }
    for (size_t i = 0; i < large_ids.size(); i++) {
        int eid = large_ids[i];
        int len = h_offsets[eid + 1] - h_offsets[eid];
        int sample_num = compute_sample_num(len, v.variant_id);
        float W_e = h_W[eid];
        float equiv_w = 2.0f * W_e / (len - 1);
        float total_w = equiv_w * len;
        int64_t n_samples = host_sample_count(len, v.variant_id);
        int blocks = (int)std::min((int64_t)((n_samples + 511) / 512), (int64_t)65535);
        kernelSampleLargeEdgeV<<<blocks, 512, 0, s>>>(
            d_offsets, d_vertices, eid, sample_num, equiv_w, total_w,
            seed + (uint64_t)i * 0x100000000ULL,
            thrust::raw_pointer_cast(d_I.data()),
            thrust::raw_pointer_cast(d_J.data()),
            thrust::raw_pointer_cast(d_V.data()),
            large_offsets_vec[i], len);
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
    v.t_sampling = (float)wall_ms(ts);

    // --- Aggregate (sort + reduce_by_key) ------------------------------------------
    auto tg = std::chrono::steady_clock::now();
    auto keys_in = thrust::make_zip_iterator(thrust::make_tuple(d_I.begin(), d_J.begin()));
    thrust::sort_by_key(thrust::cuda::par.on(s), keys_in, keys_in + total_samples, d_V.begin());

    thrust::device_vector<int>   d_I_agg(total_samples);
    thrust::device_vector<int>   d_J_agg(total_samples);
    thrust::device_vector<float> d_V_agg(total_samples);
    auto out_keys = thrust::make_zip_iterator(thrust::make_tuple(d_I_agg.begin(), d_J_agg.begin()));
    auto rk_res = thrust::reduce_by_key(thrust::cuda::par.on(s),
                                        keys_in, keys_in + total_samples, d_V.begin(),
                                        out_keys, d_V_agg.begin());
    int64_t n_unique = rk_res.first - out_keys;
    d_I_agg.resize(n_unique);
    d_J_agg.resize(n_unique);
    d_V_agg.resize(n_unique);
    d_I.clear(); d_I.shrink_to_fit();
    d_J.clear(); d_J.shrink_to_fit();
    d_V.clear(); d_V.shrink_to_fit();
    CUDA_CHECK(cudaStreamSynchronize(s));
    v.t_aggregate = (float)wall_ms(tg);

    // --- Symmetrize + final aggregation --------------------------------------------
    auto ty = std::chrono::steady_clock::now();
    int64_t n_sym = n_unique * 2;
    thrust::device_vector<int>   d_I_sym(n_sym);
    thrust::device_vector<int>   d_J_sym(n_sym);
    thrust::device_vector<float> d_V_sym(n_sym);
    int blocks_sym = (n_unique + 255) / 256;
    kernelSymmetrize<<<blocks_sym, 256, 0, s>>>(
        thrust::raw_pointer_cast(d_I_agg.data()),
        thrust::raw_pointer_cast(d_J_agg.data()),
        thrust::raw_pointer_cast(d_V_agg.data()),
        n_unique,
        thrust::raw_pointer_cast(d_I_sym.data()),
        thrust::raw_pointer_cast(d_J_sym.data()),
        thrust::raw_pointer_cast(d_V_sym.data()));
    d_I_agg.clear(); d_I_agg.shrink_to_fit();
    d_J_agg.clear(); d_J_agg.shrink_to_fit();
    d_V_agg.clear(); d_V_agg.shrink_to_fit();

    auto sym_keys = thrust::make_zip_iterator(thrust::make_tuple(d_I_sym.begin(), d_J_sym.begin()));
    thrust::sort_by_key(thrust::cuda::par.on(s), sym_keys, sym_keys + n_sym, d_V_sym.begin());
    thrust::device_vector<int>   d_row_final(n_sym);
    thrust::device_vector<int>   d_col_final(n_sym);
    thrust::device_vector<float> d_val_final(n_sym);
    auto final_keys = thrust::make_zip_iterator(thrust::make_tuple(d_row_final.begin(), d_col_final.begin()));
    auto rk2 = thrust::reduce_by_key(thrust::cuda::par.on(s),
                                     sym_keys, sym_keys + n_sym, d_V_sym.begin(),
                                     final_keys, d_val_final.begin());
    int64_t n_final = rk2.first - final_keys;
    d_row_final.resize(n_final);
    d_col_final.resize(n_final);
    d_val_final.resize(n_final);
    d_I_sym.clear(); d_I_sym.shrink_to_fit();
    d_J_sym.clear(); d_J_sym.shrink_to_fit();
    d_V_sym.clear(); d_V_sym.shrink_to_fit();

    // Inject structural diagonal so kernelAddDiagonalCSR has something to update.
    {
        int64_t base = (int64_t)n_final;
        d_row_final.resize(base + max_vertex_id);
        d_col_final.resize(base + max_vertex_id);
        d_val_final.resize(base + max_vertex_id);
        thrust::sequence(thrust::cuda::par.on(s),
                         d_row_final.begin() + base, d_row_final.end(), 1);
        thrust::copy(thrust::cuda::par.on(s),
                     d_row_final.begin() + base, d_row_final.end(),
                     d_col_final.begin() + base);
        thrust::fill(thrust::cuda::par.on(s),
                     d_val_final.begin() + base, d_val_final.end(), 0.0f);
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
    v.t_symm_agg = (float)wall_ms(ty);

    // --- COO -> CSR ---------------------------------------------------------------
    auto tc = std::chrono::steady_clock::now();
    SparseMatrixCSR csr;
    convertCOOtoCSR(d_row_final, d_col_final, d_val_final,
                    max_vertex_id, max_vertex_id, csr);
    CUDA_CHECK(cudaStreamSynchronize(s));
    v.t_csr = (float)wall_ms(tc);

    // Free sampling-only buffers ASAP
    CUDA_CHECK(cudaFreeAsync(d_offsets,       s));
    CUDA_CHECK(cudaFreeAsync(d_vertices,      s));
    CUDA_CHECK(cudaFreeAsync(d_small_ids,     s));
    CUDA_CHECK(cudaFreeAsync(d_small_offsets, s));
    CUDA_CHECK(cudaFreeAsync(d_W,             s));

    // --- Filter (cuSPARSE SpMV loop) ----------------------------------------------
    auto tf = std::chrono::steady_clock::now();

    int n    = csr.n_rows;
    int Ntot = (SmS - initial) / interval;
    v.n = n;
    v.Ntot = Ntot;

    int blocks_n = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    kernelAddDiagonalCSR<<<blocks_n, BLOCK_SIZE, 0, s>>>(
        thrust::raw_pointer_cast(csr.rowptr.data()),
        thrust::raw_pointer_cast(csr.colind.data()),
        thrust::raw_pointer_cast(csr.values.data()),
        0.1f, n);

    thrust::device_vector<float> row_sums(n);
    kernelComputeRowSums<<<blocks_n, BLOCK_SIZE, 0, s>>>(
        thrust::raw_pointer_cast(csr.rowptr.data()),
        thrust::raw_pointer_cast(csr.values.data()),
        thrust::raw_pointer_cast(row_sums.data()),
        n);
    kernelComputeDegreeInvSqrt<<<blocks_n, BLOCK_SIZE, 0, s>>>(
        thrust::raw_pointer_cast(row_sums.data()),
        thrust::raw_pointer_cast(csr.degree_inv_sqrt.data()),
        n);

    CUSPARSE_CHECK(cusparseCreateCsr(
        &csr.descr, n, n, csr.nnz,
        thrust::raw_pointer_cast(csr.rowptr.data()),
        thrust::raw_pointer_cast(csr.colind.data()),
        thrust::raw_pointer_cast(csr.values.data()),
        CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
        CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));

    thrust::device_vector<float> sm(n), sm_t1(n), sm_t2(n);

    // Match Julia: GBVector(2 .* rand(n) .- 1) ~ Uniform(-1, 1) -- reseeded per leg.
    kernelGenerateRandomVector<<<blocks_n, BLOCK_SIZE, 0, s>>>(
        thrust::raw_pointer_cast(sm.data()), n, base_seed + 1 + (uint64_t)v.variant_id);

    // Center + normalize initial vector
    float sum_val = thrust::reduce(thrust::cuda::par.on(s),
                                   sm.begin(), sm.end(), 0.0f, thrust::plus<float>());
    float mean_val = sum_val / n;
    kernelSubtractMean<<<blocks_n, BLOCK_SIZE, 0, s>>>(
        thrust::raw_pointer_cast(sm.data()), mean_val, n);

    float norm_sq;
    CUBLAS_CHECK(cublasSdot(v.cublas, n,
                            thrust::raw_pointer_cast(sm.data()), 1,
                            thrust::raw_pointer_cast(sm.data()), 1,
                            &norm_sq));
    float inv_norm = 1.0f / sqrtf(norm_sq);
    kernelNormalize<<<blocks_n, BLOCK_SIZE, 0, s>>>(
        thrust::raw_pointer_cast(sm.data()), inv_norm, n);

    cusparseDnVecDescr_t vec_in, vec_out;
    CUSPARSE_CHECK(cusparseCreateDnVec(&vec_in,  n,
                                       thrust::raw_pointer_cast(sm_t1.data()), CUDA_R_32F));
    CUSPARSE_CHECK(cusparseCreateDnVec(&vec_out, n,
                                       thrust::raw_pointer_cast(sm_t2.data()), CUDA_R_32F));
    float alpha = 1.0f, beta = 0.0f;
    size_t buffer_size = 0;
    CUSPARSE_CHECK(cusparseSpMV_bufferSize(
        v.cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha, csr.descr, vec_in, &beta, vec_out,
        CUDA_R_32F, CUSPARSE_SPMV_ALG_DEFAULT, &buffer_size));
    void* d_buffer = nullptr;
    CUDA_CHECK(cudaMallocAsync(&d_buffer, buffer_size, s));

    // Allocate the leg's output SV buffer (raw cudaMalloc -- we will hand off pointer)
    CUDA_CHECK(cudaMalloc(&v.d_SV, (size_t)n * Ntot * sizeof(float)));
    CUDA_CHECK(cudaMemsetAsync(v.d_SV, 0, (size_t)n * Ntot * sizeof(float), s));

    int output_col = 0;
    for (int loop = 1; loop <= SmS; loop++) {
        kernelDiagonalScale<<<blocks_n, BLOCK_SIZE, 0, s>>>(
            thrust::raw_pointer_cast(csr.degree_inv_sqrt.data()),
            thrust::raw_pointer_cast(sm.data()),
            thrust::raw_pointer_cast(sm_t1.data()),
            n);
        CUSPARSE_CHECK(cusparseDnVecSetValues(vec_in,  thrust::raw_pointer_cast(sm_t1.data())));
        CUSPARSE_CHECK(cusparseDnVecSetValues(vec_out, thrust::raw_pointer_cast(sm_t2.data())));
        CUSPARSE_CHECK(cusparseSpMV(
            v.cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE,
            &alpha, csr.descr, vec_in, &beta, vec_out,
            CUDA_R_32F, CUSPARSE_SPMV_ALG_DEFAULT, d_buffer));
        kernelDiagonalScale<<<blocks_n, BLOCK_SIZE, 0, s>>>(
            thrust::raw_pointer_cast(csr.degree_inv_sqrt.data()),
            thrust::raw_pointer_cast(sm_t2.data()),
            thrust::raw_pointer_cast(sm.data()),
            n);

        sum_val = thrust::reduce(thrust::cuda::par.on(s),
                                 sm.begin(), sm.end(), 0.0f, thrust::plus<float>());
        mean_val = sum_val / n;
        CUBLAS_CHECK(cublasSdot(v.cublas, n,
                                thrust::raw_pointer_cast(sm.data()), 1,
                                thrust::raw_pointer_cast(sm.data()), 1,
                                &norm_sq));
        float adj = norm_sq - n * mean_val * mean_val;
        inv_norm = 1.0f / sqrtf(adj > 0 ? adj : 1e-10f);
        kernelOrthogonalizeNormalize<<<blocks_n, BLOCK_SIZE, 0, s>>>(
            thrust::raw_pointer_cast(sm.data()), mean_val, inv_norm, n);

        if (loop >= initial && (loop - initial) % interval == 0) {
            kernelCopyToMatrix<<<blocks_n, BLOCK_SIZE, 0, s>>>(
                thrust::raw_pointer_cast(sm.data()),
                v.d_SV, n, output_col, n);
            output_col++;
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(s));

    CUSPARSE_CHECK(cusparseDestroyDnVec(vec_in));
    CUSPARSE_CHECK(cusparseDestroyDnVec(vec_out));
    CUSPARSE_CHECK(cusparseDestroySpMat(csr.descr));
    CUDA_CHECK(cudaFreeAsync(d_buffer, s));
    CUDA_CHECK(cudaStreamSynchronize(s));

    v.t_filter = (float)wall_ms(tf);
    v.t_total  = (float)wall_ms(t0);
}

// ============================================================================
// concatenateSV: pulls SV1..SV4 from each leg's GPU onto the master GPU
// and concatenates column-wise into one (n x 4*Ntot) buffer.
// Uses cudaMemcpyPeerAsync when possible; otherwise stages through host.
// ============================================================================

static float* concatenateSV(
    std::vector<SamplerVariant>& vars,
    int                          master_device,
    int&                         out_n,
    int&                         out_dims_total,
    float&                       transfer_ms
) {
    const int nvars = (int)vars.size();
    const int n     = vars[0].n;
    const int Ntot  = vars[0].Ntot;
    out_n          = n;
    out_dims_total = Ntot * nvars;

    auto t0 = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaSetDevice(master_device));
    float* d_SV = nullptr;
    CUDA_CHECK(cudaMalloc(&d_SV, (size_t)n * out_dims_total * sizeof(float)));

    for (int k = 0; k < nvars; k++) {
        SamplerVariant& v = vars[k];
        float* dst = d_SV + (size_t)k * Ntot * n;
        size_t bytes = (size_t)n * Ntot * sizeof(float);

        if (v.device_id == master_device) {
            CUDA_CHECK(cudaMemcpy(dst, v.d_SV, bytes, cudaMemcpyDeviceToDevice));
        } else {
            int can_p2p = 0;
            CUDA_CHECK(cudaDeviceCanAccessPeer(&can_p2p, master_device, v.device_id));
            if (can_p2p) {
                // Enable P2P from master->v.device_id (may already be enabled)
                cudaError_t e = cudaDeviceEnablePeerAccess(v.device_id, 0);
                if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) {
                    (void)cudaGetLastError();
                    can_p2p = 0;
                }
            }
            if (can_p2p) {
                CUDA_CHECK(cudaMemcpyPeer(dst, master_device, v.d_SV, v.device_id, bytes));
            } else {
                // Fallback: stage through pinned host
                std::vector<float> h_stage((size_t)n * Ntot);
                CUDA_CHECK(cudaSetDevice(v.device_id));
                CUDA_CHECK(cudaMemcpy(h_stage.data(), v.d_SV, bytes, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaSetDevice(master_device));
                CUDA_CHECK(cudaMemcpy(dst, h_stage.data(), bytes, cudaMemcpyHostToDevice));
            }
        }
    }
    transfer_ms = (float)wall_ms(t0);
    return d_SV;
}

// ============================================================================
// Output of one coarsening level
// ============================================================================

struct CoarseningResult {
    std::vector<int>   new_offsets;
    std::vector<int>   new_vertices;
    std::vector<float> new_W;
    std::vector<float> new_Neff;
    int                new_max_vertex_id = 0;
    std::vector<float> Evec_host;
    // Timing
    float t_sample_filter_parallel = 0.0f;   // wall time for the 4-leg parallel section
    float t_sample_filter_serial   = 0.0f;   // sum of per-leg total times (would-be serial)
    float t_transfer_concat        = 0.0f;
    float t_qr                     = 0.0f;
    float t_hsc                    = 0.0f;
    float t_evec                   = 0.0f;
    float t_coarsen                = 0.0f;
    float t_local_cluster          = 0.0f;
    float t_build_next             = 0.0f;
    float t_level_total            = 0.0f;
};

// ============================================================================
// processLevel: runs ONE coarsening iteration.
// ============================================================================

static void processLevel(
    int                          level_idx,
    const std::vector<int>&      h_offsets,
    const std::vector<int>&      h_vertices,
    const std::vector<float>&    h_W_in,
    const std::vector<float>&    h_Neff_in,
    int                          max_vertex_id,
    std::vector<SamplerVariant>& variants,
    int                          master_device,
    cusparseHandle_t             master_cusparse,
    cublasHandle_t               master_cublas,
    cusolverDnHandle_t           master_cusolver,
    float                        R_param,
    int                          SmS,
    int                          initial,
    int                          interval,
    int                          gpu_ht_limit,
    uint64_t                     base_seed,
    CoarseningResult&            out
) {
    auto t_level0 = std::chrono::steady_clock::now();
    const int num_edges = (int)h_offsets.size() - 1;

    std::cout << "\n============================================================\n";
    std::cout << "LEVEL " << level_idx
              << " | edges=" << num_edges
              << " | vertices=" << max_vertex_id << std::endl;
    std::cout << "============================================================\n";

    // -----------------------------------------------------------------------
    // PHASE 1+2 (parallel across 4 GPUs):
    //   each variant does sampling + filter, producing SV_k (n x Ntot)
    // -----------------------------------------------------------------------
    std::cout << "\n--- PHASE 1+2: 4-WAY PARALLEL SAMPLING + FILTERING ---\n";
    auto tp0 = std::chrono::steady_clock::now();

#ifdef _OPENMP
    int n_legs = (int)variants.size();
    #pragma omp parallel for num_threads(n_legs) schedule(static, 1)
    for (int k = 0; k < n_legs; k++) {
        runSamplingAndFilter(
            variants[k], h_offsets, h_vertices, h_W_in, max_vertex_id,
            SmS, initial, interval, base_seed + (uint64_t)level_idx * 0x1111);
    }
#else
    for (int k = 0; k < (int)variants.size(); k++) {
        runSamplingAndFilter(
            variants[k], h_offsets, h_vertices, h_W_in, max_vertex_id,
            SmS, initial, interval, base_seed + (uint64_t)level_idx * 0x1111);
    }
#endif

    out.t_sample_filter_parallel = (float)wall_ms(tp0);
    float serial_sum = 0.0f;
    for (auto& v : variants) serial_sum += v.t_total;
    out.t_sample_filter_serial = serial_sum;

    std::cout << "\n  Per-leg timings (sampler -> filter):\n";
    for (auto& v : variants) {
        std::cout << "    Variant " << v.variant_id
                  << " (GPU " << v.device_id << "): "
                  << "alloc/H2D=" << std::fixed << std::setprecision(1) << v.t_alloc_h2d
                  << " | sample=" << v.t_sampling
                  << " | agg=" << v.t_aggregate
                  << " | symm=" << v.t_symm_agg
                  << " | csr=" << v.t_csr
                  << " | filter=" << v.t_filter
                  << " | total=" << v.t_total << " ms\n";
    }
    std::cout << "  --> Parallel wall (4 legs):   " << out.t_sample_filter_parallel << " ms\n";
    std::cout << "  --> Serial sum (would-be):    " << out.t_sample_filter_serial << " ms\n";
    std::cout << "  --> Speedup from parallelism: "
              << std::fixed << std::setprecision(2)
              << (out.t_sample_filter_serial / std::max(1.0f, out.t_sample_filter_parallel))
              << "x\n";

    // -----------------------------------------------------------------------
    // PHASE 2.5: transfer + concatenate SV onto master GPU
    // -----------------------------------------------------------------------
    std::cout << "\n--- PHASE 2.5: SV TRANSFER + CONCATENATION ---\n";
    int n = 0, dims = 0;
    float transfer_ms = 0.0f;
    float* d_SV = concatenateSV(variants, master_device, n, dims, transfer_ms);
    out.t_transfer_concat = transfer_ms;
    std::cout << "  Transfer + concat (SV is " << n << " x " << dims
              << ", " << (size_t)n * dims * sizeof(float) / (1024.0 * 1024.0)
              << " MB): " << transfer_ms << " ms\n";

    // Free per-leg SV buffers ASAP (we have the combined SV on master)
    for (auto& v : variants) {
        CUDA_CHECK(cudaSetDevice(v.device_id));
        CUDA_CHECK(cudaFree(v.d_SV));
        v.d_SV = nullptr;
    }
    CUDA_CHECK(cudaSetDevice(master_device));

    // From here on, n_master = master device, Ntot_combined = dims (= 4 * Ntot)
    int Ntot = dims;

    // -----------------------------------------------------------------------
    // PHASE 3: QR (thin Q) via cuSOLVER
    // -----------------------------------------------------------------------
    std::cout << "\n--- PHASE 3: QR (cuSOLVER) ---\n";
    auto tqr = std::chrono::steady_clock::now();

    int lda = n;
    int min_mn = std::min(n, Ntot);
    float* d_tau = nullptr;
    int*   d_info = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tau,  min_mn * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_info, sizeof(int)));

    int lwork_geqrf = 0, lwork_orgqr = 0;
    CUSOLVER_CHECK(cusolverDnSgeqrf_bufferSize(master_cusolver, n, Ntot, d_SV, lda, &lwork_geqrf));
    CUSOLVER_CHECK(cusolverDnSorgqr_bufferSize(master_cusolver, n, Ntot, min_mn, d_SV, lda, d_tau, &lwork_orgqr));
    int lwork = std::max(lwork_geqrf, lwork_orgqr);
    float* d_work = nullptr;
    CUDA_CHECK(cudaMalloc(&d_work, lwork * sizeof(float)));

    CUSOLVER_CHECK(cusolverDnSgeqrf(master_cusolver, n, Ntot, d_SV, lda, d_tau, d_work, lwork, d_info));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUSOLVER_CHECK(cusolverDnSorgqr(master_cusolver, n, Ntot, min_mn, d_SV, lda, d_tau, d_work, lwork, d_info));
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaFree(d_tau));
    CUDA_CHECK(cudaFree(d_work));
    CUDA_CHECK(cudaFree(d_info));
    out.t_qr = (float)wall_ms(tqr);
    std::cout << "  QR (n=" << n << ", Ntot=" << Ntot << "): " << out.t_qr << " ms\n";

    // -----------------------------------------------------------------------
    // PHASE 4: HSC scores + Eratio
    // -----------------------------------------------------------------------
    std::cout << "\n--- PHASE 4: HSC + ERATIO ---\n";
    auto thsc = std::chrono::steady_clock::now();

    std::vector<int> h_offsets_0(h_offsets);
    std::vector<int> h_vertices_0(h_vertices.size());
    for (size_t i = 0; i < h_vertices.size(); i++) h_vertices_0[i] = h_vertices[i] - 1;

    int* d_he_offsets  = nullptr;
    int* d_he_vertices = nullptr;
    CUDA_CHECK(cudaMalloc(&d_he_offsets,  h_offsets_0.size()  * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_he_vertices, h_vertices_0.size() * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_he_offsets,  h_offsets_0.data(),
                          h_offsets_0.size() * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_he_vertices, h_vertices_0.data(),
                          h_vertices_0.size() * sizeof(int), cudaMemcpyHostToDevice));

    thrust::device_vector<float> d_Eratio_p((int64_t)num_edges * Ntot);
    thrust::device_vector<float> d_scores(num_edges);
    std::vector<float> h_Q_H(Ntot);

    int hsc_block = 128;
    for (int jj = 0; jj < Ntot; jj++) {
        kernelHSC<<<num_edges, hsc_block>>>(
            d_SV, d_he_offsets, d_he_vertices, num_edges, n, jj,
            thrust::raw_pointer_cast(d_scores.data()));
        float sum = thrust::reduce(d_scores.begin(), d_scores.end(), 0.0f, thrust::plus<float>());
        h_Q_H[jj] = sum;
        float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        float* d_eratio_base = thrust::raw_pointer_cast(d_Eratio_p.data());
        float* d_scores_ptr  = thrust::raw_pointer_cast(d_scores.data());
        int    ntot_l = Ntot;
        int    col_jj = jj;
        thrust::for_each(thrust::device,
            thrust::counting_iterator<int>(0),
            thrust::counting_iterator<int>(num_edges),
            [d_scores_ptr, d_eratio_base, inv_sum, ntot_l, col_jj] __device__ (int e) {
                d_eratio_base[(int64_t)e * ntot_l + col_jj] = d_scores_ptr[e] * inv_sum;
            });
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    out.t_hsc = (float)wall_ms(thsc);
    std::cout << "  HSC + Eratio (" << Ntot << " cols): " << out.t_hsc << " ms\n";

    // -----------------------------------------------------------------------
    // PHASE 5: Evec  (max-ratio per edge, then add Neff contribution)
    // -----------------------------------------------------------------------
    std::cout << "\n--- PHASE 5: EVEC ---\n";
    auto tev = std::chrono::steady_clock::now();

    thrust::device_vector<float> d_Evec(num_edges);
    int blocks_e = (num_edges + BLOCK_SIZE - 1) / BLOCK_SIZE;
    kernelMaxRatioPerRow<<<blocks_e, BLOCK_SIZE>>>(
        thrust::raw_pointer_cast(d_Eratio_p.data()),
        num_edges, Ntot,
        thrust::raw_pointer_cast(d_Evec.data()));

    bool any_neff = false;
    for (float x : h_Neff_in) if (x != 0.0f) { any_neff = true; break; }
    if (any_neff) {
        thrust::device_vector<float> d_Neff_init(h_Neff_in.begin(), h_Neff_in.end());
        kernelAddNeff<<<blocks_e, BLOCK_SIZE>>>(
            thrust::raw_pointer_cast(d_Evec.data()),
            thrust::raw_pointer_cast(d_Neff_init.data()),
            d_he_offsets, d_he_vertices, num_edges);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    out.t_evec = (float)wall_ms(tev);
    std::cout << "  Evec (max + Neff add): " << out.t_evec << " ms\n";

    // -----------------------------------------------------------------------
    // PHASE 6: Coarsening (normalize/threshold/sort + greedy cluster + remap + dedup)
    // -----------------------------------------------------------------------
    std::cout << "\n--- PHASE 6: COARSENING ---\n";
    auto tco = std::chrono::steady_clock::now();

    thrust::device_vector<float> d_P(num_edges);
    thrust::device_vector<float> d_W(h_W_in.begin(), h_W_in.end());
    thrust::device_vector<int>   d_below(num_edges);

    float max_evec = *thrust::max_element(d_Evec.begin(), d_Evec.end());
    float inv_max_evec = 1.0f / std::max(max_evec, 1e-30f);
    float RT = R_param * max_evec;

    kernelNormalizeAndThreshold<<<blocks_e, BLOCK_SIZE>>>(
        thrust::raw_pointer_cast(d_Evec.data()),
        thrust::raw_pointer_cast(d_P.data()),
        inv_max_evec, RT,
        thrust::raw_pointer_cast(d_below.data()),
        num_edges);
    int Nsample = thrust::reduce(d_below.begin(), d_below.end(), 0, thrust::plus<int>());

    thrust::device_vector<int> d_PosP(num_edges);
    thrust::sequence(d_PosP.begin(), d_PosP.end(), 0);
    {
        thrust::device_vector<float> d_P_copy(d_P);
        thrust::sort_by_key(thrust::device, d_P_copy.begin(), d_P_copy.end(), d_PosP.begin());
    }
    int blocks_ns = (Nsample + BLOCK_SIZE - 1) / BLOCK_SIZE;
    if (Nsample > 0) {
        kernelUpdateWeights<<<blocks_ns, BLOCK_SIZE>>>(
            thrust::raw_pointer_cast(d_W.data()),
            thrust::raw_pointer_cast(d_P.data()),
            thrust::raw_pointer_cast(d_PosP.data()),
            Nsample);
    }
    thrust::device_vector<int> d_Pos(num_edges);
    thrust::sequence(d_Pos.begin(), d_Pos.end(), 0);
    {
        thrust::device_vector<float> d_W_copy(d_W);
        thrust::sort_by_key(thrust::device, d_W_copy.begin(), d_W_copy.end(),
                            d_Pos.begin(), thrust::greater<float>());
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // Download Pos + Evec for sequential greedy clustering on CPU
    thrust::host_vector<int>   h_Pos(d_Pos);
    thrust::host_vector<float> h_Evec(d_Evec);

    std::vector<char> flag(n, 0);
    std::vector<int>  idx(n, 0);
    std::vector<float> Neff_new;
    Neff_new.reserve(Nsample);
    std::vector<int> unflagged;
    unflagged.reserve(1024);

    int val = 1;
    for (int ii = 0; ii < Nsample; ii++) {
        int eid = h_Pos[ii];
        int s   = h_offsets[eid];
        int t   = h_offsets[eid + 1];
        unflagged.clear();
        for (int i = s; i < t; i++) {
            int v = h_vertices[i] - 1;
            if (flag[v] == 0) unflagged.push_back(v);
        }
        if ((int)unflagged.size() > 1) {
            float neff_sum = 0.0f;
            for (int v : unflagged) {
                neff_sum += h_Neff_in[v];
                idx[v] = val;
                flag[v] = 1;
            }
            val++;
            Neff_new.push_back(h_Evec[eid] + neff_sum);
        }
    }
    int h_num_clusters = val - 1;

    int n_isolated = 0;
    for (int v = 0; v < n; v++) {
        if (idx[v] == 0) {
            idx[v] = val + n_isolated;
            n_isolated++;
        }
    }
    int num_supernodes = h_num_clusters + n_isolated;
    Neff_new.resize(num_supernodes, 0.0f);
    for (int v = 0; v < n; v++) {
        if (idx[v] >= val) {
            int local = idx[v] - val;
            Neff_new[h_num_clusters + local] = h_Neff_in[v];
        }
    }

    // Upload idx for GPU remap
    thrust::device_vector<int> d_idx(idx.begin(), idx.end());

    // Remap vertices on GPU
    int total_refs = (int)h_vertices.size();
    int* d_remapped = nullptr;
    CUDA_CHECK(cudaMalloc(&d_remapped, total_refs * sizeof(int)));
    int blocks_remap = (num_edges + BLOCK_SIZE - 1) / BLOCK_SIZE;
    kernelRemapVertices<<<blocks_remap, BLOCK_SIZE>>>(
        d_he_offsets, d_he_vertices,
        thrust::raw_pointer_cast(d_idx.data()),
        num_edges, d_remapped);
    CUDA_CHECK(cudaDeviceSynchronize());

    // GPU hash-based dedup + cardinality filter (1st round)
    thrust::device_vector<unsigned long long> d_hashes(num_edges, 0);
    thrust::device_vector<int>                d_cards(num_edges, 0);

    kernelComputeEdgeSignatureSmall<<<blocks_remap, BLOCK_SIZE>>>(
        d_he_offsets, d_remapped, num_edges,
        thrust::raw_pointer_cast(d_hashes.data()),
        thrust::raw_pointer_cast(d_cards.data()));

    std::vector<int> large_edge_ids;
    int max_edge_len = 0;
    for (int i = 0; i < num_edges; i++) {
        int elen = h_offsets[i + 1] - h_offsets[i];
        if (elen > SMALL_EDGE_LIMIT) large_edge_ids.push_back(i);
        if (elen > max_edge_len) max_edge_len = elen;
    }
    if (!large_edge_ids.empty()) {
        std::vector<int> medium_ids, huge_ids;
        for (int eid : large_edge_ids) {
            int elen = h_offsets[eid + 1] - h_offsets[eid];
            if (elen <= gpu_ht_limit) medium_ids.push_back(eid);
            else                       huge_ids.push_back(eid);
        }
        if (!medium_ids.empty()) {
            int* d_med_ids = nullptr;
            CUDA_CHECK(cudaMalloc(&d_med_ids, medium_ids.size() * sizeof(int)));
            CUDA_CHECK(cudaMemcpy(d_med_ids, medium_ids.data(),
                                  medium_ids.size() * sizeof(int), cudaMemcpyHostToDevice));
            int med_max = 0;
            for (int eid : medium_ids)
                med_max = std::max(med_max, h_offsets[eid + 1] - h_offsets[eid]);
            int ht_cap = 1;
            while (ht_cap < med_max * 2) ht_cap <<= 1;
            int smem = ht_cap * sizeof(int) + sizeof(unsigned long long) + sizeof(int);
            kernelComputeEdgeSignatureLarge<<<(int)medium_ids.size(), 256, smem>>>(
                d_he_offsets, d_remapped,
                d_med_ids, (int)medium_ids.size(),
                thrust::raw_pointer_cast(d_hashes.data()),
                thrust::raw_pointer_cast(d_cards.data()));
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaFree(d_med_ids));
        }
        if (!huge_ids.empty()) {
            for (int eid : huge_ids) {
                int es = h_offsets[eid], ee = h_offsets[eid + 1];
                int elen = ee - es;
                std::vector<int> verts(elen);
                CUDA_CHECK(cudaMemcpy(verts.data(), d_remapped + es,
                                      elen * sizeof(int), cudaMemcpyDeviceToHost));
                std::sort(verts.begin(), verts.end());
                verts.erase(std::unique(verts.begin(), verts.end()), verts.end());
                unsigned long long hash = 0;
                for (int vv : verts) {
                    unsigned long long vh = (unsigned long long)(vv + 1) * 0x9E3779B97F4A7C15ULL;
                    vh ^= vh >> 33; vh *= 0xFF51AFD7ED558CCDULL; vh ^= vh >> 33;
                    hash += vh;
                }
                CUDA_CHECK(cudaMemcpy(thrust::raw_pointer_cast(d_hashes.data()) + eid,
                                      &hash, sizeof(unsigned long long), cudaMemcpyHostToDevice));
                int card = (int)verts.size();
                CUDA_CHECK(cudaMemcpy(thrust::raw_pointer_cast(d_cards.data()) + eid,
                                      &card, sizeof(int), cudaMemcpyHostToDevice));
            }
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    thrust::device_vector<int> d_edge_ids(num_edges);
    thrust::sequence(d_edge_ids.begin(), d_edge_ids.end(), 0);
    int num_final = 0;
    thrust::device_vector<int> d_final_ids;
    {
        thrust::device_vector<unsigned long long> d_hashes_copy(d_hashes);
        thrust::stable_sort_by_key(thrust::device,
            d_hashes_copy.begin(), d_hashes_copy.end(), d_edge_ids.begin());
        thrust::device_vector<unsigned long long> d_uhash(num_edges);
        thrust::device_vector<int>                d_uids(num_edges);
        auto ue = thrust::unique_by_key_copy(
            d_hashes_copy.begin(), d_hashes_copy.end(),
            d_edge_ids.begin(),
            d_uhash.begin(), d_uids.begin());
        int num_unique = ue.first - d_uhash.begin();
        d_uids.resize(num_unique);
        int* d_cards_ptr = thrust::raw_pointer_cast(d_cards.data());
        d_final_ids.resize(num_unique);
        auto fe = thrust::copy_if(
            d_uids.begin(), d_uids.end(),
            d_final_ids.begin(),
            [d_cards_ptr] __device__ (int eid) { return d_cards_ptr[eid] > 1; });
        num_final = fe - d_final_ids.begin();
        d_final_ids.resize(num_final);
    }

    out.t_coarsen = (float)wall_ms(tco);
    std::cout << "  Coarsening (greedy + remap + dedup): " << out.t_coarsen << " ms\n";
    std::cout << "    Clusters: " << h_num_clusters
              << "  Isolated: " << n_isolated
              << "  Supernodes: " << num_supernodes
              << "  Edges after 1st dedup: " << num_final << std::endl;

    // -----------------------------------------------------------------------
    // PHASE 7: Local Clustering (isolated re-merge) + 2nd dedup
    // -----------------------------------------------------------------------
    std::cout << "\n--- PHASE 7: LOCAL CLUSTERING ---\n";
    auto tlc = std::chrono::steady_clock::now();

    int nclusters = num_supernodes;
    int dims_lc = Ntot;

    std::vector<int> fdz;
    fdz.reserve(n_isolated);
    for (int v = 0; v < n; v++) {
        if (idx[v] >= val && idx[v] < val + n_isolated) fdz.push_back(v);
    }

    // Build isolated cluster neighbors (CPU, sorted-merge)
    thrust::host_vector<int> h_final_ids(d_final_ids);
    int iso_min = val;
    int iso_max = val + n_isolated - 1;
    std::vector<std::vector<int>> nbr_rows;
    size_t nnz_directed = 0;
    if (n_isolated > 0) {
        nbr_rows.resize((size_t)n_isolated);
        std::vector<std::unique_ptr<std::mutex>> iso_locks((size_t)n_isolated);
        for (auto& p : iso_locks) p = std::make_unique<std::mutex>();

        auto merge_sorted_unique = [](std::vector<int>& acc, const std::vector<int>& add) {
            if (add.empty()) return;
            if (acc.empty()) { acc = add; return; }
            std::vector<int> out;
            out.reserve(acc.size() + add.size());
            size_t i = 0, j = 0;
            while (i < acc.size() && j < add.size()) {
                int a = acc[i], b = add[j];
                if (a < b) { out.push_back(a); i++; }
                else if (b < a) { out.push_back(b); j++; }
                else { out.push_back(a); i++; j++; }
            }
            while (i < acc.size()) out.push_back(acc[i++]);
            while (j < add.size()) out.push_back(add[j++]);
            acc.swap(out);
        };
        auto except_c = [](const std::vector<int>& ec, int c, std::vector<int>& dst) {
            dst.clear();
            dst.reserve(ec.empty() ? 0 : ec.size() - 1);
            for (int x : ec) if (x != c) dst.push_back(x);
        };

        #ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 32)
        #endif
        for (int fi = 0; fi < num_final; fi++) {
            int eid = h_final_ids[fi];
            int s = h_offsets[eid], t = h_offsets[eid + 1];
            int elen = t - s;
            if (elen < 2) continue;
            std::vector<int> ec;
            ec.reserve((size_t)std::min(elen, 1 << 20));
            for (int i = s; i < t; i++) {
                int orig = h_vertices[i] - 1;
                ec.push_back(idx[orig]);
            }
            std::sort(ec.begin(), ec.end());
            ec.erase(std::unique(ec.begin(), ec.end()), ec.end());
            if (ec.size() < 2) continue;
            std::vector<int> others;
            others.reserve(ec.size());
            for (int c : ec) {
                if (c >= iso_min && c <= iso_max) {
                    int loc = c - val;
                    except_c(ec, c, others);
                    std::lock_guard<std::mutex> lk(*iso_locks[(size_t)loc]);
                    merge_sorted_unique(nbr_rows[(size_t)loc], others);
                }
            }
        }
        for (int i = 0; i < n_isolated; i++) nnz_directed += nbr_rows[(size_t)i].size();
    }

    // CSR for neighbors
    std::vector<int> nbr_offsets((size_t)std::max(1, n_isolated + 1), 0);
    for (int i = 0; i < n_isolated; i++)
        nbr_offsets[(size_t)i + 1] = nbr_offsets[(size_t)i] + (int)nbr_rows[(size_t)i].size();
    std::vector<int> nbr_ids((size_t)nbr_offsets[(size_t)n_isolated]);
    #ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic) if (n_isolated > 128)
    #endif
    for (int i = 0; i < n_isolated; i++) {
        const std::vector<int>& row = nbr_rows[(size_t)i];
        int base = nbr_offsets[(size_t)i];
        for (size_t k = 0; k < row.size(); k++) nbr_ids[(size_t)base + k] = row[k];
    }

    // Upload + run local clustering
    thrust::device_vector<int>   d_fdz(fdz.begin(), fdz.end());
    std::vector<float> h_invQH(dims_lc);
    for (int d = 0; d < dims_lc; d++) h_invQH[d] = 1.0f / std::max(h_Q_H[d], 1e-30f);
    thrust::device_vector<float> d_invQH(h_invQH.begin(), h_invQH.end());
    thrust::device_vector<float> d_Neff(Neff_new.begin(), Neff_new.end());
    thrust::device_vector<int>   d_nbr_offsets(nbr_offsets.begin(), nbr_offsets.end());
    thrust::device_vector<int>   d_nbr_ids;
    if (!nbr_ids.empty()) d_nbr_ids.assign(nbr_ids.begin(), nbr_ids.end());
    else                   d_nbr_ids.resize(1, 0);
    thrust::device_vector<float> d_centroids((int64_t)nclusters * dims_lc, 0.0f);
    thrust::device_vector<int>   d_counts(nclusters, 0);

    int blocks_centroid = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    kernelComputeCentroids<<<blocks_centroid, BLOCK_SIZE>>>(
        d_SV,
        thrust::raw_pointer_cast(d_idx.data()),
        thrust::raw_pointer_cast(d_centroids.data()),
        thrust::raw_pointer_cast(d_counts.data()),
        n, dims_lc);
    int total_centroid = nclusters * dims_lc;
    int blocks_div = (total_centroid + BLOCK_SIZE - 1) / BLOCK_SIZE;
    kernelDivideCentroids<<<blocks_div, BLOCK_SIZE>>>(
        thrust::raw_pointer_cast(d_centroids.data()),
        thrust::raw_pointer_cast(d_counts.data()),
        nclusters, dims_lc);
    CUDA_CHECK(cudaDeviceSynchronize());

    int n_fdz = (int)fdz.size();
    if (n_fdz > 0) {
        int blocks_lc = (n_fdz + BLOCK_SIZE - 1) / BLOCK_SIZE;
        kernelLocalClustering<<<blocks_lc, BLOCK_SIZE>>>(
            thrust::raw_pointer_cast(d_fdz.data()),
            n_fdz,
            thrust::raw_pointer_cast(d_idx.data()),
            d_SV,
            thrust::raw_pointer_cast(d_centroids.data()),
            thrust::raw_pointer_cast(d_invQH.data()),
            n, dims_lc,
            thrust::raw_pointer_cast(d_nbr_offsets.data()),
            thrust::raw_pointer_cast(d_nbr_ids.data()),
            val,
            thrust::raw_pointer_cast(d_Neff.data()));
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    // Download updated Neff + idx
    {
        thrust::host_vector<float> h_Neff_upd(d_Neff);
        Neff_new.assign(h_Neff_upd.begin(), h_Neff_upd.end());
    }
    CUDA_CHECK(cudaMemcpy(idx.data(),
                          thrust::raw_pointer_cast(d_idx.data()),
                          n * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());

    // Second remap + second dedup
    kernelRemapVertices<<<blocks_remap, BLOCK_SIZE>>>(
        d_he_offsets, d_he_vertices,
        thrust::raw_pointer_cast(d_idx.data()),
        num_edges, d_remapped);
    CUDA_CHECK(cudaDeviceSynchronize());

    kernelComputeEdgeSignatureSmall<<<blocks_remap, BLOCK_SIZE>>>(
        d_he_offsets, d_remapped, num_edges,
        thrust::raw_pointer_cast(d_hashes.data()),
        thrust::raw_pointer_cast(d_cards.data()));
    if (!large_edge_ids.empty()) {
        std::vector<int> medium_ids_2, huge_ids_2;
        for (int eid : large_edge_ids) {
            int elen = h_offsets[eid + 1] - h_offsets[eid];
            if (elen <= gpu_ht_limit) medium_ids_2.push_back(eid);
            else                       huge_ids_2.push_back(eid);
        }
        if (!medium_ids_2.empty()) {
            int* d_med_ids_2 = nullptr;
            CUDA_CHECK(cudaMalloc(&d_med_ids_2, medium_ids_2.size() * sizeof(int)));
            CUDA_CHECK(cudaMemcpy(d_med_ids_2, medium_ids_2.data(),
                                  medium_ids_2.size() * sizeof(int), cudaMemcpyHostToDevice));
            int med_max = 0;
            for (int eid : medium_ids_2) med_max = std::max(med_max, h_offsets[eid+1] - h_offsets[eid]);
            int ht_cap = 1;
            while (ht_cap < med_max * 2) ht_cap <<= 1;
            int smem = ht_cap * sizeof(int) + sizeof(unsigned long long) + sizeof(int);
            kernelComputeEdgeSignatureLarge<<<(int)medium_ids_2.size(), 256, smem>>>(
                d_he_offsets, d_remapped,
                d_med_ids_2, (int)medium_ids_2.size(),
                thrust::raw_pointer_cast(d_hashes.data()),
                thrust::raw_pointer_cast(d_cards.data()));
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaFree(d_med_ids_2));
        }
        if (!huge_ids_2.empty()) {
            for (int eid : huge_ids_2) {
                int es = h_offsets[eid], ee = h_offsets[eid+1];
                int elen = ee - es;
                std::vector<int> verts(elen);
                CUDA_CHECK(cudaMemcpy(verts.data(), d_remapped + es,
                                      elen * sizeof(int), cudaMemcpyDeviceToHost));
                std::sort(verts.begin(), verts.end());
                verts.erase(std::unique(verts.begin(), verts.end()), verts.end());
                unsigned long long hash = 0;
                for (int vv : verts) {
                    unsigned long long vh = (unsigned long long)(vv + 1) * 0x9E3779B97F4A7C15ULL;
                    vh ^= vh >> 33; vh *= 0xFF51AFD7ED558CCDULL; vh ^= vh >> 33;
                    hash += vh;
                }
                CUDA_CHECK(cudaMemcpy(thrust::raw_pointer_cast(d_hashes.data()) + eid,
                                      &hash, sizeof(unsigned long long), cudaMemcpyHostToDevice));
                int card = (int)verts.size();
                CUDA_CHECK(cudaMemcpy(thrust::raw_pointer_cast(d_cards.data()) + eid,
                                      &card, sizeof(int), cudaMemcpyHostToDevice));
            }
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    thrust::device_vector<int> d_edge_ids2(num_edges);
    thrust::sequence(d_edge_ids2.begin(), d_edge_ids2.end(), 0);
    int num_final_2 = 0;
    thrust::device_vector<int> d_final_ids_2;
    {
        thrust::device_vector<unsigned long long> d_hash_c(d_hashes);
        thrust::stable_sort_by_key(thrust::device,
            d_hash_c.begin(), d_hash_c.end(), d_edge_ids2.begin());
        thrust::device_vector<unsigned long long> d_uhash2(num_edges);
        thrust::device_vector<int>                d_uids2(num_edges);
        auto ue2 = thrust::unique_by_key_copy(
            d_hash_c.begin(), d_hash_c.end(),
            d_edge_ids2.begin(),
            d_uhash2.begin(), d_uids2.begin());
        int num_unique_2 = ue2.first - d_uhash2.begin();
        d_uids2.resize(num_unique_2);
        int* d_cards_ptr2 = thrust::raw_pointer_cast(d_cards.data());
        d_final_ids_2.resize(num_unique_2);
        auto fe2 = thrust::copy_if(d_uids2.begin(), d_uids2.end(),
                                   d_final_ids_2.begin(),
                                   [d_cards_ptr2] __device__ (int eid) {
                                       return d_cards_ptr2[eid] > 1;
                                   });
        num_final_2 = fe2 - d_final_ids_2.begin();
        d_final_ids_2.resize(num_final_2);
    }
    thrust::device_vector<float> d_W3(num_final_2);
    thrust::gather(d_final_ids_2.begin(), d_final_ids_2.end(), d_W.begin(), d_W3.begin());

    out.t_local_cluster = (float)wall_ms(tlc);
    std::cout << "  Local cluster + 2nd dedup: " << out.t_local_cluster << " ms\n";
    std::cout << "    Final edges this level: " << num_final_2
              << " (" << std::fixed << std::setprecision(1)
              << 100.0f * (1.0f - (float)num_final_2 / num_edges) << "% reduction)\n";

    // -----------------------------------------------------------------------
    // BUILD NEXT-LEVEL HYPERGRAPH (for the outer loop)
    //   new ar = unique remapped vertices per surviving edge
    //   new W  = h_W gathered by d_final_ids_2
    //   new Neff = Neff_new (already in shape [num_supernodes])
    //   new max_vertex_id = num_supernodes
    // -----------------------------------------------------------------------
    auto tbn = std::chrono::steady_clock::now();
    // Download surviving edge ids + remapped vertices
    thrust::host_vector<int>   h_final_ids_2(d_final_ids_2);
    std::vector<int> h_remapped(total_refs);
    CUDA_CHECK(cudaMemcpy(h_remapped.data(), d_remapped,
                          total_refs * sizeof(int), cudaMemcpyDeviceToHost));
    thrust::host_vector<float> h_W3(d_W3);

    out.new_offsets.clear();
    out.new_vertices.clear();
    out.new_offsets.reserve(num_final_2 + 1);
    out.new_offsets.push_back(0);
    out.new_vertices.reserve((size_t)total_refs);  // upper bound

    for (int fi = 0; fi < num_final_2; fi++) {
        int eid = h_final_ids_2[fi];
        int s = h_offsets[eid], t = h_offsets[eid + 1];
        std::vector<int> ec(h_remapped.begin() + s, h_remapped.begin() + t);
        std::sort(ec.begin(), ec.end());
        ec.erase(std::unique(ec.begin(), ec.end()), ec.end());
        for (int v : ec) out.new_vertices.push_back(v);
        out.new_offsets.push_back((int)out.new_vertices.size());
    }
    out.new_W.assign(h_W3.begin(), h_W3.end());
    out.new_Neff = Neff_new;
    out.new_max_vertex_id = num_supernodes;
    out.t_build_next = (float)wall_ms(tbn);

    // Save Evec for this level (host copy of d_Evec)
    out.Evec_host.assign(h_Evec.begin(), h_Evec.end());

    // -----------------------------------------------------------------------
    // Cleanup master-GPU buffers for this level
    // -----------------------------------------------------------------------
    CUDA_CHECK(cudaFree(d_he_offsets));
    CUDA_CHECK(cudaFree(d_he_vertices));
    CUDA_CHECK(cudaFree(d_remapped));
    CUDA_CHECK(cudaFree(d_SV));

    out.t_level_total = (float)wall_ms(t_level0);

    std::cout << "\n  LEVEL " << level_idx << " WALL TIME: "
              << std::fixed << std::setprecision(1) << out.t_level_total << " ms\n";
}

// ============================================================================
// Auto-tune shared memory for dedup kernel (must be called per device)
// ============================================================================

static int autotune_gpu_ht_limit(int device_id) {
    CUDA_CHECK(cudaSetDevice(device_id));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));
    int max_smem_optin   = prop.sharedMemPerBlockOptin;
    int max_smem_default = prop.sharedMemPerBlock;
    int max_smem = max_smem_default;
    int candidates[] = {
        max_smem_optin,
        max_smem_optin - 1024,
        65536,
        49152,
    };
    for (int cand : candidates) {
        if (cand <= 0) continue;
        cudaError_t e = cudaFuncSetAttribute(
            kernelComputeEdgeSignatureLarge,
            cudaFuncAttributeMaxDynamicSharedMemorySize, cand);
        if (e == cudaSuccess) { max_smem = cand; break; }
        (void)cudaGetLastError();
    }
    int usable = max_smem - 1024 - 12;
    int max_pow2 = 1;
    while ((max_pow2 << 1) * (int)sizeof(int) <= usable) max_pow2 <<= 1;
    int limit = max_pow2 / 2;
    if (limit < 4096) limit = 4096;
    return limit;
}

// ============================================================================
// Main
// ============================================================================

int main(int argc, char** argv) {
    std::string filename = "data/sample.hgr";
    if (argc > 1) filename = argv[1];

    int   L_levels   = 1;
    float R_param    = 1.0f;
    int   user_ngpus = -1;  // -1 = auto (use up to 4)
    if (argc > 2) R_param    = (float)std::atof(argv[2]);
    if (argc > 3) L_levels   = std::max(1, std::atoi(argv[3]));
    if (argc > 4) user_ngpus = std::atoi(argv[4]);

    // Guard: R must be a positive scalar. R<=0 collapses Phase 6 to ~0 clusters,
    // which makes every vertex isolated and explodes Phase 7's neighbor build
    // (O(num_edges * elen^2) under mutex contention). The Julia code expects
    // R in (0, 1]; the default in Run.jl is R = 1.0.
    if (!(R_param > 0.0f) || R_param > 1.0f + 1e-6f) {
        std::cerr << "ERROR: R must be in (0, 1].  Got R = " << R_param << ".\n"
                  << "       Usage: " << argv[0]
                  << " <input.hgr> <R> <L> <num_gpus>\n"
                  << "       e.g. " << argv[0] << " data/sample.hgr 1.0 1 4\n";
        return 2;
    }

    const int SmS      = 300;
    const int initial  = 0;
    const int interval = 20;
    const uint64_t base_seed = 0x12345678DEADBEEFULL;

    // ---- GPU enumeration + variant -> GPU assignment ----------------------
    int n_devices = 0;
    CUDA_CHECK(cudaGetDeviceCount(&n_devices));
    if (n_devices == 0) {
        std::cerr << "No CUDA devices found.\n";
        return 1;
    }
    int n_use = (user_ngpus > 0) ? std::min(user_ngpus, n_devices) : std::min(4, n_devices);
    int master_device = 0;

    std::cout << "============================================\n";
    std::cout << "HyperEF CUDA - FINAL (4 samplers + L-loop)\n";
    std::cout << "============================================\n";
    for (int d = 0; d < n_devices; d++) {
        cudaDeviceProp p;
        CUDA_CHECK(cudaGetDeviceProperties(&p, d));
        std::cout << "  GPU " << d << ": " << p.name
                  << " (SMs=" << p.multiProcessorCount
                  << ", mem=" << p.totalGlobalMem / (1024*1024) << " MB)";
        if (d == master_device) std::cout << "  [MASTER]";
        if (d < n_use)          std::cout << "  [USED]";
        std::cout << "\n";
    }
    std::cout << "Input file:    " << filename << "\n";
    std::cout << "L (levels):    " << L_levels << "\n";
    std::cout << "R (param):     " << R_param  << "\n";
    std::cout << "GPUs in use:   " << n_use << " (4 sampler variants distributed round-robin)\n";
    std::cout << "============================================\n";

    // ---- Create per-variant contexts (one per sampler, may share device) --
    std::vector<SamplerVariant> variants(4);
    for (int k = 0; k < 4; k++) {
        int dev = k % n_use;
        setupVariant(variants[k], /*variant_id=*/k + 1, /*device_id=*/dev);
    }

    // ---- Master-GPU library handles ---------------------------------------
    CUDA_CHECK(cudaSetDevice(master_device));
    cusparseHandle_t   master_cusparse;
    cublasHandle_t     master_cublas;
    cusolverDnHandle_t master_cusolver;
    CUSPARSE_CHECK(cusparseCreate(&master_cusparse));
    CUBLAS_CHECK(cublasCreate(&master_cublas));
    CUSOLVER_CHECK(cusolverDnCreate(&master_cusolver));

    int gpu_ht_limit = autotune_gpu_ht_limit(master_device);
    std::cout << "Auto-tuned dedup shared-mem limit: " << gpu_ht_limit << "\n";

    // ---- Read hypergraph --------------------------------------------------
    auto tr0 = std::chrono::steady_clock::now();
    std::vector<int> h_offsets, h_vertices;
    int max_vertex_id;
    readHypergraph(filename, h_offsets, h_vertices, max_vertex_id);
    std::cout << "File read: " << wall_ms(tr0) << " ms ("
              << h_offsets.size() - 1 << " edges, "
              << h_vertices.size() << " refs, "
              << "mx=" << max_vertex_id << ")\n";

    // ---- Outer coarsening loop -------------------------------------------
    std::vector<float> W(h_offsets.size() - 1, 1.0f);
    std::vector<float> Neff(max_vertex_id, 0.0f);
    std::vector<float> last_Evec;

    std::vector<CoarseningResult> level_results(L_levels);
    auto pipeline_t0 = std::chrono::steady_clock::now();
    nvtxRangePushA("HyperEF/PipelineMain");

    for (int level = 1; level <= L_levels; level++) {
        nvtxRangePushA("HyperEF/Level");
        processLevel(
            level,
            h_offsets, h_vertices, W, Neff, max_vertex_id,
            variants, master_device,
            master_cusparse, master_cublas, master_cusolver,
            R_param, SmS, initial, interval, gpu_ht_limit,
            base_seed, level_results[level - 1]);
        nvtxRangePop();

        last_Evec = level_results[level - 1].Evec_host;
        // Hand off to next level
        if (level < L_levels) {
            h_offsets     = std::move(level_results[level - 1].new_offsets);
            h_vertices    = std::move(level_results[level - 1].new_vertices);
            W             = std::move(level_results[level - 1].new_W);
            Neff          = std::move(level_results[level - 1].new_Neff);
            max_vertex_id = level_results[level - 1].new_max_vertex_id;
            if (h_offsets.size() <= 1 || max_vertex_id < 2) {
                std::cout << "\n[!] Hypergraph collapsed to single supernode at level "
                          << level << "; stopping loop early.\n";
                break;
            }
        }
    }
    nvtxRangePop();
    float pipeline_wall_ms = (float)wall_ms(pipeline_t0);

    // ---- TIMING SUMMARY ---------------------------------------------------
    std::cout << "\n============================================\n";
    std::cout << "TIMING SUMMARY\n";
    std::cout << "============================================\n";
    std::cout << std::left << std::setw(7) << "Level"
              << std::right << std::setw(11) << "S+F par"
              << std::setw(11) << "S+F ser"
              << std::setw(9) << "Speedup"
              << std::setw(10) << "Transfer"
              << std::setw(9) << "QR"
              << std::setw(9) << "HSC"
              << std::setw(9) << "Evec"
              << std::setw(10) << "Coarsen"
              << std::setw(11) << "LocalClust"
              << std::setw(10) << "BuildNext"
              << std::setw(10) << "Total"
              << "\n";

    float grand_total = 0.0f;
    float grand_parallel = 0.0f;
    float grand_serial = 0.0f;
    for (int level = 0; level < (int)level_results.size(); level++) {
        const CoarseningResult& r = level_results[level];
        if (r.t_level_total == 0.0f) continue;  // skipped (early-exit)
        float spd = r.t_sample_filter_serial / std::max(1.0f, r.t_sample_filter_parallel);
        std::cout << std::left << std::setw(7) << (level + 1)
                  << std::right << std::fixed << std::setprecision(1)
                  << std::setw(11) << r.t_sample_filter_parallel
                  << std::setw(11) << r.t_sample_filter_serial
                  << std::setw(9) << std::setprecision(2) << spd << std::setprecision(1)
                  << std::setw(10) << r.t_transfer_concat
                  << std::setw(9) << r.t_qr
                  << std::setw(9) << r.t_hsc
                  << std::setw(9) << r.t_evec
                  << std::setw(10) << r.t_coarsen
                  << std::setw(11) << r.t_local_cluster
                  << std::setw(10) << r.t_build_next
                  << std::setw(10) << r.t_level_total
                  << "\n";
        grand_total    += r.t_level_total;
        grand_parallel += r.t_sample_filter_parallel;
        grand_serial   += r.t_sample_filter_serial;
    }
    std::cout << "------------------------------------------------------------"
              << "------------------------------------------------------------\n";
    std::cout << "Sum of per-level totals:    " << grand_total << " ms\n";
    std::cout << "Pipeline wall (incl. setup): " << pipeline_wall_ms << " ms\n";
    std::cout << "Overall S+F parallel time:   " << grand_parallel << " ms\n";
    std::cout << "Overall S+F serial time:     " << grand_serial   << " ms\n";
    std::cout << "Overall sampling speedup:    "
              << std::setprecision(2)
              << (grand_serial / std::max(1.0f, grand_parallel)) << "x  ("
              << "expected upper bound ~4x with 4 GPUs)\n";

    // ---- EVEC preview from the LAST level --------------------------------
    if (!last_Evec.empty()) {
        std::cout << "\nEvec preview (last level, first 20 values):\n";
        for (int i = 0; i < std::min((int)last_Evec.size(), 20); i++) {
            std::cout << "  Evec[" << i + 1 << "] = "
                      << std::scientific << std::setprecision(8) << last_Evec[i] << "\n";
        }
        {
            std::ofstream f("results/cuda_evec.txt");
            if (f.is_open()) {
                f << std::scientific << std::setprecision(10);
                for (float v : last_Evec) f << v << "\n";
                f.close();
                std::cout << "Dumped final Evec (" << last_Evec.size()
                          << " values) to results/cuda_evec.txt\n";
            }
        }
    }

    // ---- Cleanup ----------------------------------------------------------
    CUDA_CHECK(cudaSetDevice(master_device));
    CUSOLVER_CHECK(cusolverDnDestroy(master_cusolver));
    CUBLAS_CHECK(cublasDestroy(master_cublas));
    CUSPARSE_CHECK(cusparseDestroy(master_cusparse));

    for (auto& v : variants) destroyVariant(v);

    std::cout << "\n=== PIPELINE COMPLETE ===\n";
    return 0;
}
