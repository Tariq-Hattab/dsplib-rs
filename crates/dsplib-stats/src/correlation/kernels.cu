// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

// Kernels of the blocked correlations. NVRTC compiles them at run time.
// A block buffer holds the correlations of `rows` rows. Row i starts at i * m.
// Blocks of threads have a multiple of 32 threads.

typedef unsigned long long u64;

// A key whose unsigned order is the total order of the float values.
__device__ __forceinline__ unsigned order_key(float v) {
    unsigned u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float key_value(unsigned k) {
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}

__device__ __forceinline__ float fisher_exact(double r, double clamp) {
    r = fmin(fmax(r, -clamp), clamp);
    return (float)(0.5 * log((1.0 + r) / (1.0 - r)));
}

// Turns weighted dot products into correlations. The diagonal becomes one.
extern "C" __global__ void finish_correlations(float *c, u64 m, unsigned rows, u64 first,
                                               const float *norms, int has_norms) {
    u64 b = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned i = blockIdx.y;
    if (b >= m || i >= rows)
        return;
    u64 a = first + i;
    float *p = c + (u64)i * m + b;
    if (a == b)
        *p = 1.0f;
    else if (has_norms)
        *p = *p / (norms[a] * norms[b]);
}

// Fisher transform in float32. Skips entries with |r| > exact_above, which
// fisher_exact_rows fills.
extern "C" __global__ void fisher_block(const float *c, float *z, u64 m, unsigned rows, u64 first,
                                        float clamp32, double clamp, float exact_above) {
    u64 b = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned i = blockIdx.y;
    if (b >= m || i >= rows)
        return;
    u64 at = (u64)i * m + b;
    float r = c[at];
    if (first + i == b)
        z[at] = fisher_exact(1.0, clamp);
    else if (!(fabsf(r) > exact_above)) {
        if (clamp32 == 1.0f && fabsf(r) >= 1.0f)
            z[at] = fisher_exact(r, clamp);
        else
            z[at] = atanhf(fminf(fmaxf(r, -clamp32), clamp32));
    }
}

// Computes entries with |r| > exact_above from float64 dot products. One warp per row.
extern "C" __global__ void fisher_exact_rows(const float *c, float *z, u64 m, unsigned rows,
                                             u64 first, const float *x, const float *w,
                                             int weighted, u64 ld, unsigned frames,
                                             const float *norms, int has_norms, double clamp,
                                             float exact_above) {
    unsigned lane = threadIdx.x & 31u;
    unsigned warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp >= rows)
        return;
    u64 a = first + warp;
    const float *row = c + (u64)warp * m;
    float *out = z + (u64)warp * m;
    const float *xa = x + a * ld;
    for (u64 base = 0; base < m; base += 32) {
        u64 b = base + lane;
        bool hit = b < m && b != a && fabsf(row[b]) > exact_above;
        unsigned mask = __ballot_sync(0xffffffffu, hit);
        while (mask) {
            u64 bb = base + (unsigned)(__ffs(mask) - 1);
            mask &= mask - 1u;
            const float *xb = x + bb * ld;
            double dot = 0.0;
            for (unsigned t = lane; t < frames; t += 32) {
                double q = weighted ? (double)xb[t] * (double)w[t] : (double)xb[t];
                dot += (double)xa[t] * q;
            }
            for (int off = 16; off > 0; off >>= 1)
                dot += __shfl_down_sync(0xffffffffu, dot, off);
            if (lane == 0) {
                double r = has_norms ? dot / (double)(norms[a] * norms[bb]) : dot;
                out[bb] = fisher_exact(r, clamp);
            }
        }
    }
}

extern "C" __global__ void square_values(float *z, u64 count) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        z[i] = z[i] * z[i];
}

// Adds float32 partial products in order to the float64 rows of acc.
// Partial q is a column-major rows by cols matrix that starts at q * rows * cols.
extern "C" __global__ void add_partials(const float *part, unsigned rows, unsigned cols,
                                        unsigned batches, double *acc, unsigned width,
                                        unsigned col0) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned j = blockIdx.y;
    if (i >= rows)
        return;
    double *out = acc + (u64)i * width + col0 + j;
    double s = *out;
    for (unsigned q = 0; q < batches; ++q)
        s += (double)part[(u64)q * rows * cols + (u64)j * rows + i];
    *out = s;
}

// Returns the order key of the `rank`-th smallest value in a row. `rank` starts at
// one. The column `skip` is left out.
__device__ unsigned select_smallest(const float *row, u64 m, u64 skip, unsigned rank) {
    __shared__ unsigned hist[256];
    __shared__ unsigned chosen[2];
    unsigned prefix = 0u, mask = 0u, lane = threadIdx.x & 31u;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (unsigned d = threadIdx.x; d < 256u; d += blockDim.x)
            hist[d] = 0u;
        __syncthreads();
        for (u64 base = 0; base < m; base += blockDim.x) {
            u64 b = base + threadIdx.x;
            bool valid = false;
            unsigned digit = 0u;
            if (b < m && b != skip) {
                unsigned k = order_key(row[b]);
                if ((k & mask) == prefix) {
                    valid = true;
                    digit = (k >> shift) & 255u;
                }
            }
            unsigned active = __ballot_sync(0xffffffffu, valid);
            if (valid) {
                unsigned peers = __match_any_sync(active, digit);
                if (lane == (unsigned)(__ffs(peers) - 1))
                    atomicAdd(&hist[digit], (unsigned)__popc(peers));
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned below = 0u, d = 0u;
            for (; d < 255u; ++d) {
                if (below + hist[d] >= rank)
                    break;
                below += hist[d];
            }
            chosen[0] = d;
            chosen[1] = rank - below;
        }
        __syncthreads();
        prefix |= chosen[0] << shift;
        mask |= 255u << shift;
        rank = chosen[1];
        __syncthreads();
    }
    return prefix;
}

// The exclusive prefix sum of v over the thread block and its total.
__device__ void block_scan(unsigned v, unsigned *exclusive, unsigned *total) {
    __shared__ unsigned sums[32];
    unsigned lane = threadIdx.x & 31u, wid = threadIdx.x >> 5, warps = blockDim.x >> 5;
    unsigned inc = v;
    for (int off = 1; off < 32; off <<= 1) {
        unsigned y = __shfl_up_sync(0xffffffffu, inc, off);
        if (lane >= (unsigned)off)
            inc += y;
    }
    if (lane == 31u)
        sums[wid] = inc;
    __syncthreads();
    if (wid == 0) {
        unsigned s = lane < warps ? sums[lane] : 0u;
        for (int off = 1; off < 32; off <<= 1) {
            unsigned y = __shfl_up_sync(0xffffffffu, s, off);
            if (lane >= (unsigned)off)
                s += y;
        }
        if (lane < warps)
            sums[lane] = s;
    }
    __syncthreads();
    *exclusive = (wid ? sums[wid - 1] : 0u) + inc - v;
    *total = sums[warps - 1];
    __syncthreads();
}

// Counts and sums the values at or above a threshold (the cut) in each row. One
// thread block per row. The cut is the rank-th smallest value of the row, or
// fixed_cut when rank is zero. Excluded columns are subtracted.
extern "C" __global__ void row_statistics(const float *c, u64 m, unsigned rank, float fixed_cut,
                                          const unsigned *groups, unsigned group_count,
                                          const u64 *ex_offsets, const unsigned *ex_members,
                                          int has_exclude, float *cut_out, unsigned *count_out,
                                          double *sum_out, unsigned *gcount_out, double *gsum_out) {
    __shared__ int s_count;
    __shared__ double s_sum;
    __shared__ int s_gc[32];
    __shared__ double s_gs[32];
    unsigned i = blockIdx.x;
    const float *row = c + (u64)i * m;
    unsigned key = rank ? select_smallest(row, m, ~0ull, rank) : order_key(fixed_cut);
    if (threadIdx.x == 0) {
        s_count = 0;
        s_sum = 0.0;
    }
    if (threadIdx.x < 32) {
        s_gc[threadIdx.x] = 0;
        s_gs[threadIdx.x] = 0.0;
    }
    __syncthreads();
    int count = 0;
    double sum = 0.0;
    for (u64 b = threadIdx.x; b < m; b += blockDim.x) {
        float v = row[b];
        if (order_key(v) >= key) {
            count += 1;
            sum += (double)v;
            unsigned g = group_count ? groups[b] : 0u;
            while (g) {
                int j = __ffs(g) - 1;
                g &= g - 1u;
                atomicAdd(&s_gc[j], 1);
                atomicAdd(&s_gs[j], (double)v);
            }
        }
    }
    if (has_exclude) {
        for (u64 e = ex_offsets[i] + threadIdx.x; e < ex_offsets[i + 1]; e += blockDim.x) {
            unsigned b = ex_members[e];
            float v = row[b];
            if (order_key(v) >= key) {
                count -= 1;
                sum -= (double)v;
                unsigned g = group_count ? groups[b] : 0u;
                while (g) {
                    int j = __ffs(g) - 1;
                    g &= g - 1u;
                    atomicAdd(&s_gc[j], -1);
                    atomicAdd(&s_gs[j], -(double)v);
                }
            }
        }
    }
    atomicAdd(&s_count, count);
    atomicAdd(&s_sum, sum);
    __syncthreads();
    if (threadIdx.x == 0) {
        cut_out[i] = key_value(key);
        count_out[i] = (unsigned)s_count;
        sum_out[i] = s_sum;
    }
    if (threadIdx.x < group_count) {
        gcount_out[(u64)i * group_count + threadIdx.x] = (unsigned)s_gc[threadIdx.x];
        gsum_out[(u64)i * group_count + threadIdx.x] = s_gs[threadIdx.x];
    }
}

// The k largest off-diagonal values of each row in column order. Ties go to the lower column.
extern "C" __global__ void edges_largest(const float *c, u64 m, u64 first, unsigned k,
                                         unsigned *columns, float *values) {
    __shared__ unsigned s_above;
    unsigned i = blockIdx.x;
    u64 a = first + i;
    const float *row = c + (u64)i * m;
    unsigned key = select_smallest(row, m, a, (unsigned)(m - 1) - k + 1u);
    if (threadIdx.x == 0)
        s_above = 0u;
    __syncthreads();
    unsigned above = 0u;
    for (u64 b = threadIdx.x; b < m; b += blockDim.x)
        if (b != a && order_key(row[b]) > key)
            above += 1u;
    atomicAdd(&s_above, above);
    __syncthreads();
    unsigned need = k - s_above;
    unsigned base_gt = 0u, base_eq = 0u;
    for (u64 base = 0; base < m; base += blockDim.x) {
        u64 b = base + threadIdx.x;
        unsigned kk = b < m ? order_key(row[b]) : 0u;
        bool valid = b < m && b != a;
        bool gt = valid && kk > key, eq = valid && kk == key;
        unsigned prefix, total;
        block_scan((gt ? 1u << 16 : 0u) | (eq ? 1u : 0u), &prefix, &total);
        unsigned pg = base_gt + (prefix >> 16), pe = base_eq + (prefix & 0xffffu);
        if (gt || (eq && pe < need)) {
            u64 at = (u64)i * k + pg + min(pe, need);
            columns[at] = (unsigned)b;
            values[at] = row[b];
        }
        base_gt += total >> 16;
        base_eq += total & 0xffffu;
    }
}

// The number of off-diagonal values at or above the limit in each row.
extern "C" __global__ void edges_count(const float *c, u64 m, u64 first, float limit,
                                       unsigned *counts) {
    __shared__ unsigned s_count;
    unsigned i = blockIdx.x;
    u64 a = first + i;
    const float *row = c + (u64)i * m;
    unsigned key = order_key(limit);
    if (threadIdx.x == 0)
        s_count = 0u;
    __syncthreads();
    unsigned count = 0u;
    for (u64 b = threadIdx.x; b < m; b += blockDim.x)
        if (b != a && order_key(row[b]) >= key)
            count += 1u;
    atomicAdd(&s_count, count);
    __syncthreads();
    if (threadIdx.x == 0)
        counts[i] = s_count;
}

// Writes the off-diagonal values at or above the limit from each row offset in column order.
extern "C" __global__ void edges_at_least(const float *c, u64 m, u64 first, float limit,
                                          const u64 *offsets, unsigned *columns, float *values) {
    unsigned i = blockIdx.x;
    u64 a = first + i;
    const float *row = c + (u64)i * m;
    unsigned key = order_key(limit);
    u64 start = offsets[i];
    unsigned base_sel = 0u;
    for (u64 base = 0; base < m; base += blockDim.x) {
        u64 b = base + threadIdx.x;
        bool keep = b < m && b != a && order_key(row[b]) >= key;
        unsigned prefix, total;
        block_scan(keep ? 1u : 0u, &prefix, &total);
        if (keep) {
            columns[start + base_sel + prefix] = (unsigned)b;
            values[start + base_sel + prefix] = row[b];
        }
        base_sel += total;
    }
}

// Sets excluded values to negative infinity, below every correlation. Excludes the
// listed members of each row and every pair of marked columns.
extern "C" __global__ void mask_edges(float *c, u64 m, u64 first, const u64 *offsets,
                                      const unsigned *members, const unsigned char *marked) {
    u64 a = first + blockIdx.x;
    float *row = c + blockIdx.x * m;
    if (marked[a]) {
        for (u64 b = threadIdx.x; b < m; b += blockDim.x) {
            if (marked[b])
                row[b] = __int_as_float(0xff800000);
        }
    }
    __syncthreads();
    for (u64 p = offsets[a] + threadIdx.x; p < offsets[a + 1]; p += blockDim.x) {
        row[members[p]] = __int_as_float(0xff800000);
    }
}

// Adds the Fisher transform of each r, clipped to [-limit, limit], to out. A
// nonzero reset starts a new sum.
extern "C" __global__ void fisher_sum(const float *r, u64 count, float limit, int reset,
                                      float *out) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        float x = r[i];
        float z = x >= 1.f ? limit : (x <= -1.f ? -limit : atanhf(x));
        out[i] = (reset ? 0.f : out[i]) + fminf(limit, fmaxf(-limit, z));
    }
}
