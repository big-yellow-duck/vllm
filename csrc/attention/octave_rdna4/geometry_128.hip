// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include <type_traits>

#include "geometry.hip"

template struct octave_rdna4::geometry::Dense<128>;

namespace octave_rdna4::geometry {

int slot_bytes_128(int64_t format) {
  switch (format) {
    case 3:
      return Format<false, 3, 128>::Bytes;
    case 4:
      return Format<false, 4, 128>::Bytes;
    case 19:
      return Format<true, 3, 128>::Bytes;
    default:
      return 0;
  }
}

namespace {
namespace d128 {

using Layout = Format<false, 4, 128>;

constexpr int Head = Layout::D;
constexpr int Heads = 32;
constexpr float Log2e = 1.4426950408889634f;
constexpr float ProbabilityScale = 16384.f;

__device__ __forceinline__ float other_half(float x) {
  return __uint_as_float(
      __builtin_amdgcn_permlanex16(__float_as_uint(x), __float_as_uint(x),
                                   0x76543210u, 0xfedcba98u, true, false));
}

// Store V in the same token order as the score fragment. This lets PV
// consume probabilities without an even/odd transpose in the inner loop.
__device__ __forceinline__ int value_half(int t) {
#if defined(__GFX11__)
  return t % 2;
#else
  return t / 8;
#endif
}
__device__ __forceinline__ int value_element(int t) {
#if defined(__GFX11__)
  return t / 2;
#else
  return t % 8;
#endif
}

// Prefill and two-wave decode keep a full gfx11 WMMA operand in each
// half-wave. Grouped verification uses smaller fragments to leave room
// for unpacking and prefetching the next tile. SharedLanes counts the
// distinct LDS addresses used by a wave for one operand load.
#if defined(__GFX11__)
using ResidentQuery = H16;
using CentroidScale = _Float16;
constexpr int SharedLanes = 16, MinLiveSplits = 32;
#else
using ResidentQuery = H8;
using CentroidScale = float;
constexpr int SharedLanes = 32, MinLiveSplits = 64;
#endif

// For a shared operand, gfx11 can read both halves directly instead of
// exchanging four registers with the other half-wave for each WMMA.
// The swizzle keeps the second vector at a fixed XOR distance.
template <int Distance, class Rhs>
__device__ __forceinline__ F8 multiply_shared(const H8* tile, int index,
                                              Rhs rhs, F8 accum) {
#if defined(__GFX11__)
  H16 lhs = pair_halves(tile[index], tile[index ^ Distance]);
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(lhs, wmma_input(rhs),
                                                    accum);
#else
  return matrix_multiply(tile[index], rhs, accum);
#endif
}

template <bool Packed>
__device__ __forceinline__ void limit_lds_reads(int i) {
#if defined(__GFX11__)
  // Limit pending LDS reads to two pairs: one prefill dimension (two
  // tiles) or two packed dimensions. Hoisting all pairs hurts occupancy.
  if (!Packed || i % 2 == 0) __builtin_amdgcn_sched_barrier(0);
#endif
}

// Each wave owns 16 query/head rows and 64 or 128 output channels. Put
// keys on the first WMMA's rows so the 8 probabilities in each lane go
// straight into the second WMMA. Only the two halves of a wave reduce.
template <int Fragments = 8, class Query = H8>
struct Wave {
  Query query[Fragments];
  F8 accum[Fragments] = {};
  float max_score = -INFINITY, mass = 0.f;

  __device__ __forceinline__ int first_fragment() const {
    return Fragments == 8 ? 0 : (threadIdx.x / 32) * Fragments;
  }

  template <int Tiles, bool Packed>
  __device__ __forceinline__ void step(const H8* data, int start, int first,
                                       int last, float log_scale) {
    const int lane = threadIdx.x % SharedLanes, col = lane % 16,
              half = lane / 16;
    F8 score[Tiles] = {};
#pragma unroll
    for (int i = 0; i < Fragments; ++i) {
      limit_lds_reads<Packed>(i);
      const int index =
          Packed ? col * 16 + ((2 * i + half) ^ col) : i * 32 + lane;
#pragma unroll
      for (int j = 0; j < Tiles; ++j) {
        score[j] = multiply_shared<Packed ? 1 : 16>(data + j * 512, index,
                                                    query[i], score[j]);
      }
    }
    accumulate<Tiles, Packed>(data + 256, score, start, first, last, log_scale);
  }

  template <int Tiles, bool Packed>
  __device__ __forceinline__ void accumulate(const H8* values,
                                             F8 (&score)[Tiles], int start,
                                             int first, int last,
                                             float log_scale) {
    const int lane = threadIdx.x % 32, col = lane % 16, half = lane / 16;
    if (start < first || start + Tiles * 16 > last) {
#pragma unroll
      for (int j = 0; j < Tiles; ++j) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int k = start + j * 16 + half * HalfOffset + e * RowStride;
          if (k < first || k >= last) score[j][e] = -INFINITY;
        }
      }
    }
    float m = -INFINITY;
#pragma unroll
    for (int j = 0; j < Tiles; ++j) {
#pragma unroll
      for (int e = 0; e < 8; ++e) m = fmaxf(m, score[j][e]);
    }
    m = fmaxf(m, other_half(m)) * log_scale;
    // Allow a probability up to two before rescaling the accumulator.
    // The exact power of two preserves small probabilities in FP16.
    bool update = m > max_score + 1.f;
    float alpha = 1.f;
    if (__builtin_amdgcn_ballot_w32(update)) {
      float next = update ? m : max_score;
      alpha =
          __builtin_amdgcn_exp2f(max_score - (next == -INFINITY ? 0.f : next));
      max_score = next;
#pragma unroll
      for (int i = 0; i < Fragments; ++i) accum[i] *= alpha;
    }
    H8 prob[Tiles];
    float pm = 0.f;
    const float safe_max = max_score == -INFINITY ? 0.f : max_score;
#pragma unroll
    for (int j = 0; j < Tiles; ++j) {
      F8 p;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        p[e] = __builtin_amdgcn_exp2f(fmaf(score[j][e], log_scale, -safe_max));
        pm += p[e];
      }
      prob[j] = __builtin_convertvector(p * ProbabilityScale, H8);
    }
    mass = fmaf(mass, alpha, pm + other_half(pm));
    const int source = lane % SharedLanes;
#pragma unroll
    for (int i = 0; i < Fragments; ++i) {
      limit_lds_reads<Packed>(i);
      const int x = 2 * (first_fragment() + i) + col / 8;
      const int index = Packed ? x * 16 + ((col % 8 + 8 * (source / 16)) ^ x)
                               : i * 32 + source;
#pragma unroll
      for (int j = 0; j < Tiles; ++j) {
        accum[i] = multiply_shared<Packed ? 8 : 16>(values + j * 512, index,
                                                    prob[j], accum[i]);
      }
    }
  }

  template <bool Split>
  __device__ __forceinline__ void write(float* dst) const {
    const int half = threadIdx.x % 32 / 16;
    const float norm = (1.f / ProbabilityScale) * (Split ? 1.f : 1.f / mass);
#pragma unroll
    for (int i = 0; i < Fragments; ++i) {
      F8 value = accum[i] * norm;
      float* ptr = dst + 16 * (first_fragment() + i);
#if defined(__GFX11__)
      // Store each lane's split contiguously. Only the merge needs to
      // undo the even/odd WMMA layout. Prefill writes final outputs.
      if constexpr (!Split) {
  #pragma unroll
        for (int e = 0; e < 8; ++e)
          ptr[half * HalfOffset + e * RowStride] = value[e];
        continue;
      }
#endif
      __builtin_memcpy(ptr + 8 * half, &value, sizeof(value));
    }
    if constexpr (Split) {
      if (!half && first_fragment() == 0) {
        dst[Head] = max_score / Log2e;
        dst[Head + 1] = mass;
        // Propagate an invalid split even when another split has valid mass.
        if (!__builtin_isfinite(mass)) {
          dst[0] = __builtin_nanf("");
          dst[Head] = 0.f;
          dst[Head + 1] = 1.f;
        }
      }
    }
  }
};

template <class T>
__device__ __forceinline__ bool rotate(float (&v)[4], Activation query, int row,
                                       const uint32_t* signs_ptr, float scale) {
  int lane = threadIdx.x % 32;
  load<Layout, T>(v, query, row / Heads, row % Heads, lane);
  bool safe = true;
#pragma unroll
  for (int i = 0; i < 4; ++i) safe &= fabsf(v[i]) <= 65504.f;
  signs<Layout>(v, signs_ptr, lane);
  transform<Layout, false>(v, lane);
#pragma unroll
  for (int i = 0; i < 4; ++i) safe &= fabsf(v[i]) * scale <= 2.f;
  return __all(safe);
}

__device__ __forceinline__ bool safe_output(const float (&v)[4]) {
  float peak = 0;
  bool safe = true;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    safe &= __builtin_isfinite(v[i]);
    peak = fmaxf(peak, fabsf(v[i]));
  }
  return __all(safe) && maximum(peak) >= 1.e-4f;
}

using B4 = signed char __attribute__((ext_vector_type(4)));
using H4 = _Float16 __attribute__((ext_vector_type(4)));
using F4 = float __attribute__((ext_vector_type(4)));

// A vector contains four low nibbles followed by four high nibbles.
__device__ __forceinline__ H4 dequantize_four(uint32_t codes,
                                              CentroidScale scale) {
  const uint32_t index = codes & 0x07070707u;
#if defined(__GFX11__)
  // Select one byte per nibble. Bias each signed centroid c by 128 in
  // the constant tables. FP16 bits 0x4c00 | (c + 128) encode 18 + c/64,
  // so subtracting 18 is exact, even for the smallest cache scales.
  constexpr uint32_t Bias = 0x80808080u;
  const uint32_t mask =
      __builtin_amdgcn_perm(0xffffffffu, 0u, (codes >> 1) & 0x04040404u);
  const uint32_t bytes = (lower_centroids(index, Bias) & ~mask) |
                         (upper_centroids(index, Bias) & mask);
  using U2 = uint32_t __attribute__((ext_vector_type(2)));
  U2 packed = {__builtin_amdgcn_perm(0x4c4c4c4cu, bytes, 0x04010400u),
               __builtin_amdgcn_perm(0x4c4c4c4cu, bytes, 0x04030402u)};
  return (__builtin_bit_cast(H4, packed) - (_Float16)18.f) * scale;
#else
  const uint32_t mask = ((codes >> 3) & 0x01010101u) * 0xffu;
  uint32_t r =
      (lower_centroids(index) & ~mask) | (upper_centroids(index) & mask);
  F4 f = __builtin_convertvector(__builtin_bit_cast(B4, r), F4);
  return __builtin_convertvector(f * scale, H4);
#endif
}

__device__ __forceinline__ H8 dequantize(uint32_t word, _Float16 scale) {
#if defined(__GFX11__)
  const CentroidScale factor = scale;
#else
  const CentroidScale factor = float(scale) / 64.f;
#endif
  H4 a = dequantize_four(word, factor);
  H4 b = dequantize_four(word >> 4, factor);
  return __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7);
}

// The output is free until split merge, so it can hold all rotated Q.
template <class T>
__global__ void rotate_queries(_Float16* rotated, Activation query,
                               const uint32_t* signs_ptr, float scale) {
  int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
  float v[4];
  bool safe = rotate<T>(v, query, row, signs_ptr, scale);
#pragma unroll
  for (int i = 0; i < 4; ++i)
    rotated[row * Head + lane + 32 * i] =
        safe ? (_Float16)v[i] : (_Float16)__builtin_nanf("");
}

// Each wave reduces four splits at a time. Only the first wave needs to
// exchange results, normalize, and invert the V rotation.
struct Reduction {
  static constexpr int Stride = Head + 2;
  float values[4] = {};
  float maximum = -INFINITY, mass = 0.f;

  __device__ __forceinline__ void add(const float* src, int count, int lane) {
    float next = maximum;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if (i < count) next = fmaxf(next, src[i * Stride + Head]);
    float alpha = mass > 0.f ? __expf(maximum - next) : 0.f;
    mass *= alpha;
    maximum = next;
#pragma unroll
    for (int i = 0; i < 4; i++) values[i] *= alpha;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (i >= count) break;
      const auto* p = src + i * Stride;
      const float l = p[Head + 1];
      const float w = l > 0.f ? __expf(p[Head] - next) : 0.f;
      mass = fmaf(w, l, mass);
#pragma unroll
      for (int j = 0; j < 4; j++)
        values[j] = fmaf(w, p[lane + 32 * j], values[j]);
    }
  }

#if defined(__GFX11__)
  __device__ __forceinline__ void reduce(const float* src, int count, int lane,
                                         int wave = 0, int waves = 1) {
    int i = 4 * wave;
    // A constant count lets gfx11 issue all four sets of reads together.
    // Keep the tail separate for odd split counts and small graph buckets.
    for (; i + 4 <= count; i += 4 * waves) add(src + i * Stride, 4, lane);
    if (i < count) add(src + i * Stride, count - i, lane);
  }
#endif
};

// A captured single-token decode can reserve 256 splits for a long prefix.
// Limit the work on short prefixes without a host read or a graph change.
__device__ __forceinline__ int live_splits(int reserved, int length) {
#if defined(__gfx1151__)
  // Two KV heads and 60 splits give six workgroups per WGP on gfx1151.
  return min(reserved, length <= 4096 ? MinLiveSplits : 60);
#elif defined(__GFX11__)
  // Balance the two KV heads over 48 WGPs and cap the FP32 merge traffic.
  const int target = length <= 4096    ? MinLiveSplits
                     : length <= 65536 ? 96
                                       : 192;
  return min(reserved, target);
#else
  return min(reserved, max(MinLiveSplits, (length + 127) / 128));
#endif
}

template <class T>
__global__ __launch_bounds__(256) void finish_decode(
    float* out, const float* partials, int splits, Activation query,
    PagedCache cache, const int32_t* table, int64_t stride, const int32_t* map,
    const int32_t* lengths, const uint32_t* sgn, float scale, bool direct) {
  constexpr int Stride = Reduction::Stride;
  const int row = blockIdx.x, lane = threadIdx.x % 32;
  const int wave = threadIdx.x / 32, waves = blockDim.x / 32;
  const float* src = partials + int64_t(row) * splits * Stride;
  if (direct && splits > MinLiveSplits)
    splits = live_splits(splits, lengths[row / Heads]);
  Reduction r;
#if defined(__GFX11__)
  // Map the logical channel to the contiguous fragment stored by Wave.
  // The LDS exchange and inverse rotation below use logical channels.
  const int channel = (lane & 16) + (lane % 2) * 8 + (lane % 16) / 2;
  r.reduce(src, splits, channel, wave, waves);
#else
  for (int i = 4 * wave; i < splits; i += 4 * waves)
    r.add(src + i * Stride, splits - i, lane);
#endif
  if (waves > 1) {
    extern __shared__ float shared[];
    float* dst = shared + wave * Stride;
#pragma unroll
    for (int j = 0; j < 4; j++) dst[lane + 32 * j] = r.values[j];
    if (!lane) {
      dst[Head] = r.maximum;
      dst[Head + 1] = r.mass;
    }
    matrix_lds_barrier();
    if (wave) return;
    r = {};
#if defined(__GFX11__)
    r.reduce(shared, waves, lane);
#else
    for (int i = 0; i < waves; i += 4)
      r.add(shared + i * Stride, waves - i, lane);
#endif
  }
  float inv = r.mass > 0.f ? 1.f / r.mass : 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) r.values[i] *= inv;
  transform<Layout, true>(r.values, lane);
  signs<Layout>(r.values, sgn, lane);
  if (!safe_output(r.values)) {
    scalar_row<Layout, T, false>(out, nullptr, query, {}, {}, cache, table,
                                 stride, map, lengths, 0, sgn, scale,
                                 row / Heads, row % Heads, 0, Heads, 1, lane);
    return;
  }
#pragma unroll
  for (int i = 0; i < 4; i++)
    out[int64_t(row) * Head + lane + 32 * i] = r.values[i];
}

// For direct gfx11 decode, form the query operand inside each split.
// Two lanes per head in each wave own the two 32-element halves of a
// 64-channel Hadamard block. The last butterfly exchanges halves and
// produces both WMMA inputs, avoiding a separate query rotation launch.
template <class T>
struct DirectQueries {
  Activation query;
  const uint32_t* signs;

  __device__ __forceinline__ void load(ResidentQuery (&dst)[4], int row,
                                       float scale) const {
    const int part = threadIdx.x / 16, half = part % 2;
    const T* src = static_cast<const T*>(query.data) +
                   (row / Heads) * query.token_stride +
                   (row % Heads) * query.head_stride + part * 32;
    const uint32_t mask = signs[part];
    float v[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      float x = float(src[i]);
      // As in rotate(), unsafe rows are repaired in FP32 by finish_decode.
      if (!(fabsf(x) <= 65504.f)) x = __builtin_nanf("");
      v[i] = (mask >> i) & 1u ? -x : x;
    }
#pragma unroll
    for (int delta = 1; delta < 32; delta *= 2) {
#pragma unroll
      for (int i = 0; i < 32; ++i) {
        if (!(i & delta)) {
          float a = v[i], b = v[i + delta];
          v[i] = a + b;
          v[i + delta] = a - b;
        }
      }
    }
    float peak = 0.f;
    auto convert = [&](float x) {
      x *= .125f;
      peak = fmaxf(peak, fabsf(x));
      return (_Float16)x;
    };
    constexpr int elements = sizeof(ResidentQuery) / sizeof(_Float16);
    const int first = half * (16 - elements);
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const float other = other_half(v[i]);
      const int j = i % 16 - first;
      if (j >= 0 && j < elements) {
        dst[i / 16][j] = convert(v[i] + other);
        dst[2 + i / 16][j] = convert(half ? other - v[i] : v[i] - other);
      }
    }
    if (peak * scale > 2.f) dst[0][0] = (_Float16)__builtin_nanf("");
  }
};

// A causal wave covers one position. A bidirectional wave covers
// four. Direct decode uses one wave on RDNA4. On gfx11 a pair of
// waves splits the head at the 64-channel K scale boundary, exchanges
// partial dot products once per tile, and accumulates disjoint V rows.
template <int Waves, bool Bidirectional, class Queries>
__device__ __forceinline__ void verify_range(
    float* partials, Queries input, PagedCache cache, const int32_t* table,
    int64_t stride, int base, int count, int req, int initial, float scale) {
  constexpr int Group = Bidirectional ? 4 : 16;
  const int tid = threadIdx.x, lane = tid % 32;
  const int wave = __builtin_amdgcn_readfirstlane(tid / 32);
  const int kv = blockIdx.y;
  constexpr bool Direct = Waves <= 2;
  constexpr int Fragments = Direct ? 8 / Waves : 8;
  const int local = Waves == 2 ? 0 : wave * (16 / Group) + (lane % 16) / Group;
  const int q = base + min(count - 1, local);
  const int row = q * Heads + kv * Group + lane % Group;
  bool valid = initial > 0;
  int first = cache.window ? max(0, initial - cache.window) : 0;
  int last = initial + count - 1;
  int length = initial + local;
  int lo = cache.window ? max(0, length - cache.window) : 0;
  int hi = length;
  if constexpr (Bidirectional) {
    if (valid) {
      const int end = cache.non_causal_lens[req];
      valid = end >= last;
      last = cache.window ? last + min(end - last, cache.window - 1) : end;
      hi = cache.window ? length + min(end - length, cache.window - 1) : end;
    }
  }
  const int split = blockIdx.z;
  const int splits = Direct ? live_splits(gridDim.z, initial) : gridDim.z;
  if constexpr (Direct)
    if (split >= splits) return;
  // Split in units of whole tiles. A page contains an integral number
  // of tiles, so all lanes can use the same page lookup.
  const int tiles = valid ? (last + 15) / 16 - first / 16 : 0;
  const int begin = (first / 16 + tiles * split / splits) * 16;
  const int end = (first / 16 + tiles * (split + 1) / splits) * 16;
  lo = max(lo, begin);
  hi = min(hi, end);
  using Query = std::conditional_t<Waves == 2, ResidentQuery, H8>;
  Wave<Fragments, Query> state;
  if constexpr (Waves == 2) {
    input.load(state.query, row, scale);
  } else {
#pragma unroll
    for (int i = 0; i < Fragments; i++) {
      const int x = Waves == 1 ? i + 8 * (lane / 16) : 2 * i + lane / 16;
      state.query[i] = input[row * 16 + x];
    }
  }
  __shared__ H8 tile[Direct ? 256 : 512];
  auto* values = Direct ? tile : tile + 256;
  const int shift = __ffs(cache.page_size) - 1;
  if (begin < end) {
    // Overlap global reads with the previous WMMA steps. Each wave that
    // handles more keys has fewer registers available for prefetching.
    constexpr int Count = 16 / Waves;
    constexpr int Ahead = Waves >= 8 ? 2 : Waves == 1 ? 0 : 1;
    struct Word {
      uint32_t codes;
      _Float16 scale;
    };
    struct Block {
      Word words[Count];
    };
    // A 16-wave block assigns eight waves each to K and V. Smaller
    // blocks load alternating K and V words in each lane.
    auto value_word = [=](int j) {
      return Waves == 16 ? wave >= 8 : j % 2 != 0;
    };
    auto position = [=](int j) {
      return Direct ? lane % 16 : (tid % 256) / 16 + (j / 2) * Waves * 2;
    };
    auto channel = [=](int j) {
      if constexpr (Waves == 2) return wave * 8 + (j / 2) * 2 + lane / 16;
      return Direct ? (lane / 16) * 8 + j / 2 : lane % 16;
    };
    auto read = [&](int pos) {
      Block block;
      const int page = table[req * stride + (pos >> shift)];
#pragma unroll
      for (int j = 0; j < Count; j++) {
        const int x = channel(j);
        int p = max(first, min(pos + position(j), last - 1));
        const auto* slot = cache.at(page, kv, p & (cache.page_size - 1));
        const auto* scales =
            reinterpret_cast<const _Float16*>(slot + Layout::SOff);
        const bool v = value_word(j);
        const auto* codes = slot + (v ? Layout::VOff : 0);
        block.words[j] = {reinterpret_cast<const uint32_t*>(codes)[x],
                          scales[v ? 2 : x / 8]};
      }
      return block;
    };
    Block pending[Ahead + 1];
#pragma unroll
    for (int i = 0; i < Ahead; i++)
      pending[i] = read(min(end - 16, begin + 16 * i));
    for (int pos = begin; pos < end; pos += 16) {
      pending[Ahead] = read(min(end - 16, pos + 16 * Ahead));
      if constexpr (Waves == 1) __builtin_amdgcn_sched_barrier(0);
      F8 dot[1] = {};
#pragma unroll
      for (int j = 0; j < Count; j++) {
        const int t = position(j), x = channel(j);
        Word w = pending[0].words[j];
        H8 data = dequantize(w.codes, w.scale);
        // Swizzle the two operands so adjacent lanes read distinct
        // 16-byte vectors from different LDS banks in both WMMAs.
        if (value_word(j)) {
#pragma unroll
          for (int i = 0; i < 8; i++) {
            const int vector = x * 16 + ((i + 8 * value_half(t)) ^ x);
            reinterpret_cast<_Float16*>(values)[vector * 8 + value_element(t)] =
                data[i];
          }
        } else if constexpr (Direct) {
          dot[0] = matrix_multiply(data, state.query[j / 2], dot[0]);
        } else {
          tile[t * 16 + (x ^ t)] = data;
        }
      }
      __shared__ F8 partial_dot[Waves == 2 ? 64 : 1];
      if constexpr (Waves == 2) partial_dot[tid] = dot[0];
      matrix_lds_barrier();
      if constexpr (Waves == 2) dot[0] += partial_dot[tid ^ 32];
#pragma unroll
      for (int i = 0; i < Ahead; i++) pending[i] = pending[i + 1];
      if constexpr (Direct)
        state.template accumulate<1, true>(values, dot, pos, lo, hi,
                                           scale * Log2e);
      else if (wave * (16 / Group) < count)
        state.template step<1, true>(tile, pos, lo, hi, scale * Log2e);
      matrix_lds_barrier();
    }
  }
  if (local < count)
    state.template write<true>(partials +
                               (int64_t(row) * gridDim.z + split) * (Head + 2));
}

template <int Waves, bool Bidirectional, class Input>
__global__ __launch_bounds__(Waves * 32) void verify(
    float* partials, Input input, PagedCache cache, const int32_t* table,
    int64_t stride, const int32_t* map, const int32_t* lengths, int tokens,
    float scale) {
  constexpr int Queries = Waves <= 2 ? 1 : Waves * (Bidirectional ? 4 : 1);
  static_assert(Queries < 32, "Ballot must include a stop bit");
  int base = blockIdx.x * Queries;
  const int limit = min(tokens, base + Queries);
  // Consume each consecutive run separately. Every wave finds the same
  // boundary, including in a partially filled graph bucket. A zero-length
  // run produces empty partials without looking up a page or sequence.
  do {
    const int initial = lengths[base], req = map[base];
    int count = limit - base;
    if constexpr (Queries > 1) {
      const int i = threadIdx.x % 32;
      bool stop =
          i >= count || (initial > 0 ? map[base + i] != req ||
                                           lengths[base + i] != initial + i
                                     : lengths[base + i] > 0);
      count = __ffs(__builtin_amdgcn_ballot_w32(stop)) - 1;
    }
    verify_range<Waves, Bidirectional>(partials, input, cache, table, stride,
                                       base, count, req, initial, scale);
    base += count;
  } while (Queries > 1 && base < limit);
}

constexpr int Gfx11RepairWaves = 16;

template <class T>
__global__ void finish_prefill(float* out, Activation query, Activation key,
                               Activation value, PagedCache cache,
                               const int32_t* table, int64_t stride,
                               const int32_t* starts, const int32_t* lengths,
                               int requests, const uint32_t* sgn, float scale) {
#if defined(__GFX11__)
  constexpr int Waves = Gfx11RepairWaves;
  const int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int row = blockIdx.x * Waves + wave;
#else
  int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
#endif
  float v[4];
  bool safe = rotate<T>(v, query, row, sgn, scale);
#pragma unroll
  for (int i = 0; i < 4; i++) v[i] = out[int64_t(row) * Head + lane + i * 32];
#if defined(__GFX11__)
  // One outlier can otherwise leave a single wave scanning the whole
  // prefix. Check one row per wave, then split each repair across the
  // workgroup. All waves must visit the same set of rows in the same order.
  __shared__ unsigned failed[Waves];
  __shared__ float partials[Waves * Reduction::Stride];
  const bool repair = !safe || !safe_output(v);
  if (!lane) failed[wave] = repair;
  matrix_lds_barrier();
  unsigned mask = __builtin_amdgcn_ballot_w32(lane < Waves && failed[lane]);
  while (mask) {
    const int current = blockIdx.x * Waves + __ffs(mask) - 1;
    scalar_row<Layout, T, true, false, true>(
        out, partials, query, key, value, cache, table, stride, starts, lengths,
        requests, sgn, scale, current / Heads, current % Heads, wave, Heads,
        Waves, lane);
    matrix_lds_barrier();
    if (!wave) {
      Reduction r;
      r.reduce(partials, Waves, lane);
      const float inv = r.mass > 0.f ? 1.f / r.mass : 0.f;
  #pragma unroll
      for (int i = 0; i < 4; ++i)
        out[int64_t(current) * Head + lane + 32 * i] = r.values[i] * inv;
    }
    mask &= mask - 1;
    matrix_lds_barrier();
  }
#else
  if (!safe || !safe_output(v))
    scalar_row<Layout, T, true>(out, nullptr, query, key, value, cache, table,
                                stride, starts, lengths, requests, sgn, scale,
                                row / Heads, row % Heads, 0, Heads, 1, lane);
#endif
}

__device__ __forceinline__ int visible_start(int window, int prefix) {
  return window ? max(0, prefix + 1 - window) : 0;
}

// Stage the visible K/V once per attention call. Prefix rows are restored
// to their original basis so the live chunk can be copied without rotation.
// Packs of 16 keys are written directly in the two WMMA operand layouts.
template <class T>
__global__ __launch_bounds__(256) void expand(
    H8* data, Activation key, Activation value, PagedCache cache,
    const int32_t* table, int64_t stride, const int32_t* starts,
    const int32_t* lengths, const uint32_t* sgn, int capacity, int first_req) {
  const int req = first_req + blockIdx.z, kv = blockIdx.y;
  const int start = starts[req], chunk = starts[req + 1] - start;
  const int n = lengths[req], prefix = n - chunk;
  const int low = visible_start(cache.window, prefix);
  const int pos0 = low + 16 * blockIdx.x;
  if (chunk <= 0 || prefix < 0 || pos0 - low >= ((n - low + 31) / 32) * 32 ||
      n - low > capacity)
    return;
  const int tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
  __shared__ alignas(16) _Float16 staged[2][16][Head + 8];
#pragma unroll
  for (int z = 0; z < 2; z++) {
    int t = wave + 8 * z, pos = pos0 + t;
    float k[4] = {}, v[4] = {};
    if (pos < prefix) {
      const int page = table[req * stride + pos / cache.page_size];
      const uint8_t* slot = cache.at(page, kv, pos % cache.page_size);
#pragma unroll
      for (int d = 0; d < 4; d++) {
        k[d] = kval<Layout>(slot, lane + d * 32);
        v[d] = vval<Layout>(slot, lane + d * 32);
      }
      transform<Layout, false>(k, lane);
      transform<Layout, true>(v, lane);
      signs<Layout>(k, sgn, lane);
      signs<Layout>(v, sgn, lane);
    } else if (pos < n) {
      load<Layout, T>(k, key, start + pos - prefix, kv, lane);
      load<Layout, T>(v, value, start + pos - prefix, kv, lane);
    }
#pragma unroll
    for (int d = 0; d < 4; d++) {
      staged[0][t][lane + d * 32] = (_Float16)k[d];
      staged[1][t][lane + d * 32] = (_Float16)v[d];
    }
  }
  matrix_lds_barrier();
  H8* ptr =
      data + ((int64_t(blockIdx.z) * 2 + kv) * capacity + 16 * blockIdx.x) * 32;
  const int dim = wave * 16 + lane % 16;
  H8 v;
#pragma unroll
  for (int i = 0; i < 8; i++)
    v[i] = staged[1][(lane / 16) * HalfOffset + i * RowStride][dim];
  ptr[tid] = *reinterpret_cast<const H8*>(
      &staged[0][lane % 16][wave * 16 + (lane / 16) * 8]);
  ptr[tid + 256] = v;
}

template <class T, int Waves>
__global__ __launch_bounds__(Waves * 32) void prefill(
    float* out, Activation query, const H8* data, const int32_t* starts,
    const int32_t* lengths, int requests, int capacity, int window,
    int first_req, int active, int tokens, float scale) {
  // A non-aligned request owns its first partial tile, and regular
  // tiles end at the next boundary. No query is computed twice.
  const int full = (tokens + Waves - 1) / Waves;
#if defined(__GFX11__)
  // Schedule both KV heads of the longest causal tiles first. The extra
  // workgroups for ragged starts keep their original request indices.
  const int block = blockIdx.y * gridDim.x + blockIdx.x;
  const int tile = block / 2, kv = block % 2;
  int base = (tile < full ? full - 1 - tile : tile) * Waves;
#else
  const int tile = blockIdx.x, kv = blockIdx.y;
  int base = tile * Waves;
#endif
  int req, limit;
  if (base < tokens) {
    req = request_for(starts, requests, base);
    limit = starts[req + 1];
  } else {
    req = first_req + tile - full;
    base = starts[req];
    if (base % Waves == 0 || base == starts[req + 1]) return;
    limit = min(starts[req + 1], base + Waves - base % Waves);
  }
  if (req < first_req || req >= first_req + active) return;
  const int start = starts[req], n = lengths[req];
  const int prefix = n - (starts[req + 1] - start),
            low = visible_start(window, prefix);
  const int tid = threadIdx.x, lane = tid % 32;
  const int wave = __builtin_amdgcn_readfirstlane(tid / 32);
  const int q = min(base + wave, limit - 1);
  const int head = kv * 16 + lane % 16, row = q * Heads + head;
  if (prefix < 0 || n - low > capacity) {
    if (base + wave < limit) {
      for (int d = lane / 16; d < Head; d += 2)
        out[int64_t(row) * Head + d] = __builtin_nanf("");
    }
    return;
  }
  const int end = prefix + q - start + 1 - low;
  const int begin = window ? max(0, end - window) : 0;
  const int qend = prefix + base - start + 1 - low;
  const int k0 = window ? max(0, qend - window) / 32 * 32 : 0;
  const int k1 = qend + min(Waves, limit - base) - 1;
  Wave<8, ResidentQuery> state;
  constexpr int Elements = sizeof(ResidentQuery) / sizeof(_Float16);
  const int first = (lane / 16) * (16 - Elements);
  const T* src = static_cast<const T*>(query.data) + q * query.token_stride +
                 head * query.head_stride;
#pragma unroll
  for (int i = 0; i < 8; i++) {
#pragma unroll
    for (int a = 0; a < Elements; a++)
      state.query[i][a] = (_Float16)float(src[i * 16 + first + a]);
  }
  __shared__ H8 staged[1024];
  const H8* ptr = data + (int64_t(req - first_req) * 2 + kv) * capacity * 32;
  // A fixed trip count lets the compiler issue all tile loads before
  // waiting for the first one, without a per-lane bounds check.
  constexpr int Threads = Waves * 32;
  static_assert(1024 % Threads == 0);
  for (int pos = k0; pos < k1; pos += 32) {
#pragma unroll
    for (int i = 0; i < 1024; i += Threads)
      staged[tid + i] = ptr[pos * 32 + tid + i];
    matrix_lds_barrier();
    state.step<2, false>(staged, pos, begin, end, scale * Log2e);
    matrix_lds_barrier();
  }
  if (base + wave < limit) state.write<false>(out + int64_t(row) * Head);
}
}  // namespace d128
}  // namespace

template <int Waves, bool Bidirectional>
int GroupedDecode<Waves, Bidirectional>::launch(
    float* out, float* partials, Activation query, PagedCache cache,
    const int32_t* table, int64_t stride, const int32_t* map,
    const int32_t* lengths, const uint32_t* signs, int tokens, int splits,
    float scale, int dtype, hipStream_t stream) {
  constexpr int heads = d128::Heads;
  auto launch = [&]<class T>() {
    auto input = [&]() {
      if constexpr (Waves == 2) {
        return d128::DirectQueries<T>{query, signs};
      } else {
        auto* rotated = reinterpret_cast<_Float16*>(out);
        d128::rotate_queries<T>
            <<<tokens * 8, 128, 0, stream>>>(rotated, query, signs, scale);
        return reinterpret_cast<const H8*>(rotated);
      }
    }();
    constexpr int tile = Waves <= 2 ? 1 : Waves * (Bidirectional ? 4 : 1);
    const dim3 grid((tokens + tile - 1) / tile, cache.heads, splits);
    d128::verify<Waves, Bidirectional><<<grid, Waves * 32, 0, stream>>>(
        partials, input, cache, table, stride, map, lengths, tokens, scale);
    const int waves = std::min(8, (splits + 3) / 4);
    int bytes = waves > 1 ? waves * (d128::Head + 2) * sizeof(float) : 0;
    d128::finish_decode<T><<<tokens * heads, waves * 32, bytes, stream>>>(
        out, partials, splits, query, cache, table, stride, map, lengths, signs,
        scale, Waves <= 2);
  };
  if (dtype)
    launch.template operator()<hip_bfloat16>();
  else
    launch.template operator()<__half>();
  return hipGetLastError();
}

template struct GroupedDecode<1>;
template struct GroupedDecode<2>;
template struct GroupedDecode<8>;
template struct GroupedDecode<16>;
template struct GroupedDecode<4, true>;

template <int Waves>
int TiledPrefill<Waves>::launch(float* out, _Float16* tiles, Activation query,
                                Activation key, Activation value,
                                PagedCache cache, const int32_t* table,
                                int64_t stride, const int32_t* starts,
                                const int32_t* lengths, const uint32_t* signs,
                                int requests, int tokens, int buffers,
                                int capacity, float scale, int dtype,
                                bool gfx11, hipStream_t stream) {
  auto* data = reinterpret_cast<H8*>(tiles);
  auto launch = [&]<class T>() {
    // Bound transient storage independently of the number of prompts.
    for (int first = 0; first < requests; first += buffers) {
      const int active = std::min(buffers, requests - first);
      d128::expand<T><<<dim3(capacity / 16, 2, active), 256, 0, stream>>>(
          data, key, value, cache, table, stride, starts, lengths, signs,
          capacity, first);
      int blocks = (tokens + Waves - 1) / Waves + (requests > 1 ? active : 0);
      d128::prefill<T, Waves><<<dim3(blocks, 2), Waves * 32, 0, stream>>>(
          out, query, data, starts, lengths, requests, capacity, cache.window,
          first, active, tokens, scale);
    }
    const int waves = gfx11 ? d128::Gfx11RepairWaves : 4;
    d128::finish_prefill<T>
        <<<tokens*(d128::Heads / waves), waves * 32, 0, stream>>>(
            out, query, key, value, cache, table, stride, starts, lengths,
            requests, signs, scale);
  };
  if (dtype)
    launch.template operator()<hip_bfloat16>();
  else
    launch.template operator()<__half>();
  return hipGetLastError();
}

template struct TiledPrefill<4>;
template struct TiledPrefill<8>;
}  // namespace octave_rdna4::geometry
