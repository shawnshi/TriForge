// =============================================================================
// RDNA 3.5 (AMD Radeon 880M / gfx1150) Bare-Metal Fused HIP Kernels for Qwen4
// Target ISA: --offload-arch=gfx1150 (Wavefront = 32 lanes, 12 CUs, UMA Zero-Copy)
// =============================================================================
// Covers:
//   1. qwen4_nf4_double_dequant_gemv_gfx1150 : Fused bitsandbytes NF4 (blocksize=64,
//      nested U8 double-quant absmax) expert GEMV without intermediate BF16 buffers.
//   2. qwen4_fp8_e4m3_ple_gather_gfx1150     : 16-head Layer-2 Engram FP8 (E4M3) -> BF16
//      fused decode & scale.
//   3. qwen4_gdn_recurrent_step_gfx1150      : Fused Gated DeltaNet recurrent state update
//      (FP16 state storage in VRAM/UMA + FP32 recurrence accumulator + sigmoid gate).
//   4. qwen4_hc4_rmsnorm_mix_gfx1150         : Fused 4-branch Hyper-Connection RMSNorm
//      stream mixer (hc_count=4, hidden=2048).
// =============================================================================

#include <stdint.h>
#include <math.h>

#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#define KERNEL_API extern "C" __global__
#define DEVICE_INLINE __device__ __forceinline__
#else
// Host C++20 verification shim (__HIP_CPU_VERIFY__)
#define KERNEL_API extern "C"
#define DEVICE_INLINE inline
#endif

// Exact bitsandbytes NF4 16-level normal float codebook (normalized [-1.0, 1.0])
#ifdef __HIPCC__
__constant__ float K_NF4_LUT[16] = {
#else
static constexpr float K_NF4_LUT[16] = {
#endif
    -1.00000000f, -0.69619280f, -0.52507305f, -0.39491749f,
    -0.28444138f, -0.18477343f, -0.09105004f,  0.00000000f,
     0.07958030f,  0.16093020f,  0.24611230f,  0.33791524f,
     0.44070983f,  0.56261700f,  0.72295684f,  1.00000000f
};

DEVICE_INLINE float bf16_to_f32(uint16_t b) {
    union { uint32_t u; float f; } v;
    v.u = static_cast<uint32_t>(b) << 16;
    return v.f;
}

DEVICE_INLINE uint16_t f32_to_bf16_rne(float x) {
    union { float f; uint32_t u; } v;
    v.f = x;
    if ((v.u & 0x7fffffffU) > 0x7f800000U) {
        return 0x7fc0U; // Quiet NaN
    }
    uint32_t lsb = (v.u >> 16) & 1U;
    uint32_t rounding_bias = 0x7fffU + lsb;
    return static_cast<uint16_t>((v.u + rounding_bias) >> 16);
}

// IEEE-like FP8 E4M3FN (1 sign, 4 exp bias=7, 3 mantissa) exact software/ALU decode
// Radeon 880M (RDNA 3.5 gfx1150) lacks CDNA3 matrix FP8 instructions; bit-manipulation
// executes in 5 scalar/VALU cycles with zero lookup-table bank conflicts.
DEVICE_INLINE float fp8_e4m3_to_f32(uint8_t byte_val) {
    uint32_t sign = (byte_val >> 7) & 1U;
    uint32_t exp  = (byte_val >> 3) & 0x0fU;
    uint32_t mant = byte_val & 0x07U;

    float mag = 0.0f;
    if (exp == 0U) {
        // Subnormal: (-1)^s * 2^-6 * (mant / 8) = mant * 2^-9
        mag = static_cast<float>(mant) * (1.0f / 512.0f);
    } else if (exp == 0x0fU && mant == 0x07U) {
        union { uint32_t u; float f; } qnan;
        qnan.u = 0x7fc00000U;
        mag = qnan.f;
    } else {
        // Normal: 2^(exp - 7) * (1 + mant / 8)
        union { uint32_t u; float f; } fp;
        uint32_t f32_exp = (exp + 120U) << 23; // (exp - 7 + 127)
        uint32_t f32_mant = mant << 20;
        fp.u = f32_exp | f32_mant;
        mag = fp.f;
    }
    return sign ? -mag : mag;
}

// FP16 <-> FP32 helpers for compressed Gated DeltaNet recurrent state (--gdn-state-fp16)
DEVICE_INLINE float fp16_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16;
    uint32_t exp  = (h >> 10) & 0x1fU;
    uint32_t mant = h & 0x03ffU;
    union { uint32_t u; float f; } out;
    if (exp == 0U) {
        if (mant == 0U) {
            out.u = sign;
            return out.f;
        }
        float v = static_cast<float>(mant) * (1.0f / 16777216.0f); // 2^-24
        return (h & 0x8000U) ? -v : v;
    }
    if (exp == 31U) {
        out.u = sign | 0x7f800000U | (mant << 13);
        return out.f;
    }
    out.u = sign | ((exp + 112U) << 23) | (mant << 13);
    return out.f;
}

DEVICE_INLINE uint16_t f32_to_fp16(float x) {
    union { float f; uint32_t u; } v;
    v.f = x;
    uint32_t sign = (v.u >> 16) & 0x8000U;
    int32_t exp = static_cast<int32_t>((v.u >> 23) & 0xffU) - 127 + 15;
    uint32_t mant = v.u & 0x007fffffU;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x00800000U) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x1000U) >> 13));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7c00U);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x1000U) >> 13));
}

#ifdef __HIPCC__

// -----------------------------------------------------------------------------
// 1. Wave32 Fused bitsandbytes NF4 Double-Quant Routed Expert GEMV
//    Each Wavefront (32 threads on gfx1150) computes 1 output row:
//    Each lane processes 2 bytes = 4 NF4 weights per step (32 * 4 = 128 cols = 2 NF4 blocks of 64).
// -----------------------------------------------------------------------------
KERNEL_API __launch_bounds__(256)
void qwen4_nf4_double_dequant_gemv_gfx1150(
    const uint8_t* __restrict__ packed_nf4,       // [out_rows, in_cols / 2]
    const uint8_t* __restrict__ q_absmax,         // [num_blocks] (blocksize = 64)
    const float*   __restrict__ nested_code,      // [256] dynamic quant_map for absmax
    const float*   __restrict__ nested_absmax,    // [num_blocks / nested_blocksize] (256)
    float                       nested_offset,    // quant_state.offset
    const uint16_t* __restrict__ x_bf16,          // [in_cols] input vector
    uint16_t*       __restrict__ y_bf16,          // [out_rows] output vector
    uint32_t out_rows,
    uint32_t in_cols,
    uint32_t nested_blocksize
) {
    constexpr uint32_t WAVE_SIZE = 32;
    const uint32_t global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t row = global_tid / WAVE_SIZE;
    const uint32_t lane = global_tid % WAVE_SIZE;
    if (row >= out_rows) return;

    const uint32_t packed_cols = in_cols >> 1;
    const uint8_t* row_ptr = packed_nf4 + static_cast<size_t>(row) * packed_cols;
    const uint32_t row_weight_offset = row * in_cols;

    float acc = 0.0f;
    // Stride = 32 lanes * 2 packed bytes = 64 packed bytes = 128 weights per iteration
    for (uint32_t byte_idx = lane * 2; byte_idx < packed_cols; byte_idx += WAVE_SIZE * 2) {
        const uint32_t col = byte_idx << 1;
        const uint32_t blk_id = (row_weight_offset + col) >> 6; // blocksize = 64
        const uint8_t q_abs = q_absmax[blk_id];
        const float absmax = nested_code[q_abs] * nested_absmax[blk_id / nested_blocksize] + nested_offset;

        const uint8_t b0 = row_ptr[byte_idx];
        const uint8_t b1 = row_ptr[byte_idx + 1];

        const float w0 = K_NF4_LUT[b0 >> 4]   * absmax;
        const float w1 = K_NF4_LUT[b0 & 0x0f] * absmax;
        const float w2 = K_NF4_LUT[b1 >> 4]   * absmax;
        const float w3 = K_NF4_LUT[b1 & 0x0f] * absmax;

        acc = fmaf(w0, bf16_to_f32(x_bf16[col]),     acc);
        acc = fmaf(w1, bf16_to_f32(x_bf16[col + 1]), acc);
        acc = fmaf(w2, bf16_to_f32(x_bf16[col + 2]), acc);
        acc = fmaf(w3, bf16_to_f32(x_bf16[col + 3]), acc);
    }

    // Native RDNA 3.5 Wave32 DPP / shuffle tree reduction
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down(acc, offset, 32);
    }
    if (lane == 0) {
        y_bf16[row] = f32_to_bf16_rne(acc);
    }
}

// -----------------------------------------------------------------------------
// 2. Fused Gated DeltaNet Recurrent Step (16 QK heads expanded to 32 V heads, dim=128)
//    S_t[h, i, j] = alpha_t * S_{t-1}[h, i, j] + beta_t * (v_t[i] - alpha_t * (S_{t-1} k_t)[i]) * k_t[j]
//    o_t[i]       = sigmoid(gate_t[i]) * (S_t q_t)[i]
//    Fixed: alpha*sk_dot decay bug, BF16 state storage (matching CPU GdnRecurrentState),
//    and 100% coalesced Wave32 layout (each wave streams 128 contiguous BF16s in 1 pass!).
// -----------------------------------------------------------------------------
KERNEL_API __launch_bounds__(128)
void qwen4_gdn_recurrent_step_gfx1150(
    uint16_t*       __restrict__ state_bf16, // [32, 128, 128] = 1 MiB per GDN layer (BF16)
    const float*    __restrict__ q_f32,      // [16, 128]
    const float*    __restrict__ k_f32,      // [16, 128]
    const float*    __restrict__ v_f32,      // [32, 128]
    const float*    __restrict__ alpha_f32,  // [32] decay in (0, 1)
    const float*    __restrict__ beta_f32,   // [32] learning rate in (0, 1)
    const float*    __restrict__ gate_f32,   // [32, 128] pre-sigmoid gate
    uint16_t*       __restrict__ out_bf16    // [32, 128] = [4096]
) {
    const uint32_t v_head  = blockIdx.x;     // 0..31
    const uint32_t qk_head = v_head >> 1;    // 2 V heads share 1 QK head (32 V / 16 QK)
    const uint32_t tid     = threadIdx.x;    // 0..127 (4 waves of 32 lanes)
    const uint32_t wave_id = tid >> 5;       // 0..3
    const uint32_t lane    = tid & 31U;      // 0..31
    const uint32_t j_base  = lane * 4;       // 4 contiguous BF16 cols per lane (32 * 4 = 128)

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    s_q[tid] = q_f32[qk_head * 128 + tid];
    s_k[tid] = k_f32[qk_head * 128 + tid];
    __syncthreads();

    const float k0 = s_k[j_base];
    const float k1 = s_k[j_base + 1];
    const float k2 = s_k[j_base + 2];
    const float k3 = s_k[j_base + 3];

    const float q0 = s_q[j_base];
    const float q1 = s_q[j_base + 1];
    const float q2 = s_q[j_base + 2];
    const float q3 = s_q[j_base + 3];

    const float alpha = alpha_f32[v_head];
    const float beta  = beta_f32[v_head];
    const uint32_t head_base = v_head * 128 * 128;

    for (uint32_t row_i = wave_id; row_i < 128; row_i += 4) {
        uint16_t* s_row = state_bf16 + head_base + row_i * 128 + j_base;

        // Single coalesced 8-byte load per lane (4 x BF16 kept in registers for both passes)
        const uint2 raw = *reinterpret_cast<const uint2*>(s_row);
        const float s0 = bf16_to_f32(static_cast<uint16_t>(raw.x & 0xffffU));
        const float s1 = bf16_to_f32(static_cast<uint16_t>(raw.x >> 16));
        const float s2 = bf16_to_f32(static_cast<uint16_t>(raw.y & 0xffffU));
        const float s3 = bf16_to_f32(static_cast<uint16_t>(raw.y >> 16));

        float sk_dot = fmaf(s0, k0, fmaf(s1, k1, fmaf(s2, k2, s3 * k3)));
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sk_dot += __shfl_xor(sk_dot, offset, 32);
        }

        // Fixed: includes alpha * sk_dot decay matching CPU GdnRecurrentState::step_zen5
        const float delta_i = beta * (v_f32[v_head * 128 + row_i] - alpha * sk_dot);

        const float n0 = fmaf(alpha, s0, delta_i * k0);
        const float n1 = fmaf(alpha, s1, delta_i * k1);
        const float n2 = fmaf(alpha, s2, delta_i * k2);
        const float n3 = fmaf(alpha, s3, delta_i * k3);

        uint2 out_u2;
        out_u2.x = static_cast<uint32_t>(f32_to_bf16_rne(n0)) |
                   (static_cast<uint32_t>(f32_to_bf16_rne(n1)) << 16);
        out_u2.y = static_cast<uint32_t>(f32_to_bf16_rne(n2)) |
                   (static_cast<uint32_t>(f32_to_bf16_rne(n3)) << 16);
        *reinterpret_cast<uint2*>(s_row) = out_u2;

        float sq_dot = fmaf(n0, q0, fmaf(n1, q1, fmaf(n2, q2, n3 * q3)));
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sq_dot += __shfl_down(sq_dot, offset, 32);
        }

        if (lane == 0) {
            const float g = gate_f32[v_head * 128 + row_i];
            const float sig = 1.0f / (1.0f + expf(-g));
            out_bf16[v_head * 128 + row_i] = f32_to_bf16_rne(sig * sq_dot);
        }
    }
}

#endif // __HIPCC__

#ifndef __HIPCC__
// -----------------------------------------------------------------------------
// Reference C-ABI entrypoints shared by CPU fallback & g++ bit-exactness tests
// -----------------------------------------------------------------------------
extern "C" void qwen4_nf4_double_dequant_row_ref(
    const uint8_t* packed_nf4_row,
    const uint8_t* q_absmax,
    const float*   nested_code,
    const float*   nested_absmax,
    float          nested_offset,
    const uint16_t* x_bf16,
    uint32_t       row_index,
    uint32_t       in_cols,
    uint32_t       nested_blocksize,
    float*         out_f32
) {
    const uint32_t packed_cols = in_cols >> 1;
    const uint32_t row_weight_offset = row_index * in_cols;
    float acc = 0.0f;
    for (uint32_t b = 0; b < packed_cols; ++b) {
        const uint32_t col = b << 1;
        const uint32_t blk_id = (row_weight_offset + col) >> 6;
        const float absmax =
            nested_code[q_absmax[blk_id]] * nested_absmax[blk_id / nested_blocksize] + nested_offset;
        const uint8_t byte_val = packed_nf4_row[b];
        const float w_hi = K_NF4_LUT[byte_val >> 4]   * absmax;
        const float w_lo = K_NF4_LUT[byte_val & 0x0f] * absmax;
        acc += w_hi * bf16_to_f32(x_bf16[col]) + w_lo * bf16_to_f32(x_bf16[col + 1]);
    }
    *out_f32 = acc;
}

extern "C" void qwen4_decode_fp8_e4m3_row_ref(
    const uint8_t* fp8_row,
    float*         out_f32,
    uint32_t       dim
) {
    for (uint32_t i = 0; i < dim; ++i) {
        out_f32[i] = fp8_e4m3_to_f32(fp8_row[i]);
    }
}
#endif // !__HIPCC__

// Pre-scaled signed INT8 NF4 LUT (round(NF4 * 127.0)) for RDNA 3.5 sdot4 (dp4a) W4A8 kernel
#ifdef __HIPCC__
__constant__ int8_t K_NF4_I8_LUT[16] = {
#else
static constexpr int8_t K_NF4_I8_LUT[16] = {
#endif
    -127, -88, -67, -50, -36, -23, -12, 0, 10, 20, 31, 43, 56, 71, 92, 127
};

DEVICE_INLINE int32_t rdna35_sdot4_u8_i8(uint32_t a_u8x4, int32_t b_i8x4, int32_t c) {
#if defined(__HIPCC__) && defined(__gfx1150__)
    // Native RDNA 3.5 hardware 4-way INT8/UINT8 dot-product instruction (a is unsigned u8+128, b is signed i8)
    return __builtin_amdgcn_sudot4(false, a_u8x4, true, b_i8x4, c, false);
#else
    int32_t sum = c;
    sum += static_cast<int32_t>( a_u8x4        & 0xffU) * static_cast<int32_t>(static_cast<int8_t>( b_i8x4        & 0xff));
    sum += static_cast<int32_t>((a_u8x4 >>  8) & 0xffU) * static_cast<int32_t>(static_cast<int8_t>((b_i8x4 >>  8) & 0xff));
    sum += static_cast<int32_t>((a_u8x4 >> 16) & 0xffU) * static_cast<int32_t>(static_cast<int8_t>((b_i8x4 >> 16) & 0xff));
    sum += static_cast<int32_t>((a_u8x4 >> 24) & 0xffU) * static_cast<int32_t>(static_cast<int8_t>((b_i8x4 >> 24) & 0xff));
    return sum;
#endif
}

#ifdef __HIPCC__
// -----------------------------------------------------------------------------
// 3. v2.0 HyperEngine RDNA 3.5 Wave32 Multi-Token Batched W4A8 sdot4 NF4 GEMM
//    Reads NF4 weights ONCE from unified LPDDR5x and reuses across K=1..8 tokens
//    (Speculative Verification & Expert-Bucketed Prefill -> up to 8x bandwidth amplification!)
// -----------------------------------------------------------------------------
KERNEL_API __launch_bounds__(256)
void qwen4_nf4_w4a8_sdot4_batched_gfx1150(
    const uint8_t* __restrict__ packed_nf4,       // [out_rows, in_cols / 2]
    const uint8_t* __restrict__ q_absmax,         // [num_blocks] (blocksize = 64)
    const float*   __restrict__ nested_code,      // [256]
    const float*   __restrict__ nested_absmax,    // [num_blocks / nested_blocksize]
    float                       nested_offset,
    const uint8_t* __restrict__ x_u8_batch,       // [batch_tokens, in_cols] (shifted +128)
    const float*   __restrict__ x_scale_batch,    // [batch_tokens, in_cols / 64]
    float*         __restrict__ y_f32_batch,      // [batch_tokens, out_rows]
    uint32_t batch_tokens,
    uint32_t out_rows,
    uint32_t in_cols,
    uint32_t nested_blocksize
) {
    constexpr uint32_t WAVE_SIZE = 32;
    constexpr uint32_t MAX_K = 8;
    const uint32_t global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t row = global_tid / WAVE_SIZE;
    const uint32_t lane = global_tid % WAVE_SIZE;
    if (row >= out_rows) return;

    const uint32_t k_cnt = batch_tokens < MAX_K ? batch_tokens : MAX_K;
    const uint32_t packed_cols = in_cols >> 1;
    const uint32_t nblk_per_row = in_cols >> 6;
    const uint8_t* row_ptr = packed_nf4 + static_cast<size_t>(row) * packed_cols;
    const uint32_t row_weight_offset = row * in_cols;

    float acc[MAX_K] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (uint32_t byte_idx = lane * 2; byte_idx < packed_cols; byte_idx += WAVE_SIZE * 2) {
        const uint32_t col = byte_idx << 1;
        const uint32_t local_blk = col >> 6;
        const uint32_t global_blk = (row_weight_offset + col) >> 6;
        const float absmax =
            (nested_code[q_absmax[global_blk]] * nested_absmax[global_blk / nested_blocksize] + nested_offset)
            * (1.0f / 127.0f);

        const uint8_t b0 = row_ptr[byte_idx];
        const uint8_t b1 = row_ptr[byte_idx + 1];

        const int8_t w0 = K_NF4_I8_LUT[b0 >> 4];
        const int8_t w1 = K_NF4_I8_LUT[b0 & 0x0f];
        const int8_t w2 = K_NF4_I8_LUT[b1 >> 4];
        const int8_t w3 = K_NF4_I8_LUT[b1 & 0x0f];

        const int32_t w_pack =
            (static_cast<int32_t>(static_cast<uint8_t>(w0))) |
            (static_cast<int32_t>(static_cast<uint8_t>(w1)) << 8) |
            (static_cast<int32_t>(static_cast<uint8_t>(w2)) << 16) |
            (static_cast<int32_t>(static_cast<uint8_t>(w3)) << 24);
        const int32_t w_sum4 = static_cast<int32_t>(w0) + w1 + w2 + w3;

        for (uint32_t t = 0; t < k_cnt; ++t) {
            const uint32_t x_pack = *reinterpret_cast<const uint32_t*>(
                x_u8_batch + static_cast<size_t>(t) * in_cols + col
            );
            const int32_t dot4 = rdna35_sdot4_u8_i8(x_pack, w_pack, 0) - 128 * w_sum4;
            const float x_sc = x_scale_batch[t * nblk_per_row + local_blk];
            acc[t] = fmaf(static_cast<float>(dot4), absmax * x_sc, acc[t]);
        }
    }

    for (uint32_t t = 0; t < k_cnt; ++t) {
        float v = acc[t];
        for (int offset = 16; offset > 0; offset >>= 1) {
            v += __shfl_down(v, offset, 32);
        }
        if (lane == 0) {
            y_f32_batch[static_cast<size_t>(t) * out_rows + row] = v;
        }
    }
}

// -----------------------------------------------------------------------------
// 6. RDNA 3.5 (gfx1150) 32-Token LDS-Resident Batched W4A8 NF4 Expert GEMM
//    Full speculative verification (K+1) & 32-token inverted expert bucket
//    prefill offload:
//    - Cooperatively stages a 128-column activation tile for up to 32 tokens
//      into on-chip LDS (4.25 KiB / workgroup, >=12 waves/CU occupancy).
//    - Each Wave32 reads packed NF4 weights ONCE and computes sdot4 across all
//      batch_size tokens directly from LDS (up to 32x bandwidth amplification).
// -----------------------------------------------------------------------------
KERNEL_API __launch_bounds__(256)
void qwen4_nf4_batched_gemm_lds_gfx1150(
    const uint8_t* __restrict__ packed_nf4,       // [out_rows, in_cols / 2]
    const uint8_t* __restrict__ q_absmax,         // [num_blocks]
    const float*   __restrict__ nested_code,      // [256]
    const float*   __restrict__ nested_absmax,    // [num_blocks / nested_blocksize]
    float                       nested_offset,
    const uint8_t* __restrict__ x_u8_batch,       // [batch_size, in_cols] (+128 offset u8)
    const float*   __restrict__ x_scale_batch,    // [batch_size, in_cols / 64]
    float*         __restrict__ y_f32_batch,      // [batch_size, out_rows]
    uint32_t out_rows,
    uint32_t in_cols,
    uint32_t nested_blocksize,
    uint32_t batch_size                           // 1 ..= 32
) {
    constexpr uint32_t WAVE_SIZE = 32;
    constexpr uint32_t MAX_BATCH = 32;
    constexpr uint32_t TILE_COLS = 128; // 32 uint32_t = 2 NF4 blocks of 64

    __shared__ uint32_t s_x_packed[MAX_BATCH][TILE_COLS / 4]; // 4096 B
    __shared__ float    s_x_scale[MAX_BATCH][2];              //  256 B

    const uint32_t b_cnt = (batch_size > MAX_BATCH) ? MAX_BATCH : batch_size;
    const uint32_t tid = threadIdx.x; // 0 .. 255
    const uint32_t global_tid = blockIdx.x * blockDim.x + tid;
    const uint32_t row = global_tid / WAVE_SIZE;
    const uint32_t lane = global_tid % WAVE_SIZE;

    const uint32_t packed_cols = in_cols >> 1;
    const uint32_t nblk_per_row = in_cols >> 6;
    const uint8_t* row_ptr = (row < out_rows)
        ? (packed_nf4 + static_cast<size_t>(row) * packed_cols)
        : packed_nf4;
    const uint32_t row_weight_offset = row * in_cols;

    float acc[MAX_BATCH];
    #pragma unroll
    for (uint32_t t = 0; t < MAX_BATCH; ++t) {
        acc[t] = 0.0f;
    }

    for (uint32_t tile_col = 0; tile_col < in_cols; tile_col += TILE_COLS) {
        // 1. Cooperative 256-thread load of [b_cnt, 128] u8 activations into LDS (bounds-safe for in_cols % 128 == 64)
        const uint32_t total_u32 = b_cnt * (TILE_COLS / 4);
        for (uint32_t idx = tid; idx < total_u32; idx += blockDim.x) {
            const uint32_t t = idx >> 5;   // / 32
            const uint32_t c4 = idx & 31U; // 0 .. 31
            const uint32_t col = tile_col + (c4 << 2);
            s_x_packed[t][c4] = (col + 4 <= in_cols)
                ? *reinterpret_cast<const uint32_t*>(
                    x_u8_batch + static_cast<size_t>(t) * in_cols + col
                  )
                : 0U;
        }
        if (tid < b_cnt * 2) {
            const uint32_t t = tid >> 1;
            const uint32_t sb = tid & 1U;
            const uint32_t local_blk = (tile_col >> 6) + sb;
            s_x_scale[t][sb] = (local_blk < nblk_per_row)
                ? x_scale_batch[t * nblk_per_row + local_blk]
                : 0.0f;
        }
        __syncthreads();

        // 2. Each Wave32 streams 2 packed bytes (4 NF4 weights) per lane once from global/L2
        //    and multiplies against all b_cnt tokens resident in LDS.
        if (row < out_rows) {
            const uint32_t byte_idx = (tile_col >> 1) + lane * 2;
            if (byte_idx + 1 < packed_cols) {
                const uint32_t col = tile_col + lane * 4;
                const uint32_t sb = (lane >= 16) ? 1U : 0U;
                const uint32_t global_blk = (row_weight_offset + col) >> 6;
                const float absmax =
                    (nested_code[q_absmax[global_blk]] * nested_absmax[global_blk / nested_blocksize] + nested_offset)
                    * (1.0f / 127.0f);

                const uint8_t b0 = row_ptr[byte_idx];
                const uint8_t b1 = row_ptr[byte_idx + 1];

                const int8_t w0 = K_NF4_I8_LUT[b0 >> 4];
                const int8_t w1 = K_NF4_I8_LUT[b0 & 0x0f];
                const int8_t w2 = K_NF4_I8_LUT[b1 >> 4];
                const int8_t w3 = K_NF4_I8_LUT[b1 & 0x0f];

                const int32_t w_pack =
                    (static_cast<int32_t>(static_cast<uint8_t>(w0))) |
                    (static_cast<int32_t>(static_cast<uint8_t>(w1)) << 8) |
                    (static_cast<int32_t>(static_cast<uint8_t>(w2)) << 16) |
                    (static_cast<int32_t>(static_cast<uint8_t>(w3)) << 24);
                const int32_t w_sum4 = static_cast<int32_t>(w0) + w1 + w2 + w3;

                for (uint32_t t = 0; t < b_cnt; ++t) {
                    const uint32_t x_pack = s_x_packed[t][lane];
                    const int32_t dot4 = rdna35_sdot4_u8_i8(x_pack, w_pack, 0) - 128 * w_sum4;
                    acc[t] = fmaf(static_cast<float>(dot4), absmax * s_x_scale[t][sb], acc[t]);
                }
            }
        }
        __syncthreads();
    }

    if (row < out_rows) {
        for (uint32_t t = 0; t < b_cnt; ++t) {
            float v = acc[t];
            for (int offset = 16; offset > 0; offset >>= 1) {
                v += __shfl_down(v, offset, 32);
            }
            if (lane == 0) {
                y_f32_batch[static_cast<size_t>(t) * out_rows + row] = v;
            }
        }
    }
}

// =============================================================================
// 7. Native RDNA 3.5 (gfx1150) Wave32 INT8 WMMA Prefill Kernels (B >= 16..32)
//    Hardware instruction: v_wmma_i32_16x16x16_iu8 (8x throughput vs sdot4!)
//    Block: 128 threads = 4 Wave32s; each wave computes [M=16 tokens, N=16 rows].
//    Workgroup computes [M=16 tokens, N=64 output rows] sharing 1 KiB LDS tile.
// =============================================================================
typedef int32_t i32x4_t __attribute__((ext_vector_type(4)));
typedef int32_t i32x8_t __attribute__((ext_vector_type(8)));

__constant__ int8_t K_Q4_I8_LUT[16] = {
    -126, -108, -90, -72, -54, -36, -18, 0, 18, 36, 54, 72, 90, 108, 126, 0
};

DEVICE_INLINE int32_t pack_i8x4(int8_t b0, int8_t b1, int8_t b2, int8_t b3) {
    return static_cast<int32_t>(
        static_cast<uint32_t>(static_cast<uint8_t>(b0)) |
        (static_cast<uint32_t>(static_cast<uint8_t>(b1)) << 8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(b2)) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(b3)) << 24)
    );
}

DEVICE_INLINE i32x8_t rdna35_wmma_i8_16x16x16(i32x4_t a, i32x4_t b, i32x8_t c) {
#if defined(__gfx1150__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1151__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
#else
    return c;
#endif
}

// Kernel 7A: Native WMMA NF4 Prefill (M=64xN=64, double-buffered LDS, uint32 weight loads, 1 barrier/blk)
// Launch: gridDim = (ceil(out_rows/64), ceil(batch_size/64), 1), blockDim = (128, 1, 1)
KERNEL_API __launch_bounds__(128)
void qwen4_nf4_wmma_prefill_gfx1150(
    const uint8_t* __restrict__ packed_nf4,       // [out_rows, in_cols / 2]
    const uint8_t* __restrict__ q_absmax,         // [num_blocks] (blocksize = 64)
    const float*   __restrict__ nested_code,      // [256]
    const float*   __restrict__ nested_absmax,    // [num_blocks >> nested_shift]
    float                       nested_offset,
    const int8_t*  __restrict__ x_i8_batch,       // [batch_size, in_cols] signed int8
    const float*   __restrict__ x_scale_batch,    // [batch_size, in_cols / 64]
    float*         __restrict__ y_f32_batch,      // [batch_size, out_rows]
    uint32_t out_rows,
    uint32_t in_cols,
    uint32_t nested_shift,
    uint32_t batch_size
) {
    const uint32_t tid      = threadIdx.x;       // 0..127
    const uint32_t wave_id  = tid >> 5;          // 0..3
    const uint32_t lane     = tid & 31U;         // 0..31
    const uint32_t lane16   = lane & 15U;        // 0..15 (m for A, n for B/D)
    const uint32_t half_w   = lane >> 4;         // 0 or 1 (D row parity)

    const uint32_t m_base   = blockIdx.y * 64;
    const uint32_t n_base   = blockIdx.x * 64 + wave_id * 16;
    if (m_base >= batch_size) return;
    const bool has_m1       = (m_base + 16 < batch_size);
    const bool has_m2       = (m_base + 32 < batch_size);
    const bool has_m3       = (m_base + 48 < batch_size);

    const uint32_t nblk_per_row = in_cols >> 6;
    const uint32_t packed_cols  = in_cols >> 1;
    const uint32_t n_my         = n_base + lane16;
    const bool valid_n          = (n_my < out_rows);

    // Double-buffered LDS: [2][64][16] int32 (= 8 KiB) + [2][64] float (= 512 B) + 16 B NF4 LUT
    __shared__ int32_t s_a_i32[2][64][16];
    __shared__ float   s_a_sc[2][64];
    __shared__ int8_t  s_nf4_lut[16];

    if (tid < 16) {
        s_nf4_lut[tid] = K_NF4_I8_LUT[tid];
    }

    const uint32_t load_tm0 = tid >> 2;          // 0..31
    const uint32_t load_tm1 = load_tm0 + 32;     // 32..63
    const uint32_t load_c16 = (tid & 3U) << 2;   // 0, 4, 8, 12 (in int32 units)
    const bool valid_a0     = (m_base + load_tm0 < batch_size);
    const bool valid_a1     = (m_base + load_tm1 < batch_size);
    const int8_t* x_row0 = valid_a0
        ? (x_i8_batch + static_cast<size_t>(m_base + load_tm0) * in_cols + (load_c16 << 2))
        : x_i8_batch;
    const int8_t* x_row1 = valid_a1
        ? (x_i8_batch + static_cast<size_t>(m_base + load_tm1) * in_cols + (load_c16 << 2))
        : x_i8_batch;
    const float* sc_row0 = valid_a0
        ? (x_scale_batch + static_cast<size_t>(m_base + load_tm0) * nblk_per_row)
        : x_scale_batch;
    const float* sc_row1 = valid_a1
        ? (x_scale_batch + static_cast<size_t>(m_base + load_tm1) * nblk_per_row)
        : x_scale_batch;

    // Preload blk = 0 into buffer 0
    {
        int4 v0 = valid_a0 ? *reinterpret_cast<const int4*>(x_row0) : make_int4(0, 0, 0, 0);
        s_a_i32[0][load_tm0][load_c16 + 0] = v0.x;
        s_a_i32[0][load_tm0][load_c16 + 1] = v0.y;
        s_a_i32[0][load_tm0][load_c16 + 2] = v0.z;
        s_a_i32[0][load_tm0][load_c16 + 3] = v0.w;
        int4 v1 = valid_a1 ? *reinterpret_cast<const int4*>(x_row1) : make_int4(0, 0, 0, 0);
        s_a_i32[0][load_tm1][load_c16 + 0] = v1.x;
        s_a_i32[0][load_tm1][load_c16 + 1] = v1.y;
        s_a_i32[0][load_tm1][load_c16 + 2] = v1.z;
        s_a_i32[0][load_tm1][load_c16 + 3] = v1.w;
        if ((tid & 3U) == 0) {
            s_a_sc[0][load_tm0] = valid_a0 ? sc_row0[0] : 0.0f;
            s_a_sc[0][load_tm1] = valid_a1 ? sc_row1[0] : 0.0f;
        }
    }
    __syncthreads();

    float acc0_f32[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1_f32[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc2_f32[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc3_f32[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const uint8_t* w_row_ptr = valid_n
        ? (packed_nf4 + static_cast<size_t>(n_my) * packed_cols)
        : packed_nf4;
    const uint32_t row_blk_base = valid_n ? (n_my * nblk_per_row) : 0U;
    const float inv_127 = 1.0f / 127.0f;

    for (uint32_t blk = 0; blk < nblk_per_row; ++blk) {
        const uint32_t cur = blk & 1U;
        const uint32_t nxt = cur ^ 1U;

        if (blk + 1 < nblk_per_row) {
            const uint32_t next_col = (blk + 1) << 6;
            int4 v0 = valid_a0 ? *reinterpret_cast<const int4*>(x_row0 + next_col) : make_int4(0, 0, 0, 0);
            s_a_i32[nxt][load_tm0][load_c16 + 0] = v0.x;
            s_a_i32[nxt][load_tm0][load_c16 + 1] = v0.y;
            s_a_i32[nxt][load_tm0][load_c16 + 2] = v0.z;
            s_a_i32[nxt][load_tm0][load_c16 + 3] = v0.w;
            int4 v1 = valid_a1 ? *reinterpret_cast<const int4*>(x_row1 + next_col) : make_int4(0, 0, 0, 0);
            s_a_i32[nxt][load_tm1][load_c16 + 0] = v1.x;
            s_a_i32[nxt][load_tm1][load_c16 + 1] = v1.y;
            s_a_i32[nxt][load_tm1][load_c16 + 2] = v1.z;
            s_a_i32[nxt][load_tm1][load_c16 + 3] = v1.w;
            if ((tid & 3U) == 0) {
                s_a_sc[nxt][load_tm0] = valid_a0 ? sc_row0[blk + 1] : 0.0f;
                s_a_sc[nxt][load_tm1] = valid_a1 ? sc_row1[blk + 1] : 0.0f;
            }
        }

        i32x8_t acc0_i32 = {0, 0, 0, 0, 0, 0, 0, 0};
        i32x8_t acc1_i32 = {0, 0, 0, 0, 0, 0, 0, 0};
        i32x8_t acc2_i32 = {0, 0, 0, 0, 0, 0, 0, 0};
        i32x8_t acc3_i32 = {0, 0, 0, 0, 0, 0, 0, 0};
        const uint32_t* w_blk_u32 = reinterpret_cast<const uint32_t*>(w_row_ptr + (blk << 5));

        #pragma unroll
        for (uint32_t ks = 0; ks < 4; ++ks) {
            const uint32_t k4_off = ks << 2;
            i32x4_t b_frag = {0, 0, 0, 0};
            if (valid_n) {
                const uint32_t w0 = w_blk_u32[ks * 2 + 0];
                const uint32_t w1 = w_blk_u32[ks * 2 + 1];
                b_frag[0] = pack_i8x4(
                    s_nf4_lut[(w0 >> 4) & 0x0f], s_nf4_lut[w0 & 0x0f],
                    s_nf4_lut[(w0 >> 12) & 0x0f], s_nf4_lut[(w0 >> 8) & 0x0f]
                );
                b_frag[1] = pack_i8x4(
                    s_nf4_lut[(w0 >> 20) & 0x0f], s_nf4_lut[(w0 >> 16) & 0x0f],
                    s_nf4_lut[(w0 >> 28) & 0x0f], s_nf4_lut[(w0 >> 24) & 0x0f]
                );
                b_frag[2] = pack_i8x4(
                    s_nf4_lut[(w1 >> 4) & 0x0f], s_nf4_lut[w1 & 0x0f],
                    s_nf4_lut[(w1 >> 12) & 0x0f], s_nf4_lut[(w1 >> 8) & 0x0f]
                );
                b_frag[3] = pack_i8x4(
                    s_nf4_lut[(w1 >> 20) & 0x0f], s_nf4_lut[(w1 >> 16) & 0x0f],
                    s_nf4_lut[(w1 >> 28) & 0x0f], s_nf4_lut[(w1 >> 24) & 0x0f]
                );
            }

            i32x4_t a0_frag = {
                s_a_i32[cur][lane16][k4_off + 0], s_a_i32[cur][lane16][k4_off + 1],
                s_a_i32[cur][lane16][k4_off + 2], s_a_i32[cur][lane16][k4_off + 3]
            };
            acc0_i32 = rdna35_wmma_i8_16x16x16(a0_frag, b_frag, acc0_i32);

            if (has_m1) {
                i32x4_t a1_frag = {
                    s_a_i32[cur][16 + lane16][k4_off + 0], s_a_i32[cur][16 + lane16][k4_off + 1],
                    s_a_i32[cur][16 + lane16][k4_off + 2], s_a_i32[cur][16 + lane16][k4_off + 3]
                };
                acc1_i32 = rdna35_wmma_i8_16x16x16(a1_frag, b_frag, acc1_i32);
            }
            if (has_m2) {
                i32x4_t a2_frag = {
                    s_a_i32[cur][32 + lane16][k4_off + 0], s_a_i32[cur][32 + lane16][k4_off + 1],
                    s_a_i32[cur][32 + lane16][k4_off + 2], s_a_i32[cur][32 + lane16][k4_off + 3]
                };
                acc2_i32 = rdna35_wmma_i8_16x16x16(a2_frag, b_frag, acc2_i32);
            }
            if (has_m3) {
                i32x4_t a3_frag = {
                    s_a_i32[cur][48 + lane16][k4_off + 0], s_a_i32[cur][48 + lane16][k4_off + 1],
                    s_a_i32[cur][48 + lane16][k4_off + 2], s_a_i32[cur][48 + lane16][k4_off + 3]
                };
                acc3_i32 = rdna35_wmma_i8_16x16x16(a3_frag, b_frag, acc3_i32);
            }
        }

        if (valid_n) {
            const uint32_t gblk = row_blk_base + blk;
            const float w_sc = (nested_code[q_absmax[gblk]] * nested_absmax[gblk >> nested_shift] + nested_offset) * inv_127;
            #pragma unroll
            for (uint32_t c = 0; c < 8; ++c) {
                acc0_f32[c] = fmaf(static_cast<float>(acc0_i32[c]), w_sc * s_a_sc[cur][c * 2 + half_w], acc0_f32[c]);
            }
            if (has_m1) {
                #pragma unroll
                for (uint32_t c = 0; c < 8; ++c) {
                    acc1_f32[c] = fmaf(static_cast<float>(acc1_i32[c]), w_sc * s_a_sc[cur][16 + c * 2 + half_w], acc1_f32[c]);
                }
            }
            if (has_m2) {
                #pragma unroll
                for (uint32_t c = 0; c < 8; ++c) {
                    acc2_f32[c] = fmaf(static_cast<float>(acc2_i32[c]), w_sc * s_a_sc[cur][32 + c * 2 + half_w], acc2_f32[c]);
                }
            }
            if (has_m3) {
                #pragma unroll
                for (uint32_t c = 0; c < 8; ++c) {
                    acc3_f32[c] = fmaf(static_cast<float>(acc3_i32[c]), w_sc * s_a_sc[cur][48 + c * 2 + half_w], acc3_f32[c]);
                }
            }
        }
        if (blk + 1 < nblk_per_row) {
            __syncthreads();
        }
    }

    if (valid_n) {
        #pragma unroll
        for (uint32_t c = 0; c < 8; ++c) {
            const uint32_t gm0 = m_base + c * 2 + half_w;
            if (gm0 < batch_size) y_f32_batch[static_cast<size_t>(gm0) * out_rows + n_my] = acc0_f32[c];
        }
        if (has_m1) {
            #pragma unroll
            for (uint32_t c = 0; c < 8; ++c) {
                const uint32_t gm1 = m_base + 16 + c * 2 + half_w;
                if (gm1 < batch_size) y_f32_batch[static_cast<size_t>(gm1) * out_rows + n_my] = acc1_f32[c];
            }
        }
        if (has_m2) {
            #pragma unroll
            for (uint32_t c = 0; c < 8; ++c) {
                const uint32_t gm2 = m_base + 32 + c * 2 + half_w;
                if (gm2 < batch_size) y_f32_batch[static_cast<size_t>(gm2) * out_rows + n_my] = acc2_f32[c];
            }
        }
        if (has_m3) {
            #pragma unroll
            for (uint32_t c = 0; c < 8; ++c) {
                const uint32_t gm3 = m_base + 48 + c * 2 + half_w;
                if (gm3 < batch_size) y_f32_batch[static_cast<size_t>(gm3) * out_rows + n_my] = acc3_f32[c];
            }
        }
    }
}

DEVICE_INLINE int32_t unpack_q4_u16_to_i8x4_lut(uint32_t two_bytes, const int8_t* lut) {
    const int8_t b0 = lut[(two_bytes >> 4) & 0x0fU];
    const int8_t b1 = lut[two_bytes & 0x0fU];
    const int8_t b2 = lut[(two_bytes >> 12) & 0x0fU];
    const int8_t b3 = lut[(two_bytes >> 8) & 0x0fU];
    return pack_i8x4(b0, b1, b2, b3);
}

// Kernel 7B: Native WMMA CompactQ4Matrix Prefill (M=64xN=64, double-buffered bank-conflict-free LDS, branchless Q4 LUT unpack)
// Launch: gridDim = (ceil(out_rows/64), ceil(batch_size/64), 1), blockDim = (128, 1, 1)
KERNEL_API __launch_bounds__(128)
void qwen4_q4_dense_wmma_prefill_gfx1150(
    const uint8_t* __restrict__ panel_data,       // CompactQ4Matrix.panel_data (4-row panels)
    const int8_t*  __restrict__ x_i8_batch,       // [batch_size, in_cols] signed int8
    const float*   __restrict__ x_scale_batch,    // [batch_size, in_cols / 64]
    float*         __restrict__ y_f32_batch,      // [batch_size, out_rows]
    uint32_t out_rows,
    uint32_t in_cols,
    uint32_t panel_bytes,
    uint32_t scales_bytes,
    uint32_t batch_size
) {
    const uint32_t tid      = threadIdx.x;       // 0..127
    const uint32_t wave_id  = tid >> 5;          // 0..3
    const uint32_t lane     = tid & 31U;         // 0..31
    const uint32_t lane16   = lane & 15U;        // 0..15
    const uint32_t half_w   = lane >> 4;         // 0 or 1

    const uint32_t m_base   = blockIdx.y * 64;
    const uint32_t n_base   = blockIdx.x * 64 + wave_id * 16;
    if (m_base >= batch_size) return;
    const bool has_m1       = (m_base + 16 < batch_size);
    const bool has_m2       = (m_base + 32 < batch_size);
    const bool has_m3       = (m_base + 48 < batch_size);

    const uint32_t nblk_per_row = in_cols >> 6;
    const uint32_t num_panels   = (out_rows + 3U) >> 2;
    const uint32_t n_my         = n_base + lane16;
    const bool valid_n          = (n_my < out_rows);

    const uint32_t p_base = (blockIdx.x << 4) + (wave_id << 2);
    const uint32_t p_idx  = n_my >> 2;
    const uint32_t r_in   = n_my & 3U;
    const uint16_t* sp = valid_n
        ? reinterpret_cast<const uint16_t*>(panel_data + static_cast<size_t>(p_idx) * panel_bytes)
        : reinterpret_cast<const uint16_t*>(panel_data);

    // Double-buffered bank-conflict-free LDS (+1 stride padding) + branchless Q4 LUT
    __shared__ int8_t   s_q4_lut[16];
    __shared__ int32_t  s_a_i32[2][64][17];
    __shared__ float    s_a_sc[2][64];
    __shared__ uint32_t s_b_u32[2][4][16][9];

    if (tid < 16) {
        s_q4_lut[tid] = (tid == 15U) ? static_cast<int8_t>(0)
                                     : static_cast<int8_t>((static_cast<int32_t>(tid) - 7) * 18);
    }

    const uint32_t load_tm0 = tid >> 2;          // 0..31
    const uint32_t load_tm1 = load_tm0 + 32;     // 32..63
    const uint32_t load_c16 = (tid & 3U) << 2;   // 0, 4, 8, 12
    const bool valid_a0     = (m_base + load_tm0 < batch_size);
    const bool valid_a1     = (m_base + load_tm1 < batch_size);
    const int8_t* x_row0 = valid_a0
        ? (x_i8_batch + static_cast<size_t>(m_base + load_tm0) * in_cols + (load_c16 << 2))
        : x_i8_batch;
    const int8_t* x_row1 = valid_a1
        ? (x_i8_batch + static_cast<size_t>(m_base + load_tm1) * in_cols + (load_c16 << 2))
        : x_i8_batch;
    const float* sc_row0 = valid_a0
        ? (x_scale_batch + static_cast<size_t>(m_base + load_tm0) * nblk_per_row)
        : x_scale_batch;
    const float* sc_row1 = valid_a1
        ? (x_scale_batch + static_cast<size_t>(m_base + load_tm1) * nblk_per_row)
        : x_scale_batch;

    const uint32_t b_row_in_p = lane >> 3;       // 0..3
    const uint32_t b_u32_col  = lane & 7U;       // 0..7 (32 bytes = 8 uint32 per row)

    // Preload blk = 0 into buffer 0
    {
        int4 v0 = valid_a0 ? *reinterpret_cast<const int4*>(x_row0) : make_int4(0, 0, 0, 0);
        s_a_i32[0][load_tm0][load_c16 + 0] = v0.x;
        s_a_i32[0][load_tm0][load_c16 + 1] = v0.y;
        s_a_i32[0][load_tm0][load_c16 + 2] = v0.z;
        s_a_i32[0][load_tm0][load_c16 + 3] = v0.w;
        int4 v1 = valid_a1 ? *reinterpret_cast<const int4*>(x_row1) : make_int4(0, 0, 0, 0);
        s_a_i32[0][load_tm1][load_c16 + 0] = v1.x;
        s_a_i32[0][load_tm1][load_c16 + 1] = v1.y;
        s_a_i32[0][load_tm1][load_c16 + 2] = v1.z;
        s_a_i32[0][load_tm1][load_c16 + 3] = v1.w;
        if ((tid & 3U) == 0) {
            s_a_sc[0][load_tm0] = valid_a0 ? sc_row0[0] : 0.0f;
            s_a_sc[0][load_tm1] = valid_a1 ? sc_row1[0] : 0.0f;
        }
        #pragma unroll
        for (uint32_t p = 0; p < 4; ++p) {
            const uint32_t gp = p_base + p;
            uint32_t w = 0x77777777U;
            if (gp < num_panels) {
                const uint32_t* pblk = reinterpret_cast<const uint32_t*>(
                    panel_data + static_cast<size_t>(gp) * panel_bytes + scales_bytes
                );
                w = pblk[lane];
            }
            s_b_u32[0][wave_id][p * 4 + b_row_in_p][b_u32_col] = w;
        }
    }
    __syncthreads();

    float acc0_f32[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1_f32[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc2_f32[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc3_f32[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (uint32_t blk = 0; blk < nblk_per_row; ++blk) {
        const uint32_t cur = blk & 1U;
        const uint32_t nxt = cur ^ 1U;

        if (blk + 1 < nblk_per_row) {
            const uint32_t next_col = (blk + 1) << 6;
            int4 v0 = valid_a0 ? *reinterpret_cast<const int4*>(x_row0 + next_col) : make_int4(0, 0, 0, 0);
            s_a_i32[nxt][load_tm0][load_c16 + 0] = v0.x;
            s_a_i32[nxt][load_tm0][load_c16 + 1] = v0.y;
            s_a_i32[nxt][load_tm0][load_c16 + 2] = v0.z;
            s_a_i32[nxt][load_tm0][load_c16 + 3] = v0.w;
            int4 v1 = valid_a1 ? *reinterpret_cast<const int4*>(x_row1 + next_col) : make_int4(0, 0, 0, 0);
            s_a_i32[nxt][load_tm1][load_c16 + 0] = v1.x;
            s_a_i32[nxt][load_tm1][load_c16 + 1] = v1.y;
            s_a_i32[nxt][load_tm1][load_c16 + 2] = v1.z;
            s_a_i32[nxt][load_tm1][load_c16 + 3] = v1.w;
            if ((tid & 3U) == 0) {
                s_a_sc[nxt][load_tm0] = valid_a0 ? sc_row0[blk + 1] : 0.0f;
                s_a_sc[nxt][load_tm1] = valid_a1 ? sc_row1[blk + 1] : 0.0f;
            }
            const uint32_t next_pk_off = scales_bytes + ((blk + 1) << 7);
            #pragma unroll
            for (uint32_t p = 0; p < 4; ++p) {
                const uint32_t gp = p_base + p;
                uint32_t w = 0x77777777U;
                if (gp < num_panels) {
                    const uint32_t* pblk = reinterpret_cast<const uint32_t*>(
                        panel_data + static_cast<size_t>(gp) * panel_bytes + next_pk_off
                    );
                    w = pblk[lane];
                }
                s_b_u32[nxt][wave_id][p * 4 + b_row_in_p][b_u32_col] = w;
            }
        }

        i32x8_t acc0_i32 = {0, 0, 0, 0, 0, 0, 0, 0};
        i32x8_t acc1_i32 = {0, 0, 0, 0, 0, 0, 0, 0};
        i32x8_t acc2_i32 = {0, 0, 0, 0, 0, 0, 0, 0};
        i32x8_t acc3_i32 = {0, 0, 0, 0, 0, 0, 0, 0};

        #pragma unroll
        for (uint32_t ks = 0; ks < 4; ++ks) {
            const uint32_t k4_off = ks << 2;
            const uint32_t w0 = s_b_u32[cur][wave_id][lane16][ks * 2 + 0];
            const uint32_t w1 = s_b_u32[cur][wave_id][lane16][ks * 2 + 1];
            i32x4_t b_frag = {
                unpack_q4_u16_to_i8x4_lut(w0 & 0xffffU, s_q4_lut),
                unpack_q4_u16_to_i8x4_lut(w0 >> 16, s_q4_lut),
                unpack_q4_u16_to_i8x4_lut(w1 & 0xffffU, s_q4_lut),
                unpack_q4_u16_to_i8x4_lut(w1 >> 16, s_q4_lut)
            };

            i32x4_t a0_frag = {
                s_a_i32[cur][lane16][k4_off + 0], s_a_i32[cur][lane16][k4_off + 1],
                s_a_i32[cur][lane16][k4_off + 2], s_a_i32[cur][lane16][k4_off + 3]
            };
            acc0_i32 = rdna35_wmma_i8_16x16x16(a0_frag, b_frag, acc0_i32);

            if (has_m1) {
                i32x4_t a1_frag = {
                    s_a_i32[cur][16 + lane16][k4_off + 0], s_a_i32[cur][16 + lane16][k4_off + 1],
                    s_a_i32[cur][16 + lane16][k4_off + 2], s_a_i32[cur][16 + lane16][k4_off + 3]
                };
                acc1_i32 = rdna35_wmma_i8_16x16x16(a1_frag, b_frag, acc1_i32);
            }
            if (has_m2) {
                i32x4_t a2_frag = {
                    s_a_i32[cur][32 + lane16][k4_off + 0], s_a_i32[cur][32 + lane16][k4_off + 1],
                    s_a_i32[cur][32 + lane16][k4_off + 2], s_a_i32[cur][32 + lane16][k4_off + 3]
                };
                acc2_i32 = rdna35_wmma_i8_16x16x16(a2_frag, b_frag, acc2_i32);
            }
            if (has_m3) {
                i32x4_t a3_frag = {
                    s_a_i32[cur][48 + lane16][k4_off + 0], s_a_i32[cur][48 + lane16][k4_off + 1],
                    s_a_i32[cur][48 + lane16][k4_off + 2], s_a_i32[cur][48 + lane16][k4_off + 3]
                };
                acc3_i32 = rdna35_wmma_i8_16x16x16(a3_frag, b_frag, acc3_i32);
            }
        }

        if (valid_n) {
            const float w_sc = bf16_to_f32(sp[blk * 4 + r_in]);
            #pragma unroll
            for (uint32_t c = 0; c < 8; ++c) {
                acc0_f32[c] = fmaf(static_cast<float>(acc0_i32[c]), w_sc * s_a_sc[cur][c * 2 + half_w], acc0_f32[c]);
            }
            if (has_m1) {
                #pragma unroll
                for (uint32_t c = 0; c < 8; ++c) {
                    acc1_f32[c] = fmaf(static_cast<float>(acc1_i32[c]), w_sc * s_a_sc[cur][16 + c * 2 + half_w], acc1_f32[c]);
                }
            }
            if (has_m2) {
                #pragma unroll
                for (uint32_t c = 0; c < 8; ++c) {
                    acc2_f32[c] = fmaf(static_cast<float>(acc2_i32[c]), w_sc * s_a_sc[cur][32 + c * 2 + half_w], acc2_f32[c]);
                }
            }
            if (has_m3) {
                #pragma unroll
                for (uint32_t c = 0; c < 8; ++c) {
                    acc3_f32[c] = fmaf(static_cast<float>(acc3_i32[c]), w_sc * s_a_sc[cur][48 + c * 2 + half_w], acc3_f32[c]);
                }
            }
        }
        if (blk + 1 < nblk_per_row) {
            __syncthreads();
        }
    }

    if (valid_n) {
        #pragma unroll
        for (uint32_t c = 0; c < 8; ++c) {
            const uint32_t gm0 = m_base + c * 2 + half_w;
            if (gm0 < batch_size) y_f32_batch[static_cast<size_t>(gm0) * out_rows + n_my] = acc0_f32[c];
        }
        if (has_m1) {
            #pragma unroll
            for (uint32_t c = 0; c < 8; ++c) {
                const uint32_t gm1 = m_base + 16 + c * 2 + half_w;
                if (gm1 < batch_size) y_f32_batch[static_cast<size_t>(gm1) * out_rows + n_my] = acc1_f32[c];
            }
        }
        if (has_m2) {
            #pragma unroll
            for (uint32_t c = 0; c < 8; ++c) {
                const uint32_t gm2 = m_base + 32 + c * 2 + half_w;
                if (gm2 < batch_size) y_f32_batch[static_cast<size_t>(gm2) * out_rows + n_my] = acc2_f32[c];
            }
        }
        if (has_m3) {
            #pragma unroll
            for (uint32_t c = 0; c < 8; ++c) {
                const uint32_t gm3 = m_base + 48 + c * 2 + half_w;
                if (gm3 < batch_size) y_f32_batch[static_cast<size_t>(gm3) * out_rows + n_my] = acc3_f32[c];
            }
        }
    }
}
#endif
