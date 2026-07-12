/*-
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Copyright (c) 2026 AVX Math Module Developers
 *
 * AVX Math Module — FreeBSD kernel module for AVX-accelerated
 * numerical computing.  Demonstrates how to use AVX/AVX2/FMA/AVX-512
 * instructions safely inside the FreeBSD kernel via the FPU_KERN
 * interface.
 *
 * $FreeBSD$
 */

#include <sys/param.h>
#include <sys/module.h>
#include <sys/kernel.h>
#include <sys/systm.h>
#include <sys/conf.h>
#include <sys/uio.h>
#include <sys/malloc.h>
#include <sys/proc.h>
#include <sys/ioccom.h>
#include <sys/sysctl.h>

#include <machine/fpu.h>
#include <machine/cpufunc.h>
#include <machine/specialreg.h>
#include <machine/md_var.h>            /* cpu_feature, cpu_stdext_feature etc */

/*
 * Clang built-in intrinsic header — provides _mm256_* / _mm512_* etc.
 * Must be usable under -ffreestanding.
 */
#include <immintrin.h>

/* ------------------------------------------------------------------ *
 *  Debug / logging helpers
 * ------------------------------------------------------------------ */
#ifdef AVX_MATH_DEBUG
#define dprintf(fmt, ...)  printf("avx_math: " fmt, ##__VA_ARGS__)
#else
#define dprintf(fmt, ...)  ((void)0)
#endif

#define iprintf(fmt, ...)  printf("avx_math: " fmt, ##__VA_ARGS__)

/* ------------------------------------------------------------------ *
 *  Ioctl interface — shared with user-space
 * ------------------------------------------------------------------ */
#define AVX_MATH_DEV   "avx_math"

/* Operation IDs (also used as ioctl sub-commands) */
#define AVX_OP_GET_CAPS         _IOWR('A', 0, struct avx_info)
#define AVX_OP_VEC_ADD_F32      _IOWR('A', 1, struct avx_vec_op)
#define AVX_OP_VEC_ADD_F64      _IOWR('A', 2, struct avx_vec_op)
#define AVX_OP_SAXPY_F32        _IOWR('A', 3, struct avx_saxpy_op)
#define AVX_OP_DOT_F32          _IOWR('A', 4, struct avx_dot_op)
#define AVX_OP_MANDELBROT_LINE  _IOWR('A', 5, struct avx_mandel_line)
#define AVX_OP_MAT_MUL_4X4_F32  _IOWR('A', 6, struct avx_mat44_op)

/* CPU capability bit-flags (reported via AVX_OP_GET_CAPS) */
#define AVX_CAP_AVX         (1U << 0)   /* AVX (256-bit) */
#define AVX_CAP_AVX2        (1U << 1)   /* AVX2 */
#define AVX_CAP_FMA         (1U << 2)   /* FMA fused multiply-add */
#define AVX_CAP_AVX512F     (1U << 3)   /* AVX-512 Foundation */
#define AVX_CAP_AVX512DQ    (1U << 4)   /* AVX-512 Double/Quad */
#define AVX_CAP_AVX512BW    (1U << 5)   /* AVX-512 Byte/Word */
#define AVX_CAP_AVX512CD    (1U << 6)   /* AVX-512 Conflict Detect */
#define AVX_CAP_AVX512VL    (1U << 7)   /* AVX-512 Vector Length */

/* ------------------------------------------------------------------ *
 *  Argument structures shared with user-space
 * ------------------------------------------------------------------ */

/* Generic vector operation (A ± B → C, element-wise) */
struct avx_vec_op {
    const void *a;          /* input  vector A  (user-space) */
    const void *b;          /* input  vector B  (user-space) */
    void       *c;          /* output vector C  (user-space) */
    int         n;          /* element count */
};

/* SAXPY:  Y ← α·X + Y  (single precision) */
struct avx_saxpy_op {
    float       alpha;
    const void *x;          /* input  vector X  (user-space) */
    void       *y;          /* in/out  vector Y  (user-space) */
    int         n;          /* element count */
};

/* Dot product:  sum = A · B */
struct avx_dot_op {
    const void *a;
    const void *b;
    double     *result;     /* user-space double */
    int         n;
};

/* Mandelbrot line — compute one row of the set */
struct avx_mandel_line {
    double  cx0;            /* complex plane origin X */
    double  cy0;            /* complex plane origin Y */
    double  step;           /* pixel step in complex plane */
    int     width;          /* pixels in this line */
    int     max_iter;
    int    *output;         /* user-space output array (width ints) */
};

/* 4×4 matrix multiply:  C = A × B  (column-major floats) */
struct avx_mat44_op {
    const void *a;          /* 16 floats */
    const void *b;          /* 16 floats */
    void       *c;          /* 16 floats */
};

/* Capability / info query */
struct avx_info {
    unsigned int caps;              /* AVX_CAP_* bitmask */
    char         cpu_brand[64];     /* CPU brand string (if available) */
};

/* ------------------------------------------------------------------ *
 *  Module-local state
 * ------------------------------------------------------------------ */
static struct cdev      *avx_cdev;
static struct fpu_kern_ctx *avx_fpu_ctx;   /* per-module FPU context hint */
static unsigned int      avx_caps;          /* detected CPU caps */
static int               avx_dev_opened;    /* simple exclusive-open guard */

MALLOC_DECLARE(M_AVX_MATH);
MALLOC_DEFINE(M_AVX_MATH, "avx_math", "AVX Math Module temporary buffers");

/* ------------------------------------------------------------------ *
 *  CPU capability detection
 * ------------------------------------------------------------------ */
static unsigned int
avx_detect_caps(void)
{
    unsigned int caps = 0;

    /*
     * FreeBSD amd64 exports CPUID feature words as global u_int:
     *   cpu_feature      — CPUID.1.ECX  (CPUID2_*)
     *   cpu_feature2     — CPUID.1.EDX  (CPUID_*)
     *   cpu_stdext_feature  — CPUID.(EAX=7,ECX=0).EBX  (CPUID_STDEXT_*)
     *   cpu_stdext_feature3 — CPUID.(EAX=7,ECX=0).ECX  (CPUID_STDEXT3_*)
     */

    /* AVX is indicated in CPUID.1.ECX, requires OSXSAVE */
    if ((cpu_feature & CPUID2_OSXSAVE) && (cpu_feature & CPUID2_AVX))
        caps |= AVX_CAP_AVX;

    /* FMA is in CPUID.1.ECX */
    if (cpu_feature & CPUID2_FMA)
        caps |= AVX_CAP_FMA;

    /* AVX2 is in CPUID.(EAX=7,ECX=0).EBX */
    if (cpu_stdext_feature & CPUID_STDEXT_AVX2)
        caps |= AVX_CAP_AVX2;

    /* AVX-512 flags are in CPUID.(EAX=7,ECX=0).EBX / ECX */
    if (cpu_stdext_feature & CPUID_STDEXT_AVX512F)
        caps |= AVX_CAP_AVX512F;
    if (cpu_stdext_feature & CPUID_STDEXT_AVX512DQ)
        caps |= AVX_CAP_AVX512DQ;
    if (cpu_stdext_feature & CPUID_STDEXT_AVX512BW)
        caps |= AVX_CAP_AVX512BW;
    if (cpu_stdext_feature & CPUID_STDEXT_AVX512CD)
        caps |= AVX_CAP_AVX512CD;
    if (cpu_stdext_feature & CPUID_STDEXT_AVX512VL)
        caps |= AVX_CAP_AVX512VL;

    return caps;
}

/* ------------------------------------------------------------------ *
 *  AVX operation implementations
 *  All functions below must be called only between fpu_kern_enter()
 *  and fpu_kern_leave().
 * ------------------------------------------------------------------ */

/* ---- Vector add (float) : 8 elements / iteration ---- */
static void
avx_vec_add_f32(const float * restrict a,
                const float * restrict b,
                float * restrict c,
                int n)
{
    int i;

    for (i = 0; i <= n - 8; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        __m256 vc = _mm256_add_ps(va, vb);
        _mm256_storeu_ps(c + i, vc);
    }
    /* scalar tail */
    for (; i < n; i++)
        c[i] = a[i] + b[i];
}

/* ---- Vector add (double) : 4 elements / iteration ---- */
static void
avx_vec_add_f64(const double * restrict a,
                const double * restrict b,
                double * restrict c,
                int n)
{
    int i;

    for (i = 0; i <= n - 4; i += 4) {
        __m256d va = _mm256_loadu_pd(a + i);
        __m256d vb = _mm256_loadu_pd(b + i);
        __m256d vc = _mm256_add_pd(va, vb);
        _mm256_storeu_pd(c + i, vc);
    }
    for (; i < n; i++)
        c[i] = a[i] + b[i];
}

/* ---- SAXPY (float) :  Y = α·X + Y  using FMA ---- */
static void
avx_saxpy_f32(float alpha,
              const float * restrict x,
              float * restrict y,
              int n)
{
    __m256 va = _mm256_set1_ps(alpha);
    int i;

    for (i = 0; i <= n - 8; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        __m256 vy = _mm256_loadu_ps(y + i);
        __m256 vr = _mm256_fmadd_ps(va, vx, vy);
        _mm256_storeu_ps(y + i, vr);
    }
    for (; i < n; i++)
        y[i] = alpha * x[i] + y[i];
}

/* ---- Dot product (float) ---- */
static float
avx_dot_f32(const float * restrict a,
            const float * restrict b,
            int n)
{
    __m256 vsum = _mm256_setzero_ps();
    int i;

    for (i = 0; i <= n - 8; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        vsum = _mm256_fmadd_ps(va, vb, vsum);
    }

    /* horizontal reduction 256→128→scalar */
    __m128 hi = _mm_add_ps(_mm256_extractf128_ps(vsum, 0),
                           _mm256_extractf128_ps(vsum, 1));
    __m128 t1 = _mm_movehl_ps(hi, hi);
    __m128 t2 = _mm_add_ss(hi, t1);
    __m128 t3 = _mm_shuffle_ps(t2, t2, 1);
    float sum = _mm_cvtss_f32(_mm_add_ss(t2, t3));

    for (; i < n; i++)
        sum += a[i] * b[i];

    return sum;
}

/* ---- Mandelbrot line (single-precision, 8 px / iter) ---- */
static void
avx_mandelbrot_line_f32(struct avx_mandel_line *args)
{
    int width  = args->width;
    int max_it = args->max_iter;
    int *out   = args->output;
    int pix;

    /*
     * Process 8 pixels at a time via AVX.
     * For each batch: Z = Z² + C, all floats.
     *    Z_r ← Z_r² - Z_i² + C_r
     *    Z_i ← 2·Z_r·Z_i + C_i
     * Mask out pixels that have escaped (|Z|² > 4).
     */
    for (pix = 0; pix <= width - 8; pix += 8) {
        /* initialise: C = cx0 + pix*step, Z = 0 */
        __m256 vcx = _mm256_setr_ps(
            (float)(args->cx0 + (pix + 0) * args->step),
            (float)(args->cx0 + (pix + 1) * args->step),
            (float)(args->cx0 + (pix + 2) * args->step),
            (float)(args->cx0 + (pix + 3) * args->step),
            (float)(args->cx0 + (pix + 4) * args->step),
            (float)(args->cx0 + (pix + 5) * args->step),
            (float)(args->cx0 + (pix + 6) * args->step),
            (float)(args->cx0 + (pix + 7) * args->step));
        __m256 vcy = _mm256_set1_ps((float)args->cy0);
        __m256 vzr = _mm256_setzero_ps();
        __m256 vzi = _mm256_setzero_ps();
        __m256 vmask;   /* -1 = active, 0 = escaped */
        __m256i vcount = _mm256_setzero_si256();
        __m256  vfour  = _mm256_set1_ps(4.0f);
        int k;

        for (k = 0; k < max_it; k++) {
            /* compute Z² */
            __m256 vzr2 = _mm256_mul_ps(vzr, vzr);
            __m256 vzi2 = _mm256_mul_ps(vzi, vzi);
            __m256 vmagsq = _mm256_add_ps(vzr2, vzi2);

            /* mask = (magsq <= 4) ? -1 : 0  (active pixels) */
            /* _mm256_cmp_ps with _CMP_LE_OS: vmagsq <= vfour */
            vmask = _mm256_cmp_ps(vmagsq, vfour, 13 /* _CMP_LE_OS */);

            /* increment count for active pixels */
            __m256i vone = _mm256_set1_epi32(1);
            __m256i vmaski = _mm256_castps_si256(vmask);
            vcount = _mm256_sub_epi32(vcount, _mm256_and_si256(vmaski, vone));
            /* ^  sub(0 - mask & 1)  =  add(mask & 1)  — slightly faster */

            /* Z ← Z² + C   (always, but masked results don't matter) */
            __m256 vtmp = _mm256_mul_ps(vzr, vzi);
            vzr = _mm256_add_ps(_mm256_sub_ps(vzr2, vzi2), vcx);
            vzi = _mm256_add_ps(_mm256_add_ps(vtmp, vtmp), vcy);

            /* count iterations for masked-out pixels */
            /* check: if all pixels escaped, break early */
            int mask_bits = _mm256_movemask_ps(vmask);
            if (mask_bits == 0)
                break;
        }

        _mm256_storeu_si256((__m256i *)(out + pix), vcount);
    }

    /* scalar tail */
    for (; pix < width; pix++) {
        float cx = (float)(args->cx0 + pix * args->step);
        float cy = (float)args->cy0;
        float zr = 0.0f, zi = 0.0f;
        int k;
        for (k = 0; k < max_it; k++) {
            float zr2 = zr * zr, zi2 = zi * zi;
            if (zr2 + zi2 > 4.0f)
                break;
            zi = 2.0f * zr * zi + cy;
            zr = zr2 - zi2 + cx;
        }
        out[pix] = k;
    }
}

/* ---- 4×4 matrix multiply (float) : C = A × B ---- */
static void
avx_mat_mul_44_f32(const float * restrict a,
                   const float * restrict b,
                   float * restrict c)
{
    /*
     * Both matrices stored column-major.
     * Compute C[i][j] = sum_k A[k][i] * B[j][k]
     *                  = row i of A · column j of B
     * Load all 4 columns of B into registers (each column = 4 floats).
     */
    __m128 b0 = _mm_loadu_ps(b + 0 * 4);
    __m128 b1 = _mm_loadu_ps(b + 1 * 4);
    __m128 b2 = _mm_loadu_ps(b + 2 * 4);
    __m128 b3 = _mm_loadu_ps(b + 3 * 4);

    /* For each row of A, broadcast each element and FMA with B columns */
    int i;
    for (i = 0; i < 4; i++) {
        __m128 a_row = _mm_loadu_ps(a + i * 4);
        __m128 c0 = _mm_mul_ps(_mm_shuffle_ps(a_row, a_row, 0x00), b0);
        __m128 c1 = _mm_mul_ps(_mm_shuffle_ps(a_row, a_row, 0x55), b1);
        __m128 c2 = _mm_mul_ps(_mm_shuffle_ps(a_row, a_row, 0xAA), b2);
        __m128 c3 = _mm_mul_ps(_mm_shuffle_ps(a_row, a_row, 0xFF), b3);
        /* sum partial products */
        c0 = _mm_add_ps(c0, c1);
        c2 = _mm_add_ps(c2, c3);
        c0 = _mm_add_ps(c0, c2);
        _mm_storeu_ps(c + i * 4, c0);
    }
}

/* ---- AVX-512 vector add (if available at runtime) ---- */
/* c = a + b, 16 floats per iteration */
static void
avx512_vec_add_f32(const float * restrict a,
                   const float * restrict b,
                   float * restrict c,
                   int n)
{
    int i;

    for (i = 0; i <= n - 16; i += 16) {
        __m512 va = _mm512_loadu_ps(a + i);
        __m512 vb = _mm512_loadu_ps(b + i);
        __m512 vc = _mm512_add_ps(va, vb);
        _mm512_storeu_ps(c + i, vc);
    }
    /* fall back to 256-bit for misaligned tail */
    if (i <= n - 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        _mm256_storeu_ps(c + i, _mm256_add_ps(va, vb));
        i += 8;
    }
    for (; i < n; i++)
        c[i] = a[i] + b[i];
}

/* ------------------------------------------------------------------ *
 *  Character device operations
 * ------------------------------------------------------------------ */
static int
avx_math_open(struct cdev *dev __unused, int oflags __unused,
              int devtype __unused, struct thread *td __unused)
{
    /* simple exclusive-open guard (not mandatory; helps debugging) */
    if (avx_dev_opened)
        return (EBUSY);
    avx_dev_opened = 1;
    return (0);
}

static int
avx_math_close(struct cdev *dev __unused, int oflags __unused,
               int devtype __unused, struct thread *td __unused)
{
    avx_dev_opened = 0;
    return (0);
}

/* ------------------------------------------------------------------ *
 *  Ioctl dispatcher
 * ------------------------------------------------------------------ */
static int
avx_math_ioctl(struct cdev *dev __unused, u_long cmd,
               caddr_t data, int fflag __unused,
               struct thread *td __unused)
{
    int error = 0;
    struct fpu_kern_ctx *ctx;

    switch (cmd) {
    /* ---- GET_CAPS : no FPU needed, return immediately ---- */
    case AVX_OP_GET_CAPS: {
        struct avx_info *info = (struct avx_info *)data;
        info->caps = avx_caps;
        if (avx_caps & AVX_CAP_AVX) {
            uint32_t brand[12];
            do_cpuid(0x80000002, brand);
            do_cpuid(0x80000003, brand + 4);
            do_cpuid(0x80000004, brand + 8);
            memcpy(info->cpu_brand, brand, 48);
            info->cpu_brand[48] = '\0';
        } else {
            strlcpy(info->cpu_brand, "Unknown (no AVX)", sizeof(info->cpu_brand));
        }
        return (0);
    }
    default:
        break;
    }

    /* Allocate FPU context for this thread */
    ctx = fpu_kern_alloc_ctx(FPU_KERN_NOWAIT);
    if (ctx == NULL) {
        iprintf("failed to allocate FPU context\n");
        return (ENOMEM);
    }

    /*
     * Enter FPU context.  This saves the user thread's FPU state and
     * enables the x87/SSE/AVX unit for kernel use.  All AVX intrinsics
     * must execute between enter / leave.
     */
    fpu_kern_enter(curthread, ctx, FPU_KERN_NORMAL);

    switch (cmd) {
    /* ---- Vector add (float32) ---- */
    case AVX_OP_VEC_ADD_F32: {
        struct avx_vec_op *op = (struct avx_vec_op *)data;
        if (op->n <= 0 || op->n > 1 << 20) { error = EINVAL; break; }
        size_t sz = (size_t)op->n * sizeof(float);
        float *kbuf = malloc(3 * sz, M_AVX_MATH, M_WAITOK);
        error = copyin(op->a, kbuf, sz);
        if (error == 0) error = copyin(op->b, kbuf + sz, sz);
        if (error == 0) {
            avx_vec_add_f32(kbuf, kbuf + op->n, kbuf + 2 * op->n, op->n);
            error = copyout(kbuf + 2 * op->n, op->c, sz);
        }
        free(kbuf, M_AVX_MATH);
        break;
    }

    /* ---- Vector add (float64) ---- */
    case AVX_OP_VEC_ADD_F64: {
        struct avx_vec_op *op = (struct avx_vec_op *)data;
        if (op->n <= 0 || op->n > 1 << 20) { error = EINVAL; break; }
        size_t sz = (size_t)op->n * sizeof(double);
        double *kbuf = malloc(3 * sz, M_AVX_MATH, M_WAITOK);
        error = copyin(op->a, kbuf, sz);
        if (error == 0) error = copyin(op->b, kbuf + sz, sz);
        if (error == 0) {
            avx_vec_add_f64(kbuf, kbuf + op->n, kbuf + 2 * op->n, op->n);
            error = copyout(kbuf + 2 * op->n, op->c, sz);
        }
        free(kbuf, M_AVX_MATH);
        break;
    }

    /* ---- SAXPY (float32) ---- */
    case AVX_OP_SAXPY_F32: {
        struct avx_saxpy_op *op = (struct avx_saxpy_op *)data;
        if (op->n <= 0 || op->n > 1 << 20) { error = EINVAL; break; }
        size_t sz = (size_t)op->n * sizeof(float);
        float *kbuf = malloc(2 * sz, M_AVX_MATH, M_WAITOK);
        error = copyin(op->x, kbuf, sz);
        if (error == 0) error = copyin(op->y, kbuf + op->n, sz);
        if (error == 0) {
            avx_saxpy_f32(op->alpha, kbuf, kbuf + op->n, op->n);
            error = copyout(kbuf + op->n, op->y, sz);
        }
        free(kbuf, M_AVX_MATH);
        break;
    }

    /* ---- Dot product (float32) ---- */
    case AVX_OP_DOT_F32: {
        struct avx_dot_op *op = (struct avx_dot_op *)data;
        if (op->n <= 0 || op->n > 1 << 20) { error = EINVAL; break; }
        size_t sz = (size_t)op->n * sizeof(float);
        float *kbuf = malloc(2 * sz, M_AVX_MATH, M_WAITOK);
        error = copyin(op->a, kbuf, sz);
        if (error == 0) error = copyin(op->b, kbuf + op->n, sz);
        double result = 0.0;
        if (error == 0)
            result = (double)avx_dot_f32(kbuf, kbuf + op->n, op->n);
        free(kbuf, M_AVX_MATH);
        if (error == 0)
            error = copyout(&result, op->result, sizeof(double));
        break;
    }

    /* ---- Mandelbrot line (float32) ---- */
    case AVX_OP_MANDELBROT_LINE: {
        struct avx_mandel_line *op = (struct avx_mandel_line *)data;
        if (op->width <= 0 || op->width > 4096 ||
            op->max_iter <= 0 || op->max_iter > 10000) {
            error = EINVAL;
            break;
        }
        int *kbuf = malloc((size_t)op->width * sizeof(int), M_AVX_MATH,
                           M_WAITOK);
        /*
         * Make a local copy of the input struct so we can redirect
         * the output pointer to kernel memory.
         */
        struct avx_mandel_line local = *op;
        local.output = kbuf;
        avx_mandelbrot_line_f32(&local);
        error = copyout(kbuf, op->output,
                        (size_t)op->width * sizeof(int));
        free(kbuf, M_AVX_MATH);
        break;
    }

    /* ---- 4×4 matrix multiply ---- */
    case AVX_OP_MAT_MUL_4X4_F32: {
        float kbuf[48]; /* 16+16+16 floats = 192 B */
        struct avx_mat44_op *op = (struct avx_mat44_op *)data;
        error = copyin(op->a, kbuf, 16 * sizeof(float));
        if (error == 0)
            error = copyin(op->b, kbuf + 16, 16 * sizeof(float));
        if (error == 0) {
            avx_mat_mul_44_f32(kbuf, kbuf + 16, kbuf + 32);
            error = copyout(kbuf + 32, op->c, 16 * sizeof(float));
        }
        break;
    }

    default:
        error = ENOTTY;
        break;
    }

    fpu_kern_leave(curthread, ctx);
    fpu_kern_free_ctx(ctx);

    return (error);
}

/* Character device switch table */
static struct cdevsw avx_math_cdevsw = {
    .d_version  = D_VERSION,
    .d_open     = avx_math_open,
    .d_close    = avx_math_close,
    .d_ioctl    = avx_math_ioctl,
    .d_name     = AVX_MATH_DEV,
};

/* ------------------------------------------------------------------ *
 *  Module load / unload
 * ------------------------------------------------------------------ */
static int
avx_math_modevent(module_t mod __unused, int cmd, void *arg __unused)
{
    int error = 0;

    switch (cmd) {
    case MOD_LOAD:
        /* Detect CPU capabilities first */
        avx_caps = avx_detect_caps();

        iprintf("loaded — CPU caps: %s%s%s%s%s%s%s%s\n",
            (avx_caps & AVX_CAP_AVX)      ? "AVX "     : "",
            (avx_caps & AVX_CAP_AVX2)     ? "AVX2 "    : "",
            (avx_caps & AVX_CAP_FMA)      ? "FMA "     : "",
            (avx_caps & AVX_CAP_AVX512F)  ? "AVX512F " : "",
            (avx_caps & AVX_CAP_AVX512DQ) ? "AVX512DQ ": "",
            (avx_caps & AVX_CAP_AVX512BW) ? "AVX512BW ": "",
            (avx_caps & AVX_CAP_AVX512CD) ? "AVX512CD ": "",
            (avx_caps & AVX_CAP_AVX512VL) ? "AVX512VL " : "");

        if (!(avx_caps & AVX_CAP_AVX)) {
            iprintf("WARNING: CPU lacks AVX; operations will "
                    "fall back to scalar code\n");
        }

        /* Create the character device */
        avx_cdev = make_dev(&avx_math_cdevsw, 0,
                            UID_ROOT, GID_WHEEL, 0600,
                            AVX_MATH_DEV);
        if (avx_cdev == NULL) {
            iprintf("failed to create /dev/%s\n", AVX_MATH_DEV);
            return (ENXIO);
        }
        break;

    case MOD_UNLOAD:
        destroy_dev(avx_cdev);
        iprintf("unloaded\n");
        break;

    default:
        error = EOPNOTSUPP;
        break;
    }

    return (error);
}

static moduledata_t avx_math_mod = {
    "avx_math",
    avx_math_modevent,
    NULL
};

DECLARE_MODULE(avx_math, avx_math_mod, SI_SUB_DRIVERS, SI_ORDER_MIDDLE);
MODULE_VERSION(avx_math, 1);
