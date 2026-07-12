/*
 * test_avx_math — userspace test program for the avx_math kernel module.
 *
 * Compile on the FreeBSD VM:
 *   cc -O2 -o test_avx_math test_avx_math.c -lm
 *
 * Run:
 *   ./test_avx_math
 *
 * The module must be loaded first:
 *   kldload /path/to/avx_math.ko
 *   kldstat -m avx_math
 */

#include <sys/types.h>
#include <sys/ioctl.h>
#include <sys/ioccom.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <errno.h>
#include <err.h>
#include <time.h>

/* ---- ioctl definitions (must match the kernel module) ---- */
#define AVX_OP_GET_CAPS         _IOWR('A', 0, struct avx_info)
#define AVX_OP_VEC_ADD_F32      _IOWR('A', 1, struct avx_vec_op)
#define AVX_OP_VEC_ADD_F64      _IOWR('A', 2, struct avx_vec_op)
#define AVX_OP_SAXPY_F32        _IOWR('A', 3, struct avx_saxpy_op)
#define AVX_OP_DOT_F32          _IOWR('A', 4, struct avx_dot_op)
#define AVX_OP_MANDELBROT_LINE  _IOWR('A', 5, struct avx_mandel_line)
#define AVX_OP_MAT_MUL_4X4_F32  _IOWR('A', 6, struct avx_mat44_op)

struct avx_vec_op {
    const void *a;
    const void *b;
    void       *c;
    int         n;
};

struct avx_saxpy_op {
    float       alpha;
    const void *x;
    void       *y;
    int         n;
};

struct avx_dot_op {
    const void *a;
    const void *b;
    double     *result;
    int         n;
};

struct avx_mandel_line {
    double  cx0;
    double  cy0;
    double  step;
    int     width;
    int     max_iter;
    int    *output;
};

struct avx_mat44_op {
    const void *a;
    const void *b;
    void       *c;
};

struct avx_info {
    unsigned int caps;
    char         cpu_brand[64];
};

/* ---- helpers ---- */
static double
now_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec / 1e3;
}

static void
caps_str(unsigned int caps, char *buf, size_t len)
{
    snprintf(buf, len,
        "%s%s%s%s%s%s%s%s",
        (caps & 0x001) ? "AVX "      : "",
        (caps & 0x002) ? "AVX2 "     : "",
        (caps & 0x004) ? "FMA "      : "",
        (caps & 0x008) ? "AVX512F "  : "",
        (caps & 0x010) ? "AVX512DQ " : "",
        (caps & 0x020) ? "AVX512BW " : "",
        (caps & 0x040) ? "AVX512CD " : "",
        (caps & 0x080) ? "AVX512VL " : "");
}

/* scalar reference implementations */
static void
scalar_vec_add_f32(const float *a, const float *b, float *c, int n)
{
    for (int i = 0; i < n; i++) c[i] = a[i] + b[i];
}

static void
scalar_vec_add_f64(const double *a, const double *b, double *c, int n)
{
    for (int i = 0; i < n; i++) c[i] = a[i] + b[i];
}

static void
scalar_saxpy_f32(float alpha, const float *x, float *y, int n)
{
    for (int i = 0; i < n; i++) y[i] = alpha * x[i] + y[i];
}

static double
scalar_dot_f32(const float *a, const float *b, int n)
{
    double s = 0;
    for (int i = 0; i < n; i++) s += (double)a[i] * b[i];
    return s;
}

static double
max_err_f32(const float *a, const float *b, int n)
{
    double e = 0;
    for (int i = 0; i < n; i++) {
        double d = (double)a[i] - (double)b[i];
        if (d < 0) d = -d;
        if (d > e) e = d;
    }
    return e;
}

static double
max_err_f64(const double *a, const double *b, int n)
{
    double e = 0;
    for (int i = 0; i < n; i++) {
        double d = a[i] - b[i];
        if (d < 0) d = -d;
        if (d > e) e = d;
    }
    return e;
}

/* ---- test cases ---- */
static int fd;

static int
test_get_caps(void)
{
    struct avx_info info;
    char cbuf[128];

    memset(&info, 0, sizeof(info));
    if (ioctl(fd, AVX_OP_GET_CAPS, &info) < 0) {
        warn("GET_CAPS");
        return -1;
    }
    caps_str(info.caps, cbuf, sizeof(cbuf));
    printf("  CPU:  %s\n", info.cpu_brand);
    printf("  Caps: %s\n", cbuf[0] ? cbuf : "(none)");
    return info.caps;
}

static int
test_vec_add_f32(int n)
{
    float *a, *b, *c_kern, *c_ref;
    double t0, t1;
    int ret = 0;

    a     = malloc(n * sizeof(float));
    b     = malloc(n * sizeof(float));
    c_kern = malloc(n * sizeof(float));
    c_ref  = malloc(n * sizeof(float));

    for (int i = 0; i < n; i++) {
        a[i] = (float)(rand() * 0.001f);
        b[i] = (float)(rand() * 0.001f);
    }
    scalar_vec_add_f32(a, b, c_ref, n);

    struct avx_vec_op op = { .a = a, .b = b, .c = c_kern, .n = n };
    t0 = now_us();
    if (ioctl(fd, AVX_OP_VEC_ADD_F32, &op) < 0) {
        warn("VEC_ADD_F32");
        ret = -1; goto out;
    }
    t1 = now_us();

    double err = max_err_f32(c_kern, c_ref, n);
    printf("  vec_add_f32 (n=%d): %.3f us  max_err=%.2e  %s\n",
           n, t1 - t0, err, err < 1e-5 ? "PASS" : "FAIL");

    /* timing for benchmark */
    t0 = now_us();
    for (int rep = 0; rep < 20; rep++) {
        memcpy(c_kern, a, n * sizeof(float));
        ioctl(fd, AVX_OP_VEC_ADD_F32, &op);
    }
    t1 = now_us();
    printf("    AVX time:  %.3f us/op (%.2f MB/s)\n",
           (t1 - t0) / 20, (double)n * sizeof(float) * 2 * 20 /
           ((t1 - t0) / 1e6) / 1e6);

    t0 = now_us();
    for (int rep = 0; rep < 20; rep++)
        scalar_vec_add_f32(a, b, c_ref, n);
    t1 = now_us();
    printf("    scalar:    %.3f us/op\n", (t1 - t0) / 20);

out:
    free(a); free(b); free(c_kern); free(c_ref);
    return ret;
}

static int
test_vec_add_f64(int n)
{
    double *a, *b, *c_kern, *c_ref;

    a     = malloc(n * sizeof(double));
    b     = malloc(n * sizeof(double));
    c_kern = malloc(n * sizeof(double));
    c_ref  = malloc(n * sizeof(double));

    for (int i = 0; i < n; i++) {
        a[i] = rand() * 0.001;
        b[i] = rand() * 0.001;
    }
    scalar_vec_add_f64(a, b, c_ref, n);

    struct avx_vec_op op = { .a = a, .b = b, .c = c_kern, .n = n };
    if (ioctl(fd, AVX_OP_VEC_ADD_F64, &op) < 0) {
        warn("VEC_ADD_F64");
        free(a); free(b); free(c_kern); free(c_ref);
        return -1;
    }

    double err = max_err_f64(c_kern, c_ref, n);
    printf("  vec_add_f64 (n=%d): max_err=%.2e  %s\n",
           n, err, err < 1e-14 ? "PASS" : "FAIL");

    free(a); free(b); free(c_kern); free(c_ref);
    return 0;
}

static int
test_saxpy_f32(int n)
{
    float *x, *y_kern, *y_ref;
    float alpha = 3.14159f;

    x     = malloc(n * sizeof(float));
    y_kern = malloc(n * sizeof(float));
    y_ref  = malloc(n * sizeof(float));

    for (int i = 0; i < n; i++) {
        x[i] = (float)(rand() * 0.001f);
        y_ref[i] = y_kern[i] = (float)(rand() * 0.001f);
    }
    scalar_saxpy_f32(alpha, x, y_ref, n);

    struct avx_saxpy_op op = { .alpha = alpha, .x = x, .y = y_kern, .n = n };
    if (ioctl(fd, AVX_OP_SAXPY_F32, &op) < 0) {
        warn("SAXPY_F32");
        free(x); free(y_kern); free(y_ref);
        return -1;
    }

    double err = max_err_f32(y_kern, y_ref, n);
    printf("  saxpy_f32  (n=%d): max_err=%.2e  %s\n",
           n, err, err < 1e-5 ? "PASS" : "FAIL");

    free(x); free(y_kern); free(y_ref);
    return 0;
}

static int
test_dot_f32(int n)
{
    float *a, *b;
    double result, ref;

    a = malloc(n * sizeof(float));
    b = malloc(n * sizeof(float));

    for (int i = 0; i < n; i++) {
        a[i] = (float)(rand() * 0.001f);
        b[i] = (float)(rand() * 0.001f);
    }
    ref = scalar_dot_f32(a, b, n);

    struct avx_dot_op op = { .a = a, .b = b, .result = &result, .n = n };
    if (ioctl(fd, AVX_OP_DOT_F32, &op) < 0) {
        warn("DOT_F32");
        free(a); free(b);
        return -1;
    }

    double err = result - ref;
    if (err < 0) err = -err;
    printf("  dot_f32   (n=%d): kernel=%.10f  ref=%.10f  diff=%.2e  %s\n",
           n, result, ref, err,
           err < 1e-5 * (ref > 1 ? ref : 1) ? "PASS" : "FAIL");

    free(a); free(b);
    return 0;
}

static int
test_mandelbrot(void)
{
    int width = 320;
    int max_iter = 256;
    int *output = malloc(width * sizeof(int));

    /*
     * Classic Mandelbrot view:
     *   center at -0.75 + 0i, range = 3 (so x from -2.25 to 0.75)
     */
    struct avx_mandel_line op = {
        .cx0 = -2.25, .cy0 = 0.0, .step = 3.0 / width,
        .width = width, .max_iter = max_iter, .output = output
    };

    if (ioctl(fd, AVX_OP_MANDELBROT_LINE, &op) < 0) {
        warn("MANDELBROT_LINE");
        free(output);
        return -1;
    }

    /* Check a few known points */
    int mid = width / 2;
    /* center pixel: close to the main cardioid, should be high iteration */
    /* left edge: x = -2.25, should escape quickly */
    /* right edge: x = 0.75, should escape quickly */
    if (output[0] < 2 || output[0] >= max_iter) {
        printf("  mandelbrot: left edge pixel = %d (expected 2..<%d)\n",
               output[0], max_iter);
    }
    if (output[width-1] < 2 || output[width-1] >= max_iter) {
        printf("  mandelbrot: right edge pixel = %d (expected 2..<%d)\n",
               output[width-1], max_iter);
    }

    /* Count pixels that never escaped */
    int interior = 0;
    for (int i = 0; i < width; i++)
        if (output[i] >= max_iter)
            interior++;
    printf("  mandelbrot (w=%d, iter=%d): interior_pixels=%d/%d\n",
           width, max_iter, interior, width);

    /* Write a PPM for visualization (optional) */
    FILE *fp = fopen("/tmp/mandelbrot_line.ppm", "w");
    if (fp) {
        fprintf(fp, "P6\n%d 1\n255\n", width);
        for (int i = 0; i < width; i++) {
            unsigned char c = (output[i] * 255) / max_iter;
            fputc((255 - c) * 3 / 4, fp);
            fputc(c, fp);
            fputc((c * 3) / 4, fp);
        }
        fclose(fp);
        printf("    -> saved /tmp/mandelbrot_line.ppm\n");
    }

    free(output);
    return 0;
}

static int
test_mat_mul_44(void)
{
    float a[16], b[16], c_kern[16], c_ref[16];
    /* Set up some simple matrices */
    for (int i = 0; i < 16; i++) {
        a[i] = (float)(i + 1);
        b[i] = (float)(16 - i);
    }

    /* Reference: C = A * B (column-major) */
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            c_ref[i + j * 4] = 0;
            for (int k = 0; k < 4; k++)
                c_ref[i + j * 4] += a[i + k * 4] * b[k + j * 4];
        }
    }

    struct avx_mat44_op op = { .a = a, .b = b, .c = c_kern };
    if (ioctl(fd, AVX_OP_MAT_MUL_4X4_F32, &op) < 0) {
        warn("MAT_MUL_4X4");
        return -1;
    }

    double err = max_err_f32(c_kern, c_ref, 16);
    printf("  mat_mul_44_f32: max_err=%.2e  %s\n",
           err, err < 1e-5 ? "PASS" : "FAIL");
    return 0;
}

/* ---- main ---- */
int
main(void)
{
    printf("avx_math module test\n");
    printf("====================\n\n");

    fd = open("/dev/avx_math", O_RDWR);
    if (fd < 0)
        err(1, "open /dev/avx_math (is the module loaded?)");

    int caps = test_get_caps();
    if (caps < 0)
        goto done;

    printf("\n-- Vector operations --\n");
    test_vec_add_f32(1000);
    test_vec_add_f32(1000000);
    test_vec_add_f64(1000);
    test_saxpy_f32(1000);
    test_dot_f32(1000);

    printf("\n-- Matrix operations --\n");
    test_mat_mul_44();

    printf("\n-- Mandelbrot --\n");
    test_mandelbrot();

    printf("\nAll tests completed.\n");
done:
    close(fd);
    return 0;
}
