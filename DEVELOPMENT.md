# avx_math 开发手册

## 内核 FPU 使用规范

FreeBSD 内核中默认禁用 FPU（浮点单元）。使用 AVX 指令需要通过以下接口显式启用：

```c
#include <machine/fpu.h>

struct fpu_kern_ctx *ctx;
ctx = fpu_kern_alloc_ctx(FPU_KERN_NOWAIT);

fpu_kern_enter(curthread, ctx, FPU_KERN_NORMAL);
// AVX 操作在这里
fpu_kern_leave(curthread, ctx);

fpu_kern_free_ctx(ctx);
```

### 规则

- 在 `fpu_kern_enter`/`leave` 之间**不允许**睡眠、获取锁或调用可能导致上下文切换的函数
- 每个线程独立分配上下文，不可共享
- `FPU_KERN_NOWAIT` 在不能睡眠的上下文中使用（如中断处理），`FPU_KERN_NORMAL` 在进程上下文中使用

## 添加新操作

1. 在 `avx_math.c` 头部定义新的 `AVX_OP_*` 宏
2. 定义参数结构体
3. 实现运算函数（带 `avx_` 前缀）
4. 在 `avx_math_ioctl` 的两个 `switch` 中添加 case（第一个处理不需要 FPU 的，第二个处理需要 FPU 的）

## AVX-512 函数处理

使用 `__attribute__((target("avx512f")))` 标记仅 AVX-512 的函数，可以在不全局启用 `-mavx512f` 的情况下使用 AVX-512 指令：

```c
__attribute__((target("avx512f")))
static void avx512_vec_add_f32(const float *a, const float *b, float *c, int n)
{
    __m512 va = _mm512_loadu_ps(a);
    // ...
}
```

这种函数通过运行时 CPU 检测（`AVX_CAP_AVX512F`）决定是否调用，确保在不支持的 CPU 上安全运行。

## 调试

编译时加上 `-DAVX_MATH_DEBUG` 启用详细日志：
```bash
make CFLAGS_EXTRA=-DAVX_MATH_DEBUG
```

查看内核日志：
```bash
dmesg | grep avx_math
```
