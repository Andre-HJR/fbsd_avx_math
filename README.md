# avx_math — FreeBSD AVX 数值加速内核模块

## 概述

`avx_math` 是一个 FreeBSD KLD（可加载内核模块），用于在**内核态**利用 AVX/AVX2/FMA/AVX-512 指令集加速数值计算。通过字符设备 `/dev/avx_math` 暴露 ioctl 接口，用户程序可以提交向量/矩阵运算任务并获取结果。

### 主要特性

| 特性 | 说明 |
|------|------|
| 架构 | x86_64 (amd64) |
| 接口 | `/dev/avx_math` 字符设备 + ioctl |
| FPU 安全 | 所有 SIMD 操作在 `fpu_kern_enter/leave` 保护下执行 |
| CPU 检测 | 运行时检测 AVX/AVX2/FMA/AVX-512 能力 |
| 回退 | 不支持 AVX 时自动使用标量代码 |

## 目录结构

```
avx_math_module/
├── src/
│   └── avx_math.c              ← 模块源码（KLD 框架 + 运算实现）
├── shim/
│   └── sys/
│       └── param.h             ← __FreeBSD_version 修正
├── link/                       ← 内核头文件 NTFS junction
│   ├── machine → fbsd_src/sys/amd64/include
│   ├── x86 → fbsd_src/sys/x86/include
│   └── i386 → fbsd_src/sys/i386/include
├── build/                      ← 构建产物
│   ├── avx_math.o
│   └── avx_math.ko             ← 内核模块
├── test/
│   └── test_avx_math.c         ← 用户态测试
├── build.ps1                   ← PowerShell 构建脚本
├── setup_vm.sh                 ← VM 初始化脚本
├── Makefile                    ← 交叉编译构建
└── README.md
```

## 编译

### 环境要求

- MSYS2 (Windows) clang 21+ — `C:\msys64\usr\bin\clang.exe`
- FreeBSD 14.4 内核头文件 — `D:\fbsd\fbsd_src\sys`
- GNU Make — `C:\msys64\usr\bin\make.exe`

### 编译步骤

```bash
cd avx_math_module
make all           # 编译 build/avx_math.ko
make clean         # 删除 build 目录
```

`link/` 中的 `machine`、`x86`、`i386` 是 NTFS junction，指向 `fbsd_src/sys/{amd64,x86,i386}/include`。

### 常用目标

```
make all          编译内核模块
make clean        删除构建产物
make upload       scp 到 VM
make load         kldload 并验证
make unload       kldunload
```

## 部署与测试

```bash
# 在 VM 上加载模块
kldload /root/avx_math.ko
kldstat -m avx_math        # 确认已加载

# 编译并运行测试（在 VM 上执行）
cc -O2 -o test_avx_math test_avx_math.c -lm
./test_avx_math

# 卸载模块
kldunload avx_math
```

## API 文档

### 设备节点

```
/dev/avx_math — 主设备号自动分配，权限 0600
```

### 操作列表

| 操作 | 命令 | 说明 | SIMD 宽度 |
|------|------|------|-----------|
| GET_CAPS | `_IOWR('A', 0, avx_info)` | 查询 CPU 能力 | — |
| VEC_ADD_F32 | `_IOWR('A', 1, avx_vec_op)` | float32 向量加法 | 8 元素/次 |
| VEC_ADD_F64 | `_IOWR('A', 2, avx_vec_op)` | float64 向量加法 | 4 元素/次 |
| SAXPY_F32 | `_IOWR('A', 3, avx_saxpy_op)` | SAXPY: Y=α·X+Y | 8 元素/次 (FMA) |
| DOT_F32 | `_IOWR('A', 4, avx_dot_op)` | float32 点积 | 8 元素/次 + 水平归约 |
| MANDELBROT_LINE | `_IOWR('A', 5, avx_mandel_line)` | Mandelbrot 一行 | 8 像素/次 |
| MAT_MUL_4X4_F32 | `_IOWR('A', 6, avx_mat44_op)` | 4×4 矩阵乘法 | SSE (含 AVX-512 后备) |

### 数据结构

参见 `sys/fbsd_uring.h` 中的定义，avx_math 在源文件头部定义了自己的 ioctl 结构。

## 架构说明

### 执行流程

```
Userspace                    Kernel Module (avx_math.ko)
==========                   =========================

app --open-->/dev/avx_math -> avx_math_open()
     |
     ioctl(AVX_OP_*) ------> avx_math_ioctl()
     |                         |
     |                      fpu_kern_enter()    ← 保存用户 FPU 状态
     |                      _mm256_*/_mm512_*   ← SIMD 运算
     |                      fpu_kern_leave()    ← 恢复用户 FPU 状态
     |                         |
     <-- copyout 结果 ---------+
```

### FPU 上下文管理

在内核中使用 FPU/AVX 必须遵循以下协议：

1. 分配 FPU 上下文：`fpu_kern_alloc_ctx(FPU_KERN_NOWAIT)`
2. 进入 FPU 区域：`fpu_kern_enter(curthread, ctx, FPU_KERN_NORMAL)`
3. 执行 SIMD 指令
4. 离开 FPU 区域：`fpu_kern_leave(curthread, ctx)`
5. 释放上下文：`fpu_kern_free_ctx(ctx)`

每个 ioctl 调用都完成一次完整的 enter/leave 周期。

### CPU 能力检测

通过在模块加载时检查 FreeBSD 内核导出的 CPUID 变量完成：

```c
cpu_feature             → CPUID.1.ECX  (CPUID2_AVX, CPUID2_FMA)
cpu_stdext_feature      → CPUID.(EAX=7,ECX=0).EBX  (CPUID_STDEXT_AVX2, AVX512F...)
```

## 交叉编译

本模块在 Windows (MSYS2) 上交叉编译到 FreeBSD 目标：

- 编译器：`clang -target x86_64-unknown-freebsd14.4`
- ABI 标志：`-mcmodel=large`（避免 `R_X86_64_32` 重定位）
- 版本：`__FreeBSD_version` 通过 `shim/` 覆盖为 1404000

## 开发笔记

### FreeBSD ioctl data 指针

⚠️ 在 FreeBSD 中，`d_ioctl` 收到的 `data` 参数是**内核空间缓冲区**，不是用户空间地址。`sys_ioctl()` 已在调用驱动前完成了 `copyin`（对于 IOC_IN 命令）。所以驱动中应使用 `memcpy` 而非 `copyin` 来读取 ioctl 数据。但数据中包含的用户指针（如 buf/result）仍是用户空间地址，需要 `copyin`/`copyout` 访问。

### 重定向类型问题

FreeBSD 内核加载器支持 `R_X86_64_64`、`R_X86_64_PC32`、`R_X86_64_32S`，但**不支持** `R_X86_64_32`。编译时加上 `-mcmodel=large` 可避免生成不兼容的重定向类型。

## 许可

BSD-2-Clause License.
