# GPU environment installation

The [reference installation](index.md#reference-gpu-stack) uses the `gaia-ntu`
preset and an H100 GPU. If `/data/Aaron/libs_VVMex/env_setup.sh` is already
installed, skip to [Configure and build VVMex](#configure-and-build-vvmex).

For a new installation, use a clean prefix. Build GCC first, install the
multi-CUDA HPC SDK and CMake, then build the I/O libraries, Blosc2, Kokkos,
libfabric and ADIOS2. Use the same shell throughout. The CPU-only guide uses a separate
OpenMP stack.

## 0. Preparation

Choose one installation prefix and clear inherited compiler search paths before
building GCC:

```bash
export INSTALL_DIR="$HOME/libs_VVMex"
mkdir -p "$INSTALL_DIR"

unset CPATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH
unset LIBRARY_PATH LD_LIBRARY_PATH
```

The reference prefix is `/data/Aaron/libs_VVMex`. Choose an empty directory
when reproducing it. The commands assume a working bootstrap C/C++ compiler,
Make, Git, wget, tar, m4, pkg-config and development headers for OpenSSL,
libcurl and BZip2. Adjust build parallelism to the available memory.

## 1. Compiler and core tools

### GCC 11.4
Build the reference GCC toolchain for the NVHPC host compiler and Fortran libraries.

```bash
wget https://ftp.gnu.org/gnu/gcc/gcc-11.4.0/gcc-11.4.0.tar.gz
tar -zxvf gcc-11.4.0.tar.gz
cd gcc-11.4.0
./contrib/download_prerequisites

mkdir build && cd build
../configure --prefix=$INSTALL_DIR/gcc11 \
             --enable-languages=c,c++,fortran \
             --disable-multilib \
             --disable-bootstrap --disable-libsanitizer
make -j$(nproc)
make install
cd ../..

# Add to current session for subsequent builds
export PATH=$INSTALL_DIR/gcc11/bin:$PATH
export LD_LIBRARY_PATH=$INSTALL_DIR/gcc11/lib64:$INSTALL_DIR/gcc11/lib:$LD_LIBRARY_PATH

```

!!! note "Keep NVHPC on the same GCC toolchain"

    Set `VVM_GCC_TOOLCHAIN` to `$INSTALL_DIR/gcc11` in the VVMex CMake preset.
    VVMex then applies `--gcc-toolchain` consistently to C, C++, and Fortran.

### NVIDIA HPC SDK and HPC-X

Install the NVHPC 26.9 Linux x86-64 multi-CUDA bundle into
`$INSTALL_DIR/nvhpc` with GCC 11.4 first on `PATH`. From the extracted SDK
installer directory run:

```bash
NVHPC_INSTALL_DIR="$INSTALL_DIR/nvhpc" NVHPC_INSTALL_TYPE=single \
  NVHPC_SILENT=true NVHPC_DEFAULT_CUDA=12.9 ./install
```

### Environment setup script

Save the following as `$INSTALL_DIR/env_setup.sh`. It uses the directory
containing the script as the prefix. Source it from Bash before building the
remaining packages and in each new shell. Choose the versioned HPC-X 2.50
directory even when HPC-X 2.20 is installed alongside it.

```bash
export INSTALL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export VVM_GCC_TOOLCHAIN="$INSTALL_DIR/gcc11"
export NVHPC_ROOT="$INSTALL_DIR/nvhpc/Linux_x86_64/26.9"
export CUDA_HOME="$NVHPC_ROOT/cuda/12.9"
export NVHPC_CUDA_HOME="$CUDA_HOME" CUDAToolkit_ROOT="$CUDA_HOME"
export CUDACXX="$CUDA_HOME/bin/nvcc"
export HPCX_HOME="$NVHPC_ROOT/comm_libs/12.9/hpcx/hpcx-2.50"
export OPAL_PREFIX="$HPCX_HOME/ompi"
export NCCL_HOME="$NVHPC_ROOT/comm_libs/12.9/nccl"
export OMPI_CC=nvc OMPI_CXX=nvc++ OMPI_FC=nvfortran
export NVCC_WRAPPER_DEFAULT_COMPILER="$OPAL_PREFIX/bin/mpic++"
unset CPATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH
export PATH="$INSTALL_DIR/bin:$INSTALL_DIR/cmake/bin:$VVM_GCC_TOOLCHAIN/bin:$CUDA_HOME/bin:$NVHPC_ROOT/compilers/bin:$OPAL_PREFIX/bin:$HPCX_HOME/ucx/bin:$PATH"
export LIBRARY_PATH="$INSTALL_DIR/lib:$INSTALL_DIR/lib64:$VVM_GCC_TOOLCHAIN/lib64:$VVM_GCC_TOOLCHAIN/lib:$CUDA_HOME/lib64:$NVHPC_ROOT/compilers/lib:$NVHPC_ROOT/math_libs/12.9/lib64:$NCCL_HOME/lib:$OPAL_PREFIX/lib:$HPCX_HOME/ucx/lib:$HPCX_HOME/ucc/lib:$HPCX_HOME/hcoll/lib"
export LD_LIBRARY_PATH="$LIBRARY_PATH"
export CMAKE_PREFIX_PATH="$INSTALL_DIR:$HPCX_HOME/ucx"
export PKG_CONFIG_PATH="$INSTALL_DIR/lib/pkgconfig:$INSTALL_DIR/lib64/pkgconfig:$HPCX_HOME/ucx/lib/pkgconfig"
```

Check that the SDK's `compilers/bin/localrc` selects GCC 11.4 and CUDA 12.9.
The wrappers should report `nvc`, `nvc++` and `nvfortran`. The GPU build
compiles the C++20 [CLEO interface](../user-guides/cleo.md#requirements)
even when a run uses P3.

```bash
source "$INSTALL_DIR/env_setup.sh"
grep -E 'GCCVERSION|DEFCUDAVERSION' "$NVHPC_ROOT/compilers/bin/localrc"
mpicc --showme:command
mpic++ --showme:command
mpifort --showme:command
nvcc -V
mpirun --version
```

### CMake 4.2.0

```bash
wget https://github.com/Kitware/CMake/releases/download/v4.2.0/cmake-4.2.0.tar.gz
tar -zxvf cmake-4.2.0.tar.gz
cd cmake-4.2.0
./configure --prefix=$INSTALL_DIR/cmake
make -j$(nproc)
make install
cd ..

export PATH=$INSTALL_DIR/cmake/bin:$PATH

```

---

## 2. I/O libraries and Kokkos

### zlib 1.3.1

```bash
wget https://zlib.net/fossils/zlib-1.3.1.tar.gz
tar -zxvf zlib-1.3.1.tar.gz
cd zlib-1.3.1
./configure --prefix=$INSTALL_DIR
make -j$(nproc)
make install
cd ..
```

### HDF5 1.14.5
Must be compiled with MPI wrappers for parallel I/O.

```bash
wget https://github.com/HDFGroup/hdf5/releases/download/hdf5_1.14.5/hdf5-1.14.5.tar.gz
tar -zxvf hdf5-1.14.5.tar.gz
cd hdf5-1.14.5
./configure --prefix=$INSTALL_DIR \
            --enable-parallel --enable-shared --enable-cxx --enable-unsupported --disable-nonstandard-feature-float16 \
            --with-zlib="$INSTALL_DIR" CC=mpicc CXX=mpic++ FC=mpifort LIBS=-lm \
            CFLAGS="--gcc-toolchain=$VVM_GCC_TOOLCHAIN -Mnobuiltin" \
            CXXFLAGS="--gcc-toolchain=$VVM_GCC_TOOLCHAIN -Mnobuiltin"
make -j$(nproc)
make install
cd ..
```

### Blosc2 2.15.2

Install Blosc2 before configuring ADIOS2. The default GPU build includes
Blosc2 support for BP5 compression.

```bash
wget https://github.com/Blosc/c-blosc2/archive/refs/tags/v2.15.2.tar.gz -O c-blosc2-2.15.2.tar.gz
tar -xzf c-blosc2-2.15.2.tar.gz
cd c-blosc2-2.15.2
cmake -S . -B build \
    -DCMAKE_INSTALL_PREFIX=$INSTALL_DIR \
    -DCMAKE_C_COMPILER=gcc -DCMAKE_INSTALL_LIBDIR=lib -DPREFER_EXTERNAL_ZLIB=ON \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_TESTS=OFF -DBUILD_FUZZERS=OFF \
    -DBUILD_BENCHMARKS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_PLUGINS=OFF
cmake --build build -j$(nproc)
cmake --install build
test -f "$INSTALL_DIR/lib/cmake/Blosc2/Blosc2Config.cmake"
cd ..
```

### NetCDF-C 4.4.1.1

!!! warning "Use serial compilers for NetCDF-C"

    Build NetCDF-C with `gcc` and `g++`, not MPI wrappers. In this stack, an
    MPI-wrapper build causes failures in the RRTMGP NetCDF reader.

```bash
wget https://github.com/Unidata/netcdf-c/archive/refs/tags/v4.4.1.1.tar.gz
tar -zxvf v4.4.1.1.tar.gz
cd netcdf-c-4.4.1.1
./configure --prefix=$INSTALL_DIR \
            --enable-netcdf-4 \
            CC=gcc CXX=g++ FC=gfortran \
            CFLAGS="-fPIC -O2 -fcommon" CXXFLAGS="-fPIC -O2" FCFLAGS="-fPIC -O2" \
            CPPFLAGS="-I$INSTALL_DIR/include -I$OPAL_PREFIX/include" \
            LDFLAGS="-L$INSTALL_DIR/lib -L$OPAL_PREFIX/lib" LIBS=-lmpi
make -j$(nproc)
make install
cd ..
```

### PnetCDF 1.14.1
PnetCDF provides parallel I/O for classic NetCDF files. This **must** be compiled with MPI wrappers.

```bash
wget https://parallel-netcdf.github.io/Release/pnetcdf-1.14.1.tar.gz
tar -zxvf pnetcdf-1.14.1.tar.gz
cd pnetcdf-1.14.1
./configure --prefix=$INSTALL_DIR \
            --with-netcdf4=$INSTALL_DIR \
            --disable-shared \
            CC=mpicc CXX=mpic++ FC=mpifort \
            CFLAGS="--gcc-toolchain=$VVM_GCC_TOOLCHAIN -Mnobuiltin -fPIC -O2" \
            CXXFLAGS="--gcc-toolchain=$VVM_GCC_TOOLCHAIN -Mnobuiltin -fPIC -O2" \
            FFLAGS="-fPIC -O2" FCFLAGS="-fPIC -O2"
make -j$(nproc)
make install
cd ..

```

### NetCDF-Fortran 4.4.1

Use `gfortran`, not `mpifort`. Modern GCC also needs
`-fallow-argument-mismatch` for this release.

```bash
wget https://github.com/Unidata/netcdf-fortran/archive/refs/tags/v4.4.1.tar.gz
tar -zxvf v4.4.1.tar.gz
cd netcdf-fortran-4.4.1
./configure --prefix="$INSTALL_DIR" --enable-shared CC=gcc FC=gfortran \
    FFLAGS="-g -O2 -fallow-argument-mismatch" FCFLAGS="-g -O2 -fallow-argument-mismatch" \
    CPPFLAGS="-I$INSTALL_DIR/include" LDFLAGS="-L$INSTALL_DIR/lib"
make -j$(nproc)
make install
cd ..

```

### Kokkos 4.7.01
Note: Replace -DKokkos_ARCH_HOPPER90=ON with the appropriate architecture flag for your GPU (e.g., AMPERE80, VOLTA70, ADA89).
```bash
wget https://github.com/kokkos/kokkos/releases/download/4.7.01/kokkos-4.7.01.tar.gz
tar -zxvf kokkos-4.7.01.tar.gz
cd kokkos-4.7.01
mkdir build && cd build
cmake .. \
    -DCMAKE_INSTALL_PREFIX=$INSTALL_DIR \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_STANDARD=17 \
    -DCMAKE_CXX_COMPILER=mpic++ -DCMAKE_INSTALL_LIBDIR=lib \
    -DCMAKE_CXX_FLAGS="--gcc-toolchain=$VVM_GCC_TOOLCHAIN -Mnobuiltin" \
    -DCUDAToolkit_ROOT="$CUDA_HOME" \
    -DKokkos_ENABLE_SERIAL=ON \
    -DKokkos_ENABLE_OPENMP=ON \
    -DKokkos_ENABLE_CUDA=ON \
    -DKokkos_ENABLE_CUDA_LAMBDA=ON \
    -DKokkos_ENABLE_IMPL_CUDA_MALLOC_ASYNC=ON \
    -DKokkos_ENABLE_CUDA_RELOCATABLE_DEVICE_CODE=ON \
    -DKokkos_ARCH_HOPPER90=ON \
    -DBUILD_SHARED_LIBS=OFF
make -j$(nproc)
make install
cd ../..

```

`Kokkos_ENABLE_IMPL_CUDA_MALLOC_ASYNC` is a Kokkos build-time option, not a
VVMex or RRTMGP option. Enable it for the CUDA dependency builds used by VVMex;
do not add it to CPU, HIP, or SYCL recipes. It makes large `CudaSpace`
allocations use CUDA's stream-ordered allocator instead of the legacy
`cudaMalloc` path. This is required on systems where the legacy path cannot
reliably access allocations crossing a 4 GiB boundary, and is suitable for the
modern CUDA toolkit and driver used by this guide.

`Kokkos_ENABLE_CUDA_RELOCATABLE_DEVICE_CODE` (RDC) is required by the CLEO
super-droplet microphysics: CLEO defines device functions in one translation
unit and calls them from another, which CUDA can only link as relocatable
device code. Kokkos supports RDC only as static libraries, hence
`BUILD_SHARED_LIBS=OFF`; Kokkos is then linked into `vvm` itself.

Verify that CUDA really was enabled and that the architecture matches your GPU:

```bash
grep -E "Kokkos_DEVICES|Kokkos_ARCH" \
     $INSTALL_DIR/lib*/cmake/Kokkos/KokkosConfigCommon.cmake
#   set(Kokkos_DEVICES OPENMP;SERIAL;CUDA)
#   set(Kokkos_ARCH HOPPER90)

ls $INSTALL_DIR/lib*/libkokkoscore.a                          # static library
grep -E "KOKKOS_ENABLE_IMPL_CUDA_MALLOC_ASYNC|KOKKOS_ENABLE_CUDA_RELOCATABLE_DEVICE_CODE" \
     $INSTALL_DIR/include/KokkosCore_config.h                 # expect both #define
```

An architecture mismatch does not fail the build. It produces a library that
either JITs every kernel at first launch — a large one-off startup cost — or
fails at launch on a device the generated code does not target. Check this
before building VVMex rather than debugging it later.

### libfabric 1.22.0
libfabric provides the OpenFabrics Interfaces used by high-performance communication transports. Build it before ADIOS2 so ADIOS2 can find it when enabling SST/RDMA-capable transports.

```bash
wget https://github.com/ofiwg/libfabric/releases/download/v1.22.0/libfabric-1.22.0.tar.bz2
tar -xjf libfabric-1.22.0.tar.bz2
cd libfabric-1.22.0
./configure --prefix=$INSTALL_DIR \
            --enable-shared \
            CC=gcc CXX=g++
make -j$(nproc)
make install
cd ..

export PKG_CONFIG_PATH=$INSTALL_DIR/lib/pkgconfig:$INSTALL_DIR/lib64/pkgconfig:$PKG_CONFIG_PATH
export LD_LIBRARY_PATH=$INSTALL_DIR/lib:$INSTALL_DIR/lib64:$LD_LIBRARY_PATH
```


## 3. ADIOS2 2.13.0

Both gaia-ntu presets use the final `v2.13.0` release. Check the source tag
before building because `bpls -V` also prints `2.13.0` for the release candidate.
The default recipe enables MPI, SST and [Blosc2](#blosc2-2152). The model
links static CUDA Kokkos and passes host buffers to ADIOS2, so leave the
ADIOS2 Kokkos and CUDA backends disabled.

```bash
git clone --branch v2.13.0 --depth 1 --recurse-submodules \
    https://github.com/ornladios/ADIOS2.git
cd ADIOS2
git describe --tags --exact-match  # v2.13.0
nvflags="--gcc-toolchain=$VVM_GCC_TOOLCHAIN -Mnobuiltin"
cmake -S . -B build -DCMAKE_INSTALL_PREFIX="$INSTALL_DIR" \
    -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
    -DCMAKE_C_COMPILER=mpicc -DCMAKE_CXX_COMPILER=mpic++ -DCMAKE_Fortran_COMPILER=mpifort \
    -DCMAKE_C_FLAGS="$nvflags" -DCMAKE_CXX_FLAGS="$nvflags" \
    -DCMAKE_Fortran_FLAGS="--gcc-toolchain=$VVM_GCC_TOOLCHAIN" \
    -DCMAKE_INSTALL_RPATH="$INSTALL_DIR/lib" -DADIOS2_USE_MPI=ON \
    -DADIOS2_USE_HDF5=ON -DHDF5_ROOT="$INSTALL_DIR" -DHDF5_PREFER_PARALLEL=ON \
    -DADIOS2_USE_Blosc2=ON -DBlosc2_DIR="$INSTALL_DIR/lib/cmake/Blosc2" \
    -DADIOS2_USE_BZip2=ON \
    -DADIOS2_USE_SST=ON -DLIBFABRIC_ROOT="$INSTALL_DIR" -DUCX_ROOT="$HPCX_HOME/ucx" \
    -DADIOS2_USE_Kokkos=OFF -DADIOS2_USE_CUDA=OFF -DADIOS2_USE_Python=OFF
cmake --build build -j 32
cmake --install build
cd ..
bpls -V
grep -E 'set\(ADIOS2_HAVE_(MPI|HDF5|SST|Blosc2|BZip2|Kokkos|CUDA) ' \
    "$INSTALL_DIR/lib/cmake/adios2/adios2-config-common.cmake"
```

Expect `TRUE` for MPI, HDF5, SST, Blosc2 and BZip2 and empty values for
Kokkos and CUDA. The NVHPC flags include `-Mnobuiltin` to avoid an unresolved
`__builtin_memcpy` when linking ADIOS2.

## Configure and build VVMex

From the root of a recursive checkout on the reference host, run:

```bash
source /data/Aaron/libs_VVMex/env_setup.sh
export VVM_ROOT="$PWD"
unset CPATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH
export NVCC_WRAPPER_DEFAULT_COMPILER="$OPAL_PREFIX/bin/mpic++"
cmake --preset gaia-ntu -DBUILD_TESTS=ON
cmake --build --preset gaia-ntu
```

The installed script sets a checkout-specific `VVM_ROOT` and global include
paths. The commands above select the current checkout and let each target
supply its own include paths. Use the same environment for CTest and launches.

On a new host, substitute your setup script and copy the `gaia-ntu` configure
preset. Set the six library prefixes to your install directory, update
`NVHPC_DIR`, `VVM_GCC_TOOLCHAIN` and `Python3_EXECUTABLE`, and point
`VVM_MPI_ROOT`, `NCCL_INCLUDE_DIR` and `NCCL_LIBRARY` at the selected
toolkit's `ompi`, `nccl/include` and `nccl/lib/libnccl.so`. Use absolute
paths. CMake resolves the MPI wrappers and package config directories.
The `gaia-ntu` build preset uses up to 200 parallel jobs. For a new configure
preset using `build/`, run `cmake --build build --parallel 200` to match it.

Expected configure output:

```text
-- Detected VVM_ROOT: /path/to/VVMex
-- VVM Precision: DOUBLE (FP64)
-- Building with NCCL support
-- MPI found: /path/to/hpcx/ompi/bin/mpic++
-- ADIOS2 has no Kokkos support -- IO server ranks stay off the GPU
```

The last two lines are the ones worth reading. `Building with Standard MPI
support` on a GPU build means `ENABLE_NCCL` was turned off, and a warning about
ADIOS2 being Kokkos-enabled means each I/O rank will occupy a GPU it never uses
(see section 3).

Confirm the binary picked up the intended stack:

```bash
grep -E "^(Kokkos_DIR|ADIOS2_DIR|MPIEXEC_EXECUTABLE|NCCL_LIBRARY|CUDAToolkit_BIN_DIR):" build/CMakeCache.txt
ldd build/vvm | grep -E 'libadios2_core|libmpi.so|libnccl|not found'
nm -D --undefined-only build/vvm | grep -c nccl     # non-zero with NCCL on
```

Kokkos is linked statically, so `Kokkos_DIR` must be **your** CUDA prefix: a
CPU Kokkos found there instead silently produces a model that never touches
the GPU.

---

## Running

Use `submit.py`; it reads the same preset that built the code, so the launcher
cannot disagree with the binary about the backend.

```bash
# Local run on specific physical GPUs
VVM_GPU_LIST=0,1,2,3 ./submit.py --local \
    -c rundata/input_configs/default_cases/advection_u.json \
    --preset gaia-ntu --compute 4 --nodes 1

# SLURM, one rank per GPU
./submit.py --preset <your-gpu-preset> \
    -c rundata/input_configs/default_cases/sea_grass_mountain.json \
    --compute 16 --nodes 1 --gpus 16 -t 24:00:00
```

The usual mapping is one MPI rank per GPU. `--gpus` covers compute ranks only —
I/O ranks are host-only and take no device. Leave `--cpus` unset so the wrapper
fills the node and pins each rank NUMA-local to its GPU; the `[GPUMap]` lines
report what it decided.

GPU builds support `HDF5`, `SST`, and `BP5`. BP5 writes directly from
compute ranks without I/O-server ranks; CUDA fields are synchronized to host
and packed before ADIOS2 sees them. See [Output](../user-guides/output.md).

---

## Tests

Install [the test dependencies](../developer-guides/ci.md) from
`tools/ci/requirements.txt` in the Python environment selected by
`Python3_EXECUTABLE`. The lock file includes the ADIOS2 2.13.0 Python reader
for both CPU and GPU tests.
Fetch the Git LFS baseline files before running regression tests.

```bash
ctest --test-dir build --output-on-failure
```

The default tier is seven bit-for-bit regression cases plus the unit tests, and
needs one GPU. Heavier tiers are opt-in at configure time:

| Tier | Needs | Enable |
|---|---|---|
| default | 1 GPU | always registered |
| bp5 | up to 4 GPUs | `-DVVM_TEST_BP5=ON` |
| physics | 1 GPU | `-DVVM_TEST_PHYSICS=ON` |
| rll | regular latitude–longitude cases | `-DVVM_TEST_RLL=ON` |
| rll-physics | RLL physics cases | `-DVVM_TEST_RLL_PHYSICS=ON` |
| multirank | 4 **physical** GPUs | `-DVVM_TEST_MULTIRANK=ON` |

Multi-rank tiers need that many real devices. Several NCCL ranks sharing one GPU
is unsupported and silently changes results, so they cannot be faked on a
smaller machine — see `tests/scripts/one_gpu_per_rank.sh`.

The BP5 tier includes exact readback, `float32` conversion, async output, and
a bit-for-bit comparison with HDF5 from the same deterministic GPU run.

GPU results are gated against `tests/baselines/` and `tests/references/`. The
CPU backend has its own data under `*_cpu/`, because the two agree only to a few
ulp. SHA-256 digests tolerate nothing by default; RCEMIP is explicitly hashed
after canonical float32 narrowing because its FP64 low bits vary across GPU
architectures even though its perturbation field is deterministic.

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `Could not find NVIDIA CPU Math Library` | `NVHPC_DIR` unset or wrong | VVMex links `libnvcpumath` unconditionally; set `NVHPC_DIR` in the preset |
| RRTMGP fails with `NetCDF: Invalid dimension ID or name` | NetCDF-C was built with the MPI wrappers | Rebuild NetCDF-C with plain `gcc`/`g++` (section 2), then rebuild PnetCDF and VVMex |
| `[Rank N] ERROR: no visible CUDA device` | `CUDA_VISIBLE_DEVICES` empty, or fewer GPUs than compute ranks | Check `--gpus` and `VVM_GPU_LIST`; the model aborts rather than silently sharing a device |
| Warning that ranks may share GPUs | `--gpus` below compute ranks per node | Request `>= ceil(compute / nodes)` |
| I/O ranks each hold ~520 MB of GPU memory | ADIOS2 was built with Kokkos, so it calls `Kokkos::initialize()` on I/O ranks | Rebuild ADIOS2 with `-DADIOS2_USE_Kokkos=OFF`, or point `ADIOS2_DIR` at a Kokkos-free prefix |
| Model runs but never uses the GPU | CMake linked a CPU Kokkos | `grep Kokkos_DIR build/CMakeCache.txt`; point `Kokkos_DIR` at the CUDA prefix and rebuild cleanly |
| RRTMGP or P3 initialization reports `cudaErrorIllegalAddress` only for large column counts or allocations above 4 GiB | The CUDA Kokkos dependency uses legacy `cudaMalloc`; some systems cannot reliably access a large allocation across a 4 GiB boundary | Rebuild the CUDA Kokkos dependency with `-DKokkos_ENABLE_IMPL_CUDA_MALLOC_ASYNC=ON`, point `Kokkos_DIR` at that installation, cleanly rebuild VVMex, and verify `Kokkos_DIR` in `build/CMakeCache.txt` |
| Compiling `VVM_cleo_process_interface.cpp` fails on C++20, or runs for over 20 minutes without finishing | CUDA 11.8 has no C++20; CUDA 12.6 (NVHPC 24.9 to 25.1) hangs on this file | Use NVHPC 25.3 or newer with CUDA 12.8 or newer, then rebuild cleanly |
| Linking `vvm` fails with `nvlink` undefined references in CLEO code | Kokkos was built without relocatable device code | Rebuild Kokkos with `-DKokkos_ENABLE_CUDA_RELOCATABLE_DEVICE_CODE=ON -DBUILD_SHARED_LIBS=OFF`, then rebuild VVMex cleanly |
| Very slow first time step, then normal | Kokkos CUDA architecture does not match the device, so kernels JIT at launch | Rebuild Kokkos with the correct `Kokkos_ARCH_*` |
| `version 'GLIBCXX_3.4.30' not found` starting `vvm` | NVHPC compiled against a newer GCC than the `libstdc++` loaded at run time | Pin GCC via `makelocalrc`, or pass `--gcc-toolchain` for **C, C++ and Fortran** |
| `undefined reference to std::ios_base_library_init()` | Same GCC mismatch, at link time | Add `--gcc-toolchain=$INSTALL_DIR/gcc11` to that library's build |
| Low GPU utilization, no error | One core per rank cannot carry the launch loop, MPI, NCCL and the driver threads | Leave `--cpus` unset; see [CPU allocation](../user-guides/job-submission.md#cpu-allocation) |
| SST run segfaults in the data-plane read handler at ~400+ writers | Known SST scaling limit on this class of system | Reduce writer count, or use direct `HDF5`/`BP5` output |

To check which GCC ABI a finished binary needs:

```bash
objdump -T build/vvm | grep -oE 'GLIBCXX_3\.4\.[0-9]+' | sort -uV | tail -1
```

GCC 11 provides up to `GLIBCXX_3.4.29`. Anything higher will not start against a
GCC 11 runtime.
