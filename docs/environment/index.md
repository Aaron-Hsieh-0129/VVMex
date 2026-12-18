# Environment installation

The standard GPU environment is the **`gaia-ntu` preset** on Ubuntu 24.04.5
LTS (x86-64), with eight NVIDIA H100 80 GB GPUs. For an existing installation
follow [Quick start](../quick-start.md#build). To reproduce the stack on another
machine, follow the [GPU installation guide](gpu.md).

## Reference GPU stack

| Component | Installed version or setting |
| --- | --- |
| GPU and driver | H100, compute capability 9.0, driver 595.71.05 |
| Build tools | GCC 11.4.0, CMake 4.2.0, Unix Makefiles |
| NVIDIA HPC SDK | 26.9, CUDA 12.9.86, NCCL 2.31.2 |
| MPI | HPC-X 2.50, Open MPI 5.0.10rc2, NVHPC compiler wrappers |
| Kokkos | 4.7.01, HOPPER90, CUDA + OpenMP + Serial, static libraries, RDC and asynchronous CUDA allocation |
| Parallel I/O | HDF5 1.14.5, NetCDF-C 4.4.1.1, NetCDF-Fortran 4.4.1, PnetCDF 1.14.1 |
| ADIOS2 | v2.13.0, shared, MPI, HDF5, SST, Blosc2 and BZip2 enabled, CUDA and Kokkos disabled |
| Transport and compression | libfabric 1.22.0, zlib 1.3.1, Blosc2 2.15.2 |
| Model and tests | Release, FP64 throughout, Python 3.14.10 at `/data/Aaron/miniconda3/bin/python3.14` |

The driver version records the reference host. The CUDA version identifies the
toolkit used for compilation. This SDK ships two toolkits and its unversioned
CUDA and NCCL links point to 13.3. Select **12.9** consistently for CUDA,
HPC-X, the math libraries and NCCL.

The project libraries share `/data/Aaron/libs_VVMex`. The host's
`env_setup.sh` sets the compiler and runtime paths. Source it before setting
`VVM_ROOT` to the checkout you intend to build. The [GPU guide](gpu.md#configure-and-build-vvmex)
shows how to check the resolved paths.

## Choose a backend

| | [GPU](gpu.md) | [CPU-only](cpu.md) |
| --- | --- | --- |
| Use when | NVIDIA GPUs are available | No GPU should be used at run time |
| Kokkos backend | CUDA | OpenMP |
| Halo exchange | NCCL | MPI |
| Build directory | `build/` | `build_cpu/` |
| Reference data | `tests/baselines/` | `tests/baselines_cpu/` |
| Main output paths | HDF5, SST, BP5 | HDF5, SST, BP5 |

The GPU stack is the production path for large simulations. The CPU-only stack
is useful for development, portability checks, and systems without accessible
GPUs. Each stack is complete; neither must be built before the other.

## Requirements shared by both guides

- **NVHPC is required.** VVMex links `libnvcpumath`, and the Noah land model
  uses `nvfortran` flags. A pure GCC/gfortran build is not currently supported.
- **GCC 11** provides the C++ standard library used by NVHPC.
- **`VVM_ROOT`** must point to the repository.
- **A machine-specific CMake preset** must describe the dependency prefixes and
  backend. `submit.py` reads the same preset when launching the model.

## Keep the stacks isolated

On gaia-ntu, both presets share the compiler, MPI and host-only ADIOS2 2.13.0.
The [CPU preset](cpu.md#cpu-builds-on-gaia-ntu) selects static OpenMP Kokkos
from `/data/Aaron/libs_VVMex/kokkos-cpu`. The GPU preset selects static CUDA
Kokkos from `/data/Aaron/libs_VVMex`.

Keep the Kokkos installations in separate prefixes. If you build shared
libraries, include only the selected backend on `LD_LIBRARY_PATH`. The loader
can silently select the wrong backend when library names match.

Typical symptoms include:

- a CPU-only test unexpectedly opening a GPU context;
- a CUDA build finding CPU Kokkos headers;
- startup or finalization failures caused by libraries from different prefixes.

The [GPU guide](gpu.md) and [CPU-only guide](cpu.md) provide copy-ready build
commands and troubleshooting checks for their respective stacks.

## After installation

Continue with the [Quick start](../quick-start.md) to configure and build VVMex.
Before a production run, read [Output](../user-guides/output.md) and select an
engine appropriate for the chosen backend.
