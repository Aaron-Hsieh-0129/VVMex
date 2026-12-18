# Quick start

Use this guide when the dependency stack is already installed or when you need
the shortest path from a fresh clone to a small run. If the dependencies are not
available yet, begin with the [environment guide](environment/index.md).

## First-run workflow

1. Clone the repository.
2. Select or create a machine entry in `CMakePresets.json`.
3. Configure and build the matching GPU or CPU preset.
4. Copy a case from `rundata/input_configs/default_cases/`.
5. Launch it with `submit.py`.

The sections below provide the commands for each step.

## Requirements

Use the [reference GPU stack](environment/index.md#reference-gpu-stack) for
the H100 build. NVHPC supplies the compilers for both backends, including
Noah Fortran. GCC supplies the C++ standard library. GPU builds also compile
the C++20 CLEO interface and need static CUDA Kokkos with relocatable device
code. See the [GPU](environment/gpu.md) and [CPU](environment/cpu.md) recipes
for the respective MPI and I/O libraries.

## Build

### 1. Clone the repository

```bash
git clone --recursive https://github.com/Aaron-Hsieh-0129/VVMex.git
cd VVMex
```

### 2. Environment setup

On the reference GPU host, run these commands from the repository root in
each new shell. The installed script sets `VVM_ROOT` to the original checkout,
so set it again **after** sourcing the script.

```bash
source /data/Aaron/libs_VVMex/env_setup.sh
export VVM_ROOT="$PWD"
unset CPATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH
export NVCC_WRAPPER_DEFAULT_COMPILER="$OPAL_PREFIX/bin/mpic++"
cmake --list-presets
```

On a different host, load your [GPU](environment/gpu.md#environment-setup-script)
or [CPU](environment/cpu.md) environment, then set `VVM_ROOT` to the absolute
path of your checkout. The launcher detects the repository from `submit.py`.

### 3. Configure CMake presets

Use `gaia-ntu` directly on the reference host. For a new machine, copy a matching
entry in `CMakePresets.json` and change its name and paths. A preset
names where things are installed, one variable per dependency, and CMake derives
the rest:

| Variable | Value |
|---|---|
| `NVHPC_DIR` | version directory containing `compilers/`, `cuda/` and `comm_libs/` |
| `VVM_GCC_TOOLCHAIN` | GCC prefix used to build the libraries |
| `VVM_MPI_ROOT` | explicit MPI prefix when the SDK contains multiple stacks |
| `NCCL_INCLUDE_DIR`, `NCCL_LIBRARY` | directory containing `nccl.h` and full path to `libnccl.so` for the selected toolkit |
| `Python3_EXECUTABLE` | Python interpreter for CTest |
| `HDF5_DIR` | HDF5 install prefix |
| `NETCDF_C_DIR` | NetCDF-C install prefix |
| `NETCDF_Fortran_DIR` | NetCDF-Fortran install prefix |
| `PNETCDF_DIR` | PnetCDF install prefix |
| `Kokkos_DIR` | Kokkos install prefix |
| `ADIOS2_DIR` | ADIOS2 install prefix |

The six library entries from `HDF5_DIR` through `ADIOS2_DIR` can share one
install prefix. `Kokkos_DIR` and `ADIOS2_DIR` also accept the `lib/cmake/<pkg>` directory
that `find_package()` normally wants, if you prefer to be specific.

The MPI wrappers are found under `NVHPC_DIR`, at `comm_libs/*/hpcx/hpcx-*/ompi/bin`;
set `VVM_MPI_ROOT` when MPI lives outside the NVHPC tree. `VVM_GCC_TOOLCHAIN` is
optional and adds `--gcc-toolchain=` to all three languages. Setting
`CMAKE_CXX_COMPILER` and friends explicitly still overrides everything.

### 4. Configure and compile

```bash
cmake --preset gaia-ntu -DBUILD_TESTS=ON
cmake --build --preset gaia-ntu
./build/vvm --help
```

The `gaia-ntu` build preset uses up to 200 parallel jobs. For a
[CPU-only build on gaia-ntu](environment/cpu.md#cpu-builds-on-gaia-ntu), use
`cmake --preset gaia-ntu-cpu -DBUILD_TESTS=ON` and
`cmake --build --preset gaia-ntu-cpu`. For configure-only presets, use
`cmake --build` with the preset's `binaryDir`.

The main binary is **`vvm`** in the preset's `binaryDir` (`RUNTIME_OUTPUT_DIRECTORY` is the build root), so `build/vvm` for GPU presets and `build_cpu/vvm` for CPU-only ones. `submit.py` reads the same preset and picks the matching binary, so a CPU build is never handed a GPU mapping.

## Configure a run

1. Choose a sample from **`rundata/input_configs/default_cases/`**. These JSON files are the recommended starting points for runnable VVMex examples.

2. Set **`output.output_dir`** to a directory you can write.

3. Check **`initial_conditions.source_file`**. Default cases point at profiles under `rundata/initial_conditions/profiles/default_cases/`.

4. Check **`netcdf_reader.source_file`**. Default cases point at spatial NetCDF inputs under `rundata/initial_conditions/spatial/default_cases/`. These NetCDF files can be regenerated with `tools/generate_init_nc.py`.

5. Optional: pass a different config path as the **first non-option argument**:

   ```bash
   ./submit.py --local --preset <your_preset_name> -c /path/to/my_config.json --compute 1
   ```

Full key reference: [Model configuration](user-guides/configuration.md).

## Run

Use `submit.py` from the project root. It safely handles SLURM resource allocation, local execution, MPI task counts, GPU assignment, directory creation, and asynchronous I/O task separation.

**Recommended for all normal runs:** Direct `mpirun` commands are advanced/debugging commands. Use `submit.py` for performance runs because CPU/GPU assignment and I/O-rank allocation strongly affect speed.

Two things decide what a run command looks like, and they are set in two different places:

| Decides | Set by | Effect on the command |
| --- | --- | --- |
| **Backend** — GPU or CPU | `--preset` (the preset's `VVM_ENABLE_GPU`) | GPU runs use `--gpus` / `VVM_GPU_LIST`; CPU runs use `--cpus` / `--omp-threads` and ignore `--gpus` |
| **Output engine** — `HDF5`, `SST`, `BP5` | `output.engine` in the case JSON | `SST` needs I/O ranks (`--io`); `HDF5` and `BP5` reject a nonzero `--io` |

So pick the section below that matches your build, then the engine row that matches your JSON. Engine trade-offs are in [Output](user-guides/output.md).

### Interactive setup (either backend)

```bash
./submit.py
```

If you do not know which inputs to provide, run `./submit.py` with no arguments. The interactive phase detects your presets, reads the configured output engine, prompts for the required values step by step, and prints an equivalent command-line invocation at the end so you can reuse it for future runs.

### Run on GPU

Use `gaia-ntu` on the reference host. One MPI compute rank per GPU is the normal mapping. `--gpus` is GPUs **per node** and covers compute ranks only — I/O ranks are host-only. Omit it and the wrapper infers `ceil(compute / nodes)`.

| `output.engine` | I/O ranks | Extra flags | Behaviour |
| --- | --- | --- | --- |
| `HDF5` | none | *(none)* | One `.h5` file per output time, written synchronously by the compute ranks. Restart-capable; best for small runs and reference output. |
| `SST` | required | `--io N`, optionally `--io-cpus` | Compute ranks stream to dedicated host-only I/O ranks that write HDF5. Omit `--io` and the wrapper sets it for you. Production path on GPU. |
| `BP5` | none (`--io` rejected) | *(none)* | Compute ranks write one multi-step `.bp` dataset directly. Fields are host-staged from device memory. Restartable from any step. |

```bash
# HDF5 -- first local run on one GPU
./submit.py --local --preset gaia-ntu \
  -c ./rundata/input_configs/default_cases/advection_u.json \
  --compute 1

# HDF5 -- local run pinned to specific physical GPU IDs
VVM_GPU_LIST=0,1,2,3,4,5,6,7 ./submit.py --local --preset gaia-ntu \
  -c ./rundata/input_configs/default_cases/taiwanvvm_2048.json \
  --compute 8 --nodes 1

# HDF5 -- SLURM, 16 compute ranks on 1 node
./submit.py --preset <your_preset_name> \
  -c ./rundata/input_configs/default_cases/sea_grass_mountain.json \
  --compute 16 --nodes 1 --gpus 16 -t 24:00:00

# SST -- SLURM, 4 compute + 1 I/O rank per node; --io may be omitted
./submit.py --preset <your_preset_name> \
  -c ./rundata/input_configs/default_cases/sea_grass_mountain.json \
  --compute 16 --io 4 --nodes 4 --gpus 4 --io-cpus 1 -t 24:00:00

# BP5 -- SLURM, 8 compute ranks on 1 node, no I/O ranks
./submit.py --preset gaia-ntu -c <case>.json \
  --compute 8 --nodes 1 --gpus 8 -t 04:00:00
```

`VVM_GPU_LIST` selects physical GPU IDs for **local** runs; `--gpus` is the per-node count the wrapper requests from SLURM. They are not interchangeable.

### Run on CPU

CPU-only presets include `blaze-cpu`, `f1-cpu` and `gaia-ntu-cpu`. Kokkos runs on OpenMP, standard MPI replaces NCCL, and no device is touched at run time. `--gpus` is ignored with an `[Info]` message and no GPUs are requested from SLURM, so the job does not queue for resources it will never use. Instead, size the run with ranks x threads: `--cpus` is cores per rank and `--omp-threads` sets the OpenMP team when you want it smaller than the core count.

| `output.engine` | I/O ranks | Extra flags | Behaviour |
| --- | --- | --- | --- |
| `HDF5` | none | *(none)* | Same synchronous one-file-per-step path as GPU. Restart-capable; the reference output BP5 is validated against. |
| `SST` | required | `--io N`, optionally `--io-cpus` | Supported, but the extra ranks buy less here than on GPU since there is no device to keep busy. |
| `BP5` | none (`--io` rejected) | *(none)* | Validated CPU production path — one multi-step `.bp` dataset, no I/O ranks, no SST transport. |

```bash
# HDF5 -- local test run without SLURM, 4 ranks
./submit.py --local --preset blaze-cpu \
  -c ./rundata/input_configs/default_cases/advection_u.json \
  --compute 4

# BP5 -- SLURM, 1024 ranks on 20 nodes, 2 OpenMP threads each
./submit.py --preset f1-cpu -c <case>.json \
  --compute 1024 --nodes 20 --cpus 2 --omp-threads 2 \
  --partition ct2k --account <account> -t 64:00:00

# SST -- SLURM, 16 compute + 4 I/O ranks
./submit.py --preset f1-cpu -c <case>.json \
  --compute 16 --io 4 --nodes 4 --io-cpus 1 -t 24:00:00
```

More detail on rank and core sizing: [Job submission](user-guides/job-submission.md).

### A note on `--cpus`

Most commands above do not pass `--cpus`, and that is the recommended way to run
them. Left unset, the wrapper sizes it to fill the node and then pins each rank
to its own cores, with compute ranks placed on the NUMA node of their GPU.

`--cpus` maps to `--cpus-per-task`, so it decides how much of the node the job
holds: `--cpus x tasks per node`. Passing a small value such as `--cpus 1` is
valid but under-allocates badly on a many-core node -- one core per rank has to
carry the CUDA launch loop, MPI, NCCL and the driver threads at once, which
starves the GPU without producing any error. On a CPU run the same flag is what
sets the OpenMP team size, so it is normally given deliberately together with
`--omp-threads`. See
[CPU allocation](user-guides/job-submission.md#cpu-allocation).

## Direct MPI (advanced)

Manual MPI is useful for small debug sessions after the environment has already been prepared. It bypasses the wrapper's resource checks, so verify rank placement, GPU visibility, CPU binding, and OpenMP settings yourself.

```bash
mpirun -np 1 ./build/vvm ./rundata/input_configs/default_cases/advection_u.json
```

The configuration path is required — there is no default. Run `./build/vvm` with no
arguments (or `--help`) and it prints a short tutorial covering the first run, the
`--io-tasks` flag and where to read more; it does so without starting MPI.

### Asynchronous I/O (optional)

Reserve ranks for dedicated I/O servers that consume an ADIOS2 **SST** stream and write HDF5 (`output.engine` must be `SST`):

```bash
# 1 simulation rank + 1 I/O rank
mpirun -np 2 ./build/vvm ./rundata/input_configs/default_cases/advection_u.json --io-tasks 1

# 2 simulation ranks + 2 I/O ranks
mpirun -np 4 ./build/vvm ./rundata/input_configs/default_cases/advection_u.json --io-tasks 2
```

Details: [Output](user-guides/output.md).

## Documentation site

To preview this documentation locally (requires [MkDocs](https://www.mkdocs.org/) and the [Material theme](https://squidfunk.github.io/mkdocs-material/)):

```bash
pip install -r requirements-docs.txt
mkdocs serve
```

Use `requirements-docs.txt` so your local MkDocs/Material versions match GitHub Actions. Then open the served URL in your browser.
