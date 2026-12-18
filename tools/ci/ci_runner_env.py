#!/usr/bin/env python3
"""Emit a GitHub Actions runner `.env` for one CMake preset.

A self-hosted runner started as a service does not read an interactive shell
profile, so it has none of the environment a VVMex build needs. Everything that
environment depends on is already derived from CMakePresets.json by
submit.py:setup_environment(), so this reuses that rather than keeping a second
copy of the lib/lib64 and HPC-X rules in sync with it.

    tools/ci_runner_env.py --preset blaze-cpu > /path/to/runner/.env
"""
import argparse
import importlib.util
import json
import os
import re
import shutil
import sys


def load_submit(vvm_root):
    path = os.path.join(vvm_root, "submit.py")
    spec = importlib.util.spec_from_file_location("vvm_submit", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_ALL_PRESETS = []


def preset_environment(entry, parent, source_dir):
    """Resolve the preset's environment without depending on the caller's shell."""
    raw = entry.get("environment", {})
    macro = re.compile(r"\$env\{([^}]+)\}|\$penv\{([^}]+)\}")

    def resolve(key, chain=()):
        if key in chain:
            raise ValueError(f"Preset environment reference cycle: {chain + (key,)}")
        value = raw.get(key, parent.get(key, ""))
        if value is None:
            return ""
        value = str(value).replace("${sourceDir}", source_dir)
        value = value.replace("${presetName}", entry["name"])

        def replace(match):
            if match.group(2):
                return parent.get(match.group(2), "")
            return resolve(match.group(1), chain + (key,))

        return macro.sub(replace, value)

    return {key: resolve(key) for key in raw if raw[key] is not None}


def preset_entry(vvm_root, name):
    global _ALL_PRESETS
    with open(os.path.join(vvm_root, "CMakePresets.json")) as f:
        data = json.load(f)
    _ALL_PRESETS = data.get("configurePresets", [])
    for p in _ALL_PRESETS:
        if p.get("name") == name:
            return p
    return None


def tool_dirs():
    """Directories holding the tools a build step shells out to.

    Captured from this machine rather than assumed: cmake and python are often
    in a conda prefix or a module, and the service PATH would otherwise miss
    them. git is included because actions/checkout needs it.
    """
    dirs = []
    for tool in ("cmake", "ctest", "python3", "git", "git-lfs"):
        found = shutil.which(tool)
        if found:
            d = os.path.dirname(os.path.realpath(found))
            if d not in dirs:
                dirs.append(d)
        else:
            print(f"[warning] '{tool}' not found on PATH; the runner will not "
                  f"be able to use it either.", file=sys.stderr)
    return dirs


def cuda_versions(cache):
    """Keep a versioned NVHPC MPI installation on its matching CUDA stack."""
    sdk = cache["NVHPC_DIR"]
    mpi = cache.get("VVM_MPI_ROOT", "")
    prefix = os.path.join(sdk, "comm_libs", "")
    if mpi.startswith(prefix):
        version = mpi[len(prefix):].split(os.sep)[0]
        if re.fullmatch(r"\d+\.\d+", version):
            return [version]
    root = os.path.join(sdk, "cuda")
    return sorted(os.listdir(root), reverse=True) if os.path.isdir(root) else []


def toolchain_bin_dirs(entry):
    """Executable directories of the compiler stack named by the preset.

    The MPI wrappers are only wrappers: mpic++ execs nvc++ and mpifort execs
    nvfortran, both of which live in $NVHPC_DIR/compilers/bin. Without that on
    PATH the wrappers are found, CMake identifies the compiler as "unknown",
    and the first try-compile fails with "unable to find the specified compiler
    nvc++ in your PATH". An interactive shell has this from the user's profile;
    a runner service does not.
    """
    cache = entry.get("cacheVariables", {})
    dirs = []

    def add(path):
        if path and os.path.isdir(path) and path not in dirs:
            dirs.append(path)

    cxx = cache.get("CMAKE_CXX_COMPILER", "")
    if cxx:
        add(os.path.dirname(cxx))
    if cache.get("VVM_MPI_ROOT"):
        add(os.path.join(cache["VVM_MPI_ROOT"], "bin"))

    nvhpc = cache.get("NVHPC_DIR", "")
    if nvhpc:
        add(os.path.join(nvhpc, "compilers", "bin"))
        # nvcc and friends, for a GPU preset that shells out to them.
        for version in cuda_versions(cache):
            add(os.path.join(nvhpc, "cuda", version, "bin"))

    return dirs


def toolchain_lib_dirs(entry, gpu):
    """Runtime library directories of the compiler stack named by the preset.

    submit.py deliberately does not add these -- an interactive run already has
    them from the user's shell. A runner started as a service has no shell, so
    without them the build links but nothing can load libmpi or libnvhpc at run
    time. Derived from the preset so this stays correct on a machine whose
    NVHPC lives somewhere else.
    """
    cache = entry.get("cacheVariables", {})
    dirs = []

    def add(path):
        if path and os.path.isdir(path) and path not in dirs:
            dirs.append(path)

    cxx = cache.get("CMAKE_CXX_COMPILER", "")
    mpi = cache.get("VVM_MPI_ROOT", "")
    if "/ompi/bin/" in cxx:
        mpi = os.path.dirname(os.path.dirname(cxx))
    if mpi.endswith("/ompi"):
        hpcx = os.path.dirname(mpi)
        for sub in ("ompi/lib", "ucx/lib", "ucc/lib", "hcoll/lib", "sharp/lib",
                    "nccl_rdma_sharp_plugin/lib"):
            add(os.path.join(hpcx, sub))
    if gpu and cache.get("NCCL_LIBRARY"):
        add(os.path.dirname(cache["NCCL_LIBRARY"]))

    nvhpc = cache.get("NVHPC_DIR", "")
    if nvhpc:
        add(os.path.join(nvhpc, "compilers", "lib"))
        # Not gated on `gpu`: HPC-X's OpenMPI is CUDA-aware, so even a CPU
        # build resolves libcudart.so.12 through it. Verified by running the
        # CPU binary in an environment containing only this file.
        versions = cuda_versions(cache)
        if len(versions) == 1:
            add(os.path.join(nvhpc, "math_libs", versions[0], "lib64"))
        else:
            add(os.path.join(nvhpc, "math_libs", "lib64"))
        for version in versions:
            add(os.path.join(nvhpc, "cuda", version, "lib64"))

    # The GCC runtime NVHPC binaries actually need. This is a property of the
    # machine's toolchain, not of one preset: blaze-cpu spells it out as
    # --gcc-toolchain=, blaze does not, yet both produce binaries that must load
    # that GCC's libstdc++. Letting the system libstdc++ resolve instead does
    # not fail to link or start -- it corrupts the heap, and the model aborts
    # with "double free or corruption" after writing its first output file.
    # So collect the prefix from wherever any preset declares it and apply it
    # to all of them.
    for prefix in gcc_toolchain_prefixes(entry):
        add(os.path.join(prefix, "lib64"))
        add(os.path.join(prefix, "lib"))

    return dirs


def gcc_toolchain_prefixes(entry, all_presets=None):
    """--gcc-toolchain prefixes, from this preset or any of its siblings."""
    prefixes = []

    def scan(cache):
        value = cache.get("VVM_GCC_TOOLCHAIN")
        if value and value not in prefixes:
            prefixes.append(value)
        for flag_key in ("CMAKE_CXX_FLAGS", "CMAKE_C_FLAGS", "CMAKE_Fortran_FLAGS"):
            for token in str(cache.get(flag_key, "")).split():
                if token.startswith("--gcc-toolchain="):
                    value = token.split("=", 1)[1]
                    if value not in prefixes:
                        prefixes.append(value)

    scan(entry.get("cacheVariables", {}))
    if not prefixes:
        for other in (all_presets or _ALL_PRESETS):
            scan(other.get("cacheVariables", {}))
    return prefixes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", required=True)
    ap.add_argument("--build-jobs", type=int, default=0,
                    help="compile parallelism (default: all cores)")
    ap.add_argument("--test-threads", type=int, default=0,
                    help="OMP_NUM_THREADS per rank for CPU tests "
                         "(default: half the cores, capped at 64)")
    ap.add_argument("--ctest-jobs", type=int, default=0,
                    help="CTest PROCESSORS budget (default: all cores)")
    a = ap.parse_args()

    vvm_root = os.environ.get("VVM_ROOT") or os.getcwd()
    if not os.path.isfile(os.path.join(vvm_root, "CMakePresets.json")):
        sys.exit(f"error: {vvm_root} does not look like a VVMex checkout "
                 f"(no CMakePresets.json). Export VVM_ROOT.")

    entry = preset_entry(vvm_root, a.preset)
    if entry is None:
        sys.exit(f"error: preset '{a.preset}' is not in CMakePresets.json")

    submit = load_submit(vvm_root)

    # setup_environment layers the preset's directories on top of the caller's
    # LD_LIBRARY_PATH. That is right for an interactive run and wrong here: the
    # shell that runs this setup may have a *different* backend's prefix loaded,
    # and a CPU Kokkos shares its SONAME with the CUDA one, so inheriting it
    # would hand the runner a stack that silently resolves to the wrong library.
    # Generate from the preset alone.
    scrubbed = {k: v for k, v in os.environ.items()
                if k not in ("LD_LIBRARY_PATH", "VVM_EXTRA_LD_LIBRARY_PATH")}
    saved = dict(os.environ)
    os.environ.clear()
    os.environ.update(scrubbed)
    # setup_environment prints progress to stdout; the .env goes to stdout too,
    # so keep them apart.
    stdout, sys.stdout = sys.stdout, sys.stderr
    try:
        env = submit.setup_environment(a.preset)
    finally:
        sys.stdout = stdout
        os.environ.clear()
        os.environ.update(saved)

    # A runner prepares a clean build. An existing local CMakeCache must not
    # override the preset's dependency paths when generating its environment.
    dependency_dirs = []
    for key in ("ADIOS2_DIR", "Kokkos_DIR", "HDF5_DIR", "NETCDF_C_DIR",
                "NETCDF_Fortran_DIR", "PNETCDF_DIR"):
        value = entry.get("cacheVariables", {}).get(key)
        if value:
            submit._append_lib_dirs(dependency_dirs, key, str(value))
    if dependency_dirs:
        env["VVM_EXTRA_LD_LIBRARY_PATH"] = os.pathsep.join(dependency_dirs)
        env["LD_LIBRARY_PATH"] = env["VVM_EXTRA_LD_LIBRARY_PATH"]

    explicit_env = preset_environment(entry, scrubbed, vvm_root)
    env.update(explicit_env)
    for key, value in entry.get("environment", {}).items():
        if value is None:
            env.pop(key, None)

    cores = os.cpu_count() or 8
    build_jobs = a.build_jobs or cores
    ctest_jobs = a.ctest_jobs or cores
    # Half the cores, capped at 64. The cap is measured, not arbitrary: on a
    # 224-core host the default tier takes 211 s at 64 threads per rank and
    # 311 s at 56, because CTest packs whole tests side by side and 64 lands
    # better on the core topology. More threads per rank is not automatically
    # better -- the default cases are 32x32x33 grids, so past this point a test
    # only takes cores away from the test that would have run beside it.
    test_threads = a.test_threads or min(64, max(4, cores // 2))

    cache = entry.get("cacheVariables", {})
    gpu = str(cache.get("VVM_ENABLE_GPU", "ON")).upper() != "OFF"
    binary_dir = entry.get("binaryDir", "${sourceDir}/build")
    binary_dir = binary_dir.replace("${sourceDir}/", "").replace("${sourceDir}", ".")

    # PATH: the preset's MPI bin first (setup_environment puts it there), then
    # this machine's tool directories, then a minimal system base. The caller's
    # full interactive PATH is deliberately not carried over -- it would pin the
    # runner to whatever happened to be loaded when this ran.
    path_parts = []
    compiler_paths = (explicit_env["PATH"].split(os.pathsep)
                      if "PATH" in explicit_env else toolchain_bin_dirs(entry))
    for d in compiler_paths:
        if d not in path_parts:
            path_parts.append(d)
    for d in env.get("PATH", "").split(os.pathsep):
        if d and "/ompi/bin" in d and d not in path_parts:
            path_parts.append(d)
    for d in tool_dirs():
        if d not in path_parts:
            path_parts.append(d)
    for d in ("/usr/local/bin", "/usr/bin", "/bin"):
        if d not in path_parts:
            path_parts.append(d)

    lines = [
        f"# Generated by tools/ci_runner_env.py for preset '{a.preset}'.",
        f"# Regenerate after changing CMakePresets.json or moving the TPLs.",
        f"VVM_CI_PRESET={a.preset}",
        f"VVM_CI_BUILD_DIR={binary_dir}",
        f"VVM_CI_BACKEND={'gpu' if gpu else 'cpu'}",
        f"VVM_CI_BUILD_JOBS={build_jobs}",
        f"VVM_CI_CTEST_JOBS={ctest_jobs}",
        f"VVM_CI_TEST_THREADS={test_threads}",
        f"PATH={os.pathsep.join(path_parts)}",
        # The runner is a vendored .NET application and probes for ICU at
        # startup. LD_LIBRARY_PATH below points at the scientific stack, which
        # can carry an ICU of a different version than the system one, and .NET
        # then refuses to start with "Couldn't find a valid ICU package" -- the
        # runner service would fail before ever picking up a job. Invariant
        # globalization sidesteps the probe; the runner needs no locale support.
        "DOTNET_SYSTEM_GLOBALIZATION_INVARIANT=1",
    ]
    # This runner runs all ranks on one node. HPC-X otherwise initializes
    # CUDA even for CPU-only tests, contending with GPU builds and simulations.
    if a.preset == "gaia-ntu-cpu":
        lines.extend([
            "OMPI_MCA_pml=ob1",
            "OMPI_MCA_btl=self,sm",
            "OMPI_MCA_osc=^ucx",
            "OMPI_MCA_coll=^hcoll,ucc",
            "OMPI_MCA_accelerator=null",
        ])
    for key in ("PYTHONPATH", "LD_LIBRARY_PATH", "VVM_EXTRA_LD_LIBRARY_PATH", "HPCX_HOME",
                "LIBRARY_PATH", "CMAKE_PREFIX_PATH", "PKG_CONFIG_PATH",
                "INSTALL_DIR", "NVHPC_ROOT", "CUDA_HOME", "CUDA_ROOT",
                "NVHPC_CUDA_HOME", "OPAL_PREFIX", "NVLOCALRC",
                "OMPI_CC", "OMPI_CXX", "OMPI_FC", "NVCC_WRAPPER_DEFAULT_COMPILER"):
        value = env.get(key)
        if not value:
            continue
        if key.endswith("PATH"):
            parts = value.split(os.pathsep)
            if key == "LD_LIBRARY_PATH" and key not in explicit_env:
                # Preset TPLs stay in front -- CPU and CUDA Kokkos share a
                # SONAME, so whichever comes first is the one that loads.
                parts = parts + toolchain_lib_dirs(entry, gpu)
            seen, kept = set(), []
            for d in parts:
                if d and d not in seen:
                    seen.add(d)
                    kept.append(d)
            value = os.pathsep.join(kept)
        lines.append(f"{key}={value}")

    print("\n".join(lines))
    print(f"[ok] preset '{a.preset}' -> {binary_dir}, backend "
          f"{'GPU' if gpu else 'CPU'}, {cores} cores detected", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
