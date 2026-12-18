"""Check sponge rates and the Cartesian top vorticity after one step."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import h5py
import numpy as np

from mpi_test_launcher import mpi_bind_args


ROOT = Path(__file__).resolve().parents[2]


def run(args, profile):
    config = json.loads((ROOT / "tests/configs/advection_u.json").read_text())
    config["simulation"].update(total_time_s=1, output_interval_s=1)
    config["grid"].update(nz=33, dz=500.0, dz1=500.0)
    sponge = config["dynamics"]["forcings"]["sponge_layer"]
    # Put the base on a vorticity face between two thermodynamic levels.
    sponge.update(enable=True, damp_thermo=True, damp_vort=True, sponge_layer_base=13000.0,
                  inv_CRAD=60.0, base_timescale_s=960.0)
    if profile is None:
        sponge.pop("profile", None)
    else:
        sponge["profile"] = profile

    with tempfile.TemporaryDirectory(dir=args.work) as work:
        config["output"].update(output_dir=work, fields_to_output=[
            "CGR_thermo", "CGR_vort", "xi", "eta", "zeta"])
        path = Path(work) / "config.json"
        path.write_text(json.dumps(config))
        command = [args.launcher, *mpi_bind_args(), "-n", "1"]
        if args.wrapper:
            command.append(args.wrapper)
        subprocess.run([*command, args.executable, path], cwd=ROOT, check=True)
        with h5py.File(Path(work) / "vvm_output_000000.h5") as output:
            rates = [output["Step0"][field][:] for field in ("CGR_thermo", "CGR_vort")]
            initial = output["Step0/zeta"][-1].sum(dtype=np.float64)
        with h5py.File(Path(work) / "vvm_output_000001.h5") as output:
            for field in ("xi", "eta"):
                np.testing.assert_array_equal(output["Step0"][field][-1], 0)
            # Periodic advection preserves the sum. Only the sponge changes it.
            assert initial > 0
            expected = initial * (1 - config["simulation"]["dt_s"] / sponge["inv_CRAD"])
            final = output["Step0/zeta"][-1].sum(dtype=np.float64)
            np.testing.assert_allclose(final, expected, rtol=1e-6)
        return rates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--wrapper", default="")
    parser.add_argument("--launcher", default="mpiexec")
    args = parser.parse_args()
    args.executable = args.executable.resolve()
    args.work = args.work.resolve()
    args.work.mkdir(parents=True, exist_ok=True)

    default = run(args, None)
    linear = run(args, "linear")
    exponential = run(args, "exponential")
    # The original ramp uses 12750 and 16250 m for both fields. The
    # exponential profile spans the requested base to the lid at 16500 m.
    for i, offset in enumerate((250.0, 500.0)):
        z = np.arange(33) * 500.0 + offset
        active = z >= 13000.0
        expected_linear = np.where(active, (z - 12750.0) / 3500.0 / 60.0, 0.0)
        expected_exp = np.where(active, 16.0 ** ((z - 13000.0) / 3500.0) / 960.0, 0.0)
        rtol = 32 * np.finfo(linear[i].dtype).eps
        np.testing.assert_array_equal(default[i], linear[i])
        np.testing.assert_allclose(linear[i], expected_linear, rtol=rtol)
        np.testing.assert_allclose(exponential[i], expected_exp, rtol=rtol)


if __name__ == "__main__":
    main()
