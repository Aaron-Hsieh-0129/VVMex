#!/usr/bin/env python3
"""Exercise cloud number inputs, the RLL wall and a step-zero HDF5 restart."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import h5py
import numpy as np
from scipy.io import netcdf_file

from mpi_test_launcher import mpi_bind_args


ROOT = Path(__file__).resolve().parents[2]
NX, NY, NZ = 32, 16, 12


def write_input(path):
    k, j, i = np.indices((NZ, NY, NX))
    with netcdf_file(path, "w") as source:
        for dim, size in (("nx", NX), ("ny", NY), ("nz", NZ)):
            source.createDimension(dim, size)
        source.createVariable("thbar", "d", ("nz",))[:] = 288.0 + 3 * np.arange(NZ)
        source.createVariable("qvbar", "d", ("nz",))[:] = 0.001
        source.createVariable("topo", "d", ("ny", "nx"))[:] = 0
        source.variables["topo"].units = "grid"
        fields = {
            "th": 288.0 + 3 * k + 0.1 * np.cos(2 * np.pi * i / NX),
            "qv": 0.001, "u": 10.0 + 4 * k + j / NY,
            "v": (1 + k) * np.sin(np.pi * (j + 1) / NY), "w": 0.0,
            "qc": 1.e-5, "qi": np.where(i % 2, 1.e-4, 1.e-7),
            "nc": 123456., "ni": 12345.,
        }
        for name, values in fields.items():
            source.createVariable(name, "d", ("nz", "ny", "nx"))[:] = values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--wrapper", default="")
    parser.add_argument("--launcher", default="mpiexec")
    parser.add_argument("--ranks", type=int, default=1)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="spatial-", dir=args.work.resolve()))
    write_input(work / "input.nc")
    config = json.loads((ROOT / "tests/configs/rll_mountain.json").read_text())
    config["grid"]["horizontal"].update(nx=NX, ny=NY)
    config["grid"]["vertical"]["nz"] = NZ
    config["simulation"].update(dt_s=1., output_interval_s=1.)
    config["initial_conditions"] = {"format": "netcdf", "rll_mountain": {"terrain_source": "netcdf"}}
    fields = {"1d": ["thbar", "qvbar"], "2d": ["topo"]}
    config["netcdf_reader"] = {"source_file": str(work / "input.nc"), "variables_to_read": fields}
    config["physics"] = {"p3": {"enable_p3": True, "max_total_ni": 40000.},
                         "turbulence": {"enable_turbulence": True, "minimum_diffusivity_m2_s": 10.}}
    variables = config["dynamics"]["prognostic_variables"]
    for name in "th qv qc qi qr qm nc ni nr bm".split():
        variables[name] = {"tendency_terms": {"advection": variables["xi"]["tendency_terms"]["advection"]}}
    config["dynamics"]["solver"].update(WRXMU=2 / (2 * np.pi / NX)**2, predict_top_angular_momentum=True)
    config["output"].update(precision="float64", restart_capable=True, output_initial_step=True,
                            fields_to_output="u v w th xi eta zeta qc qi nc ni pbar pibar RKM RKH R_eta R_zeta".split())

    def run(tag, supplied, steps, restart=None):
        fields["3d"] = ["th", "qv", "u", "v", "w", "qc", "qi", *supplied]
        config["simulation"]["total_time_s"] = steps
        config["output"]["output_dir"] = str(work / tag)
        if restart:
            config["restart"] = {"enable": True, "source_file": str(restart)}
        else:
            config.pop("restart", None)
        path = work / f"{tag}.json"
        path.write_text(json.dumps(config, indent=2))
        cmd = [args.launcher, *mpi_bind_args(), "-n", str(args.ranks)]
        if args.wrapper:
            cmd.append(args.wrapper)
        cmd += [str(args.executable.resolve()), str(path)]
        log = work / f"{tag}.log"
        with log.open("w") as stream:
            result = subprocess.run(cmd, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, timeout=90)
        assert result.returncode == 0, f"{tag} failed, see {log}"
        snapshots = sorted((work / tag).glob("*.h5"))
        assert len(snapshots) == steps + 1, f"Missing {tag} snapshots, see {log}"
        return snapshots

    for supplied in ([], ["nc"], ["ni"]):
        files = run("cold" + "".join(supplied), supplied, 0)
        with h5py.File(files[0]) as f:
            a = f["Step0"]
            expected_nc = 123456. if "nc" in supplied else a["qc"][:] / 4.1887902e-12
            temperature = a["th"][:] * a["pibar"][:].reshape(NZ, 1, 1)
            cap = 40000. * 287.04 * temperature / a["pbar"][:].reshape(NZ, 1, 1)
            expected_ni = 12345. if "ni" in supplied else np.minimum(cap, a["qi"][:] / 4.8014008e-10)
            np.testing.assert_allclose(a["nc"][:], expected_nc, rtol=1.e-6)
            np.testing.assert_allclose(a["ni"][:], expected_ni, rtol=1.e-6)

    # The checkpoint supplies both number fields, even with neither in the spatial list.
    files = run("both", ["nc", "ni"], 1)
    resumed = run("restart", [], 1, files[0])
    geometry = config["grid"]["horizontal"]["geometry"]
    south, north = np.deg2rad(geometry["latitude_bounds_deg"])
    dy = (north - south) / NY
    # Discrete curl for a mirrored angular velocity at the north Z face.
    factor = 2 * np.sin(north) * np.sin(dy) / (
        dy * geometry["earth_radius_m"] * np.cos(north - dy / 2))
    for initial in (files[0], resumed[0]):
        with h5py.File(initial) as f:
            np.testing.assert_array_equal(f["Step0/nc"][:], 123456.)
            np.testing.assert_array_equal(f["Step0/ni"][:], 12345.)
            np.testing.assert_allclose(f["Step0/zeta"][:, -1], factor * f["Step0/u"][:, -1],
                                       rtol=1.e-10, atol=1.e-13)
    with h5py.File(files[1]) as whole, h5py.File(resumed[1]) as restart:
        a, b = whole["Step0"], restart["Step0"]
        np.testing.assert_array_equal(a["xi"][:, -1, :], 0.)
        np.testing.assert_array_equal(a["restart/xi_con"][:, -1, :], 0.)
        np.testing.assert_array_equal(a["R_eta"][-1], 0.)
        np.testing.assert_array_equal(a["v"][:, -1], 0.)
        np.testing.assert_allclose(a["R_zeta"][:, -1], 0., atol=1.e-13)
        np.testing.assert_allclose(a["zeta"][:, -1], factor * a["u"][:, -1],
                                   rtol=1.e-10, atol=1.e-13)
        # In this stable cloud-top fixture stale theta halos trigger spurious mixing.
        for name in ("RKM", "RKH"):
            np.testing.assert_array_equal(a[name][-1], config["physics"]["turbulence"]["minimum_diffusivity_m2_s"])
        for name in "u v w th xi eta zeta nc ni qi RKM RKH R_eta R_zeta".split():
            assert np.isfinite(a[name][:]).all(), name
            np.testing.assert_allclose(b[name][:], a[name][:], rtol=1.e-10, atol=1.e-13, err_msg=name)
    sponge = {"enable": False, "vertical_velocity_profile": "implicit_momentum",
              "horizontal_cfl_limit": True, "vertical_cfl_limit": True}
    config["dynamics"]["forcings"] = {"sponge_layer": sponge}
    disabled = run("disabled_sponge", ["nc", "ni"], 1)
    with h5py.File(files[1]) as original, h5py.File(disabled[1]) as inactive:
        for name in "u v w th xi eta zeta RKM RKH".split():
            np.testing.assert_allclose(inactive["Step0"][name][:], original["Step0"][name][:],
                                       rtol=1.e-10, atol=1.e-13, err_msg=name)

    sponge.clear()
    config["simulation"]["variable_dt"] = {"enable": True, "cfl_target": 4.e-5,
                                            "max_step_increase_pct": 5}
    variable = run("variable_dt", ["nc", "ni"], 1)
    sponge.update(enable=False, vertical_velocity_profile="implicit_w")
    disabled = run("variable_dt_disabled_sponge", ["nc", "ni"], 1)
    with h5py.File(variable[1]) as original, h5py.File(disabled[1]) as inactive:
        assert original["Step0/model_step"][()] > 1
        for name in "model_step u v w th xi eta zeta".split():
            np.testing.assert_allclose(inactive["Step0"][name][()], original["Step0"][name][()],
                                       rtol=1.e-10, atol=1.e-13, err_msg=name)
    sponge.update(enable=True, vertical_velocity_profile="none", profile="exponential",
                  sponge_layer_base=6000., damp_vort=False, theta_mean_timescale_s=10.)
    adaptive = run("theta_adaptive", ["nc", "ni"], 1)
    del config["simulation"]["variable_dt"]
    config["simulation"]["dt_s"] = 0.5
    fixed = run("theta_fixed", ["nc", "ni"], 1)
    with h5py.File(adaptive[1]) as a, h5py.File(fixed[1]) as b:
        assert a["Step0/model_step"][()] == 2
        for name in ("th", "sponge_theta_mean"):
            np.testing.assert_allclose(a["Step0"][name][:], b["Step0"][name][:],
                                       rtol=1.e-10, atol=1.e-13, err_msg=name)
    config["simulation"]["dt_s"] = 1.
    sponge.clear()

    sponge.update(enable=True, vertical_velocity_profile="implicit_w", profile="exponential",
                  sponge_layer_base=6000., damp_vort=False, damp_horizontal_vort=False,
                  damp_thermo=False)
    damped = run("implicit_w", ["nc", "ni"], 1)
    with h5py.File(files[1]) as original, h5py.File(damped[1]) as active:
        w = active["Step0/w"][:]
        assert np.isfinite(w).all()
        assert np.any(w != original["Step0/w"][:])
        np.testing.assert_array_equal(w[-1], 0.)
    print(f"PASS RLL spatial P3 initialization, restart and sponge selection, ranks={args.ranks}")


if __name__ == "__main__":
    main()
