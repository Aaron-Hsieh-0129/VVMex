#!/usr/bin/env python3
"""Exercise cloud number inputs, the RLL wall and a step-zero HDF5 restart."""
import argparse
from copy import deepcopy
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


def write_input(path, omit=()):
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
            if name not in omit:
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
                         "turbulence": {"enable_turbulence": True, "minimum_diffusivity_m2_s": 10.,
                                        "minimum_vertical_diffusivity_m2_s": 1.}}
    variables = config["dynamics"]["prognostic_variables"]
    for name in "th qv qc qi qr qm nc ni nr bm".split():
        variables[name] = {"tendency_terms": {"advection": variables["xi"]["tendency_terms"]["advection"]}}
    config["dynamics"]["solver"].update(WRXMU=2 / (2 * np.pi / NX)**2, predict_top_angular_momentum=True)
    config["output"].update(precision="float64", restart_capable=True, output_initial_step=True,
                            fields_to_output="u v w th qv topo xi eta zeta qc qi nc ni pbar pibar RKM RKH RKZ RKQ R_eta R_zeta".split())

    def run(tag, supplied, steps, restart=None, previous_dt=None, typed_file=None):
        fields["3d"] = ["th", "qv", "u", "v", "w", "qc", "qi", *supplied]
        config["simulation"]["total_time_s"] = steps
        config["output"]["output_dir"] = str(work / tag)
        start = 0
        if restart:
            with h5py.File(restart) as checkpoint:
                start = int(checkpoint["Step0/model_time_s"][()])
            config["restart"] = {"enable": True, "source_file": str(restart)}
            if previous_dt is not None:
                config["restart"]["previous_dt_s"] = previous_dt
        else:
            config.pop("restart", None)
        path = work / f"{tag}.json"
        case = deepcopy(config)
        if typed_file:
            del case["simulation"]["idealized_test"]
            del case["netcdf_reader"]
            case["initial_conditions"] = {"type": "spatial", "source_file": str(typed_file)}
            if "surface_process" in config["physics"]:
                case["initial_conditions"]["Tg_source"] = "atmosphere"
        path.write_text(json.dumps(case, indent=2))
        cmd = [args.launcher, *mpi_bind_args(), "-n", str(args.ranks)]
        if args.wrapper:
            cmd.append(args.wrapper)
        cmd += [str(args.executable.resolve()), str(path)]
        log = work / f"{tag}.log"
        with log.open("w") as stream:
            result = subprocess.run(cmd, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, timeout=90)
        assert result.returncode == 0, f"{tag} failed, see {log}"
        snapshots = sorted((work / tag).glob("*.h5"))
        assert len(snapshots) == steps - start + 1, f"Missing {tag} snapshots, see {log}"
        return snapshots

    def compare(legacy, typed):
        assert len(legacy) == len(typed)
        for left, right in zip(legacy, typed):
            with h5py.File(left) as a, h5py.File(right) as b:
                for name in config["output"]["fields_to_output"] + ["model_step", "model_time_s"]:
                    np.testing.assert_array_equal(a["Step0"][name][()], b["Step0"][name][()],
                                                  err_msg=f"{right} {name}")

    # In a resting column, cloud settling through the lowest air face must
    # appear in surface precipitation, including above elevated terrain.
    base = config
    config = deepcopy(base)
    del config["physics"]["turbulence"]
    config["output"]["fields_to_output"] = (
        "th qv qc qr qi pbar pibar precip_liq_surf_flux precip_liq_surf_mass".split()
    )
    cloud = work / "surface_cloud.nc"
    write_input(cloud)
    for k in (0, 1):
        config["physics"]["p3"]["do_predict_nc"] = k == 0
        with netcdf_file(cloud, "a") as source:
            v = source.variables
            v["topo"][:] = config["grid"]["horizontal"]["n_halo_cells"] + k - 1 if k else 0
            for name in ("u", "v", "w", "qc", "qi", "nc", "ni"):
                v[name][:] = 0.
            v["th"][:] = 288. + 3 * np.arange(NZ)[:, None, None]
            v["qv"][:] = .003 * np.exp(-np.arange(NZ)[:, None, None] / 2)
            v["qv"][k] = .012
            v["qc"][k] = .001
            v["nc"][k] = 1.e8
        initial, final = run(f"surface_cloud_{k}", [], 1, typed_file=cloud)
        with h5py.File(initial) as a, h5py.File(final) as b:
            x, y = a["Step0"], b["Step0"]
            rho = (x["pbar"][:].reshape(NZ, 1, 1) /
                   (287.04 * x["pibar"][:].reshape(NZ, 1, 1) * x["th"][:]))
            loss = sum(x[name][k:] - y[name][k:] for name in ("qv", "qc", "qr", "qi"))
            dz = config["grid"]["vertical"]["dz1"]
            flux = np.sum(rho[k:] * loss, axis=0) * dz / config["simulation"]["dt_s"]
            assert np.all(flux > 0.)
            for name in ("precip_liq_surf_flux", "precip_liq_surf_mass"):
                np.testing.assert_allclose(y[name][:], flux, rtol=1.e-6, atol=1.e-12)
    config = base

    for supplied in ([], ["nc"], ["ni"]):
        files = run("cold" + "".join(supplied), supplied, 0)
        if not supplied:
            write_input(work / "mass.nc", omit=("nc", "ni"))
            compare(files, run("auto_mass", [], 0, typed_file=work / "mass.nc"))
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
    typed = run("auto", [], 1, typed_file=work / "input.nc")
    compare(files, typed)
    compare(resumed, run("auto_restart", [], 1, typed[0], typed_file=work / "mass.nc"))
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
        for name in ("RKZ", "RKQ"):
            np.testing.assert_array_equal(a[name][-1], 1.)
        for name in ("RKM", "RKH"):
            np.testing.assert_array_equal(a[name][-1], config["physics"]["turbulence"]["minimum_diffusivity_m2_s"])
        for name in "u v w th xi eta zeta nc ni qi RKM RKH RKZ RKQ R_eta R_zeta".split():
            assert np.isfinite(a[name][:]).all(), name
            np.testing.assert_allclose(b[name][:], a[name][:], rtol=1.e-10, atol=1.e-13, err_msg=name)
    sponge = {"enable": False, "vertical_velocity_profile": "implicit_momentum",
              "horizontal_cfl_limit": True, "vertical_cfl_limit": True}
    config["dynamics"]["forcings"] = {"sponge_layer": sponge}
    disabled = run("disabled_sponge", ["nc", "ni"], 1)
    with h5py.File(files[1]) as original, h5py.File(disabled[1]) as inactive:
        for name in "u v w th xi eta zeta RKM RKH RKZ RKQ".split():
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
    config["simulation"]["variable_dt"] = dict(enable=True, cfl_target=4.e-5, max_step_increase_pct=5)
    subcycled = run("implicit_w_subcycled", ["nc", "ni"], 1)
    with h5py.File(subcycled[1]) as active, h5py.File(variable[1]) as undamped:
        assert active["Step0/model_step"][()] == undamped["Step0/model_step"][()] == 2
        w = active["Step0/w"][:]
        assert np.isfinite(w).all() and np.any(w != undamped["Step0/w"][:])
        np.testing.assert_array_equal(w[-1], 0.)
    # Two half-second steps must feel the same physical drag for either dt ceiling.
    sponge["vertical_velocity_rate_s_inv"] = 0.1
    smooth = run("smooth_subcycled", ["nc", "ni"], 1)
    del config["simulation"]["variable_dt"]
    config["simulation"]["dt_s"] = 0.5
    fixed = run("smooth_fixed", ["nc", "ni"], 1)
    with h5py.File(smooth[1]) as a, h5py.File(fixed[1]) as b, h5py.File(variable[1]) as off:
        assert a["Step0/model_step"][()] == b["Step0/model_step"][()] == 2
        assert np.any(a["Step0/w"][:] != off["Step0/w"][:])
        for name in ("w", "xi", "eta", "u", "v"):
            np.testing.assert_allclose(a["Step0"][name][:], b["Step0"][name][:],
                                       rtol=1.e-10, atol=1.e-13, err_msg=name)
    config["simulation"]["dt_s"] = 1.
    # VVM advances Noah at the start of each four-second interval.
    sponge.clear()
    land = dict(sea_land_ice_mask=1, vegtype=10, soiltype=6, slopetype=1,
                Tg=298., albedo=18., gvf=60., lai=3., shdmax=80., shdmin=30.)
    for level in range(1, 5):
        land.update({f"st{level}": 298., f"sm{level}": 0.3, f"sl{level}": 0.3})
    with netcdf_file(work / "input.nc", "a") as source:
        for name, value in land.items():
            source.createVariable(name, "d", ("ny", "nx"))[:] = value
    fields["2d"].extend(land)
    config["physics"]["surface_process"] = dict(enable=True, frequency_s=4,
                                                land_scheme="noahlsm", ocean_scheme="sflux_2d")
    config["simulation"]["variable_dt"] = dict(enable=True, cfl_target=4.e-5, max_step_increase_pct=5)
    config["output"]["fields_to_output"].extend(["cmx", "VEN2D", "hfx", "le", "st1", "sneqv"])
    surface = run("noah", ["nc", "ni"], 8)
    compare(surface[:2], run("auto_noah", [], 1, typed_file=work / "input.nc"))
    with h5py.File(surface[0]) as start, h5py.File(surface[1]) as first, \
            h5py.File(surface[3]) as before, h5py.File(surface[4]) as end, \
            h5py.File(surface[5]) as after:
        assert first["Step0/model_step"][()] > 1
        for name in ("hfx", "le", "VEN2D"):
            flux = first["Step0"][name][:]
            assert np.isfinite(flux).all() and np.any(flux != 0), name
            np.testing.assert_array_equal(flux, before["Step0"][name][:])
        assert np.any(first["Step0/st1"][:] != start["Step0/st1"][:])
        for name in ("st1", "cmx", "VEN2D", "hfx", "le"):
            np.testing.assert_array_equal(first["Step0"][name][:], end["Step0"][name][:])
        assert np.any(after["Step0/st1"][:] != end["Step0/st1"][:])
        np.testing.assert_array_equal(end["Step0/sneqv"][:], 0.)
        assert np.any(end["Step0/noah_snow_mass"][:] > 0.)
        assert np.any(after["Step0/sneqv"][:] > 0.)
        np.testing.assert_array_equal(first["Step0/VEN2D"][:], first["Step0/cmx"][:])
        np.testing.assert_array_equal(after["Step0/VEN2D"][:], after["Step0/cmx"][:])

    resumed = run("noah_restart", ["nc", "ni"], 8, surface[4], previous_dt=0.5)
    for second in (5, 8):
        with h5py.File(surface[second]) as whole, h5py.File(resumed[second - 4]) as restart:
            for name in ("hfx", "le", "VEN2D", "cmx", "st1", "sneqv"):
                a, b = whole["Step0"][name][:], restart["Step0"][name][:]
                # The first post-restart atmospheric step uses first-order history.
                np.testing.assert_allclose(a, b, rtol=1.e-9, atol=1.e-10, err_msg=name)
    controller = config["simulation"].pop("variable_dt")
    fixed = run("fixed_noah", ["nc", "ni"], 5)
    partial = run("fixed_partial", ["nc", "ni"], 5, fixed[2])
    totals = {k: 0. for k in ("liq", "ice")}
    with h5py.File(fixed[1]) as first:
        initial_soil = first["Step0/st1"][:]
        assert np.any(initial_soil != 298.)
    for t in range(1, 6):
        with h5py.File(fixed[t]) as f:
            b = f["Step0"]
            np.testing.assert_array_equal(b["VEN2D"][:], b["cmx"][:])
            if t <= 4:
                np.testing.assert_array_equal(b["st1"][:], initial_soil)
            else:
                assert np.any(b["st1"][:] != initial_soil)
                totals = {k: 0. for k in totals}
            for phase, name in [("liq", "noah_rain_mass"), ("ice", "noah_snow_mass")]:
                totals[phase] += b[f"precip_{phase}_surf_mass"][:]
                np.testing.assert_allclose(b[name][:], totals[phase], rtol=1.e-10, atol=1.e-15)
    with h5py.File(partial[0]) as r, h5py.File(fixed[2]) as full:
        assert "noah_qsurf" not in full["Step0"]
        for name in ("noah_rain_mass", "noah_snow_mass"):
            np.testing.assert_array_equal(r["Step0"][name][:], full["Step0"][name][:])
    config["simulation"]["variable_dt"] = controller
    # Both controllers choose two half steps here. Noah must see the same state.
    del config["simulation"]["variable_dt"]["max_step_increase_pct"]
    halved = run("noah_halved", ["nc", "ni"], 4)
    with h5py.File(surface[4]) as gradual, h5py.File(halved[4]) as binary:
        assert binary["Step0/model_step"][()] == gradual["Step0/model_step"][()] == 8
        for name in ("st1", "cmx", "VEN2D"):
            np.testing.assert_allclose(binary["Step0"][name][:], gradual["Step0"][name][:],
                                       rtol=1.e-7, atol=1.e-9, err_msg=name)
    # Uniform soil columns isolate Noah bottom drainage on the first soil update.
    # Zobler classes 9 and 3 give the zero and unit drainage endpoints.
    with netcdf_file(work / "input.nc", "a") as source:
        source.variables["slopetype"][:] = np.arange(NX) % 9 + 1
    native = run("noah_zobler", ["nc", "ni"], 4)
    config["physics"]["surface_process"]["slope_classification"] = "percent_bins"
    binned = run("noah_percent_bins", ["nc", "ni"], 4)
    del config["physics"]["surface_process"]["slope_classification"]
    with h5py.File(native[4]) as a, h5py.File(binned[4]) as b:
        sm = a["Step0/sm4"][:, :9].mean(axis=0)
        drainage = sm[8] - sm[2]
        assert drainage > 0
        np.testing.assert_allclose((sm[8] - sm) / drainage,
                                   [.1, .6, 1., .35, .55, .8, .63, 0., 0.], atol=1.e-5)
        np.testing.assert_allclose(b["Step0/sm4"][:, :9].mean(axis=0),
                                   sm[[0, 1, 1, 2, 2, 2, 2, 2, 2]], rtol=0., atol=1.e-11)
    print(f"PASS RLL spatial P3 initialization, restart and sponge selection, ranks={args.ranks}")


if __name__ == "__main__":
    main()
