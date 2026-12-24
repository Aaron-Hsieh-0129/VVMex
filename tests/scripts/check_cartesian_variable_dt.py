#!/usr/bin/env python3
"""Check Cartesian CFL selection and the implicit vertical drag in a translating bubble."""
import argparse
from copy import deepcopy
import json
import re
from pathlib import Path
import subprocess
import tempfile

import h5py
import numpy as np

from mpi_test_launcher import mpi_bind_args

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--wrapper", default="")
    parser.add_argument("--launcher", default="mpiexec")
    parser.add_argument("--ranks", type=int, default=1)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="cartesian-", dir=args.work.resolve()))
    config = json.loads((ROOT / "tests/configs/2dbubble.json").read_text())
    initial = config["initial_conditions"]
    profile = np.loadtxt(ROOT / initial["source_file"], skiprows=1)
    profile[:, 3:5] = (30., 10.)
    initial["source_file"] = str(work / "profile.txt")
    np.savetxt(initial["source_file"], profile, header="pbar Tbar qvbar U V", comments="")
    config["grid"].update(dx=100., dy=200.)
    config["simulation"].update(dt_s=2, total_time_s=4, output_interval_s=2)
    config["performance"] = dict(stability_diagnostics=True)
    config["dynamics"]["solver"].update(iteration=50)
    sponge = config["dynamics"]["forcings"]["sponge_layer"]
    sponge.update(profile="exponential", vertical_velocity_profile="implicit_w",
                  sponge_layer_base=3800., damp_vort=False, damp_horizontal_vort=False,
                  damp_thermo=False)
    fields = "u v w xi eta zeta th".split()
    config["output"].update(output_initial_step=True, precision="float64",
                            fields_to_output=fields, restart_capable=True)

    def run(tag, variable, damp, typed=False):
        config["simulation"]["variable_dt"] = variable
        sponge["enable"] = damp
        config["output"]["output_dir"] = str(work / tag)
        path = work / f"{tag}.json"
        case = deepcopy(config)
        if typed:
            mode = case["simulation"].pop("idealized_test")
            reader = case.pop("netcdf_reader")
            ic = case["initial_conditions"]
            del ic["format"]
            ic.update(type="profile", surface_file=reader["source_file"], Tg_source="atmosphere")
            if mode == "2dbubble":
                ic.update(type="analytic", case="warm_bubble", Tg_source="netcdf",
                          parameters={"radius_m": 1000., "temperature_anomaly_K": 5.})
        path.write_text(json.dumps(case))
        cmd = [args.launcher, *mpi_bind_args(), "-n", str(args.ranks)]
        if args.wrapper:
            cmd.append(args.wrapper)
        cmd += [str(args.executable.resolve()), str(path)]
        log = work / f"{tag}.log"
        with log.open("w") as stream:
            result = subprocess.run(cmd, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, timeout=90)
        assert result.returncode == 0, f"See {log}"
        snapshots = sorted((work / tag).glob("*.h5"))
        assert len(snapshots) == (2 if "restart" in config else 3), log
        with h5py.File(snapshots[1]) as f:
            data = {name: f["Step0"][name][()] for name in config["output"]["fields_to_output"] + ["model_step"]}
        with h5py.File(snapshots[-1]) as f:
            assert f["Step0/model_time_s"][()] == config["simulation"]["total_time_s"]
            for name in fields:
                assert np.isfinite(f["Step0"][name][:]).all(), (tag, name)
            np.testing.assert_array_equal(f["Step0/w"][-1], 0.)
        return data, log.read_text()

    # Positive-face rate = 30/100 + 10/200 = 0.35 per second.
    fixed, _ = run("fixed", dict(enable=False), False)
    bubble, _ = run("typed_bubble", dict(enable=False), False, typed=True)
    for name in fixed:
        np.testing.assert_array_equal(fixed[name], bubble[name], err_msg=name)
    full, _ = run("full", dict(enable=True, cfl_target=0.8), True)
    assert fixed["model_step"] == full["model_step"] == 1
    w = full["w"]
    z = 500. * np.arange(1, w.shape[0] + 1)
    q = 100 * (np.maximum(z - 3800., 0.) / (z[-2] - 3800.))**2
    drag = (q / (1. + q))[:, None, None]
    expected = -drag * (np.roll(w, -1, axis=2) - w) / 100.
    assert np.max(np.abs(expected)) > 1.e-6
    np.testing.assert_allclose(full["eta"] - fixed["eta"], expected, atol=1.e-9, rtol=1.e-5)

    sponge.update(vertical_velocity_rate_s_inv=0.1, sponge_layer_base=3510.)
    q = 100 * (np.maximum(z - 3510., 0.) / (z[-2] - 3510.))**2
    active, _ = run("fixed_rate", dict(enable=True, cfl_target=0.8), True)
    w = active["w"]
    curve = q / (1. + q)
    k = np.searchsorted(z, 3510.) + 1
    assert curve[k] > (curve[k - 1] + curve[k + 1]) / 2.
    curve[k] = (curve[k - 1] + curve[k + 1]) / 2.
    expected = -2. * 0.1 * curve[:, None, None] * (np.roll(w, -1, axis=2) - w) / 100.
    assert np.max(np.abs(expected[k])) > 1.e-9
    np.testing.assert_allclose(active["eta"] - fixed["eta"], expected, atol=1.e-10, rtol=1.e-5)
    del sponge["vertical_velocity_rate_s_inv"]
    sponge["sponge_layer_base"] = 3800.

    half, log = run("half", dict(enable=True), True)
    assert "CFL target=0.5" in log and "dt=1 Courant=0.35" in log
    assert half["model_step"] == 2
    config["simulation"].update(total_time_s=8, output_interval_s=4)
    config["dynamics"]["forcings"]["random_perturbation"].update(enable=True, time_s=2.)
    config["dynamics"]["solver"]["w_solver_method"] = "jacobi"
    # Make the vertical floor larger to catch a CFL scan that only reads RKM/RKH.
    config["physics"]["turbulence"] = dict(enable_turbulence=True,
                                          minimum_horizontal_diffusivity_m2_s=1.,
                                          minimum_vertical_diffusivity_m2_s=10.,
                                          coefficient_cap=dict(enable=True))
    options = dict(enable=True, max_step_increase_pct=5)
    config["output"]["fields_to_output"] = fields + ["RKM", "RKH", "RKZ", "RKQ"]
    gradual, log = run("gradual", options, True)
    config["output"]["fields_to_output"] = fields
    for name in ("RKM", "RKH"):
        assert gradual[name].min() == 1., name
    for name in ("RKZ", "RKQ"):
        assert gradual[name].min() == 10., name
    assert "diffusion unit rate=0.000258" in log
    estimate = float(re.search(r"diffusion_estimate=(\S+)", log).group(1))
    np.testing.assert_allclose(estimate, 10 * 0.000258, rtol=1.e-5)
    changes = [(float(t), float(dt)) for t, dt in re.findall(r"\[CFL\] t=(\S+) dt=(\S+)", log)]
    assert gradual["model_step"] > 2 and len(changes) > 1, changes
    assert all(dt <= prev * 1.05 + 1.e-10 for (_, prev), (_, dt) in zip(changes, changes[1:]))

    # Uniform flow isolates the Cartesian top-mean AB2 weights. The restart
    # must use Euler once because the checkpoint lacks the previous tendency.
    config["simulation"]["idealized_test"] = "none"
    config["netcdf_reader"]["variables_to_read"] = {"2d": ["topo"]}
    config["physics"]["turbulence"]["enable_turbulence"] = False
    config["dynamics"]["forcings"]["random_perturbation"]["enable"] = False
    config["constants"]["coriolis_parameter"] = 0.03
    for name in ("xi", "eta", "zeta"):
        terms = config["dynamics"]["prognostic_variables"][name]["tendency_terms"]
        terms["coriolis"]["enable"] = True

    uv = np.array([30., 10.])
    for tag, start in (("inertial", 0), ("resumed", 4)):
        data, log = run(tag, options, True)
        if start == 0:
            profile_data, _ = run("typed_profile", options, True, typed=True)
            for name in data:
                np.testing.assert_array_equal(data[name], profile_data[name], err_msg=name)
        changes = {float(t): float(dt) for t, dt in re.findall(r"\[CFL\] t=(\S+) dt=(\S+)", log)}
        t, previous, old_rhs = start, None, None
        for _ in range(3):
            if t in changes:
                dt = changes[t]
            rhs = 0.03 * np.array([uv[1], -uv[0]])
            tendency = rhs if previous is None else rhs + 0.5 * dt / previous * (rhs - old_rhs)
            uv += dt * tendency
            t, previous, old_rhs = t + dt, dt, rhs
        assert t == start + 4 and data["model_step"] == 3 * (1 + start // 4)
        actual = [data[name][-1].mean() for name in ("u", "v")]
        np.testing.assert_allclose(actual, uv, rtol=2.e-6, atol=1.e-6)
        if start == 0:
            checkpoint = sorted((work / tag).glob("*.h5"))[1]
            config["restart"] = dict(enable=True, source_file=str(checkpoint), previous_dt_s=previous)
    print(f"PASS Cartesian variable steps and implicit w sponge, ranks={args.ranks}")


if __name__ == "__main__":
    main()
