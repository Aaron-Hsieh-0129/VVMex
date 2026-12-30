# Model configuration

VVMex reads runtime settings from one JSON file. Start by copying a runnable
case from `rundata/input_configs/default_cases/`, then use this page as a
reference while editing it. Writing a complete case from scratch is rarely the
fastest route.

`submit.py` passes the selected file to VVMex. Direct invocations may instead
provide the JSON path as the first non-option argument.

## How to read this page

| Default column | Meaning |
| --- | --- |
| *required* | The key must be present. The run stops at startup with `Configuration error: Key '<path>' not found.` |
| a value | The key is optional and this is what the code uses when it is absent. |

Keys are case-sensitive. A typo in an optional key can silently select its
default. Some sections validate values and combinations at startup, including
grid geometry, solver settings and BP5 options. Names beginning with `__` are
a convention for annotations in the examples. Avoid adding annotations inside
strict option objects or maps of variables and tendencies.

Types are `int`, `real` (double, or float in a single-precision build), `bool`, `string`, `list`, or `object`.

## Command-line options

| Argument | Meaning |
| -------- | ------- |
| `path/to/config.json` | Required for a direct model run. Use `-c path/to/config.json` with `submit.py`. |
| `--io-tasks N` | Reserve **N** MPI ranks for asynchronous I/O. Only meaningful with `output.engine = "SST"`; see [Output](output.md). |

Example:

```bash
cd $VVM_ROOT
./submit.py --preset gaia-ntu -c /path/to/my_run.json --compute 1 --local

# Advanced direct MPI only
mpirun -np 1 ./build/vvm /path/to/my_run.json
```

The full `submit.py` option list is in [Job submission](job-submission.md#full-option-reference).

## How to edit a run

Most experiments follow the same editing order:

1. Set the grid and time controls (`grid`, `simulation`).
2. Choose the input type and files under `initial_conditions`.
3. Choose restart behavior, if any (`restart`).
4. Choose output engine, fields, and subdomain (`output`).
5. Enable dynamics forcings and tendency terms (`dynamics`).
6. Enable physics packages and their call frequencies (`physics`).
7. Tune acceleration options (`optimization`) only after the run is physically configured.

Keep JSON paths relative to the directory where `submit.py` starts the model, normally the project root.

## Copy-and-edit defaults

Start every new experiment by copying a complete, runnable case. This is the
fastest and safest way to obtain all required values and a consistent set of
fields:

```bash
cp rundata/input_configs/default_cases/advection_u.json my_case.json
```

Merge each example into the matching section of your case. For instance,
copying a `dynamics.solver` example should preserve the existing
`dynamics.prognostic_variables`. For regular latitude–longitude (RLL)
experiments, start with the [RLL cases](#regular-latitude-longitude-cases).

## Default-case inputs

Use the default cases when you want a known sample setup before designing your own experiment:

```bash
./submit.py --local --preset <your_preset_name> -c ./rundata/input_configs/default_cases/advection_u.json --compute 1
```

The three default-case directories are:

| Directory | Purpose |
| --------- | ------- |
| `rundata/input_configs/default_cases/` | Runnable JSON files such as `advection_u.json`, `2dbubble.json`, `rcemip.json`, `sea_grass_mountain.json`, and `taiwanvvm_2048.json`. |
| `rundata/initial_conditions/profiles/default_cases/` | Sounding/profile text files used by those JSON files. |
| `rundata/initial_conditions/spatial/default_cases/` | Spatial NetCDF inputs for topography, surface, and land fields. These can be generated with `tools/generate_init_nc.py`. |

For the complete case list and generation notes, see [Default cases](../examples/default-cases.md).

## `grid`

### Structured grid

The horizontal and vertical blocks are resolved independently. When
`grid.horizontal` exists, it supplies **all** horizontal settings. When
`grid.vertical` exists, it supplies **all** vertical settings. A missing
required key inside a block fails validation even if the corresponding
flat key exists. You can migrate one block at a time.

This example uses the 1536 × 768 stretched RLL terrain grid. Pair it with
the [profile and terrain inputs](#regular-latitude-longitude-cases) below.

```json
{
  "grid": {
    "horizontal": {
      "nx": 1536, "ny": 768, "n_halo_cells": 2,
      "geometry": {
        "kind": "regular_latlon",
        "earth_radius_m": 6371220.0,
        "longitude_bounds_deg": [-180.0, 180.0],
        "latitude_bounds_deg": [-85.0, 85.0]
      },
      "topology": { "q1": "periodic", "q2": "bounded" }
    },
    "vertical": { "nz": 47, "type": "default", "dz": 500.0, "dz1": 100.0 }
  }
}
```

| Path under `grid` | Values and constraints |
| --- | --- |
| `horizontal.nx`, `horizontal.ny`, `vertical.nz` | Positive global cell counts, excluding halos. Each decomposed direction must leave at least a halo width per rank. |
| `horizontal.n_halo_cells` | At least 2 for Takacs, at least 3 for WENO5 tracers. |
| `horizontal.topology.q1`, `horizontal.topology.q2` | Both required. Choose `periodic` or `bounded`. Mapped grids require periodic `q1`. |
| `horizontal.geometry.kind` | `cartesian`, `regular_latlon` or `affine`. The parser rejects `cubed_sphere` as unimplemented. |
| `horizontal.geometry.fix_lonlat` | Defaults to `false`. Keep it false on RLL to derive coordinates from the grid. |
| `vertical.type` | Defaults to `default`. Also accepts `taiwanvvm` and `rcemip`. |
| `vertical.dz`, `vertical.dz1` | Positive finite spacings in meters. Use `dz1 == dz` for uniform default levels, `dz1 < dz` for stretched default or TaiwanVVM levels. |
| `vertical.rcemip_grid_data_path` | Supply a nonempty grid-data path for structured `rcemip` grids. |

Choose the remaining keys inside `horizontal.geometry` by grid type.

- **Cartesian** grids require positive `dx` and `dy` in meters.
- **Regular latitude–longitude** grids require a positive `earth_radius_m` and
  increasing pairs of cell-edge bounds in degrees. Longitude spans at most
  360°. Latitude bounds and halo points must lie strictly between the poles.
  Divide each span by its cell count for angular spacing. A shorter periodic
  longitude span represents a repeating sector.
- **Affine** grids require positive `dq1`, `dq2` and a row-major four-number
  `basis` with positive determinant. `reference_longitude_deg` and
  `reference_latitude_deg` both default to zero.

### Flat Cartesian grid

Most default cases use this layout. These keys apply when the corresponding
structured block is absent.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `nx`, `ny`, `nz` | int | *required* | Global domain size in x, y, and z. MPI decomposes this domain across compute ranks. |
| `n_halo_cells` | int | *required* | Halo width used by stencil operations and MPI halo exchange. `2` suits every scheme except `weno5`, whose flux stencil reaches three cells past the last interior cell. This is one grid-wide setting, so **a single tracer using `weno5` forces `3` for the whole run**, whatever the other tracers use. A run that gets this wrong stops at startup with `Tracer '<name>': weno5 halo width is insufficient; configured 2, required 3.` |
| `dx`, `dy` | real | *required* | Horizontal grid spacing in meters. Uniform. |
| `dz` | real | *required* | Nominal vertical spacing in meters. |
| `dz1` | real | *required* | Spacing of the stretched lower layers. With `dz1 < dz` the vertical grid is stretched from `dz1` near the surface toward `dz` aloft; `dz1 == dz` gives a uniform column. |
| `boundary_condition.x` | string | `"periodic"` | Choose `periodic`, `zero_gradient` or `bounded`. The last two select a bounded edge. Other values are rejected. |
| `boundary_condition.y` | string | `"periodic"` | Same, in y. |
| `fix_lonlat` | bool | `false` | Fixed longitude/latitude handling for Taiwan-oriented real-case inputs. |
| `vertical_coordinate_type` | string | `"default"` | `default`, `taiwanvvm`, or `rcemip`. Selects how `z_up`/`z_mid` are built, how the profile is interpolated, and the output coordinate convention. |
| `rcemip_grid_data_path` | string | `./rundata/initial_conditions/profiles/snd_rcemip_anal300_v3.txt` | Profile the `rcemip` coordinate is built from. Read only when `vertical_coordinate_type` is `rcemip`. |

Use `taiwanvvm` when you need the TaiwanVVM-style vertical coordinate and output coordinate handling. Use `default` for ordinary idealized or simple real-case tests unless the case explicitly requires another coordinate.

Copy and edit this starter grid:

```json
{
  "grid": {
    "nx": 32,
    "ny": 32,
    "nz": 33,
    "n_halo_cells": 2,
    "dx": 100.0,
    "dy": 100.0,
    "dz": 500.0,
    "dz1": 100.0,
    "boundary_condition": { "x": "periodic", "y": "periodic" },
    "fix_lonlat": false,
    "vertical_coordinate_type": "default",
    "rcemip_grid_data_path": "./rundata/initial_conditions/profiles/snd_rcemip_anal300_v3.txt"
  }
}
```

## `simulation`

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `total_time_s` | real | *required* | Nonnegative end time in elapsed simulation seconds, including time before a restart. |
| `dt_s` | real | *required* | Fixed time step in seconds, or the maximum step when variable stepping is enabled. Several physics frequencies must be divisible by this value. |
| `variable_dt.enable` | boolean | off | Set to `true` to adjust the step using the global CFL estimate. Required if the `variable_dt` block is present. |
| `variable_dt.cfl_target` | real | `0.5` | Target Courant number in (0, 1]. Ignored when disabled. |
| `variable_dt.max_step_increase_pct` | real | omitted | Set a percentage in (0, 100] to enable gradual growth and the explicit diffusion check. Omit for halving and doubling. |
| `output_interval_s` | real | *required* | Positive output cadence in simulated seconds. With `dt_s: 1.0` and `output_interval_s: 600.0` you get one output every 600 model steps. |
| `idealized_test` | string | `"none"` | Legacy selector for the cases below. Omit when using `initial_conditions.type`. |

| Mode | Inputs |
| --- | --- |
| `none` | Text sounding and spatial NetCDF. Both are needed on restart as well. |
| `advection_u`, `advection_v`, `advection_w`, `stretching`, `twisting` | Prescribed dynamics with the wind solver disabled. Retain the case's input files when specified. |
| `2dbubble` | Warm bubble with wind diagnosis enabled. |
| `gaussian_mountain` | Cartesian text profile with analytic terrain. Omit the spatial file and disable restart. |
| `barotropic_jet`, `rll_mountain` | See [RLL cases](#regular-latitude-longitude-cases) for analytic and profile-backed configurations. |

Copy and edit these small-run values:

```json
{
  "simulation": {
    "total_time_s": 1500.0,
    "dt_s": 1.0,
    "output_interval_s": 50.0
  }
}
```

### Variable time step for Cartesian and RLL runs

With these settings the model can select 4, 2, 1, 0.5 or 0.25 seconds.
Set `enable` to `false` to keep the step fixed at 4 seconds.

```json
{
  "simulation": {
    "total_time_s": 259200,
    "output_interval_s": 3600,
    "dt_s": 4,
    "variable_dt": {
      "enable": true,
      "cfl_target": 0.5
    }
  }
}
```

The default target is 0.5 when variable stepping is enabled. The controller
uses the global maximum of the local Courant sum over active directions.
Cartesian runs use `dx` and `dy`. RLL runs use the local zonal and meridional
distances. Both use the local vertical spacing.

Use whole seconds for `dt_s` and multiples of it for the output interval and end time.
Set `vertical_velocity_profile` to `none` or `implicit_w`. With `implicit_w`,
set `vertical_velocity_rate_s_inv` to keep the damping rate fixed when changing
`dt_s`. Both wind recovery and the vorticity update use the actual substep
duration. If even `dt_s / 16` exceeds the CFL target, the run stops.
The startup log shows the selected mode and step size.
The `variable_dt` block takes precedence over the legacy `simulation.cfl_target`
key. Without either setting, the step stays fixed.

For gradual recovery, add `"max_step_increase_pct": 5` inside `variable_dt`.
Each step can grow by at most 5% and can shrink immediately. The controller
lands on output and physics times. Radiation and surface coefficients
start at time zero in all stepping modes. Noah advances at the start of each
surface interval, including the first step. The atmosphere uses the resulting
fluxes throughout that interval. Noah uses the previous interval’s time-weighted
P3 rain and snow rates, with zero precipitation on a cold start or without P3.

With turbulence enabled, the controller also limits the estimated explicit
diffusion number to 0.9 using the mesh and density bound and the largest
of `RKM`, `RKH`, `RKZ` and `RKQ`. It uses the initial winds for the first estimate and the last
computed coefficients thereafter. Keep `physics.turbulence.coefficient_cap`
enabled for protection against increases within the current step.

## `initial_conditions`

Choose one input type under `initial_conditions`. The grid still determines
the geometry. Omit `simulation.idealized_test`, `initial_conditions.format`,
legacy case blocks and `netcdf_reader` when specifying `type`. Existing JSON
files without `type` keep their original reader settings and defaults.

### One spatial file

For a bounded regular latitude-longitude (RLL) grid, use a single model-grid
NetCDF file. An ERA5 file must already have been converted to the VVMex grid.

```json
{
  "initial_conditions": {
    "type": "spatial",
    "source_file": "era5.nc"
  }
}
```

The file supplies the reference profiles `thbar` and `qvbar`, terrain `topo`
in grid indices, and staggered atmospheric fields `th`, `qv`, `u`, `v` and `w`.
The model diagnoses vorticity from the input winds. It reads `psi`, `chi`
and `chinm1` when present. With P3 enabled it also reads available hydrometeor
fields. Missing `nc` and `ni` are derived independently on cold start.
A supplied zero counts as data.

### Sounding and surface

```json
{
  "initial_conditions": {
    "type": "profile",
    "source_file": "./rundata/initial_conditions/profiles/default_cases/RCEMIP_VVM_300k_init.txt",
    "surface_file": "./rundata/initial_conditions/spatial/default_cases/rcemip.nc"
  }
}
```

This Cartesian example uses the RCEMIP grid. `tools/generate_init_nc.py` writes
the surface file for profile cases. It cannot generate the 3-D atmosphere.
For an RLL aquaplanet, use
a matching surface grid. The RLL profile path starts with zero zonal flow
and no jet perturbation. Cartesian profiles retain the sounding winds.
For prescribed Cartesian flow benchmarks, set `dynamics.test` to
`advection_u`, `advection_v`, `advection_w`, `stretching` or `twisting`.
Only these tests disable wind recovery.

Both file-based types read `topo` from the same file as the surface fields.
Set `"terrain": "flat"` to skip it. A flat profile may omit `surface_file`
when surface physics is disabled. RLL coordinates come from the grid.
Enabled physics selects additional surface fields. `Tg_source` defaults to
`netcdf` with surface physics and `atmosphere` otherwise. For exact field
selection, move the entire legacy `variables_to_read` object and `Tg_source`
under `initial_conditions`. Keep the original inputs available on restart.
The separate `restart` block still identifies the checkpoint.

### Analytic cases

```json
{
  "initial_conditions": {
    "type": "analytic",
    "case": "gaussian_mountain",
    "source_file": "./rundata/initial_conditions/profiles/default_cases/profile_dry.txt",
    "parameters": {"height_m": 800, "half_width_m": 2000}
  }
}
```

All Cartesian analytic cases (`gaussian_mountain`, `warm_bubble`, `2dbubble`,
`3dbubble` and `topo`) require a text profile in `initial_conditions.source_file`.
Legacy configurations also need `initial_conditions.format` set to `txt`.
`warm_bubble` is an alias for `2dbubble` and defaults to `radius_m` of 1000
and `temperature_anomaly_K` of 5.

The RLL cases `barotropic_jet` and `rll_mountain` generate their own reference
atmosphere. Put jet and mountain parameters together in `parameters`.
The jet case defaults to 1.

### Legacy input keys and shared options

For `simulation.idealized_test = "none"`, set `format` to `txt` and provide
both `initial_conditions.source_file` and `netcdf_reader.source_file`.
Other modes have the input rules in the table above.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `format` | string | *required for text profiles* | `txt` or `netcdf`; any other value is rejected. `txt` reads a sounding through `TxtReader`. |
| `source_file` | string | *required for text profiles* | Path to the profile used to initialize pressure, thermodynamics, and winds. Required whenever `format` is `txt`. |
| `diagnose_wind_from_vorticity` | bool | `false` | Diagnose initial winds when the wind solver is active. Mapped grids do this automatically except when importing 3-D RLL winds. |
| `gaussian_mountain.height_m`, `.half_width_m` | real | `800`, `2000` | Positive peak height and width in meters. Leave at least two atmospheric levels above the peak. |
| `gaussian_mountain.center_x_m` | real | half the domain length | Horizontal center of Cartesian terrain in meters. |
| `perturbation` | string | `"none"` | Initial perturbation preset: `none`, `2dbubble`, or `3dbubble`. Skipped entirely when `restart.enable` is true. |
| `constant_upper_wind.enable` | bool | `false` | Hold winds above `pressure_threshold_Pa` constant while reading the text profile. |
| `constant_upper_wind.pressure_threshold_Pa` | real | `25000.0` | Pressure threshold for that handling. |
| `reapply_spatial_initial_conditions` | bool | `false` | Re-read `netcdf_reader.source_file` after the base state is assigned, so spatial fields overwrite anything the profile/topography path derived. Applied before restart loading. |
| `rcemip_consistent_reference_state` | bool | `false` | Correct two reference-state errors on the `rcemip` vertical coordinate. Ignored on every other coordinate. See below. |

!!! warning "`rcemip_consistent_reference_state` changes results"

    Only meaningful when `grid.vertical_coordinate_type` is `rcemip`. With it
    off — the default — the reference state is built the way v1.0.0 built it:
    the Exner function uses a hardcoded exponent of `2/7` instead of
    `constants.Rd / constants.Cp`, and the density is `p/(Rd*T)` rather than
    `p/(Rd*Tv)`. Both are wrong, and the second is the larger error: omitting
    the virtual-temperature correction makes the initial density about 0.9 %
    too high for a moist RCEMIP sounding.

    The default is `false` because `tests/references/rcemip.json` encodes the
    v1.0.0 numbers. Turning it on shifts `Tbar` by 0.043 K, `pibar` by 5.9e-5,
    `rhobar` and `rhobar_up` by 0.37 % in the mean, and the surface fluxes by
    0.9 %, so `Verify_physics_rcemip` fails until the reference is regenerated
    with `tests/scripts/check_output.py --update --digest-dtype float32`.

!!! note "`pressure_threshold_Pa` has two different fallbacks"

    The profile reader falls back to `25000.0` Pa, but the area-mean nudging
    forcing (`dynamics.forcings.areamn`) falls back to `3000.0` Pa for the same
    key. If you enable both `constant_upper_wind` and `areamn`, set the key
    explicitly so the two agree.

Default-case profiles live under `rundata/initial_conditions/profiles/default_cases/`. The profile must be consistent with the vertical coordinate choice and the physics you enable.

For an ordinary, non-idealized run, copy this input block and replace the
profile path:

```json
{
  "initial_conditions": {
    "format": "txt",
    "source_file": "./rundata/initial_conditions/profiles/default_cases/profile_dry.txt",
    "perturbation": "none",
    "constant_upper_wind": {
      "enable": false,
      "pressure_threshold_Pa": 25000.0
    },
    "reapply_spatial_initial_conditions": false,
    "rcemip_consistent_reference_state": false
  }
}
```

### Regular latitude-longitude cases

For a complete analytic case copy `tests/configs/barotropic_jet_case1.json`
or `tests/configs/rll_mountain.json`. Both modes require `regular_latlon`,
`nx >= 8`, `ny >= 4`, periodic longitude and normally bounded latitude.
Use uniform `default` levels with `nz >= 3` for the jet and `nz >= 8` for
mountains. With NetCDF terrain, a text sounding or a 3-D NetCDF atmosphere also
supports stretched `default` levels.

| Key under `initial_conditions` | Meaning |
| --- | --- |
| `barotropic_jet.case` | Select 1 or 2. Omit for a 3-D NetCDF atmosphere. |
| `barotropic_jet.jet_scale`, `.perturbation_scale` | Each defaults to 1. Choose 1 to include or 0 to remove that component. |
| `rll_mountain.terrain_source` | `analytic` by default. Select `netcdf` for spatial terrain. Omit the entire mountain block for a flat jet. |
| `rll_mountain.height_m`, `.half_width_m` | Required for analytic terrain. Height ranges from zero to `(nz - n_halo_cells - 3) * dz`. Three positive half-widths must fit strictly inside each latitude wall from the center. |
| `rll_mountain.center_longitude_deg`, `.center_latitude_deg` | Default to the domain midpoint. |
| `rll_mountain.zonal_flow`, `.u0_m_s` | Set `zonal_flow` to true for `u = u0 * cos(latitude)`. Defaults are `false` and 20 m/s. |
| `rll_mountain.jet_center_latitude_deg` | Shift the prescribed jet when `zonal_flow` is false. Its full extent must fit inside the latitude walls. |

For experimental periodic latitude, set `topology.q2` to `periodic` and
`geometry.experimental_periodic_latitude` to true under `grid.horizontal`.
This requires `rll_mountain`, `zonal_flow: true` and `perturbation_scale: 0`.

The following **legacy configuration fragment** uses the stretched grid above.
Replace the spatial path with a matching terrain file. The text profile
supplies the reference atmosphere and the NetCDF file supplies the surface.

```json
{
  "simulation": {
    "idealized_test": "rll_mountain", "dt_s": 10.0,
    "total_time_s": 25920000.0, "output_interval_s": 3600.0
  },
  "initial_conditions": {
    "format": "txt",
    "source_file": "./rundata/initial_conditions/profiles/default_cases/RCEMIP_VVM_300k_init.txt",
    "barotropic_jet": { "case": 1, "jet_scale": 0, "perturbation_scale": 0 },
    "rll_mountain": { "terrain_source": "netcdf", "zonal_flow": true, "u0_m_s": 0 }
  },
  "netcdf_reader": {
    "source_file": "./rundata/initial_conditions/spatial/rll_global_annual_soil_mpas_land.nc",
    "Tg_source": "netcdf",
    "variables_to_read": {
      "2d": [
        "topo", "sea_land_ice_mask", "vegtype", "soiltype", "slopetype",
        "Tg", "albedo", "gvf", "lai", "shdmax", "shdmin",
        "st1", "st2", "st3", "st4", "sm1", "sm2", "sm3", "sm4",
        "sl1", "sl2", "sl3", "sl4"
      ]
    }
  }
}
```

For legacy RLL configurations, use the following rules when merging the blocks.

- A dry analytic case omits external input files. For a text sounding,
  set `initial_conditions.format` to `txt` and supply `initial_conditions.source_file`.
  Only the `2d` spatial input group is available with a sounding.
- To import a 3-D atmosphere, use bounded latitude, set both
  `initial_conditions.format` and `initial_conditions.rll_mountain.terrain_source`
  to `netcdf` and specify only `netcdf_reader.source_file`. Under
  `netcdf_reader.variables_to_read`, include `thbar` and `qvbar` in `1d`,
  `topo` in `2d`, and `th`, `qv`, `u`, `v` and `w` in `3d` (nz, ny, nx).
  The initial vorticity is diagnosed from the imported staggered winds.
- For either input method, omit `lon` and `lat`. Include `topo` with units
  `grid` only for NetCDF terrain, where it is mandatory. Keep
  `reapply_spatial_initial_conditions` false with NetCDF terrain.
- Each `topo` value is an integer vertical index. Zero means flat. Nonzero
  indices run from `n_halo_cells - 1` to `nz - 3` inclusive. Use
  `rll_terrain_height` for terrain elevation in meters.
- Configure [the mapped solver](#dynamicssolver). Enable advection,
  stretching and twisting for each of `xi`, `eta`, `zeta`. A rotating
  mountain (`constants.OMEGA != 0`) also requires Coriolis on all three.
  Use `Takacs` and `AdamsBashforth2`. Profile-backed mountains allow
  buoyancy on `xi` and `eta`, including `ForwardEuler` buoyancy.
- A profile requires `th` and `qv` advection. Use only Takacs advection
  with AdamsBashforth2 for those scalars and P3 scalars. Omit
  `dynamics.tracers` entirely. Disable area-mean and lateral nudging.
  Radiation, sponge damping and random perturbations require a profile.
- HDF5 works in both modes. Mountains also support BP5. SST requires
  a profile-backed mountain and dedicated I/O ranks.

## `netcdf_reader`

Legacy NetCDF reader settings. With `initial_conditions.type`, put input options directly under `initial_conditions`.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `source_file` | string | *required unless idealized* | Spatial NetCDF file, usually under `rundata/initial_conditions/spatial/`. When absent, no spatial read happens at all. |
| `Tg_source` | string | `"atmosphere"` | `atmosphere` derives ground temperature from the atmospheric state at the topography level; `netcdf` keeps the `Tg` field read from the file. Any other value keeps existing values and warns. |
| `variables_to_read.1d` | list | *(empty)* | 1-D variables to read from the file. |
| `variables_to_read.2d` | list | *(empty)* | 2-D variables to read. Typically `lon`, `lat`, `topo`, `sea_land_ice_mask`, `vegtype`, `soiltype`, `slopetype`, `Tg`, `albedo`, `gvf`, `lai`, `shdmax`, `shdmin`. |
| `variables_to_read.3d` | list | *(empty)* | 3-D variables to read. Enabled tracers and their `_source` fields are always appended to this list, whether or not it is given. |

Check that `nx`, `ny` and `nz` match the global grid. Missing input variables
are errors for ordinary runs, NetCDF terrain on RLL and restart reads. Some
idealized cases warn and skip missing optional inputs.

For Noah, include `sea_land_ice_mask` and any supplied soil layers in
`variables_to_read.2d`. The model registers the mask before the spatial read.
`st1` through `st4` are soil temperatures in kelvin. Each unread or zero
layer takes its local `Tg`. The corresponding `sm1`–`sm4` and `sl1`–`sl4`
fields hold total and liquid volumetric soil moisture.

The default spatial NetCDF files can be generated with `tools/generate_init_nc.py`. For Taiwan-style cases, generate or prepare the file before submission; see [TaiwanVVM example](../examples/taiwan-vvm.md).

For the small default cases, this is the matching spatial-input block. Remove
fields from the list when the file does not contain them:

```json
{
  "netcdf_reader": {
    "source_file": "./rundata/initial_conditions/spatial/default_cases/init_regression_test.nc",
    "Tg_source": "atmosphere",
    "variables_to_read": {
      "1d": [],
      "2d": ["lon", "lat", "topo", "sea_land_ice_mask"],
      "3d": []
    }
  }
}
```

## `restart`

Whether the model initializes prognostic fields from an existing output file.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `enable` | bool | `false` | Enables restart loading. |
| `source_file` | string | *required when enabled* | Restart source. `.h5` goes through the HDF5 restart reader, `.bp` through the BP5 restart reader, `.nc` through the PnetCDF reader; any other extension is an error. |
| `legacy_time_s` | real | *(none)* | Elapsed simulation seconds to resume from, for a file that stores no clock of its own. Explicit opt-in; warns when used. |
| `allow_filename_time_fallback` | bool | `false` | Restores the old behaviour of deriving the restart time from the digits in the file name (`index * file_interval_s`). Warns loudly when enabled. |
| `file_interval_s` | real | `3600.0` | Seconds represented by one numbered output index. Consulted only when `allow_filename_time_fallback` is true. |
| `previous_dt_s` | real | required for a nonzero gradual restart | Last completed step in seconds at the checkpoint. Read it from the previous run's CFL log. |
| `ignore_stored_step` | bool | `false` | Discard the `model_step` stored in the file and re-derive the step from `simulation.dt_s`. Use when `dt` was deliberately changed on restart. |
| `step_index` | int | `-1` | **BP5 only.** Which ADIOS2 step of the `.bp` dataset to resume from; `-1` is the last one written. An `.h5` file holds a single time, so this key has no meaning there. |
| `variables_to_read.1d`, `.2d`, `.3d` | list | empty | Extra registered fields to restore, in addition to the inferred state. |

### Choosing restart fields

Set `output.restart_capable` to `true` **on the run producing the checkpoint**
and write the full domain. Keep `output.fields_to_output` for the diagnostics
you want. The writers add the following fields when registered, once per name.
The readers infer required state from the current model configuration even if
the resumed run writes a smaller list of diagnostics.

| Active component | State retained for restart |
| --- | --- |
| Dynamics | Prognostic variables, enabled tracers, `u`, `v`, `w` and wind solver history |
| P3 | Hydrometeor variables, `precip_liq_surf_mass` and `precip_ice_surf_mass` |
| RRTMGP | `net_heating` and the four surface radiative fluxes |
| Surface | `VEN2D`, `sfc_flux_th`, `sfc_flux_qv`, `sfc_flux_u`, `sfc_flux_v` |
| Noah | `Tg`, soil temperature and moisture, canopy and snow state, heat fluxes and surface exchange parameters |

**Surface runs always write `VEN2D`**, even with the default
`restart_capable: false`. It holds the drag coefficient used between surface
updates. The solver also stores `psi`, `psinm1`, `chi`, `chinm1`, `W3DNM1`
and, on mapped grids, `xi_con`, `eta_con`, `u_con`, `v_con` under
`restart/` unless explicitly requested as history fields. HDF5, SST-to-HDF5
and BP5 use the same selection.

For example, merge these settings into the **source** run's output block:

```json
{
  "output": {
    "restart_capable": true,
    "precision": "native",
    "fields_to_output": ["th", "qv", "topo"]
  }
}
```

Keep the input profile and spatial file available for initialization on
restart. The checkpoint then restores the evolving state. For an older
surface checkpoint, verify that `VEN2D` exists before resuming. The reader
requires its saved value. Adding a field name to the resumed run cannot
recover data missing from the source file.

### How the restart time and step are recovered

By default the simulation clock comes from metadata stored **inside** the restart file. Output files carry two scalars for this:

| Variable | Meaning |
| --- | ---- |
| `model_time_s` | Elapsed simulation time in seconds (`double`). |
| `model_step` | Exact integration-step count (64-bit integer). |

Gradual RLL restarts require both clock fields, an output boundary, and a Noah
update boundary when Noah is active. Keep the original `dt_s` ceiling, set
`restart.previous_dt_s`, and leave `ignore_stored_step` off. The model checks
elapsed time against the minimum and maximum possible steps.

Fixed-step runs use the following order.

1. Stored time and stored step. They are cross-checked against `simulation.dt_s`; if `time` and `step * dt` disagree by more than a serialization tolerance the run stops and prints both values, the configured `dt`, the expected time and the source file. Neither value is silently preferred.
2. Stored time alone, with `step = round(time / dt)`.
3. `restart.legacy_time_s`, for files predating the metadata. Prints a rank-0 warning.
4. The digits in the file name, only when `restart.allow_filename_time_fallback` is true. Prints a prominent rank-0 warning, because the file name then *is* the clock.

Without one of these the run stops rather than guessing. The recovered values are broadcast from rank 0, so every rank resumes from an identical time and step, and rank 0 reports them:

```text
[Initializer] Restart metadata: time=7200 s, step=3600 (source: file model_time_s + model_step)
```

NetCDF restart sources are written outside this model, so only unambiguous metadata is accepted: `model_time_s` / `model_step` as scalar variables or as global attributes, or a `time` variable whose `units` attribute says plain seconds. A calendar `time` ("hours since ...") is deliberately *not* read as an elapsed time — such a file needs `restart.legacy_time_s`.

Restart files are ordinary output files; there is no separate restart output path. What each engine leaves behind to restart from:

| `output.engine` | Restart source it produces | Read by |
| --- | --- | --- |
| `HDF5` | `<prefix>_NNNNNN.h5`, one per output time | `Hdf5RestartReader` |
| `SST` | the same `.h5` files, written by the I/O server rather than the compute ranks | `Hdf5RestartReader` — SST is a transport, not a restart format |
| `BP5` | `<prefix>.bp`, one dataset holding every output time | `Bp5RestartReader`, which also needs `step_index` |

The keys above are the same for all three; only `step_index` is engine-specific, because only BP5 stores more than one time per source. Field selection and clock recovery are shared code, so the same run resumes identically whichever of the three wrote its source.

### Copy-ready restart configurations

Copy the example matching the desired output behavior and merge its top-level
blocks into the case file. These examples resume at t = 3600 s and run
until t = 7200 s.

#### HDF5 restart into a new output directory

This also applies to an `.h5` restart file produced by SST.

```json
{
  "simulation": {
    "total_time_s": 7200.0,
    "dt_s": 1.0,
    "output_interval_s": 600.0
  },
  "restart": {
    "enable": true,
    "source_file": "./output/my_case/vvm_output_000006.h5"
  },
  "output": {
    "engine": "HDF5",
    "output_dir": "./output/my_case_resumed",
    "output_filename_prefix": "vvm_output",
    "output_initial_step": true,
    "precision": "native",
    "fields_to_output": [
      "thbar", "rhobar", "topo", "u", "v", "w",
      "th", "qv", "xi", "eta", "zeta"
    ]
  }
}
```

#### BP5 restart into a new dataset

Use this when the original history should remain unchanged and the resumed run
should create `./output/my_case_resumed/vvm_output.bp`.

```json
{
  "simulation": {
    "total_time_s": 7200.0,
    "dt_s": 1.0,
    "output_interval_s": 600.0
  },
  "restart": {
    "enable": true,
    "source_file": "./output/my_case/vvm_output.bp",
    "step_index": -1
  },
  "output": {
    "engine": "BP5",
    "output_dir": "./output/my_case_resumed",
    "output_filename_prefix": "vvm_output",
    "output_initial_step": true,
    "precision": "native",
    "fields_to_output": [
      "thbar", "rhobar", "topo", "u", "v", "w",
      "th", "qv", "xi", "eta", "zeta"
    ],
    "bp5": {
      "num_subfiles": 2,
      "existing_dataset": "error"
    }
  }
}
```

#### BP5 restart and append to the same dataset

Use this to preserve the old steps and add new steps to
`./output/my_case/vvm_output.bp`.

```json
{
  "simulation": {
    "total_time_s": 7200.0,
    "dt_s": 1.0,
    "output_interval_s": 600.0
  },
  "restart": {
    "enable": true,
    "source_file": "./output/my_case/vvm_output.bp",
    "step_index": -1
  },
  "output": {
    "engine": "BP5",
    "output_dir": "./output/my_case",
    "output_filename_prefix": "vvm_output",
    "output_initial_step": false,
    "precision": "native",
    "fields_to_output": [
      "thbar", "rhobar", "topo", "u", "v", "w",
      "th", "qv", "xi", "eta", "zeta"
    ],
    "bp5": {
      "num_subfiles": 2,
      "existing_dataset": "append"
    }
  }
}
```

The append safeguards are intentional: the source and destination must resolve
to the same `.bp` dataset, `step_index` must be `-1`, and
`output_initial_step` must be `false`. This prevents truncating later history or
writing the restart step twice.

For every restart:

- `total_time_s` is the absolute end time, not time to add after restarting.
- Required restart fields must exist in the source. Enable `output.restart_capable`
  on the producing run to include the inferred state.
- The first step uses first-order history initialization because AB2 tendency
  history is not stored, so a restart is not bit-for-bit identical to an
  uninterrupted run.

## `output`

ADIOS2 output, field selection, and optional subsetting. Engine trade-offs and sizing guidance are in [Output](output.md).

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `output_dir` | string | *required* | Destination directory. `submit.py` creates it before launching. |
| `output_filename_prefix` | string | *required* | Base name for the files, the `.bp` dataset, or the SST stream. |
| `engine` | string | `"HDF5"` | `HDF5` (one file per output time), `SST` (streams to dedicated I/O ranks), or `BP5` (one multi-step `.bp` dataset written directly by compute ranks). |
| `fields_to_output` | list | *required* | Ordered list of state fields to write. A name the run never registered is skipped with a message; on HDF5 and SST a name that is not a known optional field either is an error, so typos are still caught. Must be non-empty and duplicate-free for BP5. |
| `precision` | string | `"native"` | On-disk float type for **field data only**, on every engine: `native` (follows `VVM::Real`), `float32`/`float`/`single`, or `float64`/`double`. Case-insensitive. Coordinates retain model precision. The restart clock stores double seconds and a 64-bit step. Narrowing output narrows what a later restart recovers, on whichever engine produced the restart source. |
| `restart_capable` | bool | `false` | Add the [inferred restart fields](#choosing-restart-fields) to each output. Use full grid bounds for a checkpoint. |
| `output_initial_step` | bool | `true` | Write the initialized state before advancing, including the restored time on restart. |
| `output_grid.x_start`, `.y_start`, `.z_start` | int | `0` | Inclusive lower index bound per direction. |
| `output_grid.x_end`, `.y_end`, `.z_end` | int | `-1` | Inclusive upper index bound; `-1` means "to the end". Halo cells are never written. |

For normal HDF5 history, copy this block and set the output directory and field
list. `hdf5_collective_mpio` is included at its default so it is easy to change
when a parallel filesystem benefits from collective I/O.

```json
{
  "output": {
    "output_dir": "./output/my_run",
    "output_filename_prefix": "vvm_output",
    "engine": "HDF5",
    "fields_to_output": ["u", "v", "w", "th", "qv"],
    "precision": "native",
    "output_initial_step": true,
    "output_grid": {
      "x_start": 0, "x_end": -1,
      "y_start": 0, "y_end": -1,
      "z_start": 0, "z_end": -1
    },
    "hdf5_collective_mpio": false
  }
}
```

### `output` — HDF5 only

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `hdf5_collective_mpio` | bool | `false` | Use collective MPI-IO in the HDF5 engine instead of independent writes. |

### `output` — SST only

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `queue_limit` | int | `1` | ADIOS2 SST queue depth. The queue-full policy is `Block`, so a small value keeps the writers close to the readers. |
| `data_transport` | string | `"WAN"` | SST data plane: `WAN` (sockets), `RDMA`, or empty/`AUTO` to let ADIOS2 choose. Case-insensitive. |
| `control_transport` | string | `"sockets"` | SST control plane. |

For SST, replace the HDF5 `output` block with this one and launch with
`submit.py --io <number-of-io-ranks>`:

```json
{
  "output": {
    "output_dir": "./output/my_run",
    "output_filename_prefix": "vvm_output",
    "engine": "SST",
    "fields_to_output": ["u", "v", "w", "th", "qv"],
    "precision": "native",
    "output_initial_step": true,
    "output_grid": {
      "x_start": 0, "x_end": -1,
      "y_start": 0, "y_end": -1,
      "z_start": 0, "z_end": -1
    },
    "queue_limit": 1,
    "data_transport": "WAN",
    "control_transport": "sockets"
  }
}
```

### `output.compression`

The shared configuration for HDF5, SST-to-HDF5, and BP5 output is:

```json
{
  "compression": {
    "enabled": false,
    "level": 1,
    "minimum_bytes": 1048576
  }
}
```

Place this block inside `output`. Set `enabled` to `true` to compress output.
HDF5 uses shuffle + gzip + Fletcher32; BP5 uses Blosc2 with lossless Zstd.
`level` is 0–9. `minimum_bytes` is the minimum global dataset size for HDF5,
and the minimum individual rank block size for BP5. Compression is disabled
by default. Output precision is an independent setting.

BP5-specific codec and CPU thread settings remain under
`output.bp5.compression`, for example `{"codec":"zstd","threads":1}`.
Explicit fields in `output.bp5.compression` or the legacy
`output.hdf5_compression` block override the shared values field by field.
Existing configurations using only those engine-specific blocks still work.

BP5 requires an ADIOS2 build with `ADIOS2_USE_Blosc2=ON`. The launcher selects
ROMIO automatically for compressed HDF5 on the current Open MPI stack.
Rebuild VVMex to use these settings; changing a configuration does not update
an already running model.

### `output.bp5`

Read only when `engine` is `BP5`. Unknown keys and invalid values are errors,
and every resolved setting is compared across compute ranks before opening the
dataset.

For a normal run, copy this block and change the directory, prefix, fields, and
subfile count:

```json
{
  "output": {
    "engine": "BP5",
    "output_dir": "./output/my_run",
    "output_filename_prefix": "vvm_output",
    "output_initial_step": true,
    "precision": "native",
    "fields_to_output": ["u", "v", "w", "th", "qv"],
    "bp5": {
      "aggregation_type": "TwoLevelShm",
      "num_subfiles": 10,
      "stats_level": 0,
      "async_write": false,
      "buffer_mode": "direct",
      "existing_dataset": "error"
    }
  }
}
```

Choose how an existing target is handled:

| `existing_dataset` | Behavior |
| --- | --- |
| `"error"` | Safe default. Stop if `<output_dir>/<prefix>.bp` already exists. |
| `"replace"` | Delete and recreate an existing dataset. Use only when its history is disposable; it cannot replace the active restart source. |
| `"append"` | Continue the same BP5 restart dataset. Use the complete [in-place append example](#bp5-restart-and-append-to-the-same-dataset). |

Most runs only need `num_subfiles` and `existing_dataset`. The remaining keys
are optional performance controls:

| Key | Default | Meaning |
| --- | --- | --- |
| `aggregation_type` | `"TwoLevelShm"` | Currently the only accepted value. |
| `num_subfiles` | `10` | Positive requested data subfile count. ADIOS2 caps it at the compute-rank count. |
| `stats_level` | `0` | `0` minimises statistics work; `1` enables BP5 statistics. Other values are rejected. |
| `async_write` | `false` | Enables ADIOS2 background writing. |
| `buffer_mode` | `"direct"` | `direct` uses CPU memory selection when compatible; `pack` uses staging buffers. CUDA and precision conversion automatically resolve to packed staging. |

Do not use `output.bp5.overwrite` or `output.bp5.precision` in new cases. They
remain accepted only for compatibility: `overwrite: false/true` maps to
`existing_dataset: "error"/"replace"`, while BP5-scoped `precision` overrides
the engine-neutral `output.precision`. A configuration cannot contain both
`overwrite` and `existing_dataset`.

!!! note "`num_subfiles` can only ever reduce the file count"

    ADIOS2 writes one subfile per aggregator and cannot have more aggregators
    than ranks, so the value is clamped. Measured on a 2-step case:

    | ranks \ requested | 1 | 2 | 4 | 10 |
    | --- | --- | --- | --- | --- |
    | 1 | 1 | 1 | 1 | 1 |
    | 2 | 1 | 2 | 2 | 2 |
    | 4 | 1 | 2 | 4 | 4 |

    The default of `10` therefore means "one per rank" for any run below 10
    ranks — a 4-rank run writes 4 subfiles whatever you ask for. The knob is
    only useful downwards: lower it to concentrate output into fewer, larger
    files when a filesystem dislikes many concurrent writers.

Use `fields_to_output` deliberately. A large list is convenient for diagnostics but increases file size and I/O cost. Common field groups are:

| Field group | Examples |
| --- | --- |
| Base state | `thbar`, `pibar`, `rhobar`, `rhobar_up` |
| Dynamics | `u`, `v`, `w`, `th`, `xi`, `eta`, `zeta` |
| Moisture/P3 | `qv`, `qc`, `qr`, `qi`, `qm`, `nc`, `nr`, `ni`, `bm` |
| Radiation | `sw_heating`, `lw_heating`, `swdn`, `lwdn`, `lwup`, `swup_toa`, `swdn_toa`, `lwup_toa`, `lwdn_toa`, `swup_sfc`, `swdn_sfc`, `lwup_sfc`, `lwdn_sfc` |
| Surface/land | `Tg`, `VEN2D`, `sfc_flux_th`, `sfc_flux_qv`, `sfc_flux_u`, `sfc_flux_v`, `le`, `hfx`, `st1`, `st2`, `st3`, `st4`, `sm1`–`sm4`, `sl1`–`sl4`, `gfx`, `topo` |

## `dynamics`

### `dynamics.solver`

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `w_solver_method` | string | *required* | Vertical velocity solver: `tridiagonal` for the original method, `jacobi` for the 3D-parallel iteration path. |
| `horizontal_method` | string | `"jacobi"` | Use `"jacobi"` for fixed sweeps or `"pcg"` for residual-controlled 2D Poisson solves on Cartesian and regular latitude–longitude grids. |
| `preserve_wall_circulation` | bool | `true` | On bounded regular latitude–longitude grids, set this to `false` to skip the wall circulation correction after wind recovery. Wall boundary conditions and periodic circulation constraints remain unchanged. |
| `predict_top_angular_momentum` | bool | `false` | Predict the top-layer axial angular momentum on a regular latitude–longitude grid with periodic longitude and bounded latitude. This replaces the wall circulation constraint. |
| `pcg_preconditioner` | string | `"diagonal"` | Use `"multigrid"` for paired solves on doubly periodic Cartesian grids or free-slip regular latitude–longitude channels. |
| `pcg_max_iterations` | int | `4096` | Positive iteration limit for PCG at initialization and each time step. |
| `pcg_relative_tolerance` | real | `1e-8` (double), `1e-4` (single) | Relative L2 residual tolerance for each potential. Must be strictly between zero and one. |
| `iteration` | int | *required* | Sweep count for horizontal Jacobi and the Cartesian vertical solve. |
| `WRXMU` | real | *required* | Relaxation parameter for the vertical solver and horizontal Jacobi. With horizontal PCG it applies only to the vertical solver. Both PCG and its multigrid preconditioner use the unshifted horizontal operator. |
| `initial_iterations` | int | *required for mapped solves* | Positive horizontal Jacobi sweep count for the first wind diagnosis. |
| `vertical_iterations` | int | *required for mapped solves* | Positive iteration count for the mapped vertical solve. |
| `solve_w_in_air_only` | bool | `false` | In the mapped vertical solve, start each column at the first open W level from `ITYPEW`. Keep vertical velocity and its history zero below that level. The default solves the full column. |
| `psi_q2_plus` | real | derived | Prescribes the upper `q2` wall streamfunction in a mapped channel. The analytic RLL initializer supplies its own wall value. |

To use the prognostic circulation, set `predict_top_angular_momentum` to
`true`, omit `preserve_wall_circulation` or set it to `false`, and leave
`dynamics.forcings.areamn.enable` off. Explicitly requesting both constraints
is an error. The default behavior of existing configurations is unchanged.

The predicted quantity is the area mean of the top zonal covariant wind
`r u`, where `r = a cos(latitude)`. The planetary contribution to the layer
integral is constant, but the vertical mass flux carries `r u + OMEGA r²`
when Coriolis is enabled. Only the lower face of the top layer exchanges
mass. The implementation assumes horizontally uniform reference density,
an unobstructed top layer, and no net lateral or lid torque.

Vertical transport uses Adams–Bashforth 2 with a first-order start, including
after restart. The model uses the saved winds and rebuilds flux history.
Vertical turbulent stress and sponge drag use forward Euler. With the sponge
and `damp_vort` enabled, the circulation relaxes on the lid timescale
(`inv_CRAD` in seconds). Set `top_angular_momentum_reference_m2_s` in
`dynamics.forcings.sponge_layer` to prescribe the area mean of `r u` that the
sponge relaxes toward. For an ERA5 case, compute it from the initial top-layer
eastward wind, with the same area weights as the model, and keep the same
value on restart. With the key omitted, the reference is the prescribed
barotropic jet if present and zero otherwise. Thermodynamic damping alone
does not exert a torque.

The elliptic solve retains its streamfunction boundary values. Before the
wind is committed, a constant is added to the zonal covariant component at
all levels to match the predicted integral. Its physical wind increment
scales as `1/r`. This mode retains the closed latitude walls and does not
filter short waves near them.

For the 1536-longitude RLL example, use `tridiagonal` and positive
iteration counts. The example's `WRXMU` is `2 / (2π / 1536)²` and depends on
the chosen grid.

```json
{
  "dynamics": {
    "solver": {
      "w_solver_method": "tridiagonal",
      "iteration": 50,
      "initial_iterations": 1000,
      "vertical_iterations": 50,
      "WRXMU": 119523.33164131649
    }
  }
}
```

For a small Cartesian case use:

```json
{
  "dynamics": {
    "solver": {
      "w_solver_method": "tridiagonal",
      "iteration": 200,
      "WRXMU": 2.5e-7
    }
  }
}
```

#### Horizontal Poisson solver

To enable diagonally preconditioned conjugate gradients (PCG), merge this
fragment into either example above. Keep the existing vertical solver settings
and required iteration counts.

```json
{
  "dynamics": {
    "solver": {
      "horizontal_method": "pcg"
    }
  }
}
```

For periodic or Neumann boundaries, PCG removes the area-weighted mean
of the source and sets the potential's area-weighted mean to zero. In a
free-slip latitude channel, it preserves the prescribed streamfunction
wall values and includes their contribution in the right-hand side.

At a bounded latitude on a regular latitude–longitude grid, the normal
wind vanishes and the tangential shear is zero. With physical eastward
wind $u$ and $h_\lambda = a\cos\phi$, the model reflects
$u^\lambda = u/h_\lambda$ evenly across the wall. It diagnoses wall
vorticity from the curl of the final wind using $u_\lambda = h_\lambda u$.
Wall vorticity can therefore be nonzero even for a constant wall streamfunction.

PCG checks the relative L2 residual of each Jacobian-weighted system against
`pcg_relative_tolerance`. It recomputes the residual before accepting a
solution. If the iteration limit is reached, the error identifies the
potential and its remaining relative residual. Increase `pcg_max_iterations`
if the residual is still decreasing. A tolerance below the precision of the
computed stencil can prevent convergence.

In NCCL builds, paired diagonal PCG automatically replays complete batches
of eight iterations with CUDA Graphs after one warmup batch per solver. The final
partial batch, convergence checks and true residual evaluation stay outside
capture.

The following entries in `dynamics.solver` enable one geometric multigrid
V-cycle per PCG iteration for the paired streamfunction and velocity
potential solve. Cartesian grids require periodic boundaries in both
horizontal directions. Regular latitude–longitude grids require periodic
longitude and free-slip latitude walls. Keep the case's vertical solver
settings and any prescribed wall values.

```json
{
  "horizontal_method": "pcg",
  "pcg_preconditioner": "multigrid",
  "pcg_max_iterations": 200,
  "pcg_relative_tolerance": 1e-8
}
```

The example uses double precision. Multigrid halves both horizontal
dimensions while the tiles divide evenly. When a local tile can no longer
be halved, the remaining grid must fit within 262,144 cells globally.
For the 7,680 × 3,840 grid on 8 × 8 ranks, each rank assembles the
240 × 120 coarse problem and solves the remaining levels locally.
NCCL builds use device halo transfers and NCCL reductions, including the
coarse-grid assembly. Other builds use MPI.

The host checks progress after each multigrid cycle or every eight
diagonal iterations and at the limit. Rank zero reports multigrid iteration
counts and true relative residuals for the first ten solves and every
hundredth solve. A converged potential stops updating independently.
Adaptive solves run outside the fixed-iteration CUDA graphs.

### `dynamics.forcings.sponge_layer`

An enabled sponge uses the original linear profile by default. Set
`profile` to `"exponential"` for exponential damping, including when
continuing a run that used that profile. Both time settings are in
**seconds**. A smaller value means stronger damping.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `enable` | bool | `false` | Enable the upper sponge. |
| `profile` | string | `"linear"` | Select `"linear"` or `"exponential"`. |
| `vertical_velocity_profile` | string | `"none"` | Select `explicit_w`, `implicit_w`, `sin_squared`, or `implicit_momentum` for additional damping. |
| `vertical_velocity_rate_s_inv` | real | omitted | Positive rate scale in s⁻¹. Required for `sin_squared`. For `implicit_w`, omitting it retains the legacy scale `1 / dt_s`. |
| `theta_mean_timescale_s` | real | omitted | With `damp_thermo` enabled, relax only potential temperature toward a local running mean. Supply a positive averaging time in seconds. The restart stores the mean. |
| `damp_thermo` | bool | `true` | Relax `th` and `qv` toward their background profiles and damp active P3 scalars toward zero at `z_mid`. |
| `damp_vort` | bool | `true` | Enable drag on top-boundary `zeta` and predicted top angular momentum. Also sets the default for `damp_horizontal_vort`. RLL uses the background-relative top vorticity when available. |
| `damp_horizontal_vort` | bool | value of `damp_vort` | Relax `xi` and `eta` on interior `z_up` faces in the sponge layer. Both default to relaxation toward zero. |
| `preserve_zonal_mean_eta` | bool | `false` | When horizontal damping is active, relax `eta` toward its global longitude mean at each latitude and height. The `xi` tendency is unchanged. |
| `sponge_layer_base` | real | `-1` | Set explicitly in meters at or above the lower boundary and strictly below the physical lid. Omit for `implicit_momentum`. |
| `base_timescale_s` | real | `1800` | Positive finite relaxation time at the base for the exponential profile only. |
| `inv_CRAD` | real | `60` | Positive finite relaxation time at the top. The model takes its reciprocal to compute the rate. |
| `top_angular_momentum_reference_m2_s` | real | omitted | Finite reference for the area-mean relative axial angular momentum at the top, in m²/s. Applies when top angular momentum prediction and `damp_vort` are enabled. |

For `implicit_w`, `explicit_w` and `sin_squared`, select `profile = "exponential"`
and disable both vorticity drags. The first option incorporates damping into
the vertical wind solve on Cartesian grids (tridiagonal or Jacobi) and in
spatial RLL runs. It requires wind recovery and a base above the terrain.
For `implicit_w`, let `f` increase linearly from zero at the sponge base to
one at the highest interior vertical wind level. The rate is
`gamma = vertical_velocity_rate_s_inv * 100 f² / (1 + 100 f²)`. Set the scale
to `0.1` s⁻¹ to keep the same strength as the 10 s default when increasing
the step ceiling to 20 s. The rate at the highest interior W face is then
`0.1 × 100 / 101` s⁻¹, corresponding to a relaxation time of 10.1 s.

To limit abrupt increases at the sponge base, the second interior W face
at or above the base uses the smaller of its calculated rate and the rate
interpolated in height between the first and third faces. This adjustment
requires at least three interior W faces in the sponge and leaves the
exponential thermal profile unchanged.
The solver multiplies the horizontal
part of the vertical wind equation by `1 + dt * gamma` and applies the curl
of the same drag once before recovering horizontal winds. Set `damp_thermo`
to `false` for vertical wind damping alone.

Both `explicit_w` and `sin_squared` use a vorticity tendency derived from
vertical velocity. For `sin_squared`, also set a positive
`vertical_velocity_rate_s_inv`.

The experimental `implicit_momentum` option also moves vertical momentum
diffusion and surface stress into a column solve and repeats wind recovery.
It requires RLL, turbulence and predicted top angular momentum. Disable
thermal and vorticity damping. Set the fractional base with `nub` (default
`0.6`). Both `horizontal_cfl_limit` and `vertical_cfl_limit` default to `false`.

To damp horizontal vorticity while leaving top `zeta` and angular momentum
free of sponge drag, set `damp_vort` to `false` and `damp_horizontal_vort`
to `true`. The `CGR_vort` output describes the direct vorticity profile.
It does not report the implicit vertical wind drag. The startup log reports
which fields use the sponge.

On a regular latitude-longitude grid, `preserve_zonal_mean_eta` applies
`-CGR_vort * (eta - mean_x(eta))` using all physical longitudes. This
leaves the zonal-mean vertical shear unchanged by the direct sponge tendency.
Zonally symmetric disturbances in `eta` also receive no direct damping.

Both profiles have zero damping below the configured base. The top-boundary
`zeta` rate is `1 / inv_CRAD` for either profile.

**Linear** uses the midpoint immediately below the first active thermodynamic
level as `z0` and the highest physical midpoint as `z1`. The rate is
`(z - z0) / (z1 - z0) / inv_CRAD`. The same two midpoints define the ramp
for both `z_mid` and `z_up`. If the base is above the highest midpoint,
only the top-boundary damping applies.

**Exponential** starts at `1 / base_timescale_s` at the configured base.
For a fractional height `f = (z - base) / (top - base)` within the layer,
the rate in inverse seconds is `(base_timescale_s / inv_CRAD)^f / base_timescale_s`.
At the lid the default rate is 30 times the base rate. The lid is the last
physical `z_up`. On a stretched grid, use the initialized heights when
choosing the base. The startup log prints both heights and timescales.

For RLL mountains, supply a text sounding or a 3-D NetCDF atmosphere and set
the base above `dz`. Uniform RLL levels also require `base < (nz - 1.5) * dz`.
The following example selects exponential damping for stretched terrain.

```json
{
  "dynamics": {
    "forcings": {
      "sponge_layer": {
        "enable": true, "damp_thermo": true, "damp_vort": true,
        "profile": "exponential",
        "sponge_layer_base": 24164.48275862069,
        "base_timescale_s": 1800.0,
        "inv_CRAD": 60.0
      }
    }
  }
}
```

### `dynamics.forcings.random_perturbation`

Useful for triggering convection in otherwise smooth initial states.
With variable steps, the model draws one perturbation per `dt_s` interval
using the base-step index. Reducing the step preserves the forcing cadence.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `enable` | bool | `false` | Turns random forcing on. |
| `time_s` | real | `50.0` | Apply perturbations until this simulated time. |
| `amplitude` | real | `1.0` | Perturbation magnitude. |
| `z_start_m`, `z_end_m` | real | `0` | Vertical layer where perturbations are applied. |
| `random_seed` | int | `12345` | Seed for deterministic perturbations. A seed, timestep, and global cell coordinate always produce the same value, independent of scheduling and MPI decomposition. |

Copy this block to make the perturbation settings explicit. Leave `enable`
false for the model default, or turn it on and adjust only the layer, duration,
amplitude, and seed.

```json
{
  "dynamics": {
    "forcings": {
      "random_perturbation": {
        "enable": false,
        "time_s": 50.0,
        "amplitude": 1.0,
        "z_start_m": 0.0,
        "z_end_m": 0.0,
        "random_seed": 12345
      }
    }
  }
}
```

### `dynamics.forcings.lateral_boundary_nudging`

Relaxes selected variables toward large-scale forcing near selected boundaries.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `enable` | bool | `false` | Turns nudging on. |
| `boundaries.west`, `.east`, `.south`, `.north` | bool | `false` | Which boundaries are nudged. |
| `tau_b` | real | `300.0` | Nudging timescale in seconds. |
| `offset` | real | `2500.0` | Distance from the boundary at which the nudging zone starts, in meters. |
| `width` | real | `600.0` | Width of the nudging zone, in meters. |
| `radius` | real | `2500.0` | Corner-taper radius, in meters. |
| `target_vars` | list | `["th", "qv"]` | Variables to nudge. |
| `forcing_data.time_varying` | bool | `false` | Select forcing files by time using `file_prefix` and `update_interval_s` instead of using one fixed file. |
| `forcing_data.directory` | string | `"../rundata/LS_forcings/"` | Directory containing large-scale forcing files. |
| `forcing_data.file_name_for_not_varying` | string | `"ls_forcing_constant.nc"` | File used when forcing is constant in time. |
| `forcing_data.file_prefix` | string | `"ls_forcing_"` | Prefix for time-varying forcing files. |
| `forcing_data.update_interval_s` | real | `3600.0` | Time spacing between time-varying forcing files. |

### `dynamics.forcings.areamn`

Stores and relaxes area-mean vorticity/wind reference quantities.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `enable` | bool | `false` | Turns area-mean nudging on. |
| `uvtau` | real | `0.0` | Relaxation timescale/control value. |
| `nudge_start_m` | real | `0.0` | Height in meters where nudging starts. |
| `target_source` | string | `"initial"` | Where the nudging target comes from: `initial` holds the initial-state area means, `netcdf` reads them from the forcing files. Any other value is an error. |
| `forcing_data.directory` | string | *required when `target_source` is `netcdf`* | Directory containing the forcing files. |
| `forcing_data.file_prefix` | string | `"ls_forcing_"` | Prefix for the forcing files. |
| `forcing_data.update_interval_s` | real | `3600.0` | Time spacing between forcing files. Must be positive. |

Copy this complete default forcing block when you want every forcing setting to
be explicit. All forcings remain off until their individual `enable` key is set
to `true`.

```json
{
  "dynamics": {
    "forcings": {
      "sponge_layer": {
        "enable": false,
        "profile": "linear",
        "damp_thermo": true,
        "damp_vort": true,
        "sponge_layer_base": -1.0,
        "inv_CRAD": 60.0
      },
      "random_perturbation": {
        "enable": false,
        "time_s": 50.0,
        "amplitude": 1.0,
        "z_start_m": 0.0,
        "z_end_m": 0.0,
        "random_seed": 12345
      },
      "lateral_boundary_nudging": {
        "enable": false,
        "boundaries": {
          "west": false, "east": false, "south": false, "north": false
        },
        "tau_b": 300.0,
        "offset": 2500.0,
        "width": 600.0,
        "radius": 2500.0,
        "target_vars": ["th", "qv"],
        "forcing_data": {
          "time_varying": false,
          "directory": "../rundata/LS_forcings/",
          "file_name_for_not_varying": "ls_forcing_constant.nc",
          "file_prefix": "ls_forcing_",
          "update_interval_s": 3600.0
        }
      },
      "areamn": {
        "enable": false,
        "uvtau": 0.0,
        "nudge_start_m": 0.0,
        "target_source": "initial"
      }
    }
  }
}
```

### `dynamics.prognostic_variables`

An object whose keys are field names. Each names the tendency terms that advance it and the schemes each term uses.

```json
{
  "dynamics": {
    "prognostic_variables": {
      "th": {
        "tendency_terms": {
          "advection": {
            "enable": true,
            "temporal_scheme": "AdamsBashforth2",
            "spatial_scheme": "Takacs"
          }
        }
      }
    }
  }
}
```

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `<var>.tendency_terms` | object | *(none)* | Terms to apply. Term names: `advection`, `buoyancy`, `stretching`, `twisting`, `coriolis`. An unknown name is an error. |
| `<var>.tendency_terms.<term>.enable` | bool | `true` | Skip the term when false. A disabled term is reported as `[Disabled]` at startup. |
| `<var>.tendency_terms.<term>.spatial_scheme` | string | *required* | `Takacs`, `MUSCL`, or `weno5`. |
| `<var>.tendency_terms.<term>.temporal_scheme` | string | `"AdamsBashforth2"` | `AdamsBashforth2`, `ForwardEuler`, or `SSPRK2`. |
| `<var>.tendency_terms.<term>.scheme_options` | object | *(none)* | Scheme-specific options; see below. |

Check variable names carefully. The RLL jet and mountain modes reject unsupported variables and tendencies. Common prognostic variables are `th`, `xi`, `eta`, `zeta`, `qv`, `qc`, `qr`, `qi`, `qm`, `nc`, `nr`, `ni`, and `bm`. P3-related fields should be present when P3 is enabled.

Coriolis is a special case: it is enabled only when **all three** of `xi`, `eta`, and `zeta` set `tendency_terms.coriolis.enable` to true. Enabling it on one or two of them leaves it off.

#### Scheme pairing rules

Rejected combinations stop the run at startup rather than silently degrading:

| Spatial scheme | Requires | Allowed on |
| --- | --- | --- |
| `Takacs` | — | any prognostic field and term |
| `MUSCL` | `temporal_scheme: SSPRK2` | advection of a thermodynamic scalar or configured tracer |
| `weno5` | `temporal_scheme: SSPRK2`, `grid.n_halo_cells >= 3`, and advection as the field's only enabled term | advection of a configured passive tracer |

`SSPRK2` is only available with `MUSCL` or `weno5`.

#### `scheme_options` for MUSCL

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `limiter` | string | `"vanLeer"` | The only supported limiter. |
| `lower_bound` | real | `0.0` | Nonnegative floor applied by the limiter. |
| `max_cfl` | real | `0.9` | CFL cap; must be greater than zero. |

Use MUSCL only for the **advection** of one thermodynamic scalar or configured
tracer. Its temporal scheme must be `SSPRK2`, and that field cannot have any
other enabled tendency. Merge this into a copied case; the `grid` block shows
the minimum halo requirement and must retain the case's other grid keys.

```json
{
  "grid": {
    "n_halo_cells": 2
  },
  "dynamics": {
    "prognostic_variables": {
      "th": {
        "tendency_terms": {
          "advection": {
            "enable": true,
            "temporal_scheme": "SSPRK2",
            "spatial_scheme": "MUSCL",
            "scheme_options": {
              "limiter": "vanLeer",
              "lower_bound": 0.0,
              "max_cfl": 0.9
            }
          }
        }
      }
    }
  }
}
```

#### `scheme_options` for WENO5

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `epsilon` | real | `1.0e-6` | Nonlinear-weight epsilon; must be finite and positive. No other key is accepted here. |

WENO5 is only for passive-tracer advection. It requires `SSPRK2`, no other
enabled tendency for that tracer, and at least three halo cells. Each MPI rank
also needs at least three physical x and y cells when those directions have
more than one global cell.

```json
{
  "grid": {
    "n_halo_cells": 3
  },
  "dynamics": {
    "tracers": {
      "tracer1": {
        "enable": true,
        "tendency_terms": {
          "advection": {
            "enable": true,
            "temporal_scheme": "SSPRK2",
            "spatial_scheme": "weno5",
            "scheme_options": {
              "epsilon": 1.0e-6
            }
          }
        }
      }
    }
  }
}
```

The WENO5 coefficients assume uniform spacing, so only the uniform horizontal x and y directions use WENO reconstruction. Vertical tracer transport retains the existing Takacs scheme, including its stretched-grid metric and boundary handling. The default epsilon is the reference value used for regression testing; because it is dimensional, simulations with very different tracer magnitudes or floating-point precision may need to configure it. WENO5 is not available for vorticity or other dynamical-core advection.

### `dynamics.tracers`

An object of passive tracers, each allocated as a 3-D field and advanced by the advection configuration given under the same key.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `<name>.enable` | bool | `true` | Skip the tracer entirely when false. |
| `<name>.source.enable` | bool | `true` when `source` is present | Allocate a companion `<name>_source` tendency field, read from the spatial NetCDF file alongside the tracer itself. |
| `<name>.tendency_terms` | object | *(none)* | Same shape as a prognostic variable, but **advection is the only supported term**. |

Tracer names are validated against every field VVMex allocates and every name reserved by the initial-condition and output formats, and against internal suffixes (`d_*`, `fe_tendency_*`, `*_m`, `*_ls`). A collision is an error at startup, not a silent overwrite.

## `physics`

Copy this default physics block, then enable only the packages needed by the
case. `column_chunk_size` is deliberately omitted: its default is every column
on the rank, so no fixed number is correct for all runs.

### `physics.p3`

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `enable_p3` | bool | `false` | Enables P3 microphysics. |
| `column_chunk_size` | int | local `nx * ny` | Maximum columns processed at once on each rank. Must be positive; capped at local column count. Set a smaller value to reuse P3 work arrays between chunks and reduce memory use. Previous-step th/qv history is retained in model fields. |
| `make_lookup_table` | bool | `false` | Generate the P3 lookup table instead of reading the shipped one. |
| `do_predict_nc` | bool | `true` | Predict cloud droplet number concentration. |
| `do_prescribed_ccn` | bool | `false` | Use prescribed CCN. |
| `output_stage_diagnostics` | bool | `false` | Register P3 stage fields such as `qc_before_p3` and `qc_after_p3`. Add desired names to `output.fields_to_output`. The default P3 bubble shear profile also enables these fields. |
| `max_total_ni` | real | `2000.0e3` | Cap on total ice number concentration (m⁻³). |

For a 3-D RLL cold start, list any available `qc`, `qi`, `nc` and `ni` in
`netcdf_reader.variables_to_read.3d`. P3 preserves supplied number mixing
ratios (kg⁻¹). It estimates each omitted number from the corresponding mass
using radii of 10 µm for droplets and 50 µm for solid ice. The estimated
`ni` is capped at `max_total_ni / ρ` using the local P3 air density.
Restart uses the checkpoint values.

### `physics.microphysics`

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `engine` | string | `"none"` | `none` or `cleo`. `cleo` enables the CLEO super-droplet microphysics; P3 is still switched by `physics.p3.enable_p3`, and enabling both is an error. |

### `physics.microphysics.aerosol`

The initial dry aerosol, shared by the microphysics schemes. At present only
the CLEO input generator reads it.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `geometric_mean_radius_m` | real array | required | Geometric mean dry radius of each lognormal mode [m]. |
| `geometric_stddev` | real array | required | Geometric standard deviation of each mode. |
| `number_conc_per_m3` | real array | required | Number concentration of each mode [m-3]. |

The three arrays have one entry per mode and the same length.

### `physics.microphysics.cleo`

Read only when `engine` is `cleo`. See [CLEO super-droplet microphysics](cleo.md)
for the workflow; the input binaries must be regenerated with
`tools/cleo/gen_cleo_inputs.py` whenever the grid or the superdroplet and
aerosol settings change.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `init_gbx_path` | string | required | Gridbox-boundary binary written by the generator. |
| `init_supers_path` | string | required | Initial-superdroplet binary written by the generator; its superdroplet count is read from the file. |
| `average_over_y` | bool | `false` | Quasi-2-D runs only: feed back the y mean of every column. Requires y undivided across ranks. |
| `timesteps_s.condensation` | real | required | Condensation substep [s]. |
| `timesteps_s.collision` | real | required | Collision substep [s]. |
| `timesteps_s.motion` | real | required | Superdroplet motion step [s]. |
| `timesteps_s.coupling` | real | required | Interval between VVMex–CLEO exchanges [s]; must not be shorter than `simulation.dt_s`, and `simulation.total_time_s` must be a whole number of it. |
| `timesteps_s.observation` | real | required | Interval of CLEO's zarr output [s]; need not be a multiple of `coupling`. |
| `superdroplets.rank_capacity_factor` | real | `1.5` | Each rank's superdroplet storage as a multiple of what it starts with, as room for superdroplets migrating in. |
| `process.enable_condensation` | bool | `true` | Condensation and evaporation. |
| `process.enable_collision` | bool | `true` | Collision–coalescence, rebound and breakup. |
| `process.collision_seed` | int | `0` | Seed of the collision random numbers; `0` seeds from the system. |
| `process.breakup_nfrags` | real | `5.0` | Mean number of fragments per breakup (> 2.5). |
| `process.condensation.do_alter_thermo` | bool | `true` | Let condensation change temperature and vapour, i.e. feed back on `th` and `qv`. |
| `process.condensation.maxniters` | int | `100` | Maximum implicit-solver iterations. |
| `process.condensation.MINSUBTSTEP` | real | `1e-5` | Minimum adaptive substep of the condensation solver [s]. |
| `process.condensation.rtol`, `atol` | real | `0.0`, `0.01` | Condensation solver tolerances. |
| `diagnostics.cloud_min_radius_um` | real | `1.0` | Superdroplets below this radius are haze and are left out of `qc`/`nc`. |
| `diagnostics.rain_min_radius_um` | real | `40.0` | Superdroplets at or above this radius are rain (`qr`/`nr`). |
| `output.zarrbasedir` | string | `"vvm_sol.zarr"` | CLEO's zarr store, relative to `output.output_dir`. |

CLEO requires `max(condensation, collision) <= min(coupling, motion, observation)`
and rounds every step to 0.01 s.

The generator alone reads `superdroplets.per_gridbox`, `seed_below_z_m`
(`null` seeds every gridbox), `radius_min_m`, `radius_max_m`,
`numconc_tolerance`, `common_multiplicity`, `wet_scale` and `seed`, together
with [`physics.microphysics.aerosol`](#physicsmicrophysicsaerosol). The same JSON
and CLEO checkout give the same binaries byte for byte. When `seed` is missing or
`null`, the generator draws one and writes it into the JSON.

### `physics.turbulence`

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `enable_turbulence` | bool | `false` | Enables subgrid diffusion of momentum and scalars, including P3 fields. |
| `minimum_diffusivity_m2_s` | real | `1.0` | Shared nonnegative floor in m²/s for directions without an override. |
| `minimum_horizontal_diffusivity_m2_s` | real | shared floor | Horizontal floor for momentum (`RKM`) and scalars (`RKH`). |
| `minimum_vertical_diffusivity_m2_s` | real | shared floor | Vertical floor for momentum (`RKZ`) and scalars (`RKQ`). |
| `coefficient_cap.enable` | bool | `false` | Limit explicit momentum and heat diffusivities on Cartesian and generalized grids. |
| `coefficient_cap.safety_factor` | real | `0.8` | When enabled, must be finite and strictly between 0 and 1. |

All four floors default to 1 m²/s. Existing configurations that specify only
`minimum_diffusivity_m2_s` keep that value in both directions. A directional
override changes only the named direction.

Both directions start from the same closure values. Each applies its own floor
before the common upper limits. The cell-volume limit is
`0.8 * (cell_area * nominal_dz)^(2/3) / dt`. The optional additional cap in m²/s is
`safety_factor / (dt * (H + V))`, where `dt` is the current step and `H` and `V` are the horizontal
and vertical unit-diffusivity rate bounds. The horizontal bound includes the
absolute contribution of the mixed derivatives at each face. It reduces to the
normal-difference bound when the off-diagonal inverse metric vanishes.
The model reports `Km_Kh_cap_m2_s` at startup.

```json
{
  "physics": {
    "turbulence": {
      "enable_turbulence": true,
      "minimum_horizontal_diffusivity_m2_s": 1.0,
      "minimum_vertical_diffusivity_m2_s": 1.0,
      "coefficient_cap": { "enable": true, "safety_factor": 0.8 }
    }
  }
}
```

### `physics.surface_process`

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `enable` | bool | `false` | Enables the surface process wrapper. |
| `frequency_s` | real | `1` | Surface/land/ocean call frequency in seconds. Use an integer multiple of `simulation.dt_s`. |
| `land_scheme` | string | `"none"` | `none` or `noahlsm`. `noahlsm` calls the Fortran Noah land model on land points. |
| `slope_classification` | string | `"zobler"` | Select the `slopetype` coding used by the input file. Options are `"zobler"` and `"percent_bins"`. |
| `ocean_scheme` | string | `"none"` | `none`, `sflux_2d`, `sflux_tc_2d`, or `tco_ocean`. |

For `land_scheme = "noahlsm"`, use these 2-D inputs on land cells (`sea_land_ice_mask = 1`).

| Field | Type or units | Accepted values |
| --- | --- | --- |
| `vegtype` | Integer code | MODIS IGBP 1–20, excluding 17 (water). |
| `soiltype` | Integer code | STATSGO 1–19. Noah replaces 14 (water) with the nearest valid land soil. |
| `slopetype` | Integer code | Class 1–9 according to `slope_classification`. |
| `gvf`, `shdmin`, `shdmax`, `albedo` | % | 0–100. |
| `lai` | m²/m² | Zero or greater. |

Use `"zobler"` for files from `generate_init_nc.py`. Classes 1–3 represent 0–8%, 8–30% and above 30%. Classes 4–7 represent mixed slopes, 8 is unused and 9 denotes glacial ice.

Select `"percent_bins"` only for files with slope breaks at 8, 16, 30, 45, 60, 90, 120 and 150%. For example, class 9 then means a slope above 150%.

For older P3 checkpoints without accumulated precipitation, restart at a multiple of `frequency_s`.

Choosing `sflux_2d` or `sflux_tc_2d` uses the C++ surface-flux implementation for ocean points and disables the ocean part inside the land process. `grid.vertical_coordinate_type: rcemip` also relaxes the surface wind-speed floor from `1e-3` to `1`.

### `physics.rrtmgp`

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `enable_rrtmgp` | bool | `false` | Enables RRTMGP radiation. When on, `th` additionally integrates a forward-Euler radiative tendency. |
| `rad_frequency_s` | real | `1.0` | Radiation call frequency in seconds. Use an integer multiple of `simulation.dt_s`. |
| `column_chunk_size` | int | all columns on the rank | Columns processed per chunk. Larger is usually faster but uses more memory; tune with domain size and rank count. |
| `pool_size_multiplier` | real | `1.0` | Scales the radiation memory pool. |
| `active_gases` | list | `["h2o","co2","o3","n2o","co","ch4","o2","n2"]` | Gases passed to RRTMGP. |
| `do_aerosol_rad` | bool | `false` | Include aerosol optics. |
| `extra_clnsky_diag` | bool | `false` | Extra clean-sky diagnostics. |
| `extra_clnclrsky_diag` | bool | `false` | Extra clean-clear-sky diagnostics. |

The optional path keys `coefficients_file_sw`, `coefficients_file_lw`,
`cloud_optics_file_sw` and `cloud_optics_file_lw` override the shortwave
and longwave gas and cloud files under the build's `VVM_ROOT/rundata/rrtmgp/`.

#### Prescribed gas volume mixing ratios

Surface values, mol/mol. Used for any gas in `active_gases` that the model does not carry itself.

| Key | Default | | Key | Default |
| --- | --- | --- | --- | --- |
| `co2vmr` | `355.03e-6` | | `o2vmr` | `0.209` |
| `n2ovmr` | `320e-9` | | `n2vmr` | `0.7906` |
| `ch4vmr` | `1700e-9` | | `f11vmr` | `0.0` |
| `covmr` | `1.0e-7` | | `f12vmr` | `0.0` |
| `o3vmr` | `0.3017e-7` | | | |

#### Sun and calendar

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `time.year`, `.month`, `.day`, `.hour`, `.minute`, `.second` | int | `-9999` | Calendar start time driving the solar cycle. `-9999` leaves the component unset. Note `time.hour` is also read by the output layer (defaulting to `16` there) to derive the GrADS start hour as `(hour + 8) % 24`. |
| `orbital_eccentricity` | real | `-9999.0` | Override Earth's orbital eccentricity. Values below zero mean "use the default orbit". |
| `orbital_obliquity` | real | `-9999.0` | Override the obliquity. |
| `orbital_mvelp` | real | `-9999.0` | Override the moving vernal equinox longitude of perihelion. |
| `fixed_total_solar_irradiance` | real | `-9999.0` | When positive, prescribes an invariant TOA solar constant (W m⁻²) instead of the orbital one. For idealized experiments such as RCE. |
| `fixed_solar_zenith_angle` | real | `-9999.0` | When positive, this value is used directly as the cosine of the solar zenith angle for every column, bypassing the orbital calculation. |


```json
{
  "physics": {
    "p3": {
      "enable_p3": false,
      "make_lookup_table": false,
      "do_predict_nc": true,
      "do_prescribed_ccn": false,
      "max_total_ni": 2000000.0
    },
    "turbulence": { "enable_turbulence": false },
    "surface_process": {
      "enable": false,
      "frequency_s": 1.0,
      "land_scheme": "none",
      "ocean_scheme": "none"
    },
    "rrtmgp": {
      "enable_rrtmgp": false,
      "rad_frequency_s": 1.0,
      "pool_size_multiplier": 1.0,
      "active_gases": ["h2o", "co2", "o3", "n2o", "co", "ch4", "o2", "n2"],
      "co2vmr": 0.00035503,
      "o2vmr": 0.209,
      "n2ovmr": 3.2e-7,
      "n2vmr": 0.7906,
      "ch4vmr": 1.7e-6,
      "f11vmr": 0.0,
      "f12vmr": 0.0,
      "covmr": 1.0e-7,
      "o3vmr": 3.017e-8,
      "time": {
        "year": -9999, "month": -9999, "day": -9999,
        "hour": -9999, "minute": -9999, "second": -9999
      },
      "orbital_eccentricity": -9999.0,
      "orbital_obliquity": -9999.0,
      "orbital_mvelp": -9999.0,
      "fixed_total_solar_irradiance": -9999.0,
      "fixed_solar_zenith_angle": -9999.0
    }
  }
}
```

## `optimization`

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `cuda_graph_multigrid` | bool | `true` with NCCL | Capture PCG multigrid V-cycles and exchange only the faces used by the smoother. Set to `false` to disable replay for multigrid. Ignored without NCCL. |
| `cuda_graph_halo_exchange` | list | *(none)* | Fields whose halo exchange is captured into a CUDA graph, e.g. `["u", "w", "xi", "eta", "zeta", "th"]` plus hydrometeors. Ignored on CPU builds. |

Only include fields that exist in the current state and are exercised by the run. If you disable a physics package, remove its fields from the list unless the code still allocates them for your case.

## `performance.stability_diagnostics`

Set this boolean to `true` for short Cartesian or regular latitude-longitude runs. It defaults
to `false`. Each `[Stability]` line identifies the step being attempted and its
target time. An entry like `Tmin_K=208@r6(46,0,6102)` gives the value, compute
rank and zero-based global indices in `(k,j,i)` order. Nonfinite values take
priority over finite extrema. The scan excludes halos and includes terrain-filled
levels because P3 packs those levels too.

The checks report minimum air temperature before and after P3 and wind recovery.
Wind checks also report peak absolute U, V and W in m/s and the maximum local
Courant sum `dt * (abs(u)/dx + abs(v)/dy + abs(w)/dz)` on the positive faces.
This sum is a diagnostic estimate. The stability limit depends on the scheme.
After recovery, `absDU`, `absDV` and `absDW` are the largest absolute pointwise
changes across recovery. Each metric has its own location.

The checks store three local wind volumes and synchronize the compute ranks
at each report. Disable them for throughput measurements.

## `performance.timing`

Controls the built-in timing instrumentation. All optional.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `enable` | bool | `true` | Collect timers at all. |
| `warmup_steps` | int | `0` | Skip this many steps before any timer records, so JIT, first-touch allocation and graph capture do not land in the averages. |
| `fence_gpu` | bool | `false` | Fence the device around each timed region. Gives correct per-region GPU times at the cost of removing asynchrony — use it for attribution, not for headline throughput numbers. |
| `print_interval_steps` | int | `0` | Print the timing report every N steps. `0` prints only at the end of the run. |
| `reset_after_interval_print` | bool | `false` | Zero the accumulators after each interval print, so each report covers only the interval rather than the run so far. |

Copy this block when you need explicit timing controls:

```json
{
  "performance": {
    "timing": {
      "enable": true,
      "warmup_steps": 0,
      "fence_gpu": false,
      "print_interval_steps": 0,
      "reset_after_interval_print": false
    }
  }
}
```

## `constants`

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `gravity` | real | *required* | Gravitational acceleration. |
| `Rd` | real | *required* | Dry-air gas constant. |
| `Cp` | real | *required* | Heat capacity at constant pressure. |
| `Lv` | real | *required* | Latent heat of vaporization. |
| `P0` | real | *required* | Reference pressure. |
| `PI` | real | *required* | Pi. |
| `OMEGA` | real | `7.292e-5` | Earth rotation rate, used by the default latitude-dependent Coriolis parameter. |

### Coriolis on an f- or beta-plane

Present `constants.coriolis_parameter` and the latitude-dependent formula is replaced by a plane approximation, `f = f0 + beta * (y - y_ref)`. Absent, the sphere formula using `OMEGA` is used, so existing configurations are unchanged.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `coriolis_parameter` | real | *(absent)* | `f0`. Its **presence** is what switches on the plane approximation. |
| `coriolis_beta` | real | `0.0` | Meridional gradient of `f`. Left at zero this is an f-plane. |
| `coriolis_reference_y_m` | real | domain centre | `y_ref`, in meters. |

Change constants only for controlled sensitivity experiments.

These are the required constants and the default Earth rotation rate. Copy the
block only when creating a case from scratch; ordinary cases should retain the
values already supplied by the chosen default case.

```json
{
  "constants": {
    "gravity": 9.806,
    "Rd": 287.04,
    "Cp": 1004.5,
    "Lv": 2500000.0,
    "P0": 100000.0,
    "PI": 3.14159265,
    "OMEGA": 7.292e-5
  }
}
```

## Keys that look real but are not read

These appear in some shipped sample configurations and have no effect. They are listed so you do not spend time tuning them:

| Key | Status |
| --- | --- |
| `output.enable_netcdf` | Never read. Output engine selection is `output.engine` alone. |
| `optimization.cuda_graph_solver` | Never read. See `optimization.cuda_graph_halo_exchange` and `optimization.cuda_graph_multigrid`. |
| `constants.PSFC` | Never read. A `PSFC` parameter view is allocated but nothing assigns it from the configuration. Surface pressure comes from the sounding profile. |

## Consistency checklist

Before submitting a long run, check:

- `physics.rrtmgp.rad_frequency_s`, `physics.surface_process.frequency_s`, and `simulation.output_interval_s` are sensible multiples of `simulation.dt_s`.
- Every `output.fields_to_output` name is allocated by the selected dynamics/physics configuration.
- If `output.engine` is `SST`, submit with `submit.py --io N`. If it is `HDF5` or `BP5`, omit `--io`.
- The active horizontal grid has at least three halo cells if any tracer uses `weno5`.
- If `restart.enable` is true, the restart file stores `model_time_s`/`model_step` (or an elapsed-seconds `time`); otherwise set `restart.legacy_time_s` explicitly. Filename fallback requires explicit opt-in.
- The NetCDF variables listed in `netcdf_reader.variables_to_read.2d` exist in `netcdf_reader.source_file`.
- P3 hydrometeor variables are present in `dynamics.prognostic_variables` when `physics.p3.enable_p3` is true.
- With `physics.microphysics.engine: "cleo"`, P3 is off and the CLEO binaries were generated from this same JSON.
- CUDA graph field lists match the fields actually allocated in the run.
- Optional keys you added are spelled exactly as in this page — a typo is silently ignored.

## CMake and environment

Library paths and compilers are **not** set in this JSON file. Use `CMakePresets.json` and CMake cache variables for HDF5, NetCDF, PnetCDF, NVHPC, Kokkos, and MPI (see [Quick Start](../quick-start.md)).
