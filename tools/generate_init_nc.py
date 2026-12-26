# ========================================================================================
# This program can read your configuration and generate the corresponding land variables.
# Easily switch between Real Taiwan Topography and Idealized Experiment setup.
# ========================================================================================

import json
import os
import sys

import netCDF4 as nc
import numpy as np
from scipy import stats

VVM_ROOT = os.environ.get("VVM_ROOT")
if not VVM_ROOT:
    print("[Error] Can't find environment variable `VVM_ROOT`! ")
    print("Please set your VVM_ROOT such as: ")
    print("  export VVM_ROOT=/path/to/VVMex")
    print("[Recommend] add it to envs/<your_env_scripts> or bashrc/zshrc")
    sys.exit(1)

os.chdir(VVM_ROOT)
print(f"[Info] Change to VVM_ROOT: {VVM_ROOT}")

CONFIG_PATH = os.environ.get('VVM_CONFIG_PATH', './rundata/input_configs/rll_tropical/rll_tropical_0.5.json')
SOURCE_TW_DATA = './rundata/land/topolsm_TW.nc'

with open(CONFIG_PATH, 'r') as f:
    config = json.load(f)

# ==============================================================================
# Experimental Mode Switch (User Toggle)
# ==============================================================================
# Set to True : Read high-resolution Taiwan topography and perform coarsening
# Set to False: Enter "Idealized Simulation" mode for user-defined ridge & land types
USE_TAIWAN_TOPO = False

# ==============================================================================
# Configuration Compatibility Layer
# ==============================================================================
# New schema:
#   grid.horizontal.{nx, ny, n_halo_cells, geometry, topology, ...}
#   grid.vertical.{nz, type, dz, dz1, ...}
#
# Legacy schema (still supported):
#   grid.{nx, ny, nz, dx, dy, dz, dz1, n_halo_cells,
#         vertical_coordinate_type, rcemip_grid_data_path, ...}
#
# Keep all schema translation here. The initialization logic below should only
# consume the normalized GRID_CONFIG object.
LEGACY_EARTH_RADIUS_M = 6.37E6


def _as_mapping(value, path):
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"Configuration '{path}' must be an object")
    return value


def _first_not_none(*values):
    for value in values:
        if value is not None:
            return value
    return None


def _require_positive_int(value, path):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(f"Configuration '{path}' must be a positive integer")
    return int(value)


def _require_positive_float(value, path):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"Configuration '{path}' must be a positive number")
    value = float(value)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"Configuration '{path}' must be a positive finite number")
    return value


def _validate_bounds(bounds, path, lower_limit=None, upper_limit=None):
    if (not isinstance(bounds, (list, tuple)) or len(bounds) != 2 or
            any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in bounds)):
        raise ValueError(f"Configuration '{path}' must contain exactly two numeric values")

    lower = float(bounds[0])
    upper = float(bounds[1])
    if not np.isfinite(lower) or not np.isfinite(upper) or upper <= lower:
        raise ValueError(f"Configuration '{path}' must be finite and strictly increasing")
    if lower_limit is not None and lower < lower_limit:
        raise ValueError(f"Configuration '{path}' lower bound must be >= {lower_limit}")
    if upper_limit is not None and upper > upper_limit:
        raise ValueError(f"Configuration '{path}' upper bound must be <= {upper_limit}")
    return (lower, upper)


def resolve_grid_configuration(experiment_config):
    """Normalize the new and legacy grid schemas into one internal structure."""
    grid = _as_mapping(experiment_config.get('grid'), 'grid')
    if not grid:
        raise ValueError("Missing required configuration object 'grid'")

    horizontal_present = 'horizontal' in grid
    vertical_present = 'vertical' in grid
    horizontal = _as_mapping(grid.get('horizontal'), 'grid.horizontal')
    vertical = _as_mapping(grid.get('vertical'), 'grid.vertical')

    # Each field independently falls back to the legacy location. This also
    # permits a transitional/mixed config while users migrate existing cases.
    nx = _require_positive_int(
        _first_not_none(horizontal.get('nx'), grid.get('nx')),
        'grid.horizontal.nx (or legacy grid.nx)')
    ny = _require_positive_int(
        _first_not_none(horizontal.get('ny'), grid.get('ny')),
        'grid.horizontal.ny (or legacy grid.ny)')
    nz = _require_positive_int(
        _first_not_none(vertical.get('nz'), grid.get('nz')),
        'grid.vertical.nz (or legacy grid.nz)')
    halo = _require_positive_int(
        _first_not_none(horizontal.get('n_halo_cells'), grid.get('n_halo_cells')),
        'grid.horizontal.n_halo_cells (or legacy grid.n_halo_cells)')

    dz = _require_positive_float(
        _first_not_none(vertical.get('dz'), grid.get('dz')),
        'grid.vertical.dz (or legacy grid.dz)')
    dz1 = _require_positive_float(
        _first_not_none(vertical.get('dz1'), grid.get('dz1'), dz),
        'grid.vertical.dz1 (or legacy grid.dz1)')

    vertical_type = _first_not_none(
        vertical.get('type'), grid.get('vertical_coordinate_type'), 'default')
    if not isinstance(vertical_type, str) or not vertical_type:
        raise ValueError("Vertical coordinate type must be a non-empty string")

    rcemip_grid_data_path = _first_not_none(
        vertical.get('rcemip_grid_data_path'), grid.get('rcemip_grid_data_path'))

    geometry = _as_mapping(
        _first_not_none(horizontal.get('geometry'), grid.get('geometry')),
        'grid.horizontal.geometry')
    geometry_kind = geometry.get('kind')
    if geometry_kind is not None and not isinstance(geometry_kind, str):
        raise ValueError("Configuration 'grid.horizontal.geometry.kind' must be a string")
    geometry_kind = geometry_kind.lower() if isinstance(geometry_kind, str) else None

    dx = _first_not_none(horizontal.get('dx'), grid.get('dx'))
    dy = _first_not_none(horizontal.get('dy'), grid.get('dy'))

    longitude_bounds = None
    latitude_bounds = None
    earth_radius_m = None

    if geometry_kind in ('regular_latlon', 'latlon', 'rll'):
        longitude_bounds = _validate_bounds(
            geometry.get('longitude_bounds_deg'),
            'grid.horizontal.geometry.longitude_bounds_deg')
        latitude_bounds = _validate_bounds(
            geometry.get('latitude_bounds_deg'),
            'grid.horizontal.geometry.latitude_bounds_deg',
            lower_limit=-90.0, upper_limit=90.0)
        earth_radius_m = _require_positive_float(
            geometry.get('earth_radius_m', 6371220.0),
            'grid.horizontal.geometry.earth_radius_m')

        # dx/dy are no longer mandatory in the new RLL schema. Derive useful
        # representative physical spacings for legacy generator operations
        # (e.g. Taiwan topography coarsening). dx is the equatorial zonal
        # spacing; dy is the meridional spacing implied by configured bounds.
        if dx is None:
            dlon_deg = (longitude_bounds[1] - longitude_bounds[0]) / nx
            dx = earth_radius_m * np.deg2rad(dlon_deg)
        if dy is None:
            dlat_deg = (latitude_bounds[1] - latitude_bounds[0]) / ny
            dy = earth_radius_m * np.deg2rad(dlat_deg)

    if dx is None or dy is None:
        missing = []
        if dx is None:
            missing.append('dx')
        if dy is None:
            missing.append('dy')
        raise ValueError(
            "Horizontal spacing is required for non-regular-latlon grids; missing "
            + ', '.join(missing)
            + ". Use grid.horizontal.{dx,dy} in the new schema or grid.{dx,dy} in the legacy schema.")

    dx = _require_positive_float(dx, 'horizontal dx')
    dy = _require_positive_float(dy, 'horizontal dy')

    schema = 'nested' if horizontal_present or vertical_present else 'legacy'
    return {
        'schema': schema,
        'nx': nx,
        'ny': ny,
        'nz': nz,
        'dx': dx,
        'dy': dy,
        'dz': dz,
        'dz1': dz1,
        'n_halo_cells': halo,
        'vertical_type': vertical_type,
        'rcemip_grid_data_path': rcemip_grid_data_path,
        'geometry_kind': geometry_kind,
        'geometry': geometry,
        'earth_radius_m': earth_radius_m,
        'longitude_bounds_deg': longitude_bounds,
        'latitude_bounds_deg': latitude_bounds,
    }


def build_horizontal_coordinates(grid_config):
    """Build horizontal coordinate centers and roll offsets in degrees."""
    nx = grid_config['nx']
    ny = grid_config['ny']

    if grid_config['geometry_kind'] in ('regular_latlon', 'latlon', 'rll'):
        lon_min, lon_max = grid_config['longitude_bounds_deg']
        lat_min, lat_max = grid_config['latitude_bounds_deg']
        dlon_deg = (lon_max - lon_min) / nx
        dlat_deg = (lat_max - lat_min) / ny

        # geometry.*_bounds_deg are interpreted as cell-edge bounds; NetCDF
        # coordinates are cell centers.
        lon = lon_min + (np.arange(nx, dtype='f8') + 0.5) * dlon_deg
        lat = lat_min + (np.arange(ny, dtype='f8') + 0.5) * dlat_deg
        return lon, lat, dlon_deg, dlat_deg

    # Preserve the exact legacy pseudo lon/lat construction for Cartesian and
    # legacy configurations so existing initialization files remain unchanged.
    dx = grid_config['dx']
    dy = grid_config['dy']
    lon = ((np.arange(1, nx + 1, dtype='f8') * dx - 0.5 * (dx * nx)) /
           LEGACY_EARTH_RADIUS_M / (2.0 * np.pi) * 360.0)
    lat = ((np.arange(1, ny + 1, dtype='f8') * dy - 0.5 * (dy * ny)) /
           LEGACY_EARTH_RADIUS_M / (2.0 * np.pi) * 360.0)

    # Keep the old roll conversion exactly for legacy behavior.
    return lon, lat, dx / 111000.0, dy / 111000.0


GRID_CONFIG = resolve_grid_configuration(config)
print(f"[Info] Grid configuration schema: {GRID_CONFIG['schema']}")
if GRID_CONFIG['geometry_kind']:
    print(f"[Info] Horizontal geometry: {GRID_CONFIG['geometry_kind']}")


# ==============================================================================
# Auto-read Configuration and Create Pure Physical Grid
# ==============================================================================

NX = GRID_CONFIG['nx']
NY = GRID_CONFIG['ny']
NZ = GRID_CONFIG['nz']
DX = GRID_CONFIG['dx']
DY = GRID_CONFIG['dy']
DZ = GRID_CONFIG['dz']
DZ1 = GRID_CONFIG['dz1']
HALO = GRID_CONFIG['n_halo_cells']
NSOIL = 4


# Roll Data (User can change this). RLL coordinate bounds remain fixed.
roll_idx_x = NX // 2
roll_idx_y = 0  # GRID_CONFIG['ny']//4
print(f"[Info] Surface-field roll: x={roll_idx_x}, y={roll_idx_y} grid cells")

initial = config.get('initial_conditions', {})
if 'type' in initial:
    if 'netcdf_reader' in config:
        raise ValueError("Choose either initial_conditions.type or legacy netcdf_reader")
    if initial['type'] == 'spatial':
        raise ValueError("This surface generator cannot create a 3-D spatial atmosphere")
    reader = initial
    destination = initial.get('surface_file')
else:
    reader = config.get('netcdf_reader', {})
    destination = reader.get('source_file')
FILENAME = os.environ.get('VVM_INIT_OUTPUT', destination)
if not FILENAME:
    raise ValueError("Specify initial_conditions.surface_file or VVM_INIT_OUTPUT")
if initial.get('source_file') and os.path.realpath(FILENAME) == os.path.realpath(initial['source_file']):
    raise ValueError("The surface output would overwrite the atmospheric input")
output_directory = os.path.dirname(FILENAME)
if output_directory:
    os.makedirs(output_directory, exist_ok=True)

# Initialize 1D longitude and latitude arrays
lon_1d = np.zeros(NX, dtype='f8')
lat_1d = np.zeros(NY, dtype='f8')

# Calculate stretched vertical grid heights (z_up) - starting from 0 meters
domain = 15000.0
cz2 = (DZ - DZ1) / (DZ * (domain - DZ))
cz1 = 1.0 - cz2 * domain

z_up = np.zeros(NZ, dtype='f8')
v_coord_type = GRID_CONFIG['vertical_type']

if v_coord_type == 'taiwanvvm':
    # --- TaiwanVVM Fortran-based Vertical Coordinate Logic ---
    z_up[0] = 0.0
    for k in range(1, NZ):
        z_up[k] = z_up[k-1] + DZ

    for k in range(0, NZ):
        z_up[k] = z_up[k] * (cz1 + cz2 * z_up[k])

    KT = int((1.0 - cz1) / cz2 / 2.0 / DZ)
    kt_idx = max(0, min(KT - 1, NZ - 1))
    KT1 = int(z_up[kt_idx] / DZ1 + 0.999)

    z_up[0] = 0.0

    for K in range(2, KT1):
        kc = K - 1
        for KK in range(NZ - 1, kc, -1):
            z_up[KK] = z_up[KK-1] + DZ1
        if kc < NZ:
            z_up[kc] = z_up[kc-1] + DZ1
elif v_coord_type == 'rcemip':
    z_up[0] = 0.0  # Layer 0 is the surface (physical height 0)
    
    source_file = GRID_CONFIG['rcemip_grid_data_path']
    if not source_file:
        raise ValueError(
            "RCEMIP vertical coordinate requires 'grid.vertical.rcemip_grid_data_path' "
            "or legacy 'grid.rcemip_grid_data_path'")
    
    if not os.path.exists(source_file):
        raise FileNotFoundError(f"RCEMIP source file not found: {source_file}")
        
    with open(source_file, 'r') as f:
        lines = f.readlines()
        
    data_lines = lines[1:]
    
    for k in range(1, NZ):
        if k - 1 < len(data_lines):
            parts = data_lines[k-1].strip().split()
            if len(parts) > 0:
                z_up[k] = float(parts[0])
        else:
            z_up[k] = 2.0 * z_up[k-1] - z_up[k-2]
else:
    # --- Default VVM Logic ---
    z_up[0] = 0.0  # Layer 0 is the surface (physical height 0)
    for k in range(1, NZ):
        z_up[k] = z_up[k-1] + DZ
    for k in range(0, NZ):
        z_up[k] = z_up[k] * (cz1 + cz2 * z_up[k])

if NZ < 2 or not np.all(np.isfinite(z_up)) or not np.all(np.diff(z_up) > 0):
    raise ValueError("The configured vertical grid must contain at least two finite, increasing levels")

z_mid = np.empty(NZ, dtype='f8')
z_mid[:-1] = 0.5 * (z_up[:-1] + z_up[1:])
z_mid[-1] = z_up[-1] + 0.5 * (z_up[-1] - z_up[-2])

# ==============================================================================
# Helper Functions for Idealized Simulation
# ==============================================================================
RESERVED_MODEL_FIELD_NAMES = {
    'nx', 'ny', 'nz', 'x', 'y', 'z_mid', 'time', 'coordinates/x',
    'coordinates/y', 'coordinates/z_mid', 'Tbar', 'Tvbar', 'thbar',
    'rhobar', 'rhobar_up',
    'pbar', 'pbar_up', 'dpbar_mid', 'pibar', 'pibar_up', 'qvbar', 'U', 'V',
    'lon', 'lat', 'f', 'f_2d', 'psi', 'psinm1', 'chi', 'chinm1', 'utop',
    'vtop', 'tempu', 'tempv', 'Tg', 'th', 'qv', 'T', 'T_m', 'xi', 'eta',
    'zeta', 'u', 'v', 'w', 'u_mean', 'v_mean', 'w_mean', 'W3DNM1',
    'u_topo', 'v_topo', 'w_topo', 'xi_topo', 'eta_topo', 'R_xi', 'R_eta',
    'R_zeta', 'topo', 'ITYPEU', 'ITYPEV', 'ITYPEW', 'mask', 'height',
    'sea_land_ice_mask', 'vegtype', 'soiltype', 'slopetype', 'albedo', 'gvf',
    'lai', 'shdmax', 'shdmin', 'sm1', 'sm2', 'sm3', 'sm4', 'sl1', 'sl2',
    'sl3', 'sl4', 'qc', 'qr', 'qi', 'qm', 'nc', 'nr', 'ni', 'bm', 'qp',
    'RKM', 'RKH', 'sw_heating', 'lw_heating', 'net_heating', 'net_sw_flux',
    'net_lw_flux', 'swdn', 'lwdn', 'lwup', 'swup_toa', 'swdn_toa',
    'lwup_toa', 'lwdn_toa', 'swup_sfc', 'swdn_sfc', 'lwup_sfc', 'lwdn_sfc',
    'precip_liq_surf_mass', 'precip_ice_surf_mass', 'precip_liq_surf_flux',
    'precip_ice_surf_flux', 'diag_eff_radius_qc', 'diag_eff_radius_qi',
    'diag_eff_radius_qr', 'P_wet', 'th_perturb', 'sfc_flux_th', 'sfc_flux_qv',
    'sfc_flux_u', 'sfc_flux_v', 'hfx', 'le', 'gfx', 'sfemis', 'zorl', 'cmx',
    'chx', 'canopy', 'snwdph', 'sneqv', 'gwet', 'zrough', 'VEN2D', 'ustar',
    'molen', 'st1', 'st2', 'st3', 'st4', 'slc1', 'slc2', 'slc3', 'slc4',
    'Q1', 'Q2', 'CGR_thermo', 'CGR_vort', 'lbn_weight', 'areamn_xi0',
    'areamn_eta0', 'areamn_zeta0_top', 'areamn_local_sum_xi',
    'areamn_global_sum_xi', 'areamn_local_sum_eta', 'areamn_global_sum_eta',
    'areamn_local_sum_zeta_top', 'areamn_global_sum_zeta_top',
    'areamn_utopmn0', 'areamn_vtopmn0'
}


# width=32000. #meter, 1/8*256km
# height=1000.
# width_idx = width//DX
# idx_coastal = NX - int(width_idx*4)
# idx_start   = NX - int(width_idx*2)
# idx_top     = int(NX - width_idx)
# idx_end     = NX
# #shift_x     = int( - ( NX - idx_start) )
# shift_x     = int( - (NX//2 + idx_start) )
#
# mountain_start = NX//2
def define_tracer_initial_fields(nz, ny, nx):
    """Return identical centered square pulses for the scheme comparison."""
    square = np.zeros((nz, ny, nx), dtype="f8")
    square[
        nz // 2,
        ny // 4:3 * ny // 4,
        nx // 4:3 * nx // 4
    ] = 1.0

    return {
        "tracer1": square.copy(),
        "tracer2": square.copy(),
        "tracer3": square.copy()
    }


def define_tracer_source_fields(nz, ny, nx):
    """Return no source fields for the source-free advection comparison."""
    return {}


def validate_tracer_source_field(tracer_name, field, nz, ny, nx):
    """Validate and normalize one user-defined tracer source field."""
    try:
        field = np.asarray(field)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Tracer '{tracer_name}' returned by define_tracer_source_fields must be "
            "a rectangular numeric three-dimensional array") from error

    expected_shape = (nz, ny, nx)
    if field.shape != expected_shape:
        raise ValueError(
            f"Tracer '{tracer_name}' returned by define_tracer_source_fields has shape "
            f"{field.shape}; expected {expected_shape} in (nz, ny, nx) ordering")
    if field.dtype.kind not in ('i', 'u', 'f'):
        raise ValueError(
            f"Tracer '{tracer_name}' returned by define_tracer_source_fields "
            "must contain only numeric values")
    return field.astype('f8', copy=False)


def validate_tracer_initial_field(tracer_name, field, nz, ny, nx):
    """Validate and normalize one user-defined tracer field."""
    try:
        field = np.asarray(field)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Tracer '{tracer_name}' returned by define_tracer_initial_fields must be "
            "a rectangular numeric three-dimensional array") from error

    expected_shape = (nz, ny, nx)
    if field.shape != expected_shape:
        raise ValueError(
            f"Tracer '{tracer_name}' returned by define_tracer_initial_fields has shape "
            f"{field.shape}; expected {expected_shape} in (nz, ny, nx) ordering")
    if field.dtype.kind not in ('i', 'u', 'f'):
        raise ValueError(
            f"Tracer '{tracer_name}' returned by define_tracer_initial_fields "
            "must contain only numeric values")
    return field.astype('f8', copy=False)


def build_tracer_variables(experiment_config, nz, ny, nx, reserved_names):
    """Validate enabled tracers and return their NetCDF variable definitions."""
    dynamics = experiment_config.get('dynamics', {})
    if not isinstance(dynamics, dict):
        raise ValueError("Invalid 'dynamics' option: expected an object")

    tracers = dynamics.get('tracers', {})
    if not isinstance(tracers, dict):
        raise ValueError("Invalid 'dynamics.tracers' option: expected an object")
    prognostic_variables = dynamics.get('prognostic_variables', {})
    if not isinstance(prognostic_variables, dict):
        raise ValueError(
            "Invalid 'dynamics.prognostic_variables' option: expected an object")

    user_defined_fields = define_tracer_initial_fields(nz, ny, nx)
    if not isinstance(user_defined_fields, dict):
        raise ValueError("define_tracer_initial_fields must return a dictionary")
    user_defined_sources = define_tracer_source_fields(nz, ny, nx)
    if not isinstance(user_defined_sources, dict):
        raise ValueError("define_tracer_source_fields must return a dictionary")

    tracer_variables = {}
    for tracer_name, tracer_options in tracers.items():
        if not isinstance(tracer_options, dict):
            raise ValueError(
                f"Tracer '{tracer_name}': invalid tracer options; expected an object")

        enabled = tracer_options.get('enable', True)
        if not isinstance(enabled, bool):
            raise ValueError(f"Tracer '{tracer_name}': option 'enable' must be boolean")

        if (not tracer_name or tracer_name in reserved_names or
                tracer_name.startswith('d_') or
                tracer_name.startswith('fe_tendency_') or
                '_ls' in tracer_name or
                tracer_name.endswith('_m')):
            raise ValueError(
                f"Tracer '{tracer_name}': name collides with an existing or reserved "
                "VVMex field/NetCDF name")
        if not enabled:
            continue

        source_options = tracer_options.get('source')
        source_enabled = False
        if source_options is not None:
            if not isinstance(source_options, dict):
                raise ValueError(
                    f"Tracer '{tracer_name}': source options must be an object")
            source_enabled = source_options.get('enable', True)
            if not isinstance(source_enabled, bool):
                raise ValueError(
                    f"Tracer '{tracer_name}': source option 'enable' must be boolean")

        if tracer_name not in user_defined_fields:
            raise ValueError(
                f"Enabled tracer '{tracer_name}' has no field in "
                "define_tracer_initial_fields in tools/generate_init_nc.py")

        tracer_variables[tracer_name] = {
            'data': validate_tracer_initial_field(
                tracer_name, user_defined_fields[tracer_name], nz, ny, nx),
            'dims': ('nz', 'ny', 'nx'),
            'units': '1',
            'dtype': 'f8',
            'long_name': f'Passive tracer: {tracer_name}'
        }

        if source_enabled:
            source_name = f'{tracer_name}_source'
            colliding_tracer = tracers.get(source_name)
            if (source_name in reserved_names or
                    source_name in prognostic_variables or
                    (isinstance(colliding_tracer, dict) and
                     colliding_tracer.get('enable', True) is True)):
                raise ValueError(
                    f"Tracer '{tracer_name}': source field '{source_name}' collides "
                    "with an enabled tracer or reserved NetCDF name")
            if tracer_name not in user_defined_sources:
                raise ValueError(
                    f"Enabled source for tracer '{tracer_name}' has no field in "
                    "define_tracer_source_fields in tools/generate_init_nc.py")
            tracer_variables[source_name] = {
                'data': validate_tracer_source_field(
                    tracer_name, user_defined_sources[tracer_name], nz, ny, nx),
                'dims': ('nz', 'ny', 'nx'),
                'units': 's-1',
                'dtype': 'f8',
                'long_name': f'Passive tracer source: {tracer_name}'
            }

    return tracer_variables


def get_ideal_topo_data(ny, nx):
    topo_idx = np.zeros((ny, nx), dtype='i4')
    
    # MI_GLOB = nx
    # I = np.arange(1, MI_GLOB + 1)
    #
    # profile_h = np.zeros(MI_GLOB, dtype='f8')
    # cond = I < (MI_GLOB * 7 / 8)
    #
    # profile_h[cond] = (I[cond] - MI_GLOB * 3 / 4) * 1000.0 / (MI_GLOB / 8.0)
    # profile_h[~cond] = 1000.0 + (MI_GLOB * 7 / 8 - I[~cond]) * 1000.0 / (MI_GLOB / 8.0)
    #
    # profile_h = np.maximum(profile_h, 0.0)
    # profile_idx = np.argmin(np.abs(profile_h[:, None] - z_up[None, :]), axis=1)
    # topo_idx[:] = profile_idx

    # profile_h = np.zeros(nx, dtype='f8')
    # print(idx_start, idx_top, idx_end)
    # profile_h[idx_start:idx_top] = np.arange(0,width,DX)*height/width
    # profile_h[idx_top:idx_end]   = height - np.arange(0,width,DX)*(height)/width
    # profile_idx = np.argmin(np.abs(profile_h[:, None] - z_up[None, :]), axis=1)
    # topo_idx[:] = profile_idx[None, :]
    # print(topo_idx[1,idx_start:idx_end])
    # topo_idx = np.roll(topo_idx,shift=shift_x,axis=1)
    
    return topo_idx

def get_ideal_vegtype_data(ny, nx):
    vegtype = np.ones((ny, nx), dtype='i4')
    # sea_urban_mountain
    # vegtype[:, :nx//2] = 17         # IGBP 17 = Water Bodies (Aligned with standard)
    # vegtype[:, nx//2:nx//4*3] = 13  # IGBP 13 = Urban
    # vegtype[:, nx//4*3:] = 2        # IGBP 2 = Evergreen Broadleaf

    # sea_grass_mountain
    # vegtype[:, :nx//2] = 17         # IGBP 17 = Water Bodies (Aligned with standard)
    # vegtype[:, nx//2:nx//4*3] = 10  # IGBP 10 = Grass
    # vegtype[:, nx//4*3:] = 2        # IGBP 2 = Evergreen Broadleaf

    # rcemip
    vegtype[:, :] = 17         # IGBP 17 = Water Bodies (Aligned with standard)

    # grass
    # vegtype[:, :] = 10         # IGBP 10 = Grass

    # urban
    # vegtype[:, :] = 13         # IGBP 13 = Urban

    # evergreen
    # vegtype[:, :] = 2         # IGBP 2 = evergreen

    # vegtype = np.ones((ny, nx), dtype='i4')
    # vegtype[:,:] = 17
    # vegtype[:, idx_coastal:idx_start] = 10
    # vegtype[:, idx_start:] = 2
    # vegtype = np.roll(vegtype,shift=shift_x,axis=1)

    return vegtype

def get_ideal_soiltype_data(ny, nx):
    soiltype = np.ones((ny, nx), dtype='i4') # STATSGO 1 = Sand
    # sea_urban_mountain
    # soiltype[:, :nx//2] = 14                 # STATSGO 14 = Water
    # soiltype[:, nx//2:nx//4*3] = 13          # STATSGO 13 = Organic Material
    # soiltype[:, nx//4*3:] = 13               # STATSGO 13 = Organic Material

    # sea_grass_mountain
    # soiltype[:, :nx//2] = 14                 # STATSGO 14 = Water
    # soiltype[:, nx//2:nx//4*3] = 13          # STATSGO 13 = Organic Material
    # soiltype[:, nx//4*3:] = 13               # STATSGO 13 = Organic Material

    # rcemip
    soiltype[:, :] = 14                 # STATSGO 14 = Water

    # organic material
    # soiltype[:, :] = 13

    # soiltype = np.ones((ny, nx), dtype='i4')*14
    # soiltype[:, idx_coastal:] = 13
    # soiltype = np.roll(soiltype,shift=shift_x,axis=1)
    return soiltype

def get_ideal_slopetype_data(ny, nx):
    slopetype = np.ones((ny, nx), dtype='i4')
    slopetype[:,:] = 1
    return slopetype

def get_ideal_tg_data(ny, nx, value=300.0, amplitude=3.0,
                      width_fraction=0.16276):
    reference = os.environ.get('VVM_TG_REFERENCE')
    if not reference:
        x = (np.arange(nx, dtype='f8') - (nx - 1) / 2.0) / (width_fraction * nx)
        y = (np.arange(ny, dtype='f8') - (ny - 1) / 2.0) / (width_fraction * ny)
        return value + amplitude * np.exp(-(y[:, None] ** 2 + x[None, :] ** 2))
        # return value
    with nc.Dataset(reference, 'r') as ds:
        field = ds.variables['Tg']
        if field.dimensions != ('ny', 'nx') or field.shape != (ny, nx):
            raise ValueError(f"Tg reference {reference} must have shape {(ny, nx)} in (ny, nx) order")
        data = field[:]
        if np.ma.getmaskarray(data).any() or not np.isfinite(data).all():
            raise ValueError(f"Tg reference {reference} contains missing or nonfinite values")
        if getattr(field, 'units', 'K') != 'K':
            raise ValueError(f"Tg reference {reference} must use units K")
        print(f"[Info] Using prescribed Tg from {reference}")
        return np.asarray(data, dtype='f8')

def get_albedo_data(ny, nx):
    albedo = np.zeros((ny, nx), dtype='f8')
    # sea_urban_mountain
    # albedo[:, :nx//2] = 8
    # albedo[:, nx//2:nx//4*3] = 15
    # albedo[:, nx//4*3:] = 12

    # sea_grass_mountain
    # albedo[:, :nx//2] = 8
    # albedo[:, nx//2:nx//4*3] = 19
    # albedo[:, nx//4*3:] = 12

    # rcemip
    albedo[:, :] = 8

    # grass
    # albedo[:, :] = 19

    # urban
    # albedo[:, :] = 15

    # evergreen
    # albedo[:, :] = 12

    # albedo[:,:] = 30
    # albedo[:, idx_coastal:idx_start] = 19
    # albedo[:, idx_start:] = 12
    # albedo = np.roll(albedo,shift=shift_x,axis=1)
    return albedo

def get_gvf_data(ny, nx):
    gvf = np.zeros((ny, nx), dtype='f8')
    # sea_urban_mountain
    # gvf[:, :nx//2] = 0
    # gvf[:, nx//2:nx//4*3] = 10
    # gvf[:, nx//4*3:] = 95

    # sea_grass_mountain
    # gvf[:, :nx//2] = 0
    # gvf[:, nx//2:nx//4*3] = 80
    # gvf[:, nx//4*3:] = 95

    # rcemip
    gvf[:, :] = 0

    # grass
    # gvf[:, :] = 80

    # urban
    # gvf[:, :] = 10

    # evergreen
    # gvf[:, :] = 95
    # gvf[:, idx_coastal:idx_start] = 80
    # gvf[:, idx_start:] = 95
    # gvf = np.roll(gvf,shift=shift_x,axis=1)
    return gvf

def get_lai_data(ny, nx):
    lai = np.zeros((ny, nx), dtype='f8')
    # sea_urban_mountain
    # lai[:, :nx//2] = 0
    # lai[:, nx//2:nx//4*3] = 1
    # lai[:, nx//4*3:] = 6.48

    # sea_grass_mountain
    # lai[:, :nx//2] = 0
    # lai[:, nx//2:nx//4*3] = 4
    # lai[:, nx//4*3:] = 6.48

    # rcemip
    lai[:, :] = 0

    # grass
    # lai[:, :] = 4

    # urban
    # lai[:, :] = 1

    # evergreen
    # lai[:, :] = 6.48

    # lai[:, idx_coastal:idx_start] = 4
    # lai[:, idx_start:] = 6.48
    # lai = np.roll(lai,shift=shift_x,axis=1)
    return lai

SM_INIT = [0.3054033, 0.3054033, 0.3054033, 0.3054033] # soil moisture for winter
# SM_INIT = [0.3415875, 0.3415875, 0.3415875, 0.3415875] # soil moisture for summer


# Initialize default surface arrays (Using IGBP classification standard)
topo   = np.zeros((NY, NX), dtype='i4')
lu     = np.full((NY, NX), 17, dtype='i4') # IGBP 17 = Water bodies / Ocean
soil   = np.full((NY, NX), 14, dtype='i4') # STATSGO 14 = Default soil for water
slope  = np.zeros((NY, NX), dtype='i4')
albedo = np.full((NY, NX), 8.0, dtype='f8')
gvf    = np.zeros((NY, NX), dtype='f8')
lai    = np.zeros((NY, NX), dtype='f8')
shdmax = np.zeros((NY, NX), dtype='f8')
shdmin = np.zeros((NY, NX), dtype='f8')
Tg     = np.full((NY, NX), 300.0, dtype='f8')

sm1 = np.full((NY, NX), SM_INIT[0], dtype='f8')
sm2 = np.full((NY, NX), SM_INIT[1], dtype='f8')
sm3 = np.full((NY, NX), SM_INIT[2], dtype='f8')
sm4 = np.full((NY, NX), SM_INIT[3], dtype='f8')

sl1 = sm1.copy()
sl2 = sm2.copy()
sl3 = sm3.copy()
sl4 = sm4.copy()

# ==============================================================================
# Logic Branching: Real Topography vs. Idealized Simulation
# ==============================================================================
if USE_TAIWAN_TOPO and os.path.exists(SOURCE_TW_DATA):
    print(f"--- Mode: Real Topography ({SOURCE_TW_DATA}) ---")
    
    def get_mode_2d(arr, factor):
        m, n = arr.shape[0] // factor, arr.shape[1] // factor
        reshaped = arr[:m*factor, :n*factor].reshape(m, factor, n, factor)
        mode_val, _ = stats.mode(reshaped, axis=(1, 3), keepdims=False)
        return mode_val

    def get_mean_2d(arr, factor):
        m, n = arr.shape[0] // factor, arr.shape[1] // factor
        reshaped = arr[:m*factor, :n*factor].reshape(m, factor, n, factor)
        return reshaped.mean(axis=(1, 3))

    # Create USGS (1-27) to IGBP (1-20) mapping array
    usgs_to_igbp = np.zeros(30, dtype='i4')
    usgs_to_igbp[1] = 13     # Urban
    usgs_to_igbp[2:5] = 12   # Croplands
    usgs_to_igbp[5:7] = 14   # Cropland/Natural vegetation mosaic
    usgs_to_igbp[7] = 10     # Grasslands
    usgs_to_igbp[8:10] = 7   # Open Shrublands
    usgs_to_igbp[10] = 9     # Savannas
    usgs_to_igbp[11] = 4     # Deciduous Broadleaf Forest
    usgs_to_igbp[12] = 3     # Deciduous Needleleaf Forest
    usgs_to_igbp[13] = 2     # Evergreen Broadleaf Forest
    usgs_to_igbp[14] = 1     # Evergreen Needleleaf Forest
    usgs_to_igbp[15] = 5     # Mixed Forests
    usgs_to_igbp[16] = 17    # Water Bodies (Crucial Conversion)
    usgs_to_igbp[17:19] = 11 # Permanent wetlands
    usgs_to_igbp[19] = 16    # Barren or Sparsely Vegetated
    usgs_to_igbp[20] = 19    # Mixed Tundra
    usgs_to_igbp[21] = 18    # Wooded Tundra
    usgs_to_igbp[22] = 19    # Mixed Tundra
    usgs_to_igbp[23] = 20    # Barren Tundra
    usgs_to_igbp[24] = 15    # Snow and Ice
    usgs_to_igbp[25:28] = 16 # Other specific terrains -> Barren

    COARSE_FACTOR = max(1, int(DX / 500.0))  
    temp_height = np.zeros((NY, NX), dtype='f8')  

    with nc.Dataset(SOURCE_TW_DATA, 'r') as ds:
        raw_h = ds.variables['height'][:]
        raw_lon = ds.variables['lon'][:]
        raw_lat = ds.variables['lat'][:]
        
        m_tw, n_tw = raw_h.shape[0] // COARSE_FACTOR, raw_h.shape[1] // COARSE_FACTOR
        
        # Keep the exact same 0, 0 offset as the original Fortran code
        XS_TW, YS_TW = 0, 0
        ex, ey = min(XS_TW + m_tw, NX), min(YS_TW + n_tw, NY)
        sx, sy = XS_TW, YS_TW
        dx_len, dy_len = ex - sx, ey - sy

        # Process longitude and latitude
        lon_tw = raw_lon[:m_tw * COARSE_FACTOR].reshape(-1, COARSE_FACTOR).mean(axis=1)
        lat_tw = raw_lat[:n_tw * COARSE_FACTOR].reshape(-1, COARSE_FACTOR).mean(axis=1)
        
        lon_1d[sx:ex] = lon_tw[:dx_len]
        lat_1d[sy:ey] = lat_tw[:dy_len]
        
        dum_lon = lon_1d[sx + 1] - lon_1d[sx] if dx_len > 1 else DX / 6.37E6 / (2. * np.pi) * 360.
        for i in range(sx - 1, -1, -1): lon_1d[i] = lon_1d[i + 1] - dum_lon
        for i in range(ex, NX): lon_1d[i] = lon_1d[i - 1] + dum_lon
            
        dum_lat = lat_1d[sy + 1] - lat_1d[sy] if dy_len > 1 else DY / 6.37E6 / (2. * np.pi) * 360.
        for j in range(sy - 1, -1, -1): 
            lat_1d[j] = lat_1d[j + 1] - dum_lat
        for j in range(ey, NY): 
            lat_1d[j] = lat_1d[j - 1] + dum_lat

        lon_roll_step_deg = dum_lon
        lat_roll_step_deg = dum_lat

        # Coarsening and Variable Conversion
        temp_height[sy:ey, sx:ex] = get_mean_2d(raw_h, COARSE_FACTOR)[:dy_len, :dx_len]
        raw_lu = ds.variables['lu'][:]
        temp_lu = get_mode_2d(raw_lu, COARSE_FACTOR)[:dy_len, :dx_len]
        lu[sy:ey, sx:ex]    = usgs_to_igbp[temp_lu] # Apply USGS -> IGBP conversion
        
        # VVM create_topolsm.F excludes USGS water (16) from both votes.
        def land_mode(name, max_class, water):
            raw = ds.variables[name][:]
            if COARSE_FACTOR == 1:
                selected = raw[:dy_len, :dx_len]
            else:
                classes = np.array([k for k in range(1, max_class + 1) if k != water])
                counts = np.stack([get_mean_2d((raw_lu != 16) & (raw == k), COARSE_FACTOR)
                                   for k in classes])[:, :dy_len, :dx_len]
                selected = np.where(counts.max(axis=0) > 0, classes[counts.argmax(axis=0)], water)
            return np.where(temp_lu == 16, water, selected)

        land_soil = land_mode('soil', 19, 14)
        missing = (temp_lu != 16) & (land_soil == 14)
        if missing.any():
            from scipy.ndimage import distance_transform_edt
            if not np.any(land_soil != 14):
                raise ValueError("No valid Taiwan land soil category available")
            # Break distance ties by row, then column, as in LandProcess.
            nearest = distance_transform_edt(land_soil.T == 14, return_distances=False, return_indices=True)
            land_soil.T[missing.T] = land_soil.T[tuple(nearest[:, missing.T])]
        soil[sy:ey, sx:ex] = land_soil
        slope[sy:ey, sx:ex] = land_mode('slope', 9, 0)
        gvf[sy:ey, sx:ex]   = get_mean_2d(ds.variables['gvf'][:], COARSE_FACTOR)[:dy_len, :dx_len]
        lai[sy:ey, sx:ex]   = get_mean_2d(ds.variables['lai'][:], COARSE_FACTOR)[:dy_len, :dx_len]
        albedo[sy:ey, sx:ex] = get_mean_2d(ds.variables['albedo'][:], COARSE_FACTOR)[:dy_len, :dx_len]
        shdmax[sy:ey, sx:ex] = get_mean_2d(ds.variables['shdmax'][:], COARSE_FACTOR)[:dy_len, :dx_len]
        shdmin[sy:ey, sx:ex] = get_mean_2d(ds.variables['shdmin'][:], COARSE_FACTOR)[:dy_len, :dx_len]

    # Calculate discrete height grid index (topo)
    for j in range(NY):
        for i in range(NX):
            if temp_height[j, i] > 9000.0:
                temp_height[j, i] = 0.0

            topo[j, i] = 0

            if temp_height[j, i] > 0.0:
                topo_f = 2
                for k_f in range(2, NZ - 1):
                    k_p = k_f - 1
                    if temp_height[j, i] >= z_up[k_p]:
                        frac = (temp_height[j, i] - z_up[k_p]) / (z_up[k_p+1] - z_up[k_p])
                        nint_frac = int(np.floor(frac + 0.5))
                        topo_f = k_f + nint_frac
                
                calculated_topo = topo_f + (HALO - 2)
                topo[j, i] = max(topo[j, i], calculated_topo)

    # Remove single-grid caves
    for j in range(1, NY - 1):
        for i in range(1, NX - 1):
            c = topo[j, i]
            if (topo[j, i-1] > c and topo[j, i+1] > c and topo[j-1, i] > c and topo[j+1, i] > c):
                topo[j, i] = min(topo[j, i-1], topo[j, i+1], topo[j-1, i], topo[j+1, i])

else:
    print("--- Mode: Idealized Simulation (User-Defined Ridge & Land Types) ---")
    
    # Initialize horizontal coordinates. New regular_latlon cases use the
    # configured geographic bounds; legacy cases retain the old dx/dy mapping.
    lon_1d, lat_1d, lon_roll_step_deg, lat_roll_step_deg = build_horizontal_coordinates(
        GRID_CONFIG)
    
    # Generate idealized fields
    base_topo   = get_ideal_topo_data(NY, NX)
    lu_ideal    = get_ideal_vegtype_data(NY, NX)
    soil_ideal  = get_ideal_soiltype_data(NY, NX)
    slope_ideal = get_ideal_slopetype_data(NY, NX)
    Tg_ideal    = get_ideal_tg_data(NY, NX, value=300.0)
    albedo_ideal    = get_albedo_data(NY, NX)
    gvf_ideal    = get_gvf_data(NY, NX)
    lai_ideal    = get_lai_data(NY, NX)

    # Assign generated fields and handle HALO offset
    for j in range(NY):
        for i in range(NX):
            lu[j, i]     = lu_ideal[j, i]
            soil[j, i]   = soil_ideal[j, i]
            slope[j, i]  = slope_ideal[j, i]
            Tg[j, i]     = Tg_ideal[j, i]
            albedo[j, i] = albedo_ideal[j, i]
            gvf[j, i] = gvf_ideal[j, i]
            lai[j, i] = lai_ideal[j, i]
            
            is_land = (lu[j, i] != 17) # Check if it is land (not water body)
            
            if is_land:
                # Land base starts at HALO, plus any extra mountain height
                topo[j, i] = base_topo[j, i] + (HALO - 1)
                if topo[j, i] < HALO:
                    topo[j, i] = 0
            else:
                # Sea is always 0
                topo[j, i] = 0

    shdmax = gvf
    shdmin = gvf

# ==============================================================================
# Shared Post-processing: Auto-derive physical height & generate variables
# ==============================================================================
height = np.zeros((NY, NX), dtype='f8')
mask   = np.ones((NZ, NY, NX), dtype='i1')
sea_land_ice_mask = np.ones((NY, NX), dtype='i4')

for j in range(NY):
    for i in range(NX):
        k_cpp = topo[j, i]

        if k_cpp >= HALO:
            index_z = int(k_cpp - (HALO - 1))
            safe_z = min(index_z, NZ - 1)
            height[j, i] = z_up[safe_z] / 1000.0
        else:
            height[j, i] = 0.0

        blocked_levels = int(k_cpp - (HALO - 1)) if k_cpp >= HALO else 1
        safe_mask = min(blocked_levels, NZ)
        mask[:safe_mask, j, i] = 0

        if lu[j, i] == 17:  # IGBP 17 = Water bodies
            sea_land_ice_mask[j, i] = 0
        
lon_2d, lat_2d = np.meshgrid(lon_1d, lat_1d)

# RLL coordinates describe the configured grid, while np.roll below moves
# fields on that grid. Offsetting the coordinate labels as well would count
# the roll twice (a half-domain roll would appear unchanged modulo 360 deg).
# Preserve the historical coordinate offsets for non-RLL configurations.
if GRID_CONFIG['geometry_kind'] not in ('regular_latlon', 'latlon', 'rll'):
    lon_2d = lon_2d + lon_roll_step_deg * roll_idx_x
    lat_2d = lat_2d + lat_roll_step_deg * roll_idx_y

# ==============================================================================
# Output to NetCDF
# ==============================================================================

variables_config = {
    'lon': {
        'data': lon_2d, 'dims': ('ny', 'nx'), 'units': 'degrees_east', 'dtype': 'f8',
        'long_name': 'Longitude (2D matrix)'
    },
    'lat': {
        'data': lat_2d, 'dims': ('ny', 'nx'), 'units': 'degrees_north', 'dtype': 'f8',
        'long_name': 'Latitude (2D matrix)'
    },
    'topo': {
        'data': np.roll(topo.astype('f8'), (roll_idx_y, roll_idx_x), axis=(0,1)), 'dims': ('ny', 'nx'), 'units': 'grid', 'dtype': 'f8',
        'long_name': 'Topography index (Vertical level index of the surface)'
    },
    'mask': {
        'data': np.roll(mask, (roll_idx_y, roll_idx_x), axis=(1,2)), 'dims': ('nz', 'ny', 'nx'), 'units': 'T/F', 'dtype': 'i1',
        'long_name': '3D atmospheric mask (0 = terrain inside, 1 = free atmosphere)'
    },
    'height': {
        'data': np.roll(height, (roll_idx_y, roll_idx_x), axis=(0,1)), 'dims': ('ny', 'nx'), 'units': 'km', 'dtype': 'f8',
        'long_name': 'Physical terrain height above sea level'
    },
    'sea_land_ice_mask': {
        'data': np.roll(sea_land_ice_mask, (roll_idx_y, roll_idx_x), axis=(0,1)), 'dims': ('ny', 'nx'), 'units': 'flag', 'dtype': 'i4',
        'long_name': 'Sea/Land/Ice mask (0 = water bodies, 1 = land or ice)'
    },
    'vegtype': {
        'data': np.roll(lu, (roll_idx_y, roll_idx_x), axis=(0,1)), 'dims': ('ny', 'nx'), 'units': 'category', 'dtype': 'i4',
        'long_name': 'Vegetation / Land-use category (IGBP / MODIS NOAH 20-category)'
    },
    'soiltype': {
        'data': np.roll(soil, (roll_idx_y, roll_idx_x), axis=(0,1)), 'dims': ('ny', 'nx'), 'units': 'category', 'dtype': 'i4',
        'long_name': 'Soil texture category (STATSGO 19-category)'
    },
    'slopetype': {
        'data': np.roll(slope, (roll_idx_y, roll_idx_x), axis=(0,1)), 'dims': ('ny', 'nx'), 'units': 'category', 'dtype': 'i4',
        'long_name': 'Noah Zobler slope category'
    },
    'Tg': {
        'data': np.roll(Tg, (roll_idx_y, roll_idx_x), axis=(0,1)), 'dims': ('ny', 'nx'), 'units': 'K', 'dtype': 'f8',
        'long_name': 'Deep soil temperature / Ground temperature'
    },
    'albedo': {
        'data': np.roll(albedo, (roll_idx_y, roll_idx_x), axis=(0,1)), 'dims': ('ny', 'nx'), 'units': '%', 'dtype': 'f8',
        'long_name': 'Surface background snow-free albedo'
    },
    'gvf': {
        'data': np.roll(gvf, (roll_idx_y, roll_idx_x), axis=(0,1)), 'dims': ('ny', 'nx'), 'units': '%', 'dtype': 'f8',
        'long_name': 'Green vegetation fraction'
    },
    'lai': {
        'data': np.roll(lai, (roll_idx_y, roll_idx_x), axis=(0,1)), 'dims': ('ny', 'nx'), 'units': 'm2/m2', 'dtype': 'f8',
        'long_name': 'Leaf area index'
    },
    'shdmax': {
        'data': np.roll(shdmax, (roll_idx_y, roll_idx_x), axis=(0,1)), 'dims': ('ny', 'nx'), 'units': '%', 'dtype': 'f8',
        'long_name': 'Maximum areal fractional coverage of green vegetation'
    },
    'shdmin': {
        'data': np.roll(shdmin, (roll_idx_y, roll_idx_x), axis=(0,1)), 'dims': ('ny', 'nx'), 'units': '%', 'dtype': 'f8',
        'long_name': 'Minimum areal fractional coverage of green vegetation'
    },
    'sm1': {
        'data': np.roll(sm1, (roll_idx_y, roll_idx_x), axis=(0,1)), 'dims': ('ny', 'nx'), 'units': 'm3/m3', 'dtype': 'f8',
        'long_name': 'Noah layer 1 volumetric soil moisture'
    },
    'sm2': {
        'data': np.roll(sm2, (roll_idx_y, roll_idx_x), axis=(0,1)), 'dims': ('ny', 'nx'), 'units': 'm3/m3', 'dtype': 'f8',
        'long_name': 'Noah layer 2 volumetric soil moisture'
    },
    'sm3': {
        'data': np.roll(sm3, (roll_idx_y, roll_idx_x), axis=(0,1)), 'dims': ('ny', 'nx'), 'units': 'm3/m3', 'dtype': 'f8',
        'long_name': 'Noah layer 3 volumetric soil moisture'
    },
    'sm4': {
        'data': np.roll(sm4, (roll_idx_y, roll_idx_x), axis=(0,1)), 'dims': ('ny', 'nx'), 'units': 'm3/m3', 'dtype': 'f8',
        'long_name': 'Noah layer 4 volumetric soil moisture'
    },
    'sl1': {
        'data': np.roll(sl1, (roll_idx_y, roll_idx_x), axis=(0,1)), 'dims': ('ny', 'nx'), 'units': 'm3/m3', 'dtype': 'f8',
        'long_name': 'Noah layer 1 liquid soil moisture'
    },
    'sl2': {
        'data': np.roll(sl2, (roll_idx_y, roll_idx_x), axis=(0,1)), 'dims': ('ny', 'nx'), 'units': 'm3/m3', 'dtype': 'f8',
        'long_name': 'Noah layer 2 liquid soil moisture'
    },
    'sl3': {
        'data': np.roll(sl3, (roll_idx_y, roll_idx_x), axis=(0,1)), 'dims': ('ny', 'nx'), 'units': 'm3/m3', 'dtype': 'f8',
        'long_name': 'Noah layer 3 liquid soil moisture'
    },
    'sl4': {
        'data': np.roll(sl4, (roll_idx_y, roll_idx_x), axis=(0,1)), 'dims': ('ny', 'nx'), 'units': 'm3/m3', 'dtype': 'f8',
        'long_name': 'Noah layer 4 liquid soil moisture'
    }
}

variables_config.update(build_tracer_variables(
    config, NZ, NY, NX, RESERVED_MODEL_FIELD_NAMES.union(variables_config)))

dimension_sizes = {'nx': NX, 'ny': NY, 'nz': NZ}
for var_name, info in variables_config.items():
    unknown_dimensions = set(info['dims']).difference(dimension_sizes)
    if unknown_dimensions:
        raise ValueError(
            f"Variable '{var_name}' uses unknown dimensions {sorted(unknown_dimensions)}")
    expected_shape = tuple(dimension_sizes[dim] for dim in info['dims'])
    if np.shape(info['data']) != expected_shape:
        raise ValueError(
            f"Variable '{var_name}' has shape {np.shape(info['data'])}; "
            f"expected {expected_shape}")

requested_variables = reader.get('variables_to_read', {})
if not isinstance(requested_variables, dict):
    raise ValueError("variables_to_read must be an object")
requested_spatial = set()
for dimension in ('2d', '3d'):
    names = requested_variables.get(dimension, [])
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise ValueError(
            f"variables_to_read.{dimension} must be a list of names")
    requested_spatial.update(names)
missing_requested = sorted(requested_spatial.difference(variables_config))
if missing_requested:
    raise ValueError(
        "The spatial generator does not define configured NetCDF variables: "
        f"{missing_requested}")

def get_chunksizes(dims, dimension_sizes):
    if dims == ('ny', 'nx'):
        return (
            min(256, dimension_sizes['ny']),
            min(256, dimension_sizes['nx']),
        )

    if dims == ('nz', 'ny', 'nx'):
        return (
            min(4, dimension_sizes['nz']),
            min(128, dimension_sizes['ny']),
            min(256, dimension_sizes['nx']),
        )

    return None

with nc.Dataset(FILENAME, 'w', format='NETCDF4') as ds:
    print(f"\nWriting Initialization Data to: {FILENAME} ...")
    
    ds.createDimension('nx', NX)
    ds.createDimension('ny', NY)
    ds.createDimension('nz', NZ)
    ds.createDimension('time', 1)
    ds.Conventions = 'CF-1.8'
    ds.title = 'VVMex spatial initial conditions'
    ds.source = 'tools/generate_init_nc.py'
    ds.history = 'Generated from the model JSON; vertical profiles remain external text inputs'

    for name, data, units, standard_name, axis in (
            ('nx', variables_config['lon']['data'][0, :], 'degrees_east', 'longitude', 'X'),
            ('ny', variables_config['lat']['data'][:, 0], 'degrees_north', 'latitude', 'Y'),
            ('nz', z_mid, 'm', 'altitude', 'Z')):
        coordinate = ds.createVariable(name, 'f8', (name,))
        coordinate[:] = data
        coordinate.units = units
        coordinate.standard_name = standard_name
        coordinate.axis = axis
        if name == 'nz':
            coordinate.positive = 'up'

    time = ds.createVariable('time', 'f8', ('time',))
    time[0] = 0.0
    time.units = 'seconds since 1970-01-01 00:00:00 UTC'
    time.calendar = 'proleptic_gregorian'
    time.standard_name = 'time'
    time.axis = 'T'

    for var_name, info in variables_config.items():
        dims = info['dims']
        compress = len(dims) >= 2

        kwargs = {}

        if compress:
            kwargs.update({
                'zlib': True,
                'complevel': 4,
                'shuffle': True,
            })

            chunksizes = get_chunksizes(dims, dimension_sizes)
            if chunksizes is not None:
                kwargs['chunksizes'] = chunksizes

        var = ds.createVariable(
            var_name,
            info['dtype'],
            dims,
            **kwargs,
        )

        if 'units' in info:
            var.units = info['units']

        if 'long_name' in info:
            var.long_name = info['long_name']

        var[:] = info['data']

    required = {'lon', 'lat', 'topo'}.union(requested_spatial)
    missing = sorted(required.difference(ds.variables))
    if missing:
        raise ValueError(
            f"Generated spatial file '{FILENAME}' is missing required variables: {missing}")
    for coordinate_name in ('nx', 'ny', 'nz'):
        values = np.asarray(ds.variables[coordinate_name][:])
        if values.size < 1 or not np.all(np.isfinite(values)) or not np.all(np.diff(values) > 0):
            raise ValueError(
                f"Coordinate '{coordinate_name}' must be finite and strictly increasing")
    if not np.all((-90.0 <= ds.variables['ny'][:]) & (ds.variables['ny'][:] <= 90.0)):
        raise ValueError("Latitude coordinate is outside the valid -90..90 degree range")
    if not np.all((-180.0 <= ds.variables['nx'][:]) & (ds.variables['nx'][:] <= 360.0)):
        raise ValueError("Longitude coordinate is outside the supported -180..360 degree range")

print("Spatial initialization file generated successfully!")


# ==============================================================================
# Noah LSM Vegetation Types (vegtype)
# ==============================================================================
# --- IGBP / MODIS Classification (20 types) [Used when ivegsrc = 1] ---
#  1: Evergreen Needleleaf Forest
#  2: Evergreen Broadleaf Forest
#  3: Deciduous Needleleaf Forest
#  4: Deciduous Broadleaf Forest
#  5: Mixed Forests
#  6: Closed Shrublands
#  7: Open Shrublands
#  8: Woody Savannas
#  9: Savannas
# 10: Grasslands
# 11: Permanent Wetlands
# 12: Croplands
# 13: Urban and Built-Up
# 14: Cropland/Natural Vegetation Mosaic
# 15: Snow and Ice
# 16: Barren or Sparsely Vegetated
# 17: Water
# 18: Wooded Tundra
# 19: Mixed Tundra
# 20: Barren Tundra

# ==============================================================================
# Noah LSM Soil Types (soiltyp)
# ==============================================================================
# --- STATSGO Classification (19 types) [Used when isot = 1] ---
#  1: Sand
#  2: Loamy Sand
#  3: Sandy Loam
#  4: Silt Loam
#  5: Silt
#  6: Loam
#  7: Sandy Clay Loam
#  8: Silty Clay Loam
#  9: Clay Loam
# 10: Sandy Clay
# 11: Silty Clay
# 12: Clay
# 13: Organic Material
# 14: Water
# 15: Bedrock
# 16: Other (Land-Ice)
# 17: Playa
# 18: Lava
# 19: White Sand

# ==============================================================================
# Noah Zobler slope types (slopetype), independent of the vegetation numbering
# ==============================================================================
#  1: 0-8%
#  2: 8-30%
#  3: >30%
#  4: 0-30% (mixed classes 1 and 2)
#  5: Classes 1 and 3
#  6: Classes 2 and 3
#  7: Classes 1, 2 and 3
#  8: Unused
#  9: Glacial ice

