#include "io/netcdf/PnetcdfReader.hpp"
#include "io/netcdf/PnetcdfRestartMetadata.hpp"
#include "core/state/Field.hpp"
#include "core/configuration/RegularLatLonModelConfiguration.hpp"
#include "io/RestartVariables.hpp"

#include <iostream>
#include <algorithm>
#include <sstream>
#include <vector>

namespace VVM {
namespace IO {

namespace {
std::string
join_variable_names(const std::vector<std::string>& names) {
    if (names.empty()) {
        return "(none)";
    }

    std::ostringstream oss;
    for (size_t i = 0; i < names.size(); ++i) {
        if (i > 0) {
            oss << ", ";
        }
        oss << names[i];
    }
    return oss.str();
}

void
append_unique(std::vector<std::string>& names, const std::string& name) {
    if (std::find(names.begin(), names.end(), name) == names.end()) {
        names.push_back(name);
    }
}
} // namespace

void
PnetcdfReader::check_ncmpi_error(int status, const std::string& msg) const {
    if (status != NC_NOERR) {
        std::string err_msg = msg + ": " + ncmpi_strerror(status);
        if (rank_ == 0) {
            std::cerr << "PnetCDF Error: " << err_msg << std::endl;
        }
        MPI_Abort(comm_, status);
        throw std::runtime_error(err_msg);
    }
}

PnetcdfReader::PnetcdfReader(const std::string& filepath,
    const VVM::Core::Grid& grid,
    const VVM::Core::Parameters& params,
    const VVM::Utils::ConfigurationManager& config,
    Core::HaloExchanger& halo_exchanger,
    const std::string& config_prefix)
    : source_file_(filepath), grid_(grid), params_(params), config_(config),
      config_prefix_(config_prefix),
      strict_missing_variables_(
          config_prefix == "restart" ||
          (config_prefix == "netcdf_reader" &&
              (config.initialization().typed ||
                  (config.initialization().case_name == "none" &&
                      !config.initialization().prescribed_winds() && !config.initialization().rll) ||
                  Core::is_rll_spatial_terrain(config)))),
      comm_(grid.get_cart_comm()), ncid_(-1), halo_exchanger_(halo_exchanger) {
    MPI_Comm_rank(comm_, &rank_);
}

PnetcdfReader::~PnetcdfReader() {
    if (ncid_ != -1) {
        ncmpi_close(ncid_);
    }
}

std::map<std::string, MPI_Offset>
PnetcdfReader::get_file_dimensions(int ncid) const {
    std::map<std::string, MPI_Offset> dims;
    int num_dims;
    check_ncmpi_error(ncmpi_inq_ndims(ncid, &num_dims), "Failed to get number of dimensions");

    for (int dimid = 0; dimid < num_dims; ++dimid) {
        char dim_name[NC_MAX_NAME + 1];
        MPI_Offset dim_len;
        check_ncmpi_error(ncmpi_inq_dim(ncid, dimid, dim_name, &dim_len),
            "Failed to inquire dimension");
        dims[std::string(dim_name)] = dim_len;
    }
    return dims;
}

void
PnetcdfReader::validate_dimensions(const std::map<std::string, MPI_Offset>& file_dims) const {
    const auto& it_z = file_dims.find("nz");
    if (it_z == file_dims.end()) {
        throw std::runtime_error("NetCDF file '" + source_file_ + "' is missing 'nz' dimension.");
    }
    if (it_z->second != grid_.get_global_points_z()) {
        throw std::runtime_error("NetCDF file '" + source_file_ + "' 'nz' dimension (" +
                                 std::to_string(it_z->second) +
                                 ") does not match grid configuration (" +
                                 std::to_string(grid_.get_global_points_z()) + ").");
    }

    const auto& it_y = file_dims.find("ny");
    if (it_y == file_dims.end()) {
        throw std::runtime_error("NetCDF file '" + source_file_ + "' is missing 'ny' dimension.");
    }
    if (it_y->second != grid_.get_global_points_y()) {
        throw std::runtime_error("NetCDF file '" + source_file_ + "' 'ny' dimension (" +
                                 std::to_string(it_y->second) +
                                 ") does not match grid configuration (" +
                                 std::to_string(grid_.get_global_points_y()) + ").");
    }

    const auto& it_x = file_dims.find("nx");
    if (it_x == file_dims.end()) {
        throw std::runtime_error("NetCDF file '" + source_file_ + "' is missing 'nx' dimension.");
    }
    if (it_x->second != grid_.get_global_points_x()) {
        throw std::runtime_error("NetCDF file '" + source_file_ + "' 'nx' dimension (" +
                                 std::to_string(it_x->second) +
                                 ") does not match grid configuration (" +
                                 std::to_string(grid_.get_global_points_x()) + ").");
    }
}

void
PnetcdfReader::validate_variable_dimensions(int ncid,
    int varid,
    const std::string& variable,
    const std::vector<std::string>& expected_names,
    const std::vector<MPI_Offset>& expected_sizes) const {
    if (expected_names.size() != expected_sizes.size()) {
        throw std::logic_error("Internal NetCDF schema error for '" + variable + "'.");
    }
    int ndims = 0;
    check_ncmpi_error(ncmpi_inq_varndims(ncid, varid, &ndims),
        "Failed to inspect variable '" + variable + "' in '" + source_file_ + "'");
    if (static_cast<size_t>(ndims) != expected_names.size()) {
        std::ostringstream message;
        message << "NetCDF file '" << source_file_ << "' variable '" << variable << "' has "
                << ndims << " dimensions; expected " << expected_names.size() << ".";
        throw std::runtime_error(message.str());
    }
    std::vector<int> dimids(ndims);
    check_ncmpi_error(ncmpi_inq_vardimid(ncid, varid, dimids.data()),
        "Failed to inspect dimensions for '" + variable + "' in '" + source_file_ + "'");
    for (int index = 0; index < ndims; ++index) {
        char name[NC_MAX_NAME + 1];
        MPI_Offset size = 0;
        check_ncmpi_error(ncmpi_inq_dim(ncid, dimids[index], name, &size),
            "Failed to inspect dimension for '" + variable + "'");
        if (name != expected_names[index] || size != expected_sizes[index]) {
            std::ostringstream message;
            message << "NetCDF file '" << source_file_ << "' variable '" << variable
                    << "' dimension " << index << " must be '" << expected_names[index]
                    << "' of size " << expected_sizes[index] << "; found '" << name << "' of size "
                    << size << ".";
            throw std::runtime_error(message.str());
        }
    }
}

template <size_t Dim>
void
PnetcdfReader::read_variable_1d(
    int ncid, const std::string& var_name, VVM::Core::Field<Dim>& field) {
    static_assert(Dim == 1, "read_variable_1d only works for 1D fields");

    int varid;
    int status = ncmpi_inq_varid(ncid, var_name.c_str(), &varid);
    if (status != NC_NOERR) {
        std::string msg =
            "Cannot find 1D variable '" + var_name + "' in NetCDF file '" + source_file_ + "'.";
        if (strict_missing_variables_) {
            throw std::runtime_error(msg);
        }
        if (rank_ == 0) {
            std::cerr << "Warning: " << msg << " Skipping." << std::endl;
        }
        return;
    }

    validate_variable_dimensions(ncid,
        varid,
        var_name,
        {"nz"},
        {static_cast<MPI_Offset>(grid_.get_global_points_z())});

    MPI_Offset start[1] = {0};
    MPI_Offset count[1] = {static_cast<MPI_Offset>(grid_.get_global_points_z())};

    // Create buffers for halo
    std::vector<VVM::Real> host_buffer(count[0]);

    // Every rank get complete 1D array
#ifdef VVM_USE_DOUBLE_PRECISION
    check_ncmpi_error(ncmpi_get_vara_double_all(ncid, varid, start, count, host_buffer.data()),
        "Failed to read 1D variable");
#else
    check_ncmpi_error(ncmpi_get_vara_float_all(ncid, varid, start, count, host_buffer.data()),
        "Failed to read 1D variable");
#endif

    // Copy to State Field
    auto field_view_dev = field.get_mutable_device_data();
    auto field_view_host = Kokkos::create_mirror_view(field_view_dev);

    const int h = grid_.get_halo_cells();
    for (size_t k = 0; k < count[0]; ++k) {
        field_view_host(k + h) = host_buffer[k];
    }

    Kokkos::deep_copy(field_view_dev, field_view_host);
}

template <size_t Dim>
void
PnetcdfReader::read_variable_2d(
    int ncid, const std::string& var_name, VVM::Core::Field<Dim>& field) {
    static_assert(Dim == 2, "read_variable_2d only works for 2D fields");

    int varid;
    int status = ncmpi_inq_varid(ncid, var_name.c_str(), &varid);
    if (status != NC_NOERR) {
        std::string msg =
            "Cannot find 2D variable '" + var_name + "' in NetCDF file '" + source_file_ + "'.";
        if (strict_missing_variables_) {
            throw std::runtime_error(msg);
        }
        if (rank_ == 0) {
            std::cerr << "Warning: " << msg << " Skipping." << std::endl;
        }
        return;
    }

    validate_variable_dimensions(ncid,
        varid,
        var_name,
        {"ny", "nx"},
        {static_cast<MPI_Offset>(grid_.get_global_points_y()),
            static_cast<MPI_Offset>(grid_.get_global_points_x())});

    if (var_name == "topo") {
        const bool rll = Core::is_rll_spatial_terrain(config_);
        MPI_Offset length = 0;
        const int status = ncmpi_inq_attlen(ncid, varid, "units", &length);
        // Older Cartesian files use "index" or omit the units attribute.
        if (status != NC_ENOTATT) {
            check_ncmpi_error(status, "Read terrain units");
        }
        if (rll || status != NC_ENOTATT) {
            const char* message = rll ? "RLL spatial topo requires units='grid'."
                                      : "Cartesian topo requires units='grid' or 'index'.";
            if (length != 4 && length != 5) {
                throw std::runtime_error(message);
            }
            char units[5];
            check_ncmpi_error(ncmpi_get_att_text(ncid, varid, "units", units), "Read terrain units");
            const std::string value(units, length);
            if (value != "grid" && (rll || value != "index")) {
                throw std::runtime_error(message);
            }
        }
    }

    MPI_Offset start[2];
    MPI_Offset count[2];

    start[0] = grid_.get_local_physical_start_y();
    count[0] = grid_.get_local_physical_points_y();

    start[1] = grid_.get_local_physical_start_x();
    count[1] = grid_.get_local_physical_points_x();

    size_t local_read_size = count[0] * count[1];
    std::vector<VVM::Real> host_buffer(local_read_size);

#ifdef VVM_USE_DOUBLE_PRECISION
    check_ncmpi_error(ncmpi_get_vara_double_all(ncid, varid, start, count, host_buffer.data()),
        "Failed to read 2D variable");
#else
    check_ncmpi_error(ncmpi_get_vara_float_all(ncid, varid, start, count, host_buffer.data()),
        "Failed to read 2D variable");
#endif

    auto field_view_dev = field.get_mutable_device_data();
    auto field_view_host = Kokkos::create_mirror_view(field_view_dev);

    const int h = grid_.get_halo_cells();
    if (var_name == "topo") {
        const int nz = grid_.get_local_total_points_z();
        const int local_invalid = std::any_of(host_buffer.begin(), host_buffer.end(),
            [=](Real level) { return !Core::valid_terrain_index(level, h, nz); });
        int invalid = 0;
        MPI_Allreduce(&local_invalid, &invalid, 1, MPI_INT, MPI_MAX, comm_);
        if (invalid) {
            throw std::runtime_error("NetCDF topo must contain finite integer grid indices "
                                     "equal to zero or in [" +
                                     std::to_string(h - 1) + ", " +
                                     std::to_string(nz - 2 * h - 3) + "].");
        }
    }
    const int ny_in = static_cast<int>(count[0]);
    const int nx_in = static_cast<int>(count[1]);

    using HostExec = Kokkos::DefaultHostExecutionSpace;

    Kokkos::parallel_for("Init_Host_Buffer_2D",
        Kokkos::MDRangePolicy<HostExec, Kokkos::Rank<2>>({0, 0}, {ny_in, nx_in}),
        [=](const int j, const int i) {
        size_t flat_idx = static_cast<size_t>(j) * nx_in + static_cast<size_t>(i);
        field_view_host(j + h, i + h) = host_buffer[flat_idx];
    });

    Kokkos::deep_copy(field_view_dev, field_view_host);
}

template <size_t Dim>
void
PnetcdfReader::read_variable_3d(
    int ncid, const std::string& var_name, VVM::Core::Field<Dim>& field, bool required_tracer) {
    static_assert(Dim == 3, "read_variable_3d only works for 3D fields");

    int varid;
    int status = ncmpi_inq_varid(ncid, var_name.c_str(), &varid);
    if (status != NC_NOERR) {
        if (required_tracer) {
            throw std::runtime_error(
                "Enabled tracer '" + var_name + "' is missing from initial NetCDF file '" +
                source_file_ + "'. Regenerate the initial file with tools/generate_init_nc.py.");
        }
        std::string msg =
            "Cannot find 3D variable '" + var_name + "' in NetCDF file '" + source_file_ + "'.";
        if (strict_missing_variables_) {
            throw std::runtime_error(msg);
        }
        if (rank_ == 0) {
            std::cerr << "Warning: " << msg << " Skipping." << std::endl;
        }
        return;
    }

    validate_variable_dimensions(ncid,
        varid,
        var_name,
        {"nz", "ny", "nx"},
        {static_cast<MPI_Offset>(grid_.get_global_points_z()),
            static_cast<MPI_Offset>(grid_.get_global_points_y()),
            static_cast<MPI_Offset>(grid_.get_global_points_x())});

    if (required_tracer) {
        int ndims = 0;
        status = ncmpi_inq_varndims(ncid, varid, &ndims);
        if (status != NC_NOERR || ndims != 3) {
            throw std::runtime_error("Enabled tracer '" + var_name + "' in initial NetCDF file '" +
                                     source_file_ +
                                     "' must be three-dimensional with dimensions (nz, ny, nx). "
                                     "Regenerate the initial file with tools/generate_init_nc.py.");
        }

        int dimids[3];
        status = ncmpi_inq_vardimid(ncid, varid, dimids);
        if (status != NC_NOERR) {
            throw std::runtime_error("Failed to inspect dimensions for enabled tracer '" +
                                     var_name + "' in initial NetCDF file '" + source_file_ + "'.");
        }

        const char* expected_names[3] = {"nz", "ny", "nx"};
        const MPI_Offset expected_sizes[3] = {static_cast<MPI_Offset>(grid_.get_global_points_z()),
            static_cast<MPI_Offset>(grid_.get_global_points_y()),
            static_cast<MPI_Offset>(grid_.get_global_points_x())};
        for (int d = 0; d < 3; ++d) {
            char dim_name[NC_MAX_NAME + 1];
            MPI_Offset dim_size = 0;
            status = ncmpi_inq_dim(ncid, dimids[d], dim_name, &dim_size);
            if (status != NC_NOERR || std::string(dim_name) != expected_names[d] ||
                dim_size != expected_sizes[d]) {
                throw std::runtime_error(
                    "Enabled tracer '" + var_name + "' in initial NetCDF file '" + source_file_ +
                    "' has incompatible dimensions; expected (nz, ny, nx) matching the configured "
                    "grid. "
                    "Regenerate the initial file with tools/generate_init_nc.py.");
            }
        }
    }

    // (nz, ny, nx) input
    MPI_Offset start[3];
    MPI_Offset count[3];

    start[0] = 0;
    count[0] = grid_.get_global_points_z();

    start[1] = grid_.get_local_physical_start_y();
    count[1] = grid_.get_local_physical_points_y();

    start[2] = grid_.get_local_physical_start_x();
    count[2] = grid_.get_local_physical_points_x();

    size_t local_read_size = count[0] * count[1] * count[2];
    std::vector<VVM::Real> host_buffer(local_read_size);

#ifdef VVM_USE_DOUBLE_PRECISION
    check_ncmpi_error(ncmpi_get_vara_double_all(ncid, varid, start, count, host_buffer.data()),
        "Failed to read 3D variable");
#else
    check_ncmpi_error(ncmpi_get_vara_float_all(ncid, varid, start, count, host_buffer.data()),
        "Failed to read 3D variable");
#endif

    auto field_view_dev = field.get_mutable_device_data();
    auto field_view_host = Kokkos::create_mirror_view(field_view_dev);

    const int h = grid_.get_halo_cells();
    const int nz_in = static_cast<int>(count[0]);
    const int ny_in = static_cast<int>(count[1]);
    const int nx_in = static_cast<int>(count[2]);
    using HostExec = Kokkos::DefaultHostExecutionSpace;

    Kokkos::parallel_for("Init_Host_Buffer_3D",
        Kokkos::MDRangePolicy<HostExec, Kokkos::Rank<3>>({0, 0, 0}, {nz_in, ny_in, nx_in}),
        [=](const int k, const int j, const int i) {
        size_t flat_idx = static_cast<size_t>(k) * ny_in * nx_in + static_cast<size_t>(j) * nx_in +
                          static_cast<size_t>(i);

        field_view_host(k + h, j + h, i + h) = host_buffer[flat_idx];
    });

    Kokkos::deep_copy(field_view_dev, field_view_host);
}

VVM::Utils::RestartFileMetadata
PnetcdfReader::read_restart_metadata() {
    int ncid = -1;
    check_ncmpi_error(ncmpi_open(comm_, source_file_.c_str(), NC_NOWRITE, MPI_INFO_NULL, &ncid),
        "Failed to open NetCDF file for restart metadata: " + source_file_);

    VVM::Utils::RestartFileMetadata metadata;
    try {
        metadata = read_pnetcdf_restart_metadata(ncid);
    }
    catch (...) {
        ncmpi_close(ncid);
        throw;
    }
    check_ncmpi_error(ncmpi_close(ncid), "Failed to close NetCDF file: " + source_file_);

    if (rank_ == 0) {
        if (!metadata.has_time && !metadata.has_step) {
            std::cout << "  [PnetcdfReader] No restart clock stored in " << source_file_
                      << " (looked for model_time_s / model_step variables or global "
                         "attributes, and a 'time' variable in seconds)."
                      << std::endl;
        }
        else {
            std::cout << "  [PnetcdfReader] Restart clock read from " << source_file_ << ":";
            if (metadata.has_time) {
                std::cout << " time=" << metadata.time_s << " s";
            }
            if (metadata.has_step) {
                std::cout << " step=" << metadata.step;
            }
            std::cout << std::endl;
        }
    }
    return metadata;
}

void
PnetcdfReader::read_and_initialize(VVM::Core::State& state) {
    read_fields(state, /*preserve_terrain=*/false);
}

void
PnetcdfReader::read_fields(VVM::Core::State& state, bool preserve_terrain) {
    if (rank_ == 0) {
        std::cout << "PnetcdfReader: Initializing state from NetCDF file: " << source_file_
                  << std::endl;
    }

    int status = ncmpi_open(comm_, source_file_.c_str(), NC_NOWRITE, MPI_INFO_NULL, &ncid_);
    check_ncmpi_error(status, "Failed to open NetCDF file: " + source_file_);

    try {
        auto file_dims = get_file_dimensions(ncid_);
        validate_dimensions(file_dims);
    }
    catch (const std::exception& e) {
        ncmpi_close(ncid_);
        ncid_ = -1;
        throw;
    }

    std::vector<std::string> vars_1d;
    std::vector<std::string> vars_2d;
    std::vector<std::string> vars_3d;

    const std::string key_1d = config_prefix_ + ".variables_to_read.1d";
    const std::string key_2d = config_prefix_ + ".variables_to_read.2d";
    const std::string key_3d = config_prefix_ + ".variables_to_read.3d";

    const bool has_explicit_3d_list = config_.has_key(key_3d);
    bool canonical_state = false;

    if (config_prefix_ == "restart") {
        RestartVariables restart =
            select_restart_variables(config_, state, rank_, "PnetcdfReader");

        try {
            canonical_state = resolve_canonical_restart_variables(restart, grid_,
                [&](const std::string& name) {
                    int variable = -1;
                    return ncmpi_inq_varid(ncid_, name.c_str(), &variable) == NC_NOERR;
                });
        }
        catch (...) {
            ncmpi_close(ncid_);
            ncid_ = -1;
            throw;
        }

        vars_1d = restart.vars_1d;
        vars_2d = restart.vars_2d;
        vars_3d = restart.vars_3d;
    }
    else {
        if (config_.has_key(key_1d)) {
            vars_1d = config_.get_value<std::vector<std::string>>(key_1d);
        }

        if (config_.has_key(key_2d)) {
            vars_2d = config_.get_value<std::vector<std::string>>(key_2d);
        }

        if (has_explicit_3d_list) {
            vars_3d = config_.get_value<std::vector<std::string>>(key_3d);
        }

        if (config_prefix_ == "netcdf_reader" && config_.initialization().automatic_fields) {
            const auto add_if_present = [&](auto& fields, const char* name) {
                int id = -1;
                if (state.has_field(name) && ncmpi_inq_varid(ncid_, name, &id) == NC_NOERR) {
                    append_unique(fields, name);
                }
            };
            if (Core::is_rll_spatial_atmosphere(config_)) {
                for (const char* name : {"psi", "chi", "chinm1"}) {
                    add_if_present(vars_2d, name);
                }
                if (config_.get_value<bool>("physics.p3.enable_p3", false)) {
                    for (const char* name : {"qc", "qi", "qr", "nc", "ni", "nr", "qm", "bm"}) {
                        add_if_present(vars_3d, name);
                    }
                }
            }
            if (config_.get_value<std::string>("physics.surface_process.land_scheme", "none") ==
                "noahlsm") {
                for (const char* name : {"st1", "st2", "st3", "st4", "sneqv", "snwdph"}) {
                    add_if_present(vars_2d, name);
                }
            }
        }

        for (const auto& tracer_name : state.get_tracer_names()) {
            append_unique(vars_3d, tracer_name);
        }

        for (const auto& source_name : state.get_tracer_source_names()) {
            append_unique(vars_3d, source_name);
        }
    }

    if (preserve_terrain) {
        vars_2d.erase(std::remove(vars_2d.begin(), vars_2d.end(), "topo"), vars_2d.end());
    }

    // Initial-condition reads always include enabled tracers. Restart reads add
    // them only when the restart variable list is inferred, preserving an
    // explicitly configured restart list exactly.
    if (config_prefix_ == "netcdf_reader" || (strict_missing_variables_ && !has_explicit_3d_list)) {
        for (const auto& tracer_name : state.get_tracer_names()) {
            append_unique(vars_3d, tracer_name);
        }
    }
    if (config_prefix_ == "netcdf_reader") {
        for (const auto& source_name : state.get_tracer_source_names()) {
            append_unique(vars_3d, source_name);
        }
    }

    if (strict_missing_variables_ && rank_ == 0) {
        std::cout << "  [PnetcdfReader] Required variables to read from " << source_file_ << ":"
                  << std::endl;
        std::cout << "    1D: " << join_variable_names(vars_1d) << std::endl;
        std::cout << "    2D: " << join_variable_names(vars_2d) << std::endl;
        std::cout << "    3D: " << join_variable_names(vars_3d) << std::endl;
    }

    // A variable listed in the config but absent from State is not a data error:
    // it means this run does not enable the component that owns the field (e.g.
    // sea_land_ice_mask exists only when SurfaceProcess/LandProcess is active).
    // Skip those regardless of strictness, so strict mode keeps catching what it
    // is for -- variables genuinely missing from the NetCDF file.
    auto skip_unowned = [&](const char* dim, const std::string& var_name) {
        if (state.has_field(var_name)) {
            return false;
        }
        if (rank_ == 0) {
            std::cerr << "    - Skipping " << dim << " var '" << var_name
                      << "': no such field in State (owning component not enabled)." << std::endl;
        }
        return true;
    };

    if (!vars_1d.empty()) {
        if (rank_ == 0 && !strict_missing_variables_) {
            std::cout << "  - Attempting to load 1D variables from config key '" << key_1d << "'..."
                      << std::endl;
        }
        for (const auto& var_name : vars_1d) {
            if (skip_unowned("1D", var_name)) {
                continue;
            }
            try {
                read_variable_1d(ncid_, var_name, state.get_field<1>(var_name));
                if (rank_ == 0) {
                    std::cout << "    - Loaded 1D variable: " << var_name << std::endl;
                }
            }
            catch (const std::runtime_error& e) {
                if (strict_missing_variables_) {
                    throw;
                }
                if (rank_ == 0) {
                    std::cerr << "    - Warning for 1D var '" << var_name << "': " << e.what()
                              << std::endl;
                }
            }
        }
    }
    else if (!strict_missing_variables_) {
        if (rank_ == 0) {
            std::cerr << "Warning: Config key '" << key_1d
                      << "' not found. No 1D variables will be read by PnetcdfReader." << std::endl;
        }
    }

    if (!vars_2d.empty()) {
        if (rank_ == 0 && !strict_missing_variables_) {
            std::cout << "  - Attempting to load 2D variables from config key '" << key_2d << "'..."
                      << std::endl;
        }
        for (const auto& var_name : vars_2d) {
            if (skip_unowned("2D", var_name)) {
                continue;
            }
            try {
                read_variable_2d(ncid_, var_name, state.get_field<2>(var_name));
                if (rank_ == 0) {
                    std::cout << "    - Loaded 2D variable: " << var_name << std::endl;
                }
            }
            catch (const std::runtime_error& e) {
                if (strict_missing_variables_) {
                    throw;
                }
                if (rank_ == 0) {
                    std::cerr << "    - Warning for 2D var '" << var_name << "': " << e.what()
                              << std::endl;
                }
            }
        }
    }
    else if (!strict_missing_variables_) {
        if (rank_ == 0) {
            std::cerr << "Warning: Config key '" << key_2d
                      << "' not found. No 2D variables will be read by PnetcdfReader." << std::endl;
        }
    }

    if (!vars_3d.empty()) {
        if (rank_ == 0 && !strict_missing_variables_) {
            std::cout << "  - Attempting to load 3D variables from config key '" << key_3d << "'..."
                      << std::endl;
        }
        for (const auto& var_name : vars_3d) {
            if (skip_unowned("3D", var_name)) {
                continue;
            }
            const bool required_tracer =
                config_prefix_ == "netcdf_reader" &&
                (state.is_tracer(var_name) || state.is_tracer_source(var_name));
            try {
                read_variable_3d(ncid_, var_name, state.get_field<3>(var_name), required_tracer);
                if (config_prefix_ == "netcdf_reader") {
                    state.record_initial_field(var_name);
                }
                if (rank_ == 0) {
                    std::cout << "    - Loaded 3D variable: " << var_name << std::endl;
                }
            }
            catch (const std::runtime_error& e) {
                if (strict_missing_variables_ || required_tracer) {
                    throw;
                }
                if (rank_ == 0) {
                    std::cerr << "    - Warning for 3D var '" << var_name << "': " << e.what()
                              << std::endl;
                }
            }
        }
    }
    else if (!strict_missing_variables_) {
        if (rank_ == 0) {
            std::cerr << "Warning: Config key '" << key_3d
                      << "' not found. No 3D variables will be read by PnetcdfReader." << std::endl;
        }
    }
    else if (config_prefix_ == "restart") {
        throw std::runtime_error("Restart mode did not find any 3D prognostic variables to read.");
    }

    check_ncmpi_error(ncmpi_close(ncid_), "Failed to close NetCDF file");
    ncid_ = -1;
    restored_canonical_horizontal_state_ = canonical_state;

    if (rank_ == 0) {
        std::cout << "Finished loading from NetCDF file." << std::endl;
    }
    // Use per-field template overload to avoid triggering CUDA graph capture.
    // The State& overload calls exchange_halos_impl inside cudaStreamBeginCapture,
    // which bakes stale NCCL buffer addresses into graphs for all graph-enabled fields.
    for (const auto& var_name : vars_1d) {
        if (state.has_field(var_name)) {
            halo_exchanger_.exchange_halos(state.get_field<1>(var_name));
        }
    }
    for (const auto& var_name : vars_2d) {
        if (state.has_field(var_name)) {
            halo_exchanger_.exchange_halos(state.get_field<2>(var_name));
        }
    }
    for (const auto& var_name : vars_3d) {
        if (state.has_field(var_name)) {
            halo_exchanger_.exchange_halos(state.get_field<3>(var_name));
        }
    }
}

} // namespace IO
} // namespace VVM
