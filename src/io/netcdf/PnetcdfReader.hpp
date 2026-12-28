#ifndef VVM_READERS_PNETCDFREADER_HPP
#define VVM_READERS_PNETCDFREADER_HPP

#include "io/Reader.hpp"
#include "core/grid/Grid.hpp"
#include "core/state/State.hpp"
#include "core/Parameters.hpp"
#include "core/vvm_types.hpp"
#include "core/haloexchange/HaloExchanger.hpp"
#include "utils/ConfigurationManager.hpp"

#include <string>
#include <map>
#include <vector>
#include <stdexcept>
#include <mpi.h>
#include <pnetcdf.h>

namespace VVM {
namespace IO {

class PnetcdfReader : public Reader {
public:
    PnetcdfReader(const std::string& filepath,
        const VVM::Core::Grid& grid,
        const VVM::Core::Parameters& params,
        const VVM::Utils::ConfigurationManager& config,
        VVM::Core::HaloExchanger& halo_exchanger,
        const std::string& config_prefix = "netcdf_reader");

    ~PnetcdfReader() override;

    void read_and_initialize(VVM::Core::State& state) override;

    void read_fields(VVM::Core::State& state, bool preserve_terrain);

    // Restart clock stored in the file. NetCDF restart sources are produced
    // outside this model, so only unambiguous metadata is accepted -- see
    // io/netcdf/PnetcdfRestartMetadata.hpp. Collective: call it on every rank.
    VVM::Utils::RestartFileMetadata read_restart_metadata() override;

private:
    void check_ncmpi_error(int status, const std::string& msg) const;

    template <size_t Dim>
    void read_variable_1d(int ncid, const std::string& var_name, VVM::Core::Field<Dim>& field);

    template <size_t Dim>
    void read_variable_2d(int ncid, const std::string& var_name, VVM::Core::Field<Dim>& field);

    template <size_t Dim>
    void read_variable_3d(int ncid,
        const std::string& var_name,
        VVM::Core::Field<Dim>& field,
        bool required_tracer = false);

    std::map<std::string, MPI_Offset> get_file_dimensions(int ncid) const;
    void validate_dimensions(const std::map<std::string, MPI_Offset>& file_dims) const;
    void validate_variable_dimensions(int ncid,
        int varid,
        const std::string& variable,
        const std::vector<std::string>& expected_names,
        const std::vector<MPI_Offset>& expected_sizes) const;

    std::string source_file_;
    const VVM::Core::Grid& grid_;
    const VVM::Core::Parameters& params_;
    const VVM::Utils::ConfigurationManager& config_;
    std::string config_prefix_;
    bool strict_missing_variables_ = false;

    MPI_Comm comm_;
    int rank_;
    int ncid_; // NetCDF file ID

    Core::HaloExchanger& halo_exchanger_;
};

} // namespace IO
} // namespace VVM

#endif // VVM_READERS_PNETCDFREADER_HPP
