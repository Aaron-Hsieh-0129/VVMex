#ifndef VVM_IO_RESTART_VARIABLES_HPP
#define VVM_IO_RESTART_VARIABLES_HPP

#include <string>
#include <functional>
#include <vector>

#include "core/state/State.hpp"
#include "utils/ConfigurationManager.hpp"

namespace VVM {
namespace IO {

// Persistent State fields that must survive a restart. Mapped canonical wind
// and vorticity must be restored directly; staggered mixed transforms are not
// invertible by applying the inverse pointwise matrix.
struct RestartVariables {
    std::vector<std::string> vars_1d;
    std::vector<std::string> vars_2d;
    std::vector<std::string> vars_3d;

    bool
    empty() const {
        return vars_1d.empty() && vars_2d.empty() && vars_3d.empty();
    }
};

RestartVariables infer_restart_variables(const Utils::ConfigurationManager& config,
    const Core::State& state);

// Allow older physical-only checkpoints only for diagonal coordinate maps.
// Returns true when the complete canonical horizontal state is available.
bool resolve_canonical_restart_variables(RestartVariables& variables,
    const Core::Grid& grid,
    const std::function<bool(const std::string&)>& contains);

// Explicit restart.variables_to_read entries may add extra fields, but may not
// remove state required by the active model configuration.
RestartVariables select_restart_variables(
    const Utils::ConfigurationManager& config, const Core::State& state, int rank, const char* tag);

// All writers include registered VEN2D and internal solver history.
// output.restart_capable also includes the rest of the inferred restart state.
std::vector<std::string> append_restart_output_fields(const Utils::ConfigurationManager& config,
    const Core::State& state,
    std::vector<std::string> fields_to_output);

void print_restart_variables(
    const RestartVariables& variables, const std::string& source, int rank, const char* tag);

} // namespace IO
} // namespace VVM

#endif
