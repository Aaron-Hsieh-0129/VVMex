#ifndef VVM_UTILS_INITIALIZATION_CONFIG_HPP
#define VVM_UTILS_INITIALIZATION_CONFIG_HPP

#include "../../externals/json/json.hpp"
#include <string>

namespace VVM::Utils {

struct InitializationConfig {
    enum class Type { Profile, Spatial, Analytic };

    Type type = Type::Profile;
    std::string case_name = "none";
    std::string dynamics_test = "none";
    bool rll = false;
    bool netcdf_terrain = false;
    bool flat = false;
    bool typed = false;
    bool automatic_fields = false;

    bool prescribed_winds() const { return dynamics_test != "none"; }

    // Resolve both input dialects once, before constructing readers or solvers.
    static InitializationConfig resolve(nlohmann::json& config);
};

} // namespace VVM::Utils
#endif
