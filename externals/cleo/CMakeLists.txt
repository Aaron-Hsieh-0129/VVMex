message(STATUS "Fetching CLEO library...")

include(FetchContent)
FetchContent_Declare(
  cleo
  GIT_REPOSITORY https://github.com/Lance798/CLEO.git
  GIT_TAG        3f8178fcb662584147f30a1b4ff60b39e27ffa73
  PATCH_COMMAND ${CMAKE_COMMAND} -P "${CMAKE_CURRENT_LIST_DIR}/patch-cleopy.cmake"
  FIND_PACKAGE_ARGS 0.69 NAMES CLEO
)

set(CLEO_COUPLED_DYNAMICS "null")
set(CLEO_DOMAIN "cartesian")
FetchContent_MakeAvailable(cleo)

