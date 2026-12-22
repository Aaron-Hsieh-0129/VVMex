# FetchContent can repeat the patch step on an existing checkout.
find_package(Git REQUIRED)
set(patch "${CMAKE_CURRENT_LIST_DIR}/defer-matplotlib.patch")
execute_process(COMMAND "${GIT_EXECUTABLE}" apply --reverse --check "${patch}"
                RESULT_VARIABLE reverse_status ERROR_QUIET)
if(NOT reverse_status EQUAL 0)
  execute_process(COMMAND "${GIT_EXECUTABLE}" apply "${patch}" COMMAND_ERROR_IS_FATAL ANY)
endif()
