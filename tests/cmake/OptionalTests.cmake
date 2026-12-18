# --- physics tier: GPU only, ~80 s. P3, RRTMGP and the Noah land model -----
# Forced OFF on a CPU build by the backend guard above: tests/references_cpu/
# has no digests for these cases, so they would fail for the wrong reason.
if(VVM_TEST_PHYSICS)
    add_case_test(evergreen          1 physics)
    add_case_test(grass              1 physics)
    add_case_test(urban              1 physics)
    add_case_test(sea_grass_mountain 1 physics)
    add_case_test(sea_urban_mountain 1 physics)
    add_case_test(rcemip             1 physics --enable-random-perturbation)
endif()

# --- multirank: needs 4 real GPUs, ~30 s ----------------------------------
# Four ranks exercise both horizontal directions. The affine mountain
# case splits the perturbed temperature field before turbulence reads it.
if(VVM_TEST_MULTIRANK)
    add_rank_invariance_test(twisting 4)
    add_rank_invariance_test(2dbubble 4)
    add_rank_invariance_test(mountain 2 AFFINE)
endif()
