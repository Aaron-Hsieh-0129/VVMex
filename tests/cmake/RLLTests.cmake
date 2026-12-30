# Model-level RLL suites are independent of the small field/unit tests.
if(VVM_TEST_RLL)
    vvm_add_model_test(test_barotropic_jet_shared_model
        SCRIPT check_barotropic_jet_model.py OUTPUT testing_output_barotropic_jet
        TIMEOUT 300 LABELS rll)
    vvm_add_model_test(test_rll_mountain_shared_model
        SCRIPT check_rll_mountain.py OUTPUT rll_mountain_tests
        TIMEOUT 600 LABELS rll)
    vvm_add_model_test(test_barotropic_jet_pcg
        SCRIPT check_barotropic_jet_model.py OUTPUT barotropic_jet_pcg
        TIMEOUT 300 LABELS rll pcg ARGS --pcg)
    vvm_add_model_test(test_rll_mountain_pcg
        SCRIPT check_rll_mountain.py OUTPUT rll_mountain_pcg
        TIMEOUT 600 LABELS rll pcg ARGS --pcg)
    if(VVM_TEST_BP5)
        vvm_add_model_test(test_rll_bp5_history
            SCRIPT check_rll_bp5.py OUTPUT rll_bp5_tests
            TIMEOUT 600 LABELS rll bp5)
        vvm_add_model_test(test_rll_bp5_restart
            SCRIPT check_rll_restart.py OUTPUT rll_bp5_restart_tests
            TIMEOUT 600 LABELS rll bp5 restart)
        _vvm_set_test_resources(test_rll_bp5_restart 2)
        vvm_add_model_test(test_rll_bp5_restart_pcg
            SCRIPT check_rll_restart.py OUTPUT rll_bp5_restart_pcg
            TIMEOUT 600 LABELS rll bp5 restart pcg ARGS --pcg)
        _vvm_set_test_resources(test_rll_bp5_restart_pcg 2)
        vvm_add_model_test(test_wind_restart_modes_pcg
            SCRIPT check_wind_restart_modes.py OUTPUT wind_restart_modes_pcg
            TIMEOUT 600 LABELS rll bp5 restart pcg ARGS --pcg)
        vvm_add_model_test(test_wind_restart_modes
            SCRIPT check_wind_restart_modes.py OUTPUT wind_restart_modes_tests
            TIMEOUT 600 LABELS rll bp5 restart)
    endif()
endif()

if(VVM_TEST_REGRESSION OR VVM_TEST_RLL_PHYSICS)
    vvm_add_model_test(test_rll_spatial_p3
        SCRIPT check_rll_spatial_p3.py OUTPUT rll_spatial_p3_tests
        TIMEOUT 300 LABELS regression rll-physics restart)
endif()

if(VVM_TEST_RLL_PHYSICS)
    vvm_add_model_test(test_p3_column_chunks
        SCRIPT check_p3_column_chunks.py OUTPUT p3_column_chunk_tests
        TIMEOUT 600 LABELS rll-physics physics)
    if(VVM_TEST_MULTIRANK)
        vvm_add_model_test(test_p3_column_chunks_r2
            SCRIPT check_p3_column_chunks.py OUTPUT p3_column_chunk_tests_r2
            TIMEOUT 600 LABELS rll-physics physics multirank ARGS --ranks 2)
        _vvm_set_test_resources(test_p3_column_chunks_r2 2)
    endif()
    vvm_add_model_test(test_rll_turbulence_model
        SCRIPT check_rll_turbulence_model.py OUTPUT rll_turbulence_model_tests
        TIMEOUT 240 LABELS rll-physics)
    vvm_add_model_test(test_rll_surface_model
        SCRIPT check_rll_surface_model.py OUTPUT rll_surface_model_tests
        TIMEOUT 300 LABELS rll-physics)
    vvm_add_model_test(test_rll_turbulence_surface_model
        SCRIPT check_rll_turbulence_surface_model.py OUTPUT rll_turbulence_surface_model_tests
        TIMEOUT 300 LABELS rll-physics)
    vvm_add_model_test(test_rll_p3_initialization
        SCRIPT check_rll_p3_initialization.py OUTPUT rll_p3_initialization_tests
        TIMEOUT 300 LABELS rll-physics)
    vvm_add_model_test(test_rll_p3_uniform_model
        SCRIPT check_rll_p3_uniform_model.py OUTPUT rll_p3_uniform_model_tests
        TIMEOUT 360 LABELS rll-physics physics)
    vvm_add_model_test(test_rll_p3_model
        SCRIPT check_rll_p3_model.py OUTPUT rll_p3_model_tests
        TIMEOUT 420 LABELS rll-physics physics)
    vvm_add_model_test(test_rll_periodic_p3_model
        SCRIPT check_rll_p3_model.py OUTPUT rll_periodic_p3_model_tests
        TIMEOUT 420 LABELS rll-physics physics ARGS --periodic)
    vvm_add_model_test(test_rll_periodic_rest_model
        SCRIPT check_rll_p3_model.py OUTPUT rll_periodic_rest_model_tests
        TIMEOUT 420 LABELS rll-physics physics ARGS --periodic --rest)
endif()
