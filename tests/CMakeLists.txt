# Eigen3 is found in root CMakeLists.txt
include_directories(${EIGEN3_INCLUDE_DIR})

# Compile the actual test and its allowed headers in a separate tree. Relative
# includes must not be able to reach a solver through the source checkout.
function(add_isolated_psv_test name)
    string(MD5 selection "${ARGN}")
    set(tree "${CMAKE_CURRENT_BINARY_DIR}/isolated/${name}-${selection}")
    foreach(header IN LISTS ARGN)
        configure_file("../src/${header}" "${tree}/src/${header}" COPYONLY)
    endforeach()
    configure_file("test_${name}.cpp" "${tree}/tests/test_${name}.cpp" COPYONLY)
    add_executable(test_${name} "${tree}/tests/test_${name}.cpp")
    target_compile_options(test_${name} PRIVATE ${DISPER26_MATH_FLAGS})
    target_link_libraries(test_${name} PRIVATE Eigen3::Eigen disper26_autodiff_headers)
    add_test(NAME ${name} COMMAND test_${name})
endfunction()

set(psv_base_headers
    core/physics.hpp eval_counters.hpp dispersion_hyperbolic.hpp dispersion_entire.hpp
    psv/stack.hpp)
set(cowling_spectrum_headers psv/solid/cowling_minors.hpp psv/solid/vti_cowling_spectrum.hpp)
set(cowling_halfspace_headers ${cowling_spectrum_headers}
    psv/solid/cowling_halfspace.hpp psv/solid/halfspace_moment.hpp)
set(cowling_water_headers
    psv/fluid/cowling.hpp psv/fluid/gravity_coordinate.hpp psv/coupled/cowling_common.hpp)
add_isolated_psv_test(cowling_common ${psv_base_headers} ${cowling_halfspace_headers}
    psv/solid/impedance.hpp ${cowling_water_headers})

# Neither local search can import the ordinary lookup, the other search,
# the subdivided solver or an analytical gravity correction.
set(cowling_local_headers ${psv_base_headers} ${cowling_spectrum_headers} ${cowling_water_headers}
    psv/coupled/solution.hpp psv/coupled/cowling_refine.hpp
    psv/solid/cowling_whole_layer.hpp psv/solid/cowling_whole_layer_ad.hpp)
add_isolated_psv_test(cowling_rayleigh_isolated ${cowling_local_headers}
    psv/coupled/cowling_rayleigh_local.hpp)
add_isolated_psv_test(cowling_external_isolated ${cowling_local_headers}
    psv/coupled/cowling_external_local.hpp)

set(psv_ordinary_headers ${psv_base_headers} dispersion_rayleigh.hpp
    psv/solid/elastic.hpp psv/solid/halfspace.hpp psv/solid/impedance.hpp psv/solid/subspace.hpp
    psv/fluid/acoustic.hpp psv/fluid/cowling.hpp psv/propagation.hpp
    psv/coupled/solution.hpp psv/coupled/secular.hpp)

# Only the Rayleigh adapter combines the local search with ordinary mode
# lookup. The mixed comparison test also imports validation and the other search.
set(rayleigh_adapter_headers ${psv_ordinary_headers} ${cowling_local_headers})
list(REMOVE_DUPLICATES rayleigh_adapter_headers)
add_isolated_psv_test(cowling_rayleigh_adapter ${rayleigh_adapter_headers}
    cowling_rayleigh.hpp psv/coupled/cowling_rayleigh_local.hpp
    core/mode_count_types.hpp psv/mode_count.hpp psv/coupled/ocean_count.hpp
    dispersion_interface.hpp disper26.cpp energy_entire.hpp energy_coefficients.hpp
    psv/coupled/eigenfunctions.hpp psv/coupled/eigenstates.hpp psv/coupled/energy.hpp
    sh/halfspace.hpp sh/mode_count.hpp sh/propagation.hpp
    grid_refinement_geometry.hpp romberg_engine.hpp sensitivity_utils.hpp velocity_grid.hpp)

# Public compliance uses ordinary Rayleigh roots and fluid loading. Keep
# both direct searches and experimental solid-gravity kernels unavailable.
add_isolated_psv_test(compliance ${psv_ordinary_headers}
    core/mode_count_types.hpp psv/mode_count.hpp psv/coupled/ocean_count.hpp
    psv/fluid/gravity_coordinate.hpp psv/coupled/external_gravity.hpp
    compliance/solid.hpp compliance/kernels.hpp)

# The phase correction consumes a supplied ordinary mode. Neither the
# ordinary root finder nor the two direct Cowling searches are available.
add_isolated_psv_test(gravity_analytical ${psv_ordinary_headers} ${cowling_halfspace_headers}
    gravity/analytical.hpp energy_entire.hpp energy_coefficients.hpp
    psv/coupled/eigenfunctions.hpp psv/coupled/eigenstates.hpp)

add_executable(test_gravity_phase_api test_gravity_phase_api.cpp)
target_link_libraries(test_gravity_phase_api PRIVATE disper26::api)
add_test(NAME gravity_phase_api COMMAND test_gravity_phase_api)

add_executable(test_cowling_rayleigh_api test_cowling_rayleigh_api.cpp)
target_link_libraries(test_cowling_rayleigh_api PRIVATE disper26::api)
add_test(NAME cowling_rayleigh_api COMMAND test_cowling_rayleigh_api)

# The following comparison tests may include src/validation. WholeLayerSolver
# and WholeLayerVtiSolver still use subdivided propagation to certify roots.
add_executable(test_solid_cowling test_solid_cowling.cpp)
target_compile_options(test_solid_cowling PRIVATE ${DISPER26_MATH_FLAGS})
target_link_libraries(test_solid_cowling PRIVATE Eigen3::Eigen disper26_autodiff_headers)
add_test(NAME solid_cowling COMMAND test_solid_cowling)

add_executable(test_vti_cowling test_vti_cowling.cpp)
target_compile_options(test_vti_cowling PRIVATE ${DISPER26_MATH_FLAGS})
target_link_libraries(test_vti_cowling PRIVATE Eigen3::Eigen disper26_autodiff_headers)
add_test(NAME vti_cowling COMMAND test_vti_cowling)

add_executable(test_cowling_whole_layer test_cowling_whole_layer.cpp)
target_compile_options(test_cowling_whole_layer PRIVATE ${DISPER26_MATH_FLAGS})
target_link_libraries(test_cowling_whole_layer PRIVATE Eigen3::Eigen disper26_autodiff_headers)
add_test(NAME cowling_whole_layer COMMAND test_cowling_whole_layer)

add_executable(test_cowling_external_local test_cowling_external_local.cpp)
target_compile_options(test_cowling_external_local PRIVATE ${DISPER26_MATH_FLAGS})
target_link_libraries(test_cowling_external_local PRIVATE Eigen3::Eigen disper26_autodiff_headers)
add_test(NAME cowling_external_local COMMAND test_cowling_external_local)

add_executable(test_cowling_rayleigh_local test_cowling_rayleigh_local.cpp)
target_compile_options(test_cowling_rayleigh_local PRIVATE ${DISPER26_MATH_FLAGS})
target_link_libraries(test_cowling_rayleigh_local PRIVATE Eigen3::Eigen disper26_autodiff_headers)
add_test(NAME cowling_rayleigh_local COMMAND test_cowling_rayleigh_local)

add_executable(test_vti_cowling_coupled test_vti_cowling_coupled.cpp)
target_compile_options(test_vti_cowling_coupled PRIVATE ${DISPER26_MATH_FLAGS})
target_link_libraries(test_vti_cowling_coupled PRIVATE Eigen3::Eigen disper26_autodiff_headers)
add_test(NAME vti_cowling_coupled COMMAND test_vti_cowling_coupled)

# Exercise adjacent binary64 cutoffs under both contraction settings.
# Native ISA selection applies only to tests built for the local host.
if(NOT CMAKE_CROSSCOMPILING AND CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang)$"
   AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|aarch64)$")
    foreach(contract IN ITEMS off fast)
        foreach(test_name IN ITEMS vti_cowling cowling_whole_layer cowling_external_local cowling_rayleigh_local)
            set(target test_${test_name}_fma_${contract})
            add_executable(${target} test_${test_name}.cpp)
            target_compile_options(${target} PRIVATE ${DISPER26_MATH_FLAGS}
                                   -march=native -ffp-contract=${contract})
            target_link_libraries(${target} PRIVATE Eigen3::Eigen disper26_autodiff_headers)
            add_test(NAME ${test_name}_fma_${contract} COMMAND ${target})
        endforeach()
    endforeach()
endif()

add_executable(test_coupled_cowling test_coupled_cowling.cpp)
target_compile_options(test_coupled_cowling PRIVATE ${DISPER26_MATH_FLAGS})
target_link_libraries(test_coupled_cowling PRIVATE Eigen3::Eigen disper26_autodiff_headers)
add_test(NAME coupled_cowling COMMAND test_coupled_cowling)

add_executable(test_solid_cowling_kernels test_solid_cowling_kernels.cpp)
target_compile_options(test_solid_cowling_kernels PRIVATE ${DISPER26_MATH_FLAGS})
target_link_libraries(test_solid_cowling_kernels PRIVATE Eigen3::Eigen disper26_autodiff_headers)
add_test(NAME solid_cowling_kernels COMMAND test_solid_cowling_kernels)

add_executable(test_vti_cowling_kernels test_vti_cowling_kernels.cpp)
target_compile_options(test_vti_cowling_kernels PRIVATE ${DISPER26_MATH_FLAGS})
target_link_libraries(test_vti_cowling_kernels PRIVATE Eigen3::Eigen disper26_autodiff_headers)
add_test(NAME vti_cowling_kernels COMMAND test_vti_cowling_kernels)

add_executable(test_dispersion_context test_dispersion_context.cpp)
add_test(NAME dispersion_context COMMAND test_dispersion_context)

add_executable(test_dispersion_curve_context test_dispersion_curve_context.cpp)
target_link_libraries(test_dispersion_curve_context PRIVATE disper26::api)
add_test(NAME dispersion_curve_context COMMAND test_dispersion_curve_context)

add_executable(test_dispersion_tracking_snapshot test_dispersion_tracking_snapshot.cpp)
target_link_libraries(test_dispersion_tracking_snapshot PRIVATE disper26::api)
add_test(NAME dispersion_tracking_snapshot COMMAND test_dispersion_tracking_snapshot)

add_executable(test_dispersion_tracking test_dispersion_tracking.cpp)
target_compile_options(test_dispersion_tracking PRIVATE ${DISPER26_MATH_FLAGS})
target_link_libraries(test_dispersion_tracking PRIVATE Eigen3::Eigen disper26_autodiff_headers)
add_test(NAME dispersion_tracking COMMAND test_dispersion_tracking)

add_executable(test_api_c test_api_c.cpp)
target_link_libraries(test_api_c PRIVATE disper26::api)
add_test(NAME public_api_c COMMAND test_api_c)

add_executable(test_api_c11 ../examples/native/dispersion.c)
target_compile_features(test_api_c11 PRIVATE c_std_11)
target_link_libraries(test_api_c11 PRIVATE disper26::api)
add_test(NAME public_api_c11 COMMAND test_api_c11)
set_tests_properties(public_api_c11 PROPERTIES PASS_REGULAR_EXPRESSION "2[.]856 km/s")

find_package(Threads REQUIRED)
add_executable(test_api_threads test_api_threads.cpp)
target_link_libraries(test_api_threads PRIVATE disper26::api Threads::Threads)
add_test(NAME public_api_threads COMMAND test_api_threads)

add_executable(test_brent_known_values test_brent_known_values.cpp)
target_compile_options(test_brent_known_values PRIVATE ${DISPER26_MATH_FLAGS})
target_link_libraries(test_brent_known_values Eigen3::Eigen disper26_autodiff_headers)
add_test(NAME brent_known_values COMMAND test_brent_known_values)

foreach(backend_variant default custom)
    set(backend_test test_dispersion_math_backend_${backend_variant})
    add_executable(${backend_test} test_dispersion_math_backend.cpp)
    target_compile_options(${backend_test} PRIVATE ${DISPER26_MATH_FLAGS})
    target_link_libraries(${backend_test} PRIVATE Eigen3::Eigen disper26_autodiff_headers)
    if(backend_variant STREQUAL "custom")
        target_compile_definitions(${backend_test} PRIVATE
            DISPER26_HYPERBOLIC_BACKEND_HEADER="${CMAKE_CURRENT_SOURCE_DIR}/math_backend_probe.hpp")
    endif()
    add_test(NAME dispersion_math_backend_${backend_variant} COMMAND ${backend_test})
endforeach()

add_executable(benchmark_dispersion_math EXCLUDE_FROM_ALL benchmark_dispersion_math.cpp)
target_compile_options(benchmark_dispersion_math PRIVATE ${DISPER26_MATH_FLAGS})
target_link_libraries(benchmark_dispersion_math PRIVATE Eigen3::Eigen disper26_autodiff_headers)

add_executable(test_regular_layer_propagation test_regular_layer_propagation.cpp)
target_compile_options(test_regular_layer_propagation PRIVATE ${DISPER26_MATH_FLAGS})
target_link_libraries(test_regular_layer_propagation PRIVATE Eigen3::Eigen disper26_autodiff_headers)
add_test(NAME regular_layer_propagation COMMAND test_regular_layer_propagation)

add_executable(test_love_upward_convention test_love_upward_convention.cpp)
target_compile_options(test_love_upward_convention PRIVATE ${DISPER26_MATH_FLAGS})
target_link_libraries(test_love_upward_convention PRIVATE Eigen3::Eigen disper26_autodiff_headers)
add_test(NAME love_upward_convention COMMAND test_love_upward_convention)

add_executable(test_real_rayleigh test_real_rayleigh.cpp)
target_compile_options(test_real_rayleigh PRIVATE ${DISPER26_MATH_FLAGS} $<$<NOT:$<PLATFORM_ID:Darwin>>:-march=native>)
target_link_libraries(test_real_rayleigh PRIVATE Eigen3::Eigen disper26_autodiff_headers)
add_test(NAME real_rayleigh COMMAND test_real_rayleigh)

add_executable(probe_group_velocity_accuracy EXCLUDE_FROM_ALL probe_group_velocity_accuracy.cpp)
target_compile_options(probe_group_velocity_accuracy PRIVATE ${DISPER26_MATH_FLAGS})
target_link_libraries(probe_group_velocity_accuracy PRIVATE Eigen3::Eigen disper26_autodiff_headers)

add_executable(test_regular_energy_integrals test_regular_energy_integrals.cpp)
target_compile_options(test_regular_energy_integrals PRIVATE ${DISPER26_MATH_FLAGS})
target_link_libraries(test_regular_energy_integrals PRIVATE Eigen3::Eigen disper26_autodiff_headers)
add_test(NAME regular_energy_integrals COMMAND test_regular_energy_integrals)

add_executable(probe_energy_integrals EXCLUDE_FROM_ALL probe_energy_integrals.cpp)
target_compile_options(probe_energy_integrals PRIVATE ${DISPER26_MATH_FLAGS})
target_link_libraries(probe_energy_integrals PRIVATE Eigen3::Eigen disper26_autodiff_headers)

# These reference checks require more precision than binary64. Apple Silicon
# has a 53-bit long double; keep the checks intact and report their exclusion.
include(CheckCXXSourceCompiles)
check_cxx_source_compiles("#include <limits>
static_assert(std::numeric_limits<long double>::digits > std::numeric_limits<double>::digits, \"extended precision required\");
int main() { return 0; }" DISPER26_HAS_EXTENDED_LONG_DOUBLE)
if(DISPER26_HAS_EXTENDED_LONG_DOUBLE)
    add_executable(test_dispersion_taylor_double test_dispersion_taylor_double.cpp)
    target_compile_definitions(test_dispersion_taylor_double PRIVATE
        DISPER26_EXPERIMENT_TAYLOR_CS=1 DISPER26_EXPERIMENT_TAYLOR_CS_PAIRED=1)
    target_compile_options(test_dispersion_taylor_double PRIVATE ${DISPER26_MATH_FLAGS})
    target_link_libraries(test_dispersion_taylor_double Eigen3::Eigen disper26_autodiff_headers)
    add_test(NAME dispersion_taylor_double COMMAND test_dispersion_taylor_double)

    function(add_shared_hyperbolic_test target taylor_mode paired_mode)
        set(shared_test test_dispersion_shared_hyperbolic_${target})
        add_executable(${shared_test} test_dispersion_shared_hyperbolic.cpp)
        target_compile_definitions(${shared_test} PRIVATE
            DISPER26_EXPERIMENT_SHARED_CS=1
            DISPER26_EXPERIMENT_TAYLOR_CS=${taylor_mode}
            DISPER26_EXPERIMENT_TAYLOR_CS_PAIRED=${paired_mode})
        target_compile_options(${shared_test} PRIVATE ${DISPER26_MATH_FLAGS})
        target_link_libraries(${shared_test} Eigen3::Eigen disper26_autodiff_headers)
        add_test(NAME dispersion_shared_hyperbolic_${target} COMMAND ${shared_test})
    endfunction()

    add_shared_hyperbolic_test(taylor_0_paired_0 0 0)
    add_shared_hyperbolic_test(taylor_1_paired_0 1 0)
    add_shared_hyperbolic_test(taylor_1_paired_1 1 1)

else()
    message(STATUS "Skipping Taylor/shared-hyperbolic reference tests: long double has no extra precision")
endif()

# Build the autodiff verification test (minimal)
add_executable(test_autodiff_basic EXCLUDE_FROM_ALL test_autodiff_basic.cpp)
target_link_libraries(test_autodiff_basic disper26_lib Eigen3::Eigen disper26_autodiff_headers)

add_executable(test_autodiff_eigen_indexed test_autodiff_eigen_indexed.cpp)
target_link_libraries(test_autodiff_eigen_indexed Eigen3::Eigen disper26_autodiff_headers)
add_test(NAME autodiff_eigen_indexed COMMAND test_autodiff_eigen_indexed)

# Build the autodiff forward mode sensitivity test
add_executable(test_autodiff_forward_sensitivity EXCLUDE_FROM_ALL test_autodiff_forward_sensitivity.cpp)
target_link_libraries(test_autodiff_forward_sensitivity disper26_lib Eigen3::Eigen disper26_autodiff_headers)

# Build the Full AD group velocity kernel test (with L2 scaling)
# add_executable(test_full_ad_group_velocity_kernel test_full_ad_group_velocity_kernel.cpp)
# target_link_libraries(test_full_ad_group_velocity_kernel disper26_lib Eigen3::Eigen disper26_autodiff_headers)

# Build the Love wave group velocity kernel test
add_executable(test_love_group_velocity_kernel EXCLUDE_FROM_ALL test_love_group_velocity_kernel.cpp)
target_link_libraries(test_love_group_velocity_kernel disper26_lib Eigen3::Eigen)

# Build the Romberg stability test
add_executable(test_romberg_stability EXCLUDE_FROM_ALL test_romberg_stability.cpp)
target_link_libraries(test_romberg_stability disper26_lib Eigen3::Eigen)

# Direct-dispersion level roots retained for derivative consumers.
add_executable(test_romberg_root_trace test_romberg_root_trace.cpp)
target_link_libraries(test_romberg_root_trace disper26_lib Eigen3::Eigen)
add_test(NAME romberg_root_trace COMMAND test_romberg_root_trace)

# Build the Full AD group velocity sensitivity test
add_executable(test_group_velocity_full_ad EXCLUDE_FROM_ALL test_group_velocity_full_ad.cpp)
target_link_libraries(test_group_velocity_full_ad disper26_lib Eigen3::Eigen disper26_autodiff_headers)

# Build the backward mode sensitivity test
add_executable(test_backward_mode_sensitivity EXCLUDE_FROM_ALL test_backward_mode_sensitivity.cpp)
target_link_libraries(test_backward_mode_sensitivity disper26_lib Eigen3::Eigen disper26_autodiff_headers)

# Build the vectorized forward mode test
add_executable(test_vectorized_forward EXCLUDE_FROM_ALL test_vectorized_forward.cpp)
target_link_libraries(test_vectorized_forward disper26_lib Eigen3::Eigen)

# Build the isotropic half-space test
add_executable(test_halfspace_isotropic EXCLUDE_FROM_ALL test_halfspace_isotropic.cpp)
target_link_libraries(test_halfspace_isotropic disper26_lib Eigen3::Eigen)

# Build the sensitivity verification test
add_executable(test_sensitivity_halfspace EXCLUDE_FROM_ALL test_sensitivity_halfspace.cpp)
target_link_libraries(test_sensitivity_halfspace disper26_lib Eigen3::Eigen)

# Build the group velocity test
add_executable(test_group_velocity EXCLUDE_FROM_ALL test_group_velocity.cpp)
target_link_libraries(test_group_velocity disper26_lib Eigen3::Eigen)

# Build the group sensitivity test
add_executable(test_group_sensitivity EXCLUDE_FROM_ALL test_group_sensitivity.cpp)
target_link_libraries(test_group_sensitivity disper26_lib Eigen3::Eigen)

# Build the scaling verification test
add_executable(test_scaling EXCLUDE_FROM_ALL test_scaling.cpp)
target_link_libraries(test_scaling disper26_lib Eigen3::Eigen)

# Build the love wave model test
add_executable(test_love_model EXCLUDE_FROM_ALL test_love_model.cpp)
target_link_libraries(test_love_model disper26_lib Eigen3::Eigen)

# Build the love kernels test
add_executable(test_love_kernels EXCLUDE_FROM_ALL test_love_kernels.cpp)
target_link_libraries(test_love_kernels disper26_lib Eigen3::Eigen)

# Build the isotropic helper test
add_executable(test_isotropic_helper EXCLUDE_FROM_ALL test_isotropic_helper.cpp)
target_link_libraries(test_isotropic_helper disper26_lib Eigen3::Eigen)

# Build the Rayleigh direct-apply equivalence test



# Thickness kernel regression
add_executable(test_thickness_kernels test_thickness_kernels.cpp)
target_link_libraries(test_thickness_kernels Eigen3::Eigen disper26_autodiff_headers)
add_test(NAME thickness_kernels COMMAND test_thickness_kernels)

add_executable(test_ocean_mode_count EXCLUDE_FROM_ALL test_ocean_mode_count.cpp)
target_link_libraries(test_ocean_mode_count PRIVATE Eigen3::Eigen disper26_autodiff_headers)

# Per-layer phase counters (countModesLayerRayleigh / countModesLayerLove).
# Was an orphan for months -- absent from this list, so nobody noticed it had
# stopped building. Keep it here.
add_executable(verify_mode_count verify_mode_count.cpp)
target_compile_options(verify_mode_count PRIVATE ${DISPER26_MATH_FLAGS})
target_link_libraries(verify_mode_count Eigen3::Eigen disper26_autodiff_headers)
add_test(NAME legacy_layer_mode_count COMMAND verify_mode_count)

add_executable(benchmark_energy_candidates EXCLUDE_FROM_ALL benchmark_energy_candidates.cpp)
target_compile_options(benchmark_energy_candidates PRIVATE ${DISPER26_MATH_FLAGS} $<$<NOT:$<PLATFORM_ID:Darwin>>:-march=native>)
target_link_libraries(benchmark_energy_candidates PRIVATE Eigen3::Eigen disper26_autodiff_headers)

add_executable(benchmark_group_velocity EXCLUDE_FROM_ALL benchmark_group_velocity.cpp)
target_compile_options(benchmark_group_velocity PRIVATE ${DISPER26_MATH_FLAGS} $<$<NOT:$<PLATFORM_ID:Darwin>>:-march=native>)
target_link_libraries(benchmark_group_velocity PRIVATE Eigen3::Eigen disper26_autodiff_headers)

# Allocation instrumentation runs separately from wall-clock benchmarks.
add_executable(benchmark_dispersion_allocations EXCLUDE_FROM_ALL benchmark_dispersion_allocations.cpp)
target_include_directories(benchmark_dispersion_allocations PRIVATE ../src)
target_compile_definitions(benchmark_dispersion_allocations PRIVATE DISPER26_CONTEXT_AVAILABLE=1)
target_compile_options(benchmark_dispersion_allocations PRIVATE ${DISPER26_MATH_FLAGS})
target_link_libraries(benchmark_dispersion_allocations PRIVATE Eigen3::Eigen disper26_autodiff_headers Threads::Threads)


add_executable(test_signed_ellipticity test_signed_ellipticity.cpp)
target_compile_options(test_signed_ellipticity PRIVATE ${DISPER26_MATH_FLAGS})
target_link_libraries(test_signed_ellipticity PRIVATE Eigen3::Eigen disper26_autodiff_headers)
add_test(NAME signed_ellipticity COMMAND test_signed_ellipticity)

# Runtime assertions are part of the test contract, including Release builds.
# Keep production library/executable flags unchanged.
get_property(disper26_test_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
foreach(disper26_test_target IN LISTS disper26_test_targets)
    if(disper26_test_target MATCHES "^test_|^verify_mode_count$")
        target_compile_options(${disper26_test_target} PRIVATE
            $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-UNDEBUG>
            $<$<CXX_COMPILER_ID:MSVC>:/UNDEBUG>)
    endif()
endforeach()
