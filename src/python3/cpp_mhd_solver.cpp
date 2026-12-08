#if !defined(PHARE_SIM_STR) || !defined(PHARE_SIM_ID)
#error // needs PHARE_SIM_STR! like "1, 1, 1"
#endif // PHARE_SIM_STR

#include "python3/cpp_simulator_options.hpp"

#include "simulator/solver_mhd_factory_impl.hpp"

#include "core/numerics/reconstructions/reconstruction_scheme.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <type_traits>

static_assert(std::ranges::equal(std::array{PHARE_MHD_KERNEL_SCHEMES},
                                 PHARE::core::reconstructionSchemesOfWidth<static_cast<std::size_t>(
                                     PHARE::pydata::resolve_simulator_options().mhd_ghosts)>()),
              "src/python3/CMakeLists.txt: PHARE_MHD_KERNEL_SCHEMES_<ghosts> must list "
              "reconstructionSchemesOfWidth<ghosts>(), each scheme once, in enum order");

static_assert(PHARE_MHD_KERNEL_UNITS
                  == PHARE::core::reconstructionSchemesOfWidth<static_cast<std::size_t>(
                             PHARE::pydata::resolve_simulator_options().mhd_ghosts)>()
                             .size()
                         * (static_cast<std::size_t>(PHARE::MHDOpts::RiemannSolverType::count) + 1),
              "src/python3/CMakeLists.txt: one Godunov unit per reconstruction scheme and Riemann "
              "solver of PHARE_MHD_KERNEL_RIEMANNS, plus one CT unit per reconstruction scheme");

static_assert(
    std::is_same_v<
        PHARE::solver::PHARE_Types<PHARE::pydata::resolve_simulator_options()>::MHD::Model_t,
        PHARE::solver::MHDModelOf<
            PHARE::core::PHARE_MHD_Types<PHARE::pydata::resolve_simulator_options()>>>,
    "cpp_mhd_godunov.cpp.in and cpp_mhd_ct.cpp.in must instantiate the kernels for the "
    "solver's MHD model type");

template std::unique_ptr<PHARE::solver::ISolver<PHARE::amr::SAMRAI_Types>>
PHARE::solver::make_mhd_solver<PHARE::pydata::resolve_simulator_options()>(
    PHARE::initializer::PHAREDict const&);
