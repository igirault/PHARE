#ifndef PHARE_AMR_SOLVERS_MHD_RESOLVER_HPP
#define PHARE_AMR_SOLVERS_MHD_RESOLVER_HPP

#include "amr/solvers/time_integrator/time_integrator.hpp"

#include "core/numerics/reconstructions/reconstruction_scheme.hpp"

#include <cstddef>


namespace PHARE::solver
{

template<typename GridLayout>
struct MHDSchemeSelection
{
    static constexpr std::size_t ghosts = GridLayout::options.field_ghost_width;

    using Scheme_t = core::ReconstructionSchemeFor<ghosts>;
};


template<auto opts, typename MHDModel>
struct MHDResolver
{
    using GridLayout = MHDModel::gridlayout_type;

    using FVMethodStrategies = MHDSchemeSelection<GridLayout>;

    using MHDTimeStepper_t = solver::TimeIntegrator<FVMethodStrategies, MHDModel>;
};

} // namespace PHARE::solver

#endif // PHARE_AMR_SOLVERS_MHD_RESOLVER_HPP
