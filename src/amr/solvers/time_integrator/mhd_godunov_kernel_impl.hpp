#ifndef PHARE_AMR_SOLVERS_TIME_INTEGRATOR_MHD_GODUNOV_KERNEL_IMPL_HPP
#define PHARE_AMR_SOLVERS_TIME_INTEGRATOR_MHD_GODUNOV_KERNEL_IMPL_HPP

#include "amr/solvers/time_integrator/mhd_kernels.hpp"
#include "amr/resources_manager/amr_utils.hpp"

#include "core/models/options/mhd_options_def.hpp"
#include "core/numerics/MHD_equations/MHD_equations.hpp"
#include "core/numerics/godunov_fluxes/godunov_fluxes.hpp"
#include "core/numerics/reconstructions/reconstruction_of.hpp"
#include "core/numerics/riemann_solvers/riemann_solver_of.hpp"

namespace PHARE::solver
{
template<typename MHDModel, MHDOpts::ReconstructionScheme scheme,
         MHDOpts::RiemannSolverType riemann>
void GodunovKernel<MHDModel, scheme, riemann>::run(
    MHDModel& model, MHDKernelTypes<MHDModel>::level_t& level, core::GodunovInfo const& info,
    MHDKernelTypes<MHDModel>::CTState& ct, MHDKernelTypes<MHDModel>::NonIdeal& nonIdeal,
    MHDKernelTypes<MHDModel>::State& state, MHDKernelTypes<MHDModel>::Fluxes& fluxes)
{
    using GridLayout = MHDModel::gridlayout_type;
    using Godunov_t
        = core::Godunov<GridLayout, core::ReconstructionOf<scheme>::template type,
                        typename core::RiemannSolverOf<riemann>::type, core::MHDEquations>;

    auto& rm = *model.resourcesManager;
    for (auto& patch : rm.enumerate(level, ct, nonIdeal, state, fluxes))
    {
        auto const layout = amr::layoutFromPatch<GridLayout>(*patch);
        Godunov_t{info, layout}(ct, nonIdeal, state, fluxes);
    }
}

} // namespace PHARE::solver

#endif
