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
template<typename Model, typename FVMethod>
class FVMethodTransformer
{
    using GridLayout = Model::gridlayout_type;
    using level_t    = Model::amr_types::level_t;
    using core_type  = FVMethod;

public:
    using info_type = core_type::Info_t;

    explicit FVMethodTransformer(auto& model, level_t& level, info_type const& info)
        : model{model}
        , level{level}
        , info{info}
    {
    }


    void operator()(auto& ct_state, auto& non_ideal_electric_state, auto& state, auto& fluxes)
    {
        auto& rm = *model.resourcesManager;
        for (auto& patch : rm.enumerate(level, ct_state, non_ideal_electric_state, state, fluxes))
        {
            auto const layout = amr::layoutFromPatch<GridLayout>(*patch);
            core_type finite_volume_method{info, layout};
            finite_volume_method(ct_state, non_ideal_electric_state, state, fluxes);
        }
    }

    Model& model;
    level_t& level;
    info_type const& info;
};


template<typename MHDModel, MHDOpts::ReconstructionScheme scheme,
         MHDOpts::RiemannSolverType riemann>
void GodunovKernel<MHDModel, scheme, riemann>::run(
    MHDModel& model, MHDKernelTypes<MHDModel>::level_t& level, core::GodunovInfo const& info,
    MHDKernelTypes<MHDModel>::CTState& ct, MHDKernelTypes<MHDModel>::NonIdeal& nonIdeal,
    MHDKernelTypes<MHDModel>::State& state, MHDKernelTypes<MHDModel>::Fluxes& fluxes)
{
    using Godunov_t
        = core::Godunov<typename MHDModel::gridlayout_type,
                        core::ReconstructionOf<scheme>::template type,
                        typename core::RiemannSolverOf<riemann>::type, core::MHDEquations>;

    FVMethodTransformer<MHDModel, Godunov_t>{model, level, info}(ct, nonIdeal, state, fluxes);
}

} // namespace PHARE::solver

#endif
