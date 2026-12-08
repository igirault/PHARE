#ifndef PHARE_AMR_SOLVERS_TIME_INTEGRATOR_MHD_CT_KERNEL_IMPL_HPP
#define PHARE_AMR_SOLVERS_TIME_INTEGRATOR_MHD_CT_KERNEL_IMPL_HPP

#include "amr/solvers/time_integrator/mhd_kernels.hpp"
#include "amr/resources_manager/amr_utils.hpp"

#include "core/models/options/mhd_options_def.hpp"
#include "core/numerics/constrained_transport/upwind_constrained_transport.hpp"
#include "core/numerics/reconstructions/reconstruction_of.hpp"

namespace PHARE::solver
{
template<typename MHDModel, MHDOpts::ReconstructionScheme scheme>
void UpwindCTKernel<MHDModel, scheme>::run(MHDModel& model,
                                           MHDKernelTypes<MHDModel>::level_t& level,
                                           core::UpwindConstrainedTransportInfo const& info,
                                           MHDKernelTypes<MHDModel>::CTState& ct,
                                           MHDKernelTypes<MHDModel>::NonIdeal& nonIdeal,
                                           MHDKernelTypes<MHDModel>::State& state)
{
    using GridLayout = MHDModel::gridlayout_type;
    using ConstrainedTransport_t
        = core::UpwindConstrainedTransport<GridLayout,
                                           core::ReconstructionOf<scheme>::template type>;

    auto& rm = *model.resourcesManager;
    for (auto& patch : rm.enumerate(level, ct, nonIdeal, state))
    {
        auto const layout = amr::layoutFromPatch<GridLayout>(*patch);
        ConstrainedTransport_t{info, layout}(ct, nonIdeal, state);
    }
}

} // namespace PHARE::solver

#endif
