#ifndef PHARE_AMR_SOLVERS_TIME_INTEGRATOR_MHD_CT_KERNEL_IMPL_HPP
#define PHARE_AMR_SOLVERS_TIME_INTEGRATOR_MHD_CT_KERNEL_IMPL_HPP

#include "amr/solvers/time_integrator/mhd_kernels.hpp"
#include "amr/resources_manager/amr_utils.hpp"

#include "core/models/options/mhd_options_def.hpp"
#include "core/numerics/constrained_transport/upwind_constrained_transport.hpp"
#include "core/numerics/reconstructions/reconstruction_of.hpp"

namespace PHARE::solver
{
template<typename GridLayout, typename Model, template<typename> typename Reconstruction>
class ConstrainedTransportTransformer
{
    using level_t   = Model::amr_types::level_t;
    using core_type = core::UpwindConstrainedTransport<GridLayout, Reconstruction>;

public:
    using info_type = core_type::Info_t;

    explicit ConstrainedTransportTransformer(auto& model, level_t& level, info_type const& info)
        : model{model}
        , level{level}
        , info{info}
    {
    }

    void operator()(auto& ct_state, auto& non_ideal_electric_state, auto& mhd_state)
    {
        auto& rm = *model.resourcesManager;
        for (auto& patch : rm.enumerate(level, ct_state, non_ideal_electric_state, mhd_state))
        {
            auto const layout = amr::layoutFromPatch<GridLayout>(*patch);
            core_type constrained_transport_{info, layout};
            constrained_transport_(ct_state, non_ideal_electric_state, mhd_state);
        }
    }


    Model& model;
    level_t& level;
    info_type const info;
};


template<typename MHDModel, MHDOpts::ReconstructionScheme scheme>
void UpwindCTKernel<MHDModel, scheme>::run(MHDModel& model,
                                           MHDKernelTypes<MHDModel>::level_t& level,
                                           core::UpwindConstrainedTransportInfo const& info,
                                           MHDKernelTypes<MHDModel>::CTState& ct,
                                           MHDKernelTypes<MHDModel>::NonIdeal& nonIdeal,
                                           MHDKernelTypes<MHDModel>::State& state)
{
    using ConstrainedTransport_t
        = ConstrainedTransportTransformer<typename MHDModel::gridlayout_type, MHDModel,
                                          core::ReconstructionOf<scheme>::template type>;

    ConstrainedTransport_t{model, level, info}(ct, nonIdeal, state);
}

} // namespace PHARE::solver

#endif
