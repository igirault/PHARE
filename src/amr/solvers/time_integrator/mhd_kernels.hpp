#ifndef PHARE_AMR_SOLVERS_TIME_INTEGRATOR_MHD_KERNELS_HPP
#define PHARE_AMR_SOLVERS_TIME_INTEGRATOR_MHD_KERNELS_HPP

#include "core/models/options/mhd_options_def.hpp"
#include "core/numerics/godunov_fluxes/godunov_utils.hpp"
#include "core/numerics/constrained_transport/non_ideal_electric_field.hpp"
#include "core/numerics/constrained_transport/upwind_constrained_transport_utils.hpp"

namespace PHARE::solver
{
template<typename MHDModel>
struct MHDKernelTypes
{
    using level_t = MHDModel::amr_types::level_t;
    using State   = MHDModel::state_type;
    using Fluxes = core::AllFluxes<typename MHDModel::field_type, typename MHDModel::vecfield_type>;
    using CTState  = core::UpwindConstrainedTransportState<typename MHDModel::vecfield_type>;
    using NonIdeal = core::NonIdealElectricFieldState<typename MHDModel::vecfield_type>;
};


template<typename MHDModel, MHDOpts::ReconstructionScheme scheme,
         MHDOpts::RiemannSolverType riemann>
struct GodunovKernel
{
    static void run(MHDModel& model, MHDKernelTypes<MHDModel>::level_t& level,
                    core::GodunovInfo const& info, MHDKernelTypes<MHDModel>::CTState& ct,
                    MHDKernelTypes<MHDModel>::NonIdeal& nonIdeal,
                    MHDKernelTypes<MHDModel>::State& state,
                    MHDKernelTypes<MHDModel>::Fluxes& fluxes);
};


template<typename MHDModel, MHDOpts::ReconstructionScheme scheme>
struct UpwindCTKernel
{
    static void run(MHDModel& model, MHDKernelTypes<MHDModel>::level_t& level,
                    core::UpwindConstrainedTransportInfo const& info,
                    MHDKernelTypes<MHDModel>::CTState& ct,
                    MHDKernelTypes<MHDModel>::NonIdeal& nonIdeal,
                    MHDKernelTypes<MHDModel>::State& state);
};

} // namespace PHARE::solver

#endif
