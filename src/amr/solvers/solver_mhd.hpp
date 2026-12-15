#ifndef PHARE_SOLVER_MHD_HPP
#define PHARE_SOLVER_MHD_HPP


#include "initializer/data_provider.hpp"

#include "core/data/field/field_traits.hpp"
#include "core/data/vecfield/vecfield_component.hpp"
#include "core/def.hpp"
#include "core/errors.hpp"
#include "core/inner_boundary/inner_boundary_defs.hpp"
#include "core/logger.hpp"
#include "core/models/quantities/mhd_quantities.hpp"
#include "core/numerics/constrained_transport/hall_cutoff.hpp"
#include "core/numerics/godunov_fluxes/godunov_utils.hpp"
#include "core/numerics/ohm/ohm.hpp"
#include "core/numerics/primite_conservative_converter/positivity_floors.hpp"
#include "core/numerics/primite_conservative_converter/to_primitive_converter.hpp"
#include "core/numerics/riemann_solvers/mhd_speeds.hpp"
#include "core/utilities/index/index.hpp"
#include "core/utilities/point/point.hpp"
#include "core/utilities/scratch.hpp"

#include "mpi/mpi_utils.hpp"

#include "amr/messengers/messenger.hpp"
#include "amr/messengers/messenger_info.hpp"
#include "amr/messengers/mhd_messenger_info.hpp"
#include "amr/physical_models/physical_model.hpp"
#include "amr/resources_manager/amr_utils.hpp"
#include "amr/scope_timing.hpp"
#include "amr/solvers/solver.hpp"
#include "amr/solvers/time_integrator/euler_using_computed_flux.hpp"

#include <dict.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>

namespace PHARE::solver
{
template<typename MHDModel, typename AMR_Types, typename TimeIntegratorStrategy>
class SolverMHD : public ISolver<AMR_Types>
{
private:
    static constexpr auto dimension = MHDModel::dimension;

    using patch_t     = AMR_Types::patch_t;
    using level_t     = AMR_Types::level_t;
    using hierarchy_t = AMR_Types::hierarchy_t;

    using FieldT      = MHDModel::field_type;
    using VecFieldT   = MHDModel::vecfield_type;
    using MHDStateT   = MHDModel::state_type;
    using GridLayout  = MHDModel::gridlayout_type;
    using Scalar      = GridLayout::Scalar;
    using MHDQuantity = core::MHDQuantity;
    using Messenger   = TimeIntegratorStrategy::Messenger;

    using IPhysicalModel_t = IPhysicalModel<AMR_Types>;
    using IMessenger       = amr::IMessenger<IPhysicalModel_t>;

    core::AllFluxes<FieldT, VecFieldT> fluxes_;
    core::MHDSources<FieldT, VecFieldT> sources_{{"B1_source", MHDQuantity::Vector::B1},
                                                 {"Etot1_source", MHDQuantity::Scalar::Etot1}};

    TimeIntegratorStrategy evolve_;

    // Refluxing
    MHDStateT stateOld_{this->name() + "_stateOld"};

    core::AllFluxes<FieldT, VecFieldT> fluxSum_;
    VecFieldT fluxSumE_{this->name() + "_fluxSumE", MHDQuantity::Vector::E};
    EulerUsingComputedFlux<MHDModel> reflux_euler_;

    std::unordered_map<std::size_t, double> oldTime_;

    double const gamma_; // adiabatic index
    double const eta_;   // resistivity
    double const nu_;
    core::HyperMode const hyperMode_;
    bool const isHall_;

public:
    SolverMHD(PHARE::initializer::PHAREDict const& dict)
        : ISolver<AMR_Types>{"MHDSolver"}
        , fluxes_{{"rho_fx", MHDQuantity::Scalar::ScalarFlux_x},
                  {"rhoV_fx", MHDQuantity::Vector::VecFlux_x},
                  {"Etot_fx", MHDQuantity::Scalar::ScalarFlux_x},

                  {"rho_fy", MHDQuantity::Scalar::ScalarFlux_y},
                  {"rhoV_fy", MHDQuantity::Vector::VecFlux_y},
                  {"Etot_fy", MHDQuantity::Scalar::ScalarFlux_y},

                  {"rho_fz", MHDQuantity::Scalar::ScalarFlux_z},
                  {"rhoV_fz", MHDQuantity::Vector::VecFlux_z},
                  {"Etot_fz", MHDQuantity::Scalar::ScalarFlux_z}}
        , evolve_{dict}
        , fluxSum_{{"sumRho_fx", MHDQuantity::Scalar::ScalarFlux_x},
                   {"sumRhoV_fx", MHDQuantity::Vector::VecFlux_x},
                   {"sumEtot_fx", MHDQuantity::Scalar::ScalarFlux_x},

                   {"sumRho_fy", MHDQuantity::Scalar::ScalarFlux_y},
                   {"sumRhoV_fy", MHDQuantity::Vector::VecFlux_y},
                   {"sumEtot_fy", MHDQuantity::Scalar::ScalarFlux_y},

                   {"sumRho_fz", MHDQuantity::Scalar::ScalarFlux_z},
                   {"sumRhoV_fz", MHDQuantity::Vector::VecFlux_z},
                   {"sumEtot_fz", MHDQuantity::Scalar::ScalarFlux_z}}
        , gamma_{dict["to_primitive"]["heat_capacity_ratio"].template to<double>()}
        , eta_{dict["constrained_transport"]["resistivity"].template to<double>()}
        , nu_{dict["fv_method"]["hyper_resistivity"].template to<double>()}
        , hyperMode_{cppdict::get_value(dict, "fv_method/hyper_mode", core::HyperMode::constant)}
        , isHall_{cppdict::get_value(dict, "fv_method/hall", false)}
    {
    }

    virtual ~SolverMHD() = default;

    std::string modelName() const override { return MHDModel::model_name; }

    void fillMessengerInfo(std::unique_ptr<amr::IMessengerInfo> const& info) const override;

    void registerResources(IPhysicalModel<AMR_Types>& model) override;

    // TODO make this a resourcesUser
    void allocate(IPhysicalModel<AMR_Types>& model, patch_t& patch,
                  double const allocateTime) const override;

    void prepareStep(IPhysicalModel_t& model, level_t& level, double const currentTime) override;

    void accumulateFluxSum(IPhysicalModel_t& model, level_t& level, double const coef) override;

    void resetFluxSum(IPhysicalModel_t& model, level_t& level) override;

    void reflux(IPhysicalModel_t& model, level_t& level, IMessenger& messenger,
                double const time) override;

    void advanceLevel(hierarchy_t const& hierarchy, int const levelNumber, IPhysicalModel_t& model,
                      IMessenger& fromCoarserMessenger, double const currentTime,
                      double const newTime) override;

    double computeStableDt(IPhysicalModel_t& model, level_t& level,
                           CFLNumbers const& cflNumbers) override;

    void onRegrid() override {}


    NO_DISCARD auto getCompileTimeResourcesViewList()
    {
        return std::forward_as_tuple(fluxes_, sources_, fluxSum_, fluxSumE_, stateOld_);
    }

    NO_DISCARD auto getCompileTimeResourcesViewList() const
    {
        return std::forward_as_tuple(fluxes_, sources_, fluxSum_, fluxSumE_, stateOld_);
    }

private:
    void mhdNaNCheck_(MHDModel& state, level_t const& level, double time);

    // where the first non-finite wave speed of computeStableDt sits, and its cell's state
    void logNonFiniteWaveSpeed_(GridLayout const& layout, level_t const& level, auto const& state,
                                auto const& B0, core::MeshIndex<dimension> const& index) const
    {
        auto const r   = state.rho(index);
        auto const vx  = state.rhoV(core::Component::X)(index) / r;
        auto const vy  = state.rhoV(core::Component::Y)(index) / r;
        auto const vz  = state.rhoV(core::Component::Z)(index) / r;
        auto const b1x = GridLayout::template project<Scalar::Bx, Scalar::rho>(
            state.B1(core::Component::X), index);
        auto const b1y = GridLayout::template project<Scalar::By, Scalar::rho>(
            state.B1(core::Component::Y), index);
        auto const b1z = GridLayout::template project<Scalar::Bz, Scalar::rho>(
            state.B1(core::Component::Z), index);
        auto const bx = b1x
                        + GridLayout::template project<Scalar::Bx, Scalar::rho>(
                            B0(core::Component::X), index);
        auto const by = b1y
                        + GridLayout::template project<Scalar::By, Scalar::rho>(
                            B0(core::Component::Y), index);
        auto const bz = b1z
                        + GridLayout::template project<Scalar::Bz, Scalar::rho>(
                            B0(core::Component::Z), index);
        auto const P = core::eosEtot1ToP(gamma_, r, vx, vy, vz, b1x, b1y, b1z, state.Etot1(index));

        core::Point<std::uint32_t, dimension> local;
        for (std::size_t d = 0; d < dimension; ++d)
            local[d] = static_cast<std::uint32_t>(index[d]);
        auto const position = layout.fieldNodeCoordinates(state.rho, layout.localToAMR(local));
        std::stringstream ss;
        ss << "non-finite wave speed on level " << level.getLevelNumber() << ": cell at (";
        for (std::size_t d = 0; d < dimension; ++d)
            ss << (d ? ", " : "") << position[d];
        ss << "): rho = " << r << ", P = " << P
           << ", |B| = " << std::sqrt(bx * bx + by * by + bz * bz);
        PHARE_LOG_ERROR(ss.str());
    }

    static void reportFacePositivityCounts_(int const levelNumber)
    {
        if (!(core::reconpos::frac() > 0.))
            return;

        auto local             = core::reconpos::counts;
        core::reconpos::counts = {};
        std::array<std::size_t, 3> global{};
        if (amr::scope_timing::barriers())
        {
            PHARE_LOG_SCOPE(1, "positivityCounts.waitForSlowestRank");
            amr::scope_timing::barrier();
        }
        {
            PHARE_LOG_SCOPE(1, "positivityCounts.allreduce");
            MPI_Allreduce(local.data(), global.data(), 3, mpi::mpi_type_for<std::size_t>(), MPI_SUM,
                          MPI_COMM_WORLD);
        }

        static std::array<std::array<std::size_t, 3>, 8> totals{};
        static std::array<std::size_t, 8> calls{};
        static std::size_t const period = [] {
            auto const env = std::getenv("PHARE_RPOS_PERIOD");
            long const v   = env ? std::atol(env) : 0L;
            return static_cast<std::size_t>(v > 0 ? v : 500L);
        }();
        if (mpi::rank() != 0 or levelNumber < 0 or levelNumber >= 8)
            return;

        auto& t = totals[levelNumber];
        for (std::size_t n = 0; n < 3; ++n)
            t[n] += global[n];
        if (++calls[levelNumber] % period == 0)
        {
            std::fprintf(stderr, "PHARE_RPOS L%d calls=%zu states=%zu rho=%zu P=%zu\n", levelNumber,
                         calls[levelNumber], t[0], t[1], t[2]);
            t = {};
        }
    }
};

// -----------------------------------------------------------------------------

template<typename MHDModel, typename AMR_Types, typename TimeIntegratorStrategy>
void SolverMHD<MHDModel, AMR_Types, TimeIntegratorStrategy>::registerResources(
    IPhysicalModel_t& model)
{
    auto& mhdmodel = dynamic_cast<MHDModel&>(model);

    mhdmodel.resourcesManager->registerResources(fluxes_.rho_fx);
    mhdmodel.resourcesManager->registerResources(fluxes_.rhoV_fx);
    mhdmodel.resourcesManager->registerResources(fluxes_.Etot_fx);

    if constexpr (dimension >= 2)
    {
        mhdmodel.resourcesManager->registerResources(fluxes_.rho_fy);
        mhdmodel.resourcesManager->registerResources(fluxes_.rhoV_fy);
        mhdmodel.resourcesManager->registerResources(fluxes_.Etot_fy);

        if constexpr (dimension == 3)
        {
            mhdmodel.resourcesManager->registerResources(fluxes_.rho_fz);
            mhdmodel.resourcesManager->registerResources(fluxes_.rhoV_fz);
            mhdmodel.resourcesManager->registerResources(fluxes_.Etot_fz);
        }
    }

    mhdmodel.resourcesManager->registerResources(fluxSum_.rho_fx);
    mhdmodel.resourcesManager->registerResources(fluxSum_.rhoV_fx);
    mhdmodel.resourcesManager->registerResources(fluxSum_.Etot_fx);

    if constexpr (dimension >= 2)
    {
        mhdmodel.resourcesManager->registerResources(fluxSum_.rho_fy);
        mhdmodel.resourcesManager->registerResources(fluxSum_.rhoV_fy);
        mhdmodel.resourcesManager->registerResources(fluxSum_.Etot_fy);

        if constexpr (dimension == 3)
        {
            mhdmodel.resourcesManager->registerResources(fluxSum_.rho_fz);
            mhdmodel.resourcesManager->registerResources(fluxSum_.rhoV_fz);
            mhdmodel.resourcesManager->registerResources(fluxSum_.Etot_fz);
        }
    }
    mhdmodel.resourcesManager->registerResources(fluxSumE_);

    mhdmodel.resourcesManager->registerResources(sources_);

    mhdmodel.resourcesManager->registerResources(stateOld_);

    evolve_.registerResources(mhdmodel);
}

template<typename MHDModel, typename AMR_Types, typename TimeIntegratorStrategy>
void SolverMHD<MHDModel, AMR_Types, TimeIntegratorStrategy>::allocate(
    IPhysicalModel_t& model, patch_t& patch, double const allocateTime) const

{
    auto& mhdmodel = dynamic_cast<MHDModel&>(model);

    mhdmodel.resourcesManager->allocate(fluxes_.rho_fx, patch, allocateTime);
    mhdmodel.resourcesManager->allocate(fluxes_.rhoV_fx, patch, allocateTime);
    mhdmodel.resourcesManager->allocate(fluxes_.Etot_fx, patch, allocateTime);

    if constexpr (dimension >= 2)
    {
        mhdmodel.resourcesManager->allocate(fluxes_.rho_fy, patch, allocateTime);
        mhdmodel.resourcesManager->allocate(fluxes_.rhoV_fy, patch, allocateTime);
        mhdmodel.resourcesManager->allocate(fluxes_.Etot_fy, patch, allocateTime);

        if constexpr (dimension == 3)
        {
            mhdmodel.resourcesManager->allocate(fluxes_.rho_fz, patch, allocateTime);
            mhdmodel.resourcesManager->allocate(fluxes_.rhoV_fz, patch, allocateTime);
            mhdmodel.resourcesManager->allocate(fluxes_.Etot_fz, patch, allocateTime);
        }
    }

    mhdmodel.resourcesManager->allocate(fluxSum_.rho_fx, patch, allocateTime);
    mhdmodel.resourcesManager->allocate(fluxSum_.rhoV_fx, patch, allocateTime);
    mhdmodel.resourcesManager->allocate(fluxSum_.Etot_fx, patch, allocateTime);

    if constexpr (dimension >= 2)
    {
        mhdmodel.resourcesManager->allocate(fluxSum_.rho_fy, patch, allocateTime);
        mhdmodel.resourcesManager->allocate(fluxSum_.rhoV_fy, patch, allocateTime);
        mhdmodel.resourcesManager->allocate(fluxSum_.Etot_fy, patch, allocateTime);

        if constexpr (dimension == 3)
        {
            mhdmodel.resourcesManager->allocate(fluxSum_.rho_fz, patch, allocateTime);
            mhdmodel.resourcesManager->allocate(fluxSum_.rhoV_fz, patch, allocateTime);
            mhdmodel.resourcesManager->allocate(fluxSum_.Etot_fz, patch, allocateTime);
        }
    }
    mhdmodel.resourcesManager->allocate(fluxSumE_, patch, allocateTime);

    mhdmodel.resourcesManager->allocate(sources_, patch, allocateTime);

    mhdmodel.resourcesManager->allocate(stateOld_, patch, allocateTime);

    evolve_.allocate(mhdmodel, patch, allocateTime);
}

template<typename MHDModel, typename AMR_Types, typename TimeIntegratorStrategy>
void SolverMHD<MHDModel, AMR_Types, TimeIntegratorStrategy>::fillMessengerInfo(
    std::unique_ptr<amr::IMessengerInfo> const& info) const

{
    auto& mhdInfo = dynamic_cast<amr::MHDMessengerInfo&>(*info);

    evolve_.fillMessengerInfo(mhdInfo);

    auto&& [timeFluxes, timeElectric] = evolve_.exposeFluxes();

    mhdInfo.reflux          = core::AllFluxesNames{timeFluxes};
    mhdInfo.refluxElectric  = timeElectric.name();
    mhdInfo.fluxSum         = core::AllFluxesNames{fluxSum_};
    mhdInfo.fluxSumElectric = fluxSumE_.name();
}

template<typename MHDModel, typename AMR_Types, typename TimeIntegratorStrategy>
void SolverMHD<MHDModel, AMR_Types, TimeIntegratorStrategy>::prepareStep(IPhysicalModel_t& model,
                                                                         level_t& level,
                                                                         double const currentTime)
{
    PHARE_LOG_SCOPE(1, "SolverMHD::prepareStep");

    oldTime_[level.getLevelNumber()] = currentTime;

    auto& mhdModel = dynamic_cast<MHDModel&>(model);

    auto& rho   = mhdModel.state.rho;
    auto& rhoV  = mhdModel.state.rhoV;
    auto& B1    = mhdModel.state.B1;
    auto& Etot1 = mhdModel.state.Etot1;

    for (auto& patch : level)
    {
        auto dataOnPatch
            = mhdModel.resourcesManager->setOnPatch(*patch, rho, rhoV, B1, Etot1, stateOld_);

        mhdModel.resourcesManager->setTime(stateOld_.rho, *patch, currentTime);
        mhdModel.resourcesManager->setTime(stateOld_.rhoV, *patch, currentTime);
        mhdModel.resourcesManager->setTime(stateOld_.B1, *patch, currentTime);
        mhdModel.resourcesManager->setTime(stateOld_.Etot1, *patch, currentTime);

        stateOld_.rho.copyData(rho);
        stateOld_.rhoV.copyData(rhoV);
        stateOld_.B1.copyData(B1);
        stateOld_.Etot1.copyData(Etot1);
    }
}


template<typename MHDModel, typename AMR_Types, typename TimeIntegratorStrategy>
void SolverMHD<MHDModel, AMR_Types, TimeIntegratorStrategy>::accumulateFluxSum(
    IPhysicalModel_t& model, level_t& level, double const coef)
{
    PHARE_LOG_SCOPE(1, "SolverMHD::accumulateFluxSum");

    auto& mhdModel = dynamic_cast<MHDModel&>(model);
    auto& rm       = *mhdModel.resourcesManager;

    // MacOS clang still unhappy with structured bindings captures in lambdas
    auto&& tf          = evolve_.exposeFluxes();
    auto& timeFluxes   = std::get<0>(tf);
    auto& timeElectric = std::get<1>(tf);

    for (auto& _ : rm.enumerate(level, fluxSum_, fluxSumE_, timeFluxes, timeElectric))
    {
        core::operate<core::PlusEqualsProduct>(fluxSum_, timeFluxes, coef);
        core::operate<core::PlusEqualsProduct>(fluxSumE_, timeElectric, coef);
    }
}

template<typename MHDModel, typename AMR_Types, typename TimeIntegratorStrategy>
void SolverMHD<MHDModel, AMR_Types, TimeIntegratorStrategy>::resetFluxSum(IPhysicalModel_t& model,
                                                                          level_t& level)
{
    auto& mhdModel = dynamic_cast<MHDModel&>(model);
    auto& rm       = *mhdModel.resourcesManager;

    for (auto& _ : rm.enumerate(level, fluxSum_, fluxSumE_))
    {
        fluxSum_.zero();
        fluxSumE_.zero();
    }
}


template<typename MHDModel, typename AMR_Types, typename TimeIntegratorStrategy>
void SolverMHD<MHDModel, AMR_Types, TimeIntegratorStrategy>::reflux(IPhysicalModel_t& model,
                                                                    level_t& level,
                                                                    IMessenger& messenger,
                                                                    double const time)
{
    auto& bc                          = dynamic_cast<Messenger&>(messenger);
    auto& mhdModel                    = dynamic_cast<MHDModel&>(model);
    auto&& [timeFluxes, timeElectric] = evolve_.exposeFluxes();
    auto& timeSources                 = evolve_.exposeSources();

    reflux_euler_(mhdModel, stateOld_, mhdModel.state, timeElectric, timeFluxes, timeSources, bc,
                  level, time, time - oldTime_[level.getLevelNumber()]);
}

template<typename MHDModel, typename AMR_Types, typename TimeIntegratorStrategy>
void SolverMHD<MHDModel, AMR_Types, TimeIntegratorStrategy>::advanceLevel(
    hierarchy_t const& hierarchy, int const levelNumber, IPhysicalModel_t& model,
    IMessenger& fromCoarserMessenger, double const currentTime, double const newTime)
{
    PHARE_LOG_SCOPE(1, "SolverMHD::advanceLevel");

    auto& mhdModel    = dynamic_cast<MHDModel&>(model);
    auto& fromCoarser = dynamic_cast<Messenger&>(fromCoarserMessenger);
    auto level        = hierarchy.getPatchLevel(levelNumber);

    try
    {
        // the step's fluxes feed the flux sum of a level with a coarser one and the reflux of a
        // level with a finer one
        bool const keepFluxes = levelNumber != 0 || hierarchy.finerLevelExists(levelNumber);
        {
            PHARE_LOG_SCOPE(1, "timeIntegrator");
            evolve_(mhdModel, mhdModel.state, fluxes_, sources_, fromCoarser, *level, currentTime,
                    newTime, keepFluxes);
        }

        reportFacePositivityCounts_(levelNumber);

        PHARE_DEBUG_DO({ mhdNaNCheck_(mhdModel, *level, currentTime); })
    }
    catch (core::DictionaryException& ex)
    {
        PHARE_LOG_ERROR(ex());
    }

    if (amr::scope_timing::barriers())
    {
        PHARE_LOG_SCOPE(1, "anyErrors.waitForSlowestRank");
        amr::scope_timing::barrier();
    }
    bool const anyErrors = [] {
        PHARE_LOG_SCOPE(1, "anyErrors.allreduce");
        return mpi::any_errors();
    }();
    if (anyErrors)
        throw core::DictionaryException{}("ID", "SolverMHD::advanceLevel");
}

template<typename MHDModel, typename AMR_Types, typename TimeIntegratorStrategy>
double SolverMHD<MHDModel, AMR_Types, TimeIntegratorStrategy>::computeStableDt(
    IPhysicalModel_t& model, level_t& level, CFLNumbers const& cflNumbers)
{
    PHARE_LOG_SCOPE(1, "SolverMHD::computeStableDt");

    auto const [cflHyperbolic, cflWhistler, cflDiffusive, cflHyperResistive] = cflNumbers;

    auto const invCflHyperbolic = 1. / cflHyperbolic;
    auto const invCflWhistler   = 1. / cflWhistler;

    auto& mhdModel = dynamic_cast<MHDModel&>(model);
    auto& rho      = mhdModel.state.rho;
    auto& rhoV     = mhdModel.state.rhoV;
    auto& B1       = mhdModel.state.B1;
    auto& Etot1    = mhdModel.state.Etot1;
    auto& external = mhdModel.externalFieldManager.state();

    double maxInvDt          = 0;
    bool nonFiniteCellLogged = false;

    auto const floors  = mhdModel.positivityFloors;
    auto const floored = [](double const value, double const floor) PHARE_LAMBDA_ALWAYS_INLINE {
        return ((floor > 0.) & (value < floor)) ? floor : value;
    };

    auto const fullHall
        = [](auto const&) { return [](std::uint32_t) PHARE_LAMBDA_ALWAYS_INLINE { return 1.; }; };

    auto const patchConstants = [&](GridLayout const& layout) {
        auto const meshSize = layout.meshSize();
        double invdx2       = 0;
        for (std::size_t d = 0; d < dimension; ++d)
            invdx2 += 1.0 / (meshSize[d] * meshSize[d]);
        return std::tuple{meshSize, 4.0 * eta_ * invdx2 / cflDiffusive,
                          4.0 * invdx2 * 4.0 * invdx2 / cflHyperResistive,
                          *std::min_element(meshSize.begin(), meshSize.end())};
    };

    auto logNonFinite
        = [&](GridLayout const& layout, auto const& B0, core::MeshIndex<dimension> const& index) {
              if (nonFiniteCellLogged)
                  return;
              logNonFiniteWaveSpeed_(layout, level, mhdModel.state, B0, index);
              nonFiniteCellLogged = true;
          };

    auto scanPatch = [&](GridLayout const& layout, auto const& evolvedAt,
                         double const whistlerWeight, auto const& hallAt) {
        auto const [meshSize, invDtDiffusive, hyperSymbol, dxMin] = patchConstants(layout);
        auto const invCflWhistlerPatch                            = invCflWhistler * whistlerWeight;

        auto const& rhoVx = rhoV(core::Component::X);
        auto const& rhoVy = rhoV(core::Component::Y);
        auto const& rhoVz = rhoV(core::Component::Z);
        auto const& B1x   = B1(core::Component::X);
        auto const& B1y   = B1(core::Component::Y);
        auto const& B1z   = B1(core::Component::Z);

        external.visitB0([&](auto const& B0) {
            core::Scratch<double> lineInvDt{layout.domainBoxFor(rho).shape()[dimension - 1]};
            double* const invDtl = lineInvDt.data();
            layout.evalOnSpans(rho, [&](core::MeshIndex<dimension> const& first,
                                        std::uint32_t const n) {
                auto const at = [&](auto const& F) -> double const* { return &F(first); };
                auto const b1xc
                    = GridLayout::template projectLine<Scalar::Bx, Scalar::rho>(B1x, first);
                auto const b1yc
                    = GridLayout::template projectLine<Scalar::By, Scalar::rho>(B1y, first);
                auto const b1zc
                    = GridLayout::template projectLine<Scalar::Bz, Scalar::rho>(B1z, first);
                auto const b0xc = core::project_line<GridLayout, Scalar::Bx, Scalar::rho>(
                    B0(core::Component::X), first);
                auto const b0yc = core::project_line<GridLayout, Scalar::By, Scalar::rho>(
                    B0(core::Component::Y), first);
                auto const b0zc = core::project_line<GridLayout, Scalar::Bz, Scalar::rho>(
                    B0(core::Component::Z), first);
                double const *pr = at(rho), *pvx = at(rhoVx), *pvy = at(rhoVy), *pvz = at(rhoVz),
                             *pE = at(Etot1);
                auto const hall  = hallAt(first);

                PHARE_VECTORIZE_IVDEP
                for (std::uint32_t k = 0; k < n; ++k)
                {
                    auto const r  = floored(pr[k], floors.density);
                    auto const vx = pvx[k] / r;
                    auto const vy = pvy[k] / r;
                    auto const vz = pvz[k] / r;

                    auto const b1x = b1xc(k);
                    auto const b1y = b1yc(k);
                    auto const b1z = b1zc(k);

                    auto const bx = b1x + b0xc(k);
                    auto const by = b1y + b0yc(k);
                    auto const bz = b1z + b0zc(k);

                    auto const P
                        = floored(core::eosEtot1ToP(gamma_, r, vx, vy, vz, b1x, b1y, b1z, pE[k]),
                                  floors.pressure);
                    auto const BdotB = bx * bx + by * by + bz * bz;

                    std::array<double, 3> const v{vx, vy, vz};
                    std::array<double, 3> const b{bx, by, bz};

                    auto const hyperbolicRate = [&](std::size_t d) PHARE_LAMBDA_ALWAYS_INLINE {
                        auto const cfast
                            = core::compute_fast_magnetosonic_(gamma_, r, b[d], BdotB, P);
                        return (std::abs(v[d]) + cfast) / meshSize[d];
                    };
                    auto const whistlerRate = [&](std::size_t d) PHARE_LAMBDA_ALWAYS_INLINE {
                        auto const kd = 2.0 / meshSize[d];
                        return kd * (core::compute_whistler_(kd, r, BdotB) - std::sqrt(BdotB / r));
                    };
                    double invDtHyperbolic = 0;
                    double invDtWhistler   = 0;
                    [&]<std::size_t... d>(std::index_sequence<d...>) PHARE_LAMBDA_ALWAYS_INLINE {
                        ((invDtHyperbolic += hyperbolicRate(d)), ...);
                        ((invDtWhistler += isHall_ ? whistlerRate(d) : 0.0), ...);
                    }(std::make_index_sequence<dimension>{});

                    auto const kappa = hyperMode_ == core::HyperMode::spatial
                                           ? nu_ * dxMin * dxMin * (std::sqrt(BdotB) / r + 1.0)
                                           : nu_;
                    auto const invDt = invDtHyperbolic * invCflHyperbolic
                                       + invDtWhistler * hall(k) * invCflWhistlerPatch
                                       + invDtDiffusive + (nu_ > 0 ? kappa * hyperSymbol : 0.0);
                    invDtl[k]
                        = ((P >= 0) & (r > 0)) ? invDt : std::numeric_limits<double>::quiet_NaN();
                }
                auto const evolved = evolvedAt(first);
                for (std::uint32_t k = 0; k < n; ++k)
                {
                    if (!evolved(k))
                        continue;
                    if (!std::isfinite(invDtl[k]))
                    {
                        auto index = first;
                        index[dimension - 1] += k;
                        logNonFinite(layout, B0, index);
                        continue;
                    }
                    maxInvDt = std::max(maxInvDt, invDtl[k]);
                }
            });
        });
    };

    auto scanBand = [&](GridLayout const& layout, auto const& meshData, auto const& hallFactorAt) {
        auto const& cellStatus = meshData.cellStatusField();
        auto const& ghosts
            = meshData.getGhostDataFromCentering(layout.centering(rho.physicalQuantity()));
        if (ghosts.empty())
            return;
        auto const [meshSize, invDtDiffusive, hyperSymbol, dxMin] = patchConstants(layout);
        constexpr std::array Bq{Scalar::Bx, Scalar::By, Scalar::Bz};
        constexpr std::array components{core::Component::X, core::Component::Y, core::Component::Z};
        double const ghostStatus = core::toDouble(core::ElemStatus::Ghost);

        auto const inDomain = [&](core::MeshIndex<dimension> const& index) {
            for (std::size_t d = 0; d < dimension; ++d)
            {
                auto const dir = static_cast<core::Direction>(d);
                if (index[d] < layout.physicalStartIndex(rho, dir)
                    or index[d] > layout.physicalEndIndex(rho, dir))
                    return false;
            }
            return true;
        };

        external.visitB0([&](auto const& B0) {
            auto const state = [&](core::MeshIndex<dimension> const& index) {
                auto const r = floored(rho(index), floors.density);
                std::array<double, 3> const v{rhoV(components[0])(index) / r,
                                              rhoV(components[1])(index) / r,
                                              rhoV(components[2])(index) / r};
                std::array<double, 3> const b1{
                    GridLayout::template project<Bq[0], Scalar::rho>(B1(components[0]), index),
                    GridLayout::template project<Bq[1], Scalar::rho>(B1(components[1]), index),
                    GridLayout::template project<Bq[2], Scalar::rho>(B1(components[2]), index)};
                auto const P = floored(core::eosEtot1ToP(gamma_, r, v[0], v[1], v[2], b1[0], b1[1],
                                                         b1[2], Etot1(index)),
                                       floors.pressure);
                return std::tuple{r, v, b1, P};
            };
            auto const b0Centred = [&](core::MeshIndex<dimension> const& index) {
                return std::array<double, 3>{
                    GridLayout::template project<Bq[0], Scalar::rho>(B0(components[0]), index),
                    GridLayout::template project<Bq[1], Scalar::rho>(B0(components[1]), index),
                    GridLayout::template project<Bq[2], Scalar::rho>(B0(components[2]), index)};
            };
            auto const b0AtFace = [&]<std::size_t d>(core::MeshIndex<dimension> const& face) {
                return std::array<double, 3>{
                    GridLayout::template project<Bq[0], Bq[d]>(B0(components[0]), face),
                    GridLayout::template project<Bq[1], Bq[d]>(B0(components[1]), face),
                    GridLayout::template project<Bq[2], Bq[d]>(B0(components[2]), face)};
            };
            auto const speeds = [&](std::size_t const d, double const r,
                                    std::array<double, 3> const& v, std::array<double, 3> const& b,
                                    double const P) {
                auto const BdotB = b[0] * b[0] + b[1] * b[1] + b[2] * b[2];
                auto const cfast = core::compute_fast_magnetosonic_(gamma_, r, b[d], BdotB, P);
                auto const kd    = 2.0 / meshSize[d];
                auto const ok    = (P >= 0) & (r > 0);
                auto const nan   = std::numeric_limits<double>::quiet_NaN();
                return std::array{
                    ok ? (std::abs(v[d]) + cfast) / meshSize[d] : nan,
                    ok and isHall_
                        ? kd * (core::compute_whistler_(kd, r, BdotB) - std::sqrt(BdotB / r))
                        : (ok ? 0.0 : nan)};
            };

            auto const rateAt = [&](core::MeshIndex<dimension> const& cell) {
                auto const [r, v, b1, P] = state(cell);
                auto const b0            = b0Centred(cell);
                std::array<double, 3> const b{b1[0] + b0[0], b1[1] + b0[1], b1[2] + b0[2]};
                double invDtHyperbolic = 0;
                double invDtWhistler   = 0;
                [&]<std::size_t... d>(std::index_sequence<d...>) {
                    (
                        [&] {
                            auto [hyperbolic, whistlerRate] = speeds(d, r, v, b, P);
                            for (auto const side : {0, 1})
                            {
                                auto neighbour = cell;
                                if (side)
                                    ++neighbour[d];
                                else
                                    --neighbour[d];
                                if (cellStatus(neighbour) != ghostStatus)
                                    continue;
                                auto const face              = side ? neighbour : cell;
                                auto const [rg, vg, b1g, Pg] = state(neighbour);
                                auto const b0f = b0AtFace.template operator()<d>(face);
                                std::array<double, 3> const bg{b1g[0] + b0f[0], b1g[1] + b0f[1],
                                                               b1g[2] + b0f[2]};
                                auto const ghost = speeds(d, rg, vg, bg, Pg);
                                if (!std::isfinite(ghost[0]) or !std::isfinite(ghost[1]))
                                {
                                    logNonFinite(layout, B0, neighbour);
                                    hyperbolic = std::numeric_limits<double>::quiet_NaN();
                                    continue;
                                }
                                std::array<double, 3> const be{b1[0] + b0f[0], b1[1] + b0f[1],
                                                               b1[2] + b0f[2]};
                                auto const evolved = speeds(d, r, v, be, P);
                                hyperbolic         = std::max({hyperbolic, ghost[0], evolved[0]});
                                whistlerRate       = std::max({whistlerRate, ghost[1], evolved[1]});
                            }
                            invDtHyperbolic += hyperbolic;
                            invDtWhistler += whistlerRate;
                        }(),
                        ...);
                }(std::make_index_sequence<dimension>{});
                auto const BdotB = b[0] * b[0] + b[1] * b[1] + b[2] * b[2];
                auto const kappa = hyperMode_ == core::HyperMode::spatial
                                       ? nu_ * dxMin * dxMin * (std::sqrt(BdotB) / r + 1.0)
                                       : nu_;
                return invDtHyperbolic * invCflHyperbolic
                       + invDtWhistler * hallFactorAt(layout, cell) * invCflWhistler
                       + invDtDiffusive + (nu_ > 0 ? kappa * hyperSymbol : 0.0);
            };

            for (auto const& ghost : ghosts)
            {
                core::MeshIndex<dimension> const g = ghost.index.template as<std::size_t>();
                for (std::size_t d = 0; d < dimension; ++d)
                    for (auto const side : {0, 1})
                    {
                        auto cell = g;
                        if (side)
                            ++cell[d];
                        else
                        {
                            if (cell[d] == 0)
                                continue;
                            --cell[d];
                        }
                        if (!inDomain(cell) or !core::isEvolved(cellStatus(cell)))
                            continue;
                        auto const invDt = rateAt(cell);
                        if (!std::isfinite(invDt))
                        {
                            logNonFinite(layout, B0, cell);
                            continue;
                        }
                        maxInvDt = std::max(maxInvDt, invDt);
                    }
            }
        });
    };

    auto& rm = *mhdModel.resourcesManager;
    if (mhdModel.hasInnerBoundary())
    {
        auto& ibm          = *mhdModel.innerBoundaryManager;
        auto const& cutoff = ibm.hallCutoff();
        for (auto& patch : rm.enumerate(level, rho, rhoV, B1, Etot1, external, ibm))
        {
            auto const layout      = amr::layoutFromPatch<GridLayout>(*patch);
            auto const& cellStatus = ibm.getMeshData().cellStatusField();
            auto const evolvedAt   = [&](auto const& first) {
                double const* status = &cellStatus(first);
                return [status](std::uint32_t const k) { return core::isEvolved(status[k]); };
            };
            double diagonal2 = 0.;
            for (auto const dx : layout.meshSize())
                diagonal2 += dx * dx;
            auto const outward      = 0.5 * std::sqrt(diagonal2);
            auto const hallFactorAt = [&](GridLayout const& l, auto const& cell) {
                if (!cutoff.enabled)
                    return 1.;
                core::Point<std::uint32_t, dimension> local;
                for (std::size_t d = 0; d < dimension; ++d)
                    local[d] = static_cast<std::uint32_t>(cell[d]);
                auto const position = l.fieldNodeCoordinates(rho, l.localToAMR(local));
                double distance2    = 0.;
                for (std::size_t d = 0; d < dimension; ++d)
                    distance2
                        += (position[d] - cutoff.center[d]) * (position[d] - cutoff.center[d]);
                return cutoff.factor(std::sqrt(distance2) + outward);
            };
            scanBand(layout, ibm.getMeshData(), hallFactorAt);
            if (!isHall_)
            {
                scanPatch(layout, evolvedAt, 1., fullHall);
                continue;
            }
            auto const coverage = cutoff.coverage(layout, rho, outward);
            if (coverage == core::HallCoverage::partial)
                scanPatch(layout, evolvedAt, 1., [&](auto const& first) {
                    return cutoff.line(layout, rho, first, outward);
                });
            else
                scanPatch(layout, evolvedAt, coverage == core::HallCoverage::none ? 0. : 1.,
                          fullHall);
        }
    }
    else
    {
        for (auto& patch : rm.enumerate(level, rho, rhoV, B1, Etot1, external))
            scanPatch(amr::layoutFromPatch<GridLayout>(*patch), core::UpdateAllCells{}, 1.,
                      fullHall);
    }

    if (nonFiniteCellLogged)
        return -1.0;

    return maxInvDt > 0 ? 1.0 / maxInvDt : std::numeric_limits<double>::max();
}

template<typename MHDModel, typename AMR_Types, typename TimeIntegratorStrategy>
void SolverMHD<MHDModel, AMR_Types, TimeIntegratorStrategy>::mhdNaNCheck_(MHDModel& model,
                                                                          level_t const& level,
                                                                          double time)
{
    auto& rm  = model.resourcesManager;
    auto& rho = model.state.rho;

    auto check_nans = [&](auto const& field, auto const& origin,
                          core::MeshIndex<MHDModel::dimension> const& index) {
        if (std::isnan(field(index)))
        {
            std::stringstream ss;
            ss << "NaN detected in MHD field at index " << index << " on patch of origin " << origin
               << " on level " << level.getLevelNumber() << " at time " << time;
            core::DictionaryException ex{"cause", ss.str()};
            throw ex;
        }
    };

    for (auto const& patch : rm->enumerate(level, rho))
    {
        auto layout = amr::layoutFromPatch<GridLayout>(*patch);
        layout.evalOnGhostBox(
            rho, [&](auto const&... args) { check_nans(rho, layout.origin(), {args...}); });
    }
}

} // namespace PHARE::solver

#endif
