#ifndef INTEGRATOR_HPP
#define INTEGRATOR_HPP

#include "core/logger.hpp"

#include "phare_mpi.hpp" // IWYU pragma: keep
#include "mpi/mpi_utils.hpp"


#include <SAMRAI/mesh/BalanceUtilities.h>
#include <SAMRAI/algs/TimeRefinementIntegrator.h>
#include <SAMRAI/geom/CartesianGridGeometry.h>
#include <SAMRAI/hier/Box.h>
#include <SAMRAI/hier/BoxContainer.h>
#include <SAMRAI/hier/IntVector.h>
#include <SAMRAI/hier/PatchHierarchy.h>
#include <SAMRAI/mesh/TileClustering.h>
#include <SAMRAI/mesh/BergerRigoutsos.h>
#include <SAMRAI/mesh/GriddingAlgorithm.h>
#include <SAMRAI/mesh/StandardTagAndInitialize.h>
#include <SAMRAI/mesh/CascadePartitioner.h>
#include <SAMRAI/tbox/Database.h>
#include <SAMRAI/tbox/DatabaseBox.h>
#include <SAMRAI/tbox/InputManager.h>
#include <SAMRAI/tbox/MemoryDatabase.h>
#include <SAMRAI/tbox/RestartManager.h>

#include <limits>
#include <sstream>
#include <stdexcept>
#include <tuple>


#include "initializer/data_provider.hpp"
#include "core/utilities/timestamps.hpp"

#include "amr/load_balancing/load_balancer_details.hpp"
#include "amr/load_balancing/coarsest_rebalance_check.hpp"
#include "amr/amr_constants.hpp"
#include "amr/restart/restore_load_balancer.hpp"
#include "amr/restart/restart_restorer_interface.hpp"


namespace PHARE::amr
{

template<std::size_t _dimension>
class Integrator
{
    bool static _is_tagging_refinement(initializer::PHAREDict const& dict)
    {
        return cppdict::get_value(dict, "simulation/AMR/refinement/tagging/method",
                                  std::string{"none"})
               == std::string{"auto"};
    }

    // L0 is MHD if there are any MHD levels, only a hybrid L0 is ever rebalanced explicitly
    bool static _is_hybrid_coarsest(initializer::PHAREDict const& dict)
    {
        return cppdict::get_value(dict, "simulation/AMR/max_mhd_level", 0) == 0;
    }


public:
    static constexpr std::size_t dimension = _dimension;

    double currentTime() const { return timeRefIntegrator_->getIntegratorTime(); }

    // one step of dt: SAMRAI adds dt to its time
    void advance(double const dt)
    {
        bool rebalance_coarsest_now = _should_rebalance_now();
        timeRefIntegrator_->advanceHierarchy(dt, rebalance_coarsest_now);
        ++time_step_idx;
    }

    // one step that ends exactly at newTime (the final time)
    void advanceTo(double const newTime)
    {
        auto const t = currentTime();

        // the dt such that SAMRAI's t + dt lands on newTime exactly
        advance(core::dt_between(t, newTime));

        if (!core::reaches_target(currentTime(), newTime))
            throw std::runtime_error(
                "Integrator::advanceTo: SAMRAI time " + core::to_string_exact(currentTime())
                + " did not land on the new time " + core::to_string_exact(newTime)
                + " from t = " + core::to_string_exact(t));
    }

    void initialize()
    {
        timeRefIntegrator_->initializeHierarchy();
        if (restoreLoadBalancer_)
            restoreLoadBalancer_->restored();
        if (is_restoring and is_tagging_refinement)
            std::ignore
                = standardTag_->refineUserBoxInputOnly(1, timeRefIntegrator_->getIntegratorTime());
        if (is_restoring and !is_tagging_refinement
            and timeRefIntegrator_->getPatchHierarchy()->getMaxNumberOfLevels() > 1)
            recordRefineBoxesInUse_();
    }

    std::size_t stepIndex() const { return time_step_idx; }

    auto griddingAlgorithm() const { return timeRefIntegrator_->getGriddingAlgorithm(); }

    Integrator(PHARE::initializer::PHAREDict const& dict,
               std::shared_ptr<SAMRAI::hier::PatchHierarchy> hierarchy,
               std::shared_ptr<SAMRAI::algs::TimeRefinementLevelStrategy> timeRefLevelStrategy,
               std::shared_ptr<SAMRAI::mesh::StandardTagAndInitStrategy> tagAndInitStrategy,
               std::shared_ptr<SAMRAI::mesh::CascadePartitioner> loadBalancer, //
               double endTime, amr::LoadBalancerDetails const& lb_info, int loadBalancerPatchId,
               IRestartRestorer const* restorer = nullptr);

private:
    amr::LoadBalancerDetails const lb_info_;
    bool const is_tagging_refinement = false;
    bool const is_hybrid_coarsest    = false;
    bool const is_restoring          = false;
    int loadBalancerPatchId_         = -1;
    std::size_t time_step_idx        = 0;
    CoarsestRebalanceCheck auto_rebalance_check_;


    std::shared_ptr<SAMRAI::algs::TimeRefinementIntegrator> timeRefIntegrator_;
    std::shared_ptr<SAMRAI::mesh::StandardTagAndInitialize> standardTag_;
    std::shared_ptr<RestoreLoadBalancer> restoreLoadBalancer_;

    void recordRefineBoxesInUse_()
    {
        auto const step = timeRefIntegrator_->getIntegratorStep();
        auto const time = timeRefIntegrator_->getIntegratorTime();
        for (auto const cycle : {step + 1, step})
        {
            SAMRAI::hier::BoxContainer boxes;
            std::ignore = standardTag_->getUserSuppliedRefineBoxes(boxes, 0, cycle, time);
        }
    }


    // essentially CascadePartitioner::computeNonUniformWorkload which is private
    auto computeNonUniformWorkLoadForLevel0() const
    {
        auto const& L0 = *timeRefIntegrator_->getPatchHierarchy()->getPatchLevel(0);
        double load    = 0.0;
        for (SAMRAI::hier::PatchLevel::iterator ip(L0.begin()); ip != L0.end(); ++ip)
        {
            std::shared_ptr<SAMRAI::hier::Patch> const& patch = *ip;
            load += SAMRAI::mesh::BalanceUtilities::computeNonUniformWorkload(
                patch, loadBalancerPatchId_, patch->getBox());
        }
        return load;
    }

    bool _should_rebalance_now();

    bool cadence_rebalance_check()
    {
        return (time_step_idx == 0 and lb_info_.on_init)
               or (lb_info_.every > 0 and time_step_idx > 0
                   and time_step_idx % lb_info_.every == 0);
    }

    bool tolerance_rebalance_check()
    {
        return auto_rebalance_check_([&] {
            PHARE_LOG_SCOPE(1, "Integrator::_should_rebalance_now::automatic");
            return mpi::collect(computeNonUniformWorkLoadForLevel0());
        });
    }

    std::function<bool()> _rebalance_check;
};




//-----------------------------------------------------------------------------
//                           Definitions
//-----------------------------------------------------------------------------


template<std::size_t dimension>
std::shared_ptr<SAMRAI::tbox::MemoryDatabase>
getUserRefinementBoxesDatabase(PHARE::initializer::PHAREDict const& amr);

template<std::size_t dimension>
std::shared_ptr<SAMRAI::tbox::MemoryDatabase>
getRestoreRefinementDatabase(PHARE::initializer::PHAREDict const& dict,
                             IRestartRestorer const* restorer);

inline bool isRestoring(PHARE::initializer::PHAREDict const& dict)
{
    return dict["simulation"].contains("restarts")
           and dict["simulation"]["restarts"].contains("restore");
}




template<std::size_t _dimension>
Integrator<_dimension>::Integrator(
    PHARE::initializer::PHAREDict const& dict,
    std::shared_ptr<SAMRAI::hier::PatchHierarchy> hierarchy,
    std::shared_ptr<SAMRAI::algs::TimeRefinementLevelStrategy> timeRefLevelStrategy,
    std::shared_ptr<SAMRAI::mesh::StandardTagAndInitStrategy> tagAndInitStrategy,
    std::shared_ptr<SAMRAI::mesh::CascadePartitioner> loadBalancer, double endTime,
    amr::LoadBalancerDetails const& lb_info, int loadBalancerPatchId,
    IRestartRestorer const* restorer)
    : lb_info_{lb_info}
    , is_tagging_refinement{_is_tagging_refinement(dict)}
    , is_hybrid_coarsest{_is_hybrid_coarsest(dict)}
    , is_restoring{isRestoring(dict)}
    , loadBalancerPatchId_{loadBalancerPatchId}
    , auto_rebalance_check_{lb_info_}
    , _rebalance_check{lb_info_.automatic ? std::bind(&Integrator::tolerance_rebalance_check, this)
                                          : std::bind(&Integrator::cadence_rebalance_check, this)}
{
    loadBalancer->setSAMRAI_MPI(
        SAMRAI::tbox::SAMRAI_MPI::getSAMRAIWorld()); // TODO Is it really needed ?

    bool const restoring = is_restoring;
    auto refineDB        = restoring
                               ? getRestoreRefinementDatabase<dimension>(dict, restorer)
                               : getUserRefinementBoxesDatabase<dimension>(dict["simulation"]["AMR"]);
    standardTag_         = std::make_shared<SAMRAI::mesh::StandardTagAndInitialize>(
        "StandardTagAndInitialize", tagAndInitStrategy.get(), refineDB);

    auto clustering = [&]() -> std::shared_ptr<SAMRAI::mesh::BoxGeneratorStrategy> {
        if (!dict["simulation"]["AMR"].contains("clustering"))
            throw std::runtime_error(std::string{"clustering type not specificed"});

        auto clustering_type = dict["simulation"]["AMR"]["clustering"].template to<std::string>();

        if (clustering_type == "berger")
        {
            std::shared_ptr<SAMRAI::tbox::Database> bergerDB
                = std::make_shared<SAMRAI::tbox::MemoryDatabase>("Bergerdb");
            bergerDB->putIntegerVector("max_box_size", std::vector<int>(dimension, 10));
            return std::make_shared<SAMRAI::mesh::BergerRigoutsos>(
                SAMRAI::tbox::Dimension{dimension}, bergerDB);
        }

        if (clustering_type == "tile")
            return std::make_shared<SAMRAI::mesh::TileClustering>(
                SAMRAI::tbox::Dimension{dimension});

        throw std::runtime_error(std::string{"Unknown clustering type "} + clustering_type);
    }();

    if (restoring and lb_info_.active)
        restoreLoadBalancer_ = std::make_shared<RestoreLoadBalancer>(
            loadBalancer, SAMRAI::tbox::Dimension{dimension}, lb_info_.tolerance);

    auto gridding = std::make_shared<SAMRAI::mesh::GriddingAlgorithm>(
        hierarchy, "GriddingAlgorithm", std::shared_ptr<SAMRAI::tbox::Database>{}, standardTag_,
        clustering, loadBalancer, restoreLoadBalancer_);

    std::shared_ptr<SAMRAI::tbox::Database> db
        = std::make_shared<SAMRAI::tbox::MemoryDatabase>("TRIdb");


    db->putDouble("start_time",
                  restoring ? dict["simulation"]["start_time"].template to<double>() : 0.0);
    db->putDouble("end_time", endTime);

    // PHARE never asks SAMRAI whether steps remain, so this limit must not bind. With
    // read_on_restart, SAMRAI refuses a restart whose level-0 step count is above it.
    db->putInteger("max_integrator_steps", std::numeric_limits<int>::max());

    db->putIntegerVector(
        "tag_buffer", std::vector<int>(hierarchy->getMaxNumberOfLevels(),
                                       dict["simulation"]["AMR"]["tag_buffer"].template to<int>()));

    // After each substep of a refined level, SAMRAI caps the bound on the next one at grow_dt
    // times the previous bound. SAMRAI's default is 1: the bound could then only shrink. 1e3 is
    // large enough for the cap never to act, so that the substep follows the bound PHARE
    // returns (MultiPhysicsIntegrator::advanceLevel) upwards as well as downwards.
    db->putDouble("grow_dt", 1e3);

    // On a restart, SAMRAI takes end_time, grow_dt, max_integrator_steps and tag_buffer from the
    // restart file and ignores the values above, unless read_on_restart is set.
    db->putBool("read_on_restart", true);


    timeRefIntegrator_ = std::make_shared<SAMRAI::algs::TimeRefinementIntegrator>(
        "TimeRefinementIntegrator", db, hierarchy, timeRefLevelStrategy, gridding);

    if (restoring)
        time_step_idx
            = static_cast<std::size_t>(cppdict::get_value(dict, "simulation/restarts/step", 0));

    if (SAMRAI::tbox::RestartManager::getManager()->isFromRestart())
    {
        // the step count goes on from the restored one, so that a rebalance cadence keeps the
        // steps of the run the restart continues
        time_step_idx = static_cast<std::size_t>(cppdict::get_value(
            dict, "simulation/restarts/step", timeRefIntegrator_->getIntegratorStep()));

        // With refinement boxes, SAMRAI rebuilds the refined levels at a regrid only when the
        // boxes changed, and decides so by comparing the tagging method in use with the one it
        // used at the previous regrid. Restart files do not keep that memory: a restarted run
        // would find the boxes new at its first regrid and rebuild levels that the run it
        // continues kept (particles reordered, ghost fields refilled), and the two runs would
        // part. SAMRAI compares only when the step it is given changes, and the regrids of the
        // refined levels during the first step after the restart are given the restored step.
        // So we ask for the boxes twice: at another step, which records the method in use (and
        // finds it new, as the first call of any run does), then at the restored step, which
        // finds it unchanged, as the run that did not stop would.
        if (!is_tagging_refinement and hierarchy->getMaxNumberOfLevels() > 1)
            recordRefineBoxesInUse_();
    }
}

template<std::size_t _dimension>
bool Integrator<_dimension>::_should_rebalance_now()
{
    if (is_tagging_refinement and is_hybrid_coarsest and lb_info_.active)
        return _rebalance_check();

    return false;
}

template<std::size_t dimension>
std::shared_ptr<SAMRAI::tbox::MemoryDatabase>
getUserRefinementBoxesDatabase(PHARE::initializer::PHAREDict const& amr)
{
    auto const& refinement = amr["refinement"];
    auto maxLevelNumber    = amr["max_nbr_levels"].template to<int>();
    if (refinement.contains("boxes"))
    {
        auto& refDict = refinement["boxes"];

        std::shared_ptr<SAMRAI::tbox::MemoryDatabase> refinementBoxesDatabase
            = std::make_shared<SAMRAI::tbox::MemoryDatabase>("StandardTagAndInitialize");

        // user refinement boxes are always defined at t=0
        // auto at0db = refinementBoxesDatabase->putDatabase("at_0");
        // at0db->putInteger("cycle", 0);
        // auto tag0db = at0db->putDatabase("tag_0");
        std::cout << "tagging method is set to REFINE_BOXES\n";
        refinementBoxesDatabase->putString("tagging_method", "REFINE_BOXES");


        for (int levelNumber = 0; levelNumber < maxLevelNumber; ++levelNumber)
        {
            // not all levels are necessarily specified for refinement
            // cppdict will throw when trying to access key L{i} with i = levelNumber
            std::string levelString{"L" + std::to_string(levelNumber)};
            if (refDict.contains(levelString))
            {
                auto& levelDict = refDict[levelString];
                auto samraiDim  = SAMRAI::tbox::Dimension{dimension};
                auto nbrBoxes   = levelDict["nbr_boxes"].template to<int>();
                auto levelDB
                    = refinementBoxesDatabase->putDatabase("level_" + std::to_string(levelNumber));

                std::vector<SAMRAI::tbox::DatabaseBox> dbBoxes;
                for (int iBox = 0; iBox < nbrBoxes; ++iBox)
                {
                    int lower[dimension];
                    int upper[dimension];
                    auto& boxDict = levelDict["B" + std::to_string(iBox)];

                    lower[0] = boxDict["lower"]["x"].template to<int>();
                    upper[0] = boxDict["upper"]["x"].template to<int>();

                    if constexpr (dimension >= 2)
                    {
                        lower[1] = boxDict["lower"]["y"].template to<int>();
                        upper[1] = boxDict["upper"]["y"].template to<int>();
                    }

                    if constexpr (dimension == 3)
                    {
                        lower[2] = boxDict["lower"]["z"].template to<int>();
                        upper[2] = boxDict["upper"]["z"].template to<int>();
                    }

                    dbBoxes.push_back(SAMRAI::tbox::DatabaseBox(samraiDim, lower, upper));
                }
                levelDB->putDatabaseBoxVector("boxes", dbBoxes);
            }
        } // end loop on levels
        return refinementBoxesDatabase;
    }
    else if (refinement.contains("tagging"))
    {
        std::shared_ptr<SAMRAI::tbox::MemoryDatabase> tagDB
            = std::make_shared<SAMRAI::tbox::MemoryDatabase>("StandardTagAndInitialize");
        tagDB->putString("tagging_method", "GRADIENT_DETECTOR");
        return tagDB;
    }
    return nullptr;
}

template<std::size_t dimension>
std::shared_ptr<SAMRAI::tbox::MemoryDatabase>
getRestoreRefinementDatabase(PHARE::initializer::PHAREDict const& dict,
                             IRestartRestorer const* restorer)
{
    auto const userDB = getUserRefinementBoxesDatabase<dimension>(dict["simulation"]["AMR"]);
    if (userDB and userDB->getString("tagging_method") == "REFINE_BOXES")
        return userDB;

    if (!restorer)
        throw std::runtime_error("Integrator: restoring without a restorer");
    auto const levels = restorer->writtenLevelBoxes();
    int const ratio   = static_cast<int>(refinementRatio);
    auto const dim    = SAMRAI::tbox::Dimension{dimension};

    auto db         = std::make_shared<SAMRAI::tbox::MemoryDatabase>("StandardTagAndInitialize");
    auto at0        = db->putDatabase("at_0");
    auto restoreTag = at0->putDatabase("tag_0");
    at0->putInteger("cycle", 0);
    restoreTag->putString("tagging_method", levels.size() > 1 ? "REFINE_BOXES" : "NONE");
    for (std::size_t ln = 1; ln < levels.size(); ++ln)
    {
        std::vector<SAMRAI::tbox::DatabaseBox> boxes;
        for (auto const& box : levels[ln])
        {
            int lower[dimension];
            int upper[dimension];
            for (std::size_t d = 0; d < dimension; ++d)
            {
                if (box.lower()(d) % ratio != 0 or (box.upper()(d) + 1) % ratio != 0)
                {
                    std::ostringstream os;
                    os << "Integrator: level " << ln << " box " << box
                       << " is not aligned with the refinement ratio";
                    throw std::runtime_error(os.str());
                }
                lower[d] = box.lower()(d) / ratio;
                upper[d] = (box.upper()(d) + 1) / ratio - 1;
            }
            boxes.emplace_back(dim, lower, upper);
        }
        restoreTag->putDatabase("level_" + std::to_string(ln - 1))
            ->putDatabaseBoxVector("boxes", boxes);
    }

    auto at1    = db->putDatabase("at_1");
    auto runTag = at1->putDatabase("tag_0");
    at1->putInteger("cycle", 1);
    runTag->putString("tagging_method", userDB ? userDB->getString("tagging_method") : "NONE");
    return db;
}

} // namespace PHARE::amr


#endif // INTEGRATOR_HPP
