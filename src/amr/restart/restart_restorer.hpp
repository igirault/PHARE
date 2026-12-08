#ifndef PHARE_AMR_RESTART_RESTART_RESTORER_HPP
#define PHARE_AMR_RESTART_RESTART_RESTORER_HPP

#include "core/utilities/box/box.hpp"

#include "amr/restart/restart_index.hpp"
#include "amr/restart/restart_restorer_interface.hpp"
#include "amr/utilities/box/amr_box.hpp"
#include "amr/data/particles/particles_data.hpp"

#include <SAMRAI/hier/BoxContainer.h>
#include <SAMRAI/hier/Patch.h>
#include <SAMRAI/hier/PatchHierarchy.h>
#include <SAMRAI/hier/Transformation.h>
#include <SAMRAI/tbox/HDFDatabase.h>

#include "highfive/H5File.hpp"

#include <algorithm>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace PHARE::amr
{
template<std::size_t dim, typename ParticleArray_t>
class RestartRestorer final : public IRestartRestorer
{
    using Index_t = RestartIndex<dim>;
    using Box_t   = Index_t::Box_t;

    struct Source
    {
        Box_t ghostBox;
        std::shared_ptr<SAMRAI::hier::PatchData> data;
    };

public:
    RestartRestorer(std::string time_folder, std::vector<int> patch_data_ids,
                    std::vector<int> current_ids)
        : folder_{std::move(time_folder)}
        , index_{Index_t::read(folder_)}
        , ids_{std::move(patch_data_ids)}
    {
        std::vector<int> written;
        {
            HighFive::File file{restartProcFilePath(folder_, index_.mpi_size, 0),
                                HighFive::File::ReadOnly};
            written     = file.getDataSet("/phare/patch/ids").template read<std::vector<int>>();
            levelDtMax_ = file.getDataSet("/TimeRefinementIntegrator/d_dt_max_level")
                              .template read<std::vector<double>>();
        }
        std::ranges::sort(written);
        std::ranges::sort(current_ids);
        if (written != current_ids)
        {
            std::ostringstream os;
            os << "RestartRestorer: the patch data of " << folder_ << " (";
            for (auto id : written)
                os << id << " ";
            os << ") are not the ones this run restarts (";
            for (auto id : current_ids)
                os << id << " ";
            os << ")";
            throw std::runtime_error(os.str());
        }
    }

    ~RestartRestorer() override
    {
        for (auto& [rank, file] : files_)
            file->close();
    }

    RestartRestorer(RestartRestorer const&)            = delete;
    RestartRestorer& operator=(RestartRestorer const&) = delete;

    bool covers(int const levelNumber) const override
    {
        return levelNumber < static_cast<int>(index_.levels.size());
    }

    double levelDtMax(int const levelNumber) const override
    {
        if (levelNumber < static_cast<int>(levelDtMax_.size()))
            return levelDtMax_[levelNumber];
        return std::numeric_limits<double>::quiet_NaN();
    }

    std::vector<SAMRAI::hier::BoxContainer> writtenLevelBoxes() const override
    {
        std::vector<SAMRAI::hier::BoxContainer> levels(index_.levels.size());
        for (std::size_t ln = 0; ln < index_.levels.size(); ++ln)
            for (auto const& old : index_.levels[ln])
                levels[ln].pushBack(samrai_box_from(old.box));
        return levels;
    }

    void restore(SAMRAI::hier::PatchHierarchy& hierarchy, int const levelNumber) override
    {
        if (levelNumber >= static_cast<int>(index_.levels.size()))
            throw std::runtime_error("RestartRestorer: level " + std::to_string(levelNumber)
                                     + " was not written in " + folder_);

        auto const& olds      = index_.levels[levelNumber];
        auto const descriptor = hierarchy.getPatchDescriptor();
        auto const level      = hierarchy.getPatchLevel(levelNumber);

        for (auto const& patch : *level)
        {
            auto const ghostWidth = maxGhostWidth_(*patch);
            auto const reach      = grow(phare_box_from<dim>(patch->getBox()), ghostWidth);

            std::vector<std::unique_ptr<SAMRAI::hier::Patch>> tmps;
            std::vector<std::shared_ptr<SAMRAI::tbox::Database>> patchDbs;
            std::vector<int> ranks;
            for (auto const& old : olds)
            {
                if (!(grow(old.box, ghostWidth) * reach))
                    continue;

                auto& tmp = tmps.emplace_back(std::make_unique<SAMRAI::hier::Patch>(
                    SAMRAI::hier::Box{samrai_box_from(old.box), SAMRAI::hier::LocalId{old.local_id},
                                      old.rank},
                    descriptor));
                hierarchy.getGridGeometry()->setGeometryDataOnPatch(
                    *tmp, level->getRatioToLevelZero(),
                    SAMRAI::hier::PatchGeometry::TwoDimBool{hierarchy.getDim(), false});
                patchDbs.push_back(patchDatabase_(levelNumber, old));
                ranks.push_back(old.rank);
            }

            for (auto const id : ids_)
            {
                auto const name = descriptor->mapIndexToName(id);
                std::vector<Source> sources;
                for (std::size_t i = 0; i < tmps.size(); ++i)
                {
                    if (!patchDbs[i]->isDatabase(name))
                        throw std::runtime_error(
                            "RestartRestorer: no " + name + " in "
                            + restartProcFilePath(folder_, index_.mpi_size, ranks[i]));
                    auto data = descriptor->getPatchDataFactory(id)->allocate(*tmps[i]);
                    data->getFromRestart(patchDbs[i]->getDatabase(name));
                    sources.emplace_back(phare_box_from<dim>(data->getGhostBox()), std::move(data));
                }

                auto dst = patch->getPatchData(id);
                checkCoverage_(*dst, sources, name, levelNumber);
                if (!sources.empty())
                    dst->setTime(sources.front().data->getTime());

                if constexpr (!std::is_void_v<ParticleArray_t>)
                    if (auto* particles = dynamic_cast<ParticlesData<ParticleArray_t>*>(dst.get()))
                    {
                        restoreParticles_(*particles, sources);
                        continue;
                    }
                restoreField_(*dst, sources, descriptor->getPatchDataFactory(id));
            }
        }
    }

private:
    int maxGhostWidth_(SAMRAI::hier::Patch const& patch) const
    {
        int width = 0;
        for (auto const id : ids_)
            width = std::max(width, patch.getPatchData(id)->getGhostCellWidth().max());
        return width;
    }

    static void restoreField_(SAMRAI::hier::PatchData& dst, std::vector<Source> const& sources,
                              std::shared_ptr<SAMRAI::hier::PatchDataFactory> const& factory)
    {
        auto const dstGeometry = factory->getBoxGeometry(dst.getBox());
        SAMRAI::hier::Transformation const identity{SAMRAI::hier::IntVector::getZero(dst.getDim())};
        auto const copy = [&](auto const& source, auto const& mask, bool const overwriteInterior) {
            auto const srcGeometry = factory->getBoxGeometry(source.data->getBox());
            dst.copy(*source.data,
                     *dstGeometry->calculateOverlap(*srcGeometry, mask, dst.getGhostBox(),
                                                    overwriteInterior, identity));
        };

        for (auto const& source : sources)
            dst.copy(*source.data);

        for (auto const& source : sources)
            copy(source, source.data->getBox(), true);

        for (auto const& source : sources)
            if (source.data->getBox().isSpatiallyEqual(dst.getBox()))
                dst.copy(*source.data);
    }

    static void restoreParticles_(ParticlesData<ParticleArray_t>& dst,
                                  std::vector<Source> const& sources)
    {
        auto const domain   = phare_box_from<dim>(dst.getBox());
        auto const ghostBox = phare_box_from<dim>(dst.getGhostBox());

        for (std::size_t i = 0; i < sources.size(); ++i)
        {
            auto const& src = dynamic_cast<ParticlesData<ParticleArray_t> const&>(*sources[i].data);

            for (auto const& particle : src.domainParticles)
                if (core::isIn(particle.iCell, domain))
                    dst.domainParticles.push_back(particle);

            auto const firstHolder = [&](auto const& iCell) {
                for (std::size_t j = 0; j < i; ++j)
                    if (core::isIn(iCell, sources[j].ghostBox))
                        return false;
                return true;
            };

            auto const levelGhosts = [&](auto const& from, auto& to) {
                for (auto const& particle : from)
                    if (core::isIn(particle.iCell, ghostBox) and !core::isIn(particle.iCell, domain)
                        and firstHolder(particle.iCell))
                        to.push_back(particle);
            };
            levelGhosts(src.levelGhostParticles, dst.levelGhostParticles);
            levelGhosts(src.levelGhostParticlesOld, dst.levelGhostParticlesOld);
            levelGhosts(src.levelGhostParticlesNew, dst.levelGhostParticlesNew);
        }
    }

    static void checkCoverage_(SAMRAI::hier::PatchData const& dst,
                               std::vector<Source> const& sources, std::string const& name,
                               int const levelNumber)
    {
        SAMRAI::hier::BoxContainer missing{dst.getGhostBox()};
        for (auto const& source : sources)
            missing.removeIntersections(source.data->getGhostBox());
        if (!missing.empty())
        {
            std::ostringstream os;
            os << "RestartRestorer: " << name << " on level " << levelNumber << ", patch "
               << phare_box_from<dim>(dst.getBox()) << ": no written patch covers "
               << phare_box_from<dim>(missing.front());
            throw std::runtime_error(os.str());
        }
    }

    std::shared_ptr<SAMRAI::tbox::Database> patchDatabase_(int const levelNumber,
                                                           Index_t::Patch const& old)
    {
        auto& file = files_[old.rank];
        if (!file)
        {
            auto const path = restartProcFilePath(folder_, index_.mpi_size, old.rank);
            file            = std::make_unique<SAMRAI::tbox::HDFDatabase>(path);
            if (!file->open(path))
                throw std::runtime_error("RestartRestorer: cannot open " + path);
        }
        auto const levelDb
            = file->getDatabase("PHARE_hierarchy")->getDatabase(restartLevelName(levelNumber));
        return levelDb->getDatabase(restartPatchName(levelNumber, old.local_id));
    }

    std::string folder_;
    Index_t index_;
    std::vector<int> ids_;
    std::vector<double> levelDtMax_;
    std::map<int, std::unique_ptr<SAMRAI::tbox::HDFDatabase>> files_;
};

} // namespace PHARE::amr

#endif
