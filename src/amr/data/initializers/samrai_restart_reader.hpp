#ifndef PHARE_AMR_DATA_INITIALIZERS_SAMRAI_RESTART_READER_HPP
#define PHARE_AMR_DATA_INITIALIZERS_SAMRAI_RESTART_READER_HPP

#include "core/def.hpp"
#include "core/data/grid/gridlayoutdefs.hpp"
#include "core/utilities/box/box.hpp"
#include "core/utilities/box/box_spans.hpp"
#include "core/utilities/point/point.hpp"
#include "core/utilities/tuple.hpp"
#include "core/data/ndarray/ndarray_vector.hpp"
#include "core/data/particles/particle_array.hpp"
#include "core/data/particles/particle_packer.hpp"

#include "amr/samrai.hpp"

#include <SAMRAI/tbox/HDFDatabase.h>
#include <SAMRAI/tbox/Utilities.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace PHARE::amr
{

template<std::size_t dim>
class SamraiRestartReader
{
public:
    using Box_t = core::Box<int, dim>;

    struct PatchInfo
    {
        Box_t box;
        std::shared_ptr<SAMRAI::tbox::Database> db;
    };

    SamraiRestartReader(std::string const& dir, int const restore_idx, int const mpi_size,
                        int const level = 0)
    {
        auto const level_key = "level_" + SAMRAI::tbox::Utilities::levelToString(level);

        for (int rank = 0; rank < mpi_size; ++rank)
        {
            auto const path = restartFilePath(dir, restore_idx, mpi_size, rank);
            auto& file = files_.emplace_back(std::make_shared<SAMRAI::tbox::HDFDatabase>(path));
            if (!file->open(path))
                throw std::runtime_error("SamraiRestartReader: cannot open " + path);

            if (!file->isDatabase(hierarchy_key))
                throw std::runtime_error("SamraiRestartReader: no " + hierarchy_key + " in "
                                         + path);
            auto hierarchy_db = file->getDatabase(hierarchy_key);
            if (!hierarchy_db->isDatabase(level_key))
                continue;

            auto level_db = hierarchy_db->getDatabase(level_key);
            for (auto const& key : level_db->getAllKeys())
                if (key.starts_with(level_key + "-patch_") and level_db->isDatabase(key))
                {
                    auto patch_db = level_db->getDatabase(key);
                    patches_.emplace_back(boxFrom(patch_db->getDatabaseBox("d_box")), patch_db);
                }
        }
    }

    ~SamraiRestartReader()
    {
        for (auto& file : files_)
            file->close();
    }

    SamraiRestartReader(SamraiRestartReader const&)            = delete;
    SamraiRestartReader& operator=(SamraiRestartReader const&) = delete;

    NO_DISCARD auto const& patches() const { return patches_; }

    NO_DISCARD static std::string restartFilePath(std::string const& dir, int const restore_idx,
                                                  int const mpi_size, int const rank)
    {
        return dir                                                                  //
               + "/restore." + SAMRAI::tbox::Utilities::intToString(restore_idx, 6) //
               + "/nodes." + SAMRAI::tbox::Utilities::nodeToString(mpi_size)        //
               + "/proc." + SAMRAI::tbox::Utilities::processorToString(rank);
    }

    template<typename Field, typename GridLayout>
    void loadField(Field& field, GridLayout const& layout, std::string const& pdata_name) const
    {
        auto const centering = layout.centering(field.physicalQuantity());
        auto const ghosts    = GridLayout::nDNbrGhosts(core::QtyCentering::primal);
        auto const dst_gbox  = layout.AMRGhostBoxFor(field);
        auto const key       = pdata_name + "##default";

        for (auto const& patch : patches_)
        {
            auto const src_gbox = grow(core::toCenteredBox(patch.box, centering), ghosts);
            auto const overlap  = dst_gbox * src_gbox;
            if (!overlap)
                continue;

            if (!patch.db->isDatabase(key))
                throw std::runtime_error("SamraiRestartReader: no patch data " + key);

            auto const data  = patch.db->getDatabase(key)->getDoubleVector("field_" + field.name());
            auto const shape = *src_gbox.shape().template as<std::uint32_t>();
            if (data.size() != core::product(shape, std::size_t{1}))
                throw std::runtime_error("SamraiRestartReader: unexpected size for " + key);
            auto const view = core::make_array_view(data.data(), shape);

            core::for_each_point_zip(
                localBox(*overlap, src_gbox), localBox(*overlap, dst_gbox),
                [&](auto const& src, auto const& dst) { field(dst) = view(src); });
        }
    }

    template<typename ParticleArray>
    void loadDomainParticles(ParticleArray& particles, std::string const& pop_name,
                             Box_t const& dst_box) const
    {
        using Packer          = core::ParticlePacker<dim>;
        auto const key        = pop_name + "##default";
        std::string const tag = "domainParticles_";

        for (auto const& patch : patches_)
        {
            if (!(dst_box * patch.box))
                continue;

            if (!patch.db->isDatabase(key))
                throw std::runtime_error("SamraiRestartReader: no patch data " + key);

            auto pdata_db = patch.db->getDatabase(key);
            if (!pdata_db->keyExists(tag + Packer::arbitrarySingleValueKey()))
                continue;

            auto const n_particles
                = pdata_db->getArraySize(tag + Packer::arbitrarySingleValueKey());
            core::ContiguousParticles<dim> soa{n_particles};
            {
                std::size_t part_idx = 0;
                core::apply(soa.as_tuple(), [&](auto& arg) {
                    getVectorFromRestart(*pdata_db, tag + Packer::keys()[part_idx++], arg);
                });
            }

            for (std::size_t i = 0; i < soa.size(); ++i)
                if (auto particle = soa.copy(i); core::isIn(particle.iCell, dst_box))
                    particles.emplace_back(std::move(particle));
        }
    }

private:
    static inline std::string const hierarchy_key = "PHARE_hierarchy";

    static Box_t boxFrom(SAMRAI::tbox::DatabaseBox const& dbox)
    {
        Box_t box;
        for (std::size_t i = 0; i < dim; ++i)
        {
            box.lower[i] = dbox.lower(i);
            box.upper[i] = dbox.upper(i);
        }
        return box;
    }

    static auto localBox(Box_t const& box, Box_t const& origin)
    {
        return core::Box<std::uint32_t, dim>{
            (box.lower - origin.lower).template as<std::uint32_t>(),
            (box.upper - origin.lower).template as<std::uint32_t>()};
    }

    std::vector<std::shared_ptr<SAMRAI::tbox::HDFDatabase>> files_;
    std::vector<PatchInfo> patches_;
};

} // namespace PHARE::amr

#endif /* PHARE_AMR_DATA_INITIALIZERS_SAMRAI_RESTART_READER_HPP */
