#ifndef PHARE_AMR_RESTART_RESTART_INDEX_HPP
#define PHARE_AMR_RESTART_RESTART_INDEX_HPP

#include "core/def.hpp"
#include "core/utilities/box/box.hpp"
#include "mpi/mpi_utils.hpp"

#include <SAMRAI/hier/PatchHierarchy.h>
#include <SAMRAI/tbox/HDFDatabase.h>
#include <SAMRAI/tbox/Utilities.h>

#include "highfive/H5File.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace PHARE::amr
{
inline std::string restartIndexPath(std::string const& time_folder)
{
    return time_folder + "/phare_index.h5";
}

inline std::string restartLevelName(int const level)
{
    return "level_" + SAMRAI::tbox::Utilities::levelToString(level);
}

inline std::string restartPatchName(int const level, int const local_id)
{
    return restartLevelName(level) + "-patch_" + SAMRAI::tbox::Utilities::patchToString(local_id)
           + "-block_" + SAMRAI::tbox::Utilities::blockToString(0);
}

inline std::string restartProcFilePath(std::string const& time_folder, int const mpi_size,
                                       int const rank)
{
    return time_folder + "/restore.000000/nodes." + SAMRAI::tbox::Utilities::nodeToString(mpi_size)
           + "/proc." + SAMRAI::tbox::Utilities::processorToString(rank);
}

inline void writeRestartIndex(SAMRAI::hier::PatchHierarchy const& hierarchy,
                              std::string const& time_folder, double const time,
                              std::size_t const step)
{
    auto const dim        = hierarchy.getDim().getValue();
    auto const nbr_levels = hierarchy.getNumberOfLevels();
    auto const mpi_size   = mpi::size();

    std::vector<int> local;
    for (int ln = 0; ln < nbr_levels; ++ln)
        for (auto const& patch : *hierarchy.getPatchLevel(ln))
        {
            auto const& box = patch->getBox();
            local.push_back(ln);
            local.push_back(box.getLocalId().getValue());
            for (int d = 0; d < dim; ++d)
                local.push_back(box.lower()(d));
            for (int d = 0; d < dim; ++d)
                local.push_back(box.upper()(d));
        }

    auto const per_rank = mpi::collectVector(local, mpi_size);

    if (mpi::rank() == 0)
    {
        std::size_t const stride = 2 + 2 * dim;
        std::vector<std::vector<std::vector<int>>> lower(nbr_levels), upper(nbr_levels);
        std::vector<std::vector<int>> ranks(nbr_levels), local_ids(nbr_levels);
        for (int rank = 0; rank < mpi_size; ++rank)
            for (std::size_t i = 0; i < per_rank[rank].size(); i += stride)
            {
                auto const* row = &per_rank[rank][i];
                auto const ln   = row[0];
                ranks[ln].push_back(rank);
                local_ids[ln].push_back(row[1]);
                lower[ln].emplace_back(row + 2, row + 2 + dim);
                upper[ln].emplace_back(row + 2 + dim, row + 2 + 2 * dim);
            }

        HighFive::File file{restartIndexPath(time_folder), HighFive::File::Overwrite};
        file.createAttribute("mpi_size", mpi_size);
        file.createAttribute("time", time);
        file.createAttribute("step", static_cast<std::uint64_t>(step));
        file.createAttribute("dim", dim);
        file.createAttribute("nbr_levels", nbr_levels);
        for (int ln = 0; ln < nbr_levels; ++ln)
        {
            auto group = file.createGroup(restartLevelName(ln));
            group.createDataSet("lower", lower[ln]);
            group.createDataSet("upper", upper[ln]);
            group.createDataSet("rank", ranks[ln]);
            group.createDataSet("local_id", local_ids[ln]);
        }
    }
    mpi::barrier();
}

template<std::size_t dim>
struct RestartIndex
{
    using Box_t = core::Box<int, dim>;

    struct Patch
    {
        Box_t box;
        int rank;
        int local_id;
    };

    int mpi_size = 0;
    std::vector<std::vector<Patch>> levels;

    NO_DISCARD static RestartIndex read(std::string const& time_folder)
    {
        auto const path = restartIndexPath(time_folder);
        if (!std::filesystem::exists(path))
            return scan(time_folder);

        RestartIndex index;
        HighFive::File file{path, HighFive::File::ReadOnly};
        if (file.getAttribute("dim").template read<int>() != static_cast<int>(dim))
            throw std::runtime_error("RestartIndex: " + path + " is not a " + std::to_string(dim)
                                     + "D index");
        index.mpi_size  = file.getAttribute("mpi_size").template read<int>();
        auto nbr_levels = file.getAttribute("nbr_levels").template read<int>();
        for (int ln = 0; ln < nbr_levels; ++ln)
        {
            auto group  = file.getGroup(restartLevelName(ln));
            auto lower  = group.getDataSet("lower").template read<std::vector<std::vector<int>>>();
            auto upper  = group.getDataSet("upper").template read<std::vector<std::vector<int>>>();
            auto ranks  = group.getDataSet("rank").template read<std::vector<int>>();
            auto ids    = group.getDataSet("local_id").template read<std::vector<int>>();
            auto& level = index.levels.emplace_back();
            for (std::size_t i = 0; i < ranks.size(); ++i)
                level.emplace_back(boxFrom(lower[i], upper[i]), ranks[i], ids[i]);
        }
        return index;
    }

    NO_DISCARD static RestartIndex scan(std::string const& time_folder)
    {
        auto const nodes_root = std::filesystem::path{time_folder} / "restore.000000";
        std::vector<std::filesystem::path> nodes;
        if (std::filesystem::is_directory(nodes_root))
            for (auto const& entry : std::filesystem::directory_iterator(nodes_root))
                if (entry.path().filename().string().starts_with("nodes."))
                    nodes.push_back(entry.path());
        if (nodes.size() != 1)
            throw std::runtime_error("RestartIndex: expected one nodes.* folder in "
                                     + nodes_root.string() + ", found "
                                     + std::to_string(nodes.size()));

        if (mpi::rank() == 0)
            std::cout << "PHARE: restart folder " << time_folder
                      << " has no index, every rank scans every restart file\n";

        RestartIndex index;
        index.mpi_size = std::stoi(nodes[0].extension().string().substr(1));

        for (int rank = 0; rank < index.mpi_size; ++rank)
        {
            auto const path = restartProcFilePath(time_folder, index.mpi_size, rank);
            HighFive::File file{path, HighFive::File::ReadOnly};
            auto const hierarchy = file.getGroup("PHARE_hierarchy");
            SAMRAI::tbox::HDFDatabase db{"RestartIndex"};
            if (!db.open(path))
                throw std::runtime_error("RestartIndex: cannot open " + path);
            auto hierarchy_db = db.getDatabase("PHARE_hierarchy");
            for (int ln = 0; hierarchy.exist(restartLevelName(ln)); ++ln)
            {
                if (static_cast<int>(index.levels.size()) <= ln)
                    index.levels.resize(ln + 1);
                auto const level_name = restartLevelName(ln);
                auto const level      = hierarchy.getGroup(level_name);
                auto level_db         = hierarchy_db->getDatabase(level_name);
                for (auto const& key : level.listObjectNames())
                    if (key.starts_with(level_name + "-patch_")
                        and level.getObjectType(key) == HighFive::ObjectType::Group)
                    {
                        auto const db_box   = level_db->getDatabase(key)->getDatabaseBox("d_box");
                        auto const id_begin = level_name.size() + 7;
                        auto const local_id
                            = std::stoi(key.substr(id_begin, key.find('-', id_begin) - id_begin));
                        Box_t box;
                        for (std::size_t d = 0; d < dim; ++d)
                        {
                            box.lower[d] = db_box.lower(d);
                            box.upper[d] = db_box.upper(d);
                        }
                        index.levels[ln].emplace_back(box, rank, local_id);
                    }
            }
            db.close();
        }
        return index;
    }

private:
    NO_DISCARD static Box_t boxFrom(std::vector<int> const& lower, std::vector<int> const& upper)
    {
        Box_t box;
        for (std::size_t d = 0; d < dim; ++d)
        {
            box.lower[d] = lower[d];
            box.upper[d] = upper[d];
        }
        return box;
    }
};

} // namespace PHARE::amr

#endif
