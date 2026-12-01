#ifndef PHARE_AMR_TAGGING_INNER_BOUNDARY_TAG_CAP_HPP
#define PHARE_AMR_TAGGING_INNER_BOUNDARY_TAG_CAP_HPP

#include "amr/amr_constants.hpp"
#include "core/data/ndarray/ndarray_vector.hpp"
#include "core/utilities/point/point.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace PHARE::amr
{
struct InnerBoundaryTagCap
{
    int maxLevel;
    int tagBuffer;
};

template<typename GridLayout>
double innerBoundaryClearDistance(GridLayout const& layout, int const tagBuffer)
{
    auto constexpr dimension = GridLayout::dimension;
    auto const& meshSize     = layout.meshSize();
    auto const dxMax         = *std::max_element(meshSize.begin(), meshSize.end());
    auto const fineGhosts    = std::ceil(GridLayout::options.field_ghost_width / 2.);
    auto const cells         = 2. + TILE_SIZE + tagBuffer + fineGhosts;
    return cells * std::sqrt(static_cast<double>(dimension)) * dxMax;
}

template<typename GridLayout, typename Geometry>
std::size_t clearTagsNearInnerBoundary(GridLayout const& layout, Geometry const& geometry,
                                       int* tags, double const clearDistance)
{
    auto constexpr dimension = GridLayout::dimension;
    auto const nbrCells      = layout.nbrCells();
    auto const lower         = layout.AMRBox().lower;
    auto view                = core::NdArrayView<dimension, int, false>(tags, nbrCells);

    std::size_t cleared = 0;
    auto visit          = [&](auto const... local) {
        core::Point<int, dimension> amr{static_cast<int>(local)...};
        for (std::size_t d = 0; d < dimension; ++d)
            amr[d] += lower[d];
        if (!(geometry.signedDistance(layout.cellCenteredCoordinates(amr)) < clearDistance))
            return;
        auto& tag = view(local...);
        if (tag != 0)
            ++cleared;
        tag = 0;
    };

    if constexpr (dimension == 1)
        for (std::uint32_t i = 0; i < nbrCells[0]; ++i)
            visit(i);
    else if constexpr (dimension == 2)
        for (std::uint32_t i = 0; i < nbrCells[0]; ++i)
            for (std::uint32_t j = 0; j < nbrCells[1]; ++j)
                visit(i, j);
    else
        for (std::uint32_t i = 0; i < nbrCells[0]; ++i)
            for (std::uint32_t j = 0; j < nbrCells[1]; ++j)
                for (std::uint32_t k = 0; k < nbrCells[2]; ++k)
                    visit(i, j, k);
    return cleared;
}
} // namespace PHARE::amr

#endif
