#ifndef PHARE_AMR_TAGGING_INNER_BOUNDARY_TAG_CAP_HPP
#define PHARE_AMR_TAGGING_INNER_BOUNDARY_TAG_CAP_HPP

#include "core/data/ndarray/ndarray_vector.hpp"
#include "core/inner_boundary/inner_boundary_geometry.hpp"
#include "core/utilities/point/point.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace PHARE::amr
{
template<std::size_t dim>
struct InnerBoundaryCap
{
    int maxLevel;
    int tagBuffer;
    int margin;
    int block;
    std::shared_ptr<core::InnerBoundaryGeometry<dim> const> geometry;
};

template<std::size_t dim>
bool cellBlockTouchesBody(core::InnerBoundaryGeometry<dim> const& geometry,
                          core::Point<double, dim> const& centre, std::array<double, dim> const& dx,
                          int const m)
{
    core::Point<double, dim> lower;
    core::Point<double, dim> upper;
    for (std::size_t d = 0; d < dim; ++d)
    {
        auto const reach = (m + 0.5) * dx[d];
        lower[d]         = centre[d] - reach;
        upper[d]         = centre[d] + reach;
    }
    return geometry.signedDistanceToBox(lower, upper) <= 0.;
}

inline int floorDiv(int const a, int const b)
{
    return a >= 0 ? a / b : -((-a + b - 1) / b);
}

template<std::size_t dim>
bool advance(core::Point<int, dim>& index, core::Point<int, dim> const& lower,
             core::Point<int, dim> const& upper, std::size_t const from)
{
    for (std::size_t d = from; d < dim; ++d)
    {
        if (++index[d] <= upper[d])
            return true;
        index[d] = lower[d];
    }
    return false;
}

template<std::size_t dim>
bool alignedBlockTouchesBody(core::InnerBoundaryGeometry<dim> const& geometry,
                             core::Point<int, dim> const& blockIndex,
                             std::array<double, dim> const& origin,
                             std::array<double, dim> const& dx, int const m, int const block)
{
    core::Point<int, dim> first;
    core::Point<int, dim> last;
    for (std::size_t d = 0; d < dim; ++d)
    {
        first[d] = blockIndex[d] * block;
        last[d]  = first[d] + block - 1;
    }
    core::Point<int, dim> cell = first;
    do
    {
        core::Point<double, dim> centre;
        for (std::size_t d = 0; d < dim; ++d)
            centre[d] = origin[d] + (cell[d] + 0.5) * dx[d];
        if (cellBlockTouchesBody(geometry, centre, dx, m))
            return true;
    } while (advance(cell, first, last, 0));
    return false;
}

template<std::size_t dim, typename Emit>
void forEachForbiddenRun(core::InnerBoundaryGeometry<dim> const& geometry,
                         core::Point<int, dim> const& lower, core::Point<int, dim> const& upper,
                         std::array<double, dim> const& origin, std::array<double, dim> const& dx,
                         int const m, int const block, Emit&& emit)
{
    core::Point<double, dim> reachLower;
    core::Point<double, dim> reachUpper;
    core::Point<int, dim> blockLower;
    core::Point<int, dim> blockUpper;
    for (std::size_t d = 0; d < dim; ++d)
    {
        reachLower[d] = origin[d] + (lower[d] - m - block) * dx[d];
        reachUpper[d] = origin[d] + (upper[d] + 1 + m + block) * dx[d];
        blockLower[d] = floorDiv(lower[d], block);
        blockUpper[d] = floorDiv(upper[d], block);
    }
    if (geometry.signedDistanceToBox(reachLower, reachUpper) > 0.)
        return;

    auto emitRun = [&](core::Point<int, dim> const& first, int const lastAlongX) {
        core::Point<int, dim> runLower;
        core::Point<int, dim> runUpper;
        for (std::size_t d = 0; d < dim; ++d)
        {
            runLower[d] = std::max(first[d] * block, lower[d]);
            runUpper[d] = std::min(first[d] * block + block - 1, upper[d]);
        }
        runUpper[0] = std::min(lastAlongX * block + block - 1, upper[0]);
        emit(runLower, runUpper);
    };

    core::Point<int, dim> row = blockLower;
    do
    {
        bool inRun = false;
        core::Point<int, dim> first{row};
        core::Point<int, dim> blockIndex{row};
        for (int i = blockLower[0]; i <= blockUpper[0]; ++i)
        {
            blockIndex[0] = i;
            bool const forbidden
                = alignedBlockTouchesBody(geometry, blockIndex, origin, dx, m, block);
            if (forbidden && !inRun)
            {
                inRun = true;
                first = blockIndex;
            }
            else if (!forbidden && inRun)
            {
                inRun = false;
                emitRun(first, i - 1);
            }
        }
        if (inRun)
            emitRun(first, blockUpper[0]);
    } while (advance(row, blockLower, blockUpper, 1));
}

template<typename GridLayout>
std::size_t
clearTagsNearInnerBoundary(GridLayout const& layout,
                           core::InnerBoundaryGeometry<GridLayout::dimension> const& geometry,
                           int* tags, int const m)
{
    auto constexpr dimension = GridLayout::dimension;
    auto const nbrCells      = layout.nbrCells();
    auto const lower         = layout.AMRBox().lower;
    auto const& dx           = layout.meshSize();
    auto view                = core::NdArrayView<dimension, int, false>(tags, nbrCells);

    std::size_t cleared = 0;
    auto visit          = [&](auto const... local) {
        auto& tag = view(local...);
        if (tag == 0)
            return;
        core::Point<int, dimension> amr{static_cast<int>(local)...};
        for (std::size_t d = 0; d < dimension; ++d)
            amr[d] += lower[d];
        if (!cellBlockTouchesBody(geometry, layout.cellCenteredCoordinates(amr), dx, m))
            return;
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
