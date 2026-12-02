#include "amr/tagging/inner_boundary_tag_cap.hpp"
#include "core/inner_boundary/sphere_inner_boundary.hpp"

#include "gtest/gtest.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

using namespace PHARE;

namespace
{
template<std::size_t dim>
using BoxRun = std::pair<core::Point<int, dim>, core::Point<int, dim>>;

template<std::size_t dim>
struct Grid
{
    core::Point<int, dim> lower;
    core::Point<int, dim> upper;

    std::size_t size() const
    {
        std::size_t total = 1;
        for (std::size_t d = 0; d < dim; ++d)
            total *= upper[d] - lower[d] + 1;
        return total;
    }

    std::size_t index(core::Point<int, dim> const& p) const
    {
        std::size_t idx = 0;
        for (std::size_t d = dim; d-- > 0;)
            idx = idx * (upper[d] - lower[d] + 1) + (p[d] - lower[d]);
        return idx;
    }
};

template<std::size_t dim>
Grid<dim> cube(int const lower, int const upper)
{
    Grid<dim> grid;
    for (std::size_t d = 0; d < dim; ++d)
    {
        grid.lower[d] = lower;
        grid.upper[d] = upper;
    }
    return grid;
}

template<std::size_t dim>
std::vector<BoxRun<dim>> runs(core::InnerBoundaryGeometry<dim> const& geometry,
                              Grid<dim> const& box, std::array<double, dim> const& origin,
                              std::array<double, dim> const& dx, int const m, int const block)
{
    std::vector<BoxRun<dim>> result;
    amr::forEachForbiddenRun<dim>(
        geometry, box.lower, box.upper, origin, dx, m, block,
        [&](auto const& lo, auto const& up) { result.emplace_back(lo, up); });
    return result;
}

template<std::size_t dim>
std::vector<int> cover(Grid<dim> const& grid, std::vector<BoxRun<dim>> const& runs)
{
    std::vector<int> mask(grid.size(), 0);
    for (auto const& [lo, up] : runs)
    {
        auto cell = lo;
        do
            ++mask[grid.index(cell)];
        while (amr::advance(cell, lo, up, 0));
    }
    return mask;
}

template<std::size_t dim>
bool maximal(std::vector<BoxRun<dim>> const& runs)
{
    for (std::size_t a = 0; a < runs.size(); ++a)
        for (std::size_t b = 0; b < runs.size(); ++b)
        {
            if (a == b)
                continue;
            bool sameLine = true;
            for (std::size_t d = 1; d < dim; ++d)
                sameLine = sameLine && runs[a].first[d] == runs[b].first[d];
            if (sameLine && runs[b].first[0] <= runs[a].second[0] + 1
                && runs[b].first[0] > runs[a].first[0])
                return false;
        }
    return true;
}

template<std::size_t dim>
bool forbidden(core::InnerBoundaryGeometry<dim> const& geometry, core::Point<int, dim> const& cell,
               std::array<double, dim> const& origin, std::array<double, dim> const& dx,
               int const m)
{
    core::Point<double, dim> centre;
    for (std::size_t d = 0; d < dim; ++d)
        centre[d] = origin[d] + (cell[d] + 0.5) * dx[d];
    return amr::cellBlockTouchesBody(geometry, centre, dx, m);
}

template<std::size_t dim>
std::vector<int> reference(core::InnerBoundaryGeometry<dim> const& geometry, Grid<dim> const& grid,
                           std::array<double, dim> const& origin, std::array<double, dim> const& dx,
                           int const m, int const block = 1)
{
    std::vector<int> mask(grid.size(), 0);
    auto cell = grid.lower;
    do
    {
        core::Point<int, dim> first;
        core::Point<int, dim> last;
        for (std::size_t d = 0; d < dim; ++d)
        {
            first[d] = static_cast<int>(std::floor(cell[d] / static_cast<double>(block))) * block;
            last[d]  = first[d] + block - 1;
        }
        bool any   = false;
        auto other = first;
        do
            any = any || forbidden(geometry, other, origin, dx, m);
        while (amr::advance(other, first, last, 0));
        mask[grid.index(cell)] = any ? 1 : 0;
    } while (amr::advance(cell, grid.lower, grid.upper, 0));
    return mask;
}

template<std::size_t dim>
std::vector<Grid<dim>> tiles(Grid<dim> const& grid, int const size)
{
    std::vector<Grid<dim>> result;
    Grid<dim> counts;
    for (std::size_t d = 0; d < dim; ++d)
    {
        counts.lower[d] = 0;
        counts.upper[d] = (grid.upper[d] - grid.lower[d]) / size;
    }
    auto tile = counts.lower;
    do
    {
        Grid<dim> box;
        for (std::size_t d = 0; d < dim; ++d)
        {
            box.lower[d] = grid.lower[d] + tile[d] * size;
            box.upper[d] = std::min(box.lower[d] + size - 1, grid.upper[d]);
        }
        result.push_back(box);
    } while (amr::advance(tile, counts.lower, counts.upper, 0));
    return result;
}

bool aligned(int const index, int const block)
{
    return amr::floorDiv(index, block) * block == index;
}

int count(std::vector<int> const& v)
{
    int c = 0;
    for (auto x : v)
        c += x != 0;
    return c;
}

core::SphereInnerBoundary<3> const sphere3{"s", {2.1, 1.7, 2.3}, 0.6};
std::array<double, 3> const dx3{0.1, 0.1, 0.1};
std::array<double, 3> const shifted3{0.37, -0.21, 0.53};
Grid<3> const offsetGrid3{{-7, -5, -6}, {31, 33, 30}};
} // namespace

TEST(ForbiddenRuns, matchCellByCellTest3D)
{
    auto const grid     = cube<3>(0, 39);
    auto const emitted  = runs<3>(sphere3, grid, {}, dx3, 3, 1);
    auto const raster   = cover<3>(grid, emitted);
    auto const expected = reference<3>(sphere3, grid, {}, dx3, 3);
    EXPECT_TRUE(maximal<3>(emitted));
    for (auto v : raster)
        EXPECT_LE(v, 1);
    EXPECT_EQ(raster, expected);
    EXPECT_GT(count(expected), 0);
}

TEST(ForbiddenRuns, marginWidensTheRegion)
{
    auto const grid   = cube<3>(0, 39);
    auto const narrow = reference<3>(sphere3, grid, {}, dx3, 0);
    auto const wide   = reference<3>(sphere3, grid, {}, dx3, 3);
    EXPECT_GT(count(wide), count(narrow));
    for (std::size_t i = 0; i < narrow.size(); ++i)
        if (narrow[i])
            EXPECT_TRUE(wide[i]);
}

TEST(ForbiddenRuns, axisReach)
{
    std::array<double, 3> origin{};
    int first = -1;
    amr::forEachForbiddenRun<3>(sphere3, {0, 17, 23}, {39, 17, 23}, origin, dx3, 3, 1,
                                [&](auto const& lo, auto const&) {
                                    if (first < 0)
                                        first = lo[0];
                                });
    int expected = 0;
    while ((expected + 1 + 3) * 0.1 < 2.1 - 0.6)
        ++expected;
    EXPECT_EQ(first, expected);
}

TEST(ForbiddenRuns, twoD)
{
    core::SphereInnerBoundary<2> sphere{"s", {2., 3.2}, 0.5};
    std::array<double, 2> dx{0.05, 0.05};
    auto const grid     = cube<2>(0, 63);
    auto const emitted  = runs<2>(sphere, grid, {}, dx, 3, 1);
    auto const raster   = cover<2>(grid, emitted);
    auto const expected = reference<2>(sphere, grid, {}, dx, 3);
    EXPECT_TRUE(maximal<2>(emitted));
    EXPECT_EQ(raster, expected);
    EXPECT_GT(count(expected), 0);
}

TEST(ForbiddenRuns, blockOneMatchesCellByCellOnTiledOffsetBoxes)
{
    std::vector<BoxRun<3>> emitted;
    for (auto const& box : tiles<3>(offsetGrid3, 5))
        for (auto const& run : runs<3>(sphere3, box, shifted3, dx3, 3, 1))
            emitted.push_back(run);
    auto const raster = cover<3>(offsetGrid3, emitted);
    EXPECT_EQ(raster, reference<3>(sphere3, offsetGrid3, shifted3, dx3, 3));
    EXPECT_GT(count(raster), 0);
}

TEST(SnappedRuns, matchAnyCellOfTheAlignedBlock3D)
{
    for (int const block : {2, 3})
    {
        std::vector<BoxRun<3>> emitted;
        for (auto const& box : tiles<3>(offsetGrid3, 5))
            for (auto const& run : runs<3>(sphere3, box, shifted3, dx3, 3, block))
                emitted.push_back(run);
        auto const raster = cover<3>(offsetGrid3, emitted);
        for (auto v : raster)
            EXPECT_LE(v, 1);
        EXPECT_EQ(raster, reference<3>(sphere3, offsetGrid3, shifted3, dx3, 3, block))
            << "block " << block;
        EXPECT_GT(count(raster), 0);
    }
}

TEST(SnappedRuns, boundsAreBlockAlignedUnlessClippedByTheBox)
{
    for (int const block : {2, 3})
        for (auto const& box : tiles<3>(offsetGrid3, 7))
            for (auto const& [lo, up] : runs<3>(sphere3, box, shifted3, dx3, 3, block))
                for (std::size_t d = 0; d < 3; ++d)
                {
                    EXPECT_GE(lo[d], box.lower[d]);
                    EXPECT_LE(up[d], box.upper[d]);
                    EXPECT_TRUE(lo[d] == box.lower[d] || aligned(lo[d], block));
                    EXPECT_TRUE(up[d] == box.upper[d] || aligned(up[d] + 1, block));
                }
}

TEST(SnappedRuns, containTheUnsnappedRegionAndStayWithinTheWiderMargin)
{
    int const m     = 3;
    auto const cell = cover<3>(offsetGrid3, runs<3>(sphere3, offsetGrid3, shifted3, dx3, m, 1));
    for (int const block : {2, 3})
    {
        auto const snapped
            = cover<3>(offsetGrid3, runs<3>(sphere3, offsetGrid3, shifted3, dx3, m, block));
        auto const wider = reference<3>(sphere3, offsetGrid3, shifted3, dx3, m + block - 1);
        EXPECT_GT(count(snapped), count(cell));
        for (std::size_t i = 0; i < snapped.size(); ++i)
        {
            if (cell[i])
                EXPECT_TRUE(snapped[i]);
            if (snapped[i])
                EXPECT_TRUE(wider[i]);
        }
    }
}

TEST(SnappedRuns, twoDOnNegativeIndices)
{
    core::SphereInnerBoundary<2> sphere{"s", {0.1, -0.2}, 0.5};
    std::array<double, 2> dx{0.05, 0.05};
    std::array<double, 2> origin{};
    Grid<2> const grid{{-21, -27}, {17, 13}};
    std::vector<BoxRun<2>> emitted;
    for (auto const& box : tiles<2>(grid, 6))
        for (auto const& run : runs<2>(sphere, box, origin, dx, 3, 2))
            emitted.push_back(run);
    auto const raster = cover<2>(grid, emitted);
    EXPECT_EQ(raster, reference<2>(sphere, grid, origin, dx, 3, 2));
    EXPECT_GT(count(raster), 0);
}

TEST(SnappedRuns, farBoxEmitsNothing)
{
    Grid<3> const far{{60, 60, 60}, {70, 70, 70}};
    EXPECT_TRUE(runs<3>(sphere3, far, shifted3, dx3, 3, 2).empty());
}

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
