#include "gtest/gtest.h"

#include "core/boundary/boundary_defs.hpp"
#include "core/numerics/boundary_condition/field_boundary_condition_divergence_free_transverse_neumann.hpp"
#include "core/numerics/boundary_condition/field_boundary_condition_neumann.hpp"
#include "core/numerics/boundary_condition/field_boundary_condition_symmetric.hpp"
#include "core/numerics/boundary_condition/field_boundary_condition_total_energy_from_pressure.hpp"
#include "core/numerics/primite_conservative_converter/to_primitive_converter.hpp"
#include "tests/core/data/field/test_usable_field_fixtures_mhd.hpp"
#include "tests/core/numerics/boundary_condition/mhd_bc_test_fixtures.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>

using namespace PHARE::core;

namespace
{
constexpr double gamma_ = 5. / 3.;

template<std::size_t dim>
using LayoutMHD = std::conditional_t<dim == 1, GridLayoutMHD1D, GridLayoutMHD2D>;

template<std::size_t dim>
using TEFP = FieldBoundaryConditionTotalEnergyFromPressure<FieldMHD<dim>, LayoutMHD<dim>>;

template<std::size_t dim>
using Context = FieldBoundaryConditionContext<FieldMHD<dim>, MHDQuantity>;

template<std::size_t dim>
auto neumannPressure()
{
    return std::make_shared<FieldBoundaryConditionNeumann<FieldMHD<dim>, LayoutMHD<dim>>>();
}

template<std::size_t dim>
struct State
{
    using layout_type = LayoutMHD<dim>;
    using Scalar      = MHDQuantity::Scalar;

    std::array<std::uint32_t, dim> nCells;
    layout_type layout;
    UsableFieldMHD<dim> rho{"rho", layout, Scalar::rho};
    UsableFieldMHD<dim> Etot{"Etot", layout, Scalar::Etot};
    UsableVecFieldMHD<dim> rhoV{"rhoV", layout, MHDQuantity::Vector::rhoV};
    UsableVecFieldMHD<dim> B{"B", layout, MHDQuantity::Vector::B};

    explicit State(std::array<std::uint32_t, dim> const n)
        : nCells{n}
        , layout{ConstArray<double, dim>(0.1), n, ConstArray<double, dim>(0.)}
    {
        fill();
    }

    template<typename F>
    static void fillWith(F& f, double c, double a, double b)
    {
        auto const shape = f.shape();
        if constexpr (dim == 1)
            for (std::uint32_t i = 0; i < shape[0]; ++i)
                f(i) = c + a * i;
        else
            for (std::uint32_t i = 0; i < shape[0]; ++i)
                for (std::uint32_t j = 0; j < shape[1]; ++j)
                    f(i, j) = c + a * i + b * j;
    }

    void fill()
    {
        fillWith(rho, 1.0, 0.05, 0.03);
        fillWith(Etot, 200.0, 0.1, 0.2);
        fillWith(rhoV[0], 0.2, 0.01, 0.0);
        fillWith(rhoV[1], -0.1, 0.0, 0.02);
        fillWith(rhoV[2], 0.05, 0.0, 0.0);
        fillWith(B[0], 1.0, 0.1, 0.05);
        fillWith(B[1], 0.5, 0.05, -0.1);
        fillWith(B[2], 0.0, 0.05, 0.0);
    }

    Context<dim> context() { return {.time = 0., .rho = &rho, .rhoV = &rhoV, .B = &B}; }

    double pressureAt(auto const& index) const
    {
        double const vx = rhoV[0](index) / rho(index);
        double const vy = rhoV[1](index) / rho(index);
        double const vz = rhoV[2](index) / rho(index);
        double const bx = layout_type::template project<Scalar::Bx, Scalar::rho>(B[0], index);
        double const by = layout_type::template project<Scalar::By, Scalar::rho>(B[1], index);
        double const bz = layout_type::template project<Scalar::Bz, Scalar::rho>(B[2], index);
        return eosEtotToP(gamma_, rho(index), vx, vy, vz, bx, by, bz, Etot(index));
    }

    void applySiblings(BoundaryLocation const loc, Box<std::uint32_t, dim> const& box,
                       bool const symmetricMomentum)
    {
        FieldBoundaryConditionNeumann<FieldMHD<dim>, layout_type>{}.apply(rho, loc, box, layout,
                                                                          {.time = 0.});
        auto rhoVview = rhoV.super();
        if (symmetricMomentum)
            FieldBoundaryConditionSymmetric<VecFieldMHD<dim>, layout_type>{}.apply(
                rhoVview, loc, box, layout, {.time = 0.});
        else
            FieldBoundaryConditionNeumann<VecFieldMHD<dim>, layout_type>{}.apply(
                rhoVview, loc, box, layout, {.time = 0.});
        auto Bview = B.super();
        FieldBoundaryConditionDivergenceFreeTransverseNeumann<VecFieldMHD<dim>, layout_type>{}
            .apply(Bview, loc, box, layout, {.time = 0.});
    }

    double maxRelativeMirrorPressureGap(BoundaryLocation const loc,
                                        Box<std::uint32_t, dim> const& box) const
    {
        Direction const direction = getDirection(loc);
        Side const side           = getSide(loc);
        auto const centering
            = layout_type::centering(Scalar::Etot)[static_cast<std::size_t>(direction)];
        double gap = 0.;
        for_each_point(layout.toFieldBox(box, Scalar::Etot), [&](auto const& index) {
            auto const mirror = layout.boundaryMirrored(direction, side, centering, index);
            double const Pm   = pressureAt(mirror);
            gap               = std::max(gap, std::abs(pressureAt(index) - Pm) / std::abs(Pm));
        });
        return gap;
    }

    std::vector<std::pair<BoundaryLocation, Box<std::uint32_t, dim>>> faces() const
    {
        std::uint32_t const g = mhdGhostWidth;
        if constexpr (dim == 1)
            return {{BoundaryLocation::XLower, {{0u}, {g - 1u}}},
                    {BoundaryLocation::XUpper, {{g + nCells[0]}, {2u * g + nCells[0] - 1u}}}};
        else
        {
            std::uint32_t const nx = nCells[0], ny = nCells[1];
            return {
                {BoundaryLocation::XLower, {{0u, 0u}, {g - 1u, ny + 2u * g - 1u}}},
                {BoundaryLocation::XUpper, {{g + nx, 0u}, {2u * g + nx - 1u, ny + 2u * g - 1u}}},
                {BoundaryLocation::YLower, {{0u, 0u}, {nx + 2u * g - 1u, g - 1u}}},
                {BoundaryLocation::YUpper, {{0u, g + ny}, {nx + 2u * g - 1u, 2u * g + ny - 1u}}}};
        }
    }

    using Fill = std::pair<BoundaryLocation, Box<std::uint32_t, dim>>;

    std::vector<Fill> productionOrder(bool const xIsMaster) const
        requires(dim == 2)
    {
        std::uint32_t const g = mhdGhostWidth, nx = nCells[0], ny = nCells[1];
        std::uint32_t const xLo = 0u, xHi = g + nx, yLo = 0u, yHi = g + ny;
        auto const corner = [&](std::uint32_t x0, std::uint32_t y0, BoundaryLocation xLoc,
                                BoundaryLocation yLoc) {
            return Fill{xIsMaster ? xLoc : yLoc, {{x0, y0}, {x0 + g - 1u, y0 + g - 1u}}};
        };
        return {{BoundaryLocation::XLower, {{xLo, g}, {g - 1u, g + ny - 1u}}},
                {BoundaryLocation::XUpper, {{xHi, g}, {xHi + g - 1u, g + ny - 1u}}},
                {BoundaryLocation::YLower, {{g, yLo}, {g + nx - 1u, g - 1u}}},
                {BoundaryLocation::YUpper, {{g, yHi}, {g + nx - 1u, yHi + g - 1u}}},
                corner(xLo, yLo, BoundaryLocation::XLower, BoundaryLocation::YLower),
                corner(xHi, yLo, BoundaryLocation::XUpper, BoundaryLocation::YLower),
                corner(xLo, yHi, BoundaryLocation::XLower, BoundaryLocation::YUpper),
                corner(xHi, yHi, BoundaryLocation::XUpper, BoundaryLocation::YUpper)};
    }

    double maxGapInProductionOrder(auto& etotCondition, bool const xIsMaster)
        requires(dim == 2)
    {
        fill();
        auto const fills = productionOrder(xIsMaster);
        for (auto const& [loc, box] : fills)
            applySiblings(loc, box, false);
        for (auto const& [loc, box] : fills)
            etotCondition.apply(Etot, loc, box, layout, context());
        double gap = 0.;
        for (auto const& [loc, box] : fills)
            gap = std::max(gap, maxRelativeMirrorPressureGap(loc, box));
        return gap;
    }
};

template<std::size_t dim>
void expectGhostPressureEqualsMirror(State<dim>& state, TEFP<dim>& bc, bool symmetricMomentum)
{
    for (auto const& [loc, box] : state.faces())
    {
        state.fill();
        state.applySiblings(loc, box, symmetricMomentum);
        bc.apply(state.Etot, loc, box, state.layout, state.context());
        EXPECT_LE(state.maxRelativeMirrorPressureGap(loc, box), 1e-12)
            << "location " << static_cast<int>(loc);
    }
}
} // namespace


TEST(TEFP1D, OpenFacesGhostPressureEqualsMirror)
{
    State<1> state{{nCellsMHD}};
    TEFP<1> bc{neumannPressure<1>(), gamma_};
    expectGhostPressureEqualsMirror(state, bc, false);
}

TEST(TEFP2D, OpenFacesGhostPressureEqualsMirror)
{
    State<2> state{{nCellsMHDX2D, nCellsMHDY2D}};
    TEFP<2> bc{neumannPressure<2>(), gamma_};
    expectGhostPressureEqualsMirror(state, bc, false);
}

TEST(TEFP2D, ReflectiveSymmetricMomentumKeepsMirrorPressure)
{
    State<2> state{{nCellsMHDX2D, nCellsMHDY2D}};
    TEFP<2> bc{neumannPressure<2>(), gamma_};
    expectGhostPressureEqualsMirror(state, bc, true);
}

TEST(TEFP2D, NeumannEtotControlBreaksMirrorPressure)
{
    State<2> state{{nCellsMHDX2D, nCellsMHDY2D}};
    FieldBoundaryConditionNeumann<FieldMHD<2>, GridLayoutMHD2D> neumann;
    for (auto const& [loc, box] : state.faces())
    {
        state.fill();
        state.applySiblings(loc, box, false);
        neumann.apply(state.Etot, loc, box, state.layout, {.time = 0.});
        EXPECT_GT(state.maxRelativeMirrorPressureGap(loc, box), 1e-6)
            << "location " << static_cast<int>(loc);
    }
}

TEST(TEFP2D, CornersAfterFacesKeepMirrorPressure)
{
    State<2> state{{nCellsMHDX2D, nCellsMHDY2D}};
    TEFP<2> bc{neumannPressure<2>(), gamma_};
    for (bool const xIsMaster : {true, false})
        EXPECT_LE(state.maxGapInProductionOrder(bc, xIsMaster), 1e-12)
            << "x is master: " << xIsMaster;
}

TEST(TEFP2D, CornersAfterFacesNeumannEtotControlBreaksMirrorPressure)
{
    State<2> state{{nCellsMHDX2D, nCellsMHDY2D}};
    FieldBoundaryConditionNeumann<FieldMHD<2>, GridLayoutMHD2D> neumann;
    for (bool const xIsMaster : {true, false})
        EXPECT_GT(state.maxGapInProductionOrder(neumann, xIsMaster), 1e-6)
            << "x is master: " << xIsMaster;
}

TEST(TEFP2D, ThrowsWithoutSiblings)
{
    State<2> state{{nCellsMHDX2D, nCellsMHDY2D}};
    TEFP<2> bc{neumannPressure<2>(), gamma_};
    auto const [loc, box] = state.faces().front();
    EXPECT_THROW(bc.apply(state.Etot, loc, box, state.layout, {.time = 0.}), std::runtime_error);
}

TEST(TEFP2D, RejectsInvalidConstruction)
{
    EXPECT_THROW((TEFP<2>{neumannPressure<2>(), 1.0}), std::runtime_error);
    EXPECT_THROW((TEFP<2>{nullptr, gamma_}), std::runtime_error);
}

TEST(TEFP2DLayouts, ScratchFollowsLayoutSize)
{
    TEFP<2> bc{neumannPressure<2>(), gamma_};
    State<2> small{{nCellsMHDX2D, nCellsMHDY2D}};
    expectGhostPressureEqualsMirror(small, bc, false);
    State<2> large{{14u, 12u}};
    expectGhostPressureEqualsMirror(large, bc, false);
    expectGhostPressureEqualsMirror(small, bc, false);
}

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
