#include "core/data/grid/grid.hpp"
#include "core/data/grid/gridlayout.hpp"
#include "core/data/grid/gridlayoutdefs.hpp"
#include "core/data/ndarray/ndarray_vector.hpp"
#include "core/models/options/mhd_options.hpp"
#include "core/models/options/mhd_options_def.hpp"
#include "core/models/quantities/mhd_quantities.hpp"
#include "core/numerics/refinement/slope_rules.hpp"
#include "core/utilities/box/box.hpp"
#include "core/utilities/box/box_spans.hpp"
#include "core/utilities/point/point.hpp"

#include "phare_mpi.hpp" // IWYU pragma: keep

#include "amr/data/field/refine/field_refiner_kernel.hpp"
#include "amr/data/field/refine/mhd_internal_energy_refine_patch_strategy.hpp"
#include "amr/data/field/refine/sweep_field_refiner.hpp"

#include "simulator/simulator_def.hpp"

#include <SAMRAI/hier/BlockId.h>
#include <SAMRAI/hier/Box.h>
#include <SAMRAI/hier/Index.h>
#include <SAMRAI/hier/IntVector.h>
#include <SAMRAI/tbox/Dimension.h>
#include <SAMRAI/tbox/SAMRAIManager.h>
#include <SAMRAI/tbox/SAMRAI_MPI.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <type_traits>
#include <vector>


using namespace PHARE::core;
using namespace PHARE::amr;

namespace
{
template<std::size_t dim>
inline constexpr PHARE::SimOpts simOptions{
    .dimension           = dim,
    .interp_order        = 1,
    .reconstruction_type = PHARE::MHDOpts::ReconstructionType::Constant,
    .slope_limiter_type  = PHARE::MHDOpts::SlopeLimiterType::None,
    .riemann_solver_type = PHARE::MHDOpts::RiemannSolverType::Rusanov};

template<std::size_t dim>
inline constexpr PHARE::MHDFieldOptions<simOptions<dim>> fieldOptions{};

template<std::size_t dim>
using Layout_t = GridLayout<PHARE::MHDOptions<fieldOptions<dim>>{}>;

template<std::size_t dim>
using Grid_t = Grid<NdArrayVector<dim, double>, MHDQuantity::Scalar>;

template<std::size_t dim>
using Point_t = Point<int, dim>;

template<std::size_t dim>
using IBox = PHARE::core::Box<int, dim>;

template<std::size_t dim>
using Refiner_t = MHDInternalEnergyRefiner<Layout_t<dim>, Grid_t<dim>>;

constexpr double untouched = 7.;

template<std::size_t dim>
constexpr int nCoarse = dim == 1 ? 24 : (dim == 2 ? 12 : 8);

template<std::size_t dim>
IBox<dim> cube(int lo, int up)
{
    Point_t<dim> l, u;
    for (std::size_t d = 0; d < dim; ++d)
    {
        l[d] = lo;
        u[d] = up;
    }
    return {l, u};
}

template<std::size_t dim>
SAMRAI::hier::Box samraiBox(IBox<dim> const& box)
{
    SAMRAI::tbox::Dimension d{static_cast<unsigned short>(dim)};
    SAMRAI::hier::Index lo{d, 0}, up{d, 0};
    for (std::size_t k = 0; k < dim; ++k)
    {
        lo(k) = box.lower[k];
        up(k) = box.upper[k];
    }
    return SAMRAI::hier::Box{lo, up, SAMRAI::hier::BlockId{0}};
}

template<std::size_t dim>
auto ratio2()
{
    return SAMRAI::hier::IntVector{SAMRAI::tbox::Dimension{static_cast<unsigned short>(dim)}, 2};
}

// shape of a field on `nCells` cells per direction, primal along `primalDirection` (none if it
// is not a simulated direction)
template<std::size_t dim>
std::array<std::uint32_t, dim> shapeOf(int nCells, std::size_t primalDirection)
{
    std::array<std::uint32_t, dim> shape{};
    for (std::size_t d = 0; d < dim; ++d)
        shape[d] = static_cast<std::uint32_t>(nCells + (d == primalDirection ? 1 : 0));
    return shape;
}

// density, momentum, face-centred magnetic field and total energy on cells 0 .. nCells-1
template<std::size_t dim>
struct State
{
    explicit State(int nCells_)
        : nCells{nCells_}
    {
    }

    int nCells;
    Grid_t<dim> rho{"rho", MHDQuantity::Scalar::rho, shapeOf<dim>(nCells, dim)};
    std::array<Grid_t<dim>, 3> rhoV{
        Grid_t<dim>{"rhoVx", MHDQuantity::Scalar::rhoVx, shapeOf<dim>(nCells, dim)},
        Grid_t<dim>{"rhoVy", MHDQuantity::Scalar::rhoVy, shapeOf<dim>(nCells, dim)},
        Grid_t<dim>{"rhoVz", MHDQuantity::Scalar::rhoVz, shapeOf<dim>(nCells, dim)}};
    std::array<Grid_t<dim>, 3> B{
        Grid_t<dim>{"Bx", MHDQuantity::Scalar::B1x, shapeOf<dim>(nCells, 0)},
        Grid_t<dim>{"By", MHDQuantity::Scalar::B1y, shapeOf<dim>(nCells, 1)},
        Grid_t<dim>{"Bz", MHDQuantity::Scalar::B1z, shapeOf<dim>(nCells, 2)}};
    Grid_t<dim> Etot{"Etot", MHDQuantity::Scalar::Etot1, shapeOf<dim>(nCells, dim)};

    typename Refiner_t<dim>::Fields fields() const
    {
        return {.rho  = rho,
                .rhoV = {std::addressof(rhoV[0]), std::addressof(rhoV[1]), std::addressof(rhoV[2])},
                .B    = {std::addressof(B[0]), std::addressof(B[1]), std::addressof(B[2])}};
    }

    // B projected to the cell centre, written out: the mean of the two faces along the
    // component's own direction when it is simulated
    double centredB(std::size_t c, Point_t<dim> const& cell) const
    {
        if (c >= dim)
            return B[c](cell);
        auto next = cell;
        next[c] += 1;
        return 0.5 * (B[c](cell) + B[c](next));
    }

    double nonThermal(Point_t<dim> const& cell) const
    {
        double m2 = 0., b2 = 0.;
        for (std::size_t c = 0; c < 3; ++c)
        {
            m2 += rhoV[c](cell) * rhoV[c](cell);
            b2 += centredB(c, cell) * centredB(c, cell);
        }
        return 0.5 * m2 / rho(cell) + 0.5 * b2;
    }

    IBox<dim> cells() const { return cube<dim>(0, nCells - 1); }
};

// random density and momentum, and a magnetic field with a jump of height `jump` across the
// middle of direction 0
template<std::size_t dim>
void randomize(State<dim>& state, unsigned seed, double jump)
{
    std::mt19937 gen{seed};
    std::uniform_real_distribution<double> positive{0.5, 2.}, any{-1., 1.};
    for (auto& v : state.rho)
        v = positive(gen);
    for (auto& component : state.rhoV)
        for (auto& v : component)
            v = any(gen);
    for (std::size_t c = 0; c < 3; ++c)
        for_each_point(cube<dim>(0, state.nCells - 1), [&](auto const& p) {
            Point_t<dim> const cell{p};
            state.B[c](cell) = any(gen) + (cell[0] >= state.nCells / 2 ? jump : 0.);
        });
    // the last face layer of each face-centred component
    for (std::size_t c = 0; c < dim; ++c)
    {
        auto last     = cube<dim>(0, state.nCells - 1);
        last.lower[c] = last.upper[c] = state.nCells;
        for_each_point(last, [&](auto const& p) { state.B[c](Point_t<dim>{p}) = any(gen) + jump; });
    }
}

// total energy from an internal energy given per cell
template<std::size_t dim>
void setEtot(State<dim>& state, auto const& internalEnergy)
{
    for_each_point(state.cells(), [&](auto const& p) {
        Point_t<dim> const cell{p};
        state.Etot(cell) = internalEnergy(cell) + state.nonThermal(cell);
    });
}

template<std::size_t dim>
auto allDual()
{
    std::array<QtyCentering, dim> c;
    c.fill(QtyCentering::dual);
    return c;
}

// fine region whose anchors are the coarse cells 2 .. n-3: the kernel's stencil stays inside
template<std::size_t dim>
IBox<dim> interiorFineRegion()
{
    return cube<dim>(4, 2 * (nCoarse<dim> - 3) + 1);
}

template<std::size_t dim>
using Rebuild = Refiner_t<dim>::Rebuild;

template<std::size_t dim>
Refiner_t<dim> refinerOf(RefinementLimiter const& limiter,
                         Rebuild<dim> const rebuild = Rebuild<dim>::everywhere)
{
    return Refiner_t<dim>{
        makeRefineKernel<Layout_t<dim>, Grid_t<dim>>(FieldRefinementOrder::Linear, limiter),
        rebuild};
}

// coarse internal energy: small, positive, with a sharp minimum line
template<std::size_t dim>
double coarseInternalEnergy(Point_t<dim> const& cell)
{
    return cell[0] == nCoarse<dim> / 2 ? 1e-3 : 0.05 + 0.01 * (cell[0] % 3);
}

template<std::size_t dim, typename Rule>
void expectFineEnergyFromTheRefinedInternalEnergy(RefinementLimiter const& limiter)
{
    State<dim> coarse{nCoarse<dim>}, fine{2 * nCoarse<dim>};
    randomize(coarse, 3 + dim, 4.);
    randomize(fine, 17 + dim, 4.);
    setEtot(coarse, coarseInternalEnergy<dim>);
    for (auto& v : fine.Etot)
        v = untouched;

    auto const region = interiorFineRegion<dim>();
    refinerOf<dim>(limiter)(coarse.fields(), coarse.Etot, fine.fields(), fine.Etot,
                            samraiBox(region), samraiBox(fine.cells()), samraiBox(coarse.cells()),
                            ratio2<dim>());

    auto const refined = PHARE::amr::detail::SweepFill<dim, 2, Rule>::refineRegion(
        coarseInternalEnergy<dim>, region, allDual<dim>(), limiter.param());

    double worst        = 0.;
    std::size_t changed = 0, nonPositive = 0, nonFinite = 0;
    for_each_point(fine.cells(), [&](auto const& p) {
        Point_t<dim> const cell{p};
        if (!isIn(cell, region))
        {
            changed += fine.Etot(cell) != untouched;
            return;
        }
        auto const internal = fine.Etot(cell) - fine.nonThermal(cell);
        nonFinite += !std::isfinite(internal);
        worst = std::max(worst, std::abs(internal - refined(cell)));
        nonPositive += !(refined(cell) > 0.);
    });
    EXPECT_EQ(changed, 0u) << "dim " << dim;
    EXPECT_EQ(nonFinite, 0u) << "dim " << dim;
    EXPECT_EQ(nonPositive, 0u) << "dim " << dim;
    EXPECT_LE(worst, 1e-13) << "dim " << dim;
}

template<typename Dim>
struct InternalEnergyRefinerDim : public ::testing::Test
{
};
using Dimensions = ::testing::Types<std::integral_constant<std::size_t, 1>,
                                    std::integral_constant<std::size_t, 2>,
                                    std::integral_constant<std::size_t, 3>>;
TYPED_TEST_SUITE(InternalEnergyRefinerDim, Dimensions);
} // namespace


// whatever the fine density, momentum and magnetic field, the fine internal energy is the limited
// refinement of the coarse one: positive although the magnetic energy jumps by a hundred times it
TYPED_TEST(InternalEnergyRefinerDim, fineInternalEnergyIsTheMinModRefinementOfTheCoarseOne)
{
    expectFineEnergyFromTheRefinedInternalEnergy<TypeParam::value, refinement::MinModRule>(
        RefinementLimiter{FieldRefinementLimiter::MinMod});
}


TYPED_TEST(InternalEnergyRefinerDim, fineInternalEnergyIsTheMCGateRefinementOfTheCoarseOne)
{
    expectFineEnergyFromTheRefinedInternalEnergy<TypeParam::value, refinement::MCGateRule>(
        RefinementLimiter{FieldRefinementLimiter::MCGate});
}


// fine cells given an internal energy that is negative, zero or positive: only the first two are
// rebuilt, the others keep their total energy bit for bit
TYPED_TEST(InternalEnergyRefinerDim, rebuildsOnlyTheCellsWithoutAPositivePressure)
{
    constexpr std::size_t dim = TypeParam::value;
    RefinementLimiter const limiter{FieldRefinementLimiter::MinMod};

    State<dim> coarse{nCoarse<dim>}, fine{2 * nCoarse<dim>};
    randomize(coarse, 5 + dim, 4.);
    randomize(fine, 29 + dim, 4.);
    setEtot(coarse, coarseInternalEnergy<dim>);

    auto const given = [](Point_t<dim> const& cell) {
        int sum = 0;
        for (std::size_t d = 0; d < dim; ++d)
            sum += cell[d] * static_cast<int>(d + 1);
        return sum % 5 == 0 ? -0.01 : (sum % 5 == 1 ? 0. : 0.02);
    };
    setEtot(fine, given);
    // the internal energy the refiner sees, with its own round-off
    auto const seen
        = [&](Point_t<dim> const& cell) { return fine.Etot(cell) - fine.nonThermal(cell); };

    State<dim> before{2 * nCoarse<dim>};
    for_each_point(fine.cells(), [&](auto const& p) {
        before.Etot(Point_t<dim>{p}) = fine.Etot(Point_t<dim>{p});
    });
    std::vector<Point_t<dim>> positive, others;
    auto const region = interiorFineRegion<dim>();
    for_each_point(region, [&](auto const& p) {
        (seen(Point_t<dim>{p}) > 0. ? positive : others).push_back(Point_t<dim>{p});
    });
    ASSERT_FALSE(positive.empty());
    ASSERT_FALSE(others.empty());

    refinerOf<dim>(limiter, Rebuild<dim>::nonPositivePressure)(
        coarse.fields(), coarse.Etot, fine.fields(), fine.Etot, samraiBox(region),
        samraiBox(fine.cells()), samraiBox(coarse.cells()), ratio2<dim>());

    auto const refined
        = PHARE::amr::detail::SweepFill<dim, 2, refinement::MinModRule>::refineRegion(
            coarseInternalEnergy<dim>, region, allDual<dim>(), limiter.param());

    std::size_t changed = 0;
    for_each_point(fine.cells(), [&](auto const& p) {
        Point_t<dim> const cell{p};
        if (!isIn(cell, region))
            changed += fine.Etot(cell) != before.Etot(cell);
    });
    for (auto const& cell : positive)
        changed += fine.Etot(cell) != before.Etot(cell);
    EXPECT_EQ(changed, 0u) << "dim " << dim;

    double worst          = 0.;
    std::size_t nonFinite = 0;
    for (auto const& cell : others)
    {
        auto const internal = fine.Etot(cell) - fine.nonThermal(cell);
        nonFinite += !std::isfinite(internal);
        worst = std::max(worst, std::abs(internal - refined(cell)));
    }
    EXPECT_EQ(nonFinite, 0u) << "dim " << dim;
    EXPECT_LE(worst, 1e-13) << "dim " << dim;
}


// with a positive pressure everywhere nothing is refined: the coarse data is not even read
TEST(InternalEnergyRefiner, leavesAPositivePressureUntouched)
{
    constexpr std::size_t dim = 2;
    State<dim> coarse{nCoarse<dim>}, fine{2 * nCoarse<dim>};
    randomize(fine, 41, 4.);
    setEtot(fine, [](Point_t<dim> const&) { return 0.02; });
    for (auto& v : coarse.Etot)
        v = std::numeric_limits<double>::quiet_NaN();

    State<dim> before{2 * nCoarse<dim>};
    for_each_point(fine.cells(), [&](auto const& p) {
        before.Etot(Point_t<dim>{p}) = fine.Etot(Point_t<dim>{p});
    });

    refinerOf<dim>(RefinementLimiter{FieldRefinementLimiter::MinMod},
                   Rebuild<dim>::nonPositivePressure)(
        coarse.fields(), coarse.Etot, fine.fields(), fine.Etot,
        samraiBox(interiorFineRegion<dim>()), samraiBox(fine.cells()), samraiBox(coarse.cells()),
        ratio2<dim>());

    std::size_t changed = 0;
    for_each_point(fine.cells(), [&](auto const& p) {
        changed += fine.Etot(Point_t<dim>{p}) != before.Etot(Point_t<dim>{p});
    });
    EXPECT_EQ(changed, 0u);
}


TEST(InternalEnergyRefiner, readsTheStencilWidthOfItsKernel)
{
    EXPECT_EQ(refinerOf<2>(RefinementLimiter{FieldRefinementLimiter::MinMod}).coarseStencilWidth(),
              refinement::MinModRule::width);
}


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);

    SAMRAI::tbox::SAMRAI_MPI::init(&argc, &argv);
    SAMRAI::tbox::SAMRAIManager::initialize();
    SAMRAI::tbox::SAMRAIManager::startup();

    int testResult = RUN_ALL_TESTS();

    SAMRAI::tbox::SAMRAIManager::shutdown();
    SAMRAI::tbox::SAMRAIManager::finalize();
    SAMRAI::tbox::SAMRAI_MPI::finalize();

    return testResult;
}
