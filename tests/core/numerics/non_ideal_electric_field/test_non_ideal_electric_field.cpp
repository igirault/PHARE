#include "core/data/field/zero_field.hpp"
#include "core/data/grid/gridlayoutdefs.hpp"
#include "core/models/options/mhd_options_def.hpp"
#include "core/models/quantities/mhd_quantities.hpp"
#include "core/numerics/ampere/ampere.hpp"
#include "core/numerics/constrained_transport/hall_cutoff.hpp"
#include "core/numerics/constrained_transport/non_ideal_electric_field.hpp"
#include "core/numerics/differential_operators.hpp"
#include "core/numerics/ohm/ohm.hpp"
#include "core/utilities/box/box.hpp"
#include "core/utilities/box/box_spans.hpp"
#include "core/utilities/index/index.hpp"
#include "core/utilities/point/point.hpp"
#include "phare_core.hpp"

#include "simulator/simulator_def.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace PHARE::core
{

template<std::size_t dim>
struct MHDParam
{
    static constexpr SimOpts opts{dim,
                                  0,
                                  0,
                                  MHDOpts::ReconstructionType::Constant,
                                  MHDOpts::SlopeLimiterType::None,
                                  MHDOpts::RiemannSolverType::Rusanov};
    using Model = PHARE_Types<opts>::MHD;
};

constexpr std::array<double, 3> meshSizes{0.1, 0.2, 0.3};
constexpr std::array<std::uint32_t, 3> cellCounts{20, 14, 10};

template<std::size_t dim, typename T>
std::array<T, dim> leading(std::array<T, 3> const& values)
{
    std::array<T, dim> out;
    std::copy_n(values.begin(), dim, out.begin());
    return out;
}

template<typename Model>
struct OwnedField
{
    template<typename Layout, typename Qty>
    OwnedField(Layout const& layout, Qty qty)
        : grid{"f", layout, qty, std::numeric_limits<double>::quiet_NaN()}
        , field{"f", qty}
    {
        field.setBuffer(&grid);
    }

    OwnedField(OwnedField const&)            = delete;
    OwnedField& operator=(OwnedField const&) = delete;

    Model::Grid_t grid;
    Model::Field_t field;
};

template<typename Model>
struct OwnedVecField
{
    template<typename Layout, typename Qty>
    OwnedVecField(Layout const& layout, Qty qty)
        : view{"v", qty}
        , grids{makeGrid(layout, 0), makeGrid(layout, 1), makeGrid(layout, 2)}
    {
        view.setBuffer(&grids);
    }

    OwnedVecField(OwnedVecField const&)            = delete;
    OwnedVecField& operator=(OwnedVecField const&) = delete;

    Model::VecField_t view;
    std::array<typename Model::Grid_t, 3> grids;

private:
    template<typename Layout>
    auto makeGrid(Layout const& layout, std::size_t i) const
    {
        return typename Model::Grid_t{view[i].name(), layout, view[i].physicalQuantity(),
                                      std::numeric_limits<double>::quiet_NaN()};
    }
};

template<typename Layout>
using Centering_t = std::array<QtyCentering, Layout::dimension>;

template<typename Layout>
using Box_t = Box<std::size_t, Layout::dimension>;

template<typename Layout>
Box_t<Layout> ghostBox(Layout const& layout, Centering_t<Layout> const& centering)
{
    Box_t<Layout> box;
    for (std::size_t d = 0; d < Layout::dimension; ++d)
    {
        box.lower[d] = layout.ghostStartIndex(centering[d], static_cast<Direction>(d));
        box.upper[d] = layout.ghostEndIndex(centering[d], static_cast<Direction>(d));
    }
    return box;
}

template<typename Layout>
Box_t<Layout> physicalBox(Layout const& layout, Centering_t<Layout> const& centering)
{
    Box_t<Layout> box;
    for (std::size_t d = 0; d < Layout::dimension; ++d)
    {
        box.lower[d] = layout.physicalStartIndex(centering[d], static_cast<Direction>(d));
        box.upper[d] = layout.physicalEndIndex(centering[d], static_cast<Direction>(d));
    }
    return box;
}

template<typename Layout>
Box_t<Layout> periodicBox(Layout const& layout, Centering_t<Layout> const& centering)
{
    auto box = physicalBox(layout, centering);
    for (std::size_t d = 0; d < Layout::dimension; ++d)
        if (centering[d] == QtyCentering::primal)
            --box.upper[d];
    return box;
}

template<typename Layout>
std::array<double, 3> coordinates(Layout const& layout, Centering_t<Layout> const& centering,
                                  MeshIndex<Layout::dimension> const& idx)
{
    auto const& dl = layout.meshSize();
    std::array<double, 3> x{0., 0., 0.};
    for (std::size_t d = 0; d < Layout::dimension; ++d)
    {
        auto const start = layout.physicalStartIndex(centering[d], static_cast<Direction>(d));
        auto const shift = centering[d] == QtyCentering::dual ? dl[d] / 2 : 0.;
        x[d]             = layout.origin()[d]
               + (static_cast<double>(idx[d]) - static_cast<double>(start)) * dl[d] + shift;
    }
    return x;
}

template<typename Layout, typename Field, typename Fn>
void fill(Layout const& layout, Field& field, Fn const& fn)
{
    auto const centering = layout.centering(field);
    for_each_point(ghostBox(layout, centering),
                   [&](auto const& idx) { field(idx) = fn(coordinates(layout, centering, idx)); });
}

template<typename VecField>
struct NonIdealState
{
    VecField& e;
    auto& E() { return e; }
    auto const& E() const { return e; }
};

template<typename VecField, typename Field>
struct MHDView
{
    VecField& J;
    VecField& B1;
    Field& rho;
};


template<typename Model>
struct NonIdealSetup
{
    using Layout                     = Model::GridLayout_t;
    static constexpr std::size_t dim = Layout::dimension;

    explicit NonIdealSetup(Layout const& layout_)
        : layout{layout_}
    {
    }

    Layout layout;

    OwnedVecField<Model> J{layout, MHDQuantity::Vector::J};
    OwnedVecField<Model> B{layout, MHDQuantity::Vector::B};
    OwnedVecField<Model> B0{layout, MHDQuantity::Vector::B};
    OwnedVecField<Model> E{layout, MHDQuantity::Vector::E};
    OwnedField<Model> rho{layout, MHDQuantity::Scalar::rho};

    void compute(NonIdealInfo const& info, auto const& B0_, HallCutoff<dim> const& cutoff = {})
    {
        NonIdealState<typename Model::VecField_t> state{E.view};
        MHDView<typename Model::VecField_t, typename Model::Field_t> mhd{J.view, B.view, rho.field};
        NonIdealElectricField<Layout>{info, layout, cutoff}(state, mhd, B0_);
    }

    void compute(NonIdealInfo const& info)
    {
        compute(info, ZeroVecField<typename Model::VecField_t>{MHDQuantity::Vector::B});
    }

    void fillNonUniform()
    {
        for (std::size_t c = 0; c < 3; ++c)
        {
            fill(layout, J.view[c], [&](auto const& x) {
                return std::sin(1.3 * x[0] + 0.7 * c + 0.4 * x[1] - 0.2 * x[2]);
            });
            fill(layout, B.view[c], [&](auto const& x) {
                return 0.5 + 0.3 * c + 0.2 * std::sin(0.9 * x[0] - 0.5 * x[1] + 0.8 * x[2] + c);
            });
        }
        fill(layout, rho.field, [](auto const& x) {
            return 1.5 + 0.5 * std::sin(0.6 * x[0] + 1.1 * x[1] - 0.7 * x[2]);
        });
    }

    void fillB0()
    {
        for (std::size_t c = 0; c < 3; ++c)
            fill(layout, B0.view[c], [&](auto const& x) {
                return 0.7 - 0.2 * c + 0.3 * std::cos(0.5 * x[0] + 0.9 * x[1] - 0.4 * x[2]);
            });
    }

    void fillE(double const value)
    {
        for (std::size_t c = 0; c < 3; ++c)
            fill(layout, E.view[c], [&](auto const&) { return value; });
    }

    std::array<std::vector<double>, 3> copyE() const
    {
        std::array<std::vector<double>, 3> out;
        for (std::size_t c = 0; c < 3; ++c)
            out[c].assign(E.grids[c].data(), E.grids[c].data() + E.grids[c].size());
        return out;
    }
};


template<typename Param>
struct NonIdealElectricFieldTest : public ::testing::Test,
                                   public NonIdealSetup<typename Param::Model>
{
    using Model                      = Param::Model;
    using Layout                     = Model::GridLayout_t;
    static constexpr std::size_t dim = Layout::dimension;

    NonIdealElectricFieldTest()
        : NonIdealSetup<Model>{
              Layout{leading<dim>(meshSizes), leading<dim>(cellCounts), Point<double, dim>{}}}
    {
    }
};

using NonIdealParams = ::testing::Types<MHDParam<1>, MHDParam<2>, MHDParam<3>>;

TYPED_TEST_SUITE(NonIdealElectricFieldTest, NonIdealParams);


double affine(std::array<double, 3> const& x, double a, double bx, double by, double bz)
{
    return a + bx * x[0] + by * x[1] + bz * x[2];
}


TYPED_TEST(NonIdealElectricFieldTest, resistiveOnlyIsEtaJ)
{
    auto const& layout = this->layout;
    double const eta   = 0.3;

    for (std::size_t c = 0; c < 3; ++c)
    {
        fill(layout, this->J.view[c],
             [&](auto const& x) { return affine(x, 0.4 + c, 0.7, -0.2 * c, 0.3); });
        fill(layout, this->B.view[c],
             [&](auto const& x) { return affine(x, 1. + c, 0.1, 0., 0.); });
    }
    fill(layout, this->rho.field, [&](auto const& x) { return affine(x, 2., 0.1, 0.2, -0.1); });

    this->compute(NonIdealInfo{{eta, 0.0, HyperMode::constant}, false});

    for (std::size_t c = 0; c < 3; ++c)
    {
        auto const& Ec = this->E.view[c];
        auto const& Jc = this->J.view[c];
        for_each_point(physicalBox(layout, layout.centering(Ec)),
                       [&](auto const& idx) { EXPECT_DOUBLE_EQ(Ec(idx), eta * Jc(idx)); });
    }
}


TYPED_TEST(NonIdealElectricFieldTest, hallIsJcrossBoverRhoAtEdges)
{
    auto const& layout = this->layout;

    auto j = [](std::size_t c, auto const& x) { return affine(x, 0.4 + c, 0.7, -0.2 * c, 0.3); };
    auto b = [](std::size_t c, auto const&) { return 0.3 + 0.5 * c; };
    auto r = [](auto const&) { return 2.; };

    for (std::size_t c = 0; c < 3; ++c)
    {
        fill(layout, this->J.view[c], [&](auto const& x) { return j(c, x); });
        fill(layout, this->B.view[c], [&](auto const& x) { return b(c, x); });
    }
    fill(layout, this->rho.field, r);

    this->compute(NonIdealInfo{{0.0, 0.0, HyperMode::constant}, true});

    for (std::size_t c = 0; c < 3; ++c)
    {
        auto const a          = (c + 1) % 3;
        auto const bb         = (c + 2) % 3;
        auto const& Ec        = this->E.view[c];
        auto const ecentering = layout.centering(Ec);
        for_each_point(physicalBox(layout, ecentering), [&](auto const& idx) {
            auto const x        = coordinates(layout, ecentering, idx);
            auto const expected = (j(a, x) * b(bb, x) - j(bb, x) * b(a, x)) / r(x);
            EXPECT_NEAR(Ec(idx), expected, 1e-12);
        });
    }
}


TYPED_TEST(NonIdealElectricFieldTest, hallDoesNoWork)
{
    static constexpr auto dim = TestFixture::dim;
    auto const& layout        = this->layout;
    auto const& dl            = layout.meshSize();

    auto bump = [&](auto const& x) {
        double w = 1.;
        for (std::size_t d = 0; d < dim; ++d)
        {
            double const margin = 3. * dl[d];
            double const length = cellCounts[d] * dl[d] - 2. * margin;
            double const u      = (x[d] - margin) / length;
            w *= (u <= 0. or u >= 1.) ? 0. : std::pow(std::sin(M_PI * u), 2);
        }
        return w;
    };

    for (std::size_t c = 0; c < 3; ++c)
    {
        fill(layout, this->J.view[c], [&](auto const& x) {
            return bump(x) * std::sin(1.3 * x[0] + 0.7 * c + 0.4 * x[1] - 0.2 * x[2]);
        });
        fill(layout, this->B.view[c], [&](auto const& x) {
            return 0.5 + 0.3 * c + 0.2 * std::sin(0.9 * x[0] - 0.5 * x[1] + 0.8 * x[2] + c);
        });
    }
    fill(layout, this->rho.field,
         [](auto const& x) { return 1.5 + 0.5 * std::sin(0.6 * x[0] + 1.1 * x[1] - 0.7 * x[2]); });

    this->compute(NonIdealInfo{{0.0, 0.0, HyperMode::constant}, true});

    double work = 0., absWork = 0.;
    for (std::size_t c = 0; c < 3; ++c)
    {
        auto const& Ec = this->E.view[c];
        auto const& Jc = this->J.view[c];
        for_each_point(physicalBox(layout, layout.centering(Ec)), [&](auto const& idx) {
            work += Jc(idx) * Ec(idx);
            absWork += std::abs(Jc(idx) * Ec(idx));
        });
    }
    EXPECT_GT(absWork, 1e-3);
    EXPECT_LT(std::abs(work) / absWork, 1e-13);
}


TYPED_TEST(NonIdealElectricFieldTest, hallDoesNoWorkOnAPeriodicDomain)
{
    auto const& layout = this->layout;
    auto const& dl     = layout.meshSize();

    std::array<double, 3> k{};
    for (std::size_t d = 0; d < TestFixture::dim; ++d)
        k[d] = 2. * M_PI / (cellCounts[d] * dl[d]);
    auto wave = [&](auto const& x, int m0, int m1, int m2, double phase) {
        return std::sin(m0 * k[0] * x[0] + m1 * k[1] * x[1] + m2 * k[2] * x[2] + phase);
    };

    for (std::size_t c = 0; c < 3; ++c)
    {
        int const ic = static_cast<int>(c);
        fill(layout, this->J.view[c],
             [&](auto const& x) { return wave(x, 1 + ic, 2, 1 + ic % 2, 0.7 * ic); });
        fill(layout, this->B.view[c],
             [&](auto const& x) { return 0.5 + 0.3 * ic + 0.2 * wave(x, 2, 1 + ic, 1, 1. * ic); });
    }
    fill(layout, this->rho.field, [&](auto const& x) { return 1.5 + 0.5 * wave(x, 1, 1, 2, 0.); });

    this->compute(NonIdealInfo{{0.0, 0.0, HyperMode::constant}, true});

    double work = 0., absWork = 0.;
    for (std::size_t c = 0; c < 3; ++c)
    {
        auto const& Ec = this->E.view[c];
        auto const& Jc = this->J.view[c];
        for_each_point(periodicBox(layout, layout.centering(Ec)), [&](auto const& idx) {
            work += Jc(idx) * Ec(idx);
            absWork += std::abs(Jc(idx) * Ec(idx));
        });
    }
    EXPECT_GT(absWork, 1e-3);
    EXPECT_LT(std::abs(work) / absWork, 1e-13);
}




template<typename Layout, auto srcJ, auto face, typename JField, typename B1Field, typename B0Field,
         typename RhoField>
struct ReferenceFaceProduct
{
    using type                      = double;
    constexpr static auto dimension = Layout::dimension;

    double operator()(MeshIndex<dimension> const& p) const
    {
        return Layout::template project<srcJ, face>(j, p) * (b1(p) + b0(p))
               / Layout::template project<MHDQuantity::Scalar::rho, face>(rho, p);
    }

    JField const& j;
    B1Field const& b1;
    B0Field const& b0;
    RhoField const& rho;
};

template<typename Layout, auto dst, auto srcJ, auto face>
double reference_pair(auto const& Ja, auto const& B1b, auto const& B0b, auto const& rho,
                      MeshIndex<Layout::dimension> const& idx)
{
    ReferenceFaceProduct<Layout, srcJ, face, std::decay_t<decltype(Ja)>,
                         std::decay_t<decltype(B1b)>, std::decay_t<decltype(B0b)>,
                         std::decay_t<decltype(rho)>> const product{Ja, B1b, B0b, rho};
    return project<Layout::centering(face), Layout::centering(dst)>(product, idx);
}

template<typename Layout, auto component>
double reference_hall(auto const& J, auto const& B1, auto const& B0, auto const& rho,
                      MeshIndex<Layout::dimension> const& idx)
{
    using Scalar = MHDQuantity::Scalar;
    auto const X = Component::X, Y = Component::Y, Z = Component::Z;

    if constexpr (component == Component::X)
        return reference_pair<Layout, Scalar::Ex, Scalar::Jy, Scalar::Bz>(J(Y), B1(Z), B0(Z), rho,
                                                                          idx)
               - reference_pair<Layout, Scalar::Ex, Scalar::Jz, Scalar::By>(J(Z), B1(Y), B0(Y), rho,
                                                                            idx);
    else if constexpr (component == Component::Y)
        return reference_pair<Layout, Scalar::Ey, Scalar::Jz, Scalar::Bx>(J(Z), B1(X), B0(X), rho,
                                                                          idx)
               - reference_pair<Layout, Scalar::Ey, Scalar::Jx, Scalar::Bz>(J(X), B1(Z), B0(Z), rho,
                                                                            idx);
    else
        return reference_pair<Layout, Scalar::Ez, Scalar::Jx, Scalar::By>(J(X), B1(Y), B0(Y), rho,
                                                                          idx)
               - reference_pair<Layout, Scalar::Ez, Scalar::Jy, Scalar::Bx>(J(Y), B1(X), B0(X), rho,
                                                                            idx);
}


TYPED_TEST(NonIdealElectricFieldTest, hallLineKernelMatchesPerIndexReference)
{
    using Layout       = TestFixture::Layout;
    auto const& layout = this->layout;
    this->fillNonUniform();
    this->fillB0();
    auto const& B0 = this->B0;

    this->compute(NonIdealInfo{{0.0, 0.0, HyperMode::constant}, true}, B0.view);

    std::size_t checked = 0;
    for_N<3>([&](auto i) {
        constexpr auto component = static_cast<Component>(i());
        auto const& Ec           = this->E.view(component);
        for_each_point(physicalBox(layout, layout.centering(Ec)), [&](auto const& idx) {
            auto const ref = reference_hall<Layout, component>(this->J.view, this->B.view, B0.view,
                                                               this->rho.field, idx);
            EXPECT_NEAR(Ec(idx), ref, 1e-13 * std::max(1.0, std::abs(ref)));
            ++checked;
        });
    });
    EXPECT_GT(checked, 0u);
}


template<typename Layout, typename Field>
double maxAbsOn(Layout const& layout, Field const& f)
{
    double m = 0.;
    for_each_point(physicalBox(layout, layout.centering(f)), [&](auto const& idx) {
        EXPECT_TRUE(std::isfinite(f(idx)));
        m = std::max(m, std::abs(f(idx)));
    });
    return m;
}


TYPED_TEST(NonIdealElectricFieldTest, hallCurlVanishesForB0PerpK)
{
    static constexpr auto dim = TestFixture::dim;
    if constexpr (dim >= 2)
    {
        auto const& layout = this->layout;
        auto const& dl     = layout.meshSize();
        double const ky    = 2. * M_PI * 3. / (cellCounts[1] * dl[1]);
        double const amp   = 1e-3;

        std::size_t const along = dim == 2 ? 2 : 0;
        for (std::size_t c = 0; c < 3; ++c)
            fill(layout, this->B.view[c], [&](auto const& x) {
                if (c != along)
                    return 0.;
                if constexpr (dim == 2)
                {
                    double const kx = 2. * M_PI * 2. / (cellCounts[0] * dl[0]);
                    return 1. + amp * std::cos(kx * x[0] + ky * x[1]);
                }
                else
                {
                    double const kz = 2. * M_PI * 2. / (cellCounts[2] * dl[2]);
                    return 1. + amp * std::cos(ky * x[1] + kz * x[2]);
                }
            });
        fill(layout, this->rho.field, [](auto const&) { return 1.; });
        for (std::size_t c = 0; c < 3; ++c)
            fill(layout, this->J.view[c], [](auto const&) { return 0.; });

        Ampere<typename TestFixture::Layout>{layout}(this->B.view, this->J.view);
        for (std::size_t c = 0; c < 3; ++c)
            fill(layout, this->B.view[c], [&](auto const&) { return c == along ? 1. : 0.; });
        this->compute(NonIdealInfo{{0.0, 0.0, HyperMode::constant}, true});

        double maxE = 0.;
        for (std::size_t c = 0; c < 3; ++c)
            maxE = std::max(maxE, maxAbsOn(layout, this->E.view[c]));
        EXPECT_GT(maxE, 1e-5);

        auto const curlE = curl(layout, this->E.view);
        double maxCurl   = 0.;
        auto check       = [&](auto const& component, auto const& Bc) {
            for_each_point(physicalBox(layout, layout.centering(Bc)), [&](auto const& idx) {
                EXPECT_TRUE(std::isfinite(component(idx)));
                maxCurl = std::max(maxCurl, std::abs(component(idx)));
            });
        };
        if constexpr (dim == 2)
            check(curlE.z, this->B.view[2]);
        else
            check(curlE.x, this->B.view[0]);
        EXPECT_LT(maxCurl, 1e-12);
    }
}


TYPED_TEST(NonIdealElectricFieldTest, hallFlagOffGivesNoHallTerm)
{
    auto const& layout = this->layout;
    this->fillNonUniform();
    this->fillE(7.);

    this->compute(NonIdealInfo{{0.0, 0.0, HyperMode::constant}, false});

    for (std::size_t c = 0; c < 3; ++c)
    {
        auto& Ec = this->E.view[c];
        layout.evalOnBox(Ec, [&](auto&... args) { EXPECT_EQ(Ec(args...), 0.); });
    }
}


TYPED_TEST(NonIdealElectricFieldTest, activeTermsOverwriteEAndAddUp)
{
    auto const& layout = this->layout;
    this->fillNonUniform();

    double const eta = 0.3, nu = 0.02;
    auto edgeValues = [&](NonIdealInfo const& info) {
        this->fillE(7.);
        this->compute(info);
        std::array<std::vector<double>, 3> values;
        for (std::size_t c = 0; c < 3; ++c)
        {
            auto& Ec = this->E.view[c];
            layout.evalOnBox(Ec, [&](auto&... args) { values[c].push_back(Ec(args...)); });
        }
        return values;
    };

    auto const resistive = edgeValues(NonIdealInfo{{eta, 0.0, HyperMode::constant}, false});
    auto const hall      = edgeValues(NonIdealInfo{{0.0, 0.0, HyperMode::constant}, true});
    auto const hyperHall = edgeValues(NonIdealInfo{{0.0, nu, HyperMode::constant}, true});

    for (std::size_t flags = 0; flags < 8; ++flags)
    {
        bool const withEta = flags & 1, withNu = flags & 2, withHall = flags & 4;
        if (withNu and !withHall)
            continue;
        auto const combined = edgeValues(
            NonIdealInfo{{withEta ? eta : 0.0, withNu ? nu : 0.0, HyperMode::constant}, withHall});
        for (std::size_t c = 0; c < 3; ++c)
            for (std::size_t i = 0; i < combined[c].size(); ++i)
            {
                double const expected = (withEta ? resistive[c][i] : 0.)
                                        + (withNu ? hyperHall[c][i] - hall[c][i] : 0.)
                                        + (withHall ? hall[c][i] : 0.);
                EXPECT_NEAR(combined[c][i], expected, 1e-12 * (1. + std::abs(expected)))
                    << "flags " << flags << " component " << c << " point " << i;
            }
    }
}


TYPED_TEST(NonIdealElectricFieldTest, nonIdealLeavesPointsOutsideTheBoxUntouched)
{
    auto const& layout = this->layout;
    this->fillNonUniform();
    this->fillE(7.);

    this->compute(NonIdealInfo{{0.01, 0.02, HyperMode::spatial}, true});

    std::size_t untouched = 0;
    for (std::size_t c = 0; c < 3; ++c)
    {
        auto& Ec         = this->E.view[c];
        auto const& grid = this->E.grids[c];
        std::vector<bool> visited(grid.size(), false);
        layout.evalOnBox(Ec, [&](auto&... args) {
            visited[static_cast<std::size_t>(&Ec(args...) - grid.data())] = true;
        });
        for (std::size_t i = 0; i < grid.size(); ++i)
            if (!visited[i])
            {
                EXPECT_EQ(grid.data()[i], 7.);
                ++untouched;
            }
    }
    EXPECT_GT(untouched, 0u);
}


template<std::size_t dim>
double distance(std::array<double, 3> const& x, std::array<double, dim> const& center)
{
    double r2 = 0.;
    for (std::size_t d = 0; d < dim; ++d)
        r2 += (x[d] - center[d]) * (x[d] - center[d]);
    return std::sqrt(r2);
}

template<typename Layout>
std::array<double, Layout::dimension> domainMiddle(Layout const& layout)
{
    std::array<double, Layout::dimension> middle;
    for (std::size_t d = 0; d < Layout::dimension; ++d)
        middle[d] = layout.origin()[d] + 0.5 * cellCounts[d] * meshSizes[d];
    return middle;
}

template<std::size_t dim>
double shortestLength()
{
    double length = cellCounts[0] * meshSizes[0];
    for (std::size_t d = 1; d < dim; ++d)
        length = std::min(length, cellCounts[d] * meshSizes[d]);
    return length;
}

template<typename Setup>
void expectEOnBoxBitwiseEqual(Setup const& setup, std::array<std::vector<double>, 3> const& ref)
{
    for (std::size_t c = 0; c < 3; ++c)
    {
        auto const& Ec    = setup.E.view[c];
        auto const* start = setup.E.grids[c].data();
        for_each_point(physicalBox(setup.layout, setup.layout.centering(Ec)), [&](auto const& idx) {
            EXPECT_EQ(Ec(idx), ref[c][static_cast<std::size_t>(&Ec(idx) - start)]);
        });
    }
}

template<typename Setup>
std::array<std::size_t, 3> expectHallScaledByCutoff(Setup& setup,
                                                    HallCutoff<Setup::dim> const& cutoff)
{
    auto const& layout = setup.layout;
    double const eta   = 0.2;
    NonIdealInfo const info{{eta, 0.0, HyperMode::constant}, true};
    setup.fillNonUniform();
    setup.fillB0();
    setup.compute(info, setup.B0.view);
    auto const ref = setup.copyE();
    setup.compute(info, setup.B0.view, cutoff);

    std::array<std::size_t, 3> counts{};
    for (std::size_t c = 0; c < 3; ++c)
    {
        auto const& Ec       = setup.E.view[c];
        auto const& Jc       = setup.J.view[c];
        auto const* start    = setup.E.grids[c].data();
        auto const centering = layout.centering(Ec);
        for_each_point(physicalBox(layout, centering), [&](auto const& idx) {
            auto const x       = coordinates(layout, centering, idx);
            auto const f       = cutoff.factor(distance(x, cutoff.center));
            auto const hallRef = ref[c][static_cast<std::size_t>(&Ec(idx) - start)] - eta * Jc(idx);
            EXPECT_NEAR(Ec(idx) - eta * Jc(idx), f * hallRef,
                        1e-13 * std::max(1.0, std::abs(hallRef)));
            ++counts[f == 0. ? 0 : (f == 1. ? 2 : 1)];
        });
    }
    return counts;
}


TEST(HallCutoffTest, hallCutoffFactorValues)
{
    HallCutoff<3> const step{std::array<double, 3>{}, 1., 0.};
    EXPECT_EQ(step.factor(0.999), 0.);
    EXPECT_EQ(step.factor(1.0), 1.);
    EXPECT_EQ(step.factor(-0.3), 0.);

    HallCutoff<3> const tapered{std::array<double, 3>{}, 1., 0.5};
    EXPECT_EQ(tapered.factor(1.25), 0.5);
    EXPECT_EQ(tapered.factor(0.9), 0.);
    EXPECT_EQ(tapered.factor(1.5), 1.);
    EXPECT_EQ(tapered.factor(2.), 1.);

    for (auto const& cutoff : {step, tapered})
    {
        double previous = cutoff.factor(0.);
        for (int i = 1; i < 1000; ++i)
        {
            double const f = cutoff.factor(3. * i / 999.);
            EXPECT_GE(f, previous);
            previous = f;
        }
    }
}


TEST(HallCutoffTest, stepCutoffRaisesNoFloatingPointException)
{
    double volatile zero = 0.;
    HallCutoff<3> const step{std::array<double, 3>{}, 1., zero};
    EXPECT_EQ(step.inverseTaper, 0.);

    std::vector<double> radii(64);
    for (std::size_t i = 0; i < radii.size(); ++i)
        radii[i] = zero + 2. * static_cast<double>(i) / static_cast<double>(radii.size() - 1);
    std::vector<double> factors(radii.size());

    std::feclearexcept(FE_ALL_EXCEPT);
    for (std::size_t i = 0; i < radii.size(); ++i)
        factors[i] = step.factor(radii[i]);
    EXPECT_FALSE(std::fetestexcept(FE_DIVBYZERO | FE_INVALID));

    for (std::size_t i = 0; i < radii.size(); ++i)
        EXPECT_EQ(factors[i], radii[i] >= 1. ? 1. : 0.);
}


TYPED_TEST(NonIdealElectricFieldTest, hallMaskedByCutoff)
{
    static constexpr auto dim = TestFixture::dim;
    double const radius       = 0.25 * shortestLength<dim>();
    HallCutoff<dim> const cutoff{domainMiddle(this->layout), radius, 0.2 * radius};

    auto const counts = expectHallScaledByCutoff(*this, cutoff);
    EXPECT_GT(counts[0], 0u);
    EXPECT_GT(counts[1], 0u);
    EXPECT_GT(counts[2], 0u);
}


template<typename Layout>
Layout shiftedLayout(int const neighbour = 0)
{
    static constexpr auto dim = Layout::dimension;
    auto origin               = leading<dim>(std::array<double, 3>{1.0, 2.0, 3.0});
    std::array<int, dim> lower, upper;
    for (std::size_t d = 0; d < dim; ++d)
    {
        lower[d] = static_cast<int>(std::lround(origin[d] / meshSizes[d]));
        upper[d] = lower[d] + static_cast<int>(cellCounts[d]) - 1;
    }
    lower[dim - 1] += neighbour * static_cast<int>(cellCounts[dim - 1]);
    upper[dim - 1] += neighbour * static_cast<int>(cellCounts[dim - 1]);
    origin[dim - 1] += neighbour * cellCounts[dim - 1] * meshSizes[dim - 1];
    return Layout{leading<dim>(meshSizes), leading<dim>(cellCounts), Point<double, dim>{origin},
                  Box<int, dim>{lower, upper}};
}


TYPED_TEST(NonIdealElectricFieldTest, hallMaskedByCutoffWithShiftedOrigin)
{
    using Model               = TestFixture::Model;
    using Layout              = TestFixture::Layout;
    static constexpr auto dim = TestFixture::dim;

    NonIdealSetup<Model> setup{shiftedLayout<Layout>()};

    double const radius = 0.25 * shortestLength<dim>();
    HallCutoff<dim> const cutoff{domainMiddle(setup.layout), radius, 0.2 * radius};

    auto const counts = expectHallScaledByCutoff(setup, cutoff);
    EXPECT_GT(counts[0], 0u);
    EXPECT_GT(counts[1], 0u);
    EXPECT_GT(counts[2], 0u);
}


template<typename Layout, typename Field, std::size_t dim>
std::array<std::size_t, 3>
expectLineMatchesNodeCoordinates(Layout const& layout, Field const& field,
                                 HallCutoff<dim> const& cutoff, double const outward)
{
    std::array<std::size_t, 3> counts{};
    layout.evalOnSpans(field, [&](MeshIndex<dim> const& first, std::uint32_t const n) {
        auto const f = cutoff.line(layout, field, first, outward);
        for (std::uint32_t k = 0; k < n; ++k)
        {
            auto idx = first;
            idx[dim - 1] += k;
            auto const x = layout.fieldNodeCoordinates(field, layout.localToAMR(idx));
            double r2    = 0.;
            for (std::size_t d = 0; d < dim; ++d)
                r2 += (x[d] - cutoff.center[d]) * (x[d] - cutoff.center[d]);
            double const expected = cutoff.factor(std::sqrt(r2) + outward);
#if defined(__clang__)
            EXPECT_EQ(f(k), expected);
#else
            EXPECT_NEAR(f(k), expected, 1e-12);
#endif
            ++counts[expected == 0. ? 0 : (expected == 1. ? 2 : 1)];
        }
    });
    return counts;
}


TYPED_TEST(NonIdealElectricFieldTest, hallCutoffLineMatchesNodeCoordinatesBitwise)
{
    using Model               = TestFixture::Model;
    using Layout              = TestFixture::Layout;
    static constexpr auto dim = TestFixture::dim;

    NonIdealSetup<Model> setup{shiftedLayout<Layout>()};
    auto const& layout  = setup.layout;
    auto const center   = domainMiddle(layout);
    double const radius = 0.3 * shortestLength<dim>();

    for (double const taper : {0., 0.2 * radius})
        for (double const outward : {0., 0.37 * meshSizes[0]})
        {
            HallCutoff<dim> const cutoff{center, radius, taper};
            std::array<std::size_t, 3> counts{};
            auto const check = [&](auto const& field) {
                auto const fieldCounts
                    = expectLineMatchesNodeCoordinates(layout, field, cutoff, outward);
                for (std::size_t i = 0; i < 3; ++i)
                    counts[i] += fieldCounts[i];
            };
            for (std::size_t c = 0; c < 3; ++c)
            {
                check(setup.E.view[c]);
                check(setup.B.view[c]);
            }
            check(setup.rho.field);
            EXPECT_GT(counts[0], 0u);
            EXPECT_GT(counts[2], 0u);
            if (taper > 0.)
            {
                EXPECT_GT(counts[1], 0u);
            }
            else
            {
                EXPECT_EQ(counts[1], 0u);
            }
        }
}


template<typename Layout, typename Field, std::size_t dim>
std::map<std::array<int, dim>, double>
lineFactorsByAMRIndex(Layout const& layout, Field const& field, HallCutoff<dim> const& cutoff)
{
    std::map<std::array<int, dim>, double> factors;
    layout.evalOnSpans(field, [&](MeshIndex<dim> const& first, std::uint32_t const n) {
        auto const f = cutoff.line(layout, field, first);
        for (std::uint32_t k = 0; k < n; ++k)
        {
            auto idx = first;
            idx[dim - 1] += k;
            auto const amr = layout.localToAMR(idx);
            std::array<int, dim> key;
            for (std::size_t d = 0; d < dim; ++d)
                key[d] = amr[d];
            factors[key] = f(k);
        }
    });
    return factors;
}


TYPED_TEST(NonIdealElectricFieldTest, hallCutoffLineEqualOnSharedEdge)
{
    using Model               = TestFixture::Model;
    using Layout              = TestFixture::Layout;
    static constexpr auto dim = TestFixture::dim;

    NonIdealSetup<Model> left{shiftedLayout<Layout>()};
    NonIdealSetup<Model> right{shiftedLayout<Layout>(1)};
    double const radius = 0.3 * shortestLength<dim>();
    auto center         = domainMiddle(left.layout);
    center[dim - 1] += 0.5 * cellCounts[dim - 1] * meshSizes[dim - 1] - 1.1 * radius;

    for (double const taper : {0., 0.2 * radius})
    {
        HallCutoff<dim> const cutoff{center, radius, taper};
        std::size_t shared = 0, partial = 0;
        auto const check = [&](auto const& leftField, auto const& rightField) {
            auto const a = lineFactorsByAMRIndex(left.layout, leftField, cutoff);
            auto const b = lineFactorsByAMRIndex(right.layout, rightField, cutoff);
            for (auto const& [key, value] : a)
                if (auto const it = b.find(key); it != b.end())
                {
                    EXPECT_EQ(value, it->second);
                    ++shared;
                    partial += value > 0. && value < 1.;
                }
        };
        for (std::size_t c = 0; c < 3; ++c)
        {
            check(left.E.view[c], right.E.view[c]);
            check(left.B.view[c], right.B.view[c]);
        }
        check(left.rho.field, right.rho.field);
        EXPECT_GT(shared, 0u);
        if (taper > 0.)
        {
            EXPECT_GT(partial, 0u);
        }
    }
}


TYPED_TEST(NonIdealElectricFieldTest, hallCutoffFarAwayIsBitwiseNoCutoff)
{
    static constexpr auto dim = TestFixture::dim;
    auto center               = domainMiddle(this->layout);
    center[0]                 = 1e3;
    HallCutoff<dim> const cutoff{center, 1., 0.5};
    NonIdealInfo const info{{0.2, 0.01, HyperMode::spatial}, true};

    this->fillNonUniform();
    this->fillB0();
    this->compute(info, this->B0.view);
    auto const ref = this->copyE();
    this->compute(info, this->B0.view, cutoff);

    for (std::size_t c = 0; c < 3; ++c)
        EXPECT_EQ(cutoff.coverage(this->layout, this->E.view[c]), HallCoverage::all);
    expectEOnBoxBitwiseEqual(*this, ref);
}


TYPED_TEST(NonIdealElectricFieldTest, hallCutoffCoveringAllIsBitwiseHallOff)
{
    static constexpr auto dim = TestFixture::dim;
    HallCutoff<dim> const cutoff{domainMiddle(this->layout), 1e3, 0.5};

    this->fillNonUniform();
    this->fillB0();
    this->compute(NonIdealInfo{{0.2, 0.0, HyperMode::constant}, false}, this->B0.view);
    auto const ref = this->copyE();
    this->compute(NonIdealInfo{{0.2, 0.0, HyperMode::constant}, true}, this->B0.view, cutoff);

    for (std::size_t c = 0; c < 3; ++c)
        EXPECT_EQ(cutoff.coverage(this->layout, this->E.view[c]), HallCoverage::none);
    expectEOnBoxBitwiseEqual(*this, ref);
}


TYPED_TEST(NonIdealElectricFieldTest, hallAloneUnderACutoffCoveringAllGivesZero)
{
    static constexpr auto dim = TestFixture::dim;
    HallCutoff<dim> const cutoff{domainMiddle(this->layout), 1e3, 0.5};

    this->fillNonUniform();
    this->fillB0();
    for (std::size_t c = 0; c < 3; ++c)
        fill(this->layout, this->E.view[c], [](auto const&) { return 7.; });
    this->compute(NonIdealInfo{{0.0, 0.0, HyperMode::constant}, true}, this->B0.view, cutoff);

    for (std::size_t c = 0; c < 3; ++c)
    {
        auto const& Ec = this->E.view[c];
        for_each_point(physicalBox(this->layout, this->layout.centering(Ec)),
                       [&](auto const& idx) { EXPECT_EQ(Ec(idx), 0.); });
    }
}


TYPED_TEST(NonIdealElectricFieldTest, hallCutoffPartialAtBoxEdge)
{
    static constexpr auto dim = TestFixture::dim;
    double const radius = 1., taper = 0.5;
    auto center = domainMiddle(this->layout);
    center[0]   = -(radius + taper) + 0.5 * meshSizes[0];
    HallCutoff<dim> const cutoff{center, radius, taper};

    EXPECT_EQ(cutoff.coverage(this->layout, this->E.view[0]), HallCoverage::all);
    EXPECT_EQ(cutoff.coverage(this->layout, this->E.view[1]), HallCoverage::partial);
    EXPECT_EQ(cutoff.coverage(this->layout, this->E.view[2]), HallCoverage::partial);

    auto const counts = expectHallScaledByCutoff(*this, cutoff);
    EXPECT_EQ(counts[0], 0u);
    EXPECT_GT(counts[1], 0u);
}

} // namespace PHARE::core


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
