#include "gtest/gtest.h"

#include "core/inner_boundary/inner_boundary_factory.hpp"
#include "core/inner_boundary/sphere_inner_boundary.hpp"

#include "initializer/data_provider.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
constexpr double eps = 1e-12;
}

using namespace PHARE;

namespace
{
using P3 = core::Point<double, 3>;

class SignedDistanceOnly : public core::InnerBoundaryGeometry<3>
{
public:
    SignedDistanceOnly(P3 center, double radius)
        : core::InnerBoundaryGeometry<3>{"only"}
        , sphere_{"s", center, radius}
    {
    }

    double signedDistance(P3 const& p) const override { return sphere_.signedDistance(p); }
    P3 normal(P3 const& p) const override { return sphere_.normal(p); }

private:
    core::SphereInnerBoundary<3> sphere_;
};

std::vector<std::pair<P3, P3>> randomBoxes()
{
    std::mt19937 gen{42};
    std::uniform_real_distribution<double> pos{-1., 4.};
    std::uniform_real_distribution<double> side{0.01, 2.};
    std::vector<std::pair<P3, P3>> boxes;
    for (int n = 0; n < 1000; ++n)
    {
        P3 lo{}, up{};
        for (std::size_t d = 0; d < 3; ++d)
        {
            lo[d] = pos(gen);
            up[d] = lo[d] + side(gen);
        }
        boxes.emplace_back(lo, up);
    }
    return boxes;
}
} // namespace

TEST(InnerBoundarySphere, basicGeometry)
{
    core::SphereInnerBoundary<2> sphere{"sphere", {0., 0.}, 1.};

    auto const p = core::Point<double, 2>{2., 0.};
    EXPECT_NEAR(sphere.signedDistance(p), 1., eps);

    auto const n = sphere.normal(p);
    EXPECT_NEAR(n[0], 1., eps);
    EXPECT_NEAR(n[1], 0., eps);

    auto const proj = sphere.project(p);
    EXPECT_NEAR(proj[0], 1., eps);
    EXPECT_NEAR(proj[1], 0., eps);

    auto const sym = sphere.symmetric(p);
    EXPECT_NEAR(sym[0], 0., eps);
    EXPECT_NEAR(sym[1], 0., eps);

    EXPECT_NEAR(sphere.radius(), 1., eps);
    EXPECT_NEAR(sphere.center()[0], 0., eps);
}

TEST(InnerBoundarySphere, boxDistanceMatchesBruteForce)
{
    double const r = 0.5;
    P3 const centre{1., 2., 3.};
    core::SphereInnerBoundary<3> sphere{"sphere", centre, r};

    int constexpr n = 21;
    for (auto const& [lo, up] : randomBoxes())
    {
        double minDist  = std::numeric_limits<double>::max();
        double halfDiag = 0.;
        for (std::size_t d = 0; d < 3; ++d)
            halfDiag += std::pow((up[d] - lo[d]) / (n - 1) / 2., 2);
        halfDiag = std::sqrt(halfDiag);

        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                for (int k = 0; k < n; ++k)
                {
                    P3 p{lo[0] + (up[0] - lo[0]) * i / (n - 1),
                         lo[1] + (up[1] - lo[1]) * j / (n - 1),
                         lo[2] + (up[2] - lo[2]) * k / (n - 1)};
                    minDist = std::min(minDist, sphere.signedDistance(p) + r);
                }

        EXPECT_NEAR(sphere.signedDistanceToBox(lo, up), std::max(minDist - r, -r), halfDiag + eps);
    }

    EXPECT_DOUBLE_EQ(sphere.signedDistanceToBox({0.5, 1.5, 2.5}, {1.5, 2.5, 3.5}), -r);
    EXPECT_DOUBLE_EQ(sphere.signedDistanceToBox({1.5, 1.5, 2.5}, {2.5, 2.5, 3.5}), 0.);
    EXPECT_DOUBLE_EQ(sphere.signedDistanceToBox({4., 1.5, 2.5}, {5., 2.5, 3.5}), 3. - r);
}

TEST(InnerBoundaryGeometry, defaultBoxDistanceIsConservative)
{
    P3 const centre{1., 2., 3.};
    core::SphereInnerBoundary<3> sphere{"sphere", centre, 0.5};
    SignedDistanceOnly g{centre, 0.5};

    for (auto const& [lo, up] : randomBoxes())
        EXPECT_LE(g.signedDistanceToBox(lo, up), sphere.signedDistanceToBox(lo, up) + eps);
}

TEST(InnerBoundaryFactory, createsSphere)
{
    initializer::PHAREDict dict;
    dict["inner_boundary"]["name"]   = std::string{"my_sphere"};
    dict["inner_boundary"]["shape"]  = std::string{"sphere"};
    dict["inner_boundary"]["center"] = std::vector<double>{1., 2.};
    dict["inner_boundary"]["radius"] = 2.;

    auto boundary = core::InnerBoundaryFactory<2>::create(dict);
    ASSERT_NE(boundary, nullptr);
    EXPECT_NEAR(boundary->signedDistance(core::Point<double, 2>{1., 6.}), 2., eps);
}

TEST(InnerBoundaryFactory, rejectsPlane)
{
    initializer::PHAREDict dict;
    dict["inner_boundary"]["name"]   = std::string{"my_plane"};
    dict["inner_boundary"]["shape"]  = std::string{"plane"};
    dict["inner_boundary"]["point"]  = std::vector<double>{0., 0.};
    dict["inner_boundary"]["normal"] = std::vector<double>{0., 1.};

    EXPECT_THROW(core::InnerBoundaryFactory<2>::create(dict), std::runtime_error);
}

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
