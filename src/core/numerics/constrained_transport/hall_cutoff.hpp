#ifndef PHARE_CORE_NUMERICS_CONSTRAINED_TRANSPORT_HALL_CUTOFF_HPP
#define PHARE_CORE_NUMERICS_CONSTRAINED_TRANSPORT_HALL_CUTOFF_HPP

#include "core/def.hpp"
#include "core/utilities/index/index.hpp"
#include "core/data/grid/gridlayoutdefs.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <algorithm>

namespace PHARE::core
{

enum class HallCoverage { all, none, partial };

template<std::size_t dim>
struct HallCutoff
{
    HallCutoff() = default;

    HallCutoff(std::array<double, dim> const& center_, double const radius_, double const taper_)
        : enabled{true}
        , center{center_}
        , radius{radius_}
        , taper{taper_}
        , inverseTaper{inverse_(taper_)}
    {
    }

    bool enabled = false;
    std::array<double, dim> center{};
    double radius       = 0.;
    double taper        = 0.;
    double inverseTaper = 0.;

    NO_DISCARD PHARE_ALWAYS_INLINE double factor(double const r) const
    {
        auto const ramp = std::clamp((r - radius) * inverseTaper, 0., 1.);
        auto const step = r >= radius ? 1. : 0.;
        return taper > 0. ? ramp : step;
    }

    template<typename GridLayout, typename Field>
    NO_DISCARD HallCoverage coverage(GridLayout const& layout, Field const& field,
                                     double const outward = 0.) const
    {
        if (!enabled)
            return HallCoverage::all;

        auto const box   = layout.domainBoxFor(field);
        auto const lower = layout.fieldNodeCoordinates(field, layout.localToAMR(box.lower));
        auto const upper = layout.fieldNodeCoordinates(field, layout.localToAMR(box.upper));

        double nearest2 = 0., farthest2 = 0.;
        for (std::size_t d = 0; d < dim; ++d)
        {
            auto const near = std::clamp(center[d], lower[d], upper[d]) - center[d];
            auto const far
                = std::max(std::abs(lower[d] - center[d]), std::abs(upper[d] - center[d]));
            nearest2 += near * near;
            farthest2 += far * far;
        }

        if (factor(std::sqrt(nearest2) + outward) == 1.)
            return HallCoverage::all;
        if (factor(std::sqrt(farthest2) + outward) == 0.)
            return HallCoverage::none;
        return HallCoverage::partial;
    }

    template<typename GridLayout, typename Field>
    NO_DISCARD auto line(GridLayout const& layout, Field const& field, MeshIndex<dim> const& first,
                         double const outward = 0.) const
    {
        auto const amrFirst = layout.localToAMR(first);
        auto const x0       = layout.fieldNodeCoordinates(field, amrFirst);

        double across2 = 0.;
        for (std::size_t d = 0; d + 1 < dim; ++d)
            across2 += (x0[d] - center[d]) * (x0[d] - center[d]);

        double const half = layout.centering(field)[dim - 1] == QtyCentering::dual ? 0.5 : 0.0;

        return
            [cutoff = *this, across2, outward, a0 = static_cast<double>(amrFirst[dim - 1]) + half,
             step = layout.meshSize()[dim - 1], c = center[dim - 1]](std::uint32_t const k)
                PHARE_LAMBDA_ALWAYS_INLINE {
                    double const x     = (a0 + k) * step;
                    double const along = x - c;
                    return cutoff.factor(std::sqrt(across2 + along * along) + outward);
                };
    }

private:
    NO_DISCARD static double inverse_(double const taper_)
    {
        if (taper_ > 0.)
            return 1. / taper_;
        return 0.;
    }
};

} // namespace PHARE::core

#endif
