#ifndef PHARE_CORE_NUMERICS_PRIMITE_CONSERVATIVE_CONVERTER_POSITIVITY_FLOORS_HPP
#define PHARE_CORE_NUMERICS_PRIMITE_CONSERVATIVE_CONVERTER_POSITIVITY_FLOORS_HPP

#include <array>
#include <cstddef>
#include <cstdlib>
#include "core/def.hpp"
#include "initializer/data_provider.hpp"

#include <cstddef>

namespace PHARE::core
{
struct PositivityFloors
{
    double density{0.};
    double pressure{0.};

    bool any() const { return density > 0. or pressure > 0.; }

    static PositivityFloors FROM(initializer::PHAREDict const& toPrimitiveDict)
    {
        return {cppdict::get_value(toPrimitiveDict, "density_floor", 0.),
                cppdict::get_value(toPrimitiveDict, "pressure_floor", 0.)};
    }
};

struct ClipCounts
{
    std::size_t density{0};
    std::size_t pressure{0};

    ClipCounts& operator+=(ClipCounts const& other)
    {
        density += other.density;
        pressure += other.pressure;
        return *this;
    }
};

namespace reconpos
{
    inline std::array<std::size_t, 3> counts{};

    inline double frac()
    {
        static double const f = [] {
            auto const env = std::getenv("PHARE_RECON_POS_FRAC");
            return env ? std::atof(env) : 0.;
        }();
        return f;
    }

    inline double fracP()
    {
        static double const f = [] {
            auto const env = std::getenv("PHARE_RECON_POS_FRAC_P");
            return env ? std::atof(env) : frac();
        }();
        return f;
    }
} // namespace reconpos

PHARE_ALWAYS_INLINE bool below_ratio_takes_cell(double& face, double const cell, double const ratio,
                                                bool const active)
{
    bool const below = active & (face < ratio * cell);
    face             = below ? cell : face;
    return below;
}

PHARE_ALWAYS_INLINE void positive_or_first_order(double& faceL, double& faceR, double const cellL,
                                                 double const cellR)
{
    bool const positive = (faceL > 0.) & (faceR > 0.);
    faceL               = positive ? faceL : cellL;
    faceR               = positive ? faceR : cellR;
}

} // namespace PHARE::core

#endif
