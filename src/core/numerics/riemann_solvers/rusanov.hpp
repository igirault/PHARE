#ifndef CORE_NUMERICS_RIEMANN_SOLVERS_RUSANOV_HPP
#define CORE_NUMERICS_RIEMANN_SOLVERS_RUSANOV_HPP

#include "core/data/grid/gridlayoutdefs.hpp"
#include "core/def.hpp"
#include "core/numerics/godunov_fluxes/godunov_utils.hpp"
#include "core/numerics/riemann_solvers/mhd_speeds.hpp"
#include "core/numerics/riemann_solvers/uct_coefficients.hpp"
#include "core/utilities/meta/for_N.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <tuple>
#include <type_traits>
#include <utility>

namespace PHARE::core
{
// gridlayout not used right now as we dont need the inversemeshdir, torm maybe
// do we want to keep supporting whistler waves in the fan ? maybe even then we want a better
// mechanism for the 1/dx
class Rusanov
{
public:
    static constexpr UCTCoefficients uct_coefficients{.halfAdvective  = true,
                                                      .equalDiffusive = true};

    constexpr static bool supports_poynting_flux_from_ct = true;

    Rusanov(double const gamma)
        : gamma_{gamma}
    {
    }

    template<auto direction, bool poynting_flux_from_ct = false>
    PHARE_ALWAYS_INLINE auto solve(auto& uL, auto& uR, auto const& fL, auto const& fR)
    {
        auto const hydro_speed = face_waves<direction>(gamma_, uL, uR).largest();

        uct_coefs_(uL, uR, hydro_speed);

        uL.to_conservative(gamma_);
        uR.to_conservative(gamma_);

        auto const [Frho, FrhoVx, FrhoVy, FrhoVz, FBx, FBy, FBz, FEtot] = rusanov_(
            dissipated_<poynting_flux_from_ct>(uL), dissipated_<poynting_flux_from_ct>(uR),
            fL.as_tuple(), fR.as_tuple(), hydro_speed);

        return PerIndex{Frho, {FrhoVx, FrhoVy, FrhoVz}, {FBx, FBy, FBz}, FEtot};
    }

    // the normal component is actually needed for the 1D riemann solver for E in 1D and 2D. We
    // could have an if constexpr on the dimension there, and have an extra template on the
    // direction.
    static auto vector_riemann_averaging(auto const& L, auto const& R)
    {
        return PerIndexVector<double>{0.5 * (L.x + R.x), 0.5 * (L.y + R.y), 0.5 * (L.z + R.z)};
    }


    std::array<double, 4> uct_coefs;
    PerIndexVector<double> vt{std::nan(""), std::nan(""), std::nan("")};

private:
    double const gamma_;

    template<bool poynting_flux_from_ct>
    PHARE_ALWAYS_INLINE static auto dissipated_(auto const& u)
    {
        if constexpr (poynting_flux_from_ct)
            return u.as_hydro_conservative_tuple();
        else
            return u.as_reduced_conservative_tuple();
    }

    PHARE_ALWAYS_INLINE auto rusanov_(auto const& uL, auto const& uR, auto const& fL,
                                      auto const& fR, auto const S) const
    {
        auto constexpr N_elements = std::tuple_size_v<std::decay_t<decltype(uL)>>;

        // a direct pack expansion: a generic for_N here is left out of line in the face loop,
        // which then stays scalar
        return [&]<std::size_t... i>(std::index_sequence<i...>) PHARE_LAMBDA_ALWAYS_INLINE {
            return std::make_tuple(((std::get<i>(fL) + std::get<i>(fR)) * 0.5
                                    - S * (std::get<i>(uR) - std::get<i>(uL)) * 0.5)...);
        }(std::make_index_sequence<N_elements>{});
    }

    PHARE_ALWAYS_INLINE void uct_coefs_(auto const& uL, auto const& uR, auto const S)
    {
        uct_coefs[0] = 0.5;
        uct_coefs[1] = 0.5;
        uct_coefs[2] = 0.5 * S;
        uct_coefs[3] = 0.5 * S;
        vt           = vector_riemann_averaging(uL.V, uR.V);
    }
};
} // namespace PHARE::core

#endif
