#ifndef PHARE_CORE_NUMERICS_CONSTRAINED_TRANSPORT_NON_IDEAL_ELECTRIC_FIELD_HPP
#define PHARE_CORE_NUMERICS_CONSTRAINED_TRANSPORT_NON_IDEAL_ELECTRIC_FIELD_HPP

#include "core/def.hpp"
#include "core/numerics/ohm/ohm.hpp"
#include "core/numerics/differential_operators.hpp"
#include "core/data/grid/gridlayoutdefs.hpp"
#include "core/data/field/zero_field.hpp"
#include "core/utilities/index/index.hpp"
#include "core/models/quantities/mhd_quantities.hpp"
#include "core/data/vecfield/vecfield_component.hpp"

#include <array>
#include <cmath>
#include <type_traits>
#include <vector>
#include <algorithm>

namespace PHARE::core
{

template<typename VecField>
class NonIdealElectricFieldState
{
public:
    NonIdealElectricFieldState() = default;
    explicit NonIdealElectricFieldState(bool const isNonIdeal)
    {
        if (isNonIdeal)
            E_.emplace_back("E_nonideal", MHDQuantity::Vector::E);
    }

    NO_DISCARD std::vector<VecField>& getRunTimeResourcesViewList() { return E_; }
    NO_DISCARD std::vector<VecField> const& getRunTimeResourcesViewList() const { return E_; }

    NO_DISCARD bool active() const { return !E_.empty(); }

    NO_DISCARD auto& E() { return E_[0]; }
    NO_DISCARD auto const& E() const { return E_[0]; }

private:
    std::vector<VecField> E_;
};


template<typename GridLayout>
class NonIdealElectricField : public NonIdealInfo
{
    using Super                     = NonIdealInfo;
    constexpr static auto dimension = GridLayout::dimension;

public:
    using Info_t = Super;

    NonIdealElectricField(NonIdealInfo const& info, GridLayout const& layout)
        : Super{info}
        , layout_{layout}
    {
    }

    void operator()(auto& non_ideal_electric_state, auto const& mhd_state, auto const& B0) const
    {
        auto& E         = non_ideal_electric_state.E();
        auto const& J   = mhd_state.J;
        auto const& B1  = mhd_state.B1;
        auto const& rho = mhd_state.rho;

        auto const& meshSize = layout_.meshSize();
        auto const dx        = *std::min_element(meshSize.begin(), meshSize.end());
        auto const nu_dx2    = nu * dx * dx;

        for_N<3>([&](auto i) {
            constexpr auto component = static_cast<Component>(i());
            auto& Ec                 = E(component);
            auto const& Jc           = J(component);

            layout_.evalOnSpans(Ec, [&](MeshIndex<dimension> const& first, std::uint32_t const n) {
                std::fill_n(&Ec(first), n, 0.);
            });

            if (isResistive())
                layout_.evalOnSpans(Ec,
                                    [&](MeshIndex<dimension> const& first, std::uint32_t const n) {
                                        double* ec       = &Ec(first);
                                        double const* jc = &Jc(first);
                                        PHARE_VECTORIZE_IVDEP
                                        for (std::uint32_t k = 0; k < n; ++k)
                                            ec[k] += eta * jc[k];
                                    });

            if (isHyperResistive())
            {
                if (hyper_mode == HyperMode::constant)
                    hyper_loop_<component, HyperMode::constant>(Ec, Jc, B1, B0, rho, nu_dx2);
                else
                    hyper_loop_<component, HyperMode::spatial>(Ec, Jc, B1, B0, rho, nu_dx2);
            }

            if (isHall())
                layout_.evalOnBox(Ec, [&](auto&... args) {
                    MeshIndex<dimension> const idx{args...};
                    Ec(idx) += hall_<component>(J, B1, B0, rho, idx);
                });
        });
    }

private:
    template<auto component, HyperMode hyper>
    void hyper_loop_(auto& Ec, auto const& Jc, auto const& B1, auto const& B0, auto const& rho,
                     double const nu_dx2) const
    {
        layout_.evalOnSpans(Ec, [&](MeshIndex<dimension> const& first, std::uint32_t const n) {
            double* ec       = &Ec(first);
            double const* jc = &Jc(first);

            // laplacian(layout_, Jc, .) on the line: Jc one point before and after along each
            // direction
            std::array<double const*, dimension> jm, jp;
            std::array<double, dimension> inv2;
            for_N<dimension>([&](auto d) {
                auto before = first, after = first;
                before[d] -= 1;
                after[d] += 1;
                jm[d]          = &Jc(before);
                jp[d]          = &Jc(after);
                auto const inv = layout_.inverseMeshSize(static_cast<Direction>(d()));
                inv2[d]        = inv * inv;
            });
            auto const coef = hyper_coef_<component, hyper>(B1, B0, rho, nu_dx2, first);

            PHARE_VECTORIZE_IVDEP
            for (std::uint32_t k = 0; k < n; ++k)
            {
                double lap = 0.;
                for (std::size_t d = 0; d < dimension; ++d)
                    lap += inv2[d] * (jp[d][k] - 2.0 * jc[k] + jm[d][k]);
                ec[k] -= coef(k) * lap;
            }
        });
    }

    template<auto srcJ, auto face, typename JField, typename B1Field, typename B0Field,
             typename RhoField>
    struct FaceProduct
    {
        using type                      = double;
        constexpr static auto dimension = GridLayout::dimension;

        NO_DISCARD double operator()(MeshIndex<dimension> const& p) const
        {
            return GridLayout::template project<srcJ, face>(j, p) * (b1(p) + b0(p))
                   / GridLayout::template project<MHDQuantity::Scalar::rho, face>(rho, p);
        }

        JField const& j;
        B1Field const& b1;
        B0Field const& b0;
        RhoField const& rho;
    };

    template<auto dst, auto srcJ, auto face>
    static double pair_(auto const& Ja, auto const& B1b, auto const& B0b, auto const& rho,
                        MeshIndex<dimension> idx)
    {
        FaceProduct<srcJ, face, std::decay_t<decltype(Ja)>, std::decay_t<decltype(B1b)>,
                    std::decay_t<decltype(B0b)>, std::decay_t<decltype(rho)>> const product{
            Ja, B1b, B0b, rho};
        return core::project<GridLayout::centering(face), GridLayout::centering(dst)>(product, idx);
    }

    template<auto component>
    double hall_(auto const& J, auto const& B1, auto const& B0, auto const& rho,
                 MeshIndex<dimension> idx) const
    {
        using Scalar = MHDQuantity::Scalar;

        auto const& Jx     = J(Component::X);
        auto const& Jy     = J(Component::Y);
        auto const& Jz     = J(Component::Z);
        auto const& B1x    = B1(Component::X);
        auto const& B1y    = B1(Component::Y);
        auto const& B1z    = B1(Component::Z);
        decltype(auto) B0x = B0(Component::X);
        decltype(auto) B0y = B0(Component::Y);
        decltype(auto) B0z = B0(Component::Z);

        if constexpr (component == Component::X)
            return pair_<Scalar::Ex, Scalar::Jy, Scalar::Bz>(Jy, B1z, B0z, rho, idx)
                   - pair_<Scalar::Ex, Scalar::Jz, Scalar::By>(Jz, B1y, B0y, rho, idx);
        else if constexpr (component == Component::Y)
            return pair_<Scalar::Ey, Scalar::Jz, Scalar::Bx>(Jz, B1x, B0x, rho, idx)
                   - pair_<Scalar::Ey, Scalar::Jx, Scalar::Bz>(Jx, B1z, B0z, rho, idx);
        else
            return pair_<Scalar::Ez, Scalar::Jx, Scalar::By>(Jx, B1y, B0y, rho, idx)
                   - pair_<Scalar::Ez, Scalar::Jy, Scalar::Bx>(Jy, B1x, B0x, rho, idx);
    }

    // the hyper-resistive coefficient on the line from `first`, as coef(k);
    // nu_dx2 = nu dx^2, dx the smallest mesh size
    template<auto component, HyperMode hyper>
    auto hyper_coef_(auto const& B1, auto const& B0, auto const& rho, double const nu_dx2,
                     MeshIndex<dimension> const& first) const
    {
        if constexpr (hyper == HyperMode::constant)
            return [nu = nu](std::uint32_t) PHARE_LAMBDA_ALWAYS_INLINE { return nu; };
        else
        {
            auto coef = [&]<auto dst>() {
                using Scalar = MHDQuantity::Scalar;
                return
                    [bx
                     = GridLayout::template projectLine<Scalar::Bx, dst>(B1[Component::X], first),
                     by
                     = GridLayout::template projectLine<Scalar::By, dst>(B1[Component::Y], first),
                     bz
                     = GridLayout::template projectLine<Scalar::Bz, dst>(B1[Component::Z], first),
                     b0x = project_line<GridLayout, Scalar::Bx, dst>(B0(Component::X), first),
                     b0y = project_line<GridLayout, Scalar::By, dst>(B0(Component::Y), first),
                     b0z = project_line<GridLayout, Scalar::Bz, dst>(B0(Component::Z), first),
                     n   = GridLayout::template projectLine<Scalar::rho, dst>(rho, first),
                     nu_dx2](std::uint32_t const k) PHARE_LAMBDA_ALWAYS_INLINE {
                        auto const bxk = bx(k) + b0x(k), byk = by(k) + b0y(k), bzk = bz(k) + b0z(k);
                        auto const b = std::sqrt(bxk * bxk + byk * byk + bzk * bzk);
                        return nu_dx2 * (b / n(k) + 1);
                    };
            };

            if constexpr (component == Component::X)
                return coef.template operator()<MHDQuantity::Scalar::Ex>();
            else if constexpr (component == Component::Y)
                return coef.template operator()<MHDQuantity::Scalar::Ey>();
            else
                return coef.template operator()<MHDQuantity::Scalar::Ez>();
        }
    }

    GridLayout layout_;
};

} // namespace PHARE::core

#endif
