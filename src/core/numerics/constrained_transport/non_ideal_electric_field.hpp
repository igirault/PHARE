#ifndef PHARE_CORE_NUMERICS_CONSTRAINED_TRANSPORT_NON_IDEAL_ELECTRIC_FIELD_HPP
#define PHARE_CORE_NUMERICS_CONSTRAINED_TRANSPORT_NON_IDEAL_ELECTRIC_FIELD_HPP

#include "core/def.hpp"
#include "core/numerics/ohm/ohm.hpp"
#include "core/numerics/differential_operators.hpp"
#include "core/numerics/constrained_transport/hall_cutoff.hpp"
#include "core/data/grid/gridlayoutdefs.hpp"
#include "core/data/field/zero_field.hpp"
#include "core/utilities/index/index.hpp"
#include "core/utilities/scratch.hpp"
#include "core/data/ndarray/ndarray_vector.hpp"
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

    NonIdealElectricField(NonIdealInfo const& info, GridLayout const& layout,
                          HallCutoff<dimension> const& cutoff = {})
        : Super{info}
        , layout_{layout}
        , cutoff_{cutoff}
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
                switch (cutoff_.coverage(layout_, Ec))
                {
                    case HallCoverage::none: break;
                    case HallCoverage::all: hall_loop_<component, false>(Ec, J, B1, B0, rho); break;
                    case HallCoverage::partial:
                        hall_loop_<component, true>(Ec, J, B1, B0, rho);
                        break;
                }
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

    template<auto component, bool masked>
    void hall_loop_(auto& Ec, auto const& J, auto const& B1, auto const& B0, auto const& rho) const
    {
        using Scalar = MHDQuantity::Scalar;
        using enum Component;

        auto const loop = [&]<auto dst, auto srcA, auto faceA, auto srcB, auto faceB>(
                              auto const& Ja, auto const& B1a, auto const& B0a, auto const& Jb,
                              auto const& B1b, auto const& B0b) {
            Scratch<double> bufferA{B1a.size()}, bufferB{B1b.size()};
            auto const a = face_products_<dst, srcA, faceA>(Ec, Ja, B1a, B0a, rho, bufferA);
            auto const b = face_products_<dst, srcB, faceB>(Ec, Jb, B1b, B0b, rho, bufferB);

            layout_.evalOnSpans(Ec, [&](MeshIndex<dimension> const& first, std::uint32_t const n) {
                double* ec   = &Ec(first);
                auto const p = GridLayout::template projectLine<faceA, dst>(a, first);
                auto const q = GridLayout::template projectLine<faceB, dst>(b, first);

                if constexpr (masked)
                {
                    auto const f = cutoff_.line(layout_, Ec, first);
                    PHARE_VECTORIZE_IVDEP
                    for (std::uint32_t k = 0; k < n; ++k)
                        ec[k] += f(k) * (p(k) - q(k));
                }
                else
                {
                    PHARE_VECTORIZE_IVDEP
                    for (std::uint32_t k = 0; k < n; ++k)
                        ec[k] += p(k) - q(k);
                }
            });
        };

        if constexpr (component == X)
            loop.template operator()<Scalar::Ex, Scalar::Jy, Scalar::Bz, Scalar::Jz, Scalar::By>(
                J(Y), B1(Z), B0(Z), J(Z), B1(Y), B0(Y));
        else if constexpr (component == Y)
            loop.template operator()<Scalar::Ey, Scalar::Jz, Scalar::Bx, Scalar::Jx, Scalar::Bz>(
                J(Z), B1(X), B0(X), J(X), B1(Z), B0(Z));
        else
            loop.template operator()<Scalar::Ez, Scalar::Jx, Scalar::By, Scalar::Jy, Scalar::Bx>(
                J(X), B1(Y), B0(Y), J(Y), B1(X), B0(X));
    }

    template<auto dst, auto srcJ, auto face>
    auto face_products_(auto const& Ec, auto const& Js, auto const& B1s, auto const& B0s,
                        auto const& rho, Scratch<double>& buffer) const
    {
        constexpr auto outer
            = recenteringStencil<GridLayout::centering(face), GridLayout::centering(dst)>();

        auto faces = layout_.domainBoxFor(Ec);
        for (std::size_t d = 0; d < dimension; ++d)
        {
            int lower = 0, upper = 0;
            for (auto const& wp : outer)
            {
                lower = std::min(lower, wp.indexes[d]);
                upper = std::max(upper, wp.indexes[d]);
            }
            faces.lower[d] -= static_cast<std::uint32_t>(-lower);
            faces.upper[d] += static_cast<std::uint32_t>(upper);
        }

        NdArrayView<dimension, double> product{buffer.data(), B1s.shape()};
        GridLayout::evalOnSpans(
            faces, [&](MeshIndex<dimension> const& first, std::uint32_t const n) {
                double* pr       = &product(first);
                auto const j     = GridLayout::template projectLine<srcJ, face>(Js, first);
                double const* b1 = &B1s(first);
                auto const b0    = field_line(B0s, first);
                auto const r
                    = GridLayout::template projectLine<MHDQuantity::Scalar::rho, face>(rho, first);

                PHARE_VECTORIZE_IVDEP
                for (std::uint32_t k = 0; k < n; ++k)
                    pr[k] = j(k) * (b1[k] + b0[k]) / r(k);
            });
        return product;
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
    HallCutoff<dimension> cutoff_;
};

} // namespace PHARE::core

#endif
