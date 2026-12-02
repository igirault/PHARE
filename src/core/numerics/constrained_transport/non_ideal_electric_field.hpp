#ifndef PHARE_CORE_NUMERICS_CONSTRAINED_TRANSPORT_NON_IDEAL_ELECTRIC_FIELD_HPP
#define PHARE_CORE_NUMERICS_CONSTRAINED_TRANSPORT_NON_IDEAL_ELECTRIC_FIELD_HPP

#include "core/data/field/zero_field.hpp"
#include "core/data/grid/gridlayoutdefs.hpp"
#include "core/data/ndarray/ndarray_vector.hpp"
#include "core/data/vecfield/vecfield_component.hpp"
#include "core/def.hpp"
#include "core/models/quantities/mhd_quantities.hpp"
#include "core/numerics/constrained_transport/hall_cutoff.hpp"
#include "core/numerics/differential_operators.hpp"
#include "core/numerics/ohm/ohm.hpp"
#include "core/utilities/index/index.hpp"
#include "core/utilities/meta/for_N.hpp"
#include "core/utilities/scratch.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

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
class NonIdealElectricField : NonIdealInfo // private: the kernel uses its settings, it is not one
{
    constexpr static auto dimension = GridLayout::dimension;

public:
    using Info_t = NonIdealInfo;

    NonIdealElectricField(NonIdealInfo const& info, GridLayout const& layout,
                          HallCutoff<dimension> const& cutoff = {})
        : NonIdealInfo{info}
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

        for_N<3>([&](auto i) {
            constexpr auto component = static_cast<Component>(i());
            auto& Ec                 = E(component);
            auto const& Jc           = J(component);

            bool first            = true;
            auto const writeLines = [&](auto const& lineTerm) {
                if (first)
                    onLines_<Pass::assign>(Ec, lineTerm);
                else
                    onLines_<Pass::add>(Ec, lineTerm);
                first = false;
            };

            if (isResistive)
                writeLines([&](MeshIndex<dimension> const& start) {
                    return [jc = &Jc(start), eta = eta](std::uint32_t const k)
                               PHARE_LAMBDA_ALWAYS_INLINE { return eta * jc[k]; };
                });
            if (isHyperResistive)
                writeHyperResistive_<component>(writeLines, Jc, B1, B0, rho);
            if (isHall)
                switch (cutoff_.coverage(layout_, Ec))
                {
                    case HallCoverage::none: break;
                    case HallCoverage::all:
                        writeHall_<component, false>(writeLines, Ec, J, B1, B0, rho);
                        break;
                    case HallCoverage::partial:
                        writeHall_<component, true>(writeLines, Ec, J, B1, B0, rho);
                        break;
                }
            if (first)
                layout_.evalOnBox(Ec, [&](auto&... args) { Ec(args...) = 0.; });
        });
    }

private:
    enum class Pass { assign, add };

    // one pass over the E_c edges per active term, so each loop is compiled for that term only;
    // the first active term writes E_c, the next ones add to it
    template<Pass pass>
    void onLines_(auto& Ec, auto const& lineTerm) const
    {
        layout_.evalOnSpans(Ec, [&](MeshIndex<dimension> const& start, std::uint32_t const n) {
            double* ec      = &Ec(start);
            auto const term = lineTerm(start);
            PHARE_VECTORIZE_IVDEP
            for (std::uint32_t k = 0; k < n; ++k)
            {
                if constexpr (pass == Pass::assign)
                    ec[k] = term(k);
                else
                    ec[k] += term(k);
            }
        });
    }

    // constant or spatial nu is chosen here, once, so the edge loop is compiled for one mode
    template<auto component>
    void writeHyperResistive_(auto const& writeLines, auto const& Jc, auto const& B1,
                              auto const& B0, auto const& rho) const
    {
        if (hyper_mode == HyperMode::constant)
            writeLines(hyperResistiveTerm_<component, HyperMode::constant>(Jc, B1, B0, rho));
        else if (hyper_mode == HyperMode::spatial)
            writeLines(hyperResistiveTerm_<component, HyperMode::spatial>(Jc, B1, B0, rho));
        else
            throw std::runtime_error("Error - NonIdealElectricField - unknown hyper_mode");
    }

    // -nu_eff laplacian(J_c), nu_eff = nu (constant) or nu dx^2 (|B| / rho + 1) (spatial)
    template<auto component, HyperMode hyper>
    auto hyperResistiveTerm_(auto const& Jc, auto const& B1, auto const& B0, auto const& rho) const
    {
        return [&, this](MeshIndex<dimension> const& start) {
            // laplacian(layout_, Jc, .) on the line: Jc one point before and after along each
            // direction
            std::array<double const*, dimension> jm, jp;
            std::array<double, dimension> inv2;
            for_N<dimension>([&](auto d) {
                auto before = start, after = start;
                before[d] -= 1;
                after[d] += 1;
                jm[d]          = &Jc(before);
                jp[d]          = &Jc(after);
                auto const inv = layout_.inverseMeshSize(static_cast<Direction>(d()));
                inv2[d]        = inv * inv;
            });
            return [jc   = &Jc(start), jm, jp, inv2,
                    coef = hyper_coef_<component, hyper>(B1, B0, rho, start)](std::uint32_t const k)
                       PHARE_LAMBDA_ALWAYS_INLINE {
                           double lap = 0.;
                           for (std::size_t d = 0; d < dimension; ++d)
                               lap += inv2[d] * (jp[d][k] - 2.0 * jc[k] + jm[d][k]);
                           return -coef(k) * lap;
                       };
        };
    }

    // Hall field (J x B) / rho on the edges of E_c:
    // (J x B)_c = J_a B_b - J_b B_a, with (c, a, b) cyclic: (X,Y,Z), (Y,Z,X), (Z,X,Y).
    // One term J_a B_b / rho is formed on the face that stores B_b, then averaged to the E_c
    // edge. B_b enters two components of E: E_c with J_a and E_a with J_c. Both terms are formed
    // on the same B_b face with the same B_b / rho, so their contributions to sum_edges J.E
    // cancel: the Hall field does no work. See doc/source/numerics/mhd_finite_volume.rst.
    // masked: the field is multiplied by the cutoff factor at the edge.
    template<auto component, bool masked>
    void writeHall_(auto const& writeLines, auto const& Ec, auto const& J, auto const& B1,
                    auto const& B0, auto const& rho) const
    {
        using Scalar = MHDQuantity::Scalar;
        using enum Component;

        auto const write = [&]<auto dst, auto srcA, auto faceA, auto srcB, auto faceB>(
                               auto const& Ja, auto const& B1a, auto const& B0a, auto const& Jb,
                               auto const& B1b, auto const& B0b) {
            Scratch<double> bufferA{B1a.size()}, bufferB{B1b.size()};
            auto const a = faceProducts_<dst, srcA, faceA>(Ec, Ja, B1a, B0a, rho, bufferA);
            auto const b = faceProducts_<dst, srcB, faceB>(Ec, Jb, B1b, B0b, rho, bufferB);

            writeLines([&](MeshIndex<dimension> const& start) {
                auto const p = GridLayout::template projectLine<faceA, dst>(a, start);
                auto const q = GridLayout::template projectLine<faceB, dst>(b, start);

                if constexpr (masked)
                    return [p, q, f = cutoff_.line(layout_, Ec, start)](std::uint32_t const k)
                               PHARE_LAMBDA_ALWAYS_INLINE { return f(k) * (p(k) - q(k)); };
                else
                    return [p, q](std::uint32_t const k)
                               PHARE_LAMBDA_ALWAYS_INLINE { return p(k) - q(k); };
            });
        };

        if constexpr (component == X)
            write.template operator()<Scalar::Ex, Scalar::Jy, Scalar::Bz, Scalar::Jz, Scalar::By>(
                J(Y), B1(Z), B0(Z), J(Z), B1(Y), B0(Y));
        else if constexpr (component == Y)
            write.template operator()<Scalar::Ey, Scalar::Jz, Scalar::Bx, Scalar::Jx, Scalar::Bz>(
                J(Z), B1(X), B0(X), J(X), B1(Z), B0(Z));
        else
            write.template operator()<Scalar::Ez, Scalar::Jx, Scalar::By, Scalar::Jy, Scalar::Bx>(
                J(X), B1(Y), B0(Y), J(Y), B1(X), B0(X));
    }

    // J_s (B1_s + B0_s) / rho on the faces of B_s that the E_c edges read
    template<auto dst, auto srcJ, auto face>
    auto faceProducts_(auto const& Ec, auto const& Js, auto const& B1s, auto const& B0s,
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
            faces, [&](MeshIndex<dimension> const& start, std::uint32_t const n) {
                double* pr       = &product(start);
                auto const j     = GridLayout::template projectLine<srcJ, face>(Js, start);
                double const* b1 = &B1s(start);
                auto const b0    = field_line(B0s, start);
                auto const r
                    = GridLayout::template projectLine<MHDQuantity::Scalar::rho, face>(rho, start);

                PHARE_VECTORIZE_IVDEP
                for (std::uint32_t k = 0; k < n; ++k)
                    pr[k] = j(k) * (b1[k] + b0[k]) / r(k);
            });
        return product;
    }

    // the hyper-resistive coefficient on the line from start, as coef(k)
    template<auto component, HyperMode hyper>
    auto hyper_coef_(auto const& B1, auto const& B0, auto const& rho,
                     MeshIndex<dimension> const& start) const
    {
        if constexpr (hyper == HyperMode::constant)
            return [nu = nu](std::uint32_t) PHARE_LAMBDA_ALWAYS_INLINE { return nu; };
        else
        {
            auto const& meshSize = layout_.meshSize();
            auto const dx        = *std::min_element(meshSize.begin(), meshSize.end());
            auto const nu_dx2    = nu * dx * dx;

            auto coef = [&]<auto dst>() {
                using Scalar = MHDQuantity::Scalar;
                return
                    [bx
                     = GridLayout::template projectLine<Scalar::Bx, dst>(B1[Component::X], start),
                     by
                     = GridLayout::template projectLine<Scalar::By, dst>(B1[Component::Y], start),
                     bz
                     = GridLayout::template projectLine<Scalar::Bz, dst>(B1[Component::Z], start),
                     b0x = project_line<GridLayout, Scalar::Bx, dst>(B0(Component::X), start),
                     b0y = project_line<GridLayout, Scalar::By, dst>(B0(Component::Y), start),
                     b0z = project_line<GridLayout, Scalar::Bz, dst>(B0(Component::Z), start),
                     n   = GridLayout::template projectLine<Scalar::rho, dst>(rho, start),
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
