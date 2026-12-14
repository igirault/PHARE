#ifndef PHARE_CORE_NUMERICS_CONSTRAINED_TRANSPORT_UPWIND_EDGE_B_HPP
#define PHARE_CORE_NUMERICS_CONSTRAINED_TRANSPORT_UPWIND_EDGE_B_HPP

#include "core/def.hpp"
#include "core/utilities/index/index.hpp"
#include "core/data/grid/gridlayoutdefs.hpp"
#include "core/data/ndarray/ndarray_vector.hpp"
#include "core/data/vecfield/vecfield_component.hpp"
#include "core/numerics/reconstructions/stencil.hpp"
#include "core/numerics/riemann_solvers/uct_coefficients.hpp"

#include <cstddef>

namespace PHARE::core
{
template<typename GridLayout, template<typename> typename Reconstruction,
         UCTCoefficients uct = UCTCoefficients{}>
struct UpwindEdgeB
{
    static constexpr auto dimension = GridLayout::dimension;

    template<Component edge, Component component>
    NO_DISCARD static double at(auto const& ct_state, auto const& B,
                                MeshIndex<dimension> const& idx)
    {
        constexpr auto e = static_cast<std::size_t>(edge);
        constexpr auto c = static_cast<std::size_t>(component);
        static_assert(e < 3 and c < 3 and e != c);
        constexpr auto d = 3 - e - c;
        static_assert(d < dimension);
        constexpr auto across = static_cast<Direction>(d);

        auto const& Bc    = B(component);
        auto const shape  = Bc.shape();
        auto const stride = stride_along(shape, d);
        auto const below  = GridLayout::template previous<across>(idx);

        double BL, BR, unused;
        cell_faces_line<Reconstruction<GridLayout>>(
            Bc.data() + NdArrayViewer<dimension>::idx(shape, below), stride, 1, &unused, &BL);
        cell_faces_line<Reconstruction<GridLayout>>(
            Bc.data() + NdArrayViewer<dimension>::idx(shape, idx), stride, 1, &BR, &unused);

        if constexpr (uct.halfAdvective)
            return 0.5 * BL + 0.5 * BR;
        else
        {
            auto const face   = ct_state.template face<across>();
            auto const weight = [&](auto const& w) {
                if constexpr (c < dimension)
                    return 0.5
                           * (w(idx)
                              + w(GridLayout::template previous<static_cast<Direction>(c)>(idx)));
                else
                    return w(idx);
            };
            return weight(face.aL) * BL + weight(face.aR) * BR;
        }
    }
};

} // namespace PHARE::core

#endif
