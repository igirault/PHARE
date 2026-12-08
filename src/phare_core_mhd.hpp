#ifndef PHARE_CORE_MHD_INCLUDE_HPP
#define PHARE_CORE_MHD_INCLUDE_HPP

#include "core/data/grid/grid.hpp"
#include "core/data/grid/gridlayout.hpp"
#include "core/data/vecfield/vecfield.hpp"
#include "core/data/electromag/electromag.hpp"
#include "core/data/tensorfield/tensorfield.hpp"
#include "core/models/options/mhd_options.hpp"
#include "core/data/ndarray/ndarray_vector.hpp"

namespace PHARE::core
{

template<auto opts>
struct PHARE_MHD_Types
{
    auto static constexpr dimension = opts.dimension;

    using Array_t = NdArrayVector<dimension>;

    auto static constexpr field_options = MHDFieldOptions<opts>{};
    auto static constexpr mhd_options   = MHDOptions<field_options>{};
    using Grid_t                        = Grid<Array_t, MHDQuantity::Scalar>;
    using Field_t                       = Field<dimension, MHDQuantity::Scalar>;
    using VecField_t                    = VecField<Field_t, MHDQuantity>;
    using SymTensorField_t              = SymTensorField<Field_t, MHDQuantity>;
    using Electromag_t                  = Electromag<VecField_t>;
    using GridLayout_t                  = GridLayout<mhd_options>;
};

} // namespace PHARE::core

#endif
