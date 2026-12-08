#ifndef PHARE_MHD_MODEL_INCLUDE_HPP
#define PHARE_MHD_MODEL_INCLUDE_HPP

#include "phare_core_mhd.hpp"

#include "amr/types/amr_types.hpp"
#include "amr/physical_models/mhd_model.hpp"

namespace PHARE::solver
{

template<typename CoreMHDTypes>
using MHDModelOf = MHDModel<typename CoreMHDTypes::GridLayout_t, typename CoreMHDTypes::VecField_t,
                            amr::SAMRAI_Types, typename CoreMHDTypes::Grid_t>;

} // namespace PHARE::solver

#endif
