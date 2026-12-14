#ifndef PHARE_AMR_MHD_INTERNAL_ENERGY_REFINE_PATCH_STRATEGY_HPP
#define PHARE_AMR_MHD_INTERNAL_ENERGY_REFINE_PATCH_STRATEGY_HPP

#include "core/data/grid/gridlayoutdefs.hpp"
#include "core/def.hpp"
#include "core/models/quantities/mhd_quantities.hpp"
#include "core/utilities/box/box_spans.hpp"
#include "core/utilities/index/index.hpp"
#include "core/utilities/point/point.hpp"

#include "phare_mpi.hpp" // IWYU pragma: keep

#include "amr/data/field/refine/field_refiner_kernel.hpp"
#include "amr/resources_manager/amr_utils.hpp"
#include "amr/utilities/box/amr_box.hpp"

#include <SAMRAI/hier/Box.h>
#include <SAMRAI/hier/IntVector.h>
#include <SAMRAI/hier/Patch.h>
#include <SAMRAI/tbox/Dimension.h>
#include <SAMRAI/xfer/RefinePatchStrategy.h>

#include <array>
#include <cassert>
#include <cstddef>
#include <limits>
#include <memory>
#include <tuple>
#include <utility>
#include <vector>

namespace PHARE::amr
{

/**
 * @brief Fine total energy of an MHD state rebuilt from the refined internal energy.
 *
 * The internal energy of a coarse cell is its total energy minus its kinetic and magnetic
 * energies, the magnetic field being projected to the cell centre. It is refined by `kernel`, the
 * field kernel of the selected limiter (makeRefineKernel), and the fine total energy is that
 * refined internal energy plus the kinetic and magnetic energies of the fine density, momentum
 * and magnetic field, which must already be refined. The fine pressure then follows the limited
 * profile of the coarse internal energy, whatever the refined magnetic field. Not conservative:
 * the fine total energies do not average to the coarse one.
 *
 * Rebuild::everywhere rebuilds every fine cell it is given, Rebuild::nonPositivePressure only
 * those whose internal energy is not positive, the others keeping their total energy.
 */
template<typename GridLayoutT, typename GridT>
class MHDInternalEnergyRefiner
{
public:
    static constexpr std::size_t dimension = GridLayoutT::dimension;
    using Kernel_t                         = IFieldRefineKernel<GridLayoutT, GridT>;

    //! density, momentum and magnetic field of one state on a patch
    struct Fields
    {
        GridT const& rho;
        std::array<GridT const*, 3> rhoV;
        std::array<GridT const*, 3> B;
    };

    enum class Rebuild { everywhere, nonPositivePressure };

    MHDInternalEnergyRefiner(std::unique_ptr<Kernel_t> kernel, Rebuild const rebuild)
        : kernel_{std::move(kernel)}
        , rebuild_{rebuild}
    {
    }

    NO_DISCARD int coarseStencilWidth() const { return kernel_->coarseStencilWidth(); }

    /**
     * @brief Rebuild `fineEtot` on the cells of `fillBox` (AMR fine cells) selected by Rebuild.
     *
     * `fineGhostBox` and `coarseGhostBox` are the cell ghost boxes of the fine and coarse data.
     * The coarse fields are read on the coarse cells of `fillBox` grown by the stencil width of
     * the kernel.
     */
    void operator()(Fields const& coarse, GridT const& coarseEtot, Fields const& fine,
                    GridT& fineEtot, SAMRAI::hier::Box const& fillBox,
                    SAMRAI::hier::Box const& fineGhostBox, SAMRAI::hier::Box const& coarseGhostBox,
                    SAMRAI::hier::IntVector const& ratio) const
    {
        if (fillBox.empty())
            return;

        std::vector<Local_t> rebuilt;
        core::for_each_point(phare_box_from<dimension>(fillBox), [&](auto const& amr) {
            auto const cell = local_(amr, fineGhostBox);
            if (rebuild_ == Rebuild::everywhere
                or !(fineEtot(cell) - nonThermalEnergy_(fine, cell) > 0.))
            {
                fineEtot(cell) = nan_;
                rebuilt.push_back(cell);
            }
        });
        if (rebuilt.empty())
            return;

        auto coarseCells = fillBox;
        coarseCells.coarsen(ratio);
        coarseCells.grow(SAMRAI::hier::IntVector{fillBox.getDim(), coarseStencilWidth()});
        coarseCells = coarseCells * coarseGhostBox;

        GridT internalEnergy{"internalEnergy", coarseEtot.physicalQuantity(), coarseEtot.shape(),
                             nan_};
        core::for_each_point(phare_box_from<dimension>(coarseCells), [&](auto const& amr) {
            auto const cell      = local_(amr, coarseGhostBox);
            internalEnergy(cell) = coarseEtot(cell) - nonThermalEnergy_(coarse, cell);
        });

        std::array<core::QtyCentering, dimension> centering;
        centering.fill(core::QtyCentering::dual);
        kernel_->refineBox(internalEnergy, fineEtot, fillBox, centering, fineGhostBox,
                           coarseGhostBox, ratio);

        for (auto const& cell : rebuilt)
            fineEtot(cell) += nonThermalEnergy_(fine, cell);
    }

private:
    using Scalar  = core::MHDQuantity::Scalar;
    using Local_t = core::Point<std::uint32_t, dimension>;

    static constexpr double nan_ = std::numeric_limits<double>::quiet_NaN();

    static Local_t local_(core::Point<int, dimension> const& amr, SAMRAI::hier::Box const& ghostBox)
    {
        return AMRToLocal(amr, ghostBox).template as<std::uint32_t>();
    }

    static double nonThermalEnergy_(Fields const& fields, Local_t const& cell)
    {
        auto const index
            = std::apply([](auto const... i) { return core::make_index(i...); }, cell.toArray());
        auto const& [mx, my, mz] = fields.rhoV;
        auto const& [Bx, By, Bz] = fields.B;

        auto const m2
            = (*mx)(cell) * (*mx)(cell) + (*my)(cell) * (*my)(cell) + (*mz)(cell) * (*mz)(cell);
        auto const bx = GridLayoutT::template project<Scalar::Bx, Scalar::rho>(*Bx, index);
        auto const by = GridLayoutT::template project<Scalar::By, Scalar::rho>(*By, index);
        auto const bz = GridLayoutT::template project<Scalar::Bz, Scalar::rho>(*Bz, index);

        return 0.5 * m2 / fields.rho(cell) + 0.5 * (bx * bx + by * by + bz * bz);
    }

    std::unique_ptr<Kernel_t> kernel_;
    Rebuild rebuild_;
};


/**
 * @brief Patch strategy applying MHDInternalEnergyRefiner after the refine operators of a
 * schedule: the fine total energy of the registered state is rebuilt on the boxes the schedule
 * refined, in the cells selected by Rebuild, once its density, momentum and magnetic field are
 * refined there.
 *
 * It fills no physical boundary and handles the registered state only.
 */
template<typename FieldDataT, typename VecFieldDataT>
class MHDInternalEnergyRefinePatchStrategy : public SAMRAI::xfer::RefinePatchStrategy
{
    using gridlayout_type = FieldDataT::gridlayout_type;
    using grid_type       = FieldDataT::grid_type;
    using Refiner_t       = MHDInternalEnergyRefiner<gridlayout_type, grid_type>;

public:
    using Kernel_t = Refiner_t::Kernel_t;
    using Rebuild  = Refiner_t::Rebuild;

    MHDInternalEnergyRefinePatchStrategy(std::unique_ptr<Kernel_t> kernel, Rebuild const rebuild)
        : refiner_{std::move(kernel), rebuild}
    {
    }

    void registerIDs(int const rho, int const rhoV, int const B, int const Etot)
    {
        rhoId_  = rho;
        rhoVId_ = rhoV;
        BId_    = B;
        EtotId_ = Etot;
    }

    void setPhysicalBoundaryConditions(SAMRAI::hier::Patch&, double const,
                                       SAMRAI::hier::IntVector const&) override
    {
    }

    SAMRAI::hier::IntVector
    getRefineOpStencilWidth(SAMRAI::tbox::Dimension const& dim) const override
    {
        return SAMRAI::hier::IntVector{dim, refiner_.coarseStencilWidth()};
    }

    void preprocessRefine(SAMRAI::hier::Patch&, SAMRAI::hier::Patch const&,
                          SAMRAI::hier::Box const&, SAMRAI::hier::IntVector const&) override
    {
    }

    void postprocessRefine(SAMRAI::hier::Patch& fine, SAMRAI::hier::Patch const& coarse,
                           SAMRAI::hier::Box const& fine_box,
                           SAMRAI::hier::IntVector const& ratio) override
    {
        assert(rhoId_ >= 0 and rhoVId_ >= 0 and BId_ >= 0 and EtotId_ >= 0);

        auto const fineGhostBox   = fine.getPatchData(EtotId_)->getGhostBox();
        auto const coarseGhostBox = coarse.getPatchData(EtotId_)->getGhostBox();

        refiner_(fieldsOf_(coarse), FieldDataT::getField(coarse, EtotId_), fieldsOf_(fine),
                 FieldDataT::getField(fine, EtotId_), fine_box * fineGhostBox, fineGhostBox,
                 coarseGhostBox, ratio);
    }

private:
    typename Refiner_t::Fields fieldsOf_(SAMRAI::hier::Patch const& patch) const
    {
        auto const& rhoV = VecFieldDataT::getFields(patch, rhoVId_);
        auto const& B    = VecFieldDataT::getFields(patch, BId_);
        return {.rho  = FieldDataT::getField(patch, rhoId_),
                .rhoV = {std::addressof(rhoV[0]), std::addressof(rhoV[1]), std::addressof(rhoV[2])},
                .B    = {std::addressof(B[0]), std::addressof(B[1]), std::addressof(B[2])}};
    }

    Refiner_t refiner_;
    int rhoId_  = -1;
    int rhoVId_ = -1;
    int BId_    = -1;
    int EtotId_ = -1;
};

} // namespace PHARE::amr

#endif
