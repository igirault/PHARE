#ifndef PHARE_AMR_WRAPPERS_INNER_BOUNDARY_BOX_CUT_HPP
#define PHARE_AMR_WRAPPERS_INNER_BOUNDARY_BOX_CUT_HPP

#include "core/utilities/point/point.hpp"

#include "amr/tagging/inner_boundary_tag_cap.hpp"

#include <SAMRAI/geom/CartesianGridGeometry.h>
#include <SAMRAI/hier/Box.h>
#include <SAMRAI/hier/BoxContainer.h>
#include <SAMRAI/hier/BoxLevel.h>
#include <SAMRAI/hier/BoxLevelConnectorUtils.h>
#include <SAMRAI/hier/Connector.h>
#include <SAMRAI/hier/Index.h>
#include <SAMRAI/hier/IntVector.h>
#include <SAMRAI/hier/LocalId.h>
#include <SAMRAI/hier/MappingConnector.h>
#include <SAMRAI/hier/MappingConnectorAlgorithm.h>
#include <SAMRAI/hier/PatchLevel.h>
#include <SAMRAI/hier/RealBoxConstIterator.h>
#include <SAMRAI/mesh/BoxGeneratorStrategy.h>

#include <array>
#include <cstddef>
#include <memory>
#include <utility>

namespace PHARE::amr
{
template<std::size_t dim>
class InnerBoundaryBoxCut : public SAMRAI::mesh::BoxGeneratorStrategy
{
public:
    InnerBoundaryBoxCut(std::shared_ptr<SAMRAI::mesh::BoxGeneratorStrategy> inner,
                        InnerBoundaryCap<dim> cap)
        : inner_{std::move(inner)}
        , cap_{std::move(cap)}
    {
    }

    void findBoxesContainingTags(std::shared_ptr<SAMRAI::hier::BoxLevel>& new_box_level,
                                 std::shared_ptr<SAMRAI::hier::Connector>& tag_to_new,
                                 std::shared_ptr<SAMRAI::hier::PatchLevel> const& tag_level,
                                 int const tag_data_index, int const tag_val,
                                 SAMRAI::hier::BoxContainer const& bound_boxes,
                                 SAMRAI::hier::IntVector const& min_box,
                                 SAMRAI::hier::IntVector const& tag_to_new_width) override
    {
        inner_->findBoxesContainingTags(new_box_level, tag_to_new, tag_level, tag_data_index,
                                        tag_val, bound_boxes, min_box, tag_to_new_width);

        if (tag_level->getLevelNumber() < cap_.maxLevel || !new_box_level || !tag_to_new)
            return;

        cut_(*new_box_level, *tag_to_new, *tag_level);
    }

    void setMinimumCellRequest(std::size_t num_cells) override
    {
        inner_->setMinimumCellRequest(num_cells);
    }

    void setRatioToNewLevel(SAMRAI::hier::IntVector const& ratio) override
    {
        inner_->setRatioToNewLevel(ratio);
    }

private:
    void cut_(SAMRAI::hier::BoxLevel& new_box_level, SAMRAI::hier::Connector& tag_to_new,
              SAMRAI::hier::PatchLevel const& tag_level) const
    {
        auto const& gridGeometry = dynamic_cast<SAMRAI::geom::CartesianGridGeometry const&>(
            *tag_level.getGridGeometry());
        auto const& ratio = tag_level.getRatioToLevelZero();

        std::array<double, dim> origin;
        std::array<double, dim> dx;
        for (std::size_t d = 0; d < dim; ++d)
        {
            origin[d] = gridGeometry.getXLower()[d];
            dx[d]     = gridGeometry.getDx()[d] / ratio[d];
        }

        auto rejections = std::make_shared<SAMRAI::hier::BoxLevel>(
            new_box_level.getRefinementRatio(), new_box_level.getGridGeometry(),
            new_box_level.getMPI());
        SAMRAI::hier::MappingConnector newToRejections{
            new_box_level, *rejections, SAMRAI::hier::IntVector::getZero(new_box_level.getDim())};

        SAMRAI::hier::LocalId lastLocalId = new_box_level.getLastLocalId();
        auto const& boxes                 = new_box_level.getBoxes();
        for (SAMRAI::hier::RealBoxConstIterator it{boxes.realBegin()}; it != boxes.realEnd(); ++it)
        {
            auto const& box = *it;
            auto neighbours = newToRejections.makeEmptyLocalNeighborhood(box.getBoxId());

            core::Point<int, dim> lower;
            core::Point<int, dim> upper;
            for (std::size_t d = 0; d < dim; ++d)
            {
                lower[d] = box.lower()(d);
                upper[d] = box.upper()(d);
            }

            forEachForbiddenRun(
                *cap_.geometry, lower, upper, origin, dx, cap_.margin, cap_.block,
                [&](core::Point<int, dim> const& runLower, core::Point<int, dim> const& runUpper) {
                    SAMRAI::hier::Index samraiLower{box.lower()};
                    SAMRAI::hier::Index samraiUpper{box.upper()};
                    for (std::size_t d = 0; d < dim; ++d)
                    {
                        samraiLower(d) = runLower[d];
                        samraiUpper(d) = runUpper[d];
                    }
                    SAMRAI::hier::Box const rejection{samraiLower, samraiUpper, box.getBlockId(),
                                                      ++lastLocalId, box.getOwnerRank()};
                    rejections->addBox(rejection);
                    newToRejections.insertLocalNeighbor(rejection, neighbours);
                });
        }

        std::shared_ptr<SAMRAI::hier::BoxLevel> remainder;
        std::shared_ptr<SAMRAI::hier::MappingConnector> newToRemainder;
        connectorUtils_.makeRemainderMap(remainder, newToRemainder, newToRejections);
        mappingAlgorithm_.modify(tag_to_new, *newToRemainder, &new_box_level);
    }

    std::shared_ptr<SAMRAI::mesh::BoxGeneratorStrategy> inner_;
    InnerBoundaryCap<dim> cap_;
    SAMRAI::hier::BoxLevelConnectorUtils connectorUtils_;
    SAMRAI::hier::MappingConnectorAlgorithm mappingAlgorithm_;
};
} // namespace PHARE::amr

#endif
