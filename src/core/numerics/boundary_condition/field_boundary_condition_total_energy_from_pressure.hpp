#ifndef PHARE_CORE_NUMERICS_BOUNDARY_CONDITION_FIELD_BOUNDARY_CONDITION_TOTAL_ENERGY_FROM_PRESSURE_HPP
#define PHARE_CORE_NUMERICS_BOUNDARY_CONDITION_FIELD_BOUNDARY_CONDITION_TOTAL_ENERGY_FROM_PRESSURE_HPP

#include "core/boundary/boundary_defs.hpp"
#include "core/data/field/field_scratch.hpp"
#include "core/data/field/field_traits.hpp"
#include "core/numerics/boundary_condition/field_boundary_condition.hpp"
#include "core/numerics/primite_conservative_converter/to_conservative_converter.hpp"
#include "core/numerics/primite_conservative_converter/to_primitive_converter.hpp"
#include "core/utilities/box/box.hpp"

#include <array>
#include <cstddef>
#include <functional>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

namespace PHARE::core
{

template<IsField FieldT, typename GridLayoutT>
class FieldBoundaryConditionTotalEnergyFromPressure
    : public IFieldBoundaryCondition<FieldT, GridLayoutT>
{
public:
    using Super                   = IFieldBoundaryCondition<FieldT, GridLayoutT>;
    using context_type            = Super::context_type;
    using physical_quantity_type  = Super::physical_quantity_type;
    using Scalar                  = physical_quantity_type::Scalar;
    using pressure_condition_type = std::shared_ptr<IFieldBoundaryCondition<FieldT, GridLayoutT>>;

    static constexpr std::size_t dimension = Super::dimension;

    FieldBoundaryConditionTotalEnergyFromPressure(pressure_condition_type pressureCondition,
                                                  double const gamma)
        : pressureCondition_{std::move(pressureCondition)}
        , gamma_{gamma}
    {
        if (!pressureCondition_)
            throw std::runtime_error(
                "FieldBoundaryConditionTotalEnergyFromPressure: a pressure condition is required.");
        if (!(gamma_ > 1.0))
            throw std::runtime_error("FieldBoundaryConditionTotalEnergyFromPressure: a heat "
                                     "capacity ratio > 1 is required, got "
                                     + std::to_string(gamma_) + ".");
    }

    FieldBoundaryConditionType getType() const override
    {
        return FieldBoundaryConditionType::TotalEnergyFromPressure;
    }

    void apply(FieldT& Etot, BoundaryLocation const boundaryLocation,
               Box<std::uint32_t, dimension> const& localGhostBox, GridLayoutT const& gridLayout,
               context_type const& ctx) override
    {
        if (!ctx.rho || !ctx.rhoV || !ctx.B)
            throw std::runtime_error(
                "FieldBoundaryConditionTotalEnergyFromPressure: the density, momentum and "
                "magnetic field of the state must be provided to fill the total energy ghosts.");

        auto const shape = gridLayout.allocSize(Scalar::P);
        ScratchWrite scratch;
        auto& data = scratch.get().get_no_copy(std::accumulate(
            shape.begin(), shape.end(), std::size_t{1}, std::multiplies<std::size_t>{}))();
        FieldT P{"TotalEnergyFromPressure_P", Scalar::P, data.data(), shape};

        Direction const direction = getDirection(boundaryLocation);
        Side const side           = getSide(boundaryLocation);
        QtyCentering const centering
            = GridLayoutT::centering(Etot.physicalQuantity())[static_cast<std::size_t>(direction)];
        auto const etotBox = gridLayout.toFieldBox(localGhostBox, Etot.physicalQuantity());

        for_each_point(etotBox, [&](auto const& index) {
            auto const mirror = gridLayout.boundaryMirrored(direction, side, centering, index);
            auto const [vx, vy, vz, bx, by, bz] = primitiveAt_(ctx, mirror);
            P(mirror)
                = eosEtotToP(gamma_, (*ctx.rho)(mirror), vx, vy, vz, bx, by, bz, Etot(mirror));
        });

        pressureCondition_->apply(P, boundaryLocation, localGhostBox, gridLayout, ctx);

        for_each_point(etotBox, [&](auto const& index) {
            auto const [vx, vy, vz, bx, by, bz] = primitiveAt_(ctx, index);
            Etot(index) = eosPToEtot(gamma_, (*ctx.rho)(index), vx, vy, vz, bx, by, bz, P(index));
        });
    }

private:
    static auto primitiveAt_(context_type const& ctx, auto const& index)
    {
        auto const& rho  = *ctx.rho;
        auto const& rhoV = *ctx.rhoV;
        auto const& B    = *ctx.B;
        double const vx  = rhoV[0](index) / rho(index);
        double const vy  = rhoV[1](index) / rho(index);
        double const vz  = rhoV[2](index) / rho(index);
        double const bx  = GridLayoutT::template project<Scalar::Bx, Scalar::rho>(B[0], index);
        double const by  = GridLayoutT::template project<Scalar::By, Scalar::rho>(B[1], index);
        double const bz  = GridLayoutT::template project<Scalar::Bz, Scalar::rho>(B[2], index);
        return std::array<double, 6>{vx, vy, vz, bx, by, bz};
    }

    pressure_condition_type pressureCondition_;
    double gamma_;
};

} // namespace PHARE::core

#endif
