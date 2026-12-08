#ifndef PHARE_CORE_NUMERICS_RECONSTRUCTIONS_RECONSTRUCTION_SCHEME_HPP
#define PHARE_CORE_NUMERICS_RECONSTRUCTIONS_RECONSTRUCTION_SCHEME_HPP

#include "core/models/options/mhd_options_def.hpp"
#include "core/utilities/ghost_width_calculator.hpp"
#include "core/utilities/meta/constexprifier.hpp"

#include "core/numerics/reconstructions/reconstruction_nghosts.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>

namespace PHARE::core
{

inline constexpr std::size_t nbrReconstructionSchemes
    = static_cast<std::size_t>(MHDOpts::ReconstructionScheme::count);

inline constexpr std::array<char const*, nbrReconstructionSchemes> reconstructionSchemeNames{
    "constant", "linear_vanleer", "linear_minmod", "weno3", "wenoz", "mp5"};

template<std::size_t... Is>
constexpr auto reconstructionGhostWidths_(std::index_sequence<Is...>)
{
    return std::array{nbrGhostsFromReconstruction<
        MHDOpts::reconstruction_nghosts_v<static_cast<MHDOpts::ReconstructionScheme>(Is)>>()...};
}

inline constexpr auto reconstructionGhostWidths
    = reconstructionGhostWidths_(std::make_index_sequence<nbrReconstructionSchemes>{});


template<std::size_t ghosts>
constexpr auto reconstructionSchemesOfWidth()
{
    constexpr std::size_t size = [] {
        std::size_t n = 0;
        for (auto const width : reconstructionGhostWidths)
            n += width == ghosts;
        return n;
    }();

    std::array<MHDOpts::ReconstructionScheme, size> schemes{};
    std::size_t j = 0;
    for (std::size_t i = 0; i < nbrReconstructionSchemes; ++i)
        if (reconstructionGhostWidths[i] == ghosts)
            schemes[j++] = static_cast<MHDOpts::ReconstructionScheme>(i);
    return schemes;
}


template<std::size_t ghosts>
struct ReconstructionSchemeFor
{
    MHDOpts::ReconstructionScheme value;
};


template<std::size_t ghosts>
struct ConstexprLift<ReconstructionSchemeFor<ghosts>>
{
    static constexpr auto schemes = reconstructionSchemesOfWidth<ghosts>();
    static_assert(schemes.size() > 0, "no MHD reconstruction scheme needs this ghost width");

    static auto lift(ReconstructionSchemeFor<ghosts> const& scheme)
    {
        return lift_(scheme.value, std::make_index_sequence<schemes.size()>{});
    }

private:
    template<std::size_t... Is>
    using Variant
        = std::variant<std::integral_constant<MHDOpts::ReconstructionScheme, schemes[Is]>...>;

    template<std::size_t... Is>
    static Variant<Is...> lift_(MHDOpts::ReconstructionScheme const value,
                                std::index_sequence<Is...>)
    {
        Variant<Is...> result;
        if (((value == schemes[Is]
                  ? (result = std::integral_constant<MHDOpts::ReconstructionScheme, schemes[Is]>{},
                     true)
                  : false)
             or ...))
            return result;

        auto const index  = static_cast<std::size_t>(value);
        auto const scheme = index < nbrReconstructionSchemes
                                ? std::string{reconstructionSchemeNames[index]}
                                      + " (needs ghost width "
                                      + std::to_string(reconstructionGhostWidths[index]) + ")"
                                : "unknown (" + std::to_string(index) + ")";

        std::string allowed;
        for (std::size_t i = 0; i < schemes.size(); ++i)
            allowed
                += (i ? ", " : "")
                   + std::string{reconstructionSchemeNames[static_cast<std::size_t>(schemes[i])]};

        throw std::runtime_error("MHD reconstruction " + scheme
                                 + " is not built in this module, whose MHD ghost width is "
                                 + std::to_string(ghosts) + ", allowed: " + allowed);
    }
};

} // namespace PHARE::core

#endif
