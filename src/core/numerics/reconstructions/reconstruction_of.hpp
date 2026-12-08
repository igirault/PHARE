#ifndef PHARE_CORE_NUMERICS_RECONSTRUCTIONS_RECONSTRUCTION_OF_HPP
#define PHARE_CORE_NUMERICS_RECONSTRUCTIONS_RECONSTRUCTION_OF_HPP

#include "core/models/options/mhd_options_def.hpp"

namespace PHARE::core
{
struct MinModLimiter;
struct VanLeerLimiter;

template<typename GridLayout, typename SlopeLimiter>
class ConstantReconstruction;

template<typename GridLayout, typename SlopeLimiter>
class LinearReconstruction;

template<typename GridLayout, typename SlopeLimiter>
class WENO3Reconstruction;

template<typename GridLayout, typename SlopeLimiter>
class WENOZReconstruction;

template<typename GridLayout, typename SlopeLimiter>
class MP5Reconstruction;


template<MHDOpts::ReconstructionScheme S>
struct ReconstructionOf;

template<>
struct ReconstructionOf<MHDOpts::ReconstructionScheme::Constant>
{
    template<typename Layout>
    using type = ConstantReconstruction<Layout, void>;
};

template<>
struct ReconstructionOf<MHDOpts::ReconstructionScheme::LinearVanLeer>
{
    template<typename Layout>
    using type = LinearReconstruction<Layout, VanLeerLimiter>;
};

template<>
struct ReconstructionOf<MHDOpts::ReconstructionScheme::LinearMinMod>
{
    template<typename Layout>
    using type = LinearReconstruction<Layout, MinModLimiter>;
};

template<>
struct ReconstructionOf<MHDOpts::ReconstructionScheme::WENO3>
{
    template<typename Layout>
    using type = WENO3Reconstruction<Layout, void>;
};

template<>
struct ReconstructionOf<MHDOpts::ReconstructionScheme::WENOZ>
{
    template<typename Layout>
    using type = WENOZReconstruction<Layout, void>;
};

template<>
struct ReconstructionOf<MHDOpts::ReconstructionScheme::MP5>
{
    template<typename Layout>
    using type = MP5Reconstruction<Layout, void>;
};

} // namespace PHARE::core

#endif
