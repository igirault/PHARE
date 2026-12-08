#ifndef PHARE_CORE_NUMERICS_RIEMANN_SOLVERS_RIEMANN_SOLVER_OF_HPP
#define PHARE_CORE_NUMERICS_RIEMANN_SOLVERS_RIEMANN_SOLVER_OF_HPP

#include "core/models/options/mhd_options_def.hpp"

namespace PHARE::core
{
class Rusanov;
class HLL;
class HLLD;


template<MHDOpts::RiemannSolverType T>
struct RiemannSolverOf;

template<>
struct RiemannSolverOf<MHDOpts::RiemannSolverType::Rusanov>
{
    using type = Rusanov;
};

template<>
struct RiemannSolverOf<MHDOpts::RiemannSolverType::HLL>
{
    using type = HLL;
};

template<>
struct RiemannSolverOf<MHDOpts::RiemannSolverType::HLLD>
{
    using type = HLLD;
};

} // namespace PHARE::core

#endif
