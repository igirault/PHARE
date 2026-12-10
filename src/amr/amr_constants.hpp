#ifndef PHARE_AMR_CONSTANTS_HPP
#define PHARE_AMR_CONSTANTS_HPP

#include <cstddef>

namespace PHARE::amr
{

static std::size_t constexpr refinementRatio = 2;

static std::size_t constexpr MAX_LEVEL_IDX = 9; // 10 levels

static int constexpr TILE_SIZE = 8;

} // namespace PHARE::amr


#endif // PHARE_AMR_CONSTANTS_HPP
