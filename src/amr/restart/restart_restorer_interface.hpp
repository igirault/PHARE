#ifndef PHARE_AMR_RESTART_RESTART_RESTORER_INTERFACE_HPP
#define PHARE_AMR_RESTART_RESTART_RESTORER_INTERFACE_HPP

#include <SAMRAI/hier/BoxContainer.h>
#include <SAMRAI/hier/PatchHierarchy.h>

#include <vector>

namespace PHARE::amr
{
struct IRestartRestorer
{
    virtual ~IRestartRestorer()                                                    = default;
    virtual bool covers(int levelNumber) const                                     = 0;
    virtual void restore(SAMRAI::hier::PatchHierarchy& hierarchy, int levelNumber) = 0;
    virtual double levelDtMax(int levelNumber) const                               = 0;
    virtual std::vector<SAMRAI::hier::BoxContainer> writtenLevelBoxes() const      = 0;
};
} // namespace PHARE::amr

#endif
