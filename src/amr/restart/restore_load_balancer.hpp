#ifndef PHARE_AMR_RESTART_RESTORE_LOAD_BALANCER_HPP
#define PHARE_AMR_RESTART_RESTORE_LOAD_BALANCER_HPP

#include <SAMRAI/mesh/CascadePartitioner.h>
#include <SAMRAI/mesh/LoadBalanceStrategy.h>
#include <SAMRAI/tbox/MemoryDatabase.h>

#include <memory>

namespace PHARE::amr
{
class RestoreLoadBalancer final : public SAMRAI::mesh::LoadBalanceStrategy
{
public:
    RestoreLoadBalancer(std::shared_ptr<SAMRAI::mesh::CascadePartitioner> workload,
                        SAMRAI::tbox::Dimension const& dim, double const tolerance)
        : workload_{std::move(workload)}
    {
        auto db = std::make_shared<SAMRAI::tbox::MemoryDatabase>("RestoreLoadBalancerDB");
        db->putDouble("flexible_load_tolerance", tolerance);
        cells_ = std::make_shared<SAMRAI::mesh::CascadePartitioner>(dim, "RestoreLoadBalancer", db);
        cells_->setSAMRAI_MPI(SAMRAI::tbox::SAMRAI_MPI::getSAMRAIWorld());
    }

    void restored() { restoring_ = false; }

    bool getLoadBalanceDependsOnPatchData(int const level_number) const override
    {
        return current_().getLoadBalanceDependsOnPatchData(level_number);
    }

    void loadBalanceBoxLevel(SAMRAI::hier::BoxLevel& balance_box_level,
                             SAMRAI::hier::Connector* balance_to_anchor,
                             std::shared_ptr<SAMRAI::hier::PatchHierarchy> const& hierarchy,
                             int const level_number, SAMRAI::hier::IntVector const& min_size,
                             SAMRAI::hier::IntVector const& max_size,
                             SAMRAI::hier::BoxLevel const& domain_box_level,
                             SAMRAI::hier::IntVector const& bad_interval,
                             SAMRAI::hier::IntVector const& cut_factor,
                             SAMRAI::tbox::RankGroup const& rank_group) const override
    {
        current_().loadBalanceBoxLevel(balance_box_level, balance_to_anchor, hierarchy,
                                       level_number, min_size, max_size, domain_box_level,
                                       bad_interval, cut_factor, rank_group);
    }

    void setWorkloadPatchDataIndex(int const data_id, int const level_number) override
    {
        workload_->setWorkloadPatchDataIndex(data_id, level_number);
    }

private:
    SAMRAI::mesh::CascadePartitioner const& current_() const
    {
        return restoring_ ? *cells_ : *workload_;
    }

    std::shared_ptr<SAMRAI::mesh::CascadePartitioner> workload_;
    std::shared_ptr<SAMRAI::mesh::CascadePartitioner> cells_;
    bool restoring_ = true;
};

} // namespace PHARE::amr

#endif
