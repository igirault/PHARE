#ifndef PHARE_AMR_SCOPE_TIMING_HPP
#define PHARE_AMR_SCOPE_TIMING_HPP

#include "core/logger.hpp"

#include "mpi/mpi_utils.hpp"

#include <mpi.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <system_error>
#include <utility>

namespace PHARE::amr::scope_timing
{

inline bool active()
{
#if PHARE_HAVE_PHLOP
    return phlop::scope_timer().active;
#else
    return false;
#endif
}

inline bool barriers()
{
    static bool const enabled = [] {
        auto const* env = std::getenv("PHARE_SCOPE_TIMING_BARRIER");
        return env != nullptr and std::string{env} == "1";
    }();
    return enabled and active();
}

inline void barrier()
{
    MPI_Barrier(MPI_COMM_WORLD);
}

struct Window
{
    std::size_t first  = 0;
    std::size_t length = 0;
    std::size_t period = 0;
    bool enabled       = false;

    static Window fromEnv()
    {
        Window w;
        auto const* env = std::getenv("PHARE_SCOPE_TIMING_WINDOW");
        if (env == nullptr)
            return w;
        unsigned long a = 0, n = 0, p = 0;
        if (std::sscanf(env, "%lu:%lu:%lu", &a, &n, &p) >= 2 and n > 0)
        {
            w.first   = a;
            w.length  = n;
            w.period  = p;
            w.enabled = true;
        }
        return w;
    }

    bool contains(std::size_t const step) const
    {
        if (step < first)
            return false;
        auto const offset = step - first;
        if (period == 0)
            return offset < length;
        return offset % period < length;
    }

    std::size_t index(std::size_t const step) const
    {
        return period == 0 ? 0 : (step - first) / period;
    }
};

inline void onCoarseStep()
{
#if PHARE_HAVE_PHLOP
    static Window const window = Window::fromEnv();
    static std::size_t step    = 0;
    if (!window.enabled)
        return;
    auto& man       = phlop::scope_timer();
    bool const want = window.contains(step);
    if (want and !man.active)
    {
        std::string const dir = ".phare/timings";
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        man.file_name(dir + "/rank." + std::to_string(mpi::rank()) + ".w"
                      + std::to_string(window.index(step)) + ".s" + std::to_string(step) + ".txt");
#if defined(_PHLOP_TIMER_EXPORTED_) && _PHLOP_TIMER_EXPORTED_ == 2
        phlop::threaded::ScopeTimerMan::local().report_stack_ptr = nullptr;
#else
        man.report_stack_ptr = nullptr;
#endif
        man.init();
    }
    else if (!want and man.active)
        man.shutdown();
    ++step;
#endif
}

template<int L, typename Fn>
decltype(auto) inLevel_(Fn&& fn)
{
    PHARE_LOG_SCOPE(1, "level" + std::to_string(L));
    return std::forward<Fn>(fn)();
}

template<typename Fn>
decltype(auto) inLevel(int const level, Fn&& fn)
{
    switch (level)
    {
        case 0: return inLevel_<0>(std::forward<Fn>(fn));
        case 1: return inLevel_<1>(std::forward<Fn>(fn));
        case 2: return inLevel_<2>(std::forward<Fn>(fn));
        case 3: return inLevel_<3>(std::forward<Fn>(fn));
        case 4: return inLevel_<4>(std::forward<Fn>(fn));
        case 5: return inLevel_<5>(std::forward<Fn>(fn));
        default: return std::forward<Fn>(fn)();
    }
}

} // namespace PHARE::amr::scope_timing

#endif
