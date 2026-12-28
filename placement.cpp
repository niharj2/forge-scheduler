#include <cstddef>
#include <vector>

// Inputs are ordered by job priority / arrival and worker registration.
// One exclusive device per worker. Return the job assigned to the polling worker.
extern "C" int select_job(const int* requests, int jobs, const int* capacity,
                          int workers, int caller, bool fifo) {
    std::vector<bool> used(workers);
    for (int j = 0; j < jobs; ++j) {
        int best = -1;
        for (int w = 0; w < workers; ++w) {
            if (used[w] || capacity[w] < requests[j]) continue;
            if (best < 0 || capacity[w] < capacity[best]) best = w;
            if (fifo) break;
        }
        if (best < 0) {
            if (fifo) break;
            continue;
        }
        if (best == caller) return j;
        used[best] = true;
    }
    return -1;
}
