// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

#include "Infomap.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <mutex>
#include <random>
#include <stdexcept>

namespace {
// Infomap shuffles nodes with inclusive integer draws. The C++ standard leaves
// the mapping from engine bits to that interval up to each library. Use Lemire's
// multiply-and-reject method (2019, Algorithm 5) to match the reference trials.
struct TrialRandom {
    std::mt19937 engine;

    void seed(unsigned int value) { engine.seed(value); }

    unsigned int randInt(unsigned int low, unsigned int high) {
        const uint64_t width = uint64_t{high} - low + 1;
        uint64_t product = engine() * width;
        if (static_cast<uint32_t>(product) < width) {
            const auto threshold = (uint64_t{1} << 32) % width;
            while (static_cast<uint32_t>(product) < threshold)
                product = engine() * width;
        }
        return low + static_cast<unsigned int>(product >> 32);
    }
};
} // namespace

extern "C" int dsplib_infomap(size_t nodes, const size_t *offsets, const uint32_t *neighbors,
                              const float *weights, uint32_t seed, uint32_t trials,
                              uint32_t core_limit, double node_threshold, uint32_t tune_limit,
                              double relative_threshold, uint32_t *labels, double *lengths,
                              double *best, double *one_level, char *error,
                              size_t capacity) noexcept {
    try {
        // Infomap shares its console and trial settings between instances.
        static std::mutex mutex;
        const std::lock_guard<std::mutex> guard(mutex);
        infomap::Config config("--two-level --silent");
        config.seedToRandomNumberGenerator = seed;
        config.numTrials = trials;
        config.coreLoopLimit = core_limit;
        config.minimumSingleNodeCodelengthImprovement = node_threshold;
        config.tuneIterationLimit = tune_limit;
        config.minimumRelativeTuneIterationImprovement = relative_threshold;
        infomap::InfomapWrapper model(config);
        model.setRandomEngine(TrialRandom{});
        for (size_t i = 0; i < nodes; ++i) {
            for (size_t k = offsets[i]; k < offsets[i + 1]; ++k) {
                if (i <= neighbors[k]) {
                    model.addLink(static_cast<uint32_t>(i), neighbors[k],
                                  static_cast<double>(weights[k]));
                }
            }
        }
        model.run();
        for (const auto &entry : model.getModules()) {
            if (entry.first >= nodes || !entry.second || entry.second > nodes) {
                throw std::runtime_error("Invalid Infomap module assignment");
            }
            labels[entry.first] = entry.second - 1;
        }
        const auto &values = model.codelengths();
        if (values.size() != trials) {
            throw std::runtime_error("Incomplete Infomap trials");
        }
        std::copy(values.begin(), values.end(), lengths);
        *best = model.codelength();
        *one_level = model.getOneLevelCodelength();
        return 0;
    } catch (const std::exception &e) {
        std::snprintf(error, capacity, "%s", e.what());
    } catch (...) {
        std::snprintf(error, capacity, "Unknown Infomap error");
    }
    return 1;
}
