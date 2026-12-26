// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

#include "Optimiser.h"
#include "RBConfigurationVertexPartition.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>

namespace {
struct ErrorHandler {
    igraph_error_handler_t *previous = igraph_set_error_handler(&igraph_error_handler_ignore);
    ~ErrorHandler() { igraph_set_error_handler(previous); }
};
} // namespace

extern "C" int dsplib_leiden(size_t nodes, const size_t *offsets, const uint32_t *neighbors,
                             const float *weights, double resolution, uint32_t seed,
                             uint32_t *labels, double *score, char *error,
                             size_t capacity) noexcept {
    try {
        ErrorHandler handler;
        std::vector<igraph_int_t> endpoints;
        std::vector<double> values;
        endpoints.reserve(offsets[nodes]);
        values.reserve(offsets[nodes] / 2);
        double total = 0;
        for (size_t i = 0; i < nodes; ++i) {
            for (size_t k = offsets[i]; k < offsets[i + 1]; ++k) {
                const auto j = neighbors[k];
                if (i > j)
                    continue;
                if (!std::isfinite(weights[k]))
                    throw std::invalid_argument("Nonfinite edge weight");
                // igraph counts an undirected loop twice in the vertex strength.
                const double w = i == j ? 0.5 * weights[k] : weights[k];
                endpoints.push_back(static_cast<igraph_int_t>(i));
                endpoints.push_back(j);
                values.push_back(w);
                total += w;
            }
        }
        if (nodes > static_cast<size_t>(IGRAPH_VCOUNT_MAX) ||
            values.size() > static_cast<size_t>(IGRAPH_ECOUNT_MAX))
            throw std::invalid_argument("Graph exceeds igraph index limits");
        auto edges =
            igraph_vector_int_view(endpoints.data(), static_cast<igraph_int_t>(endpoints.size()));
        igraph_t graph;
        const auto status =
            igraph_create(&graph, &edges, static_cast<igraph_int_t>(nodes), IGRAPH_UNDIRECTED);
        if (status != IGRAPH_SUCCESS)
            throw std::runtime_error(igraph_strerror(status));
        const std::unique_ptr<igraph_t, decltype(&igraph_destroy)> owner(&graph, &igraph_destroy);
        std::vector<igraph_int_t>().swap(endpoints);
        Graph weighted(&graph, values, std::vector<double>(nodes, 1.0));
        std::vector<double>().swap(values);
        RBConfigurationVertexPartition partition(&weighted, resolution);
        Optimiser optimiser;
        optimiser.set_rng_seed(seed);
        while (optimiser.optimise_partition(&partition) > 0.0) {
        }
        *score = partition.quality(resolution) / (2.0 * total);
        for (size_t i = 0; i < nodes; ++i) {
            const auto label = partition.membership(i);
            if (label >= nodes)
                throw std::runtime_error("Invalid community index");
            labels[i] = static_cast<uint32_t>(label);
        }
        return 0;
    } catch (const std::exception &e) {
        std::snprintf(error, capacity, "%s", e.what());
    } catch (...) {
        std::snprintf(error, capacity, "Unknown libleidenalg error");
    }
    return 1;
}
