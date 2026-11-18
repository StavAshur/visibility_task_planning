#pragma once

#include <algorithm>
#include <iostream>
#include <limits>
#include <vector>

#include "tsp2d/Environment.h"
#include "tsp2d/Geometry.h"

/**
 * @file TravelMetric.h
 * @brief Exact shortest obstacle-avoiding travel costs between the tour's
 *        candidate stops -- the 2D counterpart of GraphManager::metricClosure().
 *
 * WHY A VISIBILITY GRAPH. For a point robot among polygonal obstacles, every
 * shortest path is a polyline whose interior vertices are obstacle corners.
 * So the graph whose nodes are {query points} u {usable rectangle corners},
 * with an edge wherever the straight segment is clear, contains every shortest
 * path, and Dijkstra on it is exact. The 3D pipeline prices legs on a sampled
 * roadmap; this is what that roadmap would converge to.
 *
 * USABLE CORNERS. A corner that lies outside the bounds, or strictly inside
 * another (overlapping) rectangle, can never be on a free path and is left
 * out. Corners on another rectangle's boundary are kept.
 *
 * COST. With Q query points and C corners, V = Q + C: O(V^2 * #rects) segment
 * tests to build the graph, then one O(V^2) dense Dijkstra per QUERY point
 * (corners are never sources). Instances of a few hundred viewpoints take well
 * under a second.
 */

namespace tsp2d {

/**
 * @brief All-pairs costs over the query points, with the paths behind them.
 *
 * Index spaces: a QUERY index is a position in `points` (and a row of `cost`);
 * a GRAPH index is a position in `graph_nodes`, whose first Q entries are the
 * query points in order, followed by the usable corners.
 */
struct Closure {
    std::vector<Point> points;                 ///< the query points
    std::vector<Point> graph_nodes;            ///< query points, then corners
    std::vector<std::vector<double> > cost;    ///< Q x Q shortest path lengths
    /// pred[s][v] = predecessor of graph node v on the shortest path from query
    /// point s, or -1 for s itself and for unreachable nodes.
    std::vector<std::vector<int> > pred;
};

/**
 * @brief Build the closure over `query` (plan sec. 1). All query points must
 *        be free; that is checked here rather than assumed.
 */
inline bool buildClosure(const Environment& env, const std::vector<Point>& query,
                         Closure& out) {
    out = Closure();
    const double inf = std::numeric_limits<double>::infinity();

    for (size_t i = 0; i < query.size(); ++i) {
        if (!isFree(env, query[i])) {
            std::cerr << "[TravelMetric] Error: query point " << i << " at ("
                      << query[i].x << ", " << query[i].y << ") is not in free"
                      << " space." << std::endl;
            return false;
        }
    }

    out.points = query;
    out.graph_nodes = query;
    for (size_t r = 0; r < env.obstacles.size(); ++r) {
        const Rect& R = env.obstacles[r];
        const Point corners[4] = {makePoint(R.xmin, R.ymin), makePoint(R.xmax, R.ymin),
                                  makePoint(R.xmax, R.ymax), makePoint(R.xmin, R.ymax)};
        for (int c = 0; c < 4; ++c) {
            if (isFree(env, corners[c])) out.graph_nodes.push_back(corners[c]);
        }
    }

    const int Q = static_cast<int>(query.size());
    const int V = static_cast<int>(out.graph_nodes.size());

    // Dense weighted adjacency; inf = blocked.
    std::vector<std::vector<double> > w(V, std::vector<double>(V, inf));
    for (int a = 0; a < V; ++a) {
        w[a][a] = 0.0;
        for (int b = a + 1; b < V; ++b) {
            if (segmentFree(env, out.graph_nodes[a], out.graph_nodes[b])) {
                const double d = dist(out.graph_nodes[a], out.graph_nodes[b]);
                w[a][b] = d;
                w[b][a] = d;
            }
        }
    }

    out.cost.assign(Q, std::vector<double>(Q, inf));
    out.pred.assign(Q, std::vector<int>(V, -1));
    std::vector<double> d(V);
    std::vector<char> done(V);
    for (int s = 0; s < Q; ++s) {
        std::fill(d.begin(), d.end(), inf);
        std::fill(done.begin(), done.end(), 0);
        d[s] = 0.0;
        for (int it = 0; it < V; ++it) {
            // Lowest index wins ties, so paths are reproducible.
            int u = -1;
            for (int v = 0; v < V; ++v) {
                if (!done[v] && d[v] < inf && (u < 0 || d[v] < d[u])) u = v;
            }
            if (u < 0) break;   // the rest is unreachable from s
            done[u] = 1;
            for (int v = 0; v < V; ++v) {
                if (done[v] || w[u][v] == inf) continue;
                const double nd = d[u] + w[u][v];
                if (nd < d[v]) {
                    d[v] = nd;
                    out.pred[s][v] = u;
                }
            }
        }
        for (int t = 0; t < Q; ++t) out.cost[s][t] = d[t];
    }
    return true;
}

/**
 * @brief The polyline from query point i to query point j, both endpoints
 *        included. Empty if j is unreachable from i.
 */
inline std::vector<Point> closurePath(const Closure& c, int i, int j) {
    std::vector<Point> path;
    if (i == j) {
        path.push_back(c.points[i]);
        return path;
    }
    if (!(c.cost[i][j] < std::numeric_limits<double>::infinity())) return path;
    for (int v = j; v != -1; v = c.pred[i][v]) path.push_back(c.graph_nodes[v]);
    std::reverse(path.begin(), path.end());
    return path;
}

} // namespace tsp2d
