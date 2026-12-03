// Write group masses for a periodic friends-of-friends search on raw HPZ positions.

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace fs = std::filesystem;
using Index = uint32_t;
using Position = std::array<double, 3>;
constexpr Index end = std::numeric_limits<Index>::max();
constexpr auto relaxed = std::memory_order_relaxed;

std::vector<Position> read_positions(const fs::path &directory, double box) {
    const auto bytes = fs::file_size(directory / "xx.f32");
    if (!bytes || bytes % sizeof(float) || bytes / sizeof(float) >= end)
        throw std::runtime_error("Position file requires a nonzero uint32 particle count");
    std::vector<Position> positions(bytes / sizeof(float));
    std::vector<float> block(1 << 20);
    const char *names[] = {"xx.f32", "yy.f32", "zz.f32"};
    for (int axis = 0; axis < 3; ++axis) {
        const auto path = directory / names[axis];
        if (fs::file_size(path) != bytes)
            throw std::runtime_error("Position field lengths differ");
        std::ifstream stream(path, std::ios::binary);
        for (size_t offset = 0; offset < positions.size(); offset += block.size()) {
            const auto count = std::min(block.size(), positions.size() - offset);
            if (!stream.read(reinterpret_cast<char *>(block.data()), count * sizeof(float)))
                throw std::runtime_error("Cannot read " + path.string());
            for (size_t i = 0; i < count; ++i) {
                double value = block[i];
                if (!std::isfinite(value))
                    throw std::runtime_error("Position fields must contain finite values");
                if (value < 0 || value >= box) {
                    value = std::fmod(value, box);
                    if (value < 0)
                        value += box;
                }
                positions[offset + i][axis] = value < box ? value : 0.0;
            }
        }
    }
    return positions;
}

using Parents = std::vector<std::atomic<Index>>;

Index root(Index node, const Parents &parents) {
    Index parent;
    while ((parent = parents[node].load(relaxed)) != node)
        node = parent;
    return node;
}

void link(Index left, Index right, Parents &parents) {
    for (;;) {
        left = root(left, parents);
        right = root(right, parents);
        if (left == right)
            return;
        const Index higher = std::max(left, right);
        Index expected = higher;
        // Move only roots and always point to a lower index, including during concurrent unions.
        if (parents[higher].compare_exchange_weak(expected, std::min(left, right), relaxed))
            return;
    }
}

bool linked(const Position &left, const Position &right, double box, double radius2) {
    double distance2 = 0;
    for (int axis = 0; axis < 3; ++axis) {
        const double delta = std::abs(left[axis] - right[axis]);
        const double distance = std::min(delta, box - delta);
        distance2 += distance * distance;
    }
    return distance2 <= radius2;
}

std::vector<std::atomic<Index>> find_groups(const std::vector<Position> &positions, double box, double radius) {
    // Cells are at least one linking length wide, so only adjacent cells can share an edge.
    const int limit = static_cast<int>(std::ceil(std::cbrt(positions.size())));
    const int candidate = static_cast<int>(std::min(double(limit), std::floor(box / radius)));
    const int side = candidate >= 3 ? candidate : 1;
    const size_t cells = size_t(side) * side * side;
    const auto cell_id = [side](int x, int y, int z) { return (size_t(x) * side + y) * side + z; };
    const auto coordinate = [scale = side / box, side](double value) {
        return std::min(side - 1, static_cast<int>(value * scale));
    };
    const auto periodic = [side](int index) { return (index + side) % side; };

    Parents parents(positions.size());
    std::vector<std::atomic<Index>> heads(cells);
    std::vector<Index> next(positions.size());
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < cells; ++i)
        heads[i].store(end, relaxed);
    #pragma omp parallel for schedule(static)
    for (Index i = 0; i < positions.size(); ++i) {
        const auto &[x, y, z] = positions[i];
        const auto cell = cell_id(coordinate(x), coordinate(y), coordinate(z));
        parents[i].store(i, relaxed);
        next[i] = heads[cell].exchange(i, relaxed);
    }

    // A cell containing one distinct position needs only one representative in distance checks.
    std::vector<uint8_t> identical(cells);
    #pragma omp parallel for schedule(dynamic, 1024)
    for (size_t cell = 0; cell < cells; ++cell) {
        const Index head = heads[cell].load(relaxed);
        if (head == end)
            continue;
        Index i = next[head];
        while (i != end && positions[i] == positions[head])
            i = next[i];
        if (i == end) {
            identical[cell] = 1;
            for (i = next[head]; i != end; i = next[i])
                link(head, i, parents);
        }
    }

    const double radius2 = radius * radius;
    std::clog << "Linking " << positions.size() << " particles on a " << side << "^3 cell grid\n";
    const auto compare = [&](Index left, Index right, bool single) {
        for (; right != end; right = single ? end : next[right])
            if (linked(positions[left], positions[right], box, radius2))
                link(left, right, parents);
    };
    #pragma omp parallel for schedule(dynamic, 1024)
    for (size_t cell = 0; cell < cells; ++cell) {
        const Index head = heads[cell].load(relaxed);
        if (head == end)
            continue;
        if (!identical[cell])
            for (Index i = head; i != end; i = next[i])
                compare(i, next[i], false);
        if (side == 1)
            continue;
        const int x = cell / (size_t(side) * side), y = cell / side % side, z = cell % side;
        // Visit only the positive lexicographic half of the 26 neighbors.
        for (int dx = 0; dx <= 1; ++dx)
            for (int dy = dx == 0 ? 0 : -1; dy <= 1; ++dy)
                for (int dz = dx == 0 && dy == 0 ? 1 : -1; dz <= 1; ++dz) {
                    const auto neighbor = cell_id(periodic(x + dx), periodic(y + dy), periodic(z + dz));
                    const Index first = heads[neighbor].load(relaxed);
                    if (first != end)
                        for (Index i = head; i != end; i = identical[cell] ? end : next[i])
                            compare(i, first, identical[neighbor]);
                }
    }
    std::vector<std::atomic<Index>> counts(positions.size());
    #pragma omp parallel for schedule(static)
    for (Index i = 0; i < positions.size(); ++i)
        counts[i].store(0, relaxed);
    #pragma omp parallel for schedule(static)
    for (Index i = 0; i < positions.size(); ++i)
        counts[root(i, parents)].fetch_add(1, relaxed);
    return counts;
}

int main(int argc, char **argv) try {
    if (argc != 7)
        throw std::invalid_argument("Usage: halo_catalog SNAPSHOT OUTPUT BOX LINKING_LENGTH PARTICLE_MASS MIN_MEMBERS");
    const double box = std::stod(argv[3]), radius = std::stod(argv[4]), mass = std::stod(argv[5]);
    const long minimum = std::stol(argv[6]);
    if (!std::isfinite(box) || box <= 0 || !std::isfinite(radius) || radius <= 0 || radius >= box / 2 ||
        !std::isfinite(mass) || mass <= 0 || minimum <= 0)
        throw std::invalid_argument("Use finite positive parameters and a linking length below half the box size");
    const auto groups = find_groups(read_positions(argv[1], box), box, radius);
    std::ofstream output(argv[2]);
    output << std::setprecision(17);
    uint64_t halos = 0, members = 0, particles = 0;
    for (const auto &group : groups) {
        const Index count = group.load(relaxed);
        particles += count;
        if (count >= static_cast<uint64_t>(minimum)) {
            output << count * mass << '\n';
            ++halos;
            members += count;
        }
    }
    output.close();
    if (!output || particles != groups.size())
        throw std::runtime_error("Could not write a complete halo catalog");
    std::cout << halos << " halos with " << members << " members\n";
    return 0;
} catch (const std::exception &error) {
    std::cerr << "halo_catalog: " << error.what() << '\n';
    return 1;
}
