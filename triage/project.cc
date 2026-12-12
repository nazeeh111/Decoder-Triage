// Marginalize the four Z checks per layer. No other detector bits or labels.
#include <array>
#include <cstdint>

extern "C" int project_z(const double* table, const std::uint8_t* x,
                         int rounds) {
    alignas(64) std::array<double, 16> v{};
    v[0] = 1;
    for (int t = 0; t <= rounds; ++t, table += 256) {
        int mask;
        if (t == 0 || t == rounds) {
            const auto* z = x + (t == 0 ? 0 : rounds * 8 - 4);
            mask = z[0] | z[1] << 1 | z[2] << 2 | z[3] << 3;
        } else {
            const auto* z = x + 8*t - 4;
            mask = z[1] | z[3] << 1 | z[4] << 2 | z[6] << 3;
        }
        alignas(64) std::array<double, 16> w{};
        for (int i = 0; i < 16; ++i) {
            const double s = v[i ^ mask];
            for (int j = 0; j < 16; ++j)
                w[j] += s * table[16*i + j];
        }
        v = w;
    }
    return v[0] < 0;
}
