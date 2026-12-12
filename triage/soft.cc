// Signed and unsigned evidence on the same four-check projection.
#include <array>
#include <cstdint>

extern "C" double posterior(const double* table, const std::uint8_t* x, int r) {
    alignas(64) std::array<double, 32> v{};
    v[0] = v[1] = 1.;
    for (int t = 0; t <= r; ++t, table += 512) {
        const bool edge = t == 0 || t == r;
        const auto* z = x + 8*t - (t != 0 ? 4 : 0);
        const int u = edge ? ((z[0]!=0) | (z[1]!=0)<<1 | (z[2]!=0)<<2 | (z[3]!=0)<<3)
                           : ((z[1]!=0) | (z[3]!=0)<<1 | (z[4]!=0)<<2 | (z[6]!=0)<<3);
        alignas(64) std::array<double, 32> w{};
        for (int i=0; i<16; ++i) {
            const double weight = v[2*(i^u)], norm = v[2*(i^u)+1];
            for (int j=0; j<32; j+=2) {
                w[j] += weight * table[32*i+j];
                w[j+1] += norm * table[32*i+j+1];
            }
        }
        v = w;
    }
    return v[0] / v[1];
}
