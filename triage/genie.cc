// Three forward recurrences. Bits outside Z-check positions are never read.
#include <array>
#include <cstdint>

static int read_z(const std::uint8_t* x, int t, int r) {
    if (t > r) return 0;
    const auto* z = x + 8*t - (t != 0 ? 4 : 0);
    if (t == 0 || t == r)
        return (z[0]!=0) | (z[1]!=0)<<1 | (z[2]!=0)<<2 | (z[3]!=0)<<3;
    return (z[1]!=0) | (z[3]!=0)<<1 | (z[4]!=0)<<2 | (z[6]!=0)<<3;
}

extern "C" double block_bound(const double* tab, const std::uint8_t* x,
                               int r, double* reliability) {
    alignas(64) std::array<double, 48> v{};
    v[0] = v[1] = v[2] = 1.;
    for (int t = 0; t <= r; t += 2, tab += 256*48) {
        int obs = read_z(x, t, r) + 16*read_z(x, t+1, r);
        alignas(64) std::array<double, 48> w{};
        for (int i=0; i<16; ++i) {
            const auto* row = tab + 48*(i^obs);
            for (int j=0; j<48; j+=3) {
                w[j]   += v[3*i]   * row[j];
                w[j+1] += v[3*i+1] * row[j+1];
                w[j+2] += v[3*i+2] * row[j+2];
            }
        }
        v = w;
    }
    *reliability = v[2]/v[0];
    return v[1]/v[0];
}
