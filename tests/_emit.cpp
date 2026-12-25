#include "univ/initial_data.h"
#include <fstream>
#include <iomanip>
int main() {
    using namespace threebody;
    DefaultSystem sys = make_default_system();
    ThreeLuminosities lum = thermal::default_luminosities();
    std::ofstream out("initial_data.txt");
    out << std::setprecision(17);
    out << "# 3body initial_data.txt  (numbers in M_sun, L_sun, AU, AU/yr; see README)\n";
    out << "m1=" << sys.masses[0] << "\nm2=" << sys.masses[1] << "\nm3=" << sys.masses[2] << "\n";
    out << "L1=" << lum[0] << "\nL2=" << lum[1] << "\nL3=" << lum[2] << "\n";
    const char* names[4] = {"S1", "S2", "S3", "P"};
    for (int b = 0; b < 4; ++b) {
        const OrbitState& o = sys.state.body[b];
        out << names[b] << "_r=" << o.r.x << " " << o.r.y << " " << o.r.z << "\n";
        out << names[b] << "_v=" << o.v.x << " " << o.v.y << " " << o.v.z << "\n";
    }
    return out.good() ? 0 : 1;
}
