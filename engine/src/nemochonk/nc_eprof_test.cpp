// CPU-only regression. Invoke in a fresh directory supplied by the caller.
#include "nc_eprof.hpp"
using namespace strata::nemochonk;
int main(int argc, char** argv) {
    if (argc != 2 || !std::filesystem::create_directory(argv[1])) return 2;
    const std::string p = std::string(argv[1]) + "/profile";
    std::vector<uint64_t> counts{1,2,3,4}, read;
    write_eprof_file(p, 2, 2, counts);
    if (!read_eprof_file(p, 2, 2, read) || read != counts) return 3;
    counts[0]++;
    write_eprof_file(p, 2, 2, counts);
    write_eprof_file(p, 1, 4, counts);
    if (!read_eprof_file(p, 2, 2, read) || read != counts) return 4;
    std::ofstream(p) << "routing-table";
    write_eprof_file(p, 2, 2, counts);
    std::string text;
    std::ifstream(p) >> text;
    if (text != "routing-table") return 5;
    std::filesystem::remove(p);
    std::filesystem::remove(argv[1]);
    return 0;
}
