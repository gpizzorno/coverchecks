// A replacement for rand() in the CD-DAWN reference program, linked in by -Drand=shim_rand, so that the program and
// the reimplementation can be given the same sequence of draws. The reference source itself is compiled unmodified.
#include <cstdlib>
static unsigned long long state = 0;
static bool started = false;
extern "C" int shim_rand(void) {
    if (!started) {
        const char* seed = std::getenv("CDDAWN_SEQ_SEED");
        state = seed ? std::strtoull(seed, nullptr, 10) : 1ULL;
        started = true;
    }
    state = (state * 1103515245ULL + 12345ULL) % 2147483648ULL;
    return (int)(state >> 8);
}
