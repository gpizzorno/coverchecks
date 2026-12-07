# WECAN and aLSEC

`coverchecks/methods/wecan.py` drives the R package WECAN, which depends on a second, aLSEC. Both come from GitHub, and their sources are kept here, pinned to a commit. `scripts/build_wecan_rlib.sh` rebuilds the library from these tarballs into `rlib/` in the tools folder (`coverchecks/tools.py`), per user and machine.

**WECAN** (Li and Sewell 2025)

| | |
|---|---|
| file | `WECAN-8d9a3490531d3891d5b249256b3ca6282e5b09a8.tar.gz` |
| size | 21,722 bytes |
| SHA256 | `7eabb9453820697892d2692a1ded878c403765dd02cfcf26a5d4b38fe2568c0a` |
| retrieved | 2026-10-16, from <https://github.com/HaominLi7/WECAN>, the head of its default branch |
| commit | `8d9a3490531d3891d5b249256b3ca6282e5b09a8` |
| version | 0.0.0.9000 |
| licence | MIT (the archive carries `LICENSE`) |

**aLSEC** (Pham and Sewell 2024)

| | |
|---|---|
| file | `aLSEC-d13d954d2c03aa88130ded81409aac0094688000.tar.gz` |
| size | 3,147,685 bytes |
| SHA256 | `f0f2293bff8986bf43b18c391f4f84d0767670bc764ecc26c3156e2badfb4d6b` |
| retrieved | 2026-10-16, from <https://github.com/hanhtdpham/aLSEC>, the head of its default branch |
| commit | `d13d954d2c03aa88130ded81409aac0094688000` |
| version | 0.1.0 |
| licence | MIT (the archive carries `LICENSE`) |

The installed-version table in `docs/wecan_setup.md` is the cross-check (WECAN 0.0.0.9000, aLSEC 0.1.0), and each build writes `rlib/MANIFEST.json` to record what it installed. The tarballs are the authors' code, unmodified. The two local changes needed by the install, WECAN's MASS pin relaxed by one patch level and its C++ standard raised to C++17 (`docs/wecan_setup.md`, "Two Local Modifications"), are applied by the build script at build time.
