# OSLOM 2.5

`coverchecks/methods/oslom.py` runs OSLOM through its authors' compiled binaries, `oslom_dir` and `oslom_undir`, as a subprocess,
unmodified. `scripts/build_oslom.sh` builds them from the authors' distribution into `oslom2/` in the tools folder (`coverchecks/tools.py`). The
distribution is not in this repository since it carries no licence. This file records which
the archive used to generate the results in the papers, so that a copy obtained elsewhere can be checked.

| | |
|---|---|
| file | `OSLOM2.tar.gz` |
| size | 892,634 bytes |
| SHA256 | `3d1ff087449dbb715d1f74f37a5e064d0b61bfba29d64411e4f454d407d96d5e` |
| version | OSLOM v2.5 (`Sources_2_5/`) |
| source | <https://oslom.org/code/OSLOM2.tar.gz> |
| archived copy | <https://web.archive.org/web/2016/http://www.oslom.org/code/OSLOM2.tar.gz> |

Both sources served this exact archive on 2026-11-21. The authors' site has not been updated in years, and the
archive behind its URL has been replaced at least once without the version number changing.

```sh
bash scripts/build_oslom.sh                                          # downloads from the source above
OSLOM_TARBALL=/path/to/OSLOM2.tar.gz bash scripts/build_oslom.sh     # builds from a local copy
OSLOM_URL=<archived copy> bash scripts/build_oslom.sh                # downloads from the archived copy
shasum -a 256 /path/to/OSLOM2.tar.gz                                 # checks a copy by hand
```

If a copy exists at `vendor/oslom/OSLOM2.tar.gz`, it is used instead of a download.

## Licence

The distribution carries no licence file. Its ReadMe asks that the OSLOM paper be cited (Lancichinetti, Radicchi,
Ramasco and Fortunato 2011, *PLoS ONE* 6(4): e18961), and its note that the tools are free refers to the third-party
programs it bundles.
