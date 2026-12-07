# PyRadiomics installation assets

The platform locks originate from VoxPlane's PyRadiomics 3.1.0 / CPython
3.9.25 profile (commit 9e7e2af7). They are installed as hash-checked binary
distributions, without source builds or unconstrained build dependencies.
The bundled docopt 0.6.2 pure-Python wheel was built from its upstream sdist
(SHA-256 49b3a825280bd66b3aa83585ef59c4a8c82f2c8a522dbe754a8bc8d08c85c491);
it includes the MIT license. Its wheel digest replaces the sdist digest.

The bundled Apple Silicon CPython 3.9 PyRadiomics wheel is the VoxPlane
build of upstream 3.1.0, SHA-256
79d48e9484ba14760a2932d4ebcfd45b693be06364ec35ffcdc03125d422e0ff.
It includes the upstream BSD-3-Clause license. Intel macOS and Windows x64
use pinned upstream wheels. See managed_tools.py for bootstrap and wheel
hashes. The installer does not use these environments for automatic organ
segmentation, install model weights, or send any image data during setup.

TotalSegmentator uses separate VoxPlane locks for CPython 3.12.13 on
Windows x64 and Apple Silicon. Its CT fast model is downloaded separately
from the upstream v2.0.0-weights release. The installer verifies the archive
and the three task 297 files, and does not install these into PyRadiomics.
