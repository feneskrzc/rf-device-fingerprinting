# Third-party materials and release notes

## Original source

Copyright © 2026 Fehmi Enes Kirazci. The original source code is released under the [MIT License](LICENSE). Retain the copyright and permission notices in copies or substantial portions of the software.

## WiSig

[UCLA CORES Lab](https://cores.ee.ucla.edu/wisig/license/) publishes WiSig under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en). The MIT license for the source code does not change those terms. See the [README](README.md#attribution-and-licensing) for credit and citations. Do not distribute the demo bundle as a standalone code artifact. It embeds unmodified IQ records. Review any proposed distribution of derived datasets, weights or other artifacts separately.

The official [wisig-examples repository](https://github.com/WiSig-dataset/wisig-examples/blob/master/LICENSE.md) uses BSD-3-Clause. No vendored copy or import of that repository was identified in the inspected project files. File inspection cannot establish the authorship of every snippet. If reusing BSD-3-Clause code, preserve its copyright, conditions and disclaimer in source distributions, reproduce them in accompanying materials for binaries, and observe the non-endorsement clause.

## Pinned dependencies

The versions below match installed package metadata. The repository references packages through pip and contains no bundled third-party Python distribution.

| Package | Version | License information |
| --- | --- | --- |
| [NumPy](https://github.com/numpy/numpy/blob/main/LICENSE.txt) | 2.4.6 | BSD-3-Clause, 0BSD, MIT, Zlib and CC0-1.0 per package metadata. Check bundled library notices in the wheel. |
| [scikit-learn](https://github.com/scikit-learn/scikit-learn/blob/main/COPYING) | 1.8.0 | BSD-3-Clause |
| [joblib](https://github.com/joblib/joblib/blob/main/LICENSE.txt) | 1.5.3 | BSD-3-Clause |
| [Matplotlib](https://matplotlib.org/stable/project/license.html) | 3.10.9 | Matplotlib license, PSF-derived. Preserve the agreement and copyright notices and document changes to redistributed derivatives. |
| [Streamlit](https://github.com/streamlit/streamlit/blob/develop/LICENSE) | 1.58.0 | Apache-2.0. Retain applicable notices and license, identify changed files and carry forward applicable NOTICE content when redistributing. |
| [Starlette](https://github.com/Kludex/starlette/blob/main/LICENSE.md) | 1.2.0 | BSD-3-Clause. Pinned for Streamlit media compatibility. |

Before shipping an executable, container or environment, review the actual wheels, transitive dependencies and bundled native libraries. This inventory covers direct dependencies and the pinned Streamlit server dependency.
