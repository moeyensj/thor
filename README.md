![banner](docs/banner.png)

# THOR

Tracklet-less Heliocentric Orbit Recovery

<a href="https://github.com/moeyensj/thor/actions/workflows/pip-build-lint-test-coverage.yml"><img src="https://github.com/moeyensj/thor/actions/workflows/pip-build-lint-test-coverage.yml/badge.svg" alt="CI"></a>
<a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.11%20%7C%203.12-blue?style=flat-square&logo=python&logoColor=white" alt="Python 3.11 | 3.12"></a>
<a href="LICENSE.md"><img src="https://img.shields.io/badge/License-BSD--3--Clause-blue.svg?style=flat-square" alt="License: BSD 3-Clause"></a>
<a href="https://zenodo.org/badge/latestdoi/116747066"><img src="https://zenodo.org/badge/116747066.svg" alt="DOI"></a>
<br>
<a href="https://b612foundation.org/asteroid-institute/"><img src="https://img.shields.io/badge/Asteroid%20Institute-b612foundation.org-1a1a2e?logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSIyNCIgaGVpZ2h0PSIyNCIgdmlld0JveD0iMCAwIDI0IDI0IiBmaWxsPSJub25lIiBzdHJva2U9IndoaXRlIiBzdHJva2Utd2lkdGg9IjIiIHN0cm9rZS1saW5lY2FwPSJyb3VuZCIgc3Ryb2tlLWxpbmVqb2luPSJyb3VuZCI+PGNpcmNsZSBjeD0iMTIiIGN5PSIxMiIgcj0iMTAiLz48bGluZSB4MT0iMiIgeTE9IjEyIiB4Mj0iMjIiIHkyPSIxMiIvPjxwYXRoIGQ9Ik0xMiAyYTE1LjMgMTUuMyAwIDAgMSA0IDEwIDE1LjMgMTUuMyAwIDAgMS00IDEwIDE1LjMgMTUuMyAwIDAgMS00LTEwIDE1LjMgMTUuMyAwIDAgMSA0LTEweiIvPjwvc3ZnPg==&logoColor=white&style=flat-square" alt="Asteroid Institute"></a>
<a href="https://dirac.astro.washington.edu/"><img src="https://img.shields.io/badge/DIRAC%20Institute-dirac.astro.washington.edu-1a1a2e?logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSIyNCIgaGVpZ2h0PSIyNCIgdmlld0JveD0iMCAwIDI0IDI0IiBmaWxsPSJub25lIiBzdHJva2U9IndoaXRlIiBzdHJva2Utd2lkdGg9IjIiIHN0cm9rZS1saW5lY2FwPSJyb3VuZCIgc3Ryb2tlLWxpbmVqb2luPSJyb3VuZCI+PGNpcmNsZSBjeD0iMTIiIGN5PSIxMiIgcj0iMTAiLz48bGluZSB4MT0iMiIgeTE9IjEyIiB4Mj0iMjIiIHkyPSIxMiIvPjxwYXRoIGQ9Ik0xMiAyYTE1LjMgMTUuMyAwIDAgMSA0IDEwIDE1LjMgMTUuMyAwIDAgMS00IDEwIDE1LjMgMTUuMyAwIDAgMS00LTEwIDE1LjMgMTUuMyAwIDAgMSA0LTEweiIvPjwvc3ZnPg==&logoColor=white&style=flat-square" alt="DIRAC Institute"></a>

---

THOR is a computational pipeline for discovering asteroids and comets in survey
data without requiring tracklets (two or more detections of the same object
taken close together on one night). It links detections across multiple nights
by testing candidate orbits, called test orbits, against the observations,
using orbital dynamics to predict where objects should appear. Because it does
not depend on tracklets, THOR can search surveys and archives whose observing
cadence was never designed for asteroid discovery.

The algorithm is described in
[Moeyens et al. (2021)](https://doi.org/10.3847/1538-3881/ac042b).

## Development status

**THOR is currently being developed in a separate, private repository.** The
next major version, THOR v2, is being built there. It will be merged back into
this repository once the algorithms and ideas behind it have been published.

What v2 brings:

- **Whole Solar System singleton linking**: v2 links single detections across
  an entire survey, from near-Earth objects out to the distant trans-Neptunian
  region, with no tracklets required. Where the data has trails (the streaks
  fast-moving objects leave in an exposure) or tracklets, it uses them.
- **Exhaustive test orbits**: test orbits now cover the search space
  exhaustively, which brings more coverage and higher overall completeness.
- **Custom orbit fitting**: a completely custom orbit fitter that leverages
  Bayesian inference, information theory and the tangent plane that moves with
  the test orbit.
- **A ground-up rewrite in Rust, built for speed**, with a command-line tool
  and Python bindings.

**Stay tuned.** Watch or star this repository to follow along and to hear when
v2 is merged back in.

Until then:

- This repository holds the most recent public version of THOR, the Python
  implementation described below. New work is not landing here for now.
- The last tagged release is
  [v1.2](https://github.com/moeyensj/thor/releases/tag/v1.2) (July 2023).
  `main` has moved on from it, and `main` is what the instructions below
  install.
- Questions about THOR are welcome on the
  [issue tracker](https://github.com/moeyensj/thor/issues).

## Installation

THOR needs Python 3.11 or 3.12 and is installed from source:

```bash
git clone https://github.com/moeyensj/thor.git && cd thor
pip install .
```

To include the development tools (ruff, pytest and the rest):

```bash
pip install ".[dev]"   # or, with pdm: pdm install -G dev
```

Verify:

```python
>>> import thor
>>> thor.__version__
```

### Docker

The repository's `Dockerfile` builds an image with THOR and its development
tools installed:

```bash
docker build -t thor .
docker run -it thor
```

## Usage

THOR searches one test orbit at a time. `link_test_orbit` takes a test orbit
and a set of observations and yields the result of each pipeline stage as it
completes. The last stage carries the recovered orbits and the observations
linked to each one.

```python
from thor.config import Config
from thor.main import link_test_orbit

# test_orbit:   a one-row thor.orbit.TestOrbits table (a Cartesian state at an epoch)
# observations: a thor.observations.Observations table, or the path to one saved as Parquet
config = Config()

for stage in link_test_orbit(test_orbit, observations, config=config):
    if stage.name == "recover_orbits":
        recovered_orbits, recovered_orbit_members = stage.result
```

| Input | What it is |
|---|---|
| Test orbit | A `TestOrbits` table with one row. `TestOrbits.from_orbits` builds it from an [adam-core](https://github.com/B612-Asteroid-Institute/adam_core) `Orbits` table. |
| Observations | An `Observations` table. `Observations.from_input_observations` builds it from an `InputObservations` table: one row per detection, with its id, exposure, time, right ascension and declination with their uncertainties, magnitude, filter and observatory code. |
| Config | A `Config` dataclass. Every setting and its default is in [src/thor/config.py](src/thor/config.py). |

Pass `working_dir` to `link_test_orbit` to save the configuration and each
stage's results to disk as the run goes.

## Pipeline

THOR processes each test orbit through these stages:

1. **Filter observations**: keep the observations that lie near the test
   orbit's predicted position on the sky
2. **Range and transform**: assume each observation is at the test orbit's
   heliocentric distance, then project it onto a tangent plane (a gnomonic
   projection) that moves with the test orbit
3. **Cluster and link**: for each velocity on a grid, shift the projected
   observations by that velocity and look for clumps. Objects on orbits close
   to the test orbit collapse into tight clusters
4. **Initial orbit determination**: fit a preliminary orbit to each cluster
5. **Differential correction**: refine each orbit against all of its
   observations
6. **Merge and extend**: merge orbits that describe the same object and
   attribute further observations to each

## Further reading

| | |
|---|---|
| [Moeyens et al. (2021)](https://doi.org/10.3847/1538-3881/ac042b) | The paper that describes the algorithm. |
| [REFERENCES.md](REFERENCES.md) | The textbooks and papers behind the orbital mechanics in the code. |
| [thor_notebooks](https://github.com/moeyensj/thor_notebooks) | The companion notebook repository. |

## Acknowledgments

This work was supported by the [Asteroid Institute](https://b612foundation.org/asteroid-institute/)
(a program of the B612 Foundation) and the [DIRAC Institute](https://dirac.astro.washington.edu/)
at the University of Washington.

If you use THOR in your research, build on its code, or develop methods
derived from its core idea, please cite:

> Moeyens et al. (2021). "THOR: An Algorithm for Cadence-independent Asteroid Discovery."
> *The Astronomical Journal*, 162(4), 143. [doi:10.3847/1538-3881/ac042b](https://doi.org/10.3847/1538-3881/ac042b)

Concept DOI for the software archive: [10.5281/zenodo.4774101](https://doi.org/10.5281/zenodo.4774101).

## License

THOR is released under the BSD 3-Clause License. [LICENSE.md](LICENSE.md)
carries the full text.
