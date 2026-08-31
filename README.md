# Star systems — the Simathon 02 demos

Three simulations, in the order you build them. Same physics all the way up;
what changes is how much of it you are willing to take seriously.

Every one of them runs a **`--check`** that proves its own physics rather than
asserting it. That is the point of the whole exercise, and it is 40% of the
marks: a judge will clone your code and run it.

```
run.bat                 the showcase — the real solar system      (tier 3)
run.bat tier1           a star and three planets                  (tier 1)
run.bat tier2           a system from one number, under the sky    (tier 2)
run.bat --check         physics self-tests (add a tier to test that one)
```

**Windows:** double-click `run.bat`. **Mac / Linux:** `sh run.sh`.
The launcher finds a Taichi-compatible Python (3.10–3.12) or, if you have
[uv](https://docs.astral.sh/uv/), fetches one automatically.

> Taichi does **not** support Python 3.13 / 3.14, so a plain `pip install taichi`
> on a fresh install fails with `No matching distribution found`. That is why
> the launcher exists.

---

## Tier 1 — `star_and_planet.py`

A star, three planets, and Newton's law of gravitation. About 200 lines, and
the whole thing is built live in the session from an empty file.

**Press `E`.** It swaps the integrator between the obvious way of stepping
forward in time and the right way. Same physics, same step size, two lines in
a different order — and the obvious one spirals the planets out of the system.

```
$ run.bat tier1 --check
[PASS] the planet at 1 AU takes 0.9987 years to go round (expected 1.0)
[PASS] over 10 years at the same step size, energy drifts by 3.37e-10 with
       leapfrog and 5.57e-02 with Euler — 165131568 times worse
```

That factor of 165 million is the single most useful number in the workshop.

## Tier 2 — `real_sky.py`

Two halves that pull against each other.

**Invented:** give it one number — `--mass`, how heavy the star is — and
everything else follows. Luminosity from mass, radius from mass, temperature
from luminosity and radius, colour from temperature, and the habitable zone
from luminosity alone, because what makes a world temperate is the flux
arriving. Where the ice line falls decides which planets are rock and which are
gas. Change the mass and the entire system re-derives.

**Real:** the 9,096 stars behind it are measured, not generated.

```
$ run.bat tier2 --check
[PASS] a 1.00 Msun star derives to L=1.000 Lsun and T=5772 K — the Sun
[PASS] its habitable zone is 0.95 - 1.37 AU, and the Earth is at 1.0
[PASS] double the mass: 8023 K (was 5772), zone starts at 3.19 AU (was 0.95),
       and it goes bluer — one number moved all three
```

Try `--mass 0.4` and then `--mass 2.0` and watch where the habitable zone goes.

## Tier 3 — `starsystem.py`

The showcase. ![the solar system](solar.png)

Three things make it different from a planetarium playing back a recording.

**Nothing is on rails.** Every position comes from integrating Newton's law for
all ten bodies at once, starting from the actual JPL Horizons state vectors for
midday on 1 January 2000. `--check` derives each planet's orbit back out of
those numbers and compares it with the published elements, so a transposed
digit cannot hide. The Sun is not nailed down: it swings about 0.9 solar radii
over twelve years because Jupiter pulls back on it, which is exactly the effect
exoplanet radial-velocity surveys detect.

**It is relativistic enough to see.** A first post-Newtonian correction rides on
top of Newton, and it earns its place:

```
       theory: 6*pi*G*M/(c^2 a (1-e^2)) = 42.986 arcsec/century
[PASS] control run, relativity OFF: +1.20 arcsec/century
[PASS] same orbit, relativity ON: 44.01 arcsec/century
[PASS] Mercury's perihelion advance is therefore 42.81 arcsec/century
       (theory 42.99, measured by Le Verrier 42.98)
```

That is the discrepancy that no amount of extra Newtonian planets could explain,
and the first thing general relativity got right — measured here out of the
integration, not asserted. The measurement isolates Sun + Mercury on purpose: in
the full solar system Mercury's perihelion advances about 575″/century, of which
~532 is the other planets and only ~43 is relativity.

**The sky is the actual sky.** 9,096 stars from the Yale Bright Star Catalogue at
their real coordinates, coloured by their real B-V index through Ballesteros'
relation, brightened by their real magnitude. 3,056 carry a measured parallax, so
they have a real distance too — press **G** and fly a parsec out, and the
constellations come apart.

```
[PASS] Polaris (dec 89.26 deg) sits at ecliptic latitude 66.10 deg — 90 - 23.44
       = 66.56, so the frame rotation is right
[PASS] Orion's belt is in the catalogue to within 0.0039 deg, and its middle
       star lies 0.090 deg off the line joining the other two across a 2.74 deg
       span — the constellations are there because the coordinates are real
```

Also in there: a 6-DOF camera whose speed tracks the distance to the nearest
body, spot-metered auto-exposure so a flight from Mercury to Neptune stays
exposed at both ends, 24,000 GPU test particles in the asteroid belt, and the
Kirkwood gaps placed by Kepler's third law alone.

### Controls

| Input | Action |
|---|---|
| `W A S D` | fly forward / left / back / right |
| `R` / `F` | up / down |
| drag mouse | look around |
| `SHIFT` | 10x throttle |
| `1`–`9`, `0` | fly to a body (`0` is the Sun) |
| `G` / `H` | warp out / in by parsecs |
| `,` / `.` | time slower / faster |
| `SPACE` | pause |
| `T` | true-scale radii |
| `B` | show / hide the asteroid belt |
| `P` | screenshot |
| `BACKSPACE` | back to the start |

### Other flags

```
--seed 3            invent a system instead of using ours   (seed3.png)
--true-scale        real body radii — honest, and nearly invisible
--no-relativity     switch the 1PN correction off
--belt 0            no asteroids
--quality low       for laptops without a dedicated GPU
--bench out.png     render one frame offscreen and exit
--look 5.5,0        with --bench, aim at a patch of sky (Orion is 5.5,0)
--frames 90         run the real flight loop for 90 frames, save smoke.png,
                    quit — a smoke test for the interactive path, which no
                    offscreen render touches
```

---

## The scale argument, which is the real lesson

**Orbits are at true scale. Radii are not.** A true-scale Earth is 4.3e-5 AU
across; at any zoom that also fits its orbit it is a hundredth of a pixel. So
radii are log-compressed — which preserves the *order* (Jupiter still dwarfs
Earth) while making everything visible — and the compression factor is printed
on screen. Press `T`, or run `--true-scale`, to see the honest and almost
entirely empty version.

Deciding which of those two is "scientifically accurate" is a real design
decision, and being able to argue it is worth more than either answer.

## What is approximated, and where it would break

Worth knowing, because "what did you approximate?" is a judging question.

- **The 1PN correction uses the Sun's term only**, not the full
  Einstein–Infeld–Hoffmann sum over all pairs. The Sun is 99.86% of the mass, so
  the rest are ~1e-3 of an already-1e-8 correction. Upgrade if you ever need
  better than milliarcsecond-per-century agreement.
- **The energy-drift check runs with relativity off.** The 1PN term is
  velocity-dependent, so it is not part of the separable Hamiltonian that makes
  leapfrog symplectic, and including it would put a slow drift into a test that
  is specifically about drift.
- **The Kirkwood gaps are initialised, not evolved.** Their *positions* come from
  Kepler's third law, but actually clearing a gap takes 10⁵–10⁶ years of
  integration and the workshop is an hour. The honest upgrade is a long offline
  run.
- **The asteroids are test particles:** they feel the planets, the planets do not
  feel them. The whole belt is about 4% of the Moon's mass, so this is a good
  assumption — but it is an assumption.
- **Colour samples the Planck curve at three wavelengths** rather than
  integrating against the CIE colour-matching functions.
- **The sky is exposed separately from the planets.** No camera can hold both
  Jupiter and a magnitude 6 star in one frame. What stays exact is every star's
  brightness *relative* to the others, its colour, and where it is.

## Data

`bsc5_stars.csv` is the Yale Bright Star Catalogue, 5th edition
(Hoffleit & Warren 1991), distributed by the Astronomical Data Center — trimmed
to right ascension, declination, visual magnitude, B-V colour index and
parallax-derived distance. Original:
<http://tdc-www.harvard.edu/catalogs/bsc5.dat.gz>

Planetary state vectors and GM values are from
[JPL Horizons](https://ssd.jpl.nasa.gov/horizons/), DE440, epoch J2000.0,
solar-system barycentre, ecliptic frame.
