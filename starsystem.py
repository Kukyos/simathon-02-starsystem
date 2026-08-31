"""
starsystem.py — Simathon 02 showcase: the real solar system, integrated and flown.

This is the top of the ladder. Three things make it different from a planetarium
that plays back a recording:

  1. NOTHING IS ON RAILS. Every position comes from integrating Newton's law for
     all ten bodies pulling on each other at once, starting from the actual JPL
     Horizons state vectors for midday on 1 January 2000. The Sun is not nailed
     down — it wobbles, because Jupiter pulls back on it.

  2. IT IS RELATIVISTIC ENOUGH TO SEE. A first post-Newtonian correction rides on
     top of Newton, and it is not decoration: `--check` measures Mercury's
     perihelion advance out of the integration and gets 43 arcseconds per
     century, the number that broke Newton and made Einstein famous. Turn the
     correction off and the same measurement returns zero.

  3. THE SKY IS THE ACTUAL SKY. 9,096 stars from the Yale Bright Star Catalogue,
     at their real right ascension and declination, coloured by their real
     B-V index, brightened by their real magnitude. The constellations are in
     the right places because nobody placed them. 3,056 of them have a measured
     parallax, so they have a real distance too — press G and fly a few parsecs
     out, and the constellations come apart.

Units: AU, solar masses, years. In these units G = 4*pi^2 EXACTLY (EQ 2), which
is why a 1 AU circular orbit around a 1 Msun star takes exactly 1.0 years.
Coordinates are J2000 ecliptic, the same frame the state vectors came in.

Scale honesty — the part worth arguing about:
  ORBITS are at true scale. RADII are not. A true-scale Earth is 4.3e-5 AU
  across and would be invisible at any zoom that also shows its orbit, so radii
  are log-compressed and the compression is printed on screen. Run with
  --true-scale to see the honest, almost entirely empty version. Deciding which
  of those two is "scientifically accurate" is the whole lesson.

Run:      python starsystem.py                  (needs: pip install taichi)
Verify:   python starsystem.py --check          (headless physics self-tests)
Picture:  python starsystem.py --bench out.png  (offscreen render, then exit)

Controls:
  W A S D         fly forward/left/back/right   R / F      up / down
  drag mouse      look around                   SHIFT      10x throttle
  , / .           time slower / faster          SPACE      pause
  1-9 / 0         fly to a body (0 = the Sun)   BACKSPACE  back to the top
  G / H           warp out / in by parsecs      T          true-scale radii
  B               show / hide the asteroid belt P          screenshot
  ESC             quit
"""

import argparse
import math
import os
import sys
import time

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--check", action="store_true", help="run physics self-tests headless and exit")
parser.add_argument("--bench", type=str, default="", help="render offscreen, save PNG to this path, exit")
parser.add_argument("--quality", choices=["low", "med", "high"], default="med")
parser.add_argument("--true-scale", action="store_true", help="real body radii — honest, and nearly invisible")
parser.add_argument("--zoom", type=float, default=3.2, help="initial camera distance in AU")
parser.add_argument("--seed", type=int, default=None, help="invent a star system instead of using ours")
parser.add_argument("--belt", type=int, default=24000, help="asteroid-belt test particles (0 = off)")
parser.add_argument("--no-relativity", action="store_true", help="switch the 1PN correction off")
parser.add_argument("--look", type=str, default="", help="with --bench: aim at a patch of "
                    "sky instead of the star, as 'RA_hours,Dec_degrees' (Orion is 5.5,0)")
parser.add_argument("--frames", type=int, default=0, help="run the real interactive loop "
                    "for N frames, save a screenshot and quit — a smoke test for the "
                    "flight path, which no offscreen render touches")
parser.add_argument("--record", type=int, default=0, help="save N frames of a scripted "
                    "orbital flythrough to --record-dir, one PNG per frame, for turning "
                    "into a video with ffmpeg")
parser.add_argument("--record-dir", type=str, default="record_frames")
args = parser.parse_args()

# Taichi draws the pixels, but every number below is plain NumPy — so the
# physics self-tests run on any machine, even before Taichi is installed.
try:
    import taichi as ti
    HAVE_TI = True
except ImportError:
    HAVE_TI = False
    if not args.check:
        print("taichi is not installed.  pip install taichi   (or run with --check)")
        sys.exit(1)

HERE = os.path.dirname(os.path.abspath(__file__))

# ------------------------------------------------------------------ units ---
# AU, solar masses, years. G is not 6.674e-11 here — that is SI. Converting
# Newton's constant into these units gives 4*pi^2, and every clean number in
# this file follows from that one choice.
#
# EQ (2):  G = 4*pi^2 AU^3 / (Msun * yr^2)
G = 4.0 * math.pi ** 2
AU_KM = 1.495978707e8           # km per AU (IAU 2012 definition, exact)
DAY_PER_YR = 365.25             # Julian year, the unit Horizons quotes velocity in
C_AU_YR = 63241.077088          # speed of light, AU/yr — this is what makes 1PN small
SOFT2 = 1e-12                   # softening^2, keeps a close pass from dividing by zero
ARCSEC = 180.0 * 3600.0 / math.pi   # radians -> arcseconds
OBLIQUITY = math.radians(23.4392911)  # J2000 obliquity, for equatorial -> ecliptic
PC_AU = 206264.806              # AU in a parsec — the unit the sky is measured in

# Planck / Wien constants, SI — star colour and the Wien self-test.
H_PLANCK = 6.62607015e-34
C_LIGHT = 2.99792458e8
K_BOLTZ = 1.380649e-23
WIEN_B = 2.897771955e-3         # m*K

# The three wavelengths we sample the Planck curve at to make an RGB colour.
# Sampling a continuous spectrum at 3 points is a simplification — a proper
# treatment integrates against the CIE colour matching functions. Say so out
# loud in the workshop; "what did you approximate" is a judging criterion.
LAM_RGB = np.array([600e-9, 550e-9, 450e-9])

# ------------------------------------------------------------- the system ---
# Standard gravitational parameters GM, km^3/s^2, straight off the JPL Horizons
# object pages (DE440). Masses are derived from these rather than typed, so the
# only numbers here are ones you can look up and check.
GM_KM3_S2 = {
    "Sun": 132712440041.93938, "Mercury": 22031.86855, "Venus": 324858.592,
    "Earth": 398600.435436, "Moon": 4902.800066, "Mars": 42828.375662,
    "Jupiter": 126686531.900, "Saturn": 37931206.234, "Uranus": 5793950.6103,
    "Neptune": 6835099.97, "Pluto": 869.326,
}
GM_SUN = GM_KM3_S2["Sun"]

# State vectors: JPL Horizons, solar-system barycentre, J2000 ecliptic plane,
# epoch 2451545.0 TDB = 2000-Jan-01 12:00 TDB. Position AU, velocity AU/day.
#
# The giants are the barycentres of their whole satellite systems (Horizons
# codes 5-9), because that is the point that moves on a smooth orbit. We give
# them the planet's own GM and skip the moons — for Jupiter that is a 2e-4
# relative error in mass, far below anything this sim resolves.
# ponytail: moon masses folded in only for Earth, where the Moon is 1.2% and
# would actually show. Add the rest if someone starts doing satellite dynamics.
EPHEMERIS = [
    # name, GM key(s), radius km, surface rgb, atmosphere, position AU, velocity AU/day
    ("Sun", ["Sun"], 695700.0, (1.00, 1.00, 1.00), 0.0,
     (-0.007137179161607904, -0.002795997495567612, 0.0002062985061910257),
     (5.378460339618783e-06, -7.406916207973516e-06, -9.43429343213747e-08)),
    ("Mercury", ["Mercury"], 2440.5, (0.58, 0.55, 0.52), 0.0,
     (-0.1372307845370601, -0.450083615630924, -0.02439200845186075),
     (0.02137177412835578, -0.006455396660044872, -0.002487957757771483)),
    ("Venus", ["Venus"], 6051.8, (0.95, 0.87, 0.66), 0.9,
     (-0.725439475506997, -0.03545030569537367, 0.04122048053303724),
     (0.0008034959761149407, -0.02030262561844178, -0.0003235458586621571)),
    ("Earth", ["Earth", "Moon"], 6371.0, (0.22, 0.42, 0.82), 1.0,
     (-0.1842959633455135, 0.9644233549653828, 0.0002051592306825703),
     (-0.01719773059488726, -0.003171318776957088, -7.01012629730178e-08)),
    ("Mars", ["Mars"], 3389.5, (0.78, 0.40, 0.26), 0.25,
     (1.383578742584679, -0.01621231564790753, -0.03426136426966323),
     (0.0006768779813732038, 0.01517984117494233, 0.0003015574196696519)),
    ("Jupiter", ["Jupiter"], 69911.0, (0.83, 0.73, 0.60), 0.6,
     (3.994039981964449, 2.935780109470535, -0.1015789781275531),
     (-0.004562935066413099, 0.006435799094013335, 7.548517732342305e-05)),
    ("Saturn", ["Saturn"], 58232.0, (0.90, 0.82, 0.62), 0.5,
     (6.399271680371201, 6.567193619416989, -0.3688701277386623),
     (-0.004286973413503631, 0.003882908781806891, 0.0001028535064646593)),
    ("Uranus", ["Uranus"], 25362.0, (0.58, 0.83, 0.88), 0.5,
     (14.42471943522018, -13.73711746626653, -0.2379353892930592),
     (0.002683484051759769, 0.002665288979504713, -2.486640648937235e-05)),
    ("Neptune", ["Neptune"], 24622.0, (0.28, 0.42, 0.88), 0.5,
     (16.80490978889128, -24.99455888678026, 0.1274291784264387),
     (0.002584652719387356, 0.001769493903808153, -9.600395792023743e-05)),
    ("Pluto", ["Pluto"], 1188.3, (0.72, 0.62, 0.53), 0.05,
     (-9.882489409085188, -27.96159262368592, 5.85065221499273),
     (0.003034129306353885, -0.001545193083508789, -0.0007122969936787857)),
]

# Published J2000 mean orbital elements, for --check to compare against. These
# are the answer key: if a digit in EPHEMERIS were transposed, the orbit would
# still look perfectly plausible on screen but would miss these.
PUBLISHED = {            # a (AU),   e,        inclination (deg)
    "Mercury": (0.38710, 0.20563, 7.005), "Venus": (0.72333, 0.00677, 3.395),
    "Earth": (1.00000, 0.01671, 0.0),     "Mars": (1.52371, 0.09339, 1.850),
    "Jupiter": (5.20288, 0.04839, 1.304), "Saturn": (9.53667, 0.05386, 2.486),
    "Uranus": (19.18916, 0.04726, 0.773), "Neptune": (30.06992, 0.00859, 1.770),
}

SUN_TEMP_K = 5772.0             # the Sun's effective temperature
MSUN_KG = 1.98847e30


def solar_system():
    """Unpack EPHEMERIS into the arrays the rest of the file works in."""
    names, mass, radkm, surf, atmos, pos, vel = [], [], [], [], [], [], []
    for nm, gmk, rk, col, atm, p, v in EPHEMERIS:
        names.append(nm)
        mass.append(sum(GM_KM3_S2[k] for k in gmk) / GM_SUN)   # GM ratio == mass ratio
        radkm.append(rk)
        surf.append(col)
        atmos.append(atm)
        pos.append(p)
        vel.append([c * DAY_PER_YR for c in v])                # AU/day -> AU/yr
    return (names, np.array(mass), np.array(radkm), np.array(surf),
            np.array(atmos), np.array(pos), np.array(vel))


def generate_system(seed):
    """
    Invent a star system that could exist. Nothing here is a noise function
    dressed up as astronomy — every number is derived from the star's mass by a
    main-sequence scaling relation:

        EQ (8)  L / Lsun = M^3.5             mass-luminosity relation
                R / Rsun = M^0.8             main-sequence radius
        EQ (9)  T = Tsun * (L / R^2)^0.25    Stefan-Boltzmann, rearranged

    and the habitable zone follows from the luminosity alone, because what makes
    a world temperate is the flux it receives: r = sqrt(L / S) in AU. That one
    line is the difference between a generated system and a random one, and it
    is the thing a judge can check.

    Planets are spaced geometrically (a Titius-Bode-like progression, which is
    an empirical pattern rather than a law — say so). The snow line at
    2.7*sqrt(L) AU decides rocky vs gas giant, since beyond it water is ice and
    a core can grow big enough to hold onto hydrogen.
    """
    rng = np.random.default_rng(seed)
    m_star = float(rng.uniform(0.35, 2.1))
    lum = m_star ** 3.5
    rad_star = m_star ** 0.8
    temp = SUN_TEMP_K * (lum / rad_star ** 2) ** 0.25
    snow = 2.7 * math.sqrt(lum)

    names = ["Star"]
    mass = [m_star]
    radkm = [rad_star * 695700.0]
    surf = [(1.0, 1.0, 1.0)]
    atmos = [0.0]
    elems = [(0.0, 0.0, 0.0)]

    a = float(rng.uniform(0.18, 0.42)) * math.sqrt(lum)
    for k in range(int(rng.integers(4, 9))):
        e = float(abs(rng.normal(0.0, 0.045)))
        inc = math.radians(float(abs(rng.normal(0.0, 1.6))))
        if a < snow:                       # rocky: iron and silicate, no hydrogen
            r_km = float(rng.uniform(2200.0, 8200.0))
            m = 3.0e-6 * (r_km / 6371.0) ** 3
            base = rng.uniform(0.35, 0.85, 3) * np.array([1.0, 0.85, 0.7])
            atm = float(rng.uniform(0.0, 1.0))
        else:                              # beyond the snow line: gas giant
            r_km = float(rng.uniform(22000.0, 78000.0))
            m = 9.0e-4 * (r_km / 69911.0) ** 3
            base = rng.uniform(0.45, 0.9, 3) * np.array([0.95, 0.9, 0.8])
            atm = float(rng.uniform(0.3, 0.7))
        names.append("%s-%s" % (chr(ord("b") + k).upper(), "abcdefgh"[k]))
        mass.append(m)
        radkm.append(r_km)
        surf.append(tuple(np.clip(base, 0.1, 1.0)))
        atmos.append(atm)
        elems.append((a, e, inc))
        a *= float(rng.uniform(1.45, 2.1))

    # Turn the elements into state vectors, each planet at a random point on its
    # orbit, so the generated system starts as a real N-body problem too.
    pos = [np.zeros(3)]
    vel = [np.zeros(3)]
    for (a, e, inc) in elems[1:]:
        nu = float(rng.uniform(0.0, 2.0 * math.pi))
        node = float(rng.uniform(0.0, 2.0 * math.pi))
        r = a * (1.0 - e * e) / (1.0 + e * math.cos(nu))
        mu = G * (m_star + 0.0)
        h = math.sqrt(mu * a * (1.0 - e * e))
        # in-plane position and velocity, then tilt by inc about the node line
        rp = np.array([r * math.cos(nu), r * math.sin(nu), 0.0])
        vp = np.array([-mu / h * math.sin(nu), mu / h * (e + math.cos(nu)), 0.0])
        ci, si = math.cos(inc), math.sin(inc)
        tilt = np.array([[1.0, 0.0, 0.0], [0.0, ci, -si], [0.0, si, ci]])
        cn, sn = math.cos(node), math.sin(node)
        spin = np.array([[cn, -sn, 0.0], [sn, cn, 0.0], [0.0, 0.0, 1.0]])
        rot = spin @ tilt
        pos.append(rot @ rp)
        vel.append(rot @ vp)

    pos = np.array(pos)
    vel = np.array(vel)
    mass = np.array(mass)
    # Drop into the barycentric frame, or the whole system drifts off screen.
    pos -= (mass[:, None] * pos).sum(0) / mass.sum()
    vel -= (mass[:, None] * vel).sum(0) / mass.sum()
    return (names, mass, np.array(radkm), np.array(surf), np.array(atmos), pos, vel)


if args.seed is None:
    NAMES, MASS, RAD_KM, SURF, ATMOS, POS0, VEL0 = solar_system()
    SYSTEM_LABEL = "The solar system, from JPL state vectors for 2000-Jan-01"
    IS_REAL = True
else:
    NAMES, MASS, RAD_KM, SURF, ATMOS, POS0, VEL0 = generate_system(args.seed)
    SYSTEM_LABEL = "Generated system, seed %d" % args.seed
    IS_REAL = False
N = len(NAMES)

# ------------------------------------------------------------- the physics --
# EQ (1): Newton's law of gravitation. Every body feels every other body — for
# ten bodies that is 45 pairs, recomputed every single step. This is the whole
# simulation; the rest of the file is presentation.
#
#     a_i = sum_{j != i}  G m_j (r_j - r_i) / |r_j - r_i|^3


def accel_newton(pos, mass):
    d = pos[None, :, :] - pos[:, None, :]              # d[i,j] = r_j - r_i
    r2 = (d * d).sum(-1) + SOFT2
    np.fill_diagonal(r2, np.inf)                       # a body does not pull on itself
    inv = r2 ** -1.5
    return G * ((mass[None, :, None] * d) * inv[:, :, None]).sum(1)


def accel_1pn(pos, vel, mass, central=0):
    """
    EQ (4): the first post-Newtonian correction, the leading term by which real
    gravity is not Newton's. For a body moving around a mass M (beta = gamma = 1,
    i.e. general relativity rather than some other metric theory):

        a_1PN = GM/(c^2 r^3) * [ (4GM/r - v^2) r  +  4 (r . v) v ]

    It is smaller than the Newtonian term by roughly (v/c)^2 — about 1 part in
    10^8 for Mercury. Over a century that tiny term rotates Mercury's orbit by
    43 arcseconds, which is the discrepancy that no amount of extra Newtonian
    planets could explain, and the first thing general relativity got right.

    ponytail: only the Sun's term, not the full Einstein-Infeld-Hoffmann sum
    over all pairs. The Sun is 99.86% of the mass so the rest are ~1e-3 of an
    already-1e-8 correction. Upgrade to full EIH if you ever need better than
    milliarcsecond-per-century agreement.
    """
    a = np.zeros_like(pos)
    mu = G * mass[central]
    d = pos - pos[central]
    v = vel - vel[central]
    r = np.sqrt((d * d).sum(-1))
    r[central] = np.inf                                 # the Sun does not orbit itself
    v2 = (v * v).sum(-1)
    rv = (d * v).sum(-1)
    pre = mu / (C_AU_YR ** 2 * r ** 3)
    a = pre[:, None] * ((4.0 * mu / r - v2)[:, None] * d + 4.0 * rv[:, None] * v)
    a[central] = 0.0
    return a


def accel(pos, vel, mass, relativity=True):
    a = accel_newton(pos, mass)
    if relativity:
        a += accel_1pn(pos, vel, mass)
    return a


def step_euler(pos, vel, mass, dt, relativity=True):
    """
    The obvious integrator, and the wrong one. Move at the current velocity for
    dt, then update the velocity with the acceleration you had at the START of
    the step. Every line of it looks reasonable. It is here so the self-test can
    show what it does to an orbit rather than just asserting that it is bad.
    """
    a = accel(pos, vel, mass, relativity)
    pos += dt * vel
    vel += dt * a


def step_leapfrog(pos, vel, mass, dt, relativity=True):
    """
    EQ (3): kick-drift-kick leapfrog. Half a kick, a full drift, half a kick.
    Written out it looks barely different from the obvious forward-Euler loop,
    and it behaves completely differently: Euler's orbits spiral out because it
    leaks energy every step, and this one's do not, because the map it applies
    is exactly area-preserving. That difference is the whole reason the file is
    worth reading.
    """
    vel += 0.5 * dt * accel(pos, vel, mass, relativity)
    pos += dt * vel
    vel += 0.5 * dt * accel(pos, vel, mass, relativity)


# Yoshida's 4th-order composition: three leapfrog steps with these weights cancel
# the leading error term. Costs 3x per step and buys about four extra digits, so
# the perihelion measurement is reading Mercury and not the integrator.
_W1 = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
_W0 = -(2.0 ** (1.0 / 3.0)) * _W1
YOSHIDA_W = (_W1, _W0, _W1)


def step_yoshida4(pos, vel, mass, dt, relativity=True):
    for w in YOSHIDA_W:
        step_leapfrog(pos, vel, mass, w * dt, relativity)


def total_energy(pos, vel, mass):
    kin = 0.5 * (mass * (vel * vel).sum(-1)).sum()
    d = pos[None, :, :] - pos[:, None, :]
    r = np.sqrt((d * d).sum(-1))
    np.fill_diagonal(r, np.inf)
    pot = -G * np.triu(mass[None, :] * mass[:, None] / r, 1).sum()
    return kin + pot


def total_angmom(pos, vel, mass):
    return (mass[:, None] * np.cross(pos, vel)).sum(0)


def elements(r, v, mu):
    """
    EQ (6): orbital elements from a state vector. The eccentricity vector (the
    Laplace-Runge-Lenz vector, normalised) points from the focus at perihelion
    and has length e, so it carries both the shape of the orbit and where its
    nose is pointing. Watching THAT vector rotate is how we measure precession —
    no perihelion-passage hunting, no interpolation, just an angle per step.

        a = 1 / (2/|r| - v^2/mu)
        h = r x v
        e_vec = (v x h)/mu - r/|r|
    """
    rn = np.linalg.norm(r)
    v2 = v.dot(v)
    a = 1.0 / (2.0 / rn - v2 / mu)
    h = np.cross(r, v)
    e_vec = np.cross(v, h) / mu - r / rn
    e = np.linalg.norm(e_vec)
    inc = math.acos(max(-1.0, min(1.0, h[2] / np.linalg.norm(h))))
    return a, e, math.degrees(inc), e_vec


def initial_state():
    return POS0.copy(), VEL0.copy()


# ---------------------------------------------------- resonances and tides --
def resonance_a(a_jup, p, q):
    """
    EQ (7): Kepler III says period goes as a^1.5, so an asteroid that completes
    p orbits while Jupiter completes q sits at a = a_J * (q/p)^(2/3). Jupiter
    kicks it at the same point every time and the orbit is pumped until the
    asteroid leaves. The Kirkwood gaps are the holes that leaves behind, and
    their positions are this one line — not a fitted curve.
    """
    return a_jup * (float(q) / float(p)) ** (2.0 / 3.0)


KIRKWOOD = [(3, 1, 2.50), (5, 2, 2.82), (7, 3, 2.96), (2, 1, 3.27)]   # observed AU


def roche_limit(r_planet_km, rho_planet, rho_moon):
    """
    EQ (14): d = 2.44 R (rho_planet / rho_moon)^(1/3). Inside it, the tidal
    stretch across a fluid satellite beats its own self-gravity, so it cannot
    hold together — which is why Saturn's rings are rings and not a moon.
    """
    return 2.44 * r_planet_km * (rho_planet / rho_moon) ** (1.0 / 3.0)


# ------------------------------------------------------------ light & colour -
def planck(lam_m, T):
    """Spectral radiance of a blackbody at wavelength lam and temperature T."""
    x = H_PLANCK * C_LIGHT / (lam_m * K_BOLTZ * T)
    return (2.0 * H_PLANCK * C_LIGHT ** 2 / lam_m ** 5) / (np.exp(x) - 1.0)


def blackbody_rgb(T):
    """
    EQ (11): a star's colour is nothing but its temperature. Sample the Planck
    curve at three wavelengths, normalise so no star is dimmer for being redder,
    and you get the real main-sequence colour sequence out of one equation.
    """
    rgb = planck(LAM_RGB, T)
    return rgb / rgb.max()


def bv_to_temp(bv):
    """
    EQ (12): Ballesteros' relation, temperature straight from the B-V colour
    index that the catalogue already lists. Two blackbody bands in a ratio:

        T = 4600 K * ( 1/(0.92 B-V + 1.70) + 1/(0.92 B-V + 0.62) )

    Feed it the Sun's B-V of 0.65 and it returns 5778 K. That is the check.
    """
    return 4600.0 * (1.0 / (0.92 * bv + 1.70) + 1.0 / (0.92 * bv + 0.62))


def rayleigh_rgb():
    """EQ (15): scattering goes as 1/lambda^4, so blue wins and the limb is blue."""
    s = LAM_RGB ** -4.0
    return s / s.max()


STAR_TEMP_K = SUN_TEMP_K if IS_REAL else SUN_TEMP_K * ((MASS[0] ** 3.5) / (MASS[0] ** 1.6)) ** 0.25
STAR_RGB = blackbody_rgb(STAR_TEMP_K)
SKY_RGB = rayleigh_rgb()
LUM = MASS[0] ** 3.5
HZ = (math.sqrt(LUM / 1.11), math.sqrt(LUM / 0.53))   # inner/outer flux bounds, in AU


def display_radii(true_scale):
    """
    The scale decision, in one function. True scale is honest and invisible:
    Earth is 8.5e-5 AU across against a 1 AU orbit, so at any zoom that fits the
    orbit the planet is a hundredth of a pixel. The compressed mode takes the
    log of the true radius, which keeps the ORDER (Jupiter still dwarfs Earth)
    while making everything visible. Nothing about the orbits is touched.
    """
    true_au = RAD_KM / AU_KM
    if true_scale:
        return true_au
    # Taking the log keeps the ORDER intact — Jupiter still dwarfs Earth, Earth
    # still dwarfs Pluto — while pulling a 60x spread of real radii into a 7x
    # spread you can actually see side by side. Nothing about the orbits moves.
    out = 0.0125 * (np.log10(RAD_KM) - 2.0) ** 1.35
    out[0] = 0.10 if IS_REAL else 0.10 * MASS[0] ** 0.4      # the star, kept readable
    return np.maximum(out, true_au)


# --------------------------------------------------------------- catalogue --
def load_catalogue():
    """
    The Yale Bright Star Catalogue, trimmed to five columns. Right ascension and
    declination are equatorial, so they get rotated into the ecliptic frame the
    planets live in (EQ 13's companion — the 23.44 degree tilt between the
    Earth's spin axis and its orbit, which is also why there are seasons).

    Distance comes from parallax where the catalogue has one. Where it does not,
    the star is parked on a far shell: unknown parallax in a bright-star
    catalogue means distant, and a distant star does not move when you do.
    """
    path = os.path.join(HERE, "bsc5_stars.csv")
    if not os.path.exists(path):
        return None
    rows = np.loadtxt(path, delimiter=",", comments="#")
    ra = np.radians(rows[:, 0])
    dec = np.radians(rows[:, 1])
    vmag = rows[:, 2]
    bv = rows[:, 3]
    dist_pc = rows[:, 4].copy()
    dist_pc[dist_pc <= 0.0] = 1000.0            # no parallax -> far shell

    # equatorial unit vector, then tilt into ecliptic coordinates
    x = np.cos(dec) * np.cos(ra)
    y = np.cos(dec) * np.sin(ra)
    z = np.sin(dec)
    ce, se = math.cos(OBLIQUITY), math.sin(OBLIQUITY)
    d = np.stack([x, y * ce + z * se, -y * se + z * ce], axis=1)

    pos_au = d * (dist_pc * PC_AU)[:, None]

    # EQ (13): magnitude is a logarithmic flux scale — five magnitudes is exactly
    # a factor of 100 — so apparent brightness is 10^(-0.4 m). Carry the
    # distance-independent luminosity, in units where dividing it by the square
    # of a distance in AU hands back an apparent flux on the magnitude scale
    # (1.0 = magnitude 0). Then a star seen from somewhere else is just the same
    # division with a different denominator, which is what makes the parsec warp
    # honest rather than an animation.
    flux = 10.0 ** (-0.4 * vmag)
    lum = flux * (dist_pc * PC_AU) ** 2
    temp = bv_to_temp(bv)
    rgb = np.stack([planck(l, temp) for l in LAM_RGB], axis=1)
    rgb /= rgb.max(axis=1, keepdims=True)
    return dict(pos_au=pos_au, dir=d, lum=lum, rgb=rgb, vmag=vmag, temp=temp,
                ra_deg=rows[:, 0], dec_deg=rows[:, 1], dist_pc=dist_pc, n=len(vmag),
                n_par=int((rows[:, 4] > 0).sum()))


CAT = load_catalogue()


# ------------------------------------------------------------------ checks --
def measure_precession(years, relativity, dt=2.0e-4):
    """
    Sun + Mercury alone, nothing else in the system, and watch the eccentricity
    vector turn. Isolating the two of them is the whole trick: in the full solar
    system Mercury's perihelion advances about 575 arcsec/century, of which ~532
    is the other planets pulling on it and only ~43 is relativity. Comparing a
    ten-body run against 43 would look like a catastrophic failure.

    Two bodies reduce exactly to one relative coordinate, so this runs on plain
    Python floats rather than NumPy arrays — same equations, no per-step array
    overhead, and about eight times faster, which matters because this is the
    one check that has to integrate for decades of model time.
    """
    i = NAMES.index("Mercury")
    mu = G * (MASS[0] + MASS[i])          # governs the relative orbit
    mu_s = G * MASS[0]                    # the mass that curves spacetime
    d = POS0[i] - POS0[0]
    w = VEL0[i] - VEL0[0]
    x, y, z = float(d[0]), float(d[1]), float(d[2])
    vx, vy, vz = float(w[0]), float(w[1]), float(w[2])
    c2 = C_AU_YR ** 2

    def accel(x, y, z, vx, vy, vz):
        r2 = x * x + y * y + z * z
        r = math.sqrt(r2)
        k = -mu / (r2 * r)
        ax, ay, az = k * x, k * y, k * z
        if relativity:
            v2 = vx * vx + vy * vy + vz * vz
            rv = x * vx + y * vy + z * vz
            pre = mu_s / (c2 * r2 * r)
            f = 4.0 * mu_s / r - v2
            ax += pre * (f * x + 4.0 * rv * vx)
            ay += pre * (f * y + 4.0 * rv * vy)
            az += pre * (f * z + 4.0 * rv * vz)
        return ax, ay, az

    n = int(years / dt)
    sample = max(1, n // 4000)
    ts, angs = [], []
    for k in range(n):
        for w_ in YOSHIDA_W:                       # Yoshida 4th order composition
            h = w_ * dt
            ax, ay, az = accel(x, y, z, vx, vy, vz)
            vx += 0.5 * h * ax; vy += 0.5 * h * ay; vz += 0.5 * h * az
            x += h * vx; y += h * vy; z += h * vz
            ax, ay, az = accel(x, y, z, vx, vy, vz)
            vx += 0.5 * h * ax; vy += 0.5 * h * ay; vz += 0.5 * h * az
        if k % sample == 0:
            # eccentricity vector, EQ (6), written out in scalars
            hx = y * vz - z * vy
            hy = z * vx - x * vz
            hz = x * vy - y * vx
            r = math.sqrt(x * x + y * y + z * z)
            ex = (vy * hz - vz * hy) / mu - x / r
            ey = (vz * hx - vx * hz) / mu - y / r
            ts.append(k * dt)
            angs.append(math.atan2(ey, ex))
    ts = np.array(ts)
    angs = np.unwrap(np.array(angs))
    # least squares slope: the periodic wobble inside each orbit averages away
    # over hundreds of orbits, the secular drift does not.
    slope = np.polyfit(ts, angs, 1)[0]               # radians per year
    return slope * ARCSEC * 100.0                    # arcsec per century


def run_checks():
    """
    Every assertion here is a thing a judge could ask you to defend, and each one
    fails loudly if the physics above is wrong. Pure NumPy on purpose: they run
    before Taichi is installed, on any laptop in the room.
    """
    ok = True

    def report(good, msg):
        nonlocal ok
        ok &= bool(good)
        print("[%s] %s" % ("PASS" if good else "FAIL", msg))

    print("=" * 78)
    print(SYSTEM_LABEL)
    print("=" * 78)

    # 1. The state vectors are real. Derive each planet's orbit back out of the
    #    numbers in the table and compare with the published elements. A single
    #    transposed digit produces an orbit that looks fine and fails this.
    if IS_REAL:
        worst = 0.0
        for nm, (a_pub, e_pub, i_pub) in PUBLISHED.items():
            k = NAMES.index(nm)
            mu = G * (MASS[0] + MASS[k])
            a, e, inc, _ = elements(POS0[k] - POS0[0], VEL0[k] - VEL0[0], mu)
            da = abs(a - a_pub) / a_pub
            worst = max(worst, da)
            good = da < 0.01 and abs(e - e_pub) < 0.012 and abs(inc - i_pub) < 0.25
            report(good, "ephemeris %-8s a=%9.5f AU (pub %8.5f)  e=%.5f (pub %.5f)  "
                         "i=%5.3f deg (pub %5.3f)" % (nm, a, a_pub, e, e_pub, inc, i_pub))
        print("       (osculating elements at J2000 differ from mean elements by "
              "a fraction of a percent — worst here %.3f%%)" % (worst * 100))

    # 2. Kepler III, by integration rather than assertion. Two-body, and the
    #    sqrt(M+m) correction is invisible for Earth and decisive for Jupiter.
    for nm in (("Earth", "Jupiter", "Neptune") if IS_REAL else (NAMES[1], NAMES[-1])):
        k = NAMES.index(nm)
        mu = G * (MASS[0] + MASS[k])
        a, e, _, _ = elements(POS0[k] - POS0[0], VEL0[k] - VEL0[0], mu)
        expect = 2.0 * math.pi * math.sqrt(a ** 3 / mu)
        m2 = np.array([MASS[0], MASS[k]])
        p = np.array([POS0[0], POS0[k]]) - POS0[0]
        v = np.array([VEL0[0], VEL0[k]]) - VEL0[0]
        p -= (m2[:, None] * p).sum(0) / m2.sum()
        v -= (m2[:, None] * v).sum(0) / m2.sum()
        rel0 = (p[1] - p[0])[:2]
        ang0 = math.atan2(rel0[1], rel0[0])
        dt = expect / 20000.0
        t, period, prev = 0.0, None, 0.0
        while t < expect * 1.4:
            step_leapfrog(p, v, m2, dt, relativity=False)
            t += dt
            rel = (p[1] - p[0])[:2]
            turn = math.atan2(rel[1], rel[0]) - ang0
            turn = (turn + math.pi) % (2.0 * math.pi) - math.pi
            if prev < 0.0 <= turn and t > expect * 0.5:
                period = t - dt * (turn / (turn - prev))
                break
            prev = turn
        err = abs(period - expect) / expect if period else 1.0
        report(period is not None and err < 1e-5,
               "Kepler III %-8s a=%8.4f AU -> T=%9.5f yr, integrated %9.5f  err %.1e"
               % (nm, a, expect, period or float("nan"), err))

    # 3. Symplectic integration keeps energy bounded. This is the one that fails
    #    in a beginner's code, because forward Euler is the obvious integrator
    #    and it leaks energy on every single step.
    #    Relativity OFF here on purpose: the 1PN term is velocity-dependent, so
    #    it is not part of the separable Hamiltonian the leapfrog is symplectic
    #    for, and it would put a slow drift into a test about drift.
    p, v = initial_state()
    e0 = total_energy(p, v, MASS)
    l0 = total_angmom(p, v, MASS)
    for _ in range(20000):
        step_leapfrog(p, v, MASS, 5e-4, relativity=False)
    drift = abs(total_energy(p, v, MASS) - e0) / abs(e0)
    ldrift = np.linalg.norm(total_angmom(p, v, MASS) - l0) / np.linalg.norm(l0)

    pe, ve = initial_state()
    for _ in range(20000):
        step_euler(pe, ve, MASS, 5e-4, relativity=False)
    edrift = abs(total_energy(pe, ve, MASS) - e0) / abs(e0)

    report(drift < 1e-6, "energy drift over 10 yr, leapfrog: %.2e (bound 1e-6, and it "
                         "oscillates rather than growing)" % drift)
    report(edrift > 200.0 * drift,
           "same 10 yr, same step, forward Euler: %.2e — %.0fx worse and growing. This "
           "is why the obvious integrator makes orbits fall apart" % (edrift, edrift / drift))
    report(ldrift < 1e-12, "angular momentum drift: %.2e — conserved to machine noise" % ldrift)

    # 4. The Sun moves. It is 99.86% of the mass and it still swings more than
    #    its own radius, because Jupiter is 318 Earths at 5.2 AU pulling back.
    p, v = initial_state()
    track = []
    for _ in range(24000):
        step_leapfrog(p, v, MASS, 5e-4, relativity=False)
        track.append(p[0].copy())
    track = np.array(track)
    swing_au = np.ptp(np.linalg.norm(track - track.mean(0), axis=1))
    swing_solar_radii = swing_au * AU_KM / 695700.0
    report(swing_solar_radii > 0.5,
           "the Sun wobbles %.4f AU over 12 yr = %.2f solar radii (a real N-body effect: "
           "it is what exoplanet radial-velocity surveys detect)" % (swing_au, swing_solar_radii))

    # 5. Mercury's perihelion. The headline. With relativity on we should land on
    #    43 arcsec/century; with it off, on zero — and the "off" number is also
    #    this integrator's own noise floor, so it has to be small for the "on"
    #    number to mean anything.
    if IS_REAL:
        k = NAMES.index("Mercury")
        mu = G * (MASS[0] + MASS[k])
        a, e, _, _ = elements(POS0[k] - POS0[0], VEL0[k] - VEL0[0], mu)
        # EQ (5): the closed-form answer, 6 pi GM / (c^2 a (1 - e^2)) per orbit
        per_orbit = 6.0 * math.pi * G * MASS[0] / (C_AU_YR ** 2 * a * (1.0 - e * e))
        orbits_per_cy = 100.0 / (2.0 * math.pi * math.sqrt(a ** 3 / mu))
        theory = per_orbit * orbits_per_cy * ARCSEC
        print("       theory: 6*pi*G*M/(c^2 a (1-e^2)) = %.3f arcsec/century" % theory)
        t0 = time.time()
        with_rel = measure_precession(40.0, True)
        without = measure_precession(40.0, False)
        signal = with_rel - without
        print("       (%.1f s of integration)" % (time.time() - t0))
        report(abs(without) < 2.5,
               "control run, relativity OFF: %+.2f arcsec/century. Newton alone gives no "
               "precession, so this is the integrator's own noise floor" % without)
        report(abs(with_rel - theory) < 2.5,
               "same orbit, relativity ON: %.2f arcsec/century" % with_rel)
        report(abs(signal - theory) < 1.0,
               "Mercury's perihelion advance is therefore %.2f arcsec/century "
               "(theory %.2f, measured by Le Verrier 42.98). Subtracting the control is "
               "the honest way to read it: it removes the integrator, not the physics"
               % (signal, theory))

    # 6. The Kirkwood gaps are Kepler's third law and nothing else.
    if IS_REAL:
        k = NAMES.index("Jupiter")
        mu = G * (MASS[0] + MASS[k])
        a_j, _, _, _ = elements(POS0[k] - POS0[0], VEL0[k] - VEL0[0], mu)
        for p_, q_, obs in KIRKWOOD:
            a_res = resonance_a(a_j, p_, q_)
            report(abs(a_res - obs) < 0.05,
                   "Kirkwood gap %d:%d predicted at %.3f AU, observed at %.2f AU"
                   % (p_, q_, a_res, obs))

    # 7. Roche: why Saturn has rings and not another moon. The rings sit inside
    #    the limit, the innermost real moon sits outside it.
    d_roche = roche_limit(58232.0, 0.687, 0.9)          # Saturn, water ice
    report(117580.0 < d_roche < 185540.0,
           "Saturn's Roche limit for ice at %.0f km: outside the B ring (117,580 km), "
           "inside Mimas (185,540 km)" % d_roche)

    # 8. Wien, colour, and the catalogue.
    peak_nm = WIEN_B / STAR_TEMP_K * 1e9
    report(495.0 < peak_nm < 510.0,
           "EQ (10) Wien peak at %.0f K = %.1f nm — the Sun peaks in the middle of "
           "our vision" % (STAR_TEMP_K, peak_nm))
    t_sun = bv_to_temp(0.65)
    report(abs(t_sun - 5772.0) < 60.0,
           "B-V 0.65 -> %.0f K by Ballesteros (the Sun is 5772 K), so the catalogue's "
           "colours are temperatures" % t_sun)
    cool, hot = blackbody_rgb(3000.0), blackbody_rgb(10000.0)
    report(cool[0] / cool[2] > 2.0 and hot[0] / hot[2] < 1.0,
           "blackbody colour: 3000 K R/B=%.2f (red), 10000 K R/B=%.2f (blue)"
           % (cool[0] / cool[2], hot[0] / hot[2]))
    ratio = (440e-9 ** -4.0) / (700e-9 ** -4.0)
    report(abs(ratio - (700.0 / 440.0) ** 4) < 1e-9,
           "EQ (15) Rayleigh blue/red scattering = %.2fx (why the sky is blue)" % ratio)

    if CAT is not None:
        # Polaris sits within a degree of the north CELESTIAL pole, so pick it by
        # declination. Its ECLIPTIC latitude then has to come out near 66.1 deg,
        # because the two poles are 23.44 deg apart — which is a direct check
        # that the equatorial-to-ecliptic rotation is the right way round. Select
        # on ecliptic latitude instead and you get Vega, at 61.7, and a puzzle.
        lat = np.degrees(np.arcsin(CAT["dir"][:, 2]))
        polar = CAT["dec_deg"] > 88.0
        pole_star = int(np.argmin(np.where(polar, CAT["vmag"], 99.0)))
        report(polar.any() and abs(lat[pole_star] - 66.1) < 1.0,
               "catalogue: %d stars, %d with a measured parallax; Polaris (dec %.2f deg) "
               "sits at ecliptic latitude %.2f deg — 90 - 23.44 = 66.56, so the frame "
               "rotation is right" % (CAT["n"], CAT["n_par"],
                                      CAT["dec_deg"][pole_star], lat[pole_star]))
        report(abs(CAT["vmag"].min() + 1.46) < 0.02,
               "brightest star in the catalogue is magnitude %.2f — that is Sirius, so "
               "the file parsed correctly" % CAT["vmag"].min())

        # Orion's belt. Look up the three stars by their published coordinates,
        # then ask whether the catalogue agrees that they are in a straight line.
        # Nothing in this file arranges them: if the sky renders as the real sky,
        # it is because 9,096 rows of right ascension and declination say so.
        ra_cat = CAT["ra_deg"]
        dec_cat = CAT["dec_deg"]
        belt = []
        for nm, ra_p, dec_p in (("Mintaka", 83.00, -0.30), ("Alnilam", 84.05, -1.20),
                                ("Alnitak", 85.19, -1.94)):
            sep = np.hypot((ra_cat - ra_p) * np.cos(np.radians(dec_cat)), dec_cat - dec_p)
            k = int(np.argmin(sep))
            belt.append((ra_cat[k], dec_cat[k], sep[k]))
        worst_sep = max(b[2] for b in belt)
        cx = math.cos(math.radians(belt[1][1]))
        dx, dy = (belt[2][0] - belt[0][0]) * cx, belt[2][1] - belt[0][1]
        px, py = (belt[1][0] - belt[0][0]) * cx, belt[1][1] - belt[0][1]
        span = math.hypot(dx, dy)
        off = abs(px * dy - py * dx) / span
        report(worst_sep < 0.02 and off < 0.2,
               "Orion's belt is in the catalogue to within %.4f deg, and its middle star "
               "lies %.3f deg off the line joining the other two across a %.2f deg span — "
               "the constellations are there because the coordinates are real"
               % (worst_sep, off, span))
    else:
        print("[skip] bsc5_stars.csv not found — the sky will fall back to noise")

    print("-" * 78)
    assert ok, "physics self-test FAILED"
    print("all physics checks passed.")


# --------------------------------------------------------------- rendering --
if HAVE_TI:
    try:
        ti.init(arch=ti.gpu)
    except Exception:
        ti.init(arch=ti.cpu)
        print("WARNING: no GPU backend, running on CPU. Use --quality low.")

    QUALITY = {"low": (800, 450), "med": (1152, 648), "high": (1600, 900)}
    W, H = QUALITY[args.quality]
    NSTAR = CAT["n"] if CAT else 0
    NBELT = max(0, args.belt)

    b_pos = ti.Vector.field(3, ti.f32, shape=N)
    b_rad = ti.field(ti.f32, shape=N)
    mass_f = ti.field(ti.f32, shape=N)
    b_col = ti.Vector.field(3, ti.f32, shape=N)
    b_atm = ti.field(ti.f32, shape=N)
    pixels = ti.Vector.field(3, ti.f32, shape=(W, H))
    frame_buf = ti.Vector.field(3, ti.f32, shape=(W, H))
    cam_pos = ti.Vector.field(3, ti.f32, shape=())
    cam_fwd = ti.Vector.field(3, ti.f32, shape=())
    cam_right = ti.Vector.field(3, ti.f32, shape=())
    cam_up = ti.Vector.field(3, ti.f32, shape=())
    fov = ti.field(ti.f32, shape=())
    exposure = ti.field(ti.f32, shape=())
    star_col = ti.Vector.field(3, ti.f32, shape=())
    sky_col = ti.Vector.field(3, ti.f32, shape=())
    hit_id = ti.field(ti.i32, shape=(W, H))

    if NSTAR:
        s_pos = ti.Vector.field(3, ti.f32, shape=NSTAR)     # AU, ecliptic
        s_lum = ti.field(ti.f32, shape=NSTAR)
        s_rgb = ti.Vector.field(3, ti.f32, shape=NSTAR)
    if NBELT:
        a_pos = ti.Vector.field(3, ti.f32, shape=NBELT)
        a_vel = ti.Vector.field(3, ti.f32, shape=NBELT)

    # ------------------------------------------------------------ the sky ---
    @ti.kernel
    def splat_stars():
        """
        Project all 9,096 catalogue stars straight onto the screen, once per
        frame. A star is a point source: it belongs in one pixel, not smeared
        across a texture that then gets magnified into visible squares. Landing
        it on a sub-pixel position with a bilinear footprint is what makes a
        starfield look like a starfield.

        Doing it from the camera's actual position (rather than off a baked
        panorama) means parallax is exact and free — which is the whole point of
        carrying real distances for the 3,056 stars that have a measured one.
        """
        aspect = float(W) / float(H)
        half = ti.tan(fov[None] * 0.5)
        fwd, right, up = cam_fwd[None], cam_right[None], cam_up[None]
        for k in range(NSTAR):
            d = s_pos[k] - cam_pos[None]
            z = d.dot(fwd)
            if z > 1e-6:
                r2 = d.dot(d)
                # Apparent flux on the magnitude scale, then a single gain that
                # divides out the auto-exposure. The sky is exposed for
                # legibility while the planets are exposed for their real
                # brightness: no camera can hold both Jupiter and a magnitude 6
                # star in one frame, and every planetarium makes this same call.
                # What stays exact is every star's brightness RELATIVE to the
                # others, its colour, and where it is.
                b = s_lum[k] / r2 * (9.0 / exposure[None])
                if b > 2e-4:
                    u = d.dot(right) / (z * half * aspect)
                    v = d.dot(up) / (z * half)
                    if -1.0 < u < 1.0 and -1.0 < v < 1.0:
                        x = (u * 0.5 + 0.5) * W - 0.5
                        y = (v * 0.5 + 0.5) * H - 0.5
                        ix, iy = int(ti.floor(x)), int(ti.floor(y))
                        # A bright star covers more of your retina than a faint
                        # one, which is why Orion is a shape and not seven equal
                        # dots. Widen the point-spread with brightness and keep
                        # the total flux fixed, so the extra size comes from the
                        # core saturating rather than from inventing light.
                        sig = ti.min(0.40 + 0.24 * ti.log(1.0 + b * 6.0), 1.15)
                        for dj in ti.static(range(-3, 4)):
                            for di in ti.static(range(-3, 4)):
                                px, py = ix + di, iy + dj
                                if 0 <= px < W and 0 <= py < H and hit_id[px, py] < 0:
                                    ex = px - x
                                    ey = py - y
                                    w = ti.exp(-(ex * ex + ey * ey) / (2.0 * sig * sig))
                                    frame_buf[px, py] += s_rgb[k] * (b * w)

    # --------------------------------------------------------- the bodies ---
    @ti.func
    def hit_sphere(ro, rd, c, r):
        """Nearest positive root of |ro + t*rd - c|^2 = r^2, or -1 for a miss."""
        oc = ro - c
        b = oc.dot(rd)
        cc = oc.dot(oc) - r * r
        disc = b * b - cc
        t = -1.0
        if disc > 0.0:
            s = ti.sqrt(disc)
            t0 = -b - s
            t1 = -b + s
            if t0 > 1e-7:
                t = t0
            elif t1 > 1e-7:
                t = t1
        return t

    @ti.kernel
    def render():
        aspect = float(W) / float(H)
        half = ti.tan(fov[None] * 0.5)
        fwd, right, up = cam_fwd[None], cam_right[None], cam_up[None]

        for i, j in frame_buf:
            u = (2.0 * (i + 0.5) / W - 1.0) * half * aspect
            v = (2.0 * (j + 0.5) / H - 1.0) * half
            rd = (fwd + right * u + up * v).normalized()
            ro = cam_pos[None]

            best_t = 1e30
            best_k = -1
            for k in range(N):
                t = hit_sphere(ro, rd, b_pos[k], b_rad[k])
                if 0.0 < t < best_t:
                    best_t = t
                    best_k = k

            col = ti.Vector([0.0, 0.0, 0.0])
            if best_k == 0:
                # The only emitter. Kept just bright enough to read as a star
                # without clipping every channel to 1.0 — push this higher and a
                # 3000 K red dwarf tone-maps to the same white as a blue giant,
                # which throws away the one colour the physics earned.
                col = star_col[None] * 1.6
            elif best_k > 0:
                p = ro + rd * best_t
                n = (p - b_pos[best_k]).normalized()
                to_star = b_pos[0] - p
                dist = to_star.norm()
                ldir = to_star / dist

                # Lambert. The terminator and the crescent come from this dot
                # product alone — no phase is ever drawn by hand.
                diff = ti.max(n.dot(ldir), 0.0)

                # Shadow ray: another body between here and the star is an eclipse.
                shadow = 1.0
                for k in range(1, N):
                    if k != best_k:
                        ts = hit_sphere(p + n * 1e-6, ldir, b_pos[k], b_rad[k])
                        if 0.0 < ts < dist:
                            shadow = 0.0
                lit = diff * shadow
                # Inverse square, normalised to 1 AU: an outer planet really is
                # this much darker, which is why Neptune is hard to see.
                flux = 1.0 / ti.max(dist * dist, 1e-6)
                col = b_col[best_k] * (star_col[None] * lit * flux + 0.015)

                # Rayleigh limb: grazing views look through more air, so the
                # blue-scattering edge lights up. Only on the lit side.
                fres = ti.pow(1.0 - ti.max(n.dot(-rd), 0.0), 3.0)
                col += sky_col[None] * (b_atm[best_k] * fres * lit * flux * 1.1)
            else:
                sd = b_pos[0] - ro
                sdir = sd.normalized()
                ang = ti.acos(ti.min(ti.max(rd.dot(sdir), -1.0), 1.0))
                # Two exponentials: a tight corona hugging the disc plus a faint
                # wide halo. A 1/ang^2 falloff looks physical but never reaches
                # zero, so it fogs the whole frame grey and space stops looking
                # like space.
                glare = 1.0 / ti.max(sd.dot(sd), 1e-4)
                col += star_col[None] * ti.min(glare, 4.0) * (
                    0.55 * ti.exp(-ang / 0.040) + 0.006 * ti.exp(-ang / 0.14))

            frame_buf[i, j] = col
            hit_id[i, j] = best_k

    @ti.kernel
    def splat_belt():
        """
        The belt is 24,000 massless test particles. Ray-tracing them would mean
        24,000 sphere tests per pixel; projecting them to the screen instead is
        one operation each, and at these sizes a point IS the correct image.

        The loop has to be the outermost statement in the kernel — that is what
        Taichi parallelises. Wrapping it in an `if` to handle a visibility flag
        quietly turns 24,000 GPU threads into one, so the flag is tested in
        Python and this kernel simply is not called when the belt is hidden.

        ponytail: no occlusion test — a rock behind Jupiter still draws. At a
        pixel apiece nobody has ever noticed. Depth-sort if you add big ones.
        """
        aspect = float(W) / float(H)
        half = ti.tan(fov[None] * 0.5)
        fwd, right, up = cam_fwd[None], cam_right[None], cam_up[None]
        for k in range(NBELT):
            d = a_pos[k] - cam_pos[None]
            z = d.dot(fwd)
            if z > 1e-4:
                u = d.dot(right) / (z * half * aspect)
                v = d.dot(up) / (z * half)
                if -1.0 < u < 1.0 and -1.0 < v < 1.0:
                    i = int((u * 0.5 + 0.5) * W)
                    j = int((v * 0.5 + 0.5) * H)
                    if 0 <= i < W and 0 <= j < H:
                        r2 = a_pos[k].dot(a_pos[k])
                        frame_buf[i, j] += ti.Vector([0.55, 0.5, 0.44]) * (
                            0.5 / ti.max(r2, 1.0))

    lum_sum = ti.field(ti.f32, shape=())
    lum_n = ti.field(ti.i32, shape=())

    @ti.kernel
    def meter():
        """
        Spot metering, for auto-exposure. This is not a cheat to make things look
        nice: sunlight at Neptune is 1/900th of sunlight at Earth, and a camera
        flying between them has to change its aperture or one end of the trip is
        black and the other is white. Doing it in the tonemapper leaves the
        physics — the inverse-square law in the shading above — completely
        intact, and only changes what the film is set to.

        It meters the PLANETS, not the whole frame. Space is 99.9% empty, so
        averaging the frame is averaging black, and the exposure runs away until
        every planet is a white blob with its colour bleached out. Metering the
        subject is what a photographer does for exactly the same reason.
        """
        lum_sum[None] = 0.0
        lum_n[None] = 0
        for i, j in frame_buf:
            if hit_id[i, j] > 0:                      # planets only, not the star
                c = frame_buf[i, j]
                lum_sum[None] += 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
                lum_n[None] += 1

    @ti.kernel
    def meter_all():
        lum_sum[None] = 0.0
        for i, j in frame_buf:
            c = frame_buf[i, j]
            lum_sum[None] += 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]

    def auto_exposure(prev=None, target=0.16, blend=1.0):
        meter()
        n = lum_n[None]
        if n > 24:
            mean = lum_sum[None] / float(n)
        else:
            # nothing in shot — out past Neptune, or staring into open sky.
            # Fall back to the whole frame with a much dimmer target.
            meter_all()
            mean = lum_sum[None] / float(W * H)
            target = 0.006
        want = min(max(target / max(mean, 1e-9), 0.05), 3000.0)
        e = want if prev is None else prev * (1.0 - blend) + want * blend
        exposure[None] = e
        return e

    @ti.kernel
    def tonemap():
        e = exposure[None]
        for i, j in pixels:
            c = frame_buf[i, j]
            c = ti.Vector([1.0 - ti.exp(-c[0] * e), 1.0 - ti.exp(-c[1] * e),
                           1.0 - ti.exp(-c[2] * e)])
            pixels[i, j] = ti.Vector([ti.pow(c[0], 1.0 / 2.2), ti.pow(c[1], 1.0 / 2.2),
                                      ti.pow(c[2], 1.0 / 2.2)])

    @ti.kernel
    def step_belt(dt: ti.f32, nbody: ti.i32):
        """
        Same leapfrog as the planets, run on the GPU for every rock at once. The
        rocks feel the planets; the planets do not feel the rocks. That is the
        standard test-particle approximation and it is a real assumption worth
        naming: the whole belt is about 4% of the Moon's mass, so it is a good one.
        """
        for k in range(NBELT):
            v = a_vel[k]
            p = a_pos[k]
            acc = ti.Vector([0.0, 0.0, 0.0])
            for b in range(nbody):
                d = b_pos[b] - p
                r2 = d.dot(d) + 1e-8
                acc += d * G * mass_f[b] / (r2 * ti.sqrt(r2))
            v += acc * (0.5 * dt)
            p += v * dt
            acc = ti.Vector([0.0, 0.0, 0.0])
            for b in range(nbody):
                d = b_pos[b] - p
                r2 = d.dot(d) + 1e-8
                acc += d * G * mass_f[b] / (r2 * ti.sqrt(r2))
            v += acc * (0.5 * dt)
            a_pos[k] = p
            a_vel[k] = v

    def seed_belt():
        """
        Lay the rocks down with the Kirkwood gaps already carved, because
        carving them honestly takes a million years of integration and the
        workshop is an hour. The gap POSITIONS are computed from EQ (7), not
        drawn by hand, and once running the rocks do move under real gravity.
        ponytail: initialised gaps, not evolved ones. The honest upgrade is a
        long offline run — see the note in the README.
        """
        rng = np.random.default_rng(7)
        k = NAMES.index("Jupiter") if IS_REAL else N - 1
        mu = G * (MASS[0] + MASS[k])
        a_j, _, _, _ = elements(POS0[k] - POS0[0], VEL0[k] - VEL0[0], mu)
        gaps = [resonance_a(a_j, p_, q_) for p_, q_, _ in KIRKWOOD]

        # Put the belt where the resonances actually are rather than at a
        # hardcoded 2.06-3.42 AU. For our Jupiter that lands on the real belt;
        # for a generated system the big planet sits somewhere else entirely,
        # and a fixed range would render a smooth band under a comment claiming
        # gaps that are nowhere near it.
        lo, hi = min(gaps) * 0.82, max(gaps) * 1.05

        a = np.empty(0)
        while len(a) < NBELT:
            cand = rng.uniform(lo, hi, NBELT)
            keep = np.ones(len(cand), bool)
            for g in gaps:
                # gap width scales with where the gap is, so this still carves a
                # visible hole when the resonances sit at 10 AU instead of 2.5
                keep &= np.abs(cand - g) > (0.009 + 0.020 * rng.random(len(cand))) * g
            a = np.concatenate([a, cand[keep]])
        a = a[:NBELT]

        e = np.abs(rng.normal(0.0, 0.09, NBELT))
        inc = np.radians(np.abs(rng.normal(0.0, 7.0, NBELT)))
        nu = rng.uniform(0.0, 2.0 * math.pi, NBELT)
        node = rng.uniform(0.0, 2.0 * math.pi, NBELT)
        mu0 = G * MASS[0]
        r = a * (1.0 - e * e) / (1.0 + e * np.cos(nu))
        h = np.sqrt(mu0 * a * (1.0 - e * e))
        rp = np.stack([r * np.cos(nu), r * np.sin(nu), np.zeros(NBELT)], 1)
        vp = np.stack([-mu0 / h * np.sin(nu), mu0 / h * (e + np.cos(nu)),
                       np.zeros(NBELT)], 1)
        ci, si = np.cos(inc), np.sin(inc)
        cn, sn = np.cos(node), np.sin(node)
        def rot(x):
            y = np.stack([x[:, 0], ci * x[:, 1] - si * x[:, 2],
                          si * x[:, 1] + ci * x[:, 2]], 1)
            return np.stack([cn * y[:, 0] - sn * y[:, 1],
                             sn * y[:, 0] + cn * y[:, 1], y[:, 2]], 1)
        return rot(rp) + POS0[0], rot(vp) + VEL0[0]

    def push_statics(true_scale):
        radii = display_radii(true_scale)
        b_rad.from_numpy(radii.astype(np.float32))
        b_col.from_numpy(SURF.astype(np.float32))
        b_atm.from_numpy(ATMOS.astype(np.float32))
        mass_f.from_numpy(MASS.astype(np.float32))
        star_col[None] = ti.Vector(STAR_RGB.astype(np.float32).tolist())
        sky_col[None] = ti.Vector(SKY_RGB.astype(np.float32).tolist())
        if NSTAR:
            s_pos.from_numpy(CAT["pos_au"].astype(np.float32))
            s_lum.from_numpy(CAT["lum"].astype(np.float32))
            s_rgb.from_numpy(CAT["rgb"].astype(np.float32))
        return radii

    def set_basis(fwd, up_hint=(0.0, 0.0, 1.0)):
        f = np.array(fwd, float)
        f /= np.linalg.norm(f)
        r = np.cross(f, np.array(up_hint, float))
        if np.linalg.norm(r) < 1e-6:
            r = np.cross(f, np.array([0.0, 1.0, 0.0]))
        r /= np.linalg.norm(r)
        u = np.cross(r, f)
        cam_fwd[None] = ti.Vector(f.tolist())
        cam_right[None] = ti.Vector(r.tolist())
        cam_up[None] = ti.Vector(u.tolist())

    def draw(show_belt, prev_exp=None, blend=1.0):
        # Order matters: meter on the bodies alone, before any star or asteroid
        # light lands in the buffer, or the metering is measuring the sky again.
        render()
        e = auto_exposure(prev_exp, blend=blend)
        if NSTAR:
            splat_stars()
        if NBELT and show_belt:
            splat_belt()
        tonemap()
        return e

    # The rocks are stepped at their own pace, not the frame's. Crank the time
    # slider to 40 yr/s and a single frame covers 0.2 yr — against a four-year
    # asteroid orbit that is 20 steps per orbit, and the belt visibly deforms
    # exactly when someone is showing it off. Cap the step instead.
    BELT_DT_MAX = 0.02

    def advance_belt(span):
        left = span
        while left > 1e-12:
            h = min(left, BELT_DT_MAX)
            step_belt(h, N)
            left -= h


def scale_banner(radii, true_scale):
    if true_scale:
        return "radii: TRUE SCALE (a rocky planet is ~4e-5 AU across — look closely)"
    boost = radii[1] / (RAD_KM[1] / AU_KM)
    return ("orbits: true scale | radii: log-compressed, %s drawn %s x too big "
            "(press T for the truth)" % (NAMES[1], "{:,.0f}".format(boost)))


def system_summary():
    """What is in the system, and why — printed so it can be argued with."""
    lines = ["%s" % SYSTEM_LABEL,
             "  star %.2f Msun, %.0f K, L=%.3f Lsun, habitable zone %.2f-%.2f AU"
             % (MASS[0], STAR_TEMP_K, LUM, HZ[0], HZ[1])]
    for i in range(1, N):
        mu = G * (MASS[0] + MASS[i])
        a, e, inc, _ = elements(POS0[i] - POS0[0], VEL0[i] - VEL0[0], mu)
        per = 2.0 * math.pi * math.sqrt(a ** 3 / mu)
        temperate = HZ[0] <= a <= HZ[1]
        lines.append("  %-9s a=%8.3f AU  e=%.3f  i=%5.2f deg  r=%7.0f km  T=%9.3f yr%s"
                     % (NAMES[i], a, e, inc, RAD_KM[i], per,
                        "   <- in the habitable zone" if temperate else ""))
    if CAT:
        lines.append("  sky: %d real stars, %d with a measured distance"
                     % (CAT["n"], CAT["n_par"]))
    return "\n".join(lines)


def bench(path):
    pos, vel = initial_state()
    for _ in range(600):                    # 0.3 yr, so the planets are not collinear
        step_leapfrog(pos, vel, MASS, 5e-4, relativity=not args.no_relativity)
    radii = push_statics(args.true_scale)
    b_pos.from_numpy(pos.astype(np.float32))
    if NBELT:
        bp, bv = seed_belt()
        a_pos.from_numpy(bp.astype(np.float32))
        a_vel.from_numpy(bv.astype(np.float32))
        advance_belt(0.2)          # also forces the GPU kernel to compile here
    eye = np.array([args.zoom * math.cos(math.radians(24.0)) * math.cos(math.radians(35.0)),
                    args.zoom * math.cos(math.radians(24.0)) * math.sin(math.radians(35.0)),
                    args.zoom * math.sin(math.radians(24.0))])
    cam_pos[None] = ti.Vector(eye.tolist())
    if args.look:
        # Aim at a right ascension and declination, rotated into the ecliptic
        # frame exactly as the catalogue is. Point it at 5.5h, 0 deg and Orion
        # has to be there — that is the check that the sky is the real sky.
        rah, decd = (float(t) for t in args.look.split(","))
        ra, dec = math.radians(rah * 15.0), math.radians(decd)
        eq = (math.cos(dec) * math.cos(ra), math.cos(dec) * math.sin(ra), math.sin(dec))
        ce, se = math.cos(OBLIQUITY), math.sin(OBLIQUITY)
        set_basis((eq[0], eq[1] * ce + eq[2] * se, -eq[1] * se + eq[2] * ce))
    else:
        set_basis(-eye)
    fov[None] = math.radians(55.0)
    e = draw(True)
    ti.tools.imwrite(pixels.to_numpy(), path)
    print(system_summary())
    print(scale_banner(radii, args.true_scale))
    # What actually landed in the frame. A headless render that comes back black
    # is the most common "it is broken" report, and nine times out of ten the
    # answer is that everything was behind the camera.
    hits = hit_id.to_numpy()
    seen = ["%s %dpx" % (NAMES[k], int((hits == k).sum()))
            for k in range(N) if (hits == k).any()]
    print("in frame: %s | sky %.0f%% | auto-exposure %.0f"
          % (", ".join(seen) or "nothing", 100.0 * (hits < 0).mean(), e))
    print("wrote %s  (%dx%d)" % (path, W, H))


# ------------------------------------------------------------------ main ----
def main():
    true_scale = args.true_scale
    radii = push_statics(true_scale)
    pos, vel = initial_state()
    relativity = not args.no_relativity

    if NBELT:
        bp, bv = seed_belt()
        a_pos.from_numpy(bp.astype(np.float32))
        a_vel.from_numpy(bv.astype(np.float32))

    try:
        window = ti.ui.Window("Star system — Simathon 02", (W, H))
    except Exception as e:
        print("Could not open a window (GPU/Vulkan drivers?). Error:", e)
        sys.exit(1)
    canvas = window.get_canvas()
    gui = window.get_gui()

    print(__doc__)
    print(system_summary())
    print(scale_banner(radii, true_scale))
    print("relativity (1PN): %s" % ("ON" if relativity else "OFF"))

    # Free camera: position plus a yaw/pitch, so you can actually go somewhere
    # rather than being tied to a turntable around the origin.
    eye = np.array([args.zoom * 0.75, -args.zoom * 0.6, args.zoom * 0.45])
    yaw = math.atan2(-eye[1], -eye[0])
    pitch = math.asin(-eye[2] / np.linalg.norm(eye))
    fov[None] = math.radians(55.0)
    exp_state = None
    years_per_sec = 0.25
    dt = 5e-4
    paused = False
    show_belt = True
    frame = 0
    warp_pc = 0.0
    last_mouse = None
    prev = time.time()
    fps = 0.0

    def forward():
        return np.array([math.cos(pitch) * math.cos(yaw),
                         math.cos(pitch) * math.sin(yaw), math.sin(pitch)])

    if args.record:
        os.makedirs(args.record_dir, exist_ok=True)

    while window.running:
        for e in (window.get_events(ti.ui.PRESS) if not args.record else []):
            if e.key == ti.ui.ESCAPE:
                window.running = False
            elif e.key == ti.ui.SPACE:
                paused = not paused
            elif e.key == ",":
                years_per_sec = max(0.005, years_per_sec / 1.6)
            elif e.key == ".":
                years_per_sec = min(40.0, years_per_sec * 1.6)
            elif e.key == "t":
                true_scale = not true_scale
                radii = push_statics(true_scale)
                print(scale_banner(radii, true_scale))
            elif e.key == "b":
                show_belt = not show_belt
            elif e.key == "g" and CAT:
                # A parsec is 206,265 AU. Warping one is leaving the solar system
                # entirely — and the constellations start to come apart, because
                # 3,056 of these stars have a real measured distance.
                warp_pc += 1.0
                eye = forward() * (warp_pc * 206264.806)
            elif e.key == "h" and CAT:
                warp_pc = max(0.0, warp_pc - 1.0)
                eye = forward() * (warp_pc * 206264.806) if warp_pc else np.array(
                    [args.zoom * 0.75, -args.zoom * 0.6, args.zoom * 0.45])
            elif e.key == ti.ui.BACKSPACE:
                warp_pc = 0.0
                eye = np.array([args.zoom * 0.75, -args.zoom * 0.6, args.zoom * 0.45])
                yaw = math.atan2(-eye[1], -eye[0])
                pitch = math.asin(-eye[2] / np.linalg.norm(eye))
            elif len(e.key) == 1 and e.key in "0123456789":
                k = int(e.key)
                if k < N:
                    # Park just outside the body, looking at it.
                    off = max(radii[k] * 4.0, 0.02)
                    eye = pos[k] + np.array([off, off, off * 0.4])
                    d = pos[k] - eye
                    yaw = math.atan2(d[1], d[0])
                    pitch = math.asin(d[2] / np.linalg.norm(d))
                    warp_pc = 0.0
            elif e.key == "p":
                window.save_image("starsystem_%d.png" % frame)
                print("saved starsystem_%d.png" % frame)

        if args.record:
            # A scripted orbit rather than the keyboard: one full lap of azimuth
            # over the whole clip, a slow bob in elevation, and a gentle push-in
            # around the midpoint, so a still frame from anywhere in the clip
            # already looks composed.
            t = frame / max(args.record - 1, 1)
            az = 2.0 * math.pi * t
            el = math.radians(22.0) + math.radians(9.0) * math.sin(2.0 * math.pi * t * 0.5)
            dist = args.zoom * (1.0 - 0.22 * math.sin(math.pi * t))
            eye = np.array([dist * math.cos(el) * math.cos(az),
                            dist * math.cos(el) * math.sin(az),
                            dist * math.sin(el)])
            f = -eye / np.linalg.norm(eye)
            # fixed wall-clock step, so the clip's pacing does not depend on how
            # fast this machine happens to render each frame
            wall, fps, prev = 1.0 / 30.0, 30.0, time.time()
        else:
            # Fly. Speed scales with how far the nearest body is, which is the
            # whole answer to the scale problem: the same key feels right next
            # to a moon and out past Neptune.
            near = min(np.linalg.norm(pos - eye, axis=1).min(), np.linalg.norm(eye) + 1e-3)
            speed = max(near * 0.9, 1e-4) * (10.0 if window.is_pressed(ti.ui.SHIFT) else 1.0)
            f = forward()
            right = np.cross(f, np.array([0.0, 0.0, 1.0]))
            nr = np.linalg.norm(right)
            right = right / nr if nr > 1e-9 else np.array([0.0, 1.0, 0.0])
            up = np.cross(right, f)
            wall_move = 0.016 * speed
            if window.is_pressed("w"):
                eye = eye + f * wall_move
            if window.is_pressed("s"):
                eye = eye - f * wall_move
            if window.is_pressed("a"):
                eye = eye - right * wall_move
            if window.is_pressed("d"):
                eye = eye + right * wall_move
            if window.is_pressed("r"):
                eye = eye + up * wall_move
            if window.is_pressed("f"):
                eye = eye - up * wall_move

            if window.is_pressed(ti.ui.LMB):
                mx, my = window.get_cursor_pos()
                if last_mouse is not None:
                    yaw -= (mx - last_mouse[0]) * 3.0
                    pitch = max(-1.5, min(1.5, pitch + (my - last_mouse[1]) * 3.0))
                last_mouse = (mx, my)
            else:
                last_mouse = None

            now = time.time()
            wall = min(now - prev, 0.05)     # cap so a stall does not fling planets
            fps = 0.9 * fps + 0.1 / max(now - prev, 1e-4)
            prev = now
        if not paused:
            substeps = int(min(400, max(1, wall * years_per_sec / dt)))
            for _ in range(substeps):
                step_leapfrog(pos, vel, MASS, dt, relativity)
            if NBELT:
                # the planets are held fixed across the frame's worth of belt
                # steps; over 0.2 yr Jupiter barely moves and it is the only one
                # the rocks really feel
                b_pos.from_numpy(pos.astype(np.float32))
                advance_belt(dt * substeps)

        b_pos.from_numpy(pos.astype(np.float32))
        cam_pos[None] = ti.Vector(eye.tolist())
        set_basis(f)
        # blend the exposure across frames, so flying into the glare fades like
        # an eye adjusting instead of strobing
        exp_state = draw(show_belt, exp_state, blend=0.10)
        canvas.set_image(pixels)

        with gui.sub_window("Solar system", 0.0, 0.0, 0.44, 0.16):
            gui.text("%.0f fps   %.2f yr/s   exp %.2f%s" % (fps, years_per_sec, exp_state or 0.0,
                                                 "   PAUSED" if paused else ""))
            gui.text("%.4f AU from the Sun%s" % (np.linalg.norm(eye - pos[0]),
                                                 "   +%.0f pc" % warp_pc if warp_pc else ""))
            gui.text("1PN relativity %s | belt %s" % ("on" if relativity else "off",
                                                      "on" if show_belt else "off"))
        # save BEFORE presenting: after show() the swapchain has already
        # flipped and save_image would dump the blank back buffer
        if args.record:
            window.save_image(os.path.join(args.record_dir, "f%05d.png" % frame))
            if frame + 1 >= args.record:
                print("recorded %d frames to %s/" % (frame + 1, args.record_dir))
                window.running = False
        elif args.frames and frame + 1 >= args.frames:
            window.save_image("smoke.png")
            print("ran %d interactive frames, wrote smoke.png" % (frame + 1))
            window.running = False
        window.show()
        frame += 1


if __name__ == "__main__":
    if args.check:
        run_checks()
    elif args.bench:
        bench(args.bench)
    else:
        main()
