"""
real_sky.py — Simathon 02, the second half: a system you invent, under a sky
you did not.

Two ideas, and they pull in opposite directions in a way worth noticing.

  INVENTED. Give it one number — how heavy the star is — and everything else
  follows. Brightness from the mass, radius from the mass, colour from
  brightness and radius, where a planet has to sit for liquid water from the
  brightness, rocky-or-gassy from where the ice line falls. None of it is
  random. Change --mass and the whole system re-derives.

  REAL. The 9,096 stars behind it are the Yale Bright Star Catalogue, at their
  measured right ascension and declination, coloured by their measured B-V.
  Nothing about the background is invented, which is why you can find Orion.

Run:      python real_sky.py --mass 1.0    (needs: pip install taichi)
Verify:   python real_sky.py --check
Picture:  python real_sky.py --bench out.png

Controls:
  W A S D   fly            R / F   up / down      drag mouse   look
  SHIFT     10x throttle   , / .   time           SPACE        pause
  ESC       quit
"""

import argparse
import math
import os
import sys

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--mass", type=float, default=1.0, help="the star's mass in solar masses")
parser.add_argument("--seed", type=int, default=1, help="which system this mass produces")
parser.add_argument("--check", action="store_true")
parser.add_argument("--bench", type=str, default="")
args = parser.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))

# AU, solar masses, years — so Newton's constant is 4*pi^2 and a 1 AU orbit
# around a 1 Msun star takes exactly 1 year.
G = 4.0 * math.pi ** 2
PC_AU = 206264.806
OBLIQUITY = math.radians(23.4392911)
SUN_TEMP_K = 5772.0
H_PLANCK, C_LIGHT, K_BOLTZ = 6.62607015e-34, 2.99792458e8, 1.380649e-23
LAM_RGB = np.array([600e-9, 550e-9, 450e-9])


# ------------------------------------------------------- one number in ------
def derive_star(m):
    """
    Everything about a main-sequence star from its mass alone.

        L / Lsun = M^3.5      more mass means very much more light
        R / Rsun = M^0.8      and a bit more size
        T = Tsun (L / R^2)^0.25

    The last one is Stefan-Boltzmann rearranged: a star's surface radiates
    sigma*T^4 per unit area, so its total output is that times its area, and
    knowing output and area gives you temperature. Temperature is colour.
    """
    lum = m ** 3.5
    rad = m ** 0.8
    temp = SUN_TEMP_K * (lum / rad ** 2) ** 0.25
    return lum, rad, temp


def habitable_zone(lum):
    """
    Where liquid water can sit. What decides it is the flux arriving, which
    falls off as 1/r^2, so the zone scales as sqrt(L). The two bounds are the
    runaway-greenhouse edge and the outer limit where CO2 clouds take over.
    """
    return math.sqrt(lum / 1.11), math.sqrt(lum / 0.53)


def snow_line(lum):
    """Beyond this, water is ice — so a core can grow big enough to hold on to
    hydrogen and become a giant. Inside it, you get rock."""
    return 2.7 * math.sqrt(lum)


def planck(lam, T):
    x = H_PLANCK * C_LIGHT / (lam * K_BOLTZ * T)
    return (2.0 * H_PLANCK * C_LIGHT ** 2 / lam ** 5) / (np.exp(x) - 1.0)


def blackbody_rgb(T):
    c = planck(LAM_RGB, T)
    return c / c.max()


def bv_to_temp(bv):
    """Ballesteros' relation: temperature straight out of the colour index the
    catalogue already lists. B-V of 0.65 gives 5778 K, which is the Sun."""
    return 4600.0 * (1.0 / (0.92 * bv + 1.70) + 1.0 / (0.92 * bv + 0.62))


def build_system(m_star, seed):
    """Lay planets down geometrically, and let the ice line decide what they
    are. The spacing pattern is empirical, not a law — say so out loud."""
    rng = np.random.default_rng(seed)
    lum, _, temp = derive_star(m_star)
    ice = snow_line(lum)
    names, mass, radkm, colour = ["Star"], [m_star], [696000.0 * m_star ** 0.8], [(1, 1, 1)]
    semi = [0.0]
    a = 0.28 * math.sqrt(lum) * float(rng.uniform(0.8, 1.25))
    for k in range(6):
        if a < ice:
            r_km = float(rng.uniform(2400.0, 8000.0))
            m = 3.0e-6 * (r_km / 6371.0) ** 3
            col = tuple(np.clip(rng.uniform(0.3, 0.85, 3) * [1.0, 0.85, 0.7], 0.1, 1))
        else:
            r_km = float(rng.uniform(24000.0, 74000.0))
            m = 9.5e-4 * (r_km / 69911.0) ** 3
            col = tuple(np.clip(rng.uniform(0.45, 0.9, 3) * [0.95, 0.9, 0.8], 0.1, 1))
        names.append("planet %d" % (k + 1))
        mass.append(m)
        radkm.append(r_km)
        colour.append(col)
        semi.append(a)
        a *= float(rng.uniform(1.5, 2.0))
    return (names, np.array(mass), np.array(radkm), np.array(colour),
            np.array(semi), lum, temp, ice)


NAMES, MASS, RAD_KM, COLOUR, SEMI, LUM, TEMP, ICE = build_system(args.mass, args.seed)
N = len(NAMES)
HZ = habitable_zone(LUM)
STAR_RGB = blackbody_rgb(TEMP)


def initial_state():
    rng = np.random.default_rng(args.seed + 99)
    pos, vel = np.zeros((N, 3)), np.zeros((N, 3))
    for i in range(1, N):
        th = float(rng.uniform(0, 2 * math.pi))
        tilt = float(rng.normal(0.0, 0.03))
        r = SEMI[i]
        pos[i] = [r * math.cos(th), r * math.sin(th), r * tilt]
        v = math.sqrt(G * MASS[0] / r)
        vel[i] = [-v * math.sin(th), v * math.cos(th), 0.0]
    pos -= (MASS[:, None] * pos).sum(0) / MASS.sum()
    vel -= (MASS[:, None] * vel).sum(0) / MASS.sum()
    return pos, vel


def accelerations(pos):
    d = pos[None, :, :] - pos[:, None, :]
    r2 = (d * d).sum(-1)
    np.fill_diagonal(r2, np.inf)
    return G * ((MASS[None, :, None] * d) * (r2 ** -1.5)[:, :, None]).sum(1)


def step(pos, vel, dt):
    """Leapfrog: half a kick, a drift, half a kick. Symmetric in time, which is
    why the energy error stays bounded instead of growing."""
    vel += 0.5 * dt * accelerations(pos)
    pos += dt * vel
    vel += 0.5 * dt * accelerations(pos)


# --------------------------------------------------------------- the sky ----
def load_catalogue():
    path = os.path.join(HERE, "bsc5_stars.csv")
    if not os.path.exists(path):
        return None
    r = np.loadtxt(path, delimiter=",", comments="#")
    ra, dec, vmag, bv = np.radians(r[:, 0]), np.radians(r[:, 1]), r[:, 2], r[:, 3]
    dist = r[:, 4].copy()
    dist[dist <= 0] = 1000.0
    # equatorial to ecliptic: the 23.44 degree tilt between the Earth's spin
    # axis and its orbit — the same tilt that gives us seasons.
    x, y, z = np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)
    ce, se = math.cos(OBLIQUITY), math.sin(OBLIQUITY)
    d = np.stack([x, y * ce + z * se, -y * se + z * ce], 1)
    temp = bv_to_temp(bv)
    rgb = np.stack([planck(l, temp) for l in LAM_RGB], 1)
    rgb /= rgb.max(axis=1, keepdims=True)
    # brightness on the magnitude scale: five magnitudes is a factor of 100
    return dict(dir=d.astype(np.float64), flux=10.0 ** (-0.4 * vmag), rgb=rgb,
                vmag=vmag, n=len(vmag))


CAT = load_catalogue()


def summary():
    lines = ["star: %.2f Msun -> %.3f Lsun, %.0f K, radius %.2f Rsun"
             % (MASS[0], LUM, TEMP, MASS[0] ** 0.8),
             "habitable zone %.2f - %.2f AU   ice line %.2f AU" % (HZ[0], HZ[1], ICE)]
    for i in range(1, N):
        kind = "rocky" if SEMI[i] < ICE else "gas giant"
        note = "  <- liquid water possible" if HZ[0] <= SEMI[i] <= HZ[1] else ""
        lines.append("  %-9s a=%7.3f AU  r=%6.0f km  %-9s  T=%8.3f yr%s"
                     % (NAMES[i], SEMI[i], RAD_KM[i], kind,
                        SEMI[i] ** 1.5 / math.sqrt(MASS[0]), note))
    if CAT:
        lines.append("sky: %d real stars from the Bright Star Catalogue" % CAT["n"])
    return "\n".join(lines)


def run_checks():
    ok = True

    def rep(good, msg):
        nonlocal ok
        ok &= bool(good)
        print("[%s] %s" % ("PASS" if good else "FAIL", msg))

    # The Sun has to come out of its own relations, or they are decoration.
    lum, rad, temp = derive_star(1.0)
    rep(abs(lum - 1) < 1e-9 and abs(temp - SUN_TEMP_K) < 1.0,
        "a 1.00 Msun star derives to L=%.3f Lsun and T=%.0f K — the Sun" % (lum, temp))
    lo, hi = habitable_zone(1.0)
    rep(0.9 < lo < 1.0 < hi < 1.5,
        "its habitable zone is %.2f - %.2f AU, and the Earth is at 1.0" % (lo, hi))

    # A heavier star is hotter, bluer, and pushes its habitable zone outward.
    l2, _, t2 = derive_star(2.0)
    lo2, _ = habitable_zone(l2)
    c1, c2 = blackbody_rgb(temp), blackbody_rgb(t2)
    rep(t2 > temp and lo2 > lo and c2[2] / c2[0] > c1[2] / c1[0],
        "double the mass: %.0f K (was %.0f), zone starts at %.2f AU (was %.2f), and it "
        "goes bluer — one number moved all three" % (t2, temp, lo2, lo))

    # Kepler III, by integrating rather than asserting.
    pos, vel = initial_state()
    i = 1
    expect = SEMI[i] ** 1.5 / math.sqrt(MASS[0] + MASS[i])
    dt, t, prev, period = expect / 8000.0, 0.0, None, None
    a0 = math.atan2(pos[i, 1] - pos[0, 1], pos[i, 0] - pos[0, 0])
    while t < expect * 1.5:
        step(pos, vel, dt)
        t += dt
        turn = math.atan2(pos[i, 1] - pos[0, 1], pos[i, 0] - pos[0, 0]) - a0
        turn = (turn + math.pi) % (2 * math.pi) - math.pi
        if prev is not None and prev < 0.0 <= turn and t > expect * 0.5:
            period = t - dt * (turn / (turn - prev))
            break
        prev = turn
    err = abs(period - expect) / expect if period else 1.0
    rep(err < 1e-3, "%s at %.3f AU orbits in %.4f yr, Kepler III says %.4f (err %.1e)"
        % (NAMES[i], SEMI[i], period or float("nan"), expect, err))

    if CAT:
        rep(abs(CAT["vmag"].min() + 1.46) < 0.02,
            "catalogue: %d stars, brightest magnitude %.2f — Sirius"
            % (CAT["n"], CAT["vmag"].min()))
        lat = np.degrees(np.arcsin(CAT["dir"][:, 2]))
        rep(abs(lat.max() - 90.0) < 30.0 and abs(lat.min() + 90.0) < 30.0,
            "and it covers the whole sky, ecliptic latitude %.0f to %+.0f deg"
            % (lat.min(), lat.max()))
    else:
        print("[skip] bsc5_stars.csv not found")

    assert ok, "self-test FAILED"
    print("checks passed.")


# ------------------------------------------------------------- rendering ----
def main():
    import taichi as ti
    try:
        ti.init(arch=ti.gpu)
    except Exception:
        ti.init(arch=ti.cpu)
    W, H = 1152, 648
    NS = CAT["n"] if CAT else 0

    pix = ti.Vector.field(3, ti.f32, shape=(W, H))
    # Each body becomes a disc on screen with a sphere's normal painted across
    # it — an impostor. You do not need a ray tracer to shade a sphere; you need
    # to know which way the surface faces, and for a sphere that is just the
    # offset from the centre.
    b_scr = ti.Vector.field(3, ti.f32, shape=N)      # x, y (pixels), radius
    b_depth = ti.field(ti.f32, shape=N)              # distance from the camera
    b_col = ti.Vector.field(3, ti.f32, shape=N)
    b_ldir = ti.Vector.field(3, ti.f32, shape=N)     # direction to the star, camera space
    b_lit = ti.field(ti.f32, shape=N)                # incoming flux, 1/r^2
    s_dir = ti.Vector.field(3, ti.f32, shape=max(NS, 1))
    s_flux = ti.field(ti.f32, shape=max(NS, 1))
    s_rgb = ti.Vector.field(3, ti.f32, shape=max(NS, 1))
    cam_f = ti.Vector.field(3, ti.f32, shape=())
    cam_r = ti.Vector.field(3, ti.f32, shape=())
    cam_u = ti.Vector.field(3, ti.f32, shape=())
    half_t = ti.field(ti.f32, shape=())

    @ti.kernel
    def clear():
        for i, j in pix:
            pix[i, j] = ti.Vector([0.0, 0.0, 0.0])

    @ti.kernel
    def draw_sky():
        """Stars are at infinity, so only the direction matters — project it and
        splat. Brighter stars get a wider point-spread, which is why a
        constellation reads as a shape and not as identical dots."""
        for k in range(NS):
            d = s_dir[k]
            z = d.dot(cam_f[None])
            if z > 1e-6:
                b = s_flux[k] * 9.0
                u = d.dot(cam_r[None]) / (z * half_t[None] * (W / H))
                v = d.dot(cam_u[None]) / (z * half_t[None])
                if -1.0 < u < 1.0 and -1.0 < v < 1.0:
                    x, y = (u * .5 + .5) * W - .5, (v * .5 + .5) * H - .5
                    ix, iy = int(ti.floor(x)), int(ti.floor(y))
                    sig = ti.min(0.40 + 0.24 * ti.log(1.0 + b * 6.0), 1.15)
                    for dj in ti.static(range(-3, 4)):
                        for di in ti.static(range(-3, 4)):
                            px, py = ix + di, iy + dj
                            if 0 <= px < W and 0 <= py < H:
                                ex, ey = px - x, py - y
                                w = ti.exp(-(ex * ex + ey * ey) / (2 * sig * sig))
                                pix[px, py] += s_rgb[k] * (b * w)

    @ti.kernel
    def draw_bodies():
        for i, j in pix:
            best = 1e30
            col = ti.Vector([0.0, 0.0, 0.0])
            for k in range(N):
                r = b_scr[k][2]
                dx, dy = i + 0.5 - b_scr[k][0], j + 0.5 - b_scr[k][1]
                # sort on DISTANCE, not on the radius the disc happens to have.
                # Sorting by radius puts whichever body looks smallest in front,
                # which is invisible until two of them overlap.
                if r > 0.0 and dx * dx + dy * dy < r * r and b_depth[k] < best:
                    # the sphere's normal, straight from where we are on the disc
                    nx, ny = dx / r, dy / r
                    nz = -ti.sqrt(ti.max(1.0 - nx * nx - ny * ny, 0.0))
                    n = ti.Vector([nx, ny, nz])
                    if k == 0:
                        col = b_col[k] * 1.7
                    else:
                        # Lambert. The crescent and the terminator are this dot
                        # product and nothing else.
                        lam = ti.max(n.dot(b_ldir[k]), 0.0)
                        col = b_col[k] * (lam * b_lit[k] + 0.02)
                    best = b_depth[k]
            if best < 1e29:
                pix[i, j] = col
            else:
                # the star's glare, in screen space: a tight corona plus a wide
                # faint halo. Two exponentials, because a 1/r^2 falloff never
                # reaches zero and fogs the entire frame grey.
                dx, dy = i + 0.5 - b_scr[0][0], j + 0.5 - b_scr[0][1]
                rp = ti.sqrt(dx * dx + dy * dy) / ti.max(b_scr[0][2], 1e-3)
                if b_scr[0][2] > 0.0:
                    pix[i, j] += b_col[0] * (0.55 * ti.exp(-rp * 0.9)
                                             + 0.05 * ti.exp(-rp * 0.16))

    @ti.kernel
    def tonemap(e: ti.f32):
        for i, j in pix:
            c = pix[i, j]
            pix[i, j] = ti.Vector([(1 - ti.exp(-c[0] * e)) ** (1 / 2.2),
                                   (1 - ti.exp(-c[1] * e)) ** (1 / 2.2),
                                   (1 - ti.exp(-c[2] * e)) ** (1 / 2.2)])

    if CAT:
        s_dir.from_numpy(CAT["dir"].astype(np.float32))
        s_flux.from_numpy(CAT["flux"].astype(np.float32))
        s_rgb.from_numpy(CAT["rgb"].astype(np.float32))
    b_col.from_numpy(np.vstack([STAR_RGB, COLOUR[1:]]).astype(np.float32))

    # Drawn radii are log-compressed: at true scale a planet is a hundredth of a
    # pixel next to its own orbit. The orbits are never touched.
    draw_r = 0.0125 * (np.log10(RAD_KM) - 2.0) ** 1.35
    draw_r[0] = 0.10 * MASS[0] ** 0.4

    pos, vel = initial_state()
    # start framed on the inner system, where the habitable zone is, rather
    # than out level with the outermost giant looking at a dot
    d0 = max(SEMI[2] * 2.6, HZ[1] * 2.0)
    eye = np.array([d0 * 0.62, -d0 * 0.55, d0 * 0.38])
    yaw = math.atan2(-eye[1], -eye[0])
    pitch = math.asin(-eye[2] / np.linalg.norm(eye))
    fov = math.radians(55.0)
    paused, yps, dt, last = False, 0.4, 2e-4, None

    def basis():
        f = np.array([math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw),
                      math.sin(pitch)])
        r = np.cross(f, [0.0, 0.0, 1.0])
        nr = np.linalg.norm(r)
        r = r / nr if nr > 1e-9 else np.array([0.0, 1.0, 0.0])
        return f, r, np.cross(r, f)

    def push_camera(f, r, u):
        cam_f[None] = ti.Vector(f.tolist())
        cam_r[None] = ti.Vector(r.tolist())
        cam_u[None] = ti.Vector(u.tolist())
        half_t[None] = math.tan(fov * 0.5)
        scr = np.zeros((N, 3), np.float32)
        depth = np.full(N, 1e30, np.float32)
        ldir = np.zeros((N, 3), np.float32)
        lit = np.zeros(N, np.float32)
        for k in range(N):
            d = pos[k] - eye
            z = float(d @ f)
            if z <= 1e-6:
                continue
            ht = math.tan(fov * 0.5)
            scr[k] = [((d @ r) / (z * ht * (W / H)) * .5 + .5) * W,
                      ((d @ u) / (z * ht) * .5 + .5) * H,
                      draw_r[k] / (z * ht) * (H * 0.5)]
            depth[k] = z
            to_star = pos[0] - pos[k]
            dist = np.linalg.norm(to_star) or 1.0
            ls = to_star / dist
            ldir[k] = [ls @ r, ls @ u, -(ls @ f)]     # into camera space
            lit[k] = LUM / max(dist * dist, 1e-6)
        b_scr.from_numpy(scr)
        b_depth.from_numpy(depth)
        b_ldir.from_numpy(ldir)
        b_lit.from_numpy(lit)

    if args.bench:
        f, r, u = basis()
        push_camera(f, r, u)
        clear()
        draw_sky()
        draw_bodies()
        tonemap(1.4)
        ti.tools.imwrite(pix.to_numpy(), args.bench)
        print(summary())
        print("wrote %s" % args.bench)
        return

    window = ti.ui.Window("A system from one number — Simathon 02", (W, H))
    canvas = window.get_canvas()
    gui = window.get_gui()
    print(__doc__)
    print(summary())

    while window.running:
        for e in window.get_events(ti.ui.PRESS):
            if e.key == ti.ui.ESCAPE:
                window.running = False
            elif e.key == ti.ui.SPACE:
                paused = not paused
            elif e.key == ",":
                yps = max(0.02, yps / 1.5)
            elif e.key == ".":
                yps = min(30.0, yps * 1.5)

        f, r, u = basis()
        speed = max(np.linalg.norm(pos - eye, axis=1).min() * 0.9, 1e-4)
        if window.is_pressed(ti.ui.SHIFT):
            speed *= 10.0
        mv = 0.016 * speed
        if window.is_pressed("w"):
            eye = eye + f * mv
        if window.is_pressed("s"):
            eye = eye - f * mv
        if window.is_pressed("a"):
            eye = eye - r * mv
        if window.is_pressed("d"):
            eye = eye + r * mv
        if window.is_pressed("r"):
            eye = eye + u * mv
        if window.is_pressed("f"):
            eye = eye - u * mv
        if window.is_pressed(ti.ui.LMB):
            mx, my = window.get_cursor_pos()
            if last is not None:
                yaw -= (mx - last[0]) * 3.0
                pitch = max(-1.5, min(1.5, pitch + (my - last[1]) * 3.0))
            last = (mx, my)
        else:
            last = None

        if not paused:
            for _ in range(max(1, int(yps / 60.0 / dt))):
                step(pos, vel, dt)

        f, r, u = basis()
        push_camera(f, r, u)
        clear()
        if NS:
            draw_sky()
        draw_bodies()
        tonemap(1.4)
        canvas.set_image(pix)
        with gui.sub_window("System", 0.0, 0.0, 0.46, 0.13):
            gui.text("star %.2f Msun, %.0f K, %.2f Lsun" % (MASS[0], TEMP, LUM))
            gui.text("habitable zone %.2f - %.2f AU" % (HZ[0], HZ[1]))
            gui.text("%.3f AU from the star   %.2f yr/s" % (np.linalg.norm(eye - pos[0]), yps))
        window.show()


if __name__ == "__main__":
    if args.check:
        run_checks()
    else:
        main()
