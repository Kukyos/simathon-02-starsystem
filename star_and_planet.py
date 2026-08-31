"""
star_and_planet.py — Simathon 02, the first thing you build.

A star, three planets, and real gravity. This is the whole idea in one screen
of code: every planet is pulled by every other body, nothing is on rails, and
nothing here is drawn by hand except the circles at the end.

The one thing worth pressing: E. That swaps the integrator between the obvious
way of moving things forward in time and the right way. The obvious way spirals
the planets out of the system within a few dozen orbits. Same physics, same
step size, same code — only the order of two lines is different.

Run:      python star_and_planet.py             (needs: pip install taichi)
Verify:   python star_and_planet.py --check
Picture:  python star_and_planet.py --bench out.png

Controls:
  E        swap Euler / leapfrog        SPACE  pause
  , / .    slower / faster              R      reset
  ESC      quit
"""

import math
import sys

import numpy as np

# ---------------------------------------------------------------- the units -
# Astronomical units, solar masses, years. Newton's constant is 6.674e-11 in
# metres and kilograms; converted into these units it comes out as 4*pi^2. That
# is why a planet 1 AU from a 1-solar-mass star takes exactly 1 year to go
# round — Kepler's third law, falling out of Newton's law with nothing added.
G = 4.0 * math.pi ** 2

# name, mass (solar masses), distance from the star (AU), radius drawn, colour
BODIES = [
    ("Star",   1.0,      0.00, 0.030, (1.00, 0.95, 0.85)),
    ("Rocky",  3.0e-6,   0.72, 0.011, (0.90, 0.80, 0.60)),
    ("Ocean",  3.0e-6,   1.00, 0.012, (0.25, 0.45, 0.85)),
    ("Giant",  9.5e-4,   1.90, 0.020, (0.85, 0.70, 0.55)),
]
NAMES = [b[0] for b in BODIES]
MASS = np.array([b[1] for b in BODIES])
DIST = np.array([b[2] for b in BODIES])
DRAW_R = np.array([b[3] for b in BODIES])
COLOUR = np.array([b[4] for b in BODIES])
N = len(BODIES)


def initial_state():
    """
    Put each planet on a circular orbit. The speed that keeps a circle is the
    one where gravity provides exactly the centripetal acceleration:

        G M / r^2  =  v^2 / r        ->        v = sqrt(G M / r)

    Get this number wrong and the orbit is an ellipse, or the planet falls in,
    or it leaves. There is exactly one right answer and it is one line long.
    """
    pos = np.zeros((N, 3))
    vel = np.zeros((N, 3))
    for i in range(1, N):
        pos[i] = [DIST[i], 0.0, 0.0]
        vel[i] = [0.0, math.sqrt(G * MASS[0] / DIST[i]), 0.0]
    # Shift into the centre-of-mass frame, or the whole system drifts off screen
    # as the planets kick the star around.
    pos -= (MASS[:, None] * pos).sum(0) / MASS.sum()
    vel -= (MASS[:, None] * vel).sum(0) / MASS.sum()
    return pos, vel


def accelerations(pos):
    """
    Newton's law of gravitation, for every pair at once.

        a_i = sum over j of  G m_j (r_j - r_i) / |r_j - r_i|^3

    d[i, j] is the vector from body i to body j. Dividing by the CUBE of the
    distance rather than the square is not a typo: one of those powers turns
    the vector d into a direction, the other two are the inverse-square law.
    """
    d = pos[None, :, :] - pos[:, None, :]
    r2 = (d * d).sum(-1)
    np.fill_diagonal(r2, np.inf)              # nothing pulls on itself
    return G * ((MASS[None, :, None] * d) * (r2 ** -1.5)[:, :, None]).sum(1)


def step_euler(pos, vel, dt):
    """
    The obvious way, and the wrong one. Work out the acceleration, move by the
    velocity you have, then update the velocity. Every line is defensible and
    the result quietly gains energy on every single step, because the velocity
    used for the move is always the one from the START of the step.
    """
    a = accelerations(pos)
    pos += dt * vel
    vel += dt * a


def step_leapfrog(pos, vel, dt):
    """
    The right way, and barely longer. Half a velocity update, a full move, then
    the other half using the NEW position. That symmetry is the whole trick:
    the errors alternate in sign instead of accumulating, so the orbit wobbles
    slightly forever instead of spiralling away.
    """
    vel += 0.5 * dt * accelerations(pos)
    pos += dt * vel
    vel += 0.5 * dt * accelerations(pos)


def total_energy(pos, vel):
    """Kinetic plus gravitational potential. On a closed system this is a
    constant, so watching it move is watching the integrator make things up."""
    kin = 0.5 * (MASS * (vel * vel).sum(-1)).sum()
    d = pos[None, :, :] - pos[:, None, :]
    r = np.sqrt((d * d).sum(-1))
    np.fill_diagonal(r, np.inf)
    pot = -G * np.triu(MASS[None, :] * MASS[:, None] / r, 1).sum()
    return kin + pot


def run_checks():
    """Two things worth proving before trusting anything on screen."""
    ok = True

    # 1. A circular orbit at 1 AU around 1 solar mass takes 1 year.
    pos, vel = initial_state()
    dt, t, prev = 1e-4, 0.0, pos[2, 1]
    period = None
    while t < 1.5:
        step_leapfrog(pos, vel, dt)
        t += dt
        if prev < 0.0 <= pos[2, 1] and pos[2, 0] > 0.0 and t > 0.5:
            period = t - dt * (pos[2, 1] / (pos[2, 1] - prev))
            break
        prev = pos[2, 1]
    good = period is not None and abs(period - 1.0) < 0.02
    ok &= good
    print("[%s] the planet at 1 AU takes %.4f years to go round (expected 1.0)"
          % ("PASS" if good else "FAIL", period or float("nan")))

    # 2. Euler leaks energy, leapfrog does not. This is the lesson, as a number.
    drift = {}
    for name, stepper in (("leapfrog", step_leapfrog), ("Euler", step_euler)):
        pos, vel = initial_state()
        e0 = total_energy(pos, vel)
        for _ in range(20000):
            stepper(pos, vel, 5e-4)
        drift[name] = abs(total_energy(pos, vel) - e0) / abs(e0)
    good = drift["leapfrog"] < 1e-5 and drift["Euler"] > 100.0 * drift["leapfrog"]
    ok &= good
    print("[%s] over 10 years at the same step size, energy drifts by %.2e with "
          "leapfrog and %.2e with Euler — %.0f times worse"
          % ("PASS" if good else "FAIL", drift["leapfrog"], drift["Euler"],
             drift["Euler"] / drift["leapfrog"]))

    assert ok, "self-test FAILED"
    print("checks passed.")


def main(bench="", record=0, record_dir="record_frames"):
    import os
    import taichi as ti
    try:
        ti.init(arch=ti.gpu)
    except Exception:
        ti.init(arch=ti.cpu)

    W, H = 900, 900
    SPAN = 2.6                      # AU from the centre to the edge of the window
    # One field for the star, one for the planets — GGUI takes a single radius
    # per call, and two calls is the whole of the drawing code.
    star_xy = ti.Vector.field(2, ti.f32, shape=1)
    planet_xy = ti.Vector.field(2, ti.f32, shape=N - 1)
    planet_col = ti.Vector.field(3, ti.f32, shape=N - 1)
    planet_col.from_numpy(COLOUR[1:].astype(np.float32))

    # show_window=False renders to an offscreen buffer, which is how the
    # drawing code gets tested on a machine with no display.
    window = ti.ui.Window("A star and its planets — Simathon 02", (W, H),
                          show_window=not bench)
    if record:
        os.makedirs(record_dir, exist_ok=True)
    canvas = window.get_canvas()
    gui = window.get_gui()

    pos, vel = initial_state()
    e0 = total_energy(pos, vel)
    use_euler = False
    paused = False
    years_per_sec = 0.5
    dt = 5e-4
    elapsed = 0.0

    if bench:
        # Wind the system forward before drawing anything. Rendering 150 frames
        # to an offscreen buffer that is never presented overruns the swapchain;
        # stepping the physics first costs nothing and gets the same picture.
        for _ in range(3000):
            step_leapfrog(pos, vel, dt)
            elapsed += dt

    print(__doc__)
    frame = 0
    while window.running:
        if record:
            # Leapfrog for the first half of the clip, then a scripted swap to
            # Euler at the midpoint — same code, same step size, and the second
            # half throws the planets out of the system. That contrast is the
            # entire pitch of tier 1, as one clip.
            use_euler = frame >= record // 2
            years_per_sec = 0.5 if not use_euler else 40.0
        # an offscreen window has no event queue to poll
        for e in (window.get_events(ti.ui.PRESS) if not (bench or record) else []):
            if e.key == ti.ui.ESCAPE:
                window.running = False
            elif e.key == ti.ui.SPACE:
                paused = not paused
            elif e.key == "e":
                use_euler = not use_euler
            elif e.key == "r":
                pos, vel = initial_state()
                elapsed = 0.0
            elif e.key == ",":
                years_per_sec = max(0.05, years_per_sec / 1.5)
            elif e.key == ".":
                years_per_sec = min(20.0, years_per_sec * 1.5)

        if not paused:
            for _ in range(max(1, int(years_per_sec / 60.0 / dt))):
                (step_euler if use_euler else step_leapfrog)(pos, vel, dt)
                elapsed += dt

        canvas.set_background_color((0.02, 0.02, 0.035))
        xy = (pos[:, :2] / (2.0 * SPAN) + 0.5).astype(np.float32)
        star_xy.from_numpy(xy[:1])
        planet_xy.from_numpy(xy[1:])
        # GGUI wants plain Python floats here, not numpy scalars.
        canvas.circles(star_xy, radius=float(DRAW_R[0]),
                       color=tuple(float(c) for c in COLOUR[0]))
        canvas.circles(planet_xy, radius=float(DRAW_R[1:].mean()),
                       per_vertex_color=planet_col)

        drift = abs(total_energy(pos, vel) - e0) / abs(e0)
        with gui.sub_window("Integrator", 0.0, 0.0, 0.52, 0.15):
            gui.text("integrator: %s   (press E to swap)"
                     % ("EULER - the obvious way" if use_euler else "leapfrog"))
            gui.text("%.2f years elapsed   %.1f yr/s" % (elapsed, years_per_sec))
            gui.text("energy drifted by %.3e" % drift)
        if bench:
            # Taichi 1.7.4 segfaults on show() for an offscreen window, but
            # save_image works without it — which is what makes the drawing
            # code testable on a machine with no display.
            window.save_image(bench)
            print("wrote %s" % bench)
            return
        if record:
            # save BEFORE presenting: after show() the swapchain has already
            # flipped and save_image would dump the blank back buffer
            window.save_image(os.path.join(record_dir, "f%05d.png" % frame))
            frame += 1
            if frame >= record:
                print("recorded %d frames to %s/" % (frame, record_dir))
                window.running = False
                continue
        window.show()


if __name__ == "__main__":
    if "--check" in sys.argv:
        run_checks()
    elif "--bench" in sys.argv:
        main(bench=sys.argv[sys.argv.index("--bench") + 1])
    elif "--record" in sys.argv:
        main(record=int(sys.argv[sys.argv.index("--record") + 1]))
    else:
        main()
