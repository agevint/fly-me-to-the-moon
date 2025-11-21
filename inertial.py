"""
Inertial-frame Earth–Moon–spacecraft model (SI units).

- Earth is fixed at the origin.
- Moon follows a Keplerian *elliptical* orbit around Earth with
  semi-major axis a_M and eccentricity e_M in the xy-plane.
- A massless spacecraft moves in the combined gravitational field
  of Earth and Moon (restricted 3-body, but now in an inertial frame).

Units:
- Length in metres (m)
- Time in seconds (s)
- Velocity in m/s
- Gravitational parameters μ = G M in m^3/s^2
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button

# ---------------------------------------------------------------------------
# Physical parameters (SI units)
# ---------------------------------------------------------------------------

# Gravitational constant
G = 6.67430e-11  # m^3 kg^-1 s^-2

# Earth and Moon masses (kg)
M_EARTH = 5.972e24
M_MOON = 7.34767309e22

# Gravitational parameters μ = G M (m^3/s^2)
MU_E = G * M_EARTH
MU_M = G * M_MOON
MU_TOTAL = MU_E + MU_M

# Radii (m)
R_EARTH = 6371e3          # Earth mean radius
R_MOON = 1737.1e3         # Moon mean radius

# Moon orbit parameters (Kepler ellipse around Earth at origin)
A_M = 384400e3            # semi-major axis (Earth–Moon distance)
E_M = 0.0549              # eccentricity (≈ real Moon's)
N_M = np.sqrt(MU_TOTAL / A_M**3)  # mean motion (rad/s)

# Simple softening length to avoid exact collision singularities (m)
EPS = 1e3  # ~1 km

# ---------------------------------------------------------------------------
# Monte Carlo sampling angle range (in degrees)
#   - These control which sector of Δv directions is sampled.
#   - For example, to sample only the "prograde" band you might choose
#       ANGLE_MIN_DEG = 50.0
#       ANGLE_MAX_DEG = 130.0
# ---------------------------------------------------------------------------
ANGLE_MIN_DEG = 0.0
ANGLE_MAX_DEG = 110.0


# ---------------------------------------------------------------------------
# Kepler solver & Moon orbit in the inertial frame
# ---------------------------------------------------------------------------

def kepler_E(M, e, tol=1e-12, max_iter=50):
    """
    Solve Kepler's equation M = E - e sin E for eccentric anomaly E
    using Newton iteration.

    M : mean anomaly (rad)
    e : eccentricity
    """
    # Wrap M into [-π, π] to help convergence
    M_wrapped = (M + np.pi) % (2.0 * np.pi) - np.pi
    # Start Newton iteration from M_wrapped (scalar)
    E = float(M_wrapped)

    for _ in range(max_iter):
        f = E - e * np.sin(E) - M_wrapped
        fp = 1.0 - e * np.cos(E)
        delta = -f / fp
        E = E + delta
        if np.max(np.abs(delta)) < tol:
            break
    return E


def moon_state_inertial(t, a=A_M, e=E_M, n=N_M):
    """
    Return Moon position and velocity in the inertial frame at time t.

    We use standard Keplerian formulas in terms of eccentric anomaly E:
      x_M = a (cos E - e)
      y_M = a sqrt(1 - e^2) sin E

    with dE/dt = n / (1 - e cos E).
    """
    M = n * t
    E = kepler_E(M, e)

    cosE = np.cos(E)
    sinE = np.sin(E)

    # Position in orbital plane (Earth at origin)
    x_M = a * (cosE - e)
    y_M = a * np.sqrt(1.0 - e**2) * sinE

    # Time derivative of eccentric anomaly
    dEdt = n / (1.0 - e * cosE)

    # Velocity components
    vx_M = -a * sinE * dEdt
    vy_M = a * np.sqrt(1.0 - e**2) * cosE * dEdt

    r_M = np.array([x_M, y_M], dtype=float)
    v_M = np.array([vx_M, vy_M], dtype=float)
    return r_M, v_M


# ---------------------------------------------------------------------------
# Spacecraft equations of motion in inertial frame
# ---------------------------------------------------------------------------

def inertial_rhs(t, state,
                 mu_E=MU_E, mu_M=MU_M,
                 a_M=A_M, e_M=E_M, n_M=N_M):
    """
    Right-hand side for spacecraft motion in inertial frame.

    state = [x, y, vx, vy]
    Earth is fixed at (0, 0).
    Moon position is given by a Kepler ellipse around Earth.

    Returns d(state)/dt.
    """
    x, y, vx, vy = state

    # Earth at origin
    rx_E = x
    ry_E = y
    rE2 = rx_E**2 + ry_E**2
    rE3 = (rE2 + EPS**2)**1.5

    # Moon position at time t
    rM_vec, _ = moon_state_inertial(t, a=a_M, e=e_M, n=n_M)
    x_M, y_M = rM_vec
    rx_M = x - x_M
    ry_M = y - y_M
    rM2 = rx_M**2 + ry_M**2
    rM3 = (rM2 + EPS**2)**1.5

    # Gravitational acceleration from Earth and Moon
    ax = -mu_E * rx_E / rE3 - mu_M * rx_M / rM3
    ay = -mu_E * ry_E / rE3 - mu_M * ry_M / rM3

    return np.array([vx, vy, ax, ay], dtype=float)


# ---------------------------------------------------------------------------
# Simple RK4 integrator for the inertial system
# ---------------------------------------------------------------------------

def rk4_step(fun, t, y, dt, *args, **kwargs):
    k1 = fun(t, y, *args, **kwargs)
    k2 = fun(t + 0.5 * dt, y + 0.5 * dt * k1, *args, **kwargs)
    k3 = fun(t + 0.5 * dt, y + 0.5 * dt * k2, *args, **kwargs)
    k4 = fun(t + dt, y + dt * k3, *args, **kwargs)
    return y + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def integrate_orbit_inertial(fun, y0, t_span, dt, *args, **kwargs):
    """
    Fixed-step RK4 integrator for the inertial-frame model.

    t_span = (t0, tf)
    Returns times, states (N x 4).
    """
    t0, tf = t_span
    n_steps = int(np.ceil((tf - t0) / dt))

    ys = np.zeros((n_steps + 1, len(y0)))
    ts = np.zeros(n_steps + 1)

    y = np.array(y0, dtype=float)
    t = t0

    ys[0] = y
    ts[0] = t

    # Safety cutoffs (very generous, just to avoid wild numerical blow-ups)
    R_MAX = 5.0 * A_M        # ~5 times Earth–Moon distance
    V_MAX = 20e3             # 20 km/s

    for i in range(1, n_steps + 1):
        y = rk4_step(fun, t, y, dt, *args, **kwargs)
        t += dt

        ys[i] = y
        ts[i] = t

        if not np.all(np.isfinite(y)):
            ys = ys[:i + 1]
            ts = ts[:i + 1]
            break

        r = np.hypot(y[0], y[1])
        v = np.hypot(y[2], y[3])
        if r > R_MAX or v > V_MAX:
            ys = ys[:i + 1]
            ts = ts[:i + 1]
            break

    return ts, ys


# ---------------------------------------------------------------------------
# Initial condition helpers (Earth parking orbit)
# ---------------------------------------------------------------------------

def earth_parking_orbit_inertial(r0=None, phi=0.0, mu_E=MU_E):
    """
    Construct a simple circular parking orbit around Earth in the *inertial* frame.

    Earth is at the origin. We approximate a circular orbit of radius r0 with
    speed v_circ ≈ sqrt(mu_E / r0), and phase angle phi.

    Default r0 corresponds to a low Earth orbit (Earth radius + 400 km).
    """
    # Default: low Earth orbit at ~400 km altitude
    if r0 is None:
        r0 = R_EARTH + 400e3
    # Position
    x = r0 * np.cos(phi)
    y = r0 * np.sin(phi)

    # Circular speed around Earth
    v_circ = np.sqrt(mu_E / r0)

    # Tangential direction (prograde orbit)
    vx = -v_circ * np.sin(phi)
    vy =  v_circ * np.cos(phi)

    return np.array([x, y, vx, vy], dtype=float)


# ---------------------------------------------------------------------------
# Δv/angle sampling, trajectory classification, and MC helpers
# ---------------------------------------------------------------------------

def apply_delta_v_inertial(state, dv, angle):
    """
    Apply an impulsive Δv in the inertial frame.

    state : [x, y, vx, vy]
    dv    : magnitude of the velocity change
    angle : direction of Δv (rad), measured from +x axis in the inertial frame
    """
    x, y, vx, vy = state
    dvx = dv * np.cos(angle)
    dvy = dv * np.sin(angle)
    return np.array([x, y, vx + dvx, vy + dvy], dtype=float)


def classify_inertial_trajectory(ts, states,
                                 R_E=R_EARTH, R_M=R_MOON,
                                 R_esc=1.5 * A_M):
    """
    Classify an inertial-frame trajectory into:
      - "earth_impact"
      - "moon_impact"
      - "escape"
      - "earth_bound"
      - "moon_bound"
      - "mixed_bound"
    """
    x = states[:, 0]
    y = states[:, 1]
    rE = np.hypot(x, y)

    # Earth impact?
    if np.any(rE < R_E):
        return "earth_impact"

    # Moon impact?
    rM_list = []
    for t, xs, ys in zip(ts, x, y):
        rM, _ = moon_state_inertial(t)
        rM_list.append(np.hypot(xs - rM[0], ys - rM[1]))
    rM_arr = np.array(rM_list)
    if np.any(rM_arr < R_M):
        return "moon_impact"

    # Escape?
    if np.any(rE > R_esc):
        return "escape"

    # Bound within Earth–Moon system → refine which body it is bound to
    return refine_bound_label(ts, states)


def refine_bound_label(ts, states, frac=0.3):
    """
    Refine 'bound' trajectories into earth_bound / moon_bound / mixed_bound
    by looking at the last fraction of the trajectory and asking
    which primary (Earth or Moon) the spacecraft stays closer to.

    frac : fraction of the tail segment to use (0 < frac <= 1)
    """
    x = states[:, 0]
    y = states[:, 1]
    rE = np.hypot(x, y)

    # Distance to Moon at each time
    rM_list = []
    for t, xs, ys in zip(ts, x, y):
        rM, _ = moon_state_inertial(t)
        rM_list.append(np.hypot(xs - rM[0], ys - rM[1]))
    rM = np.array(rM_list)

    N = len(ts)
    if N == 0:
        return "mixed_bound"

    # Use only the tail segment of the trajectory
    i0 = int((1.0 - frac) * N)
    if i0 < 0:
        i0 = 0

    rE_tail = rE[i0:]
    rM_tail = rM[i0:]

    # Fraction of tail where spacecraft is closer to Earth vs Moon
    closer_E = np.mean(rE_tail < rM_tail)
    closer_M = np.mean(rM_tail < rE_tail)

    # Also require that the spacecraft actually comes *near* each body.
    # Being within ~0.3 of the Earth–Moon distance counts as "really near".
    R_cap = 0.3 * A_M
    mean_rE_tail = np.mean(rE_tail)
    mean_rM_tail = np.mean(rM_tail)

    # Moon-bound: 대부분의 tail 구간에서 Moon 쪽이 더 가깝고,
    # 실질적으로 Moon 근처(평균 r_M가 R_cap보다 작은)까지 접근했을 때만 인정.
    if closer_M > 0.8 and mean_rM_tail < R_cap:
        return "moon_bound"

    # Earth-bound: 대부분의 tail 구간에서 Earth 쪽이 더 가깝고,
    # 평균 거리도 capture radius 근처까지 내려갔으면 확실한 earth_bound,
    # 아니면 그냥 earth_bound로 처리.
    if closer_E > 0.8:
        return "earth_bound"

    # 둘 다 애매하면 mixed_bound
    return "mixed_bound"


def sample_ic_inertial(dv_min, dv_max, r0=None, phi=0.0):
    """
    무작위 Δv, angle을 가지는 초기조건을 샘플링한다.

    - 지구 중심 반지름 r0의 원형 주차궤도에서 시작 (기본값: 지구 반지름 + 400 km)
    - Δv ~ U[dv_min, dv_max]  [m/s]
    - angle 은 지구 원점에서 본 선이 지구를 관통하지 않도록,
      지구 반지름에 대한 접선 각도 밖에서만 선택한다.
    """
    if r0 is None:
        r0 = R_EARTH + 400e3
    base = earth_parking_orbit_inertial(r0=r0, phi=phi)
    dv = np.random.uniform(dv_min, dv_max)

    # Earth radius in metres (consistent with classifier)
    R_E_local = R_EARTH
    ratio = np.clip(R_E_local / r0, 0.0, 1.0)

    # Allowed angle range in radians, based on global DEG settings
    angle_min = np.deg2rad(ANGLE_MIN_DEG)
    angle_max = np.deg2rad(ANGLE_MAX_DEG)

    # For a spacecraft at radius r0 and polar angle phi, sample angle such that:
    # 1) If the Δv direction points outward from Earth, always accept.
    #    Outward means the dot product between direction and radial vector is non‑negative.
    # 2) If pointing inward, ensure the ray does not intersect Earth's disk.
    while True:
        angle = np.random.uniform(angle_min, angle_max)
        rel = angle - phi

        # 1) If the Δv direction points outward from Earth, always accept.
        #    Outward means the dot product between direction and radial vector is non‑negative.
        if np.cos(rel) >= 0.0:
            break

        # 2) If pointing inward, ensure the ray does not intersect Earth's disk.
        d = abs(np.sin(rel)) * r0
        if d >= R_E_local:
            break

    state0 = apply_delta_v_inertial(base, dv, angle)
    return state0, dv, angle


def run_single_shot_inertial(dv_min, dv_max, t_span, dt, r0=None, phi=0.0):
    """
    무작위 Δv, angle에 대해 한 번 궤도를 적분하고 outcome을 분류한다.
    """
    state0, dv, angle = sample_ic_inertial(dv_min, dv_max, r0=r0, phi=phi)
    ts, states = integrate_orbit_inertial(inertial_rhs, state0, t_span, dt)
    outcome = classify_inertial_trajectory(ts, states)
    return {
        "dv": dv,
        "angle": angle,
        "outcome": outcome,
    }


def run_mc_inertial(n_samples, dv_min, dv_max, t_span, dt, r0=None, phi=0.0):
    """
    Inertial-frame Monte Carlo: Δv–angle 공간을 무작위로 샘플링하고
    각 궤도의 outcome을 기록한다.
    """
    results = []
    for _ in range(n_samples):
        results.append(
            run_single_shot_inertial(dv_min, dv_max, t_span, dt, r0=r0, phi=phi)
        )
    return results


# ---------------------------------------------------------------------------
# Fixed-shot trajectory plot for a given Δv and angle (inertial frame)
# ---------------------------------------------------------------------------
def run_fixed_shot_inertial(dv, angle_deg, t_span, dt, r0=None, phi=0.0):
    """
    주어진 Δv와 angle(도 단위)에 대해 단일 궤도를 적분하고,
    궤도(x-y)와 지구/달까지의 거리(r_E, r_M)를 플롯한다.

    dv         : Δv (m/s)
    angle_deg  : Δv 방향 [deg], inertial frame에서 +x축 기준
    t_span     : (t0, tf)
    dt         : time step
    r0, phi    : 초기 Earth parking orbit 설정 (기본값: LEO, r0 = R_EARTH + 400 km)
    """
    angle_rad = np.deg2rad(angle_deg)

    if r0 is None:
        r0 = R_EARTH + 400e3

    # 초기 상태 구성
    base = earth_parking_orbit_inertial(r0=r0, phi=phi)
    state0 = apply_delta_v_inertial(base, dv, angle_rad)

    # 궤도 적분
    ts, states = integrate_orbit_inertial(inertial_rhs, state0, t_span, dt)

    # outcome 분류
    outcome = classify_inertial_trajectory(ts, states)
    print(f"[fixed shot] dv = {dv:.3f}, angle = {angle_deg:.1f} deg → outcome: {outcome}")

    # 좌표 궤도
    x_sc = states[:, 0]
    y_sc = states[:, 1]

    # 같은 시간에서 Moon 궤적 계산
    x_M_list = []
    y_M_list = []
    for t in ts:
        rM, _ = moon_state_inertial(t)
        x_M_list.append(rM[0])
        y_M_list.append(rM[1])
    x_M = np.array(x_M_list)
    y_M = np.array(y_M_list)



    # (1) Interactive x-y orbit with time slider and play/pause
    # Create a figure with extra space at the bottom for widgets
    fig, ax = plt.subplots(figsize=(6, 6))
    plt.subplots_adjust(bottom=0.2)

    # Precompute combined bounds for nice axis limits
    x_all = np.concatenate([x_sc, x_M])
    y_all = np.concatenate([y_sc, y_M])
    margin = 0.1
    x_min, x_max = x_all.min() - margin, x_all.max() + margin
    y_min, y_max = y_all.min() - margin, y_all.max() + margin

    # Static Moon orbit
    ax.plot(x_M, y_M, "--", label="Moon orbit", linewidth=1.0)

    # Spacecraft path (will show up to current time)
    sc_path_line, = ax.plot([], [], "-", label="Spacecraft path", linewidth=0.8)

    # Markers for Earth, spacecraft, Moon
    ax.scatter(0.0, 0.0, c="tab:blue", s=80, label="Earth")
    sc_pt, = ax.plot([], [], "o", color="tab:blue", markersize=4, label="Spacecraft")
    moon_pt, = ax.plot([], [], "o", color="tab:orange", markersize=6, label="Moon")

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(f"Animated orbit: dv={dv:.2f}, angle={angle_deg:.1f}° ({outcome})")
    ax.legend(loc="upper right")

    # Slider for time
    ax_slider = fig.add_axes([0.15, 0.08, 0.6, 0.03])
    time_slider = Slider(ax_slider, "t", ts[0], ts[-1], valinit=ts[0])

    # Play/pause button
    ax_button = fig.add_axes([0.78, 0.075, 0.12, 0.04])
    play_button = Button(ax_button, "Play/Pause")

    # State for animation
    playing = {"state": False}

    def update_scene(t_val):
        """Update spacecraft/Moon positions for a given time value."""
        # Find closest index in time array
        idx = int(np.searchsorted(ts, t_val))
        idx = max(0, min(idx, len(ts) - 1))

        # Update spacecraft and Moon markers (set_data needs sequences)
        sc_pt.set_data([x_sc[idx]], [y_sc[idx]])
        moon_pt.set_data([x_M[idx]], [y_M[idx]])

        # Update spacecraft path up to this time
        sc_path_line.set_data(x_sc[: idx + 1], y_sc[: idx + 1])

        fig.canvas.draw_idle()

    def on_slider_change(val):
        # When user drags the slider, stop playing and update scene
        playing["state"] = False
        update_scene(time_slider.val)

    time_slider.on_changed(on_slider_change)

    # Timer for smooth animation
    timer = fig.canvas.new_timer(interval=30)

    def on_timer():
        if not playing["state"]:
            return
        # Advance time a bit
        dt_anim = dt
        new_t = time_slider.val + dt_anim
        if new_t > ts[-1]:
            new_t = ts[0]
        time_slider.set_val(new_t)

    timer.add_callback(on_timer)

    def on_play_clicked(event):
        # Toggle play/pause state
        playing["state"] = not playing["state"]
        if playing["state"]:
            timer.start()
        else:
            timer.stop()

    play_button.on_clicked(on_play_clicked)

    # Initialise scene at t = t0
    update_scene(ts[0])

    plt.show()


def plot_basin_inertial(results):
    """
    Δv–angle 평면에서 outcome을 색으로 표시하는 간단한 basin 플롯.
    """
    dv = np.array([res["dv"] for res in results])
    angle = np.array([res["angle"] for res in results])
    angle_deg = np.rad2deg(angle)

    outcomes = [res["outcome"] for res in results]
    color_map = {
        "earth_impact": "tab:red",
        "moon_impact": "tab:orange",
        "escape": "tab:blue",
        "earth_bound": "tab:green",
        "moon_bound": "tab:purple",
        "mixed_bound": "gray",
    }
    colors = [color_map.get(o, "k") for o in outcomes]

    plt.figure(figsize=(6, 5))
    plt.scatter(dv, angle_deg, c=colors, s=10, alpha=0.8)

    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker="o", linestyle="None",
               color=color_map["earth_impact"], label="earth_impact", markersize=6),
        Line2D([0], [0], marker="o", linestyle="None",
               color=color_map["moon_impact"], label="moon_impact", markersize=6),
        Line2D([0], [0], marker="o", linestyle="None",
               color=color_map["escape"], label="escape", markersize=6),
        Line2D([0], [0], marker="o", linestyle="None",
               color=color_map["earth_bound"], label="earth_bound", markersize=6),
        Line2D([0], [0], marker="o", linestyle="None",
               color=color_map["moon_bound"], label="moon_bound", markersize=6),
        Line2D([0], [0], marker="o", linestyle="None",
               color=color_map["mixed_bound"], label="mixed_bound", markersize=6),
    ]
    plt.legend(handles=legend_elements, title="Outcome", loc="best")

    plt.xlabel(r"$\Delta v$")
    plt.ylabel("Angle (deg)")
    plt.title(r"Inertial-frame $\Delta v$–angle outcome map")
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Interactive Δv–angle basin plot for inertial frame
# ---------------------------------------------------------------------------
def plot_basin_inertial_interactive(results, t_span, dt, r0=0.02, phi=0.0):
    """
    Δv–angle basin을 interactive하게 보여주는 플롯.
    산점도 위의 한 점을 클릭하면, 해당 (Δv, angle)에 대해
    run_fixed_shot_inertial을 호출해 궤도와 r_E/r_M(t)를 그린다.
    """
    dv = np.array([res["dv"] for res in results])
    angle = np.array([res["angle"] for res in results])
    angle_deg = np.rad2deg(angle)
    outcomes = [res["outcome"] for res in results]

    # Precompute data ranges for normalised distance in the click handler
    dv_min_val, dv_max_val = dv.min(), dv.max()
    ang_min_val, ang_max_val = angle_deg.min(), angle_deg.max()

    color_map = {
        "earth_impact": "tab:red",
        "moon_impact": "tab:orange",
        "escape": "tab:blue",
        "earth_bound": "tab:green",
        "moon_bound": "tab:purple",
        "mixed_bound": "gray",
    }
    colors = [color_map.get(o, "k") for o in outcomes]

    fig, ax = plt.subplots(figsize=(6, 5))
    scatter = ax.scatter(dv, angle_deg, c=colors, s=10, alpha=0.8)

    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker="o", linestyle="None",
               color=color_map["earth_impact"], label="earth_impact", markersize=6),
        Line2D([0], [0], marker="o", linestyle="None",
               color=color_map["moon_impact"], label="moon_impact", markersize=6),
        Line2D([0], [0], marker="o", linestyle="None",
               color=color_map["escape"], label="escape", markersize=6),
        Line2D([0], [0], marker="o", linestyle="None",
               color=color_map["earth_bound"], label="earth_bound", markersize=6),
        Line2D([0], [0], marker="o", linestyle="None",
               color=color_map["moon_bound"], label="moon_bound", markersize=6),
        Line2D([0], [0], marker="o", linestyle="None",
               color=color_map["mixed_bound"], label="mixed_bound", markersize=6),
    ]
    ax.legend(handles=legend_elements, title="Outcome", loc="best")

    ax.set_xlabel(r"$\Delta v$")
    ax.set_ylabel("Angle (deg)")
    ax.set_title(r"Inertial-frame $\Delta v$–angle outcome map (clickable)")
    fig.tight_layout()

    def on_click(event):
        # 클릭이 축 안에서 일어나지 않았으면 무시
        if event.inaxes is not ax:
            return
        # 왼쪽 버튼만 사용
        if event.button != 1:
            return
        if event.xdata is None or event.ydata is None:
            return

        x_click = event.xdata
        y_click = event.ydata

        # Normalised distance in (Δv, angle) space
        dv_range = dv_max_val - dv_min_val if dv_max_val > dv_min_val else 1.0
        ang_range = ang_max_val - ang_min_val if ang_max_val > ang_min_val else 1.0

        ndv = (dv - x_click) / dv_range
        nang = (angle_deg - y_click) / ang_range
        dist2 = ndv**2 + nang**2
        idx = int(np.argmin(dist2))
        min_dist2 = dist2[idx]

        # If the click is too far from any sampled point, ignore it
        # (threshold ~ 0.05 in normalised units → radius ≈ 0.05)
        if min_dist2 > 0.05**2:
            return

        res = results[idx]
        dv_sel = res["dv"]
        ang_sel_deg = np.rad2deg(res["angle"])
        outcome_sel = res["outcome"]

        print(f"Selected sample {idx}: Δv = {dv_sel:.3f}, angle = {ang_sel_deg:.1f} deg, outcome = {outcome_sel}")
        run_fixed_shot_inertial(dv_sel, ang_sel_deg, t_span, dt, r0=r0, phi=phi)

    fig.canvas.mpl_connect("button_press_event", on_click)
    plt.show()


# ---------------------------------------------------------------------------
# Simple test run
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Time settings (seconds)
    # Integrate for about 10 days with a moderate time step
    t0 = 0.0
    tf = 30.0 * 24.0 * 3600.0   # 30 days
    dt = 20.0                   # 20 s

    # Spacecraft initial condition: low Earth orbit at phi=0
    y0 = earth_parking_orbit_inertial(r0=None, phi=0.0)

    ts, states = integrate_orbit_inertial(inertial_rhs, y0, (t0, tf), dt)

    x_sc = states[:, 0]
    y_sc = states[:, 1]

    # Precompute Moon trajectory over the same times for plotting
    x_M_list = []
    y_M_list = []
    for t in ts:
        rM, _ = moon_state_inertial(t)
        x_M_list.append(rM[0])
        y_M_list.append(rM[1])
    x_M = np.array(x_M_list)
    y_M = np.array(y_M_list)

    # Plot spacecraft + Earth + Moon trajectory in inertial frame
    plt.figure(figsize=(6, 6))
    plt.plot(x_sc, y_sc, label="Spacecraft", linewidth=0.8)
    plt.plot(x_M, y_M, "--", label="Moon orbit", linewidth=1.0)

    # Earth marker
    plt.scatter(0.0, 0.0, c="tab:blue", s=80, label="Earth")
    # Moon marker (at final time)
    plt.scatter(x_M[-1], y_M[-1], c="tab:orange", s=40, label="Moon (final)")

    plt.xlabel("x [m]")
    plt.ylabel("y [m]")
    plt.axis("equal")
    plt.title("Inertial-frame Earth–Moon–spacecraft test orbit")
    plt.legend()
    plt.tight_layout()
    plt.show()

    # -----------------------------------------------------------------------
    # Monte Carlo sampling in Δv–angle space (inertial frame)
    #   → use lighter settings (shorter duration, larger dt) to speed up.
    # -----------------------------------------------------------------------
    n_samples = 100

    # Δv range in m/s around typical trans-lunar injection values
    dv_min, dv_max = 2700.0, 3300.0

    # MC 전용 시간 설정: 100일만 보고, 2분 간격으로 적분
    tf_mc = 100.0 * 24.0 * 3600.0   # 100 days
    dt_mc = 120.0                  # 120 s

    mc_results = run_mc_inertial(
        n_samples,
        dv_min,
        dv_max,
        (t0, tf_mc),
        dt_mc,
        r0=None,
        phi=0.0,
    )

    plot_basin_inertial_interactive(mc_results, (t0, tf_mc), dt_mc, r0=None, phi=0.0)