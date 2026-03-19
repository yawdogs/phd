"""
Interactive App: The Application of Nonlinear Dynamics to Ship Roll and Capsize
Based on the PhD thesis by Ben Cotton, UCL 1999

Recreates the key methods and analyses from the thesis as interactive visualisations.
"""

import streamlit as st
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="Ship Roll & Capsize — Nonlinear Dynamics", layout="wide")

# ─────────────────────────────────────────────
# Core physics functions (Chapter 2)
# ─────────────────────────────────────────────

def restoring(x, alpha):
    """Parameterised restoring function c(x) = x(1-x)(1+αx), Eq 2.7"""
    return x * (1 - x) * (1 + alpha * x)


def potential(x, alpha):
    """Potential energy V(x) = ∫c(x)dx"""
    return x**2 / 2 - x**3 / 3 + alpha * (x**3 / 3 - x**4 / 4)


def damping_function(xdot, b1, b2, b3):
    """Nonlinear damping b(x') = b1*x' + b2*|x'|*x' + b3*x'^3"""
    return b1 * xdot + b2 * np.abs(xdot) * xdot + b3 * xdot**3


def equivalent_linear_damping(a_amp, b1, b2, b3):
    """Standard equivalent linear damping ratio ξ(a), Eq 6.6"""
    return 0.5 * (b1 + (4 * a_amp / (3 * np.pi)) * b2 + (3 * a_amp**2 / 8) * b3)


def melnikov_equivalent_damping_quadratic(b1, b2, b3):
    """Melnikov equivalent damping for quadratic restoring (α=0), Eq 6.20"""
    return 0.5 * (b1 + (15 / 64) * b2 + (54 / 77) * b3)


def melnikov_equivalent_damping_cubic(b1, b2, b3):
    """Melnikov equivalent damping for cubic restoring (α=1), Eq 6.23"""
    return 0.5 * (b1 + (2 * np.sqrt(2) / 10) * b2 + (6 / 35) * b3)


def roll_ode(t, y, alpha, beta, F, omega, b2=0.0, b3=0.0):
    """ODE for the nondimensional roll equation, Eq 2.3
    x'' + b(x') + c(x) = F sin(ωt)
    """
    x, xdot = y
    c = restoring(x, alpha)
    b = damping_function(xdot, beta, b2, b3)
    xddot = F * np.sin(omega * t) - b - c
    return [xdot, xddot]


def integrate_roll(alpha, beta, F, omega, x0, xdot0, t_end, b2=0.0, b3=0.0, dt=0.02):
    """Integrate the roll equation and detect capsize (|x| > threshold)."""
    t_span = (0, t_end)
    t_eval = np.arange(0, t_end, dt)

    def capsize_event(t, y, *args):
        return 2.5 - abs(y[0])  # capsize if |x| > 2.5
    capsize_event.terminal = True

    sol = solve_ivp(
        roll_ode, t_span, [x0, xdot0],
        args=(alpha, beta, F, omega, b2, b3),
        t_eval=t_eval, method='RK45', max_step=0.1,
        events=capsize_event,
        dense_output=False
    )
    capsized = len(sol.t_events[0]) > 0 if sol.t_events else False
    return sol.t, sol.y[0], sol.y[1], capsized


# ─────────────────────────────────────────────
# Melnikov's Method (Chapter 5 + Appendix A)
# ─────────────────────────────────────────────

def melnikov_homoclinic_F(omega, beta, alpha=0.0):
    """Melnikov prediction for homoclinic tangency forcing amplitude.
    For α=0 (quadratic restoring), Eq A.38 simplified.
    Returns the critical F at which homoclinic tangency occurs.
    """
    if alpha == 0:
        # Quadratic restoring: known closed-form
        # ED = 6β/5, EF coefficient involves sinh
        mu = omega
        if mu <= 0:
            return np.inf
        ED = 6 * beta / 5
        try:
            EF_coeff = np.pi * mu / np.sinh(np.pi * mu)
        except OverflowError:
            return np.inf
        if EF_coeff < 1e-15:
            return np.inf
        return ED / EF_coeff
    elif alpha == 1:
        # Symmetric cubic restoring: heteroclinic
        mu = omega / np.sqrt(2)
        if mu <= 0:
            return np.inf
        ED = 2 * np.sqrt(2) * beta / 3
        try:
            EF_coeff = np.sqrt(2) * np.pi * mu / np.sinh(np.pi * mu)
        except OverflowError:
            return np.inf
        if EF_coeff < 1e-15:
            return np.inf
        return ED / EF_coeff
    else:
        # General α: use quadratic formula with correction
        a_coeff = (2 * (2 * alpha + 1)) / (3 * alpha)
        b2_coeff = 2 * (1 - alpha) * (2 + alpha) / (9 * alpha**2)
        b_coeff = np.sqrt(max(b2_coeff, 1e-12))
        A = a_coeff / b_coeff
        mu = omega / np.sqrt(1 + alpha)

        if mu <= 0 or A <= 1:
            return np.inf

        # Damping integral (Eq A.37)
        sqrt_a2_b2 = np.sqrt(a_coeff**2 - b_coeff**2)
        ED = beta * np.sqrt(2 * alpha) * (
            (a_coeff**2 + 2 * b_coeff**2) * sqrt_a2_b2
            - 3 * a_coeff * b_coeff**2 * np.arccosh(A)
        )

        # Forcing integral (Eq A.28)
        try:
            numer = mu * np.sin(mu * np.arccosh(A))
            denom = np.sqrt(A**2 - 1) * np.sinh(mu * np.pi)
            EF_coeff = (np.sqrt(1 + alpha) * (a_coeff**2 - b_coeff**2) / b_coeff) * np.pi * numer / denom
        except (OverflowError, ZeroDivisionError):
            return np.inf

        if abs(EF_coeff) < 1e-15:
            return np.inf
        return abs(ED / EF_coeff)


def simple_design_formula(xi, theta_v, mu=1.0):
    """Simple Design Formula (SDF), Eq 2.22: Ak = 2μξθ_v"""
    return 2 * mu * xi * theta_v


def improved_design_formula(B1, B2, B3, theta_v, I_total, m, g, GM):
    """Improved Design Formula (IDF), Eq 6.26"""
    term1 = theta_v * B1 / np.sqrt(I_total * m * g * GM)
    term2 = (30 * theta_v**2 * B2) / (64 * I_total * m * g * GM)
    term3 = (18 * theta_v**3 * (m * g * GM)**0.5 * B3) / (77 * (I_total * m * g * GM))
    return term1 + term2 + term3


# ─────────────────────────────────────────────
# Sidebar navigation
# ─────────────────────────────────────────────

st.sidebar.title("Ship Roll & Capsize")
st.sidebar.markdown("*Nonlinear Dynamics — B. Cotton, UCL 1999*")

page = st.sidebar.radio("Select Analysis", [
    "1. Restoring & Potential Wells",
    "2. Roll Time Simulation",
    "3. Phase Portraits",
    "4. Steady State & Bifurcations",
    "5. Transient Capsize Diagram",
    "6. Basin of Attraction",
    "7. Melnikov Analysis",
    "8. Symmetry Breaking",
    "9. Damping Equivalence",
    "10. Design Formulae",
])


# ═════════════════════════════════════════════
# PAGE 1: Restoring Functions & Potential Wells
# ═════════════════════════════════════════════
if page == "1. Restoring & Potential Wells":
    st.header("Restoring Functions & Potential Wells")
    st.markdown(r"""
    The parameterised restoring function (Eq 2.7):
    $$c(x) = x(1-x)(1+\alpha x)$$

    For $\alpha=0$: quadratic (asymmetric) escape equation.
    For $\alpha=1$: cubic (symmetric) escape equation.

    The potential energy $V(x) = \int c(x)\,dx$ defines the well from which the oscillator must escape (capsize).
    """)

    alpha_vals = st.multiselect(
        "Select α values to compare",
        [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        default=[0.0, 0.5, 1.0]
    )

    x = np.linspace(-1.5, 1.5, 500)

    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=("Restoring Function c(x)", "Potential Well V(x)"))

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
              '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf', '#000000']

    for i, a in enumerate(alpha_vals):
        c = restoring(x, a)
        v = potential(x, a)
        color = colors[i % len(colors)]
        fig.add_trace(go.Scatter(x=x, y=c, name=f'α={a}', line=dict(color=color)),
                      row=1, col=1)
        fig.add_trace(go.Scatter(x=x, y=v, name=f'α={a}', line=dict(color=color),
                                 showlegend=False),
                      row=1, col=2)

    fig.update_xaxes(title_text="x (scaled roll angle)", row=1, col=1)
    fig.update_xaxes(title_text="x (scaled roll angle)", row=1, col=2)
    fig.update_yaxes(title_text="c(x)", row=1, col=1)
    fig.update_yaxes(title_text="V(x)", row=1, col=2)
    fig.update_layout(height=500)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown(r"""
    **Key observations (Chapter 2):**
    - The angle of vanishing stability is always at $x=1$ (by scaling)
    - For $\alpha<1$, the well is asymmetric — there is a second saddle at $x=-1/\alpha$
    - The depth of the potential well decreases with $\alpha$, making capsize easier for the symmetric system
    - The relationship $Ak \propto \theta_V$ (Eq 2.6) means sustainable wave slope is proportional to the angle of vanishing stability
    """)


# ═════════════════════════════════════════════
# PAGE 2: Roll Time Simulation
# ═════════════════════════════════════════════
elif page == "2. Roll Time Simulation":
    st.header("Roll Time Simulation")
    st.markdown(r"""
    Numerical integration of the nondimensional roll equation (Eq 2.3):
    $$\ddot{x} + b(\dot{x}) + c(x) = F\sin(\omega t)$$
    """)

    col1, col2 = st.columns(2)
    with col1:
        alpha = st.slider("α (restoring bias)", 0.0, 1.0, 0.0, 0.05)
        beta = st.slider("β (linear damping)", 0.0, 0.5, 0.1, 0.01)
        F = st.slider("F (forcing amplitude)", 0.0, 0.5, 0.08, 0.005)
    with col2:
        omega = st.slider("ω (forcing frequency)", 0.3, 2.0, 0.85, 0.01)
        x0 = st.slider("x₀ (initial displacement)", -0.5, 0.5, 0.0, 0.01)
        xdot0 = st.slider("ẋ₀ (initial velocity)", -0.5, 0.5, 0.0, 0.01)

    t_end = st.slider("Simulation time", 50, 500, 200, 10)

    t, x, xdot, capsized = integrate_roll(alpha, beta, F, omega, x0, xdot0, t_end)

    if capsized:
        st.warning("**CAPSIZE DETECTED** — the trajectory escaped the potential well!")

    fig = make_subplots(rows=2, cols=1,
                        subplot_titles=("Roll Angle x(t)", "Roll Velocity ẋ(t)"),
                        shared_xaxes=True)
    fig.add_trace(go.Scatter(x=t, y=x, name='x(t)', line=dict(color='#1f77b4')),
                  row=1, col=1)
    fig.add_trace(go.Scatter(x=t, y=xdot, name='ẋ(t)', line=dict(color='#ff7f0e')),
                  row=2, col=1)
    # Mark vanishing stability
    fig.add_hline(y=1.0, line_dash="dash", line_color="red",
                  annotation_text="x=1 (vanishing stability)", row=1, col=1)
    fig.update_xaxes(title_text="t (nondimensional time)", row=2, col=1)
    fig.update_yaxes(title_text="x", row=1, col=1)
    fig.update_yaxes(title_text="ẋ", row=2, col=1)
    fig.update_layout(height=500)
    st.plotly_chart(fig, use_container_width=True)


# ═════════════════════════════════════════════
# PAGE 3: Phase Portraits
# ═════════════════════════════════════════════
elif page == "3. Phase Portraits":
    st.header("Phase Portraits")
    st.markdown(r"""
    Phase space trajectories $(x, \dot{x})$ for the roll equation.
    The separatrix (homoclinic/heteroclinic orbit) of the unforced undamped system defines
    the boundary between safe oscillation and capsize.
    """)

    col1, col2 = st.columns(2)
    with col1:
        alpha = st.slider("α (restoring bias)", 0.0, 1.0, 0.0, 0.05, key="pp_alpha")
        beta = st.slider("β (linear damping)", 0.0, 0.3, 0.0, 0.01, key="pp_beta")
    with col2:
        F = st.slider("F (forcing amplitude)", 0.0, 0.3, 0.0, 0.005, key="pp_F")
        omega = st.slider("ω (forcing frequency)", 0.3, 2.0, 0.85, 0.01, key="pp_omega")

    n_trajectories = st.slider("Number of trajectories", 1, 20, 8)

    fig = go.Figure()

    # Plot the separatrix for the unforced undamped system
    x_sep = np.linspace(-1.5 if alpha < 1 else -1.0, 1.0, 1000)
    V_saddle = potential(1.0, alpha)
    V_sep = potential(x_sep, alpha)
    energy = V_saddle - V_sep
    mask = energy > 0
    x_sep_valid = x_sep[mask]
    xdot_sep = np.sqrt(2 * energy[mask])

    fig.add_trace(go.Scatter(
        x=np.concatenate([x_sep_valid, x_sep_valid[::-1]]),
        y=np.concatenate([xdot_sep, -xdot_sep[::-1]]),
        mode='lines', name='Separatrix',
        line=dict(color='red', width=2, dash='dash')
    ))

    # Integrate trajectories from different initial conditions
    colors_traj = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
                   '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
    np.random.seed(42)
    for i in range(n_trajectories):
        x0 = np.random.uniform(-0.3, 0.8)
        xd0 = np.random.uniform(-0.3, 0.3)
        t, x_t, xd_t, cap = integrate_roll(alpha, beta, F, omega, x0, xd0, 200)
        fig.add_trace(go.Scatter(
            x=x_t, y=xd_t, mode='lines',
            name=f'IC ({x0:.2f},{xd0:.2f})',
            line=dict(color=colors_traj[i % len(colors_traj)], width=1),
            opacity=0.7
        ))

    fig.update_layout(
        xaxis_title="x (roll angle)", yaxis_title="ẋ (roll velocity)",
        height=600, xaxis=dict(range=[-1.5, 1.5]), yaxis=dict(range=[-1, 1]),
        title=f"Phase Portrait — α={alpha}, β={beta}, F={F}, ω={omega}"
    )
    st.plotly_chart(fig, use_container_width=True)


# ═════════════════════════════════════════════
# PAGE 4: Steady State & Bifurcations
# ═════════════════════════════════════════════
elif page == "4. Steady State & Bifurcations":
    st.header("Steady State Solutions & Bifurcations")
    st.markdown(r"""
    As forcing amplitude $F$ is slowly increased, the steady state solutions undergo
    bifurcations (fold, flip, symmetry-breaking) that can lead to escape/capsize (Chapter 3).

    Here we track the steady state amplitude as $F$ is ramped up, by integrating to
    steady state at each forcing level.
    """)

    col1, col2 = st.columns(2)
    with col1:
        alpha = st.slider("α (restoring bias)", 0.0, 1.0, 0.0, 0.05, key="ss_alpha")
        beta = st.slider("β (linear damping)", 0.01, 0.3, 0.1, 0.01, key="ss_beta")
    with col2:
        omega = st.slider("ω (forcing frequency)", 0.5, 1.5, 0.85, 0.01, key="ss_omega")
        F_max = st.slider("Maximum F", 0.05, 0.5, 0.25, 0.01, key="ss_Fmax")

    n_steps = 60
    F_vals = np.linspace(0.001, F_max, n_steps)
    x_amps = []
    x_means = []
    capsize_F = None

    x_state = 0.0
    xdot_state = 0.0

    with st.spinner("Computing steady states..."):
        for F_val in F_vals:
            t, x_t, xd_t, cap = integrate_roll(
                alpha, beta, F_val, omega, x_state, xdot_state, 300, dt=0.05
            )
            if cap:
                capsize_F = F_val
                x_amps.append(np.nan)
                x_means.append(np.nan)
                break

            # Use last portion as steady state
            n_ss = len(t) // 3
            x_ss = x_t[-n_ss:]
            x_amps.append((np.max(x_ss) - np.min(x_ss)) / 2)
            x_means.append(np.mean(x_ss))

            # Use final state as IC for next step
            x_state = x_t[-1]
            xdot_state = xd_t[-1]

    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=("Steady State Amplitude vs F",
                                        "Steady State Mean vs F"))

    F_plot = F_vals[:len(x_amps)]
    fig.add_trace(go.Scatter(x=F_plot, y=x_amps, mode='lines+markers',
                             name='Amplitude', marker=dict(size=4)),
                  row=1, col=1)
    fig.add_trace(go.Scatter(x=F_plot, y=x_means, mode='lines+markers',
                             name='Mean', marker=dict(size=4)),
                  row=1, col=2)

    if capsize_F is not None:
        fig.add_vline(x=capsize_F, line_dash="dash", line_color="red",
                      annotation_text=f"Capsize at F={capsize_F:.3f}",
                      row=1, col=1)
        fig.add_vline(x=capsize_F, line_dash="dash", line_color="red",
                      row=1, col=2)

    fig.update_xaxes(title_text="F", row=1, col=1)
    fig.update_xaxes(title_text="F", row=1, col=2)
    fig.update_yaxes(title_text="Amplitude", row=1, col=1)
    fig.update_yaxes(title_text="Mean x", row=1, col=2)
    fig.update_layout(height=450)
    st.plotly_chart(fig, use_container_width=True)

    if capsize_F is not None:
        st.error(f"Steady state capsize occurs at F ≈ {capsize_F:.3f}")
    else:
        st.success("No capsize detected in this range.")


# ═════════════════════════════════════════════
# PAGE 5: Transient Capsize Diagram
# ═════════════════════════════════════════════
elif page == "5. Transient Capsize Diagram":
    st.header("Transient Capsize Diagram")
    st.markdown(r"""
    The transient capsize diagram maps the (ω, F) parameter space, showing where
    capsize occurs from rest initial conditions (Chapter 3, §3.3.2).

    Each point is coloured by whether capsize occurs within the simulation time.
    The Melnikov prediction for the homoclinic tangency is overlaid.
    """)

    col1, col2 = st.columns(2)
    with col1:
        alpha = st.slider("α (restoring bias)", 0.0, 1.0, 0.0, 0.05, key="tc_alpha")
        beta = st.slider("β (linear damping)", 0.01, 0.3, 0.1, 0.01, key="tc_beta")
    with col2:
        resolution = st.select_slider("Grid resolution", [15, 20, 25, 30, 40], value=20)
        t_end = st.slider("Integration time", 100, 500, 200, 50, key="tc_tend")

    omega_range = np.linspace(0.5, 1.5, resolution)
    F_range = np.linspace(0.01, 0.4, resolution)

    capsize_map = np.zeros((len(F_range), len(omega_range)))

    progress = st.progress(0)
    total = len(omega_range) * len(F_range)
    count = 0

    with st.spinner("Computing transient capsize diagram..."):
        for i, om in enumerate(omega_range):
            for j, Fv in enumerate(F_range):
                _, _, _, cap = integrate_roll(alpha, beta, Fv, om, 0, 0, t_end, dt=0.1)
                capsize_map[j, i] = 1 if cap else 0
                count += 1
            progress.progress(count / total)

    progress.empty()

    fig = go.Figure()

    fig.add_trace(go.Heatmap(
        x=omega_range, y=F_range, z=capsize_map,
        colorscale=[[0, '#2ca02c'], [1, '#d62728']],
        showscale=False,
        hovertemplate='ω=%{x:.2f}<br>F=%{y:.3f}<br>Capsize=%{z}<extra></extra>'
    ))

    # Overlay Melnikov prediction
    om_mel = np.linspace(0.5, 1.5, 100)
    F_mel = np.array([melnikov_homoclinic_F(w, beta, alpha) for w in om_mel])
    F_mel = np.clip(F_mel, 0, 0.5)
    fig.add_trace(go.Scatter(
        x=om_mel, y=F_mel, mode='lines', name='Melnikov prediction',
        line=dict(color='yellow', width=3, dash='dash')
    ))

    fig.update_layout(
        xaxis_title="ω (forcing frequency)",
        yaxis_title="F (forcing amplitude)",
        title=f"Transient Capsize Diagram — α={alpha}, β={beta}",
        height=550,
        legend=dict(x=0.01, y=0.99, bgcolor='rgba(255,255,255,0.7)')
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("""
    **Green** = safe (no capsize), **Red** = capsize.
    **Yellow dashed** = Melnikov prediction for homoclinic tangency (lower bound for transient capsize).
    """)


# ═════════════════════════════════════════════
# PAGE 6: Basin of Attraction
# ═════════════════════════════════════════════
elif page == "6. Basin of Attraction":
    st.header("Basin of Attraction (Safe Basin)")
    st.markdown(r"""
    The safe basin is the set of initial conditions $(x_0, \dot{x}_0)$ from which the
    system does **not** capsize (Chapter 3, §3.3.1). Basin erosion — the fractal
    destruction of this safe region — is a key predictor of transient capsize.
    """)

    col1, col2 = st.columns(2)
    with col1:
        alpha = st.slider("α (restoring bias)", 0.0, 1.0, 0.0, 0.05, key="ba_alpha")
        beta = st.slider("β (linear damping)", 0.01, 0.3, 0.1, 0.01, key="ba_beta")
    with col2:
        F = st.slider("F (forcing amplitude)", 0.0, 0.3, 0.05, 0.005, key="ba_F")
        omega = st.slider("ω (forcing frequency)", 0.5, 1.5, 0.85, 0.01, key="ba_omega")

    resolution = st.select_slider("Grid resolution", [15, 20, 25, 30, 40], value=20, key="ba_res")
    t_end_basin = 200

    x0_range = np.linspace(-0.5, 1.2, resolution)
    xd0_range = np.linspace(-0.8, 0.8, resolution)

    basin = np.zeros((len(xd0_range), len(x0_range)))

    progress = st.progress(0)
    total = len(x0_range) * len(xd0_range)
    count = 0

    with st.spinner("Computing basin of attraction..."):
        for i, x0 in enumerate(x0_range):
            for j, xd0 in enumerate(xd0_range):
                _, _, _, cap = integrate_roll(alpha, beta, F, omega, x0, xd0, t_end_basin, dt=0.1)
                basin[j, i] = 0 if cap else 1
                count += 1
            progress.progress(count / total)

    progress.empty()

    safe_fraction = np.sum(basin) / basin.size

    fig = go.Figure()
    fig.add_trace(go.Heatmap(
        x=x0_range, y=xd0_range, z=basin,
        colorscale=[[0, '#d62728'], [1, '#2ca02c']],
        showscale=False,
        hovertemplate='x₀=%{x:.2f}<br>ẋ₀=%{y:.2f}<br>Safe=%{z}<extra></extra>'
    ))

    fig.update_layout(
        xaxis_title="x₀ (initial displacement)",
        yaxis_title="ẋ₀ (initial velocity)",
        title=f"Basin of Attraction — α={alpha}, β={beta}, F={F}, ω={omega} | Safe fraction: {safe_fraction:.1%}",
        height=550
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("""
    **Green** = safe basin (no capsize), **Red** = capsize region.
    The "Dover Cliff" phenomenon (Foale & Thompson 1991) describes the sudden
    erosion of the safe basin as forcing increases past the Melnikov threshold.
    """)


# ═════════════════════════════════════════════
# PAGE 7: Melnikov Analysis
# ═════════════════════════════════════════════
elif page == "7. Melnikov Analysis":
    st.header("Melnikov Analysis")
    st.markdown(r"""
    Melnikov's Method provides an approximate analytic prediction for the forcing
    amplitude at which saddle connections (homoclinic/heteroclinic tangencies) occur
    (Chapter 5).

    These tangencies mark the onset of fractal basin boundaries and transient capsize.
    The method works as an **energy balance** over the separatrix orbit (Appendix A):
    $$M(t_0) = E_F - E_D = 0$$
    """)

    col1, col2 = st.columns(2)
    with col1:
        alpha = st.slider("α (restoring bias)", 0.0, 1.0, 0.0, 0.05, key="mel_alpha")
    with col2:
        pass

    beta_vals = st.multiselect(
        "Select β (damping) values",
        [0.01, 0.02, 0.05, 0.1, 0.15, 0.2],
        default=[0.01, 0.05, 0.1]
    )

    omega_mel = np.linspace(0.3, 2.0, 200)

    fig = go.Figure()
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']

    for i, b in enumerate(beta_vals):
        F_mel = np.array([melnikov_homoclinic_F(w, b, alpha) for w in omega_mel])
        F_mel = np.clip(F_mel, 0, 1.0)
        fig.add_trace(go.Scatter(
            x=omega_mel, y=F_mel, mode='lines',
            name=f'β={b}',
            line=dict(color=colors[i % len(colors)], width=2)
        ))

    fig.update_layout(
        xaxis_title="ω (forcing frequency)",
        yaxis_title="F (critical forcing amplitude)",
        title=f"Melnikov Curves — α={alpha}",
        height=500,
        yaxis=dict(range=[0, 0.5])
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown(r"""
    **Interpretation:** Below each curve, the safe basin is intact. Above it, homoclinic
    tangencies produce fractal basin boundaries and the onset of transient capsize.

    The curves show that:
    - Higher damping raises the critical forcing (more resistant to capsize)
    - The most dangerous frequencies are near resonance (ω ≈ 1)
    - The prediction is a **lower bound** — actual capsize typically requires slightly higher F
    """)


# ═════════════════════════════════════════════
# PAGE 8: Symmetry Breaking
# ═════════════════════════════════════════════
elif page == "8. Symmetry Breaking":
    st.header("Symmetry Breaking Analysis")
    st.markdown(r"""
    Chapter 4 investigates how bias (asymmetry) in the restoring force affects capsize.
    A key finding is that **small asymmetries can dramatically reduce the sustainable
    wave slope** — the "drop in capsizing wave slope due to symmetry breaking bias."

    Using the nondimensional wave slope $J = Ak/(2\xi\theta_V)$, the Simple Design Formula
    predicts capsize for $J \geq 1$.
    """)

    col1, col2 = st.columns(2)
    with col1:
        beta = st.slider("β (linear damping)", 0.01, 0.3, 0.1, 0.01, key="sb_beta")
        omega = st.slider("ω (forcing frequency)", 0.5, 1.5, 0.85, 0.01, key="sb_omega")
    with col2:
        t_end = st.slider("Integration time", 100, 500, 200, 50, key="sb_tend")

    alpha_vals = np.linspace(0, 1, 21)

    # For each alpha, find the critical F for capsize at the given omega
    capsize_F_vals = []

    with st.spinner("Computing capsize boundaries for each α..."):
        for alpha in alpha_vals:
            F_low, F_high = 0.0, 0.5
            # Binary search for capsize boundary
            for _ in range(15):
                F_mid = (F_low + F_high) / 2
                _, _, _, cap = integrate_roll(alpha, beta, F_mid, omega, 0, 0, t_end, dt=0.1)
                if cap:
                    F_high = F_mid
                else:
                    F_low = F_mid
            capsize_F_vals.append(F_high)

    capsize_F_vals = np.array(capsize_F_vals)
    # Normalise by the α=0 value to get relative capsize boundary
    if capsize_F_vals[0] > 0:
        relative = capsize_F_vals / capsize_F_vals[0]
    else:
        relative = capsize_F_vals

    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=("Critical F vs α", "Relative Capsize Boundary"))

    fig.add_trace(go.Scatter(x=alpha_vals, y=capsize_F_vals, mode='lines+markers',
                             name='Critical F', marker=dict(size=5)),
                  row=1, col=1)
    fig.add_trace(go.Scatter(x=alpha_vals, y=relative, mode='lines+markers',
                             name='Relative boundary', marker=dict(size=5)),
                  row=1, col=2)
    fig.add_hline(y=1.0, line_dash="dash", line_color="gray", row=1, col=2)

    fig.update_xaxes(title_text="α", row=1, col=1)
    fig.update_xaxes(title_text="α", row=1, col=2)
    fig.update_yaxes(title_text="Critical F", row=1, col=1)
    fig.update_yaxes(title_text="F/F(α=0)", row=1, col=2)
    fig.update_layout(height=450, title=f"Symmetry Breaking — ω={omega}, β={beta}")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown(r"""
    **Key findings (Chapter 4):**
    - Even small biases ($\alpha > 0$) can significantly change the capsize boundary
    - The sensitivity is frequency-dependent, most pronounced near resonance
    - The symmetry-breaking bifurcation and flip bifurcation interact to produce
      complex behaviour in the capsize boundary
    """)


# ═════════════════════════════════════════════
# PAGE 9: Damping Equivalence
# ═════════════════════════════════════════════
elif page == "9. Damping Equivalence":
    st.header("Damping Equivalence Analysis")
    st.markdown(r"""
    Chapter 6 develops methods for choosing equivalent linear damping for capsize studies.

    **Standard equivalent damping** (energy balance over harmonic orbit, Eq 6.6):
    $$\xi(a) = \frac{1}{2}\left(b_1 + \frac{4a}{3\pi}b_2 + \frac{3a^2}{8}b_3\right)$$

    **Melnikov equivalent damping** (energy balance over separatrix, Eq 6.17):
    - Quadratic restoring ($\alpha=0$): $\xi_M = \frac{1}{2}(b_1 + \frac{15}{64}b_2 + \frac{54}{77}b_3)$  →  optimal $a_M \approx 0.56$
    - Cubic restoring ($\alpha=1$): $\xi_M = \frac{1}{2}(b_1 + \frac{2\sqrt{2}}{10}b_2 + \frac{6}{35}b_3)$  →  optimal $a_M \approx 0.67$
    """)

    col1, col2 = st.columns(2)
    with col1:
        b1 = st.slider("b₁ (linear damping coeff)", 0.0, 0.3, 0.05, 0.005)
        b2 = st.slider("b₂ (quadratic damping coeff)", 0.0, 1.0, 0.3, 0.01)
    with col2:
        b3 = st.slider("b₃ (cubic damping coeff)", 0.0, 1.0, 0.0, 0.01)

    a_range = np.linspace(0.01, 1.2, 200)
    xi_standard = np.array([equivalent_linear_damping(a, b1, b2, b3) for a in a_range])
    xi_mel_quad = melnikov_equivalent_damping_quadratic(b1, b2, b3)
    xi_mel_cubic = melnikov_equivalent_damping_cubic(b1, b2, b3)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=a_range, y=xi_standard, mode='lines',
                             name='ξ(a) standard', line=dict(width=2)))
    fig.add_hline(y=xi_mel_quad, line_dash="dash", line_color="red",
                  annotation_text=f"ξ_M (α=0) = {xi_mel_quad:.4f}")
    fig.add_hline(y=xi_mel_cubic, line_dash="dash", line_color="green",
                  annotation_text=f"ξ_M (α=1) = {xi_mel_cubic:.4f}")

    # Mark optimal amplitudes
    fig.add_vline(x=0.56, line_dash="dot", line_color="red",
                  annotation_text="a_M ≈ 0.56 (α=0)")
    fig.add_vline(x=0.67, line_dash="dot", line_color="green",
                  annotation_text="a_M ≈ 0.67 (α=1)")

    fig.update_layout(
        xaxis_title="a (oscillation amplitude)",
        yaxis_title="ξ (equivalent damping ratio)",
        title="Equivalent Linear Damping: Standard vs Melnikov",
        height=500
    )
    st.plotly_chart(fig, use_container_width=True)

    # Damping function family plot
    st.subheader("Family of Damping Functions (Eq 6.8)")
    st.markdown(r"""
    A family of damping functions with the same equivalent linear damping $\xi$ at amplitude $a$:
    $$b(\dot{x}; \beta) = \beta\dot{x} + \frac{3\pi}{4a}\left(\xi - \frac{\beta}{2}\right)\dot{x}|\dot{x}|$$
    """)

    xi_target = st.slider("Target ξ", 0.01, 0.2, 0.05, 0.005)
    a_target = st.slider("Equivalence amplitude a", 0.1, 1.0, 0.5, 0.05)

    xdot_range = np.linspace(0, 1, 200)
    beta_family = np.linspace(0, 2 * xi_target, 6)

    fig2 = go.Figure()
    for beta_val in beta_family:
        b2_val = (3 * np.pi / (4 * a_target)) * (xi_target - beta_val / 2)
        if b2_val < 0:
            continue
        b_vals = beta_val * xdot_range + b2_val * xdot_range * np.abs(xdot_range)
        fig2.add_trace(go.Scatter(
            x=xdot_range, y=b_vals, mode='lines',
            name=f'β={beta_val:.3f}'
        ))

    fig2.update_layout(
        xaxis_title="ẋ (velocity)",
        yaxis_title="b(ẋ) (damping force)",
        title=f"Damping family: ξ={xi_target} at a={a_target}",
        height=400
    )
    st.plotly_chart(fig2, use_container_width=True)


# ═════════════════════════════════════════════
# PAGE 10: Design Formulae
# ═════════════════════════════════════════════
elif page == "10. Design Formulae":
    st.header("Design Formulae for Capsize Resistance")
    st.markdown(r"""
    **Simple Design Formula (SDF)** — Eq 2.22:
    $$Ak_{crit} = 2\mu\xi\theta_V$$

    **Improved Design Formula (IDF)** — Eq 6.26, using Melnikov equivalent damping:
    $$Ak_{crit} = \frac{\theta_V B_1}{\sqrt{ImgGM}} + \frac{30\theta_V^2 B_2}{64\,ImgGM} + \frac{18\theta_V^3 \sqrt{mgGM}\,B_3}{77\,ImgGM}$$

    The IDF accounts for nonlinear damping and reveals a **worst-case GM** that should be avoided.
    """)

    st.subheader("Simple Design Formula")
    col1, col2 = st.columns(2)
    with col1:
        xi = st.slider("ξ (damping ratio)", 0.01, 0.5, 0.1, 0.01)
        theta_v_deg = st.slider("θ_V (angle of vanishing stability, degrees)", 10, 90, 40, 1)
    with col2:
        mu = st.slider("μ (capsize factor)", 0.5, 2.0, 1.0, 0.1)

    theta_v = np.radians(theta_v_deg)
    Ak_sdf = simple_design_formula(xi, theta_v, mu)

    st.metric("Critical Wave Slope (SDF)", f"Ak = {Ak_sdf:.4f} rad",
              delta=f"{'SAFE' if Ak_sdf > np.pi/7 else 'AT RISK'} (wave breaking limit ≈ {np.pi/7:.3f})")

    st.subheader("Improved Design Formula (IDF)")
    st.markdown("Explore how critical wave slope depends on GM:")

    col1, col2 = st.columns(2)
    with col1:
        B1 = st.number_input("B₁ (linear damping, N·m·s)", value=1000.0, step=100.0)
        B2 = st.number_input("B₂ (quadratic damping)", value=500.0, step=50.0)
        B3 = st.number_input("B₃ (cubic damping)", value=0.0, step=50.0)
    with col2:
        m = st.number_input("m (mass, kg)", value=4000.0, step=100.0)
        I_total = st.number_input("I (moment of inertia, kg·m²)", value=500.0, step=50.0)
        theta_v_idf = st.number_input("θ_V (rad)", value=0.7, step=0.05, format="%.2f")

    g = 9.81
    GM_range = np.linspace(0.01, 2.0, 200)
    Ak_idf = np.array([
        improved_design_formula(B1, B2, B3, theta_v_idf, I_total, m, g, gm)
        for gm in GM_range
    ])

    # Also plot with theta_v proportional to GM
    Ak_idf_coupled = np.array([
        improved_design_formula(B1, B2, B3, theta_v_idf * np.sqrt(gm / GM_range[len(GM_range)//2]),
                                I_total, m, g, gm)
        for gm in GM_range
    ])

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=GM_range, y=Ak_idf, mode='lines',
                             name='θ_V constant', line=dict(width=2)))
    fig.add_trace(go.Scatter(x=GM_range, y=Ak_idf_coupled, mode='lines',
                             name='θ_V ∝ √GM', line=dict(width=2, dash='dash')))
    fig.add_hline(y=np.pi/7, line_dash="dot", line_color="red",
                  annotation_text="Wave breaking limit π/7")

    fig.update_layout(
        xaxis_title="GM (metacentric height, m)",
        yaxis_title="Critical Wave Slope Ak",
        title="IDF: Critical Wave Slope vs GM",
        height=500
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown(r"""
    **Key observations (Chapter 6):**
    - With constant $\theta_V$, reducing GM can appear to increase capsize resistance — but this is misleading
    - When the $\theta_V$-$GM$ coupling is included ($\theta_V \propto \sqrt{GM}$), a **worst-case GM** minimum appears
    - The IDF formula captures the interplay between damping nonlinearity and hull geometry
    """)
