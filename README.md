# Ship Roll & Capsize — Nonlinear Dynamics

Interactive application recreating the methods from:

> **The Application of Nonlinear Dynamics to Ship Roll and Capsize**
> Ben Cotton, PhD Thesis, University College London, October 1999
> Centre for Nonlinear Dynamics and its Applications
> Supervisor: Professor Michael Thompson

## Overview

This app provides interactive visualisations of the key analytical and numerical methods developed in the thesis. The core model treats ship roll motion as a single degree of freedom nonlinear oscillator and capsize as escape from a potential well:

$$\ddot{x} + b(\dot{x}) + c(x) = F\sin(\omega t)$$

where the parameterised restoring function $c(x) = x(1-x)(1+\alpha x)$ allows smooth variation between the asymmetric ($\alpha=0$) and symmetric ($\alpha=1$) escape equations.

## Analysis Pages

| Page | Thesis Reference | Description |
|------|-----------------|-------------|
| **Restoring & Potential Wells** | Ch 2, Eq 2.7 | Visualise the restoring function and potential energy for different bias parameter $\alpha$ |
| **Roll Time Simulation** | Ch 2–3, Eq 2.3 | Runge-Kutta integration of the roll equation with adjustable forcing, damping, and initial conditions |
| **Phase Portraits** | Ch 3 | Phase space trajectories with the separatrix (homoclinic/heteroclinic orbit) overlaid |
| **Steady State & Bifurcations** | Ch 3, §3.2 | Track steady-state amplitude as forcing is ramped up; detects fold and flip escape |
| **Transient Capsize Diagram** | Ch 3, §3.3 | Heatmap of capsize/safe outcomes in $(\omega, F)$ space with Melnikov prediction overlay |
| **Basin of Attraction** | Ch 3, §3.3.1 | Cell mapping of the safe basin in initial condition space; demonstrates basin erosion and the Dover Cliff |
| **Melnikov Analysis** | Ch 5, App A | Analytic prediction curves for homoclinic/heteroclinic tangencies across frequency and damping |
| **Symmetry Breaking** | Ch 4 | Critical forcing vs bias parameter $\alpha$; shows the dramatic sensitivity of capsize to restoring asymmetry |
| **Damping Equivalence** | Ch 6, Eq 6.6/6.17 | Standard energy-balance vs Melnikov equivalent damping; damping function families |
| **Design Formulae** | Ch 2 & 6, Eq 2.22/6.26 | Simple Design Formula (SDF) and Improved Design Formula (IDF) with GM dependence |

## Key Equations Implemented

- **Restoring function** (Eq 2.7): $c(x) = x(1-x)(1+\alpha x)$
- **Roll equation** (Eq 2.3): $\ddot{x} + \beta\dot{x} + c(x) = F\sin(\omega t)$
- **Nonlinear damping** (Eq 6.2): $b(\dot{x}) = b_1\dot{x} + b_2|\dot{x}|\dot{x} + b_3\dot{x}^3$
- **Equivalent linear damping** (Eq 6.6): $\xi(a) = \frac{1}{2}\left(b_1 + \frac{4a}{3\pi}b_2 + \frac{3a^2}{8}b_3\right)$
- **Melnikov equivalent damping** (Eq 6.20/6.23): capsize-specific linearisation over the separatrix orbit
- **Simple Design Formula** (Eq 2.22): $Ak_{crit} = 2\mu\xi\theta_V$
- **Improved Design Formula** (Eq 6.26): nonlinear damping extension of the SDF
- **Melnikov tangency** (App A, Eq A.38): homoclinic and heteroclinic connection boundaries in $(\omega, F)$ space

## Installation

```bash
pip install streamlit numpy scipy plotly
```

## Usage

```bash
streamlit run app.py
```

The app opens at [http://localhost:8501](http://localhost:8501). Use the sidebar to navigate between analysis pages. All parameters are adjustable via sliders and input controls.

## Requirements

- Python 3.8+
- streamlit
- numpy
- scipy
- plotly

## Thesis Reference

Cotton, B. (1999). *The Application of Nonlinear Dynamics to Ship Roll and Capsize*. PhD Thesis, University College London. Available at: https://discovery.ucl.ac.uk/id/eprint/10120828/

## Acknowledgements

The theoretical framework builds on work by Thompson, Rainey & Soliman (1990, 1992), MacMaster & Thompson (1994), Bikdash, Balachandran & Nayfeh (1994), and Foale & Thompson (1991), among others cited in the thesis.
