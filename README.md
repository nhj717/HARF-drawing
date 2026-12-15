[![DOI](https://zenodo.org/badge/228352833.svg)](https://zenodo.org/badge/latestdoi/228352833)

# Tubular Anti-resonant Hollow-core fibers drawing simulation

### Description

This desktop application simulates and optimizes the thermal drawing of
**tubular anti-resonant hollow-core optical fibers (HARFs)** with **1 to 3
nested capillary rings**, covering both **Stage-1 stack-to-cane drawing**
and **Stage-2 cane-to-fiber drawing**.

- **Parameters**: configure silica thermo-physical laws (density, viscosity,
  surface tension, heat capacity, radiative absorption) and the furnace
  temperature profile $T_a(z) / T_\max$.
- **Jacket**: define preform outer/inner diameters and preview live
  temperature-dependent material laws.
- **Capillaries**: configure $N_\text{cap}$ azimuthal capillaries across
  1–3 nested rings with live geometric contact and nesting ratio badges.
- **Direct computation** *(Stage-2 fiber drawing)*: integrates the 1st-order
  slender HARF model of Jasion *et al.* [[1]](#1) (with Vanvincq's surface
  radiation correction) along the draw zone for chosen pressures, tension,
  feed speed, and furnace temperature.
- **Optimization** *(Stage-2 fiber drawing)*: solves for the furnace
  temperature $T_\max$, core pressure $P_\text{core}$, and capillary
  overpressures $\Delta P_i$ required to hit target fiber dimensions
  ($t_f$, $D_{cf,1}$, $D_\text{core}$).
- **Cane & Stack**: performs bidirectional 1–3 ring cane/stack geometric
  sizing (see [`./doc/cane_scaling_guidelines.md`](./doc/cane_scaling_guidelines.md)).
- **Cane Drawing** *(Stage-1 stack-to-cane drawing)*: solves for $T_\max^*$
  and emergent scaling factors ($S_{\text{ie,st}}$, $S_{\text{ce,st},i}$)
  under ambient straight draw ($P_\text{core} = P_\text{cap} = 0$) at fixed
  tension and feed speed, with an optional **Two-Zone Non-Slender (3D-compensated)**
  model capturing tension load sharing, chained IR thermal shielding,
  Schultz–Davis radial velocity lag, and ovoid capillary deformation.
- **Workstation utilities**: interactive axial plots with a $z$-scrubbed
  cross-section schematic (including elliptical ovoid rendering in 3D cane
  mode), `.json` config save/load, `.csv`/`.txt` result export, crash-proof
  diagnostic banners with actionable advice, and one-click in-app
  **Check for Updates** against GitHub Releases.

---

### Physical Models

#### 1. Stage-2 Fiber Drawing — 1st-Order Slender HARF Model (`Direct computation` & `Optimization`)

In Stage-2 cane-to-fiber drawing, the preform is slender
($\varepsilon = R_0 / L_\text{neck} \ll 1$) and actively pressurized. The
solver implements Jasion *et al.* [[1]](#1) with Vanvincq's surface-radiation
correction to the energy balance (black-body radiation acts on the outer
surface rather than the volume):

$$\frac{R_j^2 - r_j^2}{2}\,\rho c_p w\,\frac{dT}{dz} = R_j N\,(T_a - T) + R_j \sigma\left(\alpha(T_a)T_a^4 - \alpha(T)T^4\right)$$

Together with the axial force balance, incompressible glass mass
conservation ($A(z)\,w(z) = \text{const}$), and circular viscous-Laplace-pressure
annulus evolution for the outer jacket and 1–3 nested capillary rings:

$$\frac{d(R_i^2 w)}{dz} = \frac{R_i^2 r_i^2\,\Delta P_i - \gamma R_i r_i (R_i + r_i)}{\mu(T)\,(R_i^2 - r_i^2)}$$

this 1st-order model accurately predicts pressurized Stage-2 fiber draws.

#### 2. Stage-1 Cane Drawing — Two-Zone Non-Slender Model (`Cane Drawing`)

In Stage-1 stack-to-cane drawing, a large-diameter stack
($\mathrm{OD}_\text{st} \approx 20\text{--}30\,\text{mm}$) is drawn
through a relatively short furnace hot zone ($\varepsilon = R_0 / L_\text{neck} \approx 0.4\text{--}0.7$)
at high draw tension and ambient pressure ($P_\text{core} = P_\text{cap} = 0$,
no over-jacket). When **`3D non-slender & thermal shielding`** is enabled
(default), the solver integrates a coupled $(4 + 2N)$-state reduced-order
model across 1–3 nested rings combining three physical layers:

- **Layer 1A — Total-glass tension load sharing:** Both the outer stacking
  tube and all $N_\text{cap}$ nested capillary rings carry axial extensional
  stress and gravitational weight:

  $$\tau(z) = 3\pi\left[\mu_J(T_J)(R^2 - r^2) + N_\text{cap}\sum_{i=1}^{N}\mu_{c,i}(T_{c,i})(R_{c,i}^2 - r_{c,i}^2)\right]\frac{d\bar{w}}{dz}$$

- **Layer 1B — Chained two-band IR radiative shielding** [[3]](#3)[[5]](#5)[[6]](#6):
  Each silica wall attenuates furnace infrared radiation via a two-band
  (NIR semi-transparent + FIR opaque) transmittance law
  $\tau_\text{IR}(t) = (1 - R_F)^2\left[f_\text{NIR} e^{-\kappa_\text{NIR} t} + (1 - f_\text{NIR}) e^{-\kappa_\text{FIR} t}\right]$,
  chaining cumulative transmittance $\mathcal{T}_{\text{cum},i} = \prod_{k < i}\tau_\text{IR}(t_k)$
  from outer jacket $T_J$ inward through rings $T_{c,1} \to \dots \to T_{c,N}$
  with enclosure view factor $f_\text{enc} = 0.90$. Inner capillaries stay
  cooler and stiffer at the neck ($T_{c,N} \le \dots \le T_{c,1} < T_J$),
  resisting surface-tension collapse.
- **Layer 2A — Non-slender curvature & Schultz–Davis radial velocity split** [[2]](#2)[[4]](#4):
  Outer jacket thinning includes the $O(\varepsilon^2)$ free-surface slope
  factor $(1 + R'^2)^{-1/2}$, while each capillary ring is convected at its
  radial-centroid axial velocity $w_{c,i}(z) = \bar{w}(z)\,[1 + \Delta w_i(z)/\bar{w}(z)]$
  from the flux-centered parabolic radial flow profile (with
  $g_R = \tfrac{1}{2} R\bar{w}_{zz} + 3 R'\bar{w}_z$), smoothly bounded and
  exact at the cold boundaries ($w_{c,i}(0) = w_0$, $w_{c,i}(L) = V_f$).
- **Layer 3 — Transverse ovoid / ellipticity evolution** [[7]](#7):
  Non-slender radial squeezing elongates Ring-1 capillaries azimuthally
  while Laplace surface tension drives circularization:

  $$\frac{de_i}{dz} = \alpha_i(z)\,e_i - \beta_i(z)\,(e_i - 1), \qquad e_i(0) = 1$$

  where $e_i = a_{\text{in},i} / b_{\text{in},i} \ge 1$ is the azimuthal-to-radial
  bore aspect ratio, $a_{\text{in},i} = r_{c,i}\sqrt{e_i}$,
  $b_{\text{in},i} = r_{c,i}/\sqrt{e_i}$, and the effective elliptical wall
  thickness $t_{c,i,\text{ell}}$ conserves glass area via Ramanujan's ellipse
  perimeter:

  $$P\!\left(a_{\text{in},i} + \tfrac{1}{2}t_{c,i,\text{ell}},\; b_{\text{in},i} + \tfrac{1}{2}t_{c,i,\text{ell}}\right)\,t_{c,i,\text{ell}} = \pi\left(R_{c,i}^2 - r_{c,i}^2\right)$$

  Nested inner rings ($i \ge 2$) hang from a single tangent point inside
  ring $i - 1$ and remain much rounder ($1 \le e_2 < e_1$).
- **Exact 1D recovery:** Unchecking **`3D non-slender & thermal shielding`**
  disables all three layers and reproduces the standard 1st-order HARF
  model identically ($e_i = 1$, $\Delta T_{c,i} = 0$, $w_{c,i} = \bar{w}$).

### Getting Started

The Python port is a **desktop application** (PySide6 + NumPy/SciPy) that runs on
macOS, Linux, and Windows. No prior Python experience is required — follow the
steps below in order.

#### Step 0 — Download & Run (Windows & macOS — No Python / `uv` required)

Prebuilt desktop builds are published on the
[**latest Releases**](https://github.com/nhj717/HARF-drawing/releases/latest)
page — download one and run it, nothing else to install (artifact names below
use version `0.1.0` as an example; replace `0.1.0` with the current version
on future releases):

- **Windows** — `HARF-Drawing-Setup-0.1.0-win64.exe`: one-click installer
  (Start Menu shortcut + optional desktop icon, per-user install, no admin
  rights needed).
- **Windows (portable)** — `HARF-Drawing-0.1.0-windows-portable.zip`:
  unzip anywhere and run `HARF-Drawing.exe`; nothing is installed.
- **macOS (Apple silicon)** — `HARF-Drawing-0.1.0-macos-arm64.dmg`: open the
  disk image and drag **HARF-Drawing** into `Applications`.

> **Unsigned open-source builds — SmartScreen / Gatekeeper:**
> **Windows** may show *"Windows protected your PC"*: click **More info** →
> **Run anyway**. **macOS** may report an *"unidentified developer"*:
> right-click the app → **Open** (or run
> `xattr -dr com.apple.quarantine /Applications/HARF-Drawing.app` once).

The developer instructions below (`git` + `uv`) are only needed to modify or
rebuild the application yourself.

#### Step 1 — Download the code

**With Git** (recommended):

```bash
git clone https://github.com/nhj717/HARF-drawing.git
cd HARF-drawing
```

**Without Git**: go to
[https://github.com/nhj717/HARF-drawing](https://github.com/nhj717/HARF-drawing),
click the green **`<> Code`** button, choose **Download ZIP**, then unzip the
archive and open the resulting `HARF-drawing-main` folder. All commands below
must be run from inside that folder.

#### Step 2 — Option A (recommended): install and run with `uv`

[`uv`](https://docs.astral.sh/uv/) is a single small program that automatically
downloads the right Python (3.12+), creates an isolated environment, and
installs every dependency for you — no manual Python setup needed.

**Install `uv`** (only once per machine):

- macOS or Linux — either command works:

  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```

  ```bash
  brew install uv
  ```

- Windows (PowerShell):

  ```powershell
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  ```

Then **close and reopen your terminal** (or start a new PowerShell window) so
the `uv` command is found.

**Install dependencies and launch the app**, from inside the repository folder:

```bash
uv sync                 # downloads Python 3.12+ if needed and installs everything
uv run harf-drawing      # launch the GUI
```

To start from a saved configuration:

```bash
uv run harf-drawing --config path/to/config.json
```

#### Step 3 — Option B: standard Python (`venv` + `pip`)

If you prefer not to install `uv`, you can use a regular Python installation.

1. **Install Python >= 3.12** from
   [python.org/downloads](https://www.python.org/downloads/) if needed.
   On **Windows**, tick the **"Add python.exe to PATH"** checkbox in the
   installer's first screen. Check the version:

   ```bash
   python3 --version      # macOS / Linux
   py --version           # Windows
   ```

   The output must show `3.12` or higher.

2. **Create and activate a virtual environment** (run inside the repository
   folder — the environment is a local `.venv` folder, no admin rights needed):

   ```bash
   python3 -m venv .venv
   ```

   Activate it — the exact command depends on your terminal:

   - macOS / Linux (bash or zsh):

     ```bash
     source .venv/bin/activate
     ```

   - Windows PowerShell:

     ```powershell
     .venv\Scripts\Activate.ps1
     ```

   - Windows Command Prompt (cmd.exe):

     ```cmd
     .venv\Scripts\activate.bat
     ```

   After activation your prompt is prefixed with `(.venv)`.

3. **Install the application and its dependencies**:

   ```bash
   python -m pip install --upgrade pip
   pip install -e .
   ```

4. **Launch the GUI** — either command works:

   ```bash
   harf-drawing
   python -m app.main
   ```

   (Remember to re-run the activation command from step 2 whenever you open a
   new terminal.)

To also run the tests and linter without `uv`, install the dev tools separately:

```bash
pip install pytest ruff
```

### OS Dependencies & Prerequisites

The application itself is pure Python — the only external requirements are a
Python 3.12+ interpreter (handled automatically by `uv`) and the system
libraries listed below.

- **macOS** (macOS 12+ recommended): everything is included — the Qt
  libraries are bundled with the `PySide6` package, so no extra installs are
  needed. [Homebrew](https://brew.sh/) users can also install `uv` with
  `brew install uv`.
- **Linux**: `PySide6` needs the Qt/XCB/OpenGL system libraries. Install them
  once with your distribution's package manager:

  - Debian / Ubuntu:

    ```bash
    sudo apt update && sudo apt install -y libgl1 libegl1 libxkbcommon0 \
      libxcb-cursor0 libxcb-xinerama0 libxcb-icccm4 libxcb-image0 \
      libxcb-keysyms1 libxcb-render-util0 libxcb-shape0 libdbus-1-3
    ```

  - Fedora / RHEL:

    ```bash
    sudo dnf install -y mesa-libGL mesa-libEGL libxkbcommon \
      xcb-util-cursor xcb-util-wm xcb-util-image xcb-util-keysyms \
      xcb-util-renderutil xcb-util-shape dbus-libs
    ```

  - Arch:

    ```bash
    sudo pacman -S --needed libglvnd libxkbcommon xcb-util-cursor \
      xcb-util-wm xcb-util-image xcb-util-keysyms xcb-util-renderutil \
      xcb-util-shape
    ```

  To run the test suite on a machine without a display (e.g. a server or CI),
  use the offscreen Qt platform: `QT_QPA_PLATFORM=offscreen uv run pytest`.

- **Windows** (10/11): during the Python installation, tick
  **"Add python.exe to PATH"**. If PowerShell refuses to run
  `.venv\Scripts\Activate.ps1` ("running scripts is disabled on this system"),
  run once:

  ```powershell
  Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
  ```

  If the GUI fails to start with a message about missing Qt DLLs, install the
  [Microsoft Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe)
  and try again.

### Troubleshooting

- **`uv: command not found` right after installing `uv`** — the terminal was
  opened before the install. Close and reopen the terminal (or PowerShell) and
  try again. Alternatively run `~/.local/bin/uv` (macOS/Linux) directly.
- **Python version too old** (`Python 3.11` or lower, or
  `requires-python >=3.12` error) — the application needs Python 3.12 or
  newer. Install it from [python.org/downloads](https://www.python.org/downloads/),
  or simply use Option A: `uv` downloads a suitable Python automatically.
- **Linux: `Could not load the Qt platform plugin "xcb"`** — the Qt/XCB system
  libraries are missing. Install the packages listed under
  *OS Dependencies & Prerequisites → Linux* for your distribution.
- **Windows: "running scripts is disabled on this system"** when activating the
  virtual environment — run
  `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` in PowerShell, then
  activate again, or use the Command Prompt activation command instead.
- **`harf-drawing: command not found` or `ModuleNotFoundError: app`** — the
  virtual environment is not active in this terminal. Re-run the activation
  command (see Step 3, option B), or launch with `python -m app.main`.

### Running Tests & Linting

With `uv`:

```bash
uv run pytest
uv run ruff check .
```

Without `uv` (inside the activated `.venv`, after `pip install pytest ruff`):

```bash
pytest
ruff check .
```

The suite covers unit, invariant, safety, I/O, and headless offscreen Qt GUI
tests.

### Building & Publishing Releases (Maintainers)

Normal edits to `src/` or `app/` never require touching `packaging/`. To
publish new installers, either push a version tag:

```bash
git tag v0.1.1 && git push origin main v0.1.1
```

or run **Actions → Release → Run workflow** on GitHub. Either path triggers
[`.github/workflows/release.yml`](.github/workflows/release.yml), which builds
and publishes the Windows installer `.exe`, Windows portable `.zip`, and macOS
`.dmg` automatically.

Only two `packaging/` cases exist:

- new runtime non-Python assets (`datas`) or dynamic/lazy imports
  (`hiddenimports`) → update `packaging/harf_drawing.spec`;
- new dependencies in `pyproject.toml` → refresh the lockfile with `uv lock`.

### Original MATLAB version

The application has been designed with MATLAB R2024b with the optimization and parallel toolboxes. It can be launched directly from the source code: the main file is *HARF_drawing.mlapp*. If you do not have this matlab version/toolbox, an installation file for windows 10/11 is provided in the release. 

### Citation
If you use this software in a publication, you can cite it as follow:
O. Vanvincq, "Harf-drawing" (2019), https://doi.org/10.5281/zenodo.3582197 

### User Manual

#### Geometry Conventions

All Stage-2 preform and fiber distances follow the diagram below:

![](./doc/Fibre_HARF.png)

> **Diameter vs. wall thickness convention (all tabs):**
> - `OD_*`, `ID_*`, `D0`/`Df`, `Dc0`/`Dcf`, `Dcore`: **outer / jacket / core diameters**.
> - `d0`/`df`, `dc0`/`dcf`, `d_st,i`, `d_c,i`: **inner bore diameters** (equal-area equivalent bore diameter $d_{c,i} = 2\sqrt{A_{\text{bore},i}/\pi} = 2 r_{c,i}$ when ovoid in 3D cane mode — never radius).
> - `tf`, `t_st,i`, `t_c,i`: **single-wall thickness** $t = (\mathrm{OD} - \mathrm{ID})/2$ (for example, a `4.5 mm` OD × `4.275 mm` ID capillary has `d_st,1 = 4.275 mm` and `t_st,1 = 0.1125 mm`, verified by the live `d_st,1 / Dc_st,1 = 0.950` badge).

#### Toolbar & General Controls

- **Load Config / Save Config**: save and restore all tab parameters (including furnace profile, silica laws, stack geometry, and `Cane Drawing` settings) as `.json`.
- **Reset Defaults**: restore built-in defaults.
- **Check for Updates**: checks the GitHub Releases feed for newer versions and offers guided installer download / source update.

#### Stage-2 Parameters (`Parameters`, `Jacket`, `Capillaries`, `Direct computation`, `Optimization`)

- *Pcore*: core gauge overpressure (`mbar`).
- *Pcap*: capillary-to-core overpressure $\Delta P_i$ (`mbar`).
- *Feed speed* ($w_0$): preform feed speed (`mm/min`).
- *Vf*: final draw speed (`m/min`).
- *L*: total computational length (`m`); must be greater than *Furnace length* ($L_\text{four}$).
- *D0* and *Df*: outer jacket diameter at $z = 0$ (preform) and $z = L$ (fiber).
- *d0* and *df*: inner jacket bore diameter at $z = 0$ and $z = L$.
- *Dc0* and *Dcf*: capillary outer diameter at $z = 0$ and $z = L$.
- *dc0* and *dcf*: capillary inner bore diameter at $z = 0$ and $z = L$.
- *tf*: target fiber capillary wall thickness, $t_f = (D_{cf} - d_{cf})/2$.
- *Dcore*: fiber core diameter.
- *Draw tension*: draw tension at $z = L$ (`g`; converted internally via $1\,\text{g} = 9.80665 \times 10^{-3}\,\text{N}$).
- *Tmax*: peak furnace temperature (`°C`). At $z = 0$, the glass enters at $T_a(0) - \Delta T_0$.
- *Furnace length* ($L_\text{four}$): hot-zone length (`m`, must be $< L$). Ambient temperature for $z > L_\text{four}$ is fixed to $T_\text{ext}$.
- *Furnace temperature profile*: expression in `z` describing the normalized furnace temperature $T_a(z) / T_\max$ on $0 \le z \le L_\text{four}$.
- *Max(Rc/Rcontact)*: if greater than `1.0`, adjacent capillaries touch and deform.

#### Stage-1 Cane Drawing Guide (`Cane Drawing` & `Cane & Stack`)

1. **Configure furnace & silica laws** in `Parameters`, `Jacket`, and `Capillaries` (the `Cane Drawing` tab inherits the furnace profile, $L$, $L_\text{four}$, $\Delta T_0$, $T_\text{ext}$, and silica material expressions from Tabs 1–3).
2. **Enter stack geometry [mm]** (or click **`Pull from Cane & Stack`**):
   - `Capillaries (n_cap)` and `Nested rings` (`1`–`3`).
   - `Stack tube OD_st [mm]` and `Stack tube ID_st [mm]` (stacking tube only; no over-jacket).
   - For each active ring $i$: `Cap i bore d_st,i [mm]` and single-wall `Cap i wall t_st,i [mm]`. Check the live green ratio badges (`ID_st / OD_st`, `Rc01 / Rcontact`, `d_st,i / Dc_st,i`, and nested `Dc_st,i+1 / d_st,i`).
3. **Enter process & target settings**:
   - `Target S_stack`: Stage-1 area draw-down ratio $S_\text{stack} = \sqrt{V_f / w_0}$.
   - `Draw tension [g]`: fixed Stage-1 cane draw tension at $z = L$ (for example, `286 g` $\approx 2.8\,\text{N}$).
   - `Feed speed w0 [mm/min]`: stack feed speed into the furnace.
   - `Tmax min [C]` / `Tmax max [C]`: bracket searched for $T_\max^*$.
   - **`3D non-slender & thermal shielding`**: enabled by default for the Two-Zone Non-Slender model; uncheck to run the 1st-order slender HARF baseline for direct comparison.
4. **Click `Solve Tmax`** and inspect:
   - **Solved readouts**: `Tmax* [C]`, `Vf [m/min]`, `S_stack`, emergent jacket/capillary bore scalings (`S_ie,st`, `S_ce,st,i`), non-slender aspect ratio `eps (R0/L_n)`, neck thermal shielding `dT_cap,1 [K]`, ovoid aspect ratio `e_i (a/b)`, final cane `OD_c`, `ID_c`, radial core `D_core,c`, equal-area bore `d_c,i`, effective wall `t_c,i`, and azimuthal contact badge `max a_out,1 / Rcontact`.
   - **Diagnostic views** (View dropdown on the right):
     - `3D flow diagnostics (dT, dw/w, e)`: 3-panel axial evolution of capillary cooling $\Delta T_{c,i}(z)$, Schultz–Davis velocity split $\Delta w_i / \bar{w}$ (%), and ovoid ratio $e_i(z) = a_i / b_i$.
     - `Temperature (°C)`: overlays `Jacket T`, `Furnace Ta`, and shielded `Cap #i T` curves.
     - `Schematic (cross-section)`: $z$-scrubbed cross-section showing circular or radially flattened ovoid capillaries along the neck down to $z = L$.
     - `Scaling factors`: axial profiles of $S_\text{stack}(z)$, $S_{\text{ie,st}}(z)$, and $S_{\text{ce,st},i}(z)$.
5. **Click `Push scaling to Cane & Stack`** to transfer the computed emergent scaling factors (`S_stack`, `S_ie,st`, `S_ce,st,i`) directly into the `Cane & Stack` sizing tab for iterative preform design.

### References

<a id="1">[1]</a> [G. T. Jasion, J. R. Hayes, N. V. Wheeler, Y. Chen, T. D. Bradley, D. J. Richardson, and F. Poletti, "Fabrication of tubular anti-resonant hollow core fibers: modelling, draw dynamics and process optimization," *Opt. Express*, 27(15):20567–20582, 2019.](https://doi.org/10.1364/OE.27.020567)

<a id="2">[2]</a> [W. W. Schultz and S. H. Davis, "One-dimensional liquid fibers," *J. Rheol.*, 26(4):331–345, 1982.](https://doi.org/10.1122/1.549681)

<a id="3">[3]</a> [M. R. Myers, "A model for unsteady analysis of preform drawing," *AIChE J.*, 35(4):592–602, 1989.](https://doi.org/10.1002/aic.690350409)

<a id="4">[4]</a> [S. C. Xue, R. I. Tanner, G. W. Barton, R. Lwin, M. C. J. Large, and L. Poladian, "Fabrication of microstructured optical fibers—Part I: Problem formulation and numerical modeling of transient draw process," *J. Lightwave Technol.*, 23(7):2245–2254, 2005.](https://doi.org/10.1109/JLT.2005.850056)

<a id="5">[5]</a> [S. C. Xue, G. W. Barton, S. Fleming, and M. C. J. Large, "Analysis of radiative heat transfer in the drawing of microstructured optical fibers," *J. Lightwave Technol.*, 25(5):1169–1176, 2007.](https://doi.org/10.1109/JLT.2007.893031)

<a id="6">[6]</a> [S. C. Xue, G. W. Barton, S. Fleming, and R. Lwin, "Three-dimensional modeling of radiative heat transfer in microstructured optical fiber drawing," *J. Lightwave Technol.*, 35(11):2167–2174, 2017.](https://doi.org/10.1109/JLT.2017.2682908)

<a id="7">[7]</a> [P. Buchak, D. G. Crowdy, Y. M. Stokes, and H. Ebendorff-Heidepriem, "Elliptical pore regularization in microstructured optical fiber drawing," *J. Fluid Mech.*, 778:5–38, 2015.](https://doi.org/10.1017/jfm.2015.354)
