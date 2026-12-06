# AgyMol (`agymol`) Feature Tutorials

Hands-on, step-by-step tutorials for every major workflow in **AgyMol**.

---

## 1. 3D Molecular Building & 2D Sketcher
1. Click **Build** mode on the top ribbon.
2. Click an empty spot on the 3D canvas to place your first atom (or pick an element from the periodic table).
3. Click existing atoms to sprout new bonds; click a bond to cycle single → double → triple.
4. Click **2D Sketcher** to draw Lewis structures in 2D with live SMILES and 1-click 3D generation.
   - **Note on SMILES / InChI**: `Edit → Copy as SMILES / InChI` exports from the **3D viewport**; the 2D Sketcher's live SMILES bar reflects the **2D canvas**.

## 2. Transition Metal Complexes & Central-Atom Symmetry
1. In **Build** mode, select your transition metal (e.g., `Fe`, `Pt`, `Co`, `Cr`, `Ni`).
2. Open **Coordination Geometry** (`Build → Coordination Geometry`) and choose the exact VSEPR/coordination template:
   - **Octahedral ($O_h$)**, **Square Planar ($D_{4h}$)**, **Tetrahedral ($T_d$)**, **Trigonal Bipyramidal ($D_{3h}$)**, **Square Pyramidal ($C_{4v}$)**, **Linear ($D_{\infty h}$)**, **Pentagonal Bipyramidal ($D_{5h}$)**, or **Square Antiprismatic ($D_{4d}$)**.
3. Attach ligands (e.g., `NH3`, `CO`, `Cl`, `H2O`, `CN⁻`, `en`, `bpy`) to the open coordination sites.
4. Open **Analyze ▾ → 🔮 Symmetry** and click **Symmetrize Molecule** to snap the complex to exact point-group symmetry.
5. **Tip for class**: Avoid unconstrained UFF optimization on $d^8$ square-planar or Jahn-Teller complexes (UFF can distort metal angles). Either freeze the metal + donor atoms first, or send directly to **ORCA / xTB / PySCF** for DFT/semiempirical optimization.

## 3. Force Field Optimization & Hydrogen Bonds
1. Build or load a non-covalent complex (e.g., water dimer `H2O···H2O` or base pair).
2. Click **⚡ Optimize (FF)** on the toolbar.
3. AgyMol's force field includes Gasteiger electrostatics, calibrated $H\cdots O/N/F$ Lennard-Jones wells, and a directional $D\text{–}H\cdots A$ linearity term (~1.85–2.05 Å, ~170–180°).

## 4. Vibrational Frequencies & IR Spectra
1. Open **Analyze ▾ → 🎵 Vibrations** (or **Calculate → Vibrational Frequencies**).
2. If QM frequencies (ORCA/Gaussian) are loaded, AgyMol preserves them unscaled (`1.0000`) and prompts before overwriting with FF.
3. Click any mode in the table and click **▶ Start Simulation** to animate the normal mode, **📐 Adopt ±Mode** to follow an imaginary TS mode, or **🎬 Export GIF** to save an animation.
4. Click **⚗️ Isotopes / KIE...** to substitute isotopes (`H→D`, `¹²C→¹³C`) and compute $\Delta\nu$, $\Delta\text{ZPE}$, and kinetic isotope effects.

## 5. Volumetric Orbitals, Surfaces & Multi-Cube Grid Math
1. Open **Analyze ▾ → 🌐 Orbitals / Grid...**.
2. Load a `.molden`, `.molden.input`, `.gbw`, or `.cube` file.
3. Use the **Wavefunction Analysis** buttons for ESP-mapped density, Spin Density, ELF, Localized Orbitals (Boys/Pipek-Mezey), NCI/RDG, ALIE, CHELPG, or the Multiwfn suite.
4. **Multi-Cube Grid Math (`➗ Grid Math (Σ cᵢρᵢ)...`)**:
   - Combine 2, 3, or more `.cube` files with arbitrary weights $c_i$ (e.g., click **`AB − A − B (3 cubes)`** for interaction density $\Delta\rho = \rho_{AB} - \rho_A - \rho_B$, or click **`➕ Add Cube`** for 4+ densities).
   - Switch between **Linear Combination ($\sum c_i \rho_i$)** and **Product ($\prod c_i \rho_i$)**.

## 6. Hückel Molecular Orbital (HMO) Studio & Heteroatoms
1. Open **Calculate → Hückel MO Studio** (or **Tools → Hückel MO**).
2. Pick a conjugated preset (Benzene, Butadiene, Pyridine, Pyrrole, Furan, Acrolein) or click **📥 From 2D/3D Molecule**.
3. **Including Heteroatoms**: In the **Atoms & Heteroatoms** table, use the **Heteroatom Type** dropdown on any atom (`N (pyridine, 1e)`, `N (pyrrole, 2e)`, `O (carbonyl, 1e)`, `O (furan/ether, 2e)`, `S`, `B`, `F`, `Cl`) — AgyMol automatically updates $h_X$, $\pi$-electron count, and adjacent $k_{ij}$ bond parameters. You can also type any custom $h_X$ value directly.
4. Click any MO row (HOMO ★ / LUMO ☆ highlighted) to inspect its 2D LCAO lobes, or switch to the **📊 Full Quantities Report** tab to view, copy, or save all MO energies, $q_\mu$, $Q_\mu$, $F_\mu$, $\pi$-bond orders, eigenvectors, and the secular matrix $\mathbf{H}$.

## 7. Teaching Chalkboard / Pen Annotation (`F8`)
1. Press **`F8`** in any AgyMol window (3D Viewport, Output Viewer, Hückel Studio, Character Table) to toggle Annotate mode.
2. Tools: **✏️ Pen**, **🖍 Highlight**, **🧽 Stroke/Pixel Eraser**, **⬚ Select**, **✨ Shapes** (auto-snaps lines, circles, triangles, rectangles), and **↗ Arrow** (drag from tail to tip).
3. **Use pen as mouse**: Hold **`Space`** while Annotate mode is active to temporarily pass stylus/mouse events through to rotate the 3D molecule or click buttons; release **`Space`** to resume drawing.
4. **Lock to Text**: In the Output Viewer, toggle **📌 Lock to Text** so annotations scroll with the text lines, and click **📄 PDF** to export an annotated multi-page PDF.
5. Press **`Esc`** (or **`F8`**) to exit Annotate mode.

## 8. Proteins (PDB) & Solid State (PBC / Crystals)
- **PDB / Proteins**: Open any `.pdb` via `File → Open`. Visualize with Ball & Stick, Sticks/Licorice, Spacefill/CPK, Wireframe, ESP/SASA surfaces, and the **Ramachandran 2D Plot**.
- **Solid State / PBC**: Open `.cif` files or open **Tools → Periodic Boundary Conditions / Supercell** to define unit-cell parameters ($a, b, c, \alpha, \beta, \gamma$), toggle the 3D unit-cell box, and build $N_x \times N_y \times N_z$ supercells.

## 9. Quantum Chemistry Calculations & Companion Editor (`agemacs`)
1. Open **QM → Quick ORCA** or **QM Input Generator** (supports ORCA, Gaussian, PySCF, xTB, Q-Chem, openLOWDIN).
2. Run locally or via SSH/HPC; inspect results in the **Output Viewer (`F2`)** or open directly in **Agemacs** via the companion IPC bridge.
