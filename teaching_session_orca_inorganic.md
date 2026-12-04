# Computational Chemistry Lab: Bond Energy, Reaction Energy, Hydrogen Bonds & Rotational Barriers
**Course:** Undergraduate Inorganic Chemistry  
**Duration:** 2 Hours (120 minutes, with built-in technical buffer)  
**Software:** `agymol` (AgyMolden) + ORCA  
**Level of Theory:** `B3LYP D3BJ def2-SVP` *(fast on older computers, accurate for geometries, H-bonds, and barriers; `HF-3c` can be used as an ultra-fast fallback if needed)*  

---

## Pre-Class Checklist (Instructor)
- [ ] Verify `agymol` launches and ORCA is detected (**Quick ORCA** or **QM Input Generator**).
- [ ] Create a clean working folder on each machine (e.g., `~/inorg_lab_2/`) **without spaces** in the path if possible.
- [ ] Keep `Opt` (electronic energies $\Delta E$) rather than `Opt Freq` to keep runtimes under ~30 seconds per job on older CPUs.
- [ ] **Unit Conversion Reminder:** $1\text{ Hartree } (E_h) = 2625.5\text{ kJ/mol} = 627.51\text{ kcal/mol}$.

---

## Session Timeline (120 Minutes)

| Time | Duration | Section |
| :--- | :--- | :--- |
| **0:00 – 0:15** | 15 min | **Setup & Sanity Check** |
| **0:15 – 0:40** | 25 min | **Part 1: Bond Energy & Potential Energy Curve (PEC)** ($\text{H}_2$) |
| **0:40 – 1:05** | 25 min | **Part 2: Reaction Energy** ($\text{NH}_3 + \text{BH}_3 \rightarrow \text{H}_3\text{N–BH}_3$) |
| **1:05 – 1:15** | 10 min | **Buffer / Catch-up / Break** |
| **1:15 – 1:35** | 20 min | **Part 3: Hydrogen Bonding** ($(\text{H}_2\text{O})_2$ dimer) |
| **1:35 – 1:55** | 20 min | **Part 4: Rotational Barrier** (Ethane, $\text{C}_2\text{H}_6$) |
| **1:55 – 2:00** | 5 min | **Wrap-Up & Discussion** |

---

## Part 0: Setup & Sanity Check (15 min)
1. Launch `agymol`.
2. Verify that students can:
   - Place atoms in **Build** mode,
   - Open **Quick ORCA** (or **QM Input Generator**),
   - Run a test calculation and read the **Total Energy** (`FINAL SINGLE POINT ENERGY`) in the Output Viewer.

---

## Part 1: Bond Energy & Potential Energy Curve ($\text{H}_2$) (25 min)
**Concepts:** Covalent bond dissociation, spin multiplicity (singlet vs. doublet), Potential Energy Curve (PEC), equilibrium bond length ($r_e$).

### A. Bond Dissociation Energy ($\text{H}_2 \rightarrow 2\,\text{H}^\bullet$)
1. **$\text{H}_2$ molecule:**
   - Build $\text{H}_2$ in `agymol`.
   - Run `Opt` with `B3LYP D3BJ def2-SVP` (Charge `0`, Multiplicity `1`).
   - Record $E(\text{H}_2)$ and the optimized $\text{H–H}$ bond length ($r_e \approx 0.75\text{ Å}$).
2. **$\text{H}^\bullet$ atom:**
   - Build a single $\text{H}$ atom.
   - Run `SP` (Single Point) with `B3LYP D3BJ def2-SVP` (**Charge `0`, Multiplicity `2`** — doublet!).
   - Record $E(\text{H}^\bullet)$.
3. **Calculate $\Delta E_{\text{bond}}$:**
   $$\Delta E_{\text{bond}} = 2\,E(\text{H}^\bullet) - E(\text{H}_2)$$
   Convert from Hartree to kJ/mol ($\times 2625.5$) and compare with the experimental value (~436 kJ/mol).

### B. Potential Energy Curve (PEC) of $\text{H}_2$
1. Starting from $\text{H}_2$, set up a **relaxed/rigid bond scan** in ORCA (`%geom Scan B 0 1 = 0.4, 3.0, 14 end` — 14 steps from $0.4\text{ Å}$ to $3.0\text{ Å}$).
   - *Note for instructor:* Using `UB3LYP` (unrestricted) or `B3LYP` gives a smooth curve; if using `RHF`/`RB3LYP`, mention why restricted methods overestimate energy at large $r$ (ionic contamination) while still showing the equilibrium well clearly.
2. Plot **Energy ($E_h$ or kJ/mol) vs. $\text{H–H}$ Distance (Å)**:
   - Identify the **minimum** ($r_e$), the **repulsive wall** ($r < r_e$), and the **dissociation asymptote** ($r \to 3.0\text{ Å}$).

---

## Part 2: Reaction Energy — Ammonia–Borane ($\text{NH}_3 + \text{BH}_3 \rightarrow \text{H}_3\text{N–BH}_3$) (25 min)
**Concepts:** Lewis acid–base adduct, coordinate (dative) covalent bond, geometric reorganization (planar $D_{3h}$ $\text{BH}_3$ $\rightarrow$ tetrahedral $C_{3v}$).

1. **Build & Optimize Reactants:**
   - **$\text{NH}_3$**: Build, run `Opt` (`B3LYP D3BJ def2-SVP`, Charge `0`, Mult `1`). Record $E(\text{NH}_3)$.
   - **$\text{BH}_3$**: Build planar $\text{BH}_3$, run `Opt` (Charge `0`, Mult `1`). Record $E(\text{BH}_3)$.
2. **Build & Optimize Product ($\text{H}_3\text{N–BH}_3$):**
   - Build the $\text{H}_3\text{N–BH}_3$ adduct (or place $\text{NH}_3$ and $\text{BH}_3$ ~1.7 Å apart along the $\text{N–B}$ axis).
   - Run `Opt` (Charge `0`, Mult `1`). Record $E(\text{H}_3\text{N–BH}_3)$ and the $\text{N–B}$ bond length (~1.66 Å).
3. **Calculate $\Delta E_{\text{rxn}}$:**
   $$\Delta E_{\text{rxn}} = E(\text{H}_3\text{N–BH}_3) - \big[E(\text{NH}_3) + E(\text{BH}_3)\big]$$
   - Is the reaction exothermic ($\Delta E_{\text{rxn}} < 0$)?
   - Observe how $\text{BH}_3$ changes from trigonal planar to pyramidal upon forming the dative bond.

---

## Buffer / Catch-Up / Break (10 min)
Use this time to help students with stuck jobs, path issues, or unit conversions.

---

## Part 3: Hydrogen Bonding — Water Dimer $(\text{H}_2\text{O})_2$ (20 min)
**Concepts:** Non-covalent interactions, hydrogen-bond geometry ($\text{O}\cdots\text{H}$ distance and $\text{O–H}\cdots\text{O}$ angle), role of dispersion (`D3BJ`).

1. **Monomer ($\text{H}_2\text{O}$):**
   - Build $\text{H}_2\text{O}$, run `Opt` (`B3LYP D3BJ def2-SVP`, Charge `0`, Mult `1`). Record $E(\text{H}_2\text{O})$.
2. **Dimer ($(\text{H}_2\text{O})_2$):**
   - Place two $\text{H}_2\text{O}$ molecules ~2.0 Å apart with one $\text{O–H}$ pointing toward the other $\text{O}$ lone pair.
   - Run `Opt` (`B3LYP D3BJ def2-SVP`, Charge `0`, Mult `1`). Record $E((\text{H}_2\text{O})_2)$.
   - Measure the $\text{O}\cdots\text{H}$ distance (~1.9–2.0 Å) and $\text{O–H}\cdots\text{O}$ angle (~170°–180°).
3. **Calculate $\Delta E_{\text{H-bond}}$:**
   $$\Delta E_{\text{H-bond}} = E((\text{H}_2\text{O})_2) - 2\,E(\text{H}_2\text{O})$$
   - Expect ~$-20$ to $-25\text{ kJ/mol}$ (stronger than a rotational barrier, much weaker than a covalent or dative bond).

---

## Part 4: Rotational Barrier — Ethane ($\text{C}_2\text{H}_6$) (20 min)
**Concepts:** Conformational analysis, staggered vs. eclipsed conformations, relaxed dihedral scan, torsional barrier ($\Delta E^\ddagger_{\text{rot}}$).

1. **Build & Optimize Ethane:**
   - Build $\text{C}_2\text{H}_6$ and run `Opt` (`B3LYP D3BJ def2-SVP`, Charge `0`, Mult `1`) to get the staggered minimum.
2. **Relaxed Dihedral Scan:**
   - Identify the four atom indices for one $\text{H–C–C–H}$ dihedral (e.g., `D 2 0 1 5`).
   - Run a relaxed scan in ORCA from $0^\circ$ to $120^\circ$ in 7 steps (`%geom Scan D 2 0 1 5 = 0, 120, 7 end`, adjusting atom indices to match the student's structure).
3. **Analyze the Barrier:**
   - Plot Energy vs. Dihedral Angle.
   - Identify the **staggered** minima ($60^\circ$) and **eclipsed** maximum ($0^\circ, 120^\circ$).
   - Calculate:
     $$\Delta E^\ddagger_{\text{rot}} = E_{\text{eclipsed}} - E_{\text{staggered}}$$
     Compare with the experimental barrier (~12 kJ/mol).

---

## Part 5: Wrap-Up (5 min)
Have students rank the four energies they computed from **strongest to weakest**:
1. **Covalent bond** ($\text{H–H}$): ~436 kJ/mol
2. **Dative / coordinate bond** ($\text{H}_3\text{N–BH}_3$): ~120–150 kJ/mol
3. **Hydrogen bond** ($(\text{H}_2\text{O})_2$): ~20–25 kJ/mol
4. **Rotational barrier** ($\text{C}_2\text{H}_6$): ~12 kJ/mol
