# newBRORSEN user guide

> **Current setup (2026-12-01).** Use `newBRORSEN.v04.11.py` with pyscf_neo_cc 0.1.0.post20261130 on stock PySCF 2.15,
> numpy 2.4 or newer (env `MCCC_1105_pyscf215`). v04.11 is the production release (signed 2026-12-01); v04.10
> (signed 2026-11-20) is the previous one. v04.11 also runs on pyscf_neo_cc 0.1.0.post20261105 (env `MCCC_1105_stock`),
> except `%cholesky`. Older libraries give wrong positron DF fits (the 'etb' fitting-set bug fixed on 2026-10-27),
> so check the environment. v04.08 stays only to support results on the 2026-09-23 library; its documents are in
> `archive/`. Numbers from different lines aren't interchangeable.

This guide is for people who want to **run calculations** with the newBRORSEN wrapper. It explains how
to write an input file, what each option does, and how to read the results.

`MANUAL.md` is the full technical reference for the developers: the history of each change, the
library internals, measurements and test details. You should not need it for everyday work.

Written for v04.11. Example inputs for almost every option are in `tests/inputs/`: every file there is a
working input, with a comment at the top that says what it does.

---

## Contents

1. What the wrapper does
2. Running a job
3. Your first input
4. The `!` line
5. Several stages in one file
6. Writing the geometry
7. Options, by topic
   - 7.1 Job, charge and computer resources
   - 7.2 Electrons: basis set and frozen core
   - 7.3 Positrons
   - 7.4 Heavier particles: antimuons, protons, deuterons (`%pos_mass`, `%quantum_site`)
   - 7.5 Quantum protons (NEO and constrained NEO)
   - 7.6 Geometry optimization
   - 7.7 Holding parts of the molecule fixed
   - 7.8 Scans and curve fits
   - 7.9 Frequencies
   - 7.10 Transition states and reaction paths
   - 7.11 Charges, orbitals, densities and maps
8. Output files
9. Common error messages
10. Recipes
11. Changes included from Kurt Brorsen's wrapper

---

## 1. What the wrapper does

The wrapper reads a plain-text input file, runs the calculation with PySCF and pyscf_neo_cc, and writes the
results. It handles three kinds of system (**sectors**):

| Sector | What is quantum | Typical use |
|---|---|---|
| `ELECTRONIC` (the default) | electrons | ordinary molecules |
| `POSITRON` | electrons + one or more positrons (or another light positive particle) | positronic molecules, positron binding |
| `PROTON` | electrons + chosen hydrogen nuclei | nuclear quantum effects (NEO) |

Methods: `HF`, `DFT`, `MP2`, `CCSD`, `CCSD(T)`. Calculations: single-point energies, gradients, geometry
optimizations, scans, frequencies, transition states and reaction paths.

---

## 2. Running a job

```bash
mkdir my_job && cd my_job                 # one folder per job
cp ../job.inp .
python /path/to/newBRORSEN.v04.11.py job.inp --dry-run --decimal-comma    # check the input first
python /path/to/newBRORSEN.v04.11.py job.inp --decimal-comma              # run it
```

- **Use the Python of the `MCCC_1105_pyscf215` environment** (`~/.conda/envs/MCCC_1105_pyscf215/bin/python`;
  `MCCC_1105_stock` also works, except for `%cholesky`).
- **Run every job in its own folder.** The output files are written to the current folder, and two jobs in
  one folder overwrite each other's files.
- **Do not run from the `brorsenMCCC/` folder itself**: the source code there hides the installed programs
  and the run fails. Any other folder is fine.
- **`--dry-run`** reads and checks the input and prints every setting each stage will use, and every
  warning, without computing anything. Always do this first: it takes seconds and catches most mistakes.
- **`--decimal-comma`** writes the numbers in the table files (`.scan`, `_summary.txt`, ...) with a decimal
  comma (`-460,2376`), for spreadsheets with a Spanish-style locale. The values are the same. The `.out`
  log and `.xyz` files always use a point, and so must your input file.
- Everything printed on screen also goes to `job.out`, line by line, so the log survives a crash.

**Making an input in the terminal editor.** `input_builder.v04.08.py` is a separate program
(the current build keeps the name v04.08; set Settings > Engine path to `newBRORSEN.v04.11.py`) that opens an editor and writes the input with you:

```bash
python /path/to/input_builder.v04.08.py            # New input / Open / Recent files / View molden-cube / Settings
python /path/to/input_builder.v04.08.py job.inp     # straight into job.inp
python /path/to/input_builder.v04.08.py job.molden  # straight into the molden/cube viewer, not the editor
```

The first time, open Settings and set **Engine path** to the `newBRORSEN.vNN.NN.py` the UI should launch,
dry-run and check your input against (if it sits next to `input_builder.v04.08.py`, it is found automatically
and nothing needs setting).

- **New input** asks for the geometry first (type the atoms, paste xyz rows, or load a `.xyz`/`.zmat`
  file - the same menu F2 opens later) before showing the template; Esc there still leaves the blank
  template with its gray example H2 geometry, editable with F2 whenever you're ready. This step is skipped
  whenever a geometry is already given another way: the command-line geometry argument, a `.xyz`/`.zmat`
  file argument, or **Open** on an existing `.inp`.
- `%basis`, `%memory` and `%nprocs` start as real lines (their usual default), not gray suggestions - every
  run needs them. `%jobname` is auto-generated (`formula_method_q<charge>_m<mult>_basis`, e.g.
  `H2O_HF_q0_m1_ccpvdz`) and keeps itself up to date as the geometry, `!` method, charge/mult or `%basis`
  change, for as long as you haven't typed your own name over it - type over it once and it's yours, not
  touched again.
- The template otherwise shows the rest in gray: every `!` word and the remaining options. Put the cursor on
  the `!` word you want (OPT, POSITRON, CCSD(T), ...) and press Tab. It turns real and the words that cannot
  go with it disappear, and so do the options that no longer apply. Press Tab on an option line to keep it.
  Some options appear only once another is kept, for example the NEB settings after `%ts_mode neb`.
  Whatever is still gray when you save is left out. Undo also undoes a choice.
- Once a geometry and a `%basis` are both present, a basis that doesn't cover every element in the geometry
  is flagged yellow (`W`), with a basis that does cover them named in the message when one of `def2-tzvp` /
  `def2-qzvp` does.
- After `%next`, the template appears again for the new stage, with the previous stage's choices
  highlighted in cyan. Leave them as they are to keep them (the stage inherits them), choose something
  else, or press Shift-Tab (or Tab twice quickly) to keep them all as written lines. `%next` is accepted
  (and the stage above's template stops being offered) with Tab or Enter.
- **View molden/cube** on the start screen (same as `input_builder.v04.08.py job.molden`, file preloaded) opens a native, split
  screen: loaded files and settings (Map, Plane, colour ranges and scheme, output prefix) on the left, the
  last plot on the right. Enter on a file row toggles it for **Compare included files** (one figure, a panel
  per included file, each its own label — handy for runs that differ only in, say, the number of positrons);
  `r` renames a file's label, `d` removes it. **Draw** makes the usual electron/positron/both/esp map or
  CHELPG charges from the most recently loaded electron- and positron-role files.
  There is a preview pane only when something can actually draw into it: Kitty/iTerm2/Sixel as before, or
  plain ANSI-art via `chafa` if that is installed (no special terminal support needed for chafa). With none
  of those on your system, there simply is no right-hand pane — the screen is just the file/settings list,
  full width — and Draw/Compare always open the plot in the system's image viewer instead. Esc or `q` returns
  to the start
  screen. A bare `python newBRORSEN.v04.11.py job.molden` (no `--view`, and not through the input builder)
  does not open it; it is parsed as a regular (and invalid) job input file instead.
- The geometry can also be given on the command line:
  `input_builder.v04.08.py "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"` (or a Z-matrix such as
  `"Li; H 1 r; r = 1.6"`).
- Search with `/` (vim), `C-s` (emacs) or Ctrl-F (plain keys).
- `:q` (or Ctrl-Q) goes back to the start screen; Quit there leaves the editor.
- Units of the geometry are set with `%coords angstrom|bohr`. The `%opt_engine` value is chosen from a list
  (AUTO, GEOMETRIC, WOPT, ZOPT), like a basis set.
- In Settings, the arrow keys change the keymap (vim, emacs, plain) and the mouse setting.
- Opening a file offers `%next` at its end, so a new stage can be added with the template. The first save
  asks whether to replace the file or save a copy under a new name in the same folder.
- Completing an option shows its default or an example of how to write it, and a block option such as
  `%constraints` shows a gray example row of its syntax.
- In the geometry builder's file prompt, the matching file name appears in gray; Tab completes it.
- After `%basis`, `%pos_basis` or `%nuc_basis` the list shows the basis sets PySCF and pyscf_neo_cc ship.
- After a stage is complete, `%next` is suggested in gray to start the next one.
- With vim keys the editor starts in normal mode (press `i` to type).
- While you type, the rest of a common line appears in gray. The Right arrow (or Tab) accepts it.
- Type `!` for the keywords or `%` for the options. Each entry in the list says what it does and its default.
  Choices that cannot go together are left out of the list, and a combination that cannot run (for example
  `! OPT SP`) is drawn in red, with the reason at the bottom of the screen.
- Once you choose a sector, a missing basis-set option is flagged yellow (`W` in the margin, reminder at the
  bottom of the screen): `%basis` for any sector, `%pos_basis` for POSITRON, `%nuc_basis` and `%quantum_nuc`
  for PROTON. None of these are errors — each has a working default (cc-pvdz, PSX-TZ, pb4f1, atom `0`) — it
  is just a nudge to set it on purpose. Nothing is flagged before a sector is picked.
- `%conv_check` is only offered while CONV is not chosen (it checks a DF result against CONV, so it needs
  DF to check in the first place). `%density_map_combine` is only offered once `%density_map` is kept.
- **F3** (or vim `:done`) stops offering the current stage's template right away, the same as saving would
  (every gray suggestion is dropped), without saving.
- **F4** toggles showing hidden `%` options in the `%`
  completion menu — they still work if typed either way; F4 just controls whether they're suggested.
- To start from a molecule you already have, pick "Load .xyz / .zmat file" on **New input**'s geometry menu,
  or run `input_builder.v04.08.py molecule.xyz` directly. The template opens with that geometry in place;
  charge and multiplicity are taken from the file or asked.
- F2 adds a geometry from the bottom line of the editor, always into the geometry block after the options: type the atoms one by one (label, then x y z), paste
  xyz rows, or load an `.xyz` / `.zmat` file. The editor then asks the charge and suggests the multiplicity
  from the electron count.
- In menus and dialogs, the arrow keys move and Enter picks.
- F1 shows the manual entry for the line you are on.
- Save with `:w` (vim keys, the default; the editor starts ready to type), or with Ctrl-S in any key style.
  Settings switch to emacs or plain keys. Saving first checks the input with the wrapper itself.
- After saving it offers a dry-run, or running the job in the background in its own folder, and it can show
  the `.out` as the job runs.

It needs the `prompt_toolkit` package in the wrapper's environment. The old question-and-answer `make_input.py`
was retired in v04.07 (a copy is kept in `archive/`).

**On the cluster (SLURM).** Nothing extra is needed. If SLURM restarts (requeues) a job, the wrapper skips
the stages that had already finished and continues an interrupted optimization from its last geometry.
You can also do this by hand: rerun with `--resume`.

---

## 3. Your first input

A single-point CCSD(T) energy of water:

```
! SP_ENERGY CCSD(T)
%jobname water
%basis aug-cc-pvdz
* xyz 0 1
O   0.000   0.000   0.000
H   0.000   0.757   0.587
H   0.000  -0.757   0.587
*
```

- The `!` line says **what** to compute (section 4).
- Lines starting with `%` are **options** (section 7). `%key value`, `%key=value` and `%key = value` all
  work; names are not case-sensitive.
- `* xyz <charge> <multiplicity>` ... `*` is the **geometry**, in Angstrom (section 6).
- `#` starts a comment anywhere on a line.

The same molecule with a positron bound to it, and optimized:

```
! OPT CCSD(T) POSITRON DF
%jobname water_pos
%basis aug-cc-pvdz
%pos_basis PSX-TZ
* xyz 0 1
O   0.000   0.000   0.000
H   0.000   0.757   0.587
H   0.000  -0.757   0.587
*
```

The charge and multiplicity are those of the **electrons**. The positron is added with `POSITRON` and is not
counted in the charge.

---

## 4. The `!` line

Up to one word from each group, in any order. A group you leave out takes its default.

**One word per group.** Two words of the same group are an error (`! HF CCSD`, `! DF CONV`), with one exception,
as in ORCA: **`! OPT FREQ`** optimizes and then computes the frequencies at the optimized geometry (section 7.9).
`NUMFREQ` / `ANFREQ` work in place of `FREQ`, and `! TS FREQ` is accepted (a TS search always ends with a frequency
check). Other pairs, such as `! OPT SCAN`, are an error: use stages (section 5).

| Group | Words | Default |
|---|---|---|
| What to compute | `SP_ENERGY` (or `SP`), `GRADIENT`, `OPT`, `SCAN`, `FREQ`, `ANFREQ`, `NUMFREQ`, `TS` (or `OptTS`) | `SP_ENERGY` |
| Method | `HF`, `DFT`, `MP2`, `CCSD`, `CCSD(T)` | `HF` |
| Sector | `ELECTRONIC`, `POSITRON`, `PROTON`; `CNEO` and `CDFT` (constrained NEO, section 7.5) | `ELECTRONIC` |
| Integrals | `DF` (density fitting: faster, much less memory), `CONV` (exact integrals) | `DF` |
| Coordinate units | `Angs`, `Bohrs` (section 6.4) | `Angs` |
| HF reference (ELECTRONIC only) | `RHF`, `UHF` | `RHF` for a singlet, `UHF` otherwise |

What each calculation does:

| Word | Result |
|---|---|
| `SP_ENERGY` | the energy at the given geometry |
| `GRADIENT` | the energy and the forces on the atoms (Hartree/Bohr) |
| `OPT` | the optimized geometry (the optimizer is chosen with `%opt_engine`, section 7.6) |
| `SCAN` | energies along one coordinate, optionally fitted with `%scan_fit morse` or `harmonic` (section 7.8) |
| `FREQ` | vibrational frequencies, zero-point energy, normal modes (section 7.9) |
| `TS` / `OptTS` | transition-state search, reaction path (IRC) or a first guess of the path (NEB), chosen with `%ts_mode` (section 7.10) |

**About `DF`.** Density fitting replaces the exact four-index integrals with an approximation that is very
accurate (errors usually well below 0.1 mHa) and much cheaper. It is the right choice for almost all work.
Use `CONV` for small reference calculations, or add `%conv_check true` to an optimization to get the exact
energy at the final geometry (section 7.6).

**About `UHF`.** `! UHF` on a singlet gives a broken-symmetry UHF reference (and UMP2/UCCSD/UCCSD(T) on it).
Use it for a closed-shell bond stretched toward dissociation, where RHF fails; near equilibrium it gives the RHF
answer. Between those, the reference is spin-contaminated (`<S^2>` is printed), and RHF-CCSD(T) can be lower at
short stretches, so compare both where the curves meet. No analytic CCSD(T) gradient with `UHF`.

A misspelled word is an error, never silently ignored. Choose the optimizer with `%opt_engine` (section 7.6); removed words are listed under "Removed options" in section 7.3.

---

## 5. Several stages in one file

`%next` starts a new **stage**. Stages run in order, in the same job:

```
! OPT CCSD(T) POSITRON DF
%jobname opt
%basis aug-cc-pvtz
%pos_basis PSX-TZ
* xyz 0 1
Li 0 0 0
H  0 0 1.60
*
%next
! FREQ
%jobname freq
```

**A stage without a geometry block continues the stage before.** It takes:
- the geometry result of that stage: the optimized geometry after `OPT`, the **lowest-energy point** after
  any scan, the transition state after `TS`, otherwise the same geometry;
- **all of its settings**: method, sector, integrals, basis sets, charge, multiplicity, positron and proton
  options, resources, analyses.

Whatever the new stage writes replaces the old value. A word on the `!` line replaces the word of its group
(`! MP2` replaces `CCSD`, `! CONV` replaces `DF`, `! SP_ENERGY` replaces `OPT`); a `%` line replaces that
option. So these are complete stages:

```
%next
! CCSD(T)            # the same system, now CCSD(T)
%jobname ccsd_t
%next
! MP2 CONV           # the same system, MP2 with exact integrals
%jobname mp2
```

A list or block option written again (`%constraints`, `%pin`, `%pinnings`, `%equivalence`, `%density_map`)
replaces the inherited one; it is not added to it.

Not carried over: `%jobname` (each stage names its own files; two stages given the same
`%jobname` get a clear warning, because the later one overwrites the earlier one's files), and a `%scan` or `%neb_product` block. A
stage after a `SCAN` or a NEB therefore runs a single point unless it says otherwise; write a new `%scan`
block to scan again from the lowest point found, for example with a finer grid around it.

Note that the run type carries over too: after `! OPT`, a stage with only `! CCSD(T)` optimizes again (from
the optimized geometry). Write `! SP_ENERGY CCSD(T)` for a single point.

**Example: OPT, then FREQ, then a TS search.**

```
! OPT CCSD(T) POSITRON
%jobname opt
%basis aug-cc-pvtz
* xyz 0 1
...
*
%next
! FREQ
%jobname freq
%next
! TS
%jobname ts
```

- Stage 1 optimizes.
- Stage 2 computes frequencies at the optimized geometry. It does **not** optimize again: `FREQ` replaces the
  run type `OPT`. Method, sector, basis and everything else carry over.
- Stage 3 runs only a transition-state search (`TS` replaces `FREQ`); it does not optimize first. It starts from
  the geometry stage 2 passes on, which is stage 1's minimum. A TS search started at a minimum usually climbs
  back to it or wanders, so for a TS give a guess geometry near the transition state (a stage with its own
  geometry block, which then starts from the defaults), or get one from a NEB (`%ts_mode neb`).
- The Hessian: the TS search needs a starting Hessian. Here it is the one the FREQ stage just computed (same
  geometry, same settings), so it costs nothing extra; the log says `Reusing the ... Hessian`.

**A stage with a geometry block is a new calculation**: every option starts from its default, as in the
first stage.

**Give every stage its own `%jobname`.** The output files are named after it (`opt_final.xyz`,
`freq_freq.txt`); two stages with the same name overwrite each other's files.

---

## 6. Writing the geometry

### 6.1 Cartesian coordinates

```
* xyz <charge> <multiplicity>
Cl   0.0   0.0  -1.9
Cl   0.0   0.0   1.9
*
```

`<multiplicity>` is 2S+1: 1 for a closed shell, 2 for one unpaired electron.

### 6.2 Z-matrix

```
* zmat 0 1
O
H   1  roh
H   1  roh  2  hoh
roh = 0.96
hoh = 104.5
*
```

Each row is `atom  [ref  distance  [ref  angle  [ref  dihedral]]]`. References are earlier row numbers
(1, 2, 3, ...) or earlier labels. Values are numbers or variable names; variables are given at the end of the
block as `name = value`. A variable used in several rows (`roh` above) keeps those values equal, which is
how you write symmetry.

- Separate the numbers with spaces or commas.
- **Dummy atoms** `X` (or `Du`) help to place other atoms and are removed before the calculation; they do not
  count in atom numbers used elsewhere.
- In a ring, neighbouring ring atoms take dihedral 0, and hydrogens pointing out of the ring 180.

### 6.3 Ghost atoms

`ghost-H 0 0 1.6` (also `X-H`) is an atom with basis functions but no nucleus and no electrons, for
counterpoise corrections or to give a positron extra basis functions at a point. The charge and multiplicity
count only the real atoms. A ghost gets the electron and positron basis of its element; to give it a different
one, name it by atom number on the `%basis` / `%pos_basis` line (sections 7.2 and 7.3). **Pin ghost atoms in optimizations** (`%pin <n>`), or they drift into the
molecule.

### 6.4 Bohr instead of Angstrom

Coordinates are in Angstrom. To write them in Bohr, add `Bohrs` to the `!` line or `%coords bohr` to the
stage:

```
! SP_ENERGY HF Bohrs
* xyz 0 1
H 0.0 0.0 0.0
H 0.0 0.0 1.3984
*
```

This converts the `* xyz` coordinates, the distances of a `* zmat` block (not the angles) and a
`%neb_product` block. Everything the wrapper writes is in Angstrom. Scan ranges and constraint targets are
always in Angstrom.

### 6.5 Atom numbers

Atoms are numbered **1, 2, 3, ...** in the order they appear in the geometry block, for every option
(`%quantum_nuc` too since 2026-11-20; an old list containing 0 is still read as 0-based, with a warning).

---

## 7. Options, by topic

Yes/no options accept `true/false`, `yes/no`, `on/off`, `1/0`.

### 7.1 Job, charge and computer resources

| Option | Meaning | Default |
|---|---|---|
| `%jobname name` | name of this stage's output files | `Stage_1`, `Stage_2`, ... |
| `%charge n` | charge of the electrons (positrons not counted); also in the `* xyz` line | 0 |
| `%mult n` | multiplicity 2S+1; also in the `* xyz` line | 1 |
| `%nprocs n` | CPU cores used | 4 |
| `%memory n` | memory target in MB (`16GB` also works) | 4000 |

- On a cluster, set `%nprocs` to the cores you asked the scheduler for, and ask the scheduler for 10-20% more
  memory than `%memory`: `%memory` is a target, not a hard limit.
- Large positron calculations are limited by memory. Check the peak memory of a smaller test first.

### 7.2 Electrons: basis set and frozen core

| Option | Meaning | Default |
|---|---|---|
| `%basis name` | electron basis set, in every sector (any PySCF name: `6-31g`, `cc-pvtz`, `aug-cc-pvtz`, `def2-tzvp`, ...); several sets by element or atom, see below | `cc-pvdz` |
| `%frozen auto`, `%frozen auto-n` or `%frozen n` | core orbitals left out of the correlation (MP2/CC). `auto`: 1 per Li-Ne atom, 5 per Na-Ar, 9 per K-Kr; `auto-n` freezes n fewer (e.g. `auto-1` correlates the highest core orbital too); `n`: exactly n orbitals | 0 (all correlated) |
| `%xc name` | DFT functional (with `DFT`) | `b3lyp` |

The fitting sets used by `DF` are chosen automatically to match `%basis`, and the stage summary names them.
You only need to set them to reproduce another calculation exactly:
`%jkfit_aux_e` (mean-field set: must be a JK-fit set such as `def2-universal-jkfit` or `aug-cc-pvtz-jkfit`)
and `%auxbasis_e` (correlation set, one positron: an RI set such as `aug-cc-pvtz-ri`).

**Different electron basis sets on different atoms.** After a basis name, write the atoms it goes
on: element symbols, atom numbers, or either in braces. Every atom needs an electron basis, so finish with a
basis with no atoms after it: it covers all the others.

| You write (water: O = atom 1, H = atoms 2 and 3) | You get |
|---|---|
| `%basis aug-cc-pvtz` | aug-cc-pvtz on every atom (as before) |
| `%basis aug-cc-pvtz H cc-pvdz` | aug-cc-pvtz on both H, cc-pvdz on O |
| `%basis aug-cc-pvtz {H} cc-pvdz` | the same |
| `%basis cc-pvtz O sto-3g H` | cc-pvtz on O, sto-3g on both H (every atom is named, so no default is needed) |
| `%basis aug-cc-pvtz 2 cc-pvdz` | aug-cc-pvtz on atom 2 only, cc-pvdz on O and atom 3 |
| `%basis aug-cc-pvtz {2 3} cc-pvdz` | aug-cc-pvtz on atoms 2 and 3, cc-pvdz on O |
| `%basis aug-cc-pvtz H` | **error**: O has no basis (add one for the rest) |

With `DF`, each element's fitting set is matched to that element's basis, and the stage prints a warning so
you check the `Fitting sets` line of the summary.

Ghost atoms are atoms here too: `%basis aug-cc-pvdz H cc-pvdz` also puts aug-cc-pvdz on a `ghost-H`, and
`%basis cc-pvdz 3 sto-3g` gives cc-pvdz to atom 3 even if it is a ghost (see the positron rules below).

### 7.3 Positrons

Add `POSITRON` to the `!` line. Then:

| Option | Meaning | Default |
|---|---|---|
| `%n_pos n` | number of positrons | 1 |
| `%pos_basis name [atoms] ...` | positron basis set, and the atoms it goes on | `PSX-TZ` on all atoms |
| `%pos_mult 1` or `3` | two positrons: singlet (1) or triplet (3) pair | 1 |

| `%cholesky 1e-8` | two positrons, CCSD/CCSD(T): compute the exact (`CONV`) energy from Cholesky factors, which needs far less memory than plain `CONV` (essential for a triplet pair). Only in a `CONV` single point or in a `%conv_check`. Run two thresholds (1e-8 and 1e-10) to show it has converged; on small diffuse positron bases 1e-8 can be 3e-7 Ha off. Needs env `MCCC_1105_pyscf215` | off |

Positron options without `POSITRON` on the `!` line are an error (the default sector is `ELECTRONIC`).

**`%pos_basis`: the positron basis.**

| You write | You get |
|---|---|
| `%pos_basis PSX-DZ` / `PSX-TZ` / `PSX-QZ` / `PSX-5Z` / `PSX-6Z` | the PSX positron sets (5s3p2d, 6s4p3d2f, 7s5p4d3f2g, 8s6p5d4f3g2h, 9s7p6d5f4g3h2i), the same on every atom. Use TZ or larger for results; PSX-5Z and PSX-6Z were built in this project with the same recipe and pair with aug-cc-pV5Z / aug-cc-pV6Z |
| `%pos_basis MATCH` | the electron basis |
| `%pos_basis aug-cc-pvdz` | any PySCF basis name |
| `%pos_basis [[0,[0.1,1.0]], [1,[0.2,1.0]]]` | your own functions: `[angular momentum, [exponent, coefficient]]` |

**Atoms on the `%pos_basis` line: one line for the basis and where it goes.** After a basis name,
write the atoms that get it: element symbols, atom numbers, or either in braces (`{N O}`, `{1 4}`). The next
basis name starts a new group. Atoms that are not named get **no** positron functions, unless you end with a
basis with no atoms after it, which then covers all the others. A positron usually sits near the
negative end of a molecule, so leaving positron functions off atoms where it never goes saves a lot of time
and memory, especially in big molecules.

| You write (molecule N C O N C O = atoms 1-6) | Positron functions |
|---|---|
| `%pos_basis PSX-TZ` | PSX-TZ on every atom (as before) |
| `%pos_basis PSX-TZ N` | PSX-TZ on every N (atoms 1 and 4); none on C and O |
| `%pos_basis PSX-TZ N O` or `PSX-TZ {N O}` | PSX-TZ on every N and O (1, 3, 4, 6) |
| `%pos_basis PSX-TZ 1 4` or `PSX-TZ {1 4}` | PSX-TZ on atoms 1 and 4 only |
| `%pos_basis PSX-TZ N PSX-DZ O` | PSX-TZ on the N atoms, PSX-DZ on the O atoms, none on C |
| `%pos_basis PSX-TZ {1} PSX-DZ {4}` | PSX-TZ on atom 1, PSX-DZ on atom 4 (two N with different sets) |
| `%pos_basis PSX-TZ N PSX-DZ` | PSX-TZ on the N atoms, PSX-DZ on all the others |
| `%pos_basis PSX-DZ N PSX-TZ {4}` | PSX-TZ on atom 4, PSX-DZ on the other N (atom 1): an atom number wins over its element |

Rules: a number or an element symbol is an atom, anything else is a basis name. Atom numbers count the real
atoms from 1 (dummy atoms `X` of a Z-matrix are not counted). Naming an element that is not in the molecule,
an atom past the last one, two bases for the same atom, or two bases with no atoms after them is an error.
The stage summary shows the result, e.g. `Positron: Basis=PSX-TZ on N1, N4; PSX-DZ on O3, O6`.

Ghost atoms (`ghost-H`, `X-H`) count as atoms: an element symbol also selects that element's ghosts, a basis
with no atoms after it covers them, and atom numbers count them in geometry order (dummy atoms `X` of a
Z-matrix are not counted). To give a ghost a different basis from the real atoms of its element, select it by
number; `ghost-H` itself cannot be written on the basis line (it would be read as a basis name). Example (LiH plus a ghost H at atom 3): `%pos_basis PSX-TZ H` puts
PSX-TZ on H2 and ghost-H3; `%pos_basis PSX-TZ 3` on the ghost only.

**Removed options.** These are errors or ignored; write the replacement instead.

| Removed | Write instead |
|---|---|
| `%pos_atom`, `%pos_basis_map` block, `%pos_basis` as a Python dict or list | atoms and bases on the `%pos_basis` line, e.g. `%pos_basis PSX-DZ H PSX-TZ N` |
| `%psx_set` | nothing: PSX-DZ/TZ/QZ are always the openLOWDIN sets |
| `! WOPT`, `! WRAPPER_OPT`, `! INTRINSIC_OPT`, `! ZOPT`, `! ZMAT_OPT` | `! OPT` with `%opt_engine wopt`, `geometric` or `zopt` |
| `! MORSE_SCAN`, `! MORSESCAN`, `! HARMONIC_SCAN`, `! HARM_SCAN`, `! HARMONICSCAN` | `! SCAN` with `%scan_fit morse` or `harmonic` |
| `! IRC`, `! NEB`, `! CI_NEB`, `! SADDLE`, `! TS_OPT` | `! TS` with `%ts_mode irc`, `neb` or `ts` |

**Two positrons.** `%n_pos 2`. Both positrons in one spatial orbital (singlet pair) by default; `%pos_mult 3`
gives the triplet pair. The fitting options of two-positron `DF` runs are set with `%df_aux` (a Python
dict, for experts; the default is fine).

**Triples in CCSD(T).** `%compute_eee false` leaves out the pure-electron triples, `%compute_t2e1p false`
the electron-positron triples (both on by default). These are for testing; leave them on for results.

### 7.4 Heavier particles: antimuons, protons, deuterons (`%pos_mass`, `%quantum_site`)

The POSITRON sector's particle can be any positively charged particle, not only a positron. This lets you
study, for example, **muonium** chemistry (an antimuon in place of a proton) or isotope effects, with every
method and calculation of the POSITRON sector (HF, CCSD, CCSD(T), DF or CONV, optimizations, scans,
frequencies).

**`%pos_mass <particle>`** sets the particle:

| Particle | Write | Mass (electron masses) |
|---|---|---|
| positron | `positron` (the default) | 1 |
| antimuon (mu+) | `antimuon` or `mu+` | 206.77 |
| proton | `proton` or `p` | 1836.15 |
| deuteron | `deuteron` or `d` | 3670.48 |
| triton | `triton` or `t` | 5496.92 |
| muonic helium (He-4 nucleus + a negative muon, charge +1) | `muonic_helium` | 7501.07 |
| any other mass | a number in electron masses (`206.768`), or with `amu` (`0.1134amu`) | |

Negatively charged particles (a negative muon, an antiproton) are not possible: the library's particles are
positive. `%pos_mass muon` is an error that says so; for muonium chemistry you want `antimuon`.

**`%quantum_site <atom>`** puts the particle **in place of a hydrogen nucleus**. The atom number is 1-based
and must be an H atom:

- that H atom loses its nucleus: its positive charge is now carried by the particle;
- its **electron** basis functions stay where the H was, so the electrons are described as before;
- the particle's basis functions are placed at that site only;
- the particle's position is not fixed: it is a quantum particle spread around the site, like a
  quantum proton in NEO.

So with `%quantum_site 1` on H-F, the H becomes muonium's nucleus and the molecule is MuF. The charge and
multiplicity in the `* xyz` line are **the ordinary ones of the molecule** (HF is `* xyz 0 1`), because the
particle takes over the charge of the nucleus it replaces.

```
! OPT CCSD(T) POSITRON DF
%pos_mass antimuon
%quantum_site 1          # atom 1 (the H) becomes the antimuon: MuF
%pos_basis pb4f1         # a nuclear basis, scaled to the antimuon mass
%basis aug-cc-pvtz
* xyz 0 1
H 0 0 0
F 0 0 0.917
*
```

Rules for `%quantum_site`:

- it needs `%n_pos 1` (one particle; the default);
- the atom must be an H (an F, or a number beyond the last atom, is an error);
- it needs a **nuclear basis set** in `%pos_basis` (next paragraph). Positron sets such as PSX are far too
  spread out for a heavy particle, and the wrapper warns.

Without `%quantum_site`, a heavy particle is added to the molecule as an extra particle (as a positron
would be), and the wrapper warns that a heavy particle normally belongs at a nucleus.

**Basis sets for heavy particles.** Use the protonic nuclear sets that come with pyscf_neo_cc; nothing needs
to be installed or imported. The wrapper scales them to the particle's mass automatically (a heavier particle
is more compact):

| Set | Size | Use |
|---|---|---|
| `pb4d` | 4s3p2d | quick tests |
| `pb4f1` | 4s3p2d1f | good default for protons and heavier |
| `pb5g`, `pb6g` | up to g functions | accurate work, and the lighter antimuon |
| `pb6h` | up to h functions | the largest |

The highest angular momentum matters most: for the antimuon, a set with only d functions is about 3.6 mHa
above `pb6h` at CCSD(T), with f functions about 1.4 mHa, with g functions 0.2-0.3 mHa. For a proton or
deuteron, f functions already bring it within about 0.2 mHa. Names are matched loosely: `pb4d`, `PB4-D` and
`pb_4d` are the same set.

**The same particle in the PROTON sector.** A heavier isotope of a quantum nucleus can also be run in the PROTON
sector with `%nuc_mass` (section 7.5). The two routes give the same energies; the POSITRON route works with more
methods.

### 7.5 Quantum protons (NEO and constrained NEO)

Add `PROTON` to the `!` line (or `CNEO` / `CDFT`, below). Then:

| Option | Meaning | Default |
|---|---|---|
| `%quantum_nuc 1,3` | which H nuclei are quantum (1 = first atom) | `1` |
| `%nuc_basis name` | basis set for the quantum nuclei (`pb4d`, `pb4f1`, ... as in 7.4) | `pb4f1` |
| `%nuc_mass ...` | the mass of each quantum nucleus, in the same order as `%quantum_nuc`: a particle name (`deuteron`, `triton`, `antimuon`), a mass in amu, or `default` | proton |
| `%xc`, `%epc` | functional and electron-proton correlation functional for `DFT` (`%epc 17-2`, `18-2`, ..., `none`) | `b3lyp`, `17-2` |
| `%cneo true` | constrained NEO (below) | false |

Example: two quantum nuclei, the first a deuteron:

```
! SP_ENERGY CCSD PROTON
%quantum_nuc 1,3
%nuc_mass deuteron, default
%nuc_basis pb4f1
* xyz 1 1
H 0 0 0
F 0 0 0.917
H 0 0 3.0
*
```

**Use constrained NEO (CNEO) for geometries.** In plain NEO a quantum nucleus is free inside its basis
functions, so an optimization moves the centre of those functions, not the nucleus, and the "bond lengths" it
gives are not real. CNEO holds the average position of each quantum nucleus at its coordinate, so the optimized
geometry is a real one. Write `CNEO` on the `!` line (`! OPT CCSD(T) CNEO`), or `%cneo true` in a PROTON
stage, or `CDFT` for constrained NEO-DFT (`! OPT CDFT` = DFT + CNEO). For correlated CNEO keep the default
`%cneo_variant ccd`.

### 7.6 Geometry optimization

`! OPT` optimizes the geometry. The optimizer is chosen with `%opt_engine`:

| `%opt_engine` | Optimizer | When to use it |
|---|---|---|
| `geometric` (default; also `auto`) | geomeTRIC, internal coordinates | nearly always: fewest steps |
| `wopt` | the wrapper's own BFGS optimizer | when you need `%equivalence` or `%equivalences` enforced at every step |
| `zopt` | energy-only optimization of the Z-matrix variables | a few symmetry-defined variables; methods without gradients; keeping a symmetry exactly |

| Option | Meaning | Default |
|---|---|---|
| `%opt_max_cycles n` | maximum optimization steps | 50 (TS: 100) |
| `%conv_check true` | after a `DF` optimization (and, from v04.11, a `DF` single point), also compute the exact (`CONV`) energy at the final geometry | false |

- **`%conv_check`** tells you how large the density-fitting error is at your result. It is the most
  memory-hungry step of a job, so use it in the **last** optimization stage only (it carries over to
  following stages without a geometry block: write `%conv_check false` there if needed). The optimized geometry and
  energy are saved before it starts, so running out of memory there loses only the exact energy.
- **Gradients.** Most methods have analytic gradients, and the optimizer takes one per step. A few have only
  numerical ones, which cost 6 energies per atom per step: electronic `DF` CCSD, CCSD(T) and
  MP2, and open-shell CCSD(T). The stage summary says which is used; for electronic CC, `CONV` is analytic.
- **Restarting.** `<job>_checkpoint.xyz` holds the latest geometry. `--resume` restarts an unfinished
  optimization from it.
- At the end, the log and `<job>_summary.txt` give the final energy and, for CCSD(T), also the HF and CCSD
  energies at the optimized geometry.

A ZOPT stage can be continued by stages without a geometry block (e.g. `! CCSD` after a ZOPT at HF):
they keep the Z-matrix and start from the optimized variables.

**The `zopt` engine** varies only the **named variables** of a `* zmat` block and uses energies only. Numbers
in the Z-matrix stay fixed, and a variable used in several rows moves them all together, so the symmetry you
write is kept exactly. Benzene with variables `CC` and `CH` is a two-variable optimization and stays exactly
hexagonal. It suits up to about 6 variables; beyond that, `geometric` is cheaper. Options:
`%zopt_max_evals` (60 energies per run; rerun to continue, it restarts from its history file),
`%zopt_tol_bond` (0.001 A), `%zopt_tol_angle` (0.1 degree).

Bonds can't go below 0.3 A and angles above 179 degrees. If the energy keeps falling past such a limit (for
example a bent structure that wants to become linear), ZOPT stops with `minimum at a variable bound` and a
warning naming the variable: the result is the best point this Z-matrix can describe, not a true minimum.
Rewrite the Z-matrix for the real shape (e.g. linear) and optimize again.

ZOPT also watches where the search is heading (`%zopt_watch`, on by default). If a variable keeps moving toward
its limit and the fitted surface puts the minimum past it (a triangle opening to a line, for example), it stops
early with `structure change` instead of walking to the limit; this saved about 30 energies on the F3 triplet
at QZ. If no energy is gained for many evaluations it first tries a jump to the minimum of a surface fitted to
all energies so far. `%zopt_fallback geometric` continues such a run in Cartesian coordinates from the best
geometry (outputs `<job>_geometric_*`); for triplet pairs this uses numerical gradients and is expensive.

### 7.7 Holding parts of the molecule fixed

These act only in `OPT` stages.

**Internal coordinates**, `%constraints` block:

```
%constraints
bond 1 2              # keep the 1-2 distance as it is
bond 1 3 1.10         # move the 1-3 distance to 1.10 A, then keep it
angle 2 1 3 104.5     # angle 2-1-3 (the middle atom is the vertex)
dihedral 1 2 3 4 180
end
```

**Whole atoms**: `%pin 1,3` keeps atoms 1 and 3 exactly where they are.

**Single Cartesian coordinates**, `%pinnings` block (`atom axis value`, axis `x`/`y`/`z` or `0`/`1`/`2`). The
coordinate is first **moved** to the value, then held:

```
%pinnings
1 x 0.0
1 y 0.0
end
```

**Equal bonds**: `%equivalence 1,2,3,4` keeps bond 1-2 equal to bond 3-4 (with `%opt_engine wopt`).

**Mirror copies**, `%equivalences` block (`target source sx sy sz`): atom 2 = atom 1 with its coordinates
multiplied by (1, 1, -1), i.e. mirrored through the xy-plane. Enforced every step with `wopt`; geomeTRIC only
symmetrizes the start.

```
%equivalences
2 1 1.0 1.0 -1.0
end
```

### 7.8 Scans and curve fits

A scan computes single points along one coordinate. The three scan types compute the same points:

Write `! SCAN`. The energies go to `<job>.scan`. A point whose calculation fails is marked `FAILED` and skipped;
a point with a correlation energy >= 0 is `DIVERGED` and left out of the fit; a point far off the line through its
neighbours is `SUSPECT` (kept in the fit, not used as the lowest point). They are listed in `<job>_scan_warnings.txt`. To fit them, add `%scan_fit`:

| Option | What you get |
|---|---|
| (none) or `%scan_fit none` | the energies only |
| `%scan_fit morse` | + a Morse fit: equilibrium distance, dissociation energy De, omega_e and omega_e x_e (4+ points) |
| `%scan_fit harmonic` | + a parabola: minimum, force constant, harmonic frequency (3+ points) |

The points are the same with or without a fit, so a `.scan` table can also be fitted later.

What to scan (one scan per stage): the coordinate goes on the `%scan` line, then the points:

| Line | Scan |
|---|---|
| `%scan bond 1 2 1.2 1.6 5` | distance 1-2 from 1.2 to 1.6 A in 5 points |
| `%scan angle 2 1 3 90 130 5` | angle 2-1-3 in degrees (only atom 3 moves) |
| `%scan dihedral 3 1 2 4 [-180 -90 0 90]` | dihedral 3-1-2-4 at the listed values (only atom 4 moves) |
| `%scan rcc 1.1 1.5 5` | the Z-matrix variable `rcc`: every atom placed through it moves (also an angle or dihedral variable, in degrees) |

Several segments with different step sizes, one per line, closed with `end` (a point shared by two
segments is computed once):

```
%scan bond 1 2
1.2 1.5 4
1.5 3.0 6
end
```

`%scan_print eda` adds `<job>_scan_eda.txt`, one line per point: the coordinate, the HF terms
(E_nuc, T_e, V_ne, V_ee; with positrons also T_p, V_np, V_pp, V_ep and the electronic / positronic HF
parts HF_e, HF_p), E_HF; for MP2 its correlation energy and E_MP2; for CCSD its correlation energy and
E_CCSD; for CCSD(T) the (T) correction and E_CCSD(T). With positrons each correlation energy and (T) also
comes split into `_e` and `_p` columns. (For a positron CC stage the MP2 columns come from an extra DF-MP2
on the same HF orbitals.)

Use a Z-matrix variable to move a whole group in an angle or dihedral scan. Other accepted forms:

| Line | Coordinate |
|---|---|
| `%scan 1.5 3.0 10` | the distance between the two fragments of the molecule (one line) |
| `%scan` / `bond 1 2 1.5 3.0 10` / `end` | the distance between atoms 1 and 2, from 1.5 to 3.0 A in 10 points |
| `%scan` / `translate 3 5 z 0.0 1.0 6` / `end` | atoms 3-5 moved together along z by 0 to 1 A |
| `%scan` / `sym_zmat r 0.9 1.1 5` / `end` | the Z-matrix variable `r` (every row using it changes) |

- For a harmonic fit use a narrow range around the minimum (about +-0.02 A for a covalent bond, 5-7
  points); the fit warns when the range reaches the anharmonic region.
- For a Morse fit use a wide range that covers the minimum, the repulsive wall and the dissociation,
  with at least 3 points inside the well. The fit warns when R^2 < 0.995 or when fewer than 3
  points fall in the well; then its re and a are unreliable. Take re and the force constant from a
  narrow harmonic scan, and from the Morse fit only omega_e x_e and the asymptote.
- Typical: a Morse-fitted scan over a wide range first, then a harmonic-fitted scan around the minimum it
  found:

```
! SCAN CCSD(T) POSITRON
%scan_fit morse
...
%scan
bond 1 2 1.4 3.0 9
end
%next
! SCAN
%scan_fit harmonic
%scan
bond 1 2 1.58 1.66 5
end
```

- The next stage starts at the lowest-energy point of the scan, so it can scan again around it with a finer
  grid (as above; the method, basis and `%scan_fit` carry over, the `%scan` block does not), or optimize from it.
- omega_e is a one-dimensional frequency along the scanned coordinate; for real vibrational frequencies of a
  polyatomic molecule use `FREQ`.

### 7.9 Frequencies

`! FREQ` gives the harmonic frequencies, zero-point energy and normal modes at the stage geometry. Run it at a
minimum found **with the same method, basis and integrals**, normally as the stage after an `OPT`:

```
! OPT CCSD(T) POSITRON DF
%jobname opt
...
%next
! FREQ
%jobname freq
```

- **`! OPT FREQ`** does both in one block, as in ORCA:

  ```
  ! OPT FREQ CCSD(T) POSITRON
  %jobname lih
  ...
  ```

  The wrapper runs it as two stages with the same settings and job name: the optimization (`lih_final.xyz`,
  `lih_summary.txt`), then the frequencies at the optimized geometry (`lih_freq.txt`, `lih_freq.molden`). The
  stage summary lists the second stage as "the frequencies of stage 1's '! OPT FREQ'". A stage after it without
  a geometry block continues the FREQ stage (so it runs FREQ again unless it writes its own run type).
- Works in the ELECTRONIC and POSITRON sectors.
- The Hessian (second derivatives) is analytic for electronic HF/DFT, and otherwise from differences of
  gradients (6N+1 gradients for N atoms) or, for methods without gradients, of energies (much slower; the log
  warns). `ANFREQ` insists on the analytic Hessian, `NUMFREQ` always uses differences.
- The log warns when the geometry is not a stationary point: the frequencies are then not meaningful.
- Output: the log, `<job>_freq.txt` (frequencies, zero-point energy, normal modes) and `<job>_freq.molden`
  (open it in Jmol, Avogadro or Molden to animate the modes). Imaginary frequencies are printed negative.

### 7.10 Transition states and reaction paths

All three calculations are written `! TS` (or `! OptTS`, the same word); `%ts_mode` chooses which one runs:

| `%ts_mode` | Calculation |
|---|---|
| `ts` (default) | transition-state search |
| `irc` | reaction path (intrinsic reaction coordinate) from a transition state |
| `neb` | nudged elastic band: a first guess of the path and of the transition state |


**Transition-state search (`%ts_mode ts`)** starts from a guess geometry near the transition state. It computes a
Hessian at the start, then checks the result: a true transition state has exactly **one** imaginary frequency,
and the log says so. The mode of that frequency (mode 1 in `<job>_ts_freq.molden`) is the reaction coordinate.

**IRC (`%ts_mode irc`)**, placed after a transition-state search, follows the path downhill in both directions
and shows which two minima the transition state connects (`<job>_irc.xyz`, `<job>_irc_energies.txt`).

**NEB (`%ts_mode neb`)** finds a first guess when you do not have one: it relaxes a chain of geometries between the reactant
(the stage geometry) and a product given in a `%neb_product` block (same atoms in the same order). The highest
point goes on to the next stage. Typical workflow:

```
! TS HF ELECTRONIC
%ts_mode neb
%jobname neb
* xyz 0 1
...reactant...
*
%neb_product
...product (symbol x y z)...
end
%next
%jobname ts            # continues: '! TS' with %ts_mode back to ts after a NEB
%next
%ts_mode irc
%jobname irc
```

The stages continue each other (section 5). After a NEB the next stage searches the transition state (`%ts_mode`
goes back to `ts`, since a NEB needs its own `%neb_product`); after that, `%ts_mode irc` is the only line needed
for the IRC. `%ts_mode` carries over like any option, but writing `! TS` or `! OptTS` in a stage without a
`%ts_mode` line always means the transition-state search.

| Option | Meaning | Default |
|---|---|---|
| `%ts_mode` | `ts`, `irc` or `neb` | ts |
| `%neb_images n` | number of geometries in the chain (5-50) | 11 |
| `%neb_optimize_ends true` | also optimize the reactant and product | false |
| `%irc_direction` | `both`, `forward` or `backward` | both |
| `%ts_hessian` | starting Hessian: `auto` (computed once, recommended), `never` (cheapest, only for very good guesses), `each` (every step, for difficult cases), `file:<path>` | auto |

- Optimize the reactant and product first (or use `%neb_optimize_ends true`).
- The straight line between reactant and product must not push atoms through each other; if it does, build a
  guess by hand and start with the transition-state search.
- Works in the ELECTRONIC and POSITRON sectors, for molecules with 3 or more atoms.

### 7.11 Charges, orbitals, densities and maps

These analyse the final wavefunction of a stage (ELECTRONIC and POSITRON sectors; single points,
gradients, optimizations, FREQ and TS). They are computed at HF level and, for CC stages, CCSD level.

| Option | What you get |
|---|---|
| `%chelpg true` | CHELPG atomic charges (fitted to the electrostatic potential), printed in the `.out` |
| `%molden true` | Molden files of the orbitals (HF) and natural orbitals (CCSD), for Jmol, Avogadro, Multiwfn |
| `%cube true` | density cube files (grid points per axis: `%cube_points`, default 80) |
| `%density_map ...` | coloured density or electrostatic-potential maps on a plane (SVG, and PNG if available) |

**Positron systems.** Electrons and positrons are in separate files. The CHELPG charges and the ESP maps are
computed from the nuclei and the **electrons only**: charges "including the positron" are not defined. They
describe the electrons as the positron has polarized them. To show where the positron is, use a positron
density map.

**`%density_map`**, one line per map:

```
%density_map electron                         # electron density
%density_map positron                         # positron density (POSITRON only)
%density_map both                             # both, plus a side-by-side figure
%density_map esp                              # electrostatic potential
```

After the map type you may add, in this order: colour-scale limits `low,high` in atomic units (`both` takes two:
electrons, then positrons; `auto` keeps the default), a colour scheme, and `ystep=<bohr>` (spacing of the
labels on the vertical axis):

```
%density_map electron 0,0.5 viridis
%density_map both 0,0.4 0,0.003 viridis ystep=2
%density_map esp -0.05,0.05 red_white_blue
```

- Colour schemes are Multiwfn's 20: by number (0-19) or name, e.g. `rainbow_bw` (the density default),
  `rainbow`, `grey`, `blue_white_red` (the ESP default), `viridis`.
- `%density_map_plane XY` / `XZ` / `YZ` chooses the plane; by default, the plane in which the atoms are most
  spread out.
- Several `%density_map` lines in one stage give several maps; the same map twice is an error.
- **One figure for several stages:** in the last stage, `%density_map_combine X_0pos X_1pos X_2pos`
  draws the electron map of X_0pos and the positron maps of X_1pos and X_2pos side by side, on one plane, with
  one colour scale per species. Add `:electron` / `:positron` to a job name to choose, `level=hf` for HF
  densities, `scale=own` for separate scales. The named stages need nothing else in their input.


**Redrawing maps from saved files.** To change a map's colours, limits or plane without running the
calculation again, open the Molden or cube files a stage wrote (`%molden true`, `%cube true`) with the wrapper:

```bash
python /path/to/newBRORSEN.v04.11.py --view x_ccsd_electrons_natorb.molden x_ccsd_positrons_natorb.molden
```

A menu opens, in the style of Multiwfn's:

```
  0 Draw the plane map with the current settings
  1 Load another file (electron or positron)
  2 Map: both   (electron / positron / both / esp)
  3 Plane: AUTO   (AUTO, XY, XZ, YZ)
  4 Colour range, electrons ...      5 ... positron      6 ... ESP
  7 Colour scheme (Multiwfn's 20)    8 Labels on the vertical axis every (bohr)
  9 Output file prefix              10 CHELPG charges   11 Information on the loaded files
  q Quit
```

- Change any setting, then `0` draws the map (SVG and PNG in the current folder); repeat as often as you like.
- One electron and one positron file at most; the program asks which is which (it guesses from the name).
- Molden files give exactly the maps of the original calculation, the ESP map and the CHELPG charges. Cube files
  are interpolated from their grid (a few % on an 80-point grid) and give density maps only.
- Molden or cube files from other programs work too (ORCA, Multiwfn, Gaussian cubes).

---

## 8. Output files

`<job>` is the stage's `%jobname`.

| File | Contents |
|---|---|
| `job.out` (named after the input) | the full log: settings, every energy, warnings |
| `<job>_final.xyz` | optimized (or transition-state) geometry |
| `<job>_summary.txt` | the stage's settings and final energies |
| `<job>_profile.txt` | every distance and angle of the final geometry |
| `<job>_checkpoint.xyz` | latest optimization geometry (restart point) |
| `<job>.scan`, `<job>_scan_points.txt` | scan energies |
| `<job>_scan_eda.txt` | energy components of every scan point (`%scan_print eda`, v04.08) |
| `<job>_morse_fit_summary.txt`, `<job>_harmonic_fit_summary.txt` | fit results |
| `<job>_freq.txt`, `<job>_freq.molden` | frequencies and normal modes |
| `<job>_ts_freq.txt`, `<job>_irc.xyz`, `<job>_neb_path.xyz`, ... | transition-state, IRC and NEB results |
| `<job>_hf_electrons.molden`, `<job>_ccsd_electrons_natorb.molden`, ... | orbitals (`%molden`) |
| `<job>_hf_electron_density.cube`, ... | densities (`%cube`) |
| `<job>_hf_electron_density_map.svg`, `<job>_hf_esp_map.svg`, ... | maps (`%density_map`) |

Where to find the main numbers in `job.out`:
- the final energy of each stage: the `Energy Report` lines and the `[Energy Components]` blocks;
- for a positron stage, the `Electronic / positronic energy partition` table: HF, correlation
  and (T), each split into the electronic part (terms with only electrons and nuclei) and the positronic
  part (every term with a positron); the HF terms E_nuc, T_e, V_ne, V_ee and T_p, V_np, V_pp, V_ep below
  it, and the (T) terms by type (eee, eep, epp, ppp). Both parts use the orbitals of the whole complex,
  so the electronic part is not the energy of the bare molecule or anion. `%mp2_partition true` in a
  positron CCSD or CCSD(T) stage adds an MP2 row (a DF-MP2 on the same HF orbitals, not part of the
  Total);
- a warning is marked `[WARNING]`; read them all at least once for a new kind of input.

---

## 9. Common error messages

The wrapper checks the whole input before computing, and lists every problem at once.

| Message (short) | What to do |
|---|---|
| `charge ... and multiplicity ... do not fit these atoms` | fix `%charge` / `%mult`; a later stage without a geometry block keeps the charge of the stage before unless it sets its own |
| `... sets positron directives ... but has no sector on the '!' line` | add `POSITRON` (or `PROTON`) to the `!` line |
| `unrecognized word ... on the '!' line` | check the spelling (section 4) |
| `unrecognized directive line` | check the spelling of the `%` option |
| `decimal comma in the coordinates` | inputs use a decimal point: `1.60`, not `1,60` |
| `two atoms closer than 0.5 A` | usually a wrong Z-matrix angle or dihedral |
| `Z-matrix variable 'x' has no value` | add `x = <value>` inside the `* zmat` block |
| `%quantum_site ... can only replace a hydrogen` | give the number of an H atom |
| `%pos_mass: ... negatively charged` | only positive particles are possible; for muonium use `antimuon` |
| `DF gradient preflight requires a stable full-rank Cholesky factor` | the fitting set is numerically singular: recipe 10.6 |
| `fixed auxiliary shells cannot provide an admitted Cholesky fit` | the selected fit fell below its floor at a new geometry: recipe 10.6 |
| `MemoryError: combined_so_integrals` | a triplet pair in `CONV` needs terabytes: use `DF` (recipe 10.5) |
| `SCAN run type needs a scan definition` | add a `%scan` line or block |
| `[Notice] two-positron CONV CCSD stopped short ...` | nothing: the wrapper solves it again with a slightly looser (still very tight) limit and says whether that converged |
| `[WARNING] ... NOT converged` (during the run) | the SCF did not converge: check the geometry, charge and multiplicity |

---

## 10. Recipes

Each recipe below is a complete pattern. Replace the geometry, charge and bases with your own, and run
`--dry-run` first. In every case use one folder per job.

### 10.1 Positron binding energy of an anion

Two single points with the same basis sets: the anion with a positron and the anion alone.

```
! SP_ENERGY CCSD(T) POSITRON DF
%jobname f_pos
%basis aug-cc-pvtz
%pos_basis PSX-TZ
%frozen auto
* xyz -1 1
F 0 0 0
*
%next
! ELECTRONIC
%jobname f_alone
```

- The second stage keeps the geometry and settings and drops the positron.
- The binding energy is E(anion) - E(anion + e+), because a free positron has zero energy.
- Compare **binding energies, not total energies**, between methods: CCSD(T) has electron triples that other
  methods may lack, so a lower total energy doesn't mean stronger binding.
- If positronium can form, use the exact references Ps = -0.25 Ha and Ps- = -0.262005 Ha.

### 10.2 Optimize, get the exact-energy check, then frequencies

```
! OPT CCSD(T) POSITRON DF
%jobname opt
%basis aug-cc-pvtz
%pos_basis PSX-TZ
%frozen auto
%conv_check true
* xyz -2 1
F 0 0 0
H 0 0 2.5
*
%next
! FREQ
%jobname freq
%conv_check false
```

- `%conv_check true` belongs only in the stage whose geometry and energy you report. It does nothing in a
  `SCAN` stage. In v04.10 and older it also does nothing in an `SP_ENERGY` stage; from v04.11 it works there
  too (recipe 10.10).
- A DF-minus-exact difference of a few tenths of a mHa is normal. It is mostly the electron fitting error and
  largely cancels in binding energies.

### 10.3 Force constant, omega_e and omega_e x_e of a bond

Use two scans centred on the optimized distance. Each is its own job.

**Narrow harmonic scan**, for k and omega_e (here for an optimized R = 3.16 A, 7 points over 0.1 A):

```
! SCAN CCSD(T) POSITRON DF
%jobname harm
%basis aug-cc-pvtz
%pos_basis PSX-TZ
%frozen auto
%scan_fit harmonic
%scan bond 1 2 3.11 3.21 7
* xyz -2 1
H 0 0 0
F 0 0 3.16
*
```

**Morse scan**, for omega_e x_e only (about 11 points, within about +-1.5 A of the minimum):

```
! SCAN CCSD(T) POSITRON DF
%jobname morse
%basis aug-cc-pvtz
%pos_basis PSX-TZ
%frozen auto
%scan_fit morse
%scan bond 1 2 2.2 4.7 11
* xyz -2 1
H 0 0 0
F 0 0 3.16
*
```

- Take re and k from the harmonic scan, even when the Morse R^2 looks good. A Morse fit over several Angstrom
  constrains the curvature at the minimum much less.
- A Morse scan spread over a very wide range leaves too few points in the well. Heed the fit's warning
  (R^2 < 0.995, or fewer than 3 points in the well) and rescan narrower.
- Don't use the Morse De of a soft positron dimer unless the curve really flattens. Compute the binding energy
  from the fragments instead (recipe 10.4).
- `%conv_check` is ignored in scans. To test whether DF affects the curve, run `CONV` single points at the centre
  and both ends of the window and compare them with the DF points. If the difference is flat, the DF constants are
  fine.

### 10.4 Dissociation channels of a positronic dimer

For e+.[X-;Y-] and 2e+.[X-;Y-], compute everything at CCSD(T) with the same bases, each species at its own
equilibrium geometry:

| Species | `!` sector | Charge, multiplicity | Positrons |
|---|---|---|---|
| dimer | `POSITRON` | -2, 1 | 1 or 2 |
| PsX, PsY (e+.X-) | `POSITRON` | -1, 1 | 1 |
| X-, Y- | `ELECTRONIC` | -1, 1 | none |
| X, Y | `ELECTRONIC` | 0, atom's ground state | none |
| XY | `ELECTRONIC` | 0, 1 | none |
| XY- and XY+ | `ELECTRONIC` | -1 or +1, 2 | none |

B(channel) = E(dimer) - E(channel), so a negative value means the dimer is stable against that channel. The
dominant channel is the lower of E(X-) + E(PsY) and E(Y-) + E(PsX). Ps and Ps- aren't computed: use the exact
values from recipe 10.1. Ps- channels mix finite-basis and exact energies, so they can look unstable even when the
dominant channel is solidly bound.

### 10.5 Two positrons: singlet or triplet pair

```
! SP_ENERGY CCSD POSITRON DF
%jobname triplet
%n_pos 2
%pos_mult 3
%basis aug-cc-pvtz
%pos_basis PSX-TZ
%frozen auto
* xyz -2 1
F 0 0 0
F 0 0 3.3
*
```

- Triplet pairs run in the full spin-orbital space. `CONV` needs two arrays of nso^4 numbers, 17 TB at nso = 1012,
  and stops with `MemoryError: combined_so_integrals`. No machine setting fixes that, so use `DF`.
- Even in DF, triplet CCSD(T) is slow on large bases. Time a CCSD single point on the smallest useful basis before
  planning an optimization.
- To compare a triplet with a singlet, use the same integrals for both, so the DF error cancels.
- To reproduce a two-positron DF number from v04.08 or older, add `%pair_reference legacy`. Use that for
  comparison only; new results keep the default `scf`.

### 10.6 The fitting set is refused

If a DF gradient stops with `DF gradient preflight requires a stable full-rank Cholesky factor`, the electron-positron
fitting set is numerically singular. It has been seen on HOCN, FOCN, ClOCN, BrOCN and (CN)2 with aug-cc-pVTZ / PSX-TZ.
Add this to the stage:

```
%aux_conditioning {'policy': 'pivoted', 'minimum_rcond': 1e-12}
```

- The plain form, `%aux_conditioning pivoted`, has a floor of 1e-10 and can pass at the start, then stop at a later
  geometry with `fixed auxiliary shells cannot provide an admitted Cholesky fit`.
- The functions are chosen once, at the first geometry, and recorded in `<job>_stage<N>_aux_conditioning.json`. Keep
  that file with the restart files: a restart without it is refused.
- Changing the setting makes a different fitted model. Use a new job name and don't reuse old conditioning files or
  warm starts.
- Use `%conv_check true` to confirm the result, and use one setting throughout a comparison.
- Status: this setting has converged on one system so far (HOCN 1e+ CCSD, DF minus exact 0.29 mHa). The package
  author has not yet confirmed it for production.

### 10.7 Save time on a large molecule

- Put positron functions only where the positron goes: `%pos_basis PSX-TZ {1 2}`.
- Optimize first in a smaller basis, then continue in the larger one. Put `%conv_check true` only in the last stage:

```
! OPT CCSD POSITRON DF
%jobname opt_dz
%basis aug-cc-pvdz
%pos_basis PSX-DZ
%frozen auto
* xyz -2 1
H 0 0 0
F 0 0 3.2
*
%next
! OPT CCSD(T)
%jobname opt_tz
%basis aug-cc-pvtz
%pos_basis PSX-TZ
%conv_check true
```

- Use `%frozen auto`.
- Use numpy 2.4 or newer. Older numpy runs some one-positron contractions on a single thread.

### 10.8 Restart a job that stopped

Rerun the same input in the same folder with `--resume`:

```bash
python /path/to/newBRORSEN.v04.11.py job.inp --decimal-comma --resume
```

- Finished stages are skipped only if their settings, start geometry and the code are all unchanged. A new wrapper
  or library runs them again.
- An unfinished geomeTRIC or WOPT optimization restarts from `<job>_checkpoint.xyz`. ZOPT restarts from its history
  file.
- If you edit one stage, later stages that inherit from it run again.

### 10.9 Muonium in place of a hydrogen

Section 7.4: `%pos_mass antimuon`, `%quantum_site <H atom>`, `%pos_basis pb5g` (or larger), `POSITRON` on the `!`
line, and the molecule's ordinary charge.

### 10.10 Check the DF error of a single point (v04.11)

```
! SP_ENERGY CCSD(T) POSITRON DF
%jobname sp
%basis aug-cc-pvtz
%pos_basis PSX-TZ
%frozen auto
%conv_check true
* xyz -2 1
F 0 0 0
H 0 0 3.16
*
```

- The DF energy is computed first, then the exact (`CONV`) one at the same geometry. Both, and DF - CONV, are
  printed and written to `sp_conv_check.txt`.
- The `CONV` step is by far the most memory-hungry part. If it runs out of memory, the DF energy is already
  printed.
- With v04.10 or older, `%conv_check` is ignored here: write a second stage with `CONV` on the `!` line instead.
- Not available for MP2 with positrons (pyscf_neo_cc has no exact positron MP2).

### 10.11 Start an optimization from a cheaper one (v04.11)

**First: is a pre-optimization worth it?** It depends on how good your starting geometry is (benchmark of
2026-11-30, three positron dimers, CCSD(T) final level; details in MANUAL section 10):

| start | direct CCSD(T) ZOPT | after an MP2 pre-optimization |
|---|---|---|
| good (within ~0.1 A) | 6-9 energies | 6-8 (5-7 with the curvature handed over) |
| poor (0.7-0.9 A off) | 14-15 energies | 6-8 (5-7 with the curvature handed over) |

- **Good start** (the TZ result when you run QZ, the bond length of a similar system): skip the
  pre-optimization and optimize at the final level directly.
- **Poor start:** pre-optimize at **MP2** and hand the curvature on. It halves the CCSD(T) work, and the larger
  the system, the more it saves in time.
- **Never at HF:** HF minima of these dimers are 0.35-0.5 A too long, worse than a poor guess.
- **geomeTRIC** can stop up to 0.025 A short on these flat curves; prefer ZOPT when the bond length matters
  to 1e-3 A.

If you do run a cheaper optimization first, you can hand its curvature on, so the expensive one starts with
fewer energies.

**ZOPT: hand over the curvature** (`%zopt_curvature`):

```
! OPT MP2 POSITRON DF
%opt_engine zopt
%jobname pre
%basis aug-cc-pvtz
%pos_basis PSX-TZ
%frozen auto
* zmat -2 1
F
H 1 R
R = 3.10
*
%next
! OPT CCSD(T) POSITRON DF
%opt_engine zopt
%jobname main
%basis aug-cc-pvtz
%pos_basis PSX-TZ
%frozen auto
%zopt_curvature previous
%conv_check true
```

- `previous` takes the curvature of the last ZOPT stage in the same input. Both stages must optimize the same
  variable names (here `R`); the second stage has no geometry block, so it starts from the first one's result.
- The curvature only shapes the first steps. When the stage has converged, the minimum comes only from its
  own energies, so the result is the same as without the seed.
- Saving: about 1 energy of the expensive method for one variable, a few for two or three.
- **Across two separate jobs:** every ZOPT writes `<jobname>_zopt_curvature.json`. Copy it next to the second
  job and write `%zopt_curvature file:pre_zopt_curvature.json`.
- Not together with `%zopt_gradient_every`.

**geomeTRIC: hand over the Hessian** (`%opt_hessian`), for molecules with many variables:

```
! OPT HF POSITRON DF
%jobname pre
%basis aug-cc-pvdz
%pos_basis PSX-DZ
* xyz -1 1
N 0.00 0.00 0.14
H 0.00 0.80 -0.45
H 0.00 -0.80 -0.45
*
%next
! FREQ HF POSITRON DF
%jobname freq
%basis aug-cc-pvdz
%pos_basis PSX-DZ
%next
! OPT CCSD POSITRON DF
%jobname main
%basis aug-cc-pvtz
%pos_basis PSX-TZ
%opt_hessian previous
```

- The FREQ stage computes the Hessian at the cheaper minimum and writes `freq_hessian.txt`; `previous` passes
  it to geomeTRIC as its starting Hessian. `%opt_hessian file:freq_hessian.txt` does the same from another job.
- The Hessian must come from a **minimum**. One from a distorted geometry made a test slower (7 gradients
  against 5), and the wrapper prints a notice when it sees one.
- In a water test (HF minimum, then CCSD/aug-cc-pVTZ) it saved nothing (4 gradients either way): geomeTRIC's
  own guess is already good for small molecules. Expect a gain mainly for larger, floppy molecules, and weigh
  it against the FREQ stage's own cost.
- Not tested yet on a positron optimization (only on an electronic one).

### 10.12 More examples

`tests/inputs/` holds more than 500 small working inputs, sorted by topic (`masses/`, `cneo/`, `freq/`, `ts/`,
`density_maps/`, `units/`, ...). The first lines of each say what it does. Files marked `INVALID` show an input error
on purpose.

---

## 11. Changes included from Kurt Brorsen's wrapper

Kurt Brorsen sent a modified v04.05 with the 2026-10-08 library. v04.09 and later include all of its changes, merged with the
features added in v04.06 to v04.08. For you this means:

| Change | What you notice |
|---|---|
| Two-positron DF reference | The default is `scf`. Numbers differ from v04.08 (3.12 mHa in the F2 2e+ test). `%pair_reference legacy` reproduces old values |
| Fitting-set conditioning | `%aux_conditioning fixed` or `pivoted`, off by default (recipe 10.6) |
| Checks before correlation | Unsupported gradients and singular fitting sets stop early, with a `Pre-flight` message |
| Positron HF | Analytic forces, optimized with geomeTRIC. SCF recovery, also in scans |
| Frequencies | The library's numerical Hessians, and an analytic Hessian for one-positron `CONV` CCSD with the positron basis on one centre |
| Restart safety | Caches and `--resume` also check the code, the settings and the basis files |
| ESP and CHELPG | Use a declared density model, with the correct positron charge sign |
| Cholesky pair energies (2026-11-30 release, merged in v04.11) | `%cholesky`: exact two-positron energies with much less memory (section 7.3) |

The full list of patches is in `MANUAL.md`, last section.
