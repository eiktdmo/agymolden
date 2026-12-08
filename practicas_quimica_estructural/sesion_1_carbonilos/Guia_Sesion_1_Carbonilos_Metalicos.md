# Práctica Computacional — Sesión 1 (2 horas)
## Compuestos Organometálicos: Retrodonación $\pi$, Simetría y Espectroscopía IR en Carbonilos Metálicos Isoelectrónicos

**Asignatura:** Química Estructural (2015599) — Departamento de Química, UNAL Sede Bogotá  
**Herramientas:** `agymol` + `ORCA`  
**Nivel de teoría:** `BP86 / def2-SVP` con aproximación `RI (def2/J)` (rápido en computadores de aula y muy preciso para frecuencias $\nu(\text{C}\equiv\text{O})$).

---

## 1. Objetivos
1. Construir, optimizar y calcular el espectro vibracional (IR) de la serie isoelectrónica octaédrica ($O_h$, $d^6$, 18 electrones):
   $$[\text{V(CO)}_6]^- \quad \longrightarrow \quad \text{Cr(CO)}_6 \quad \longrightarrow \quad [\text{Mn(CO)}_6]^+$$
   y compararla con la molécula libre de **$\text{CO}$**.
2. Aplicar la **Teoría de Grupos** (grupo puntual $O_h$ y Tabla de Caracteres en `agymol`) para predecir cuántas bandas de estiramiento $\nu(\text{C}\equiv\text{O})$ son activas en IR y verificarlo con los modos normales calculados.
3. Analizar los **Orbitales Moleculares (TOM)** y las **cargas parciales** para observar directamente el mecanismo sinérgico **donación $\sigma$ ($\text{CO} \to \text{M}$) + retrodonación $\pi$ ($d_{\pi} \to \pi^*_{\text{CO}}$)**.

---

## 2. Fundamento Teórico Breve
En un complejo carbonílico octaédrico $[\text{M(CO)}_6]^q$ ($O_h$):
- El ligando $\text{CO}$ dona densidad electrónica desde su orbital $\sigma$ (centrado en C) hacia orbitales vacíos del metal.
- Simultáneamente, el metal dona densidad electrónica desde sus orbitales llenos **$t_{2g}$ ($d_{xy}, d_{xz}, d_{yz}$)** hacia los orbitales antienlazantes vacíos **$\pi^*_{\text{CO}}$** (**retrodonación $\pi$**).
- **Consecuencia medible:** A mayor retrodonación $\pi$:
  - El enlace **$\text{M}-\text{C}$** se fortalece y se **acorta**.
  - El enlace **$\text{C}\equiv\text{O}$** se debilita, se **alarga**, y su frecuencia de estiramiento **$\nu(\text{C}\equiv\text{O})$ disminuye** (desplazamiento hacia menor número de onda).
- **Predicción por Simetría ($O_h$):** Los 6 estiramientos $\text{C}-\text{O}$ generan la representación reducible:
  $$\Gamma_{\text{CO}} = A_{1g} + E_g + T_{1u}$$
  De estos, solo **$T_{1u}$** se transforma como $(x, y, z)$, por lo que únicamente **1 banda $\nu(\text{C}\equiv\text{O})$** es activa en el espectro **IR** (triplemente degenerada), mientras que $A_{1g}$ y $E_g$ son activas solo en **Raman** (regla de exclusión mutua por centro de inversión $i$).

---

## 3. Cronograma Sugerido (2 horas)
- **0:00 – 0:20:** Construcción de $\text{CO}$ y $\text{Cr(CO)}_6$ en `agymol` (o apertura de los archivos `.inp` en `inputs/`).
- **0:20 – 0:55:** Ejecución de cálculos `Opt Freq` en ORCA para los 4 sistemas (~20–60 s cada uno).
- **0:55 – 1:30:** Análisis en `agymol`: Simetría + Tabla de Caracteres, Espectro IR + animación de modos normales, Escalera de OM + visualización 3D de $t_{2g}$ y $\pi^*$.
- **1:30 – 2:00:** Llenado de tabla comparativa y discusión grupal.

---

## 4. Procedimiento Paso a Paso en `agymol`

### Parte A: Preparación y Ejecución de los Cálculos
Los archivos de entrada listos se encuentran en la carpeta `inputs/`:
- `01_CO.inp` (carga `0`, multiplicidad `1`)
- `02_V_CO6_anion.inp` (carga `-1`, multiplicidad `1`)
- `03_Cr_CO6.inp` (carga `0`, multiplicidad `1`)
- `04_Mn_CO6_cation.inp` (carga `+1`, multiplicidad `1`)

1. Abre `agymol` y carga `01_CO.inp` (o constrúyelo en el lienzo 3D).
2. Ve al menú **Calculations → Quick ORCA** (o abre el generador de entrada ORCA):
   - Verifica la línea de comandos: `! BP86 def2-SVP def2/J TightSCF Opt Freq`.
   - Verifica la **carga** y **multiplicidad** (`0 1` para $\text{CO}$ y $\text{Cr(CO)}_6$; `-1 1` para $[\text{V(CO)}_6]^-$; `1 1` para $[\text{Mn(CO)}_6]^+$).
   - Ejecuta el cálculo.
3. Repite el procedimiento para los tres complejos metálicos. *(Consejo: si trabajan en parejas, un estudiante puede correr $\text{CO}$ y $[\text{V(CO)}_6]^-$ mientras el otro corre $\text{Cr(CO)}_6$ y $[\text{Mn(CO)}_6]^+$).*

### Parte B: Geometría y Simetría
1. Abre cada archivo `.out` resultante en `agymol`.
2. Mide las distancias de enlace **$r(\text{M}-\text{C})$** y **$r(\text{C}-\text{O})$** (en Å) seleccionando dos átomos en el visor 3D (la distancia aparece en la barra de estado inferior).
3. Abre el panel de **Symmetry** (Simetría) y verifica que el grupo puntual detectado sea **$O_h$**.
4. Haz clic en **Character Table** (Tabla de Caracteres) para abrir la tabla de $O_h$ y confirmar qué representaciones irreducibles son activas en IR ($x, y, z$) y cuáles en Raman ($x^2, y^2, z^2, xy, xz, yz$).

### Parte C: Espectro Vibracional (IR)
1. Abre **Analyze → Vibrations** (Vibraciones).
2. Observa el espectro IR simulado en la región **1700 – 2250 $\text{cm}^{-1}$**:
   - ¿Cuántas bandas intensas de estiramiento $\text{C}\equiv\text{O}$ aparecen en IR?
   - Anima los modos normales en esa región y distingue el modo **IR-activo ($T_{1u}$)** de los modos **IR-inactivos ($A_{1g}$ y $E_g$)** (intensidad IR $\approx 0$).
3. Registra la frecuencia del modo $T_{1u}$ para cada complejo y compárala con el $\text{CO}$ libre.

### Parte D: Análisis de Orbitales Moleculares (TOM)
1. Abre **Analyze → Orbitals** (Orbitales) para $\text{Cr(CO)}_6$ (y opcionalmente para $[\text{V(CO)}_6]^-$ y $[\text{Mn(CO)}_6]^+$).
2. Observa la **Escalera de Energías de OM** (*MO Energy Ladder*):
   - Identifica los **3 orbitales HOMO degenerados** (simetría **$t_{2g}$**). Visualízalos en 3D: ¿qué combinación de orbitales atómicos ves? (Observa la interacción en fase entre los lóbulos $d$ del metal y los lóbulos $\pi^*$ del $\text{CO}$).
   - Identifica los orbitales **LUMO** ($\pi^*_{\text{CO}}$ / $e_g^*$) y anota la brecha energética **HOMO–LUMO** (en eV).
3. Revisa las **cargas parciales** (Mulliken / Loewdin) en el archivo `.out` (Output Viewer) para el átomo metálico M.

---

## 5. Tabla de Resultados

| Especie | Carga ($q$) | $r(\text{M}-\text{C})$ (Å) | $r(\text{C}-\text{O})$ (Å) | $\nu(\text{C}\equiv\text{O})$ IR ($T_{1u}$, $\text{cm}^{-1}$) | $\nu(\text{C}\equiv\text{O})$ $A_{1g}$ ($\text{cm}^{-1}$) | Brecha HOMO–LUMO (eV) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| $\text{CO}$ libre | $0$ | — | | | — | |
| $[\text{V(CO)}_6]^-$ | $-1$ | | | | | |
| $\text{Cr(CO)}_6$ | $0$ | | | | | |
| $[\text{Mn(CO)}_6]^+$ | $+1$ | | | | | |

---

## 6. Preguntas de Discusión
1. **Tendencia de retrodonación $\pi$:** Ordena los cuatro sistemas según su frecuencia $\nu(\text{C}\equiv\text{O})$ y según su distancia $r(\text{C}-\text{O})$. ¿Por qué $[\text{V(CO)}_6]^-$ presenta el mayor desplazamiento hacia menores números de onda y $[\text{Mn(CO)}_6]^+$ el menor?
2. **Relación $r(\text{M}-\text{C})$ vs. $r(\text{C}-\text{O})$:** ¿Cómo cambia la distancia $\text{M}-\text{C}$ a medida que aumenta la carga positiva del metal? Explica usando el concepto de enlace sinérgico $\sigma/\pi$.
3. **Teoría de Grupos e IR/Raman:** En la tabla de vibraciones de $\text{Cr(CO)}_6$ aparecen 6 frecuencias en la zona de estiramiento $\text{C}\equiv\text{O}$, pero en el espectro IR solo aparece **un pico**. Explica por qué usando la Tabla de Caracteres de $O_h$ y la regla de exclusión mutua.
4. **Diagrama de Orbitales Moleculares:** A partir de las isosuperficies 3D del HOMO ($t_{2g}$) en `agymol`, explica por qué los ligandos $\text{CO}$ son considerados ligandos **$\pi$-aceptores de campo fuerte** en la serie espectroquímica.
