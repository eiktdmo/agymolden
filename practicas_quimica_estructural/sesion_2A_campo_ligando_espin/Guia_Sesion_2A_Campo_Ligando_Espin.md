# Práctica Computacional — Sesión 2A (2 horas)
## Teoría del Campo Ligando (TCL): Desdoblamiento $\Delta_o$, Serie Espectroquímica y Estados de Espín en Complejos de $\text{Fe(III)}$

**Asignatura:** Química Estructural (2015599) — Departamento de Química, UNAL Sede Bogotá  
**Herramientas:** `agymol` + `ORCA`  
**Nivel de teoría:** `B3LYP RIJCOSX / def2-SVP` + modelo de solvente continuo `CPCM(Water)` *(un funcional híbrido como B3LYP es esencial para describir correctamente las energías relativas entre alto y bajo espín, y CPCM estabiliza la carga $3-$ en disolución acuosa)*.

---

## 1. Objetivos
1. Optimizar y comparar los estados de **alto espín ($S = 5/2$, multiplicidad $= 6$, 5 electrones desapareados)** y **bajo espín ($S = 1/2$, multiplicidad $= 2$, 1 electrón desapareado)** de dos complejos octaédricos $d^5$ de $\text{Fe(III)}$:
   - **$[\text{FeF}_6]^{3-}$** (ligando $\text{F}^-$: campo débil, $\pi$-donador)
   - **$[\text{Fe(CN)}_6]^{3-}$** (ferricianuro, ligando $\text{CN}^-$: campo fuerte, $\pi$-aceptor)
2. Determinar computacionalmente cuál es el **estado basal** (menor energía) de cada complejo y calcular su momento magnético de solo espín $\mu_{\text{so}}$ (TEV/TCL).
3. Relacionar la población de los orbitales antienlazantes **$e_g^*$** con las **distancias de enlace $\text{Fe}-\text{L}$** y visualizar el desdoblamiento **$t_{2g}$ vs. $e_g^*$** ($\Delta_o$) en `agymol`.

---

## 2. Fundamento Teórico Breve
El ion $\text{Fe}^{3+}$ tiene configuración **$d^5$**. En un entorno octaédrico ($O_h$), los cinco orbitales $3d$ se desdoblan en:
- **$t_{2g}$** ($d_{xy}, d_{xz}, d_{yz}$): de menor energía (no enlazantes $\sigma$; interactúan por enlace $\pi$ con los ligandos).
- **$e_g^*$** ($d_{z^2}, d_{x^2-y^2}$): de mayor energía (**fuertemente antienlazantes $\sigma$**).

La competencia entre la energía de desdoblamiento **$\Delta_o$** y la energía de apareamiento electrónico **$P$** define el estado basal:
- **$\text{F}^-$ ($\pi$-donador, campo débil):** eleva la energía de $t_{2g}$, haciendo $\Delta_o$ pequeño ($\Delta_o < P$) $\Rightarrow$ configuración **$t_{2g}^3 e_g^{*2}$** (**Alto Espín**, $^6A_{1g}$, 5 electrones desapareados, $S = 5/2$, fuertemente paramagnético, $\mu_{\text{so}} = 5.92\ \mu_B$).
- **$\text{CN}^-$ ($\pi$-aceptor, campo fuerte):** estabiliza $t_{2g}$ por retrodonación $\pi$, haciendo $\Delta_o$ grande ($\Delta_o > P$) $\Rightarrow$ configuración **$t_{2g}^5 e_g^{*0}$** (**Bajo Espín**, 1 electrón desapareado, $S = 1/2$, débilmente paramagnético, $\mu_{\text{so}} = 1.73\ \mu_B$).

---

## 3. Cronograma Sugerido (2 horas)
- **0:00 – 0:20:** Introducción y revisión de los 4 archivos `.inp` en `inputs/`.
- **0:20 – 0:55:** Ejecución de las 4 optimizaciones en ORCA (`[FeF6]3-` HS/LS y `[Fe(CN)6]3-` LS/HS).
- **0:55 – 1:30:** Análisis en `agymol`: energías totales ($\Delta E_{\text{HS}-\text{LS}}$), distancias de enlace $\text{Fe}-\text{L}$, escalera de OM y orbitales $t_{2g} / e_g^*$.
- **1:30 – 2:00:** Tabla comparativa y discusión grupal.

---

## 4. Procedimiento Paso a Paso en `agymol`

### Parte A: Ejecución de los Cálculos
Los archivos listos están en `inputs/`:
1. `01_FeF6_3minus_HS.inp` — $[\text{FeF}_6]^{3-}$, carga `-3`, multiplicidad `6` (Alto Espín, $S=5/2$)
2. `02_FeF6_3minus_LS.inp` — $[\text{FeF}_6]^{3-}$, carga `-3`, multiplicidad `2` (Bajo Espín, $S=1/2$)
3. `03_FeCN6_3minus_LS.inp` — $[\text{Fe(CN)}_6]^{3-}$, carga `-3`, multiplicidad `2` (Bajo Espín, $S=1/2$)
4. `04_FeCN6_3minus_HS.inp` — $[\text{Fe(CN)}_6]^{3-}$, carga `-3`, multiplicidad `6` (Alto Espín, $S=5/2$)

1. Abre cada `.inp` en `agymol` y ejecútalo con ORCA (**Calculations → Quick ORCA**).
2. *(Consejo de trabajo en parejas: un estudiante corre los dos estados de $[\text{FeF}_6]^{3-}$ y el otro los dos estados de $[\text{Fe(CN)}_6]^{3-}$, y luego comparten resultados).*

### Parte B: Energías Relativas de Espín ($\Delta E_{\text{HS}-\text{LS}}$)
1. Abre cada archivo `.out` en el **Output Viewer** de `agymol` y busca la línea `FINAL SINGLE POINT ENERGY` al final de la optimización (en Hartrees, $E_h$).
2. Calcula la diferencia energética entre Alto Espín y Bajo Espín para cada complejo:
   $$\Delta E_{\text{HS}-\text{LS}} = \left(E_{\text{HS}} - E_{\text{LS}}\right) \times 627.51 \ \text{kcal/mol}$$
   - Si $\Delta E_{\text{HS}-\text{LS}} < 0$: el **Alto Espín** es más estable (estado basal).
   - Si $\Delta E_{\text{HS}-\text{LS}} > 0$: el **Bajo Espín** es más estable (estado basal).

### Parte C: Estructura y Longitudes de Enlace
1. Abre los `.out` optimizados en el visor 3D de `agymol`.
2. Mide las distancias de enlace **$r(\text{Fe}-\text{F})$** y **$r(\text{Fe}-\text{C})$** tanto en Alto Espín como en Bajo Espín.
   - ¿Qué ocurre con la distancia $\text{Fe}-\text{L}$ cuando el complejo pasa de Bajo Espín a Alto Espín?

### Parte D: Orbitales Moleculares ($t_{2g}$ vs. $e_g^*$)
1. Abre **Analyze → Orbitals** para $[\text{Fe(CN)}_6]^{3-}$ (Bajo Espín) y $[\text{FeF}_6]^{3-}$ (Alto Espín).
2. En la **Escalera de OM**, ubica los orbitales **$t_{2g}$** y **$e_g^*$** y visualízalos en 3D:
   - Observa cómo en $e_g^*$ ($d_{z^2}, d_{x^2-y^2}$) los lóbulos apuntan **directamente hacia los ligandos con fases opuestas** (carácter antienlazante $\sigma^*$).
   - Compara la separación energética entre $t_{2g}$ y $e_g^*$ en $[\text{FeF}_6]^{3-}$ frente a $[\text{Fe(CN)}_6]^{3-}$.

---

## 5. Tabla de Resultados

| Complejo | Estado de Espín | Multiplicidad ($2S+1$) | Energía Final ($E_h$) | $\Delta E_{\text{HS}-\text{LS}}$ (kcal/mol) | $r(\text{Fe}-\text{L})$ promedio (Å) | Estado Basal Predicho |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| $[\text{FeF}_6]^{3-}$ | Alto Espín (HS) | 6 | | | | |
| $[\text{FeF}_6]^{3-}$ | Bajo Espín (LS) | 2 | | | | |
| $[\text{Fe(CN)}_6]^{3-}$ | Bajo Espín (LS) | 2 | | | | |
| $[\text{Fe(CN)}_6]^{3-}$ | Alto Espín (HS) | 6 | | | | |

---

## 6. Preguntas de Discusión
1. **Estado basal y magnetismo:** ¿Coinciden tus resultados computacionales con los datos experimentales ($[\text{FeF}_6]^{3-}$ con 5 electrones desapareados, $\mu \approx 5.9\ \mu_B$, y $[\text{Fe(CN)}_6]^{3-}$ con 1 electrón desapareado, $\mu \approx 2.3\ \mu_B$)? Calcula el momento magnético de solo espín $\mu_{\text{so}} = \sqrt{n(n+2)}\ \mu_B$ para ambos estados basales.
2. **Acoplamiento estructura–electrónica:** ¿Por qué las distancias $\text{Fe}-\text{F}$ y $\text{Fe}-\text{C}$ son significativamente **más largas** en Alto Espín ($S=5/2$) que en Bajo Espín ($S=1/2$)? *(Pista: revisa la ocupación de los orbitales $e_g^*$ antienlazantes $\sigma^*$).*
3. **Serie espectroquímica (TCL):** A partir de los orbitales 3D en `agymol`, explica por qué $\text{F}^-$ ($\pi$-donador) produce un $\Delta_o$ pequeño mientras que $\text{CN}^-$ ($\pi$-aceptor) produce un $\Delta_o$ grande.
4. **Nivel de teoría (nota computacional):** ¿Por qué en esta práctica incluimos `CPCM(Water)` para complejos con carga $3-$ y usamos `B3LYP` en lugar de un funcional puro como `BP86`?
