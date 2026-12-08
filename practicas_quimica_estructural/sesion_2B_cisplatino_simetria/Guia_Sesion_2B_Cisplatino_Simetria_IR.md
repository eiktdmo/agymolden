# Práctica Computacional — Sesión 2B (2 horas)
## Isomería Geométrica, Teoría de Grupos y Espectroscopía IR: *cis*- vs. *trans*-$[\text{PtCl}_2(\text{NH}_3)_2]$ (Cisplatino y Transplatino)

**Asignatura:** Química Estructural (2015599) — Departamento de Química, UNAL Sede Bogotá  
**Herramientas:** `agymol` + `ORCA`  
**Nivel de teoría:** `BP86 / def2-SVP` con aproximación `RI (def2/J)` *(ORCA asigna automáticamente el potencial efectivo de core `def2-ECP` para el átomo pesado de $\text{Pt}$, logrando gran precisión en pocos segundos)*.

---

## 1. Objetivos
1. Optimizar y calcular el espectro vibracional (IR) de los dos isómeros planos cuadrados ($d^8$) de $[\text{PtCl}_2(\text{NH}_3)_2]$:
   - ***cis*-$[\text{PtCl}_2(\text{NH}_3)_2]$** (**Cisplatino**, fármaco anticancerígeno, simetría $C_{2v}$)
   - ***trans*-$[\text{PtCl}_2(\text{NH}_3)_2]$** (**Transplatino**, biológicamente inactivo, simetría $D_{2h}$ / $C_{2h}$ con centro de inversión $i$)
2. Usar la **Teoría de Grupos** y la **Tabla de Caracteres** en `agymol` para predecir el número de bandas de estiramiento **$\nu(\text{Pt}-\text{Cl})$** activas en IR para cada isómero y comprobar experimentalmente (vía simulación) cómo la espectroscopía IR distingue ambos isómeros.
3. Analizar los **Orbitales Moleculares** de un complejo plano cuadrado **$d^8$** (identificando el orbital vacío $d_{x^2-y^2}$ como LUMO) y comparar la estabilidad energética y el momento dipolar de ambos isómeros.

---

## 2. Fundamento Teórico Breve
Los complejos de $\text{Pt(II)}$ ($5d^8$) adoptan geometría **plana cuadrada** debido a la gran estabilización que produce el desdoblamiento de los orbitales $d$ (dejando el orbital antienlazante $d_{x^2-y^2}$ vacío).

¿Cómo distinguir en el laboratorio si sintetizamos el isómero *cis* o el *trans*? **Mediante espectroscopía IR y Teoría de Grupos:**
- **Isómero *cis* ($C_{2v}$, sin centro de inversión):** Los dos estiramientos $\text{Pt}-\text{Cl}$ se combinan en un modo simétrico ($A_1$) y uno antisimétrico ($B_1$/$B_2$). En $C_{2v}$, **ambas representaciones son activas en IR** $\Rightarrow$ se observan **2 bandas $\nu(\text{Pt}-\text{Cl})$** en la región de $280 - 360\ \text{cm}^{-1}$.
- **Isómero *trans* ($D_{2h}$ / $C_{2h}$, con centro de inversión $i$):** El estiramiento simétrico ($A_g$) es simétrico respecto a $i$ (no cambia el momento dipolar $\Rightarrow$ **inactivo en IR**, activo solo en Raman), mientras que el estiramiento antisimétrico ($B_{u}$) es **activo en IR** $\Rightarrow$ se observa solo **1 banda $\nu(\text{Pt}-\text{Cl})$** en IR (**regla de exclusión mutua**).

---

## 3. Cronograma Sugerido (2 horas)
- **0:00 – 0:20:** Construcción o carga de *cis*- y *trans*-$[\text{PtCl}_2(\text{NH}_3)_2]$ en `agymol`.
- **0:20 – 0:50:** Ejecución de `Opt Freq` en ORCA para ambos isómeros (~30–60 s cada uno).
- **0:50 – 1:30:** Análisis en `agymol`: Simetría + Tabla de Caracteres, Espectro IR en la zona $\text{Pt}-\text{Cl}$ (animación de modos simétrico y antisimétrico), Escalera de OM ($d^8$ plano cuadrado) y momento dipolar.
- **1:30 – 2:00:** Tabla comparativa y discusión grupal.

---

## 4. Procedimiento Paso a Paso en `agymol`

### Parte A: Ejecución de los Cálculos
Los archivos listos están en `inputs/`:
- `01_cis_PtCl2_NH3_2.inp` (carga `0`, multiplicidad `1`)
- `02_trans_PtCl2_NH3_2.inp` (carga `0`, multiplicidad `1`)

1. Abre `01_cis_PtCl2_NH3_2.inp` en `agymol` y ejecútalo en ORCA (**Calculations → Quick ORCA**).
2. Repite el proceso para `02_trans_PtCl2_NH3_2.inp`.

### Parte B: Energía Relativa, Geometría y Momento Dipolar
1. Abre los dos `.out` en el **Output Viewer** de `agymol`:
   - Anota la energía final (`FINAL SINGLE POINT ENERGY`, en $E_h$) de cada isómero y calcula la diferencia $\Delta E = (E_{\text{cis}} - E_{\text{trans}}) \times 627.51\ \text{kcal/mol}$. ¿Cuál es más estable en fase gaseosa y por qué?
   - Busca el **momento dipolar total** (`Magnitude (Debye)`). ¿Por qué el *trans* tiene $\mu \approx 0\ \text{D}$?
2. Mide en el visor 3D las distancias $r(\text{Pt}-\text{Cl})$ y $r(\text{Pt}-\text{N})$ y los ángulos $\angle(\text{Cl}-\text{Pt}-\text{Cl})$ y $\angle(\text{N}-\text{Pt}-\text{N})$.

### Parte C: Simetría y Espectroscopía IR ($\nu(\text{Pt}-\text{Cl})$)
1. Abre el panel **Symmetry** y la **Character Table** para cada isómero. Verifica la presencia del centro de inversión ($i$) en *trans* y su ausencia en *cis*.
2. Abre **Analyze → Vibrations**:
   - Concéntrate en la región de bajas frecuencias (**$250 - 380\ \text{cm}^{-1}$**), donde aparecen los estiramientos $\text{Pt}-\text{Cl}$.
   - Anima los dos modos de estiramiento $\text{Pt}-\text{Cl}$ (simétrico y antisimétrico) en **ambos isómeros**.
   - Anota la frecuencia ($\text{cm}^{-1}$) y la **intensidad IR** ($\text{km/mol}$) de cada modo.
   - Comprueba cuántas bandas $\nu(\text{Pt}-\text{Cl})$ son visibles en el espectro IR del *cis* frente al *trans*.

### Parte D: Orbitales Moleculares de un Complejo Plano Cuadrado $d^8$
1. Abre **Analyze → Orbitals** para el Cisplatino.
2. Inspecciona la **Escalera de OM** y visualiza en 3D:
   - El **LUMO**: confirma que corresponde al orbital antienlazante **$d_{x^2-y^2}$** (con sus 4 lóbulos apuntando hacia los ligandos $\text{Cl}$ y $\text{N}$).
   - Los orbitales ocupados justo debajo del HOMO: identifica el carácter **$d_{z^2}$** (perpendicular al plano molecular) y los orbitales $d_{xz}, d_{yz}, d_{xy}$.

---

## 5. Tabla de Resultados

| Propiedad | *cis*-$[\text{PtCl}_2(\text{NH}_3)_2]$ (Cisplatino) | *trans*-$[\text{PtCl}_2(\text{NH}_3)_2]$ (Transplatino) |
| :--- | :---: | :---: |
| Grupo puntual (esqueleto $\text{PtCl}_2\text{N}_2$) | $C_{2v}$ | $D_{2h}$ (o $C_{2h}$ con H) |
| Energía Final ($E_h$) | | |
| Momento dipolar $\mu$ (Debye) | | |
| $r(\text{Pt}-\text{Cl})$ (Å) | | |
| $r(\text{Pt}-\text{N})$ (Å) | | |
| $\nu_{\text{sim}}(\text{Pt}-\text{Cl})$ ($\text{cm}^{-1}$) / Intensidad IR | | |
| $\nu_{\text{asim}}(\text{Pt}-\text{Cl})$ ($\text{cm}^{-1}$) / Intensidad IR | | |
| Número de bandas $\nu(\text{Pt}-\text{Cl})$ activas en IR | | |

---

## 6. Preguntas de Discusión
1. **Identificación por IR y Teoría de Grupos:** Si recibieras una muestra desconocida de $[\text{PtCl}_2(\text{NH}_3)_2]$ y su espectro IR mostrara **una sola banda** alrededor de $330\ \text{cm}^{-1}$, ¿qué isómero tienes? Justifica usando la Tabla de Caracteres y la regla de exclusión mutua.
2. **Estabilidad *cis* vs. *trans*:** En fase gaseosa, ¿cuál isómero resultó de menor energía? ¿Por qué el *cis* tiene un momento dipolar alto y cómo influye esto en su solubilidad en agua (entorno biológico)?
3. **Estructura electrónica $d^8$:** Con base en las isosuperficies 3D de `agymol`, explica por qué el orbital $d_{x^2-y^2}$ es el LUMO de alta energía y por qué el Cisplatino es **diamagnético** (bajo espín).
4. **Conexión biológica (efecto *cis*):** El Cisplatino actúa uniéndose a dos bases guanina adyacentes del ADN tras perder sus dos ligandos $\text{Cl}^-$. Observando la geometría 3D en `agymol`, explica por qué el isómero *cis* puede formar ese puente intrahélice y el *trans* no.
