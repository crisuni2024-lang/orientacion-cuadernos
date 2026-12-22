# Recuperación de Orientación en Tiempo Real para Apuntes STEM

Sistema de visión por computador para detectar, rectificar por homografía y recuperar automáticamente la orientación ($0^\circ, 90^\circ, 180^\circ, 270^\circ$) de apuntes y tareas STEM escritas a mano en cuadernos cuadriculados. El pipeline opera en tiempo real con **abstención guiada por confianza** para evitar errores silenciosos.

## Artículo científico y documentación

- [Artículo IEEE final](docs/Articulo_IEEE.pdf)
- [Código fuente LaTeX](docs/latex/)
- [Metodología y reproducción experimental](docs/Experimentos.md)

## Características Principales

* **Localización y rectificación (`buscar_hoja` / `aplanar_hoja`):** Detecta el cuadrilátero de la página y aplica transformación homográfica eliminando fondos y espirales laterales.
* **Análisis de doble máscara y perfiles de proyección:** Evalúa pistas de eje de escritura, encabezados impresos (`detectar_encabezados` v2 con `minAreaRect` y cierre morfológico $3\times 3$) y asimetrías de densidad/márgenes.
* **Abstención segura (`tau`):** Rechaza automáticamente vistas con margen de confianza bajo y las deriva a revisión manual, minimizando la función de costo $J = 2E + R$.
* **Corrección de inclinación fina y mejora visual:** Ajuste residual (*deskew*) y preset `SUAVE` para exportación limpia tipo PDF.
* **Evaluación reproducible por capas:** `evaluar_dataset.py` integra 4 capas de verificación (`labels.csv`, integridad SHA-256 de `data/raw/`, consistencia de vistas rotadas y pruebas sintéticas de polaridad).

## Estructura del Repositorio

```text
orientacion-cuadernos/
├── .gitignore
├── README.md
├── requirements.txt
└── src/
    ├── procesamiento_definitivo.py   # Pipeline principal (en vivo y funciones núcleo)
    ├── evaluar_dataset.py            # Evaluador offline v4 + verificación por capas
    ├── data/
    │   ├── labels.csv                # Metadatos y partición (16 dev / 8 test)
    │   └── raw/                      # 24 fotografías originales (dev/ y test/ ignorados en Git)
    └── results/                      # Métricas, manifiestos y tablas exportadas
        ├── summary.json
        ├── test_predictions_full.csv
        ├── dev_grid_search.csv
        ├── dev_ablations.csv
        ├── dev_weight_sensitivity.csv
        ├── latency_breakdown.csv
        ├── quality_metrics.csv
        ├── raw_manifest.json
        └── diag_alerts.json
```

## Requisitos e Instalación

```bash
pip install -r requirements.txt
```

Entorno de referencia validado: Python `3.12`, OpenCV `5.0`, NumPy `2.5` sobre Windows 10.

## Uso y Reproducción

### 1. Ejecución en tiempo real
Desde la carpeta `src/`:

```bash
cd src
python procesamiento_definitivo.py
```

### 2. Verificación rápida de integridad (sin ejecutar toda la grilla)
```bash
cd src
python evaluar_dataset.py --script procesamiento_definitivo.py --force-regenerate --check-only --abort-on-alert
```

### 3. Evaluación experimental completa (`dev` y `test`)
Regenera las 96 vistas ($24 \times 4$ rotaciones: $64$ en `dev`, $32$ en `test`), congela la mejor configuración en `dev` y evalúa en `test`:

```bash
cd src
python evaluar_dataset.py --script procesamiento_definitivo.py --force-regenerate --out results
```

*Flag opcional:* `--header-v2` permite probar el detector de encabezados basado en `minAreaRect` en caso de usar una versión previa del módulo principal.

## Resumen de Resultados Experimentales

* **Configuración seleccionada en `dev` (64 vistas):** `otsu` + supresión de cuadrícula (`grid=True`) + $\tau = 0.2$ ($J = 2$, $E = 0$, $R = 2$, precisión forzada $98.4\%$).
* **Desempeño en `test` (32 vistas no vistas):**

| Métrica | Resultado |
| :--- | :---: |
| Detección de página (`buscar_hoja`) | **96/96 (100.0%)** |
| Precisión forzada (4 clases) | **93.8% (30/32)** |
| Precisión de eje de escritura | **93.8% (30/32)** |
| Cobertura automática ($A/N$) | **68.8% (22/32)** |
| Precisión en vistas aceptadas ($C/A$) | **100.0% (22/22)** |
| Errores silenciosos ($E$) | **0** |
| Vistas derivadas ($R$) | **10** |
| Costo operacional ($J = 2E + R$) | **10** (vs. $48$ baseline sin rotación) |

* **Calidad visual e inclinación fina (24 páginas):**
  * Error medio absoluto (*deskew* fino): **$0.367^\circ$**
  * Uniformidad de fondo (`bg_std` en canal $L$): **$3.035 \rightarrow 2.98$**
  * Nitidez Laplaciana: **$\times 2.55$**
  * Dominante cromática mediana: **$1.0 \rightarrow 0.0$**
* **Latencia en `test` (objetivo $< 100\text{ ms}$):**
  * Detección + homografía (`det_ms`): mediana **$19.78\text{ ms}$** (p95 **$28.32\text{ ms}$**)
  * Núcleo de orientación (`core_ms`): mediana **$48.02\text{ ms}$** (p95 **$52.06\text{ ms}$**)
  * Total *end-to-end* (`e2e_ms`): mediana **$67.72\text{ ms}$** (p95 **$75.78\text{ ms}$**)

## Notas para el Repositorio

Asegúrate de incluir en tu `.gitignore` los archivos temporales y las vistas generadas automáticamente:

```gitignore
__pycache__/
*.py[cod]
src/data/dev/
src/data/test/
```
