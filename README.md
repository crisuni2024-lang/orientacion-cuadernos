# Detección y Corrección de Orientación en Hojas de Cuaderno

## Problema
Al fotografiar hojas de cuaderno para entregar trabajos académicos, las imágenes suelen quedar giradas (de lado o invertidas). Este proyecto busca detectar y corregir automáticamente esa orientación sin leer texto ni fórmulas (sin OCR), usando pistas visuales como la cabecera del cuaderno, la distribución de la escritura y los espacios vacíos[cite: 1, 22].

## Objetivo de este avance
Construir el repositorio base del proyecto y demostrar un flujo inicial de carga y preprocesamiento de imágenes reales en Python y OpenCV (conversión a escala de grises y binarización), sin modificar las fotografías originales. La detección automática y corrección de giros quedan para la entrega final[cite: 1, 2, 22].

## Estructura del repositorio
```text
orientacion-cuadernos/
├── README.md              # Documentación del proyecto
├── requirements.txt       # Dependencias de Python
├── data/                  # Fotografías originales de las hojas
├── src/                   # Código fuente de preprocesamiento
└── output/                # Resultados generados (escala de grises y binarias)
```[cite: 3, 22]

## Origen de las imágenes
Las imágenes ubicadas en `data/` son 3 fotografías propias tomadas con cámara de teléfono móvil y recortadas manualmente sobre hojas cuadriculadas físicas de apuntes universitarios (autorizadas para este proyecto)[cite: 2, 22]:
- **Hoja 1:** Diagrama eléctrico dibujado a mano en lápiz grafito[cite: 18, 22].
- **Hoja 2:** Apuntes y fórmulas de transistores BJT[cite: 20, 22].
- **Hoja 3:** Apuntes y fórmulas de transistores JFET y MOSFET[cite: 16, 22].

## Instalación
1. Clonar el repositorio y entrar a la carpeta del proyecto:
   ```bash
   git clone [https://github.com/crisuni2024-lang/orientacion-cuadernos.git](https://github.com/crisuni2024-lang/orientacion-cuadernos.git)
   cd orientacion-cuadernos
   ```
2. Instalar las dependencias necesarias:
   ```bash
   pip install -r requirements.txt
   ```[cite: 3, 22]

## Ejecución
Con las fotografías guardadas dentro de la carpeta `data/`, ejecutar desde la raíz del proyecto:
```bash
python src/preprocesamiento.py
```
El script leerá cada imagen y guardará automáticamente sus versiones en escala de grises (`*_gris`) y binaria (`*_binaria`) dentro de la carpeta `output/`[cite: 3, 22].