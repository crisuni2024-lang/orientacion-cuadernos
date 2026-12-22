# Reproducción de la evaluación de orientación

El artículo describe la versión cc5db01. Los archivos de resultados están en [src/results](../src/results/). Para evitar sobrescribirlos, desde la raíz, con las dependencias instaladas, ejecutar en una copia local

```bash
cd src
python evaluar_dataset.py --script procesamiento_definitivo.py --force-regenerate --out resultados_locales
```

## Experimento

Las hojas p01–p16 aportan 64 vistas de desarrollo. Las p17–p24 aportan 32 de prueba. Cada giro horario q requiere una corrección de (360 − q) módulo 360. Una entrada de 90° requiere 270°. Separamos las fotos antes de rotarlas para evitar que una misma hoja figure en ambos grupos.

El programa detecta las esquinas y rectifica la perspectiva. Otsu separa tinta y fondo. El detector conserva el encabezado en una máscara y elimina líneas periódicas de otra. El análisis de tinta excluye el 4 % del borde. Para cada orientación suma el indicador de eje, el encabezado, la mitad de la asimetría vertical y un cuarto de la lateral. Si la ventaja sobre el segundo candidato no supera 0,2 o la tinta cubre menos del 0,2 %, se pide revisión.

## Cámara

Al abrir procesamiento_definitivo.py, verificar la configuración en pantalla. K alterna FINO y 4_VIAS. B selecciona Otsu o Sauvola. M activa o desactiva la supresión de cuadrícula. L cambia el tamaño y T cambia el umbral. Para comparar con el artículo usar 4_VIAS, Otsu, cuadrícula activa, 1200 y 0,2. El programa inicia con otros ajustes.

## Verificación

En test_predictions_full.csv, comparar r_forzado con r_true para contar 30 aciertos de 32. Filtrar aceptado=True y comparar r_aplicado con r_true para obtener 22 de 22. Las dos propuestas erróneas corresponden a p23 y p24 con entrada de 270°. Ambas quedaron para revisión. El video ilustra p17 con un giro digital de 90° y la salida real del algoritmo. Es una secuencia de imágenes procesadas, sin captura de cámara en vivo.

La mediana de 69,54 ms en latency_breakdown.csv abarca las 96 vistas a 1200 píxeles. La mediana de prueba del README se refiere únicamente a 32 vistas. Se excluyen captura y exportación. Las mediciones dependen del equipo.
