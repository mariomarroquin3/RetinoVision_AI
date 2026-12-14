# RetinoVision AI

Español · [English](README.md)

Aplicación web que clasifica la **retinopatía diabética** (5 etapas, 0–4) a partir de fotografías de fondo de
ojo y muestra *por qué* con mapas de calor Grad-CAM. Hecha para la competencia EUREKA (ciencias de la salud)
en El Salvador.

> **Demo académica, no es un dispositivo médico.** Los resultados nunca deben usarse para diagnóstico clínico.
> Cualquier hallazgo debe ser confirmado por un profesional de salud oftalmológica.

## Funciones

- **Clasificación explicable** — modelo EfficientNet-B3 de regresión ordinal con Grad-CAM sobre la última
  capa convolucional.
- **Abstención por incertidumbre** — si el puntaje del modelo cae muy cerca de un umbral de decisión (dos etapas vecinas
  igual de plausibles), nombra ambas etapas y recomienda acudir a un profesional en vez de mostrar una clase
  como si fuera confiable.
- **Explicación en lenguaje sencillo (RAG)** — recupera fragmentos de una base de conocimiento clínico local y
  redacta con un LLM vía [OpenRouter](https://openrouter.ai) (opcional). Sin clave de API, o si falla, usa una
  plantilla determinística: la función nunca se rompe.
- **Mapa de centros de atención** — directorio verificado de centros oftalmológicos (red pública del MINSAL
  en El Salvador, con fuentes en [`FUENTES.md`](FUENTES.md)) más búsqueda en vivo en OpenStreetMap, distancia
  al centro más cercano y compartir por WhatsApp.
- **Seguimiento** — reporte PDF imprimible, historial local con comparación de tendencia (solo en tu
  navegador), recordatorio de calendario (`.ics`) para el próximo control y reporte de "esto no parece
  correcto".

## Inicio rápido

Requiere Python 3.10+. El checkpoint del modelo (43 MB) ya viene en el repositorio.

```bash
git clone https://github.com/mariomarroquin3/streamlit_app_v2.git
cd streamlit_app_v2
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Abre <http://127.0.0.1:5000> y entra a **Clasificador** para subir una imagen (JPG/PNG).

> **PyTorch:** con GPU CUDA, instala antes la variante de `torch`/`torchvision` de
> <https://pytorch.org/get-started/locally/>. En CPU funciona sin cambios.

### Configuración

Copia `.env.example` a `.env`. Todo es opcional.

| Variable | Para qué sirve |
|---|---|
| `OPENROUTER_API_KEY` | Activa las explicaciones con LLM. Sin ella se usa una plantilla local. |
| `OPENROUTER_MODEL` | Modelo gratuito preferido; ante errores o límites se prueba una cadena de respaldo. |
| `FLASK_DEBUG=1` | Modo debug de Flask (apagado por defecto). |
| `HOST` / `PORT` | Dirección y puerto (por defecto `127.0.0.1` / `5000`). `HOST=0.0.0.0` abre la app en tu red local. |

### Producción

```bash
gunicorn -w 1 -b 0.0.0.0:8000 app:app
```

Cada worker carga su propia copia del modelo; usa `-w 1` en equipos con poca memoria. Los límites de tasa
por IP están en memoria; con varios workers conviene un backend compartido como Redis.

## Sobre el modelo

| | |
|---|---|
| Arquitectura | `tf_efficientnet_b3.ns_jft_in1k` vía [timm](https://github.com/huggingface/pytorch-image-models), una salida continua (regresión ordinal) |
| Regla de decisión | 4 umbrales, optimizados para maximizar QWK, convierten el puntaje en etapa 0–4 |
| Entrada | 512×512 — recorte adaptativo, normalización de iluminación Ben Graham, máscara circular, estadísticas ImageNet |
| Datos de entrenamiento | [EyePACS (Kaggle)](https://www.kaggle.com/c/diabetic-retinopathy-detection) |
| Métrica reportada | **QWK 0.7806** en validación, fold 0 (época 18) |

Qué significa ese número:

- Se midió en **un solo fold de validación**, no en un conjunto de test independiente, y los umbrales se
  ajustaron sobre ese mismo fold, por lo que probablemente es optimista. F1, AUC y accuracy **no** se
  reportan porque no se midieron.
- Los porcentajes por clase **no son probabilidades calibradas**: el modelo produce un solo puntaje y las
  barras son una aproximación visual basada en la distancia a los umbrales.
- Entrenado solo con imágenes de EyePACS. En dos conjuntos públicos externos (no usados para entrenar ni ajustar)
  alcanzó QWK 0.86 (IDRiD, n=455) y 0.80 (APTOS 2019, muestra balanceada de 500), con sensibilidad para
  retinopatía referible de 0.93–0.98. Ver [Validación externa](#validación-externa).
- **No es fiable en las etapas intermedias**: *leve* y *moderada* suelen predecirse como una etapa más
  severa, así que la app tiende a sobrestimar la severidad. Toma la etapa como una orientación de tamizaje, no como diagnóstico.
- La frontera más difícil es *sin retinopatía* vs. *leve*.

### Validación externa

Umbrales sin tocar, un solo pase, IC 95 % por bootstrap. "Referible" = moderada o peor.

| Conjunto | QWK (IC 95 %) | Sensibilidad referible | Especificidad referible | AUC |
|---|---|---|---|---|
| IDRiD (455 imágenes) | 0.862 (0.833–0.886) | 0.928 | 0.914 | 0.982 |
| APTOS 2019 (500 imágenes, 100 por grado) | 0.803 (0.765–0.834) | 0.977 | 0.625* | 0.934 |

\* La especificidad es baja porque la muestra está balanceada; reponderada a las frecuencias naturales de APTOS
es de ≈ 0.87 (sensibilidad ≈ 0.95). El recall de *leve* y *moderada* es solo 0.18–0.39. Detalles, salvedades y los
scripts para reproducirlo están en [`evaluation/`](evaluation/README.md) (en inglés). No es una validación clínica.

## API

| Ruta | Descripción |
|---|---|
| `POST /api/clasificar` | Imagen (multipart) → etapa, puntaje, barras por clase, imágenes Grad-CAM. 15/min por IP |
| `POST /api/explicar` | Explicación en lenguaje sencillo de un resultado (RAG). 10/min por IP |
| `POST /api/reportar` | Guarda un reporte de "esto no parece correcto" (solo metadatos, nunca la imagen). 5/min por IP |
| `GET /api/salud` | Estado del modelo |

Páginas: `/`, `/clasificador`, `/metricas`, `/acerca`, `/lugares-de-ayuda`.

## Pruebas

```bash
pip install -r requirements-dev.txt
pytest
```

## Privacidad

Las imágenes se procesan en memoria y no se guardan. El historial vive en el `localStorage` de tu navegador.
Los reportes de retroalimentación solo contienen metadatos numéricos y un comentario opcional.

## Licencia

[MIT](LICENSE). El dataset EyePACS tiene sus propios términos; consulta la página de la competencia en Kaggle.
