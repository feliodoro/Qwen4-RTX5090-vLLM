# Qwen4-35B-A3B en una RTX 5090 con vLLM — 3.189 tokens de salida por segundo con 40 peticiones

**QAR · Ensayo independiente · 7 de diciembre de 2026**

## Índice

1. [Resultados](#resultados)
2. [Presupuesto de VRAM](#presupuesto-de-vram)
3. [El salto en C18](#el-salto-en-c18)
4. [Admisión al límite](#admisión-al-límite)
5. [MTP y concurrencia](#mtp-y-concurrencia)
6. [Un millón de tokens](#un-millón-de-tokens)
7. [Calidad de las respuestas](#calidad-de-las-respuestas)
8. [Medición del rendimiento](#medición-del-rendimiento)
9. [Equipo y reproducción](#equipo-y-reproducción)

## Resultados

En una única RTX 5090 de 32 GB he medido **3.188,6 tokens/s durante la generación** y **3.175,6 tokens/s incluyendo espera y procesamiento de las entradas**. Las 40 peticiones convivieron durante la mayor parte del lote. Cada una recibió unos 83 tokens/s durante la generación. El servidor completó el ensayo sin interrupciones ni reutilización de prefijos.

El hallazgo más útil fue el efecto de la predicción de múltiples tokens (MTP). Con 22 peticiones simultáneas, MTP mejoró la velocidad. Al desactivarla, quedó memoria suficiente para atender más peticiones simultáneas y aumentó el contexto máximo individual. Utilicé la imagen oficial de desarrollo de vLLM para Qwen4 sin recompilar ni aplicar parches locales. La visión permaneció activada durante estas pruebas de texto.

**Elección práctica.** Usaría C22 con MTP=1 para conversación rápida, C22 sin MTP para documentos de un millón de tokens y C40 sin MTP para muchos usuarios con entradas cortas. C indica la concurrencia máxima configurada.

[↑ Índice](#índice)

## Presupuesto de VRAM

La **VRAM libre** es la que todavía puede asignar el controlador. La **memoria KV** contiene bloques que las peticiones se reparten. El **contexto máximo** limita la suma de entrada y salida de una petición. Los estados recurrentes GDN, el índice QSA y el redondeo a páginas influyen en cuántas secuencias caben. Dividir la capacidad anunciada entre usuarios puede sobreestimar mucho el contexto simultáneo.

### Por qué 5,49 GiB acabaron en 2,16 GiB

Con fracción 1,00 vLLM podía presupuestar los 31,4 GiB visibles para el motor. La caché extensible volvió a calcular el espacio después del calentamiento y de capturar los grafos CUDA. Los 5,49 GiB eran preliminares.

1. Quedaban 5,32 GiB libres y 0,03 GiB comprometidos para KV. El cálculo parte de 5,35 GiB.
2. El código de esta versión deja un margen de 1,36 GiB, el mayor entre 1 GiB y el 75 % del pico transitorio de 1,81 GiB.
3. Aparta además 1,81 GiB para activaciones temporales, el mayor entre ese pico y los 1,17 GiB de crecimiento de la reserva de PyTorch.
4. Quedan unos 2,18 GiB antes de ajustes y redondeo. El registro confirma 164 bloques y 2,16 GiB físicos. El margen absorbe fluctuaciones y las activaciones necesitan espacio durante el cálculo. El contexto puede llenar los bloques asignados. Crecer por sí solo no libera esos márgenes.

### Cómo llegamos a 0,97

Desactivamos la KV extensible y seleccionamos BF16 para el estado GDN. El bloque pasó de 2.112 a 1.088 tokens. Cambiaron tanto el presupuesto como el aprovechamiento de las páginas. Después ajustamos la fracción de VRAM disponible para vLLM. Cada fila representa un arranque.

|KV|Fracción|C máx.|MTP|GiB KV finales|Máx. por petición|
|---|---:|---:|---:|---:|---:|
|Ext|1,00|8|1|2,16|291.456|
|Fija|0,950|8|1|3,11|470.016|
|Fija|0,965|8|1|3,58|546.176|
|Fija|0,965|12|1|3,49|530.944|
|Fija|0,965|18|1|3,87|592.960|
|Fija|0,965|20|1|3,86|590.784|
|Fija|0,970|21|1|3,99|612.544|
|Fija|0,970|22|1|3,97|609.280|
|Fija|0,970|24|1|3,96|607.104|
|Fija|0,970|22|OFF|5,95|1.024.896|
|Fija|0,970|40|OFF|5,84|1.006.400|

La comparación más limpia es C8 con KV fija. Al subir de 0,950 a 0,965 ganamos 0,015 × 31,4 ≈ 0,47 GiB, justo el aumento observado. A 0,97 el presupuesto ronda 30,46 GiB. El 3 % restante queda fuera del objetivo y la VRAM libre real puede ser menor. **Bajar de 1 a 0,97 por sí solo no genera memoria.** Cambió la política de cálculo.

Reducir el batch de 4.096 a 2.048 con C8 y 0,95 añadió solo 11.968 tokens de contexto. En ocho peticiones de 50K el tiempo medio hasta el primer token (TTFT) pasó de 10,08 a 12,69 s, con distinta planificación. Conservamos 4.096. La visión siguió activa y el índice QSA en FP8.

[↑ Índice](#índice)

## El salto en C18

**De C12 a C18 ganamos 62.016 tokens de contexto con MTP=1 y la misma fracción de VRAM.** La concurrencia máxima limita las secuencias activas. También influye en los tamaños de lote que vLLM prepara para CUDA Graphs.

|Arranque a 0,965|C8|C12|C18|
|---|---:|---:|---:|
|Tamaños de captura / máximo|7 · 32|9 · 48|13 · 72|
|Estimación de grafos (GiB)|0,81|0,90|0,52|
|Pico informado, incluye estimación (GiB)|2,62|2,72|2,33|
|Captura final medida (GiB)|0,75|0,79|0,40|
|Memoria KV (GiB)|3,58|3,49|3,87|

La estimación se obtiene de la equivalencia que imprime vLLM. En C18, (0,9650 − 0,9484) × 31,4 ≈ 0,52 GiB. El código de gpu_worker.py incluye esa estimación en peak_activation_memory. Al descontarla queda un pico transitorio casi constante de 1,81–1,82 GiB. Sumar otra vez los grafos duplicaría el gasto.

La reducción estimada de 0,38 GiB entre C12 y C18 coincide con lo ganado por la KV. La captura final también bajó 0,39 GiB. Ambos arranques capturaron FULL y PIECEWISE. Una posible explicación es que cambie la reutilización de buffers entre tamaños de captura. Para identificar el mecanismo habría que fijar los tamaños y comparar las asignaciones. El registro demuestra el ahorro, pero no identifica su causa interna.

Con C18 y 0,965 completamos una petición de 568.832 tokens de entrada y 4.096 de salida. Con 0,97 y C21–C24 el límite anunciado superó los 600.000. El máximo observado al arrancar con MTP=1 fue C21. El umbral exacto del salto entre C12 y C18 sigue sin determinar.

[↑ Índice](#índice)

## Admisión al límite

**Watermark 0,05** pide al planificador que deje margen equivalente al 5 % de los bloques KV al admitir otra petición. Las peticiones activas pueden crecer por encima del 95 %. La memoria física asignada y el límite individual permanecen iguales. Una preempción interrumpe una petición y puede obligar a repetir trabajo. Comparamos el ajuste automático con el margen explícito, sin presuponer el valor interno de auto.

|C máx.|Carga|Margen|RUN máx.|Interrupciones|TTFT (s)|Servicio (tok/s)|
|---|---:|---:|---:|---:|---:|---:|
|8|2 × 250K|auto|2|0|13,62|243,2|
|8|2 × 250K|0,05|2|0|13,57|240,6|
|8|2 × 264K|auto|2|2|26,65|139,0|
|8|2 × 264K|0,05|1|0|21,27|170,2|
|18|2 × 264K|0,05|2|0|14,41|226,5|
|18|2 × 270K|0,05|2|0|14,76|228,7|
|18|2 × 280K|0,05|1|0|22,84|165,3|

Con MTP=1, fracción 0,965 y salida solicitada de 4.096, C8 conservó el paralelismo a 250K. A 264K, esperar turno mejoró el servicio un 22 % frente a sufrir dos interrupciones. Con C18 esas mismas dos peticiones ya convivieron. Mantendría 0,05 como compromiso. En C8 × 50K aún se produjo una interrupción. El margen reduce el riesgo sin garantizar cero interrupciones.

[↑ Índice](#índice)

## MTP y concurrencia

| Concurrencia máxima / peticiones enviadas | MTP | Memoria KV | Contexto máximo al arrancar | Generación agregada en tok/s | tok/s por petición |
|---|---:|---:|---:|---:|---:|
| 22 / 22 | 1 | 3,97 GiB | 609.280 | ≈2.622 | 130 |
| 22 / 22 | Desactivado | 5,95 GiB | 1.024.896 | 2.198,4 | 103 |
| 40 / 40 | Desactivado | 5,84 GiB | 1.006.400 | 3.188,6 | 83 |

Cada fila corresponde a un lote con 3.584 tokens de entrada y 4.096 de salida solicitados por petición. A igual concurrencia, desactivar MTP amplió un 68 % el contexto y redujo un 16 % la generación agregada. Al subir de 22 a 40 peticiones sin MTP, la generación agregada aumentó un 45 %. Para uso interactivo conservaría la opción de activar MTP cuando sea prioritaria la velocidad individual.

En un modelo denso cada token atraviesa las mismas matrices de las capas densas. MTP puede amortizar su lectura al verificar varios tokens juntos. En este MoE cada token activa una selección de expertos y las peticiones pueden elegir expertos distintos. El beneficio depende también de la aceptación y del tamaño de lote. Aquí MTP sigue siendo útil para acelerar cada respuesta. Al apagarlo recuperamos **1,98 GiB** para KV y aumentó también la capacidad anunciada por GiB. El ahorro total incluye efectos de planificación y estructuras auxiliares. Estos ensayos no permiten atribuirlo íntegramente a los pesos MTP ni generalizar a todos los MoE.

[↑ Índice](#índice)

## Un millón de tokens

Con MTP desactivado y la concurrencia máxima configurada en **22**, envié **una petición con 1.019.392 tokens de entrada**. El cliente registró 4.095 tokens de salida. El primer token llegó a los 43,07 segundos. La generación alcanzó 185,7 tok/s y la petición terminó en 65,13 segundos. La ocupación KV llegó al 99 %, sin interrupciones ni reutilización de prefijos.

Este ensayo acredita la capacidad de procesar esa longitud. Quedan pendientes las pruebas de recuperación de información a esa escala y las de calidad visual. En el ensayo de 40 peticiones se utilizaron entradas cortas y todas compartieron la memoria KV.

También procesamos cuatro entradas simultáneas de 200.192 tokens con C22 sin MTP. El lote alcanzó 359,9 tok/s de generación, con un pico KV del 84 % y cero preempciones.

[↑ Índice](#índice)

## Calidad de las respuestas

**Cinco evaluaciones independientes de calidad.** Una respuesta por pregunta, sin ejemplos, semilla 42. Temperatura 1,0, top_p 0,95, top_k 20, min_p 0, penalización de presencia 0 y de repetición 1. Los perfiles y límites de salida varían. Cada nota corresponde a su propia prueba.

|Prueba|Resultado|Recuento|Cortes|Perfil|Límite de salida|
|---|---:|---:|---:|---:|---:|
|AIME 2026 · exact match|**96,67%**|29/30|0|Servidor|124.928|
|MMLU-Redux 2,0 · exact match|**93,26%**|4.971/5.330|0|high|126.976|
|LiveCodeBench v6 · pass@1|**72,00%**|126/175|22|Servidor|129.024|
|RULER MultiValue · 32K|**99,85%**|499/500*|0|high|126.976|
|SuperGPQA · accuracy|**70,27%**|†|42†|Servidor|129.024|

- **AIME 2026.** El motor nativo evaluó los 30 problemas sin respuestas vacías. El único error consumió 120.194 tokens. La corrección del método de evaluación permitió superar los cortes prematuros de la tarea anterior.
- **MMLU-Redux y RULER.** Usamos lm-eval 0.4.13. En RULER (*) la métrica de la tarea es 99,85 %. El panel registra por separado 499/500 en su recuento binario (99,8 %). La prueba cubre 32K.
- **LiveCodeBench.** El motor nativo obtuvo 100 % en fáciles, 82,69 % en intermedios y 50 % en difíciles. Conservamos en el denominador las 22 respuestas vacías. El informe registra también 22 cortes por longitud.
- **SuperGPQA (†).** El resumen muestra 18.642/26.529 y el detalle 7.907/11.252. Ambos redondean a 70,27 %. Los 42 cortes corresponden al segundo denominador. Hasta conciliar ambos recuentos, la nota es provisional y la cobertura completa queda pendiente de confirmar.

Las pruebas abarcan distintas configuraciones. El panel registró actividad MTP en cuatro de ellas y N/D en AIME. Una sola pasada no mide estabilidad. Para cuantificar una pérdida de precisión por NVFP4 haría falta una referencia emparejada. Tampoco extrapolamos la recuperación de RULER a un millón de tokens.

[↑ Índice](#índice)

## Medición del rendimiento

El cliente contabilizó 143.360 tokens de entrada y **163.779 tokens de salida**. De las 40 respuestas, 15 alcanzaron exactamente 4.096 tokens. La mayor desviación fue de 18 tokens. Para calcular las velocidades utilicé el recuento del cliente. El contador del servidor aumentó en 163.845 tokens durante un intervalo más amplio que incluía sondas.

| Indicador del lote de 40 peticiones | Resultado |
|---|---:|
| Desde el primer token recibido hasta el final de la última petición | 51,36 s |
| Desde el inicio de la primera petición hasta el final de la última | 51,57 s |
| Tiempo medio y máximo hasta el primer token | 2,27 y 4,30 s |
| Tiempo medio por petición | 51,41 s |
| Velocidad individual y dispersión entre peticiones | 83 ± 2 tok/s |
| Concurrencia media durante la generación | 38,27 |
| Ocupación máxima observada de la KV Cache | 94 % |
| Potencia media y máxima de la GPU durante unos 50 s | 411 y 568 W |

Dividí la salida total por cada intervalo global utilizando las marcas temporales sin redondear del JSONL. El recuento incluye los tokens de razonamiento que contabiliza el cliente. Las cifras corresponden a un lote cerrado. La variabilidad entre repeticiones queda pendiente de medir.

[↑ Índice](#índice)

## Equipo y reproducción

- Una GeForce RTX 5090 de 32 GB, SM120. Intel Core Ultra 7, 64 GB DDR5, Ubuntu 24.04 y controlador NVIDIA 610.57.04.
- [Qwen4-35B-A3B-NVFP4 de Local Inference Lab](https://huggingface.co/local-inference-lab/Qwen4-35B-A3B-NVFP4). Precisión mixta ModelOpt, expertos en NVFP4 y proyecciones de atención en MXFP8. Engram en RAM, con descarga a CPU activada y descarga a disco desactivada según el registro.
- Imagen oficial de Docker identificada por su digest. vLLM `0.1.dev26393+gf247de72b`, PyTorch `2.14.0+cu132`, CUDA 13.2, Transformers 5.24.1 y Python 3.14.10. CUDA Graphs y ajuste automático de FlashInfer activados.
- Cliente local llama-benchy con medición de eventos del selector QAR V91. Los comandos reconstruyen la carga. Queda por confirmar la revisión exacta de los pesos, la huella del corpus y la revisión del cliente de este ensayo.

Define la ruta local del modelo en ambas terminales. Revisa su código antes de autorizar su ejecución. El servidor utiliza los archivos locales. Reduce la fracción de VRAM si otros procesos comparten la tarjeta y comprueba el contexto efectivo al arrancar.

```bash
export MODEL="$HOME/Modelos/Qwen4-35B-A3B-NVFP4-LIL"
mkdir -p "$HOME/.cache/vllm-qwen4"
docker run --rm --name qwen4-qar --gpus device=0 --ipc=host \
  --ulimit memlock=-1:-1 -p 127.0.0.1:8000:8000 \
  -v "$MODEL:/model:ro" -v "$HOME/.cache/vllm-qwen4:/root/.cache/vllm" \
  -e HF_HUB_OFFLINE=1 -e HF_HUB_DISABLE_TELEMETRY=1 \
  -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1 -e VLLM_USE_RUST_FRONTEND=1 \
  vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286 \
  /model --served-model-name Qwen4-35B-A3B-NVFP4 \
  --host 0.0.0.0 --port 8000 --trust-remote-code \
  --quantization modelopt_mixed --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.97 --max-model-len auto \
  --max-num-seqs 40 --max-num-batched-tokens 4096 \
  --enable-prefix-caching --watermark 0.05 \
  --disable-extensible-kv-cache --mamba-ssm-cache-dtype bfloat16 \
  --kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8 \
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4
```

En la segunda terminal, utiliza una versión de llama-benchy compatible con las opciones indicadas y el tokenizador auxiliar del modelo. El servidor emplea su tokenizador nativo. Comprueba la entrada real de la API y la reutilización de prefijos antes de comparar velocidades.

```bash
export MODEL="$HOME/Modelos/Qwen4-35B-A3B-NVFP4-LIL"
python3 -m llama_benchy \
  --base-url http://127.0.0.1:8000/v1 \
  --model Qwen4-35B-A3B-NVFP4 --tokenizer "$MODEL/tokenizer-compat" \
  --pp 2048 --depth 1536 --tg 4096 --exact-tg --concurrency 40 \
  --no-warmup --skip-coherence --latency-mode generation --runs 1 \
  --exit-on-first-fail --no-results-on-fail \
  --emit-progress qar-c40.progress.jsonl --save-result qar-c40.md
```

Para reproducir el contexto largo, reinicia con `--max-num-seqs 22` y comprueba que el límite efectivo supera 1.023.488 tokens. Utiliza una petición, un corpus suficientemente largo y una profundidad de 1.017.344, manteniendo el componente de entrada de 2.048 tokens. Verifica la longitud real en la API.

Para el millón de tokens sustituye los valores del cliente por `--depth 1017344 --concurrency 1` y cambia los nombres de salida. Para el perfil interactivo de unos 600.000 tokens usa C22 y añade al servidor

```bash
--speculative-config '{"method":"mtp","num_speculative_tokens":1,"index_share_for_mtp_iteration":true}'
```

Fuentes primarias del análisis de memoria · QAR V91, JSONL, Docker EngineCore, `gpu_worker.py`, `extensible_kv_cache.py` · [vLLM KV manager](https://docs.vllm.ai/en/v0.33.0/api/vllm/v1/core/kv_cache_manager/).

¿Habéis observado un comportamiento parecido de MTP en SM120? Me interesan especialmente las mediciones con las mismas longitudes, la revisión del modelo, la asignación KV final y los dos intervalos de tiempo. También sería valioso conocer resultados de recuperación de información cerca del millón de tokens con KV NVFP4 y estado recurrente BF16.

[Guía oficial de ejecución](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B) · [Arquitectura y memoria KV](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b)

[↑ Índice](#índice)

