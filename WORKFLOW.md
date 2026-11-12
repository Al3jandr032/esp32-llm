# Workflow: tiny LLMs útiles para una tarea específica

Para microcontroladores (ESP32-S3 y similares) y para computadoras personales.
La regla que ordena todo: **un modelo chico solo es útil si la tarea es estrecha y se puede medir.**
No se construye un "asistente pequeño"; se construye una función `entrada → salida` que resulta ser un LLM.

## 0. Elegir el nivel

| | Microcontrolador | Computadora personal |
|---|---|---|
| Hardware de referencia | ESP32-S3, 8 MB PSRAM | Laptop con 8–16 GB RAM, sin GPU |
| Tamaño del modelo | 0.2–5 M parámetros densos | 100 M – 4 B parámetros |
| Cómo se obtiene | Entrenar desde cero | Afinar (LoRA) un modelo preentrenado |
| Formato | int8 propio (Q8_0 de este repo) | GGUF Q4/Q8 con llama.cpp u Ollama |
| Contexto | 128–512 tokens | 2K–32K tokens |
| Sabe del mundo | No. Solo lo que vio en tus datos | Algo, y frágil |
| Tareas viables | Comando → acción, clasificar frases cortas, completar texto de un dominio cerrado, extraer 2–3 campos | Extracción a JSON, clasificación, resumen corto, enrutado, reescritura, Q&A sobre texto dado |
| Tareas no viables | Conversación, preguntas abiertas, razonamiento | Razonamiento largo, conocimiento factual confiable |

Regla de bolsillo para el ESP32-S3: cada token obliga a leer todos los pesos densos una vez, y la PSRAM entrega
unos 40 MB/s. Entonces **tok/s ≈ 40 / MB de pesos densos**. Sale de dos proyectos públicos (3.35 MB → 12 tok/s;
4.19 MB → 9.9 tok/s) y hay que confirmarla en tu placa.

Consecuencia de diseño: una fila de la tabla de embeddings se *consulta*, no se multiplica. Un vocabulario grande
cuesta flash pero casi no cuesta velocidad. Hay un proyecto que corre 28.9 M parámetros en este chip con solo
556 K densos, dejando las tablas en flash.

## 1. Escribir el contrato y el examen antes que nada

- Entrada y salida exactas, con 10 ejemplos escritos a mano. Si no puedes escribirlos, la tarea no está definida.
- Formato de salida cerrado siempre que se pueda: una etiqueta de una lista, o JSON con un esquema fijo.
- Presupuesto: MB de pesos, ms por respuesta, tokens máximos de entrada y salida.
- **Set de evaluación de 200–500 casos reales**, apartado desde el día uno y nunca usado para entrenar. Incluye los casos feos: faltas de ortografía, entradas fuera de dominio, ambigüedad.
- Una métrica automática: exactitud exacta, F1 por campo, % de JSON válido. "Se ve bien" no cuenta.

## 2. Línea base y techo

- **Línea base sin LLM**: regex, palabras clave, o un clasificador clásico. En un microcontrolador, si la salida es una etiqueta, un clasificador pequeño casi siempre gana a un LLM generativo en tamaño y velocidad.
- **Techo**: un modelo grande con un buen prompt sobre el set de evaluación. Si el grande saca 80 %, el chico no sacará 95 %.
- Solo sigue si hay hueco entre la línea base y el techo, y cerrar ese hueco vale el esfuerzo.

## 3. Datos

Casi siempre sintéticos, generados por un modelo grande que hace de maestro. Es la receta de TinyStories.

- Genera con **diversidad forzada**: en cada llamada sortea atributos (intención, tono, longitud, errores de tecleo, palabras obligatorias) en vez de pedir "dame 1000 ejemplos".
- Limita el vocabulario al del dominio. Menos palabras distintas = modelo más chico para la misma calidad.
- Cantidad orientativa: 10–50 K ejemplos para afinar en PC; 100 K – 2 M secuencias cortas para entrenar desde cero.
- Limpieza: quitar duplicados y casi duplicados, validar el formato de cada salida con código, descartar lo que no pase.
- Mezcla 5–10 % de entradas fuera de dominio con la salida "no sé / no aplica". Sin esto el modelo siempre inventa una respuesta.
- Revisa a mano 200 ejemplos al azar. Los errores del maestro se heredan.

## 4. Tokenizer (solo si entrenas desde cero)

- Entrena un BPE propio sobre tus datos, con vocabulario de 512 a 4096.
- En español, comprueba que acentos y `ñ` queden como tokens propios y no como bytes sueltos.
- Si la salida es un conjunto cerrado (acciones, campos), añade un token especial por cada una. Reduce la longitud de salida y hace trivial la decodificación restringida del paso 8.

## 5. Modelo

**Microcontrolador: desde cero, arquitectura llama2.c.**

| Tamaño | dim | capas | cabezas | hidden | Pesos int8 | tok/s estimado |
|---|---|---|---|---|---|---|
| ~260 K | 64 | 5 | 8 | 192 | ~0.3 MB | muy alto |
| ~1 M | 128 | 5 | 8 | 384 | ~1.1 MB | ~35 |
| ~3 M | 192 | 6 | 6 | 512 | ~3.4 MB | ~12 |

Restricciones de este motor, aprendidas al cuantizar stories260K: `dim` y `hidden_dim` **múltiplos de 64**
(así GS=64 y las escalas cuestan 6 % en vez de 25 %), y `seq_len` tan corto como la tarea permita, porque la
caché de atención vive en RAM. Diseña el modelo ya con esos números en vez de rellenar después.

**PC: afinar uno preentrenado.** Candidatos a evaluar, del más chico al más grande: SmolLM2-135M/360M,
Gemma 3 270M, Qwen3-0.6B, Qwen3-1.7B. Empieza por el más chico que supere tu línea base y sube solo si
la métrica lo exige. Revisa la licencia de cada uno antes de distribuir.

## 6. Entrenamiento

- **Desde cero**: `train.py` de llama2.c con tu dataset y tokenizer. Un modelo de 1–3 M entrena en horas en una sola GPU; una instancia spot basta. Guarda checkpoints, porque las spot se interrumpen.
- **Afinado en PC**: LoRA sobre el modelo base, 1–3 épocas, con el mismo formato de prompt que usarás en producción.
- Vigila la pérdida de validación y, sobre todo, **la métrica del paso 1** en cada checkpoint. La pérdida baja mucho después de que la métrica se estanca.
- Si el modelo chico se queda corto: primero más datos y mejores datos, después más parámetros. Destilar las probabilidades del maestro ayuda, pero es el último recurso.

## 7. Cuantizar y medir la pérdida

- Microcontrolador: `tools/quantize_q80.py` → int8 con escala por grupo.
- PC: convertir a GGUF y cuantizar. Q8 casi no pierde; Q4 reduce a la mitad y suele bastar; por debajo de 4 bits los modelos pequeños se degradan rápido.
- **Compara float vs cuantizado en el set de evaluación completo**, no en un prompt. `tools/compare.py` es el punto de partida.
- Si la cuantización posterior pierde más de 1–2 puntos de la métrica: entrena con cuantización simulada (QAT) o sube el tamaño de grupo/bits en las capas más sensibles (normalmente embeddings y la última capa).

## 8. Decodificación restringida

Es la mejora de confiabilidad más barata en modelos pequeños: no dejar que el modelo emita algo inválido.

- PC: gramáticas GBNF o JSON Schema en llama.cpp.
- Microcontrolador: en cada paso, poner a −∞ los logits de los tokens no permitidos. Con tokens especiales por acción (paso 4) es una máscara fija o un trie pequeño.
- Temperatura 0 para tareas de extracción y clasificación.
- Un umbral sobre la probabilidad del token elegido da un "no estoy seguro" gratis.

## 9. Evaluar en el dispositivo real

- Métrica de tarea, tok/s, latencia de extremo a extremo, pico de RAM, consumo si va a batería.
- La implementación en el chip no es bit a bit igual a la de la laptop. Corre al menos un subconjunto del set de evaluación en el hardware.
- Prueba de resistencia: cientos de inferencias seguidas, sin fugas de memoria ni reinicios.

## 10. Iterar sobre los errores

Clasifica los fallos del set de evaluación (fuera de dominio, formato, confusión entre dos clases, entrada larga),
genera datos nuevos **solo** para la categoría dominante, reentrena, vuelve al paso 7. Versiona juntos dataset,
tokenizer, checkpoint y resultados: un modelo sin su examen no se puede comparar con el siguiente.

## Ejemplo: "comando en español → acción" en el ESP32-S3

Sirve como segundo acto de la charla y reutiliza todo este repo.

1. **Contrato**: entrada, una frase de hasta 20 palabras ("prende la luz del cuarto porfa"). Salida, `<accion> <dispositivo> <lugar>` de listas cerradas, o `<nada>`.
2. **Línea base**: palabras clave. Fallará con sinónimos, negaciones ("no apagues") y faltas.
3. **Datos**: 200 K frases sintéticas con variación de registro, regionalismos mexicanos, errores de tecleo y 10 % fuera de dominio.
4. **Tokenizer**: BPE de 1024 + un token por acción, dispositivo y lugar.
5. **Modelo**: dim 64, 4 capas, hidden 192, seq_len 64 → unos 250 K parámetros, 0.3 MB en int8.
6. **Entrenar** con llama2.c, cuantizar con `quantize_q80.py`, añadir la máscara de tokens al firmware.
7. **Medir**: exactitud exacta en 500 frases reales escritas por personas, float vs int8, en la placa.

Qué esperar: respuesta en bastante menos de un segundo y un modelo que cabe varias veces en la flash.
Qué no esperar: que entienda algo que no se parezca a los datos de entrenamiento.

## Fuentes

- [llama2.c](https://github.com/karpathy/llama2.c) · [esp32-llm](https://github.com/doryiii/esp32-llm)
- [TinyStories (paper)](https://ar5iv.labs.arxiv.org/html/2305.07759)
- [esp32-ai-tinystories: 28.9 M parámetros, int4, 9.9 tok/s](https://huggingface.co/slvDev/esp32-ai-tinystories)
- [TinyStories en español (dataset, Apache-2.0)](https://huggingface.co/datasets/robrenaud/multilingual_tinystories/blob/main/README.md)
- [Modelos ligeros en 2026](https://www.premai.io/blog/best-lightweight-language-models-worth-running/)
