# Arquitectura y Optimizaciones — `llama.cpp-sm_75`

Este documento resume únicamente los cambios y parámetros verificados en el árbol fuente `llama-fork-v2/`.

## 1. Objetivo de compilación (`sm_75` / Turing)

El script `llama-fork-v2/build-sm75.sh` compila `llama-cli`, `llama-completion`, `llama-quantize` y `llama-server` en modo `Release` con soporte CUDA para Turing:

- Arquitectura: `-DCMAKE_CUDA_ARCHITECTURES=75` (`GGML_CUDA_CC_TURING = 750`).
- En `ggml/src/ggml-cuda/common.cuh` se habilita la ruta `TURING_MMA_AVAILABLE` / `turing_mma_available(cc)`, usada en *FlashAttention* (`fattn-mma-f16.cuh`) y kernels compatibles con Turing/Volta.
- Si `nvcc` no está presente en `PATH`, `build-sm75.sh` cae automáticamente a `-DGGML_CUDA=OFF`.

## 2. Caché de expertos MoE (`src/llama-moe-cache.cpp`)

El subsistema `llama-moe-cache.cpp` implementa un caché híbrido VRAM/RAM con listas LRU por clase de frecuencia (`ClassLRU`) y soporte para lectura desde mapeos `mmap` y subida por lotes a GPU.

Ajustes clave expuestos por entorno:

1. **`P61_VRAM_FLOOR_MIB` (por defecto `640`):**
   - Resta `floor_mib * 1024 * 1024` bytes del presupuesto `eff_size` disponible para ranuras (`slots`) del caché de expertos en GPU.
   - Permite bajar el margen reservado (por ejemplo a `128` o `256` MiB) cuando se quiere maximizar el número de expertos residentes en VRAM, o subirlo si se necesita más espacio para KV cache / contexto largo.

2. **`P61_MOE_MAX_BATCH`:**
   - Limita el `n_tokens` máximo para usar el caché de expertos.
   - En *batches* grandes (*prefill*), casi todos los expertos de una capa se activan y desalojarían a los expertos calientes de generación. Si `n_tokens > p61_max_batch`, la ruta se omite.

3. **`P61_MOE_PROFILE`:**
   - Cuando está definida, activa el registro `P61_MOE_PROFILE top N hot ...` para auditar qué expertos concentran las activaciones.

## 3. Poda relativa de expertos en decode (`src/llama-graph.cpp`)

El bloque añadido en la construcción del grafo MoE lee `P61_MOE_ROUTE`:

- **Condición de activación:** `p61_moe_route > 0.0f && n_expert_used > 1 && n_tokens == 1 && il > 0`.
- **Cálculo:** toma el peso mayor `w0` de los expertos seleccionados para el token, calcula `thresh = w0 * p61_moe_route` y construye una máscara binaria (`0`/`1`) sobre `weights`.
- **Efecto:** los expertos por debajo del umbral se enmascaran a `0.0` y su índice en `selected_experts` pasa a `-1` (sin renormalizar los pesos restantes), evitando trabajo innecesario de cómputo/transferencia en expertos marginales durante decodificación.

## 4. Kernel CUDA `getrows.cu`

El árbol `llama-fork-v2/` incluye además la versión ajustada de `ggml/src/ggml-cuda/getrows.cu` usada en la compilación del fork.

## 5. Licenciamiento

- Código base `llama.cpp`: licencia **MIT** (`llama-fork-v2/LICENSE`).
- Modificaciones, script `build-sm75.sh` y documentación del fork: licencia **Apache License 2.0** (`LICENSE` y `NOTICE`).
