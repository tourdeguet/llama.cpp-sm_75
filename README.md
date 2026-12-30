# llama.cpp-sm_75

[🇪🇸 Español](#-descripción) | [🇺🇸 English](#-overview)

> **Fork de [llama.cpp](https://github.com/ggml-org/llama.cpp) preparado para GPUs NVIDIA Turing (`sm_75` / Tesla T4) con caché MoE híbrido VRAM/RAM y poda relativa de expertos en decodificación.**

---

## 🇪🇸 Descripción

Este repositorio contiene el código fuente (`llama-fork-v2/`), script de compilación y documentación de **`llama.cpp-sm_75`**, orientado a GPUs NVIDIA **Turing (`sm_75`, p. ej. Tesla T4 16 GB en Colab/Kaggle)** y escenarios híbridos VRAM/RAM para modelos *Mixture-of-Experts* (MoE) y densos.

### Cambios respecto a `llama.cpp` base

| Archivo | Qué incorpora |
| :--- | :--- |
| [`llama-fork-v2/src/llama-moe-cache.cpp`](llama-fork-v2/src/llama-moe-cache.cpp) | Caché de expertos MoE por clases de frecuencia (`ClassLRU`), reserva configurable de VRAM (`P61_VRAM_FLOOR_MIB`), límite de *batch* (`P61_MOE_MAX_BATCH`) y perfilado de expertos calientes (`P61_MOE_PROFILE`). |
| [`llama-fork-v2/src/llama-graph.cpp`](llama-fork-v2/src/llama-graph.cpp) | Poda relativa de expertos en decodificación (`P61_MOE_ROUTE`, activa con `n_tokens == 1` e `il > 0`, sin renormalización). |
| [`llama-fork-v2/ggml/src/ggml-cuda/getrows.cu`](llama-fork-v2/ggml/src/ggml-cuda/getrows.cu) | Ajuste en el kernel CUDA de `get_rows` integrado en el fork. |
| [`llama-fork-v2/build-sm75.sh`](llama-fork-v2/build-sm75.sh) | Script de compilación en modo `Release` fijando `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75`. |

### Variables de entorno

| Variable | Valor por defecto | Descripción |
| :--- | :---: | :--- |
| `P61_VRAM_FLOOR_MIB` | `640` | VRAM mínima (MiB) que se reserva fuera del presupuesto del caché MoE. |
| `P61_MOE_ROUTE` | `0.0` (off) | Umbral relativo de poda de expertos en decode respecto al peso máximo (`w >= thresh * w0`), p. ej. `0.25`. |
| `P61_MOE_MAX_BATCH` | `max_batch` interno | Tamaño máximo de *batch* para el que se consulta/actualiza el caché de expertos. |
| `P61_MOE_PROFILE` | off | Cuando está definida, imprime el perfil de los expertos más frecuentes (*hot experts*). |

### Compilación (`sm_75`)

```bash
cd llama-fork-v2
chmod +x build-sm75.sh
./build-sm75.sh
```

El script genera `build/bin/` con `llama-cli`, `llama-completion`, `llama-quantize` y `llama-server` usando:
- `-DCMAKE_BUILD_TYPE=Release`
- `-DLLAMA_BUILD_TESTS=OFF`
- `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75` (cuando `nvcc` está disponible en `PATH`).

### Uso rápido

```bash
P61_VRAM_FLOOR_MIB=256 \
P61_MOE_ROUTE=0.25 \
./llama-fork-v2/build/bin/llama-cli \
  -m modelo.gguf \
  -ngl 99 \
  -c 4096 \
  -p "Explica brevemente cómo funciona el caché de expertos MoE."
```

### Documentación adicional
- [`docs/ARQUITECTURA_Y_OPTIMIZACIONES.md`](docs/ARQUITECTURA_Y_OPTIMIZACIONES.md)

---

## 🇺🇸 Overview

This repository provides the source tree (`llama-fork-v2/`), build script, and documentation for **`llama.cpp-sm_75`**, targeting NVIDIA **Turing (`sm_75`, e.g., Tesla T4 16 GB)** GPUs and VRAM/RAM hybrid *Mixture-of-Experts* (MoE) inference.

### Build (`sm_75`)

```bash
cd llama-fork-v2
chmod +x build-sm75.sh
./build-sm75.sh
```

### Key Runtime Environment Variables
- `P61_VRAM_FLOOR_MIB` (default `640`): Minimum VRAM (MiB) reserved outside the MoE expert cache budget.
- `P61_MOE_ROUTE` (default `0.0`): Relative expert pruning threshold during single-token decode (`n_tokens == 1`, `il > 0`, no renormalization).
- `P61_MOE_MAX_BATCH`: Maximum batch size allowed to hit/evict the MoE expert cache.
- `P61_MOE_PROFILE`: Logs top hot experts when set.

---

## Licencias / Licensing

- Las modificaciones, scripts y documentación propios de este fork se distribuyen bajo la licencia **Apache License 2.0** (ver [`LICENSE`](LICENSE) y [`NOTICE`](NOTICE)).
- El código base de `llama.cpp` dentro de `llama-fork-v2/` conserva su licencia original **MIT** (ver [`llama-fork-v2/LICENSE`](llama-fork-v2/LICENSE)).
