# NF4 Model Generation, Visualization & Benchmark Tools

This directory and helper scripts provide a zero-dependency workflow for generating OpenVINO IR v11 NF4 models, visualizing OpenVINO IR graphs with arbitrary data types (including `nf4`, `f4e2m1`, `u2`, `u3`, `f8e8m0`, etc., which Netron does not support), and benchmarking them on the OpenVINO CPU plugin.

## Files

- `../gen_nf4_model.py`: Generates an OpenVINO IR v11 NF4 MatMul weights-decompression model (`.xml` + `.bin`) matching `matmul_weights_decompression.cpp` functional tests.
- `view_ov_ir.py`: Universal, offline, zero-dependency OpenVINO IR (`.xml`) interactive HTML visualizer with full node names.
- `nf4_matmul.xml` / `nf4_matmul.bin`: Sample 4096×4096 NF4 model (`group_size=128`, with bias).
- `nf4_matmul.html`: Generated interactive HTML graph of `nf4_matmul.xml`.

---

## 1. Generate an NF4 OpenVINO IR Model

```bash
# Default: IC=4096, OC=4096, group_size=128, with bias -> nf4_model/nf4_matmul.{xml,bin}
python3 gen_nf4_model.py

# Custom shape / group size / zero-point / no-bias
python3 gen_nf4_model.py \
  --ic 4096 --oc 11008 --group-size 64 \
  --with-zp --no-bias \
  --output nf4_model/nf4_mlp.xml
```

### Options (`gen_nf4_model.py`)
| Flag | Default | Description |
| :--- | :--- | :--- |
| `--ic` | `4096` | Input channels (`K`) |
| `--oc` | `4096` | Output channels (`N`) |
| `--group-size` | `128` | Group size along `K` (must divide `IC`) |
| `--with-zp` | `False` | Add group-wise `Subtract` zero points |
| `--no-bias` | `False` | Omit trailing `Add` bias |
| `--output` | `nf4_model/nf4_matmul.xml` | Output IR `.xml` path (`.bin` written alongside) |

---

## 2. Visualize Any OpenVINO IR Model (`view_ov_ir.py`)

Works on any OpenVINO IR `.xml` regardless of element type (`nf4`, `f4e2m1`, `u2`, `u3`, `f8e4m3`, `bf16`, etc.) and displays full node names without truncation.

```bash
# Interactive standalone HTML viewer (pan, zoom, search, click node to inspect attributes/dtypes/shapes)
python3 nf4_model/view_ov_ir.py nf4_model/nf4_matmul.xml

# Custom output path
python3 nf4_model/view_ov_ir.py nf4_model/nf4_matmul.xml -o nf4_model/graph.html

# Large LLM IR models: filter subgraph around a keyword or hide Const nodes
python3 nf4_model/view_ov_ir.py large_llm.xml --filter layers.0. --hops 2 -o layer0.html
python3 nf4_model/view_ov_ir.py large_llm.xml --hide-consts -o no_consts.html
```

---

## 3. Functional & Performance Analysis on CPU Plugin

### Run `benchmark_app`
```bash
# Decode (M=1) in BF16 with per-layer performance counters
openvino/bin/intel64/RelWithDebInfo/benchmark_app \
  -m nf4_model/nf4_matmul.xml -d CPU \
  -shape "[1,1,4096]" -hint latency -niter 100 \
  -infer_precision bf16 -pc

# Prefill (M=128) in FP32
openvino/bin/intel64/RelWithDebInfo/benchmark_app \
  -m nf4_model/nf4_matmul.xml -d CPU \
  -shape "[1,128,4096]" -hint latency -niter 50 \
  -infer_precision f32 -pc
```

### Verify oneDNN MatMul Dispatch
```bash
DNNL_VERBOSE=1 openvino/bin/intel64/RelWithDebInfo/benchmark_app \
  -m nf4_model/nf4_matmul.xml -d CPU \
  -shape "[1,1,4096]" -niter 1 -infer_precision f32
```

### Run Full CPU NF4 Functional Tests
```bash
openvino/bin/intel64/RelWithDebInfo/ov_cpu_func_tests \
  --gtest_filter="*MatmulWeightsDecompression*nf4*"
```
