# OpenVINO IR & Raw `.bin` Viewer Tools

Zero-dependency, offline HTML visualization tools for OpenVINO IR (`.xml` / `.bin`) models supporting arbitrary data types (`nf4`, `f4e2m1`, `u2`, `u3`, `f8e8m0`, `f8e4m3`, `bf16`, etc.).

- `view_xml.py`: Interactive HTML graph visualizer for OpenVINO IR (`.xml`).
- `view_bin.py`: Exact-match single-Const raw `.bin` inspector (no dequantization / no secondary translation).

---

## 1. Visualize OpenVINO IR Graph (`view_xml.py`)

Generates a self-contained interactive HTML viewer supporting any data type:

- **Automatic Loop Folding**: Detects repeated indexed layers (e.g. `layers.0..27`) and collapses them into a single `LoopBlock (x28)` in the Main Graph with one `{i}` subgraph tab (double-click the pink `LoopBlock` to drill in).
- **Foldable Constant Paths (`+` button)**: Pure-constant weight/quantization subgraphs are folded behind a `+` toggle on each operator so the main activation backbone stays clean.
- **Semantic Module Clusters**: Automatically groups modules (`self_attn`, `mlp`, `input_layernorm`, etc.) into dashed cluster boxes.
- **Skip-Connection Side Routing**: Cross-layer residual/skip edges route smoothly along left/right outer gutters without crossing intermediate nodes.
- **Left Sidebar Display Toggles**: Live checkboxes for `Name`, `Shape`, and `Dtype` (stacked vertically on edges), plus click-to-expand node name popup and search-to-jump (`Enter`).

```bash
# Default (loop folding + constant folding enabled)
python3 view_xml.py nf4_matmul.xml

# Specify output path
python3 view_xml.py /path/to/openvino_model.xml -o model.html

# Filter subgraph around a keyword or disable folding
python3 view_xml.py /path/to/openvino_model.xml --filter layers.0. --hops 2 -o layer0.html
python3 view_xml.py /path/to/openvino_model.xml --no-fold-consts -o with_consts.html
python3 view_xml.py /path/to/openvino_model.xml --no-fold-loops -o unfolded.html
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-o, --output` | `<xml_base>.html` | Output HTML path |
| `--no-fold-consts` | `False` | Keep constant branches expanded in a right side lane |
| `--no-fold-loops` | `False` | Disable automatic loop folding |
| `--hide-consts` | `False` | Drop `Const` nodes completely |
| `--filter` | `None` | Keep only nodes within `--hops` of matching keyword |
| `--hops` | `2` | Neighborhood hops for `--filter` |

---

## 2. Inspect Raw `.bin` Data for a Single Const (`view_bin.py`)

Uses streaming XML parsing (`ET.iterparse`) and binary `seek()` so multi-GB `.bin` files open in milliseconds. Requires an **exact** `--name` match and displays pure raw values without dequantization or secondary LUT/float translation.

```bash
# Inspect first 4096 raw elements of an exact Const name (outputs <const_name>.html)
python3 view_bin.py nf4_matmul.xml --name weights_nf4

# Custom slice and output path
python3 view_bin.py nf4_matmul.xml \
  --name weights_nf4 --start 0 --count 1024 -o weights_nf4.html
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--name` | *(required)* | Exact `Const` layer name (strict match) |
| `--bin` | `<xml_base>.bin` | Path to `.bin` file |
| `--start` | `0` | Start element index |
| `--count` | `4096` | Max elements to render |
| `-o, --output` | `<const_name>.html` | Output HTML file path |

### Raw Hex Bytes → Raw Elements Mapping (Little-Endian)
- **4-bit (`nf4`, `f4e2m1`, `u4`, `i4`)**: 1 byte holds 2 elements — low 4 bits = even index (`b & 0x0F`), high 4 bits = odd index (`b >> 4`). Example: byte `0xa3` → `elem[0]=0x3`, `elem[1]=0xa`.
- **Sub-byte (`u1`, `u2`, `u3`)**: Contiguous LSB-first bitstream (`bit_pos = idx * bits`).
- **1-byte (`u8`, `i8`, `f8e4m3`, `f8e5m2`, `f8e8m0`)**: 1 byte = 1 element.
- **Multi-byte (`bf16`, `f16`, `f32`, `i32`, `i64`)**: Little-endian byte order (e.g. `bf16` bytes `80 3f` → `0x3f80`).
