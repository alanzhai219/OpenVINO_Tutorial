#!/usr/bin/env python3
"""Inspect raw data of a single Const tensor inside an OpenVINO IR (.xml + .bin)
and export a standalone HTML viewer without any dequantization or secondary translation.

Uses file seek() so multi-GB LLM .bin files open instantaneously.
Zero external dependencies (Python stdlib only).

Usage:
    python3 nf4_model/view_ov_bin.py nf4_model/nf4_matmul.xml --name weights_nf4
    python3 nf4_model/view_ov_bin.py nf4_model/nf4_matmul.xml --name weights_nf4 --start 0 --count 4096 -o weights_nf4.html
"""

import argparse
import html
import os
import re
import struct
import sys
import xml.etree.ElementTree as ET


STD_STRUCT = {
    "f32": ("<f", 4),
    "f64": ("<d", 8),
    "f16": ("<e", 2),
    "i64": ("<q", 8),
    "u64": ("<Q", 8),
    "i32": ("<i", 4),
    "u32": ("<I", 4),
    "i16": ("<h", 2),
    "u16": ("<H", 2),
    "i8": ("<b", 1),
    "u8": ("<B", 1),
    "boolean": ("<?", 1),
}

SUBBYTE_BITS = {
    "nf4": 4,
    "u4": 4,
    "i4": 4,
    "f4e2m1": 4,
    "u3": 3,
    "u2": 2,
    "u1": 1,
}


def find_const_exact(xml_path: str, const_name: str):
    """Find a Const layer by exact name match. Uses iterparse for low memory on large XMLs."""
    exact = None
    hints = []
    kw = const_name.lower()

    for _, elem in ET.iterparse(xml_path, events=("end",)):
        if elem.tag != "layer":
            continue
        if elem.attrib.get("type") == "Const":
            lname = elem.attrib.get("name", "")
            if lname == const_name:
                data_el = elem.find("data")
                d = data_el.attrib if data_el is not None else {}
                shape_str = d.get("shape", "")
                shape = [int(x) for x in shape_str.split(",") if x.strip()]
                num_elems = 1
                for dim in shape:
                    num_elems *= dim
                exact = {
                    "id": elem.attrib["id"],
                    "name": lname,
                    "element_type": d.get("element_type", "unknown"),
                    "shape": shape,
                    "num_elems": num_elems,
                    "offset": int(d.get("offset", "0")),
                    "size": int(d.get("size", "0")),
                }
                break
            if kw in lname.lower() and len(hints) < 10:
                hints.append(lname)
        elem.clear()

    return exact, hints


def read_raw_elements(f, info, start: int, count: int):
    """Read raw stored values (no dequantization / LUT translation) via seek()."""
    et = info["element_type"]
    off = info["offset"]
    sz = info["size"]
    total = info["num_elems"]

    if start >= total:
        return [], b"", off

    actual = min(count, total - start)

    if et in STD_STRUCT:
        fmt, item_sz = STD_STRUCT[et]
        byte_off = off + start * item_sz
        nbytes = min(actual * item_sz, max(0, off + sz - byte_off))
        actual = nbytes // item_sz
        f.seek(byte_off)
        raw = f.read(actual * item_sz)
        vals = [f"{v:.6g}" if isinstance(v, float) else str(v) for v in struct.unpack(f"<{actual}{fmt[1]}", raw)]
        return vals, raw, byte_off

    if et == "bf16":
        byte_off = off + start * 2
        nbytes = min(actual * 2, max(0, off + sz - byte_off))
        actual = nbytes // 2
        f.seek(byte_off)
        raw = f.read(actual * 2)
        u16s = struct.unpack(f"<{actual}H", raw)
        vals = [f"0x{u:04x}" for u in u16s]
        return vals, raw, byte_off

    if et in SUBBYTE_BITS:
        bits = SUBBYTE_BITS[et]
        mask = (1 << bits) - 1
        start_byte = (start * bits) // 8
        end_byte = ((start + actual) * bits + 7) // 8
        byte_off = off + start_byte
        nbytes = min(end_byte - start_byte, max(0, off + sz - byte_off))
        f.seek(byte_off)
        raw = f.read(max(0, nbytes))

        vals = []
        for idx in range(actual):
            bit_pos = (start + idx) * bits - start_byte * 8
            b_idx, b_rem = bit_pos // 8, bit_pos % 8
            if b_idx >= len(raw):
                break
            word = raw[b_idx]
            if b_rem + bits > 8 and (b_idx + 1) < len(raw):
                word |= raw[b_idx + 1] << 8
            code = (word >> b_rem) & mask
            if et == "i4":
                vals.append(str(code - 16 if (code & 0x8) else code))
            elif et in ("nf4", "f4e2m1"):
                vals.append(f"0x{code:x}")
            else:
                vals.append(str(code))
        return vals, raw, byte_off

    # Custom 8-bit formats (e.g. f8e4m3, f8e5m2, f8e8m0): raw hex byte
    byte_off = off + start
    nbytes = min(actual, max(0, off + sz - byte_off))
    f.seek(byte_off)
    raw = f.read(max(0, nbytes))
    return [f"0x{b:02x}" for b in raw], raw, byte_off


def flat_to_coord(idx: int, shape):
    if not shape:
        return "()"
    coords = [0] * len(shape)
    rem = idx
    for i in range(len(shape) - 1, -1, -1):
        coords[i] = rem % shape[i]
        rem //= shape[i]
    return "[" + ", ".join(str(c) for c in coords) + "]"


def generate_const_html(info, bin_path, start, vals, raw, byte_off, out_path):
    cols = 16
    shape = info["shape"]

    # Build element grid rows (16 elements per row)
    elem_rows = []
    for row_i in range(0, len(vals), cols):
        g_idx = start + row_i
        coord = flat_to_coord(g_idx, shape)
        cells = "".join(f"<td>{html.escape(v)}</td>" for v in vals[row_i : row_i + cols])
        elem_rows.append(
            f'<tr><th class="idx">{g_idx}</th><th class="coord">{html.escape(coord)}</th>{cells}</tr>'
        )
    col_headers = "".join(f"<th>+{c}</th>" for c in range(cols))

    # Build hex dump rows (16 bytes per row)
    hex_rows = []
    for i in range(0, len(raw), 16):
        chunk = raw[i : i + 16]
        hex_cells = "".join(f"<td>{b:02x}</td>" for b in chunk)
        hex_rows.append(f'<tr><th class="idx">0x{byte_off + i:08x}</th>{hex_cells}</tr>')
    hex_headers = "".join(f"<th>{c:02X}</th>" for c in range(16))

    end_idx = start + len(vals) - 1 if vals else start
    title_name = html.escape(info["name"])

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{title_name} ({html.escape(info["element_type"])}) - Raw Bin Viewer</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #f8fafc; color: #0f172a; }}
  header {{ background: #0f172a; color: #f8fafc; padding: 14px 20px; }}
  header h2 {{ margin: 0 0 8px 0; font-size: 16px; word-break: break-all; }}
  .meta {{ display: flex; flex-wrap: wrap; gap: 10px; font-size: 12px; color: #cbd5e1; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .badge {{ background: #1e293b; border: 1px solid #334155; padding: 3px 8px; border-radius: 5px; }}
  .badge strong {{ color: #38bdf8; }}
  nav {{ display: flex; align-items: center; gap: 8px; padding: 10px 20px; background: #ffffff; border-bottom: 1px solid #e2e8f0; position: sticky; top: 0; z-index: 10; }}
  .tab {{ padding: 6px 14px; border-radius: 6px; border: 1px solid #cbd5e1; background: #f8fafc; cursor: pointer; font-size: 13px; font-weight: 600; }}
  .tab.active {{ background: #0284c7; border-color: #0284c7; color: #ffffff; }}
  nav input {{ margin-left: auto; padding: 5px 10px; border: 1px solid #cbd5e1; border-radius: 6px; width: 220px; font-size: 12px; }}
  .wrap {{ padding: 16px 20px; overflow-x: auto; }}
  table {{ border-collapse: collapse; font-size: 12px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; background: #ffffff; box-shadow: 0 1px 3px rgba(0,0,0,0.06); }}
  th, td {{ border: 1px solid #e2e8f0; padding: 5px 8px; text-align: right; white-space: nowrap; }}
  thead th {{ background: #f1f5f9; color: #334155; position: sticky; top: 47px; }}
  th.idx {{ background: #f8fafc; color: #0284c7; text-align: right; }}
  th.coord {{ background: #f8fafc; color: #64748b; text-align: left; font-weight: 500; }}
  td.hit {{ background: #fef08a; font-weight: 700; }}
</style>
</head>
<body>
<header>
  <h2>{title_name}</h2>
  <div class="meta">
    <span class="badge">Layer: <strong>#{html.escape(info["id"])}</strong></span>
    <span class="badge">Type: <strong>{html.escape(info["element_type"])}</strong> (raw, no dequant)</span>
    <span class="badge">Shape: <strong>{html.escape(str(shape))}</strong> ({info["num_elems"]:,} elems)</span>
    <span class="badge">Bin Offset: <strong>{info["offset"]:,}</strong> (0x{info["offset"]:x})</span>
    <span class="badge">Size: <strong>{info["size"]:,} bytes</strong></span>
    <span class="badge">Showing: <strong>[{start:,} .. {end_idx:,}]</strong> ({len(vals):,} elems)</span>
  </div>
</header>
<nav>
  <button class="tab active" data-pane="pane-elems">Raw Elements ({html.escape(info["element_type"])})</button>
  <button class="tab" data-pane="pane-hex">Raw Hex Bytes ({len(raw):,} B)</button>
  <input id="filter" type="text" placeholder="Highlight value (e.g. 0xf, 0.04)..." />
</nav>
<div id="pane-elems" class="wrap">
  <table>
    <thead><tr><th>Index</th><th>Coord</th>{col_headers}</tr></thead>
    <tbody>{"".join(elem_rows)}</tbody>
  </table>
</div>
<div id="pane-hex" class="wrap" style="display:none">
  <table>
    <thead><tr><th>Bin Offset</th>{hex_headers}</tr></thead>
    <tbody>{"".join(hex_rows)}</tbody>
  </table>
</div>
<script>
document.querySelectorAll('.tab').forEach(btn => {{
  btn.addEventListener('click', () => {{
    document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById('pane-elems').style.display = btn.dataset.pane === 'pane-elems' ? '' : 'none';
    document.getElementById('pane-hex').style.display = btn.dataset.pane === 'pane-hex' ? '' : 'none';
  }});
}});
document.getElementById('filter').addEventListener('input', e => {{
  const q = e.target.value.trim().toLowerCase();
  document.querySelectorAll('tbody td').forEach(td => {{
    td.classList.toggle('hit', Boolean(q && td.textContent.toLowerCase().includes(q)));
  }});
}});
</script>
</body>
</html>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html_doc)
    print(f"Saved raw Const HTML: {out_path}")
    print(
        f"  Const: {info['name']} (#{info['id']}) | type={info['element_type']} | "
        f"shape={shape} | offset={info['offset']} | showing [{start}..{end_idx}] ({len(vals)} elems, {len(raw)} bytes)"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Inspect raw .bin data for ONE exact Const name and export standalone HTML (no dequantization)"
    )
    parser.add_argument("xml", help="Path to OpenVINO IR .xml file")
    parser.add_argument("--name", required=True, help="Exact Const layer name (required, strict match)")
    parser.add_argument("--bin", dest="bin_path", default=None, help="Path to .bin file (default: alongside .xml)")
    parser.add_argument("--start", type=int, default=0, help="Start element index (default: 0)")
    parser.add_argument("--count", type=int, default=4096, help="Max elements to render in HTML (default: 4096)")
    parser.add_argument("-o", "--output", default=None, help="Output HTML path (default: <sanitized_const_name>.html)")
    args = parser.parse_args()

    bin_path = args.bin_path or (os.path.splitext(args.xml)[0] + ".bin")
    if not os.path.exists(bin_path):
        print(f"Error: binary file not found: {bin_path}", file=sys.stderr)
        sys.exit(1)

    info, hints = find_const_exact(args.xml, args.name)
    if info is None:
        print(f"Error: Const with exact name '{args.name}' not found in {args.xml}", file=sys.stderr)
        if hints:
            print("Similar Const names:", file=sys.stderr)
            for h in hints:
                print(f"  - {h}", file=sys.stderr)
        sys.exit(1)

    with open(bin_path, "rb") as f:
        vals, raw, byte_off = read_raw_elements(f, info, args.start, args.count)

    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", args.name).strip("_") or "const"
    out_path = args.output or f"{safe_name}.html"
    generate_const_html(info, bin_path, args.start, vals, raw, byte_off, out_path)


if __name__ == "__main__":
    main()
