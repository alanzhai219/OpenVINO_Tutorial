#!/usr/bin/env python3
"""Universal OpenVINO IR (.xml) HTML graph visualizer supporting ANY data type
(nf4, f4e2m1, u2, u3, f8e8m0, f8e4m3, bf16, etc.).

Features:
  - Automatic Loop Folding (e.g., layers.0..27 -> single `LoopBlock x28` + `{i}` subgraph tab)
  - Foldable constant/weight decompression branches with interactive `+` button on each operator
  - Semantic module cluster boxes (e.g., self_attn, mlp, input_layernorm)
  - Side-channel routing for cross-layer skip/residual connections
  - Compact node blocks with click-to-expand name popup & full Node Inspector

Zero external Python dependencies (stdlib only).

Usage:
    python3 nf4_model/view_ov_ir.py /path/to/openvino_model.xml -o model.html
    python3 nf4_model/view_ov_ir.py /path/to/openvino_model.xml --no-fold-consts -o full.html
    python3 nf4_model/view_ov_ir.py /path/to/openvino_model.xml --no-fold-loops -o raw.html
"""

import argparse
import html
import json
import os
import re
import xml.etree.ElementTree as ET
from collections import defaultdict, deque


LOOP_NAME_RE = re.compile(
    r"(?:^|[./_])((?:decoder\.|encoder\.)?(?:layers|blocks|stages|features|block|layer|h))\.(\d+)(?=$|[./_])"
)
NON_CONST_TYPES = frozenset({"Parameter", "Result", "LoopInput", "LoopOutput", "LoopBlock", "ReadValue", "Assign"})
BOUNDARY_TYPES = frozenset({"Parameter", "Result", "LoopInput", "LoopOutput", "LoopBlock"})


# ---------------------------------------------------------------------------
# Graph Helpers
# ---------------------------------------------------------------------------

def build_adj(edges):
    children = defaultdict(list)
    parents = defaultdict(list)
    for e in edges:
        children[e["from"]].append(e["to"])
        parents[e["to"]].append(e["from"])
    return children, parents


def topo_sort(nodes, children, parents):
    indeg = {lid: len(parents[lid]) for lid in nodes}
    q = deque([lid for lid, d in indeg.items() if d == 0])
    order = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in children[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if len(order) < len(nodes):
        seen = set(order)
        order.extend(lid for lid in nodes if lid not in seen)
    return order


def mark_const_only(nodes, order, parents):
    is_const = {}
    for u in order:
        t = nodes[u]["type"]
        if t == "Const" or (t == "LoopInput" and nodes[u]["attrs"].get("source_type") == "Const"):
            is_const[u] = True
        elif t in NON_CONST_TYPES:
            is_const[u] = False
        elif parents[u] and all(is_const.get(p, False) for p in parents[u]):
            is_const[u] = True
        else:
            is_const[u] = False
    return is_const


# ---------------------------------------------------------------------------
# IR Parsing & Filtering
# ---------------------------------------------------------------------------

def parse_ov_ir(xml_path: str):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    net_name = root.attrib.get("name", os.path.basename(xml_path))
    ir_version = root.attrib.get("version", "?")

    nodes = {}
    layers_el = root.find("layers")
    if layers_el is not None:
        for layer in layers_el.findall("layer"):
            lid = layer.attrib["id"]
            data_el = layer.find("data")

            def parse_ports(section_name):
                ports = {}
                sec = layer.find(section_name)
                if sec is not None:
                    for p in sec.findall("port"):
                        pid = p.attrib["id"]
                        dims = [d.text.strip() if d.text else "?" for d in p.findall("dim")]
                        ports[pid] = {
                            "id": pid,
                            "precision": p.attrib.get("precision", ""),
                            "shape": f"[{', '.join(dims)}]" if dims else "[]",
                        }
                return ports

            nodes[lid] = {
                "id": lid,
                "name": layer.attrib.get("name", f"layer_{lid}"),
                "type": layer.attrib.get("type", "Unknown"),
                "version": layer.attrib.get("version", ""),
                "attrs": dict(data_el.attrib) if data_el is not None else {},
                "inputs": parse_ports("input"),
                "outputs": parse_ports("output"),
            }

    edges = []
    edges_el = root.find("edges")
    if edges_el is not None:
        for e in edges_el.findall("edge"):
            fl, fp = e.attrib["from-layer"], e.attrib["from-port"]
            tl, tp = e.attrib["to-layer"], e.attrib["to-port"]
            label = ""
            if fl in nodes and fp in nodes[fl]["outputs"]:
                pi = nodes[fl]["outputs"][fp]
                label = f"{pi['precision']} {pi['shape']}".strip()
            edges.append({"from": fl, "from_port": fp, "to": tl, "to_port": tp, "label": label})

    return net_name, ir_version, nodes, edges


def filter_graph(nodes, edges, hide_consts=False, keyword=None, hops=2):
    keep = set(nodes.keys())
    if keyword:
        kw = keyword.lower()
        seeds = {
            lid
            for lid, n in nodes.items()
            if kw in n["name"].lower() or kw in n["type"].lower() or kw in json.dumps(n["attrs"]).lower()
        }
        adj = defaultdict(set)
        for e in edges:
            adj[e["from"]].add(e["to"])
            adj[e["to"]].add(e["from"])
        visited = set(seeds)
        q = deque((s, 0) for s in seeds)
        while q:
            u, d = q.popleft()
            if d >= hops:
                continue
            for v in adj[u]:
                if v not in visited:
                    visited.add(v)
                    q.append((v, d + 1))
        keep &= visited

    if hide_consts:
        keep = {lid for lid in keep if nodes[lid]["type"] != "Const"}

    return (
        {lid: nodes[lid] for lid in keep},
        [e for e in edges if e["from"] in keep and e["to"] in keep],
    )


# ---------------------------------------------------------------------------
# Loop Folding & Semantic Module Clustering
# ---------------------------------------------------------------------------

def detect_and_fold_loops(nodes, edges, min_iters=2):
    """Detect repeated indexed loops (e.g., layers.0..layers.27) and fold them."""
    children, parents = build_adj(edges)

    family_indices = defaultdict(set)
    owner = {}
    for lid, n in nodes.items():
        if n["type"] in ("Parameter", "Result"):
            continue
        m = LOOP_NAME_RE.search(n["name"])
        if m:
            fam, idx = m.group(1), int(m.group(2))
            family_indices[fam].add(idx)
            owner[lid] = (fam, idx)

    valid_families = {fam: sorted(idxs) for fam, idxs in family_indices.items() if len(idxs) >= min_iters}
    if not valid_families:
        return nodes, edges, []

    owner = {lid: val for lid, val in owner.items() if val[0] in valid_families}

    # Propagate ownership to unnamed helper nodes (Const, Convert, Reshape, KV-cache ReadValue->Concat->Assign)
    changed = True
    while changed:
        changed = False
        for lid, n in nodes.items():
            if lid in owner or n["type"] in ("Parameter", "Result"):
                continue
            pa, ch = parents[lid], children[lid]
            if not pa and ch:
                c_owners = {owner.get(c) for c in ch}
                if len(c_owners) == 1 and None not in c_owners:
                    owner[lid] = next(iter(c_owners))
                    changed = True
            elif not ch and pa:
                p_owners = {owner.get(p) for p in pa}
                if len(p_owners) == 1 and None not in p_owners:
                    owner[lid] = next(iter(p_owners))
                    changed = True
            elif pa and ch:
                combined = {owner[p] for p in pa if p in owner} | {owner[c] for c in ch if c in owner}
                all_p_ok = all((p in owner) or (not parents[p]) for p in pa)
                all_c_ok = all((c in owner) or (not children[c] and nodes[c]["type"] != "Result") for c in ch)
                if len(combined) == 1 and all_p_ok and all_c_ok:
                    owner[lid] = next(iter(combined))
                    changed = True

    main_nodes = {lid: n for lid, n in nodes.items() if lid not in owner}
    subgraphs = []
    loop_node_id_map = {}

    for fam, idxs in sorted(valid_families.items()):
        rep_idx, last_idx, count = idxs[0], idxs[-1], len(idxs)
        super_id = f"loop_{fam}"
        loop_node_id_map[fam] = super_id

        rep_lids = {lid for lid, val in owner.items() if val == (fam, rep_idx)}
        all_fam_lids = {lid for lid, val in owner.items() if val[0] == fam}
        idx_pattern = re.compile(rf"(\b{re.escape(fam)}\.){rep_idx}(?=$|[./_])")

        sub_nodes = {}
        for lid in rep_lids:
            orig = nodes[lid]
            sub_nodes[lid] = {**orig, "name": idx_pattern.sub(r"\1{i}", orig["name"])}

        sub_edges = []
        ext_in_map, ext_out_map = {}, {}
        for e in edges:
            u, v = e["from"], e["to"]
            if u in rep_lids and v in rep_lids:
                sub_edges.append(e)
            elif u not in rep_lids and v in rep_lids:
                key = (u, e["from_port"])
                if key not in ext_in_map:
                    vid = f"loop_in_{len(ext_in_map)}"
                    ext_in_map[key] = vid
                    src_n = nodes[u]
                    src_label = idx_pattern.sub(r"\1{i-1}", src_n["name"])
                    sub_nodes[vid] = {
                        "id": vid,
                        "name": f"in: {src_label}",
                        "type": "LoopInput",
                        "version": "loop",
                        "attrs": {"source_layer": src_n["name"], "source_type": src_n["type"]},
                        "inputs": {},
                        "outputs": {"0": {"id": "0", "precision": "", "shape": e["label"]}},
                    }
                sub_edges.append({"from": ext_in_map[key], "from_port": "0", "to": v, "to_port": e["to_port"], "label": e["label"]})
            elif u in rep_lids and v not in rep_lids:
                key = (u, e["from_port"])
                if key not in ext_out_map:
                    vid = f"loop_out_{len(ext_out_map)}"
                    ext_out_map[key] = vid
                    dst_n = nodes[v]
                    dst_owner = owner.get(v)
                    dst_desc = (
                        f"next iter ({fam}.{{i+1}})"
                        if (dst_owner and dst_owner[0] == fam)
                        else f"out: {dst_n['name']}"
                    )
                    sub_nodes[vid] = {
                        "id": vid,
                        "name": dst_desc,
                        "type": "LoopOutput",
                        "version": "loop",
                        "attrs": {"target_layer": dst_n["name"], "target_type": dst_n["type"]},
                        "inputs": {"0": {"id": "0", "precision": "", "shape": e["label"]}},
                        "outputs": {},
                    }
                sub_edges.append({"from": u, "from_port": e["from_port"], "to": ext_out_map[key], "to_port": "0", "label": e["label"]})

        main_nodes[super_id] = {
            "id": super_id,
            "name": f"{fam}.{{i}}  [i = {rep_idx}..{last_idx}, x{count}]",
            "type": "LoopBlock",
            "version": f"x{count}",
            "attrs": {
                "loop_family": fam,
                "iterations": str(count),
                "index_range": f"{rep_idx}..{last_idx}",
                "nodes_per_iter": str(len(rep_lids)),
                "total_folded_nodes": str(len(all_fam_lids)),
            },
            "inputs": {},
            "outputs": {},
            "subgraph_id": super_id,
        }
        subgraphs.append({"id": super_id, "title": f"Loop: {fam}.{{i}} (x{count})", "nodes": sub_nodes, "edges": sub_edges})

    main_edges = []
    seen_main = set()
    for e in edges:
        u_own, v_own = owner.get(e["from"]), owner.get(e["to"])
        nu = loop_node_id_map[u_own[0]] if u_own else e["from"]
        nv = loop_node_id_map[v_own[0]] if v_own else e["to"]
        if nu == nv:
            continue
        ekey = (nu, nv, e["label"])
        if ekey not in seen_main:
            seen_main.add(ekey)
            main_edges.append({**e, "from": nu, "to": nv})

    return main_nodes, main_edges, subgraphs


def extract_module_cluster(node_name: str):
    m = re.search(r"\.\{i\}\.([A-Za-z_][A-Za-z0-9_]*)", node_name)
    if m:
        return m.group(1)
    m = re.search(r"(?:^|[./])model\.([A-Za-z_][A-Za-z0-9_]*)(?:[./]|$)", node_name)
    if m and m.group(1) not in ("layers", "blocks", "h"):
        return m.group(1)
    m = re.match(r"^(?:__module\.|self\.)?([A-Za-z_][A-Za-z0-9_]*(?:\.\d+)?)/", node_name)
    if m and m.group(1) not in ("aten", "prim", "ov_ext", "model"):
        return m.group(1)
    return None


def assign_module_clusters(nodes, edges):
    children, parents = build_adj(edges)
    cluster = {}
    for lid, n in nodes.items():
        if n["type"] in BOUNDARY_TYPES:
            continue
        c = extract_module_cluster(n["name"])
        if c:
            cluster[lid] = c

    changed = True
    while changed:
        changed = False
        for lid, n in nodes.items():
            if lid in cluster or n["type"] in BOUNDARY_TYPES:
                continue
            pa, ch = parents[lid], children[lid]
            if not pa and ch:
                cs = {cluster.get(c) for c in ch}
                if len(cs) == 1 and None not in cs:
                    cluster[lid] = next(iter(cs))
                    changed = True
            elif not ch and pa:
                ps = {cluster.get(p) for p in pa}
                if len(ps) == 1 and None not in ps:
                    cluster[lid] = next(iter(ps))
                    changed = True
            elif pa and ch:
                combined = {cluster[p] for p in pa if p in cluster} | {cluster[c] for c in ch if c in cluster}
                if len(combined) == 1 and all((c in cluster) or (not children[c]) for c in ch):
                    cluster[lid] = next(iter(combined))
                    changed = True

    counts = defaultdict(int)
    for c in cluster.values():
        counts[c] += 1
    return {lid: c for lid, c in cluster.items() if counts[c] >= 2}


def fold_const_branches(nodes, edges):
    """Fold pure-constant upstream subgraphs into their consuming backbone operator."""
    children, parents = build_adj(edges)
    order = topo_sort(nodes, children, parents)
    is_const_only = mark_const_only(nodes, order, parents)

    const_branches = {}
    folded_const_lids = set()
    for host_id in nodes:
        if is_const_only.get(host_id, False):
            continue
        direct_consts = [p for p in parents[host_id] if is_const_only.get(p, False)]
        if not direct_consts:
            continue

        sub_lids = set()
        stack = list(direct_consts)
        while stack:
            cur = stack.pop()
            if cur in sub_lids:
                continue
            sub_lids.add(cur)
            for p in parents[cur]:
                if is_const_only.get(p, False) and p not in sub_lids:
                    stack.append(p)

        folded_const_lids |= sub_lids
        dtypes = []
        for lid in sub_lids:
            if nodes[lid]["type"] == "Const":
                et = nodes[lid]["attrs"].get("element_type", "")
                if et and et not in dtypes:
                    dtypes.append(et)

        const_branches[host_id] = {
            "nodes": {lid: nodes[lid] for lid in sub_lids},
            "edges": [e for e in edges if e["from"] in sub_lids and e["to"] in sub_lids],
            "count": len(sub_lids),
            "dtypes": dtypes,
        }

    backbone_nodes = {lid: n for lid, n in nodes.items() if lid not in folded_const_lids}
    backbone_edges = [e for e in edges if e["from"] in backbone_nodes and e["to"] in backbone_nodes]
    return backbone_nodes, backbone_edges, const_branches, len(folded_const_lids)


# ---------------------------------------------------------------------------
# Layout & SVG Rendering
# ---------------------------------------------------------------------------

def compute_layered_layout(nodes, edges, clusters=None):
    clusters = clusters or {}
    children, parents = build_adj(edges)
    order = topo_sort(nodes, children, parents)

    rank = {lid: 0 for lid in nodes}
    for u in order:
        for v in children[u]:
            if rank[u] + 1 > rank[v]:
                rank[v] = rank[u] + 1

    # ALAP pull for constant-only chains (relevant when --no-fold-consts is used)
    is_const_only = mark_const_only(nodes, order, parents)
    for u in reversed(order):
        if is_const_only.get(u, False) and children[u]:
            rank[u] = min(rank[v] - 1 for v in children[u])

    min_rank = min(rank.values(), default=0)
    if min_rank != 0:
        for u in rank:
            rank[u] -= min_rank

    layers = defaultdict(list)
    for lid in order:
        layers[rank[lid]].append(lid)

    sorted_ranks = sorted(layers.keys())
    for _ in range(2):
        for r in sorted_ranks:
            if r == sorted_ranks[0]:
                layers[r].sort(
                    key=lambda x: (
                        0 if nodes[x]["type"] in ("Parameter", "LoopInput") else 1,
                        int(x) if x.isdigit() else x,
                    )
                )
                continue
            prev_pos = {u: i for i, u in enumerate(layers[r - 1])}
            layers[r].sort(
                key=lambda u: (
                    clusters.get(u, "~"),
                    sum(prev_pos[p] for p in parents[u] if p in prev_pos) / max(1, sum(1 for p in parents[u] if p in prev_pos))
                    if any(p in prev_pos for p in parents[u])
                    else 1e9,
                )
            )
        for r in reversed(sorted_ranks[:-1]):
            next_pos = {u: i for i, u in enumerate(layers[r + 1])}
            layers[r].sort(
                key=lambda u: (
                    clusters.get(u, "~"),
                    sum(next_pos[c] for c in children[u] if c in next_pos) / max(1, sum(1 for c in children[u] if c in next_pos))
                    if any(c in next_pos for c in children[u])
                    else 1e9,
                )
            )

    node_w = 140
    node_heights = {lid: (42 if nodes[lid]["type"] == "LoopBlock" else 30) for lid in nodes}
    gap_x, gap_y = 24, 38
    pad_x, pad_y = 40, 40

    row_heights = {r: max(node_heights[lid] for lid in lids) for r, lids in layers.items()}
    max_main_cols = max((sum(1 for lid in v if not is_const_only.get(lid, False)) for v in layers.values()), default=1)
    max_const_cols = max((sum(1 for lid in v if is_const_only.get(lid, False)) for v in layers.values()), default=0)
    spine_w = max(600, max_main_cols * (node_w + gap_x))
    const_gutter = (48 + max_const_cols * (node_w + gap_x)) if max_const_cols > 0 else 0
    canvas_w = max(800, spine_w + const_gutter + 2 * pad_x)
    canvas_h = max(500, sum(row_heights.values()) + max(0, len(layers) - 1) * gap_y + 2 * pad_y)
    spine_center_x = pad_x + spine_w / 2.0
    const_start_x = pad_x + spine_w + 48

    pos, row_bounds = {}, {}
    cur_y = pad_y
    for r in sorted_ranks:
        lids = layers[r]
        main_lids = [lid for lid in lids if not is_const_only.get(lid, False)]
        const_lids = [lid for lid in lids if is_const_only.get(lid, False)]

        # Keep backbone/activation nodes strictly centered on the main vertical spine
        row_min_x, row_max_x = spine_center_x, spine_center_x
        if main_lids:
            main_w = len(main_lids) * node_w + max(0, len(main_lids) - 1) * gap_x
            start_x = spine_center_x - main_w / 2.0
            for i, lid in enumerate(main_lids):
                pos[lid] = (start_x + i * (node_w + gap_x), cur_y)
            row_min_x, row_max_x = start_x, start_x + main_w

        # Place any visible Const / constant-chain nodes in a dedicated right side lane
        if const_lids:
            for i, lid in enumerate(const_lids):
                cx = const_start_x + i * (node_w + gap_x)
                pos[lid] = (cx, cur_y)
            if not main_lids:
                row_min_x = const_start_x
            row_max_x = const_start_x + len(const_lids) * node_w + max(0, len(const_lids) - 1) * gap_x

        row_bounds[r] = (row_min_x, row_max_x)
        cur_y += row_heights[r] + gap_y

    return pos, node_w, node_heights, canvas_w, canvas_h, rank, row_bounds


def node_color(op_type: str) -> str:
    return {
        "Parameter": "#1d4ed8",
        "LoopInput": "#1d4ed8",
        "Result": "#b91c1c",
        "LoopOutput": "#b91c1c",
        "LoopBlock": "#be185d",
        "Const": "#475569",
        "Convert": "#7c3aed",
        "MatMul": "#0f766e",
        "FullyConnected": "#0f766e",
        "Convolution": "#0f766e",
        "Multiply": "#b45309",
        "Subtract": "#b45309",
        "Add": "#b45309",
        "Reshape": "#0369a1",
        "Transpose": "#0369a1",
    }.get(op_type, "#334155")


def cluster_style(idx: int):
    palette = [
        ("#0284c7", "rgba(14, 165, 233, 0.08)"),
        ("#7c3aed", "rgba(139, 92, 246, 0.08)"),
        ("#059669", "rgba(16, 185, 129, 0.08)"),
        ("#d97706", "rgba(245, 158, 11, 0.08)"),
        ("#db2777", "rgba(236, 72, 153, 0.08)"),
        ("#4f46e5", "rgba(99, 102, 241, 0.08)"),
    ]
    return palette[idx % len(palette)]


def parse_edge_parts(e):
    """Split edge label into (dtype, shape) strings."""
    lbl = e.get("label", "").strip()
    if not lbl:
        return "", ""
    idx = lbl.find("[")
    if idx != -1:
        return lbl[:idx].strip(), lbl[idx:].strip()
    return lbl, ""


def render_edge_label_svg(mx, my, e):
    dtype, shape = parse_edge_parts(e)
    if not dtype and not shape:
        return ""
    return (
        f'<text x="{mx:.1f}" y="{my:.1f}" text-anchor="middle" class="edge-label" '
        f'data-dtype="{html.escape(dtype)}" data-shape="{html.escape(shape)}" style="display:none"></text>'
    )


def render_bezier_edge_svg(sx, sy, tx, ty, stroke="#94a3b8", edge=None):
    my = (sy + ty) / 2
    path = f"M {sx:.1f} {sy:.1f} C {sx:.1f} {my:.1f}, {tx:.1f} {my:.1f}, {tx:.1f} {ty:.1f}"
    lbl_svg = render_edge_label_svg((sx + tx) / 2, my - 3, edge) if edge else ""
    return f'<path d="{path}" fill="none" stroke="{stroke}" stroke-width="1.3" marker-end="url(#arrow)" />{lbl_svg}'


def render_node_svg(lid, n, x, y, nw, nh, extra_cls="", extra_attrs="", plus_btn=""):
    bg = node_color(n["type"])
    title = html.escape(n["type"])
    full_name = html.escape(n["name"])
    if n["type"] == "Const":
        et = n["attrs"].get("element_type", "")
        label = f"Const ({html.escape(et)})" if et else "Const"
    elif n["type"] == "LoopBlock":
        fam = html.escape(n["attrs"].get("loop_family", "loop"))
        cnt = html.escape(n["attrs"].get("iterations", "?"))
        label = f"{fam}.{{i}} (x{cnt})"
    else:
        label = title

    stroke_dash = ' stroke-dasharray="5,2"' if n["type"] == "LoopBlock" else ""
    text_y = 17 if n["type"] == "LoopBlock" else (nh / 2 + 4)
    sub_line = (
        f'<text x="{nw / 2:.1f}" y="33" text-anchor="middle" class="node-sub">dbl-click to open</text>'
        if n["type"] == "LoopBlock"
        else ""
    )
    short_name = n["name"] if len(n["name"]) <= 28 else ("..." + n["name"][-25:])
    name_lbl = (
        f'<text x="{nw / 2:.1f}" y="{nh + 11:.1f}" text-anchor="middle" class="node-name-lbl">'
        f'{html.escape(short_name)}</text>'
    )
    return (
        f'<g class="node{extra_cls}" data-id="{html.escape(lid)}"{extra_attrs} transform="translate({x:.1f},{y:.1f})">'
        f"<title>{title}: {full_name}</title>"
        f'<rect width="{nw}" height="{nh}" rx="6" ry="6" fill="{bg}" stroke="#0f172a" stroke-opacity="0.2" stroke-width="1.2"{stroke_dash} />'
        f'<text x="{nw / 2:.1f}" y="{text_y:.1f}" text-anchor="middle" class="node-type">{label}</text>'
        f"{sub_line}{name_lbl}{plus_btn}</g>"
    )


def render_const_branch_svg(host_id, host_x, host_y, host_w, host_h, branch, pos_map):
    sub_nodes, sub_edges = branch["nodes"], branch["edges"]
    pos, nw, node_heights, _, _, _, _ = compute_layered_layout(sub_nodes, sub_edges)

    min_x = min(p[0] for p in pos.values())
    min_y = min(p[1] for p in pos.values())
    max_x = max(p[0] + nw for p in pos.values())
    max_y = max(pos[lid][1] + node_heights[lid] for lid in pos)

    pad, header_h = 14, 22
    box_w = (max_x - min_x) + pad * 2
    box_h = (max_y - min_y) + pad * 2 + header_h
    ox = host_x + host_w + 26
    oy = host_y - box_h / 2 + host_h / 2

    dtypes_str = ", ".join(branch["dtypes"]) if branch["dtypes"] else "const"
    parts = [
        f'<path d="M {host_x + host_w:.1f} {host_y + host_h / 2:.1f} L {ox:.1f} {host_y + host_h / 2:.1f}" '
        f'fill="none" stroke="#0284c7" stroke-width="2" stroke-dasharray="4,3" />',
        f'<rect x="{ox:.1f}" y="{oy:.1f}" width="{box_w:.1f}" height="{box_h:.1f}" '
        f'rx="8" ry="8" fill="#ffffff" stroke="#0284c7" stroke-width="1.8" filter="url(#shadow)" />',
        f'<path d="M{ox:.1f} {oy + 8:.1f} Q{ox:.1f} {oy:.1f} {ox + 8:.1f} {oy:.1f} '
        f'L{ox + box_w - 8:.1f} {oy:.1f} Q{ox + box_w:.1f} {oy:.1f} {ox + box_w:.1f} {oy + 8:.1f} '
        f'L{ox + box_w:.1f} {oy + header_h:.1f} L{ox:.1f} {oy + header_h:.1f} Z" fill="#0284c7" />',
        f'<text x="{ox + 10:.1f}" y="{oy + 15:.1f}" class="node-type">'
        f'Const Path ({branch["count"]} nodes | {html.escape(dtypes_str)})</text>',
    ]

    dx, dy = ox + pad - min_x, oy + header_h + pad - min_y
    for e in sub_edges:
        x1, y1 = pos[e["from"]][0] + dx, pos[e["from"]][1] + dy
        x2, y2 = pos[e["to"]][0] + dx, pos[e["to"]][1] + dy
        parts.append(render_bezier_edge_svg(x1 + nw / 2, y1 + node_heights[e["from"]], x2 + nw / 2, y2, "#64748b", e))

    for lid, n in sub_nodes.items():
        x, y = pos[lid][0] + dx, pos[lid][1] + dy
        nh = node_heights[lid]
        pos_map[lid] = [round(x, 1), round(y, 1), nh]
        parts.append(
            render_node_svg(lid, n, x, y, nw, nh, extra_cls=" const-subnode", extra_attrs=f' data-const-host="{html.escape(host_id)}"')
        )

    return f'<g class="const-popover" data-host="{html.escape(host_id)}" style="display:none">{"".join(parts)}</g>'


def render_graph_svg_content(nodes, edges, fold_consts=True):
    const_branches, folded_const_cnt = {}, 0
    if fold_consts:
        nodes, edges, const_branches, folded_const_cnt = fold_const_branches(nodes, edges)

    clusters = assign_module_clusters(nodes, edges)
    pos, nw, node_heights, cw, ch, rank, row_bounds = compute_layered_layout(nodes, edges, clusters)

    # Semantic module cluster boxes
    cluster_members = defaultdict(list)
    for lid, cname in clusters.items():
        cluster_members[cname].append(lid)

    svg_clusters = []
    for idx, (cname, lids) in enumerate(sorted(cluster_members.items())):
        x_min = min(pos[lid][0] for lid in lids) - 18
        y_min = min(pos[lid][1] for lid in lids) - 28
        x_max = max(pos[lid][0] for lid in lids) + nw + 18
        y_max = max(pos[lid][1] + node_heights[lid] for lid in lids) + 16
        stroke_col, fill_col = cluster_style(idx)
        lbl = html.escape(f"{cname} ({len(lids)})")
        pill_w = max(72, len(lbl) * 6.8 + 16)
        svg_clusters.append(
            f'<g class="cluster">'
            f'<rect x="{x_min:.1f}" y="{y_min:.1f}" width="{x_max - x_min:.1f}" height="{y_max - y_min:.1f}" '
            f'rx="10" ry="10" fill="{fill_col}" stroke="{stroke_col}" stroke-width="1.5" stroke-dasharray="6,4" />'
            f'<rect x="{x_min + 8:.1f}" y="{y_min + 4:.1f}" width="{pill_w:.1f}" height="18" rx="4" ry="4" fill="{stroke_col}" />'
            f'<text x="{x_min + 16:.1f}" y="{y_min + 16.5:.1f}" class="cluster-label">{lbl}</text></g>'
        )

    # Edges with side-channel routing for skip connections
    svg_edges, left_lanes, right_lanes = [], [], []

    def alloc_lane(lanes, r1, r2):
        for idx, intervals in enumerate(lanes):
            if all(r2 <= a or r1 >= b for a, b in intervals):
                intervals.append((r1, r2))
                return idx
        lanes.append([(r1, r2)])
        return len(lanes) - 1

    for e in edges:
        u, v = e["from"], e["to"]
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        nh1, nh2 = node_heights[u], node_heights[v]
        r1, r2 = rank.get(u, 0), rank.get(v, 0)

        if r2 - r1 > 1:
            inter_bounds = [row_bounds[r] for r in range(r1 + 1, r2) if r in row_bounds]
            span_min_x = min((b[0] for b in inter_bounds), default=min(x1, x2))
            span_max_x = max((b[1] for b in inter_bounds), default=max(x1 + nw, x2 + nw))
            go_left = ((x1 + x2 + nw) / 2.0 - span_min_x) <= (span_max_x - (x1 + x2 + nw) / 2.0)

            if go_left:
                gx = min(span_min_x, x1, x2) - 24 - alloc_lane(left_lanes, r1, r2) * 14
                sx, sy, tx, ty, dir_x = x1, y1 + nh1 / 2, x2, y2 + nh2 / 2, -1
            else:
                gx = max(span_max_x, x1 + nw, x2 + nw) + 24 + alloc_lane(right_lanes, r1, r2) * 14
                sx, sy, tx, ty, dir_x = x1 + nw, y1 + nh1 / 2, x2 + nw, y2 + nh2 / 2, 1

            r_arc = 12
            path = (
                f"M {sx:.1f} {sy:.1f} L {gx - dir_x * r_arc:.1f} {sy:.1f} "
                f"Q {gx:.1f} {sy:.1f} {gx:.1f} {sy + r_arc:.1f} "
                f"L {gx:.1f} {ty - r_arc:.1f} "
                f"Q {gx:.1f} {ty:.1f} {gx - dir_x * r_arc:.1f} {ty:.1f} L {tx:.1f} {ty:.1f}"
            )
            lbl_svg = render_edge_label_svg(gx, (sy + ty) / 2, e)
            svg_edges.append(
                f'<g class="edge skip-edge">'
                f'<path d="{path}" fill="none" stroke="#0284c7" stroke-width="1.4" stroke-opacity="0.75" marker-end="url(#arrow-skip)" />'
                f"{lbl_svg}</g>"
            )
        else:
            svg_edges.append(f'<g class="edge">{render_bezier_edge_svg(x1 + nw / 2, y1 + nh1, x2 + nw / 2, y2, edge=e)}</g>')

    # Backbone nodes
    svg_nodes = []
    for lid, n in nodes.items():
        x, y = pos[lid]
        extra_cls = " loop-node" if n["type"] == "LoopBlock" else ""
        extra_attrs = f' data-subgraph="{html.escape(n["subgraph_id"])}"' if "subgraph_id" in n else ""
        plus_btn = ""
        if lid in const_branches:
            cnt = const_branches[lid]["count"]
            plus_btn = (
                f'<g class="const-toggle" data-host="{html.escape(lid)}" transform="translate({nw - 10:.1f},-6)">'
                f"<title>Expand/collapse {cnt} constant path node(s)</title>"
                f'<circle cx="6" cy="6" r="8" fill="#0284c7" stroke="#ffffff" stroke-width="1.5" />'
                f'<text x="6" y="10" text-anchor="middle" class="plus-sign">+</text></g>'
            )
        svg_nodes.append(render_node_svg(lid, n, x, y, nw, node_heights[lid], extra_cls, extra_attrs, plus_btn))

    # Constant-path popovers (also populate pos_map for subnodes so click/search works)
    pos_map = {lid: [round(p[0], 1), round(p[1], 1), node_heights[lid]] for lid, p in pos.items()}
    svg_popovers = []
    all_nodes_meta = dict(nodes)
    for host_id, branch in const_branches.items():
        hx, hy = pos[host_id]
        svg_popovers.append(render_const_branch_svg(host_id, hx, hy, nw, node_heights[host_id], branch, pos_map))
        all_nodes_meta.update(branch["nodes"])

    svg_all = "".join(svg_clusters) + "".join(svg_edges) + "".join(svg_nodes) + "".join(svg_popovers)
    return svg_all, all_nodes_meta, pos_map, nw, cw, ch, len(nodes), len(edges), folded_const_cnt


# ---------------------------------------------------------------------------
# HTML Document Generation
# ---------------------------------------------------------------------------

def generate_html(net_name, ir_version, total_orig_nodes, main_nodes, main_edges, subgraphs, out_path, fold_consts=True):
    views = [{"id": "main", "label": "Main Graph", "nodes": main_nodes, "edges": main_edges}]
    for sg in subgraphs:
        views.append({"id": sg["id"], "label": sg["title"], "nodes": sg["nodes"], "edges": sg["edges"]})

    tabs_html, svg_groups_html, views_meta, stats_lines = [], [], {}, []
    for idx, v in enumerate(views):
        vid = v["id"]
        svg_inner, all_nodes_meta, pos_map, nw, cw, ch, shown_n, shown_e, folded_c = render_graph_svg_content(
            v["nodes"], v["edges"], fold_consts=fold_consts
        )
        tab_title = f"{v['label']} ({shown_n} nodes)"
        active = " active" if idx == 0 else ""
        display = "" if idx == 0 else ' style="display:none"'
        tabs_html.append(f'<button class="tab{active}" data-view="{html.escape(vid)}">{html.escape(tab_title)}</button>')
        svg_groups_html.append(f'<g class="view-group" data-view="{html.escape(vid)}"{display}>{svg_inner}</g>')
        views_meta[vid] = {"nodes": all_nodes_meta, "pos": pos_map, "node_w": nw, "canvas_w": round(cw, 1)}
        stats_lines.append(f"  {v['label']}: {shown_n} backbone nodes, {shown_e} edges ({folded_c} const-path nodes folded)")

    views_json = json.dumps(views_meta, ensure_ascii=False)
    loop_summary = f" | Loops folded: {len(subgraphs)} (orig {total_orig_nodes} nodes)" if subgraphs else ""
    nav_html = f'<nav id="tabs">{"".join(tabs_html)}</nav>' if len(views) > 1 else ""

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{html.escape(net_name)} - OpenVINO IR Viewer</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; display: flex; flex-direction: column; height: 100vh; background: #f8fafc; color: #0f172a; }}
  header {{ display: flex; align-items: center; gap: 10px; padding: 8px 16px; background: #0f172a; color: #f8fafc; font-size: 13px; }}
  header strong {{ font-size: 15px; }}
  header input {{ margin-left: auto; padding: 5px 10px; border-radius: 6px; border: 1px solid #334155; background: #1e293b; color: #f8fafc; width: 260px; }}
  header button {{ padding: 5px 10px; border-radius: 6px; border: 1px solid #334155; background: #1e293b; color: #f8fafc; cursor: pointer; }}
  header button:hover {{ background: #334155; }}
  #match-count {{ color: #94a3b8; font-size: 12px; min-width: 60px; }}
  nav#tabs {{ display: flex; gap: 6px; padding: 6px 16px; background: #1e293b; border-bottom: 1px solid #334155; overflow-x: auto; }}
  nav#tabs .tab {{ padding: 5px 12px; border-radius: 6px; border: 1px solid #475569; background: #0f172a; color: #cbd5e1; cursor: pointer; font-size: 12px; font-weight: 600; white-space: nowrap; }}
  nav#tabs .tab.active {{ background: #be185d; border-color: #ec4899; color: #ffffff; }}
  main {{ display: flex; flex: 1; overflow: hidden; }}
  #canvas-wrap {{ flex: 1; overflow: hidden; cursor: grab; position: relative; background-image: radial-gradient(#cbd5e1 1px, transparent 1px); background-size: 20px 20px; }}
  #canvas-wrap:active {{ cursor: grabbing; }}
  svg {{ width: 100%; height: 100%; display: block; }}
  .node {{ cursor: pointer; }}
  .node:hover rect {{ stroke-width: 2.5; stroke-opacity: 0.9; }}
  .node.selected rect {{ stroke: #e11d48; stroke-opacity: 1; stroke-width: 3; }}
  .node.highlight rect {{ stroke: #f59e0b; stroke-opacity: 1; stroke-width: 3; }}
  .node-type {{ fill: #ffffff; font-size: 11px; font-weight: 700; pointer-events: none; }}
  .node-sub {{ fill: #fbcfe8; font-size: 9px; pointer-events: none; }}
  .node-name-lbl {{ display: none; fill: #0f172a; font-size: 9px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; paint-order: stroke; stroke: #f8fafc; stroke-width: 3px; pointer-events: none; }}
  svg.show-names .node-name-lbl {{ display: inline; }}
  .edge-label {{ fill: #334155; font-size: 9px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; paint-order: stroke; stroke: #f8fafc; stroke-width: 3px; pointer-events: none; }}
  .toggle-lbl {{ display: flex; align-items: center; gap: 6px; padding: 6px 8px; border-radius: 6px; background: #f8fafc; border: 1px solid #e2e8f0; cursor: pointer; font-size: 12px; user-select: none; color: #0f172a; }}
  .toggle-lbl:hover {{ background: #f1f5f9; }}
  .toggle-lbl input {{ margin: 0; cursor: pointer; accent-color: #0284c7; }}
  aside#controls {{ width: 148px; background: #ffffff; border-right: 1px solid #e2e8f0; padding: 12px; display: flex; flex-direction: column; gap: 8px; overflow-y: auto; }}
  aside#controls h4 {{ margin: 0 0 4px 0; font-size: 11px; text-transform: uppercase; color: #64748b; }}
  .cluster-label {{ fill: #ffffff; font-size: 10px; font-weight: 700; pointer-events: none; }}
  .const-toggle {{ cursor: pointer; }}
  .const-toggle:hover circle {{ fill: #0369a1; }}
  .const-toggle.open circle {{ fill: #e11d48; }}
  .plus-sign {{ fill: #ffffff; font-size: 12px; font-weight: 800; pointer-events: none; }}
  .name-popup rect {{ fill: #0f172a; stroke: #e11d48; stroke-width: 1.5; rx: 5; ry: 5; }}
  .name-popup text {{ fill: #f8fafc; font-size: 11px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  aside {{ width: 360px; background: #ffffff; border-left: 1px solid #e2e8f0; padding: 14px; overflow-y: auto; font-size: 13px; }}
  aside h3 {{ margin: 0 0 8px 0; font-size: 15px; }}
  aside h4 {{ margin: 14px 0 6px 0; font-size: 12px; text-transform: uppercase; color: #64748b; }}
  .open-sub-btn {{ margin-top: 10px; padding: 7px 12px; width: 100%; border: none; border-radius: 6px; background: #be185d; color: #fff; font-weight: 600; cursor: pointer; }}
  .open-sub-btn:hover {{ background: #9d174d; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  td {{ padding: 4px 6px; border-bottom: 1px solid #f1f5f9; word-break: break-all; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  td.k {{ color: #475569; width: 40%; font-weight: 600; }}
</style>
</head>
<body>
<header>
  <strong>{html.escape(net_name)}</strong>
  <span>IR v{html.escape(ir_version)}{html.escape(loop_summary)}</span>
  <input id="search" type="text" placeholder="Search node name / type / dtype (Enter to jump)..." />
  <span id="match-count"></span>
  <button id="prev-match" title="Previous match">&uarr;</button>
  <button id="next-match" title="Next match">&darr;</button>
  <button id="reset">Top (1:1)</button>
</header>
{nav_html}
<main>
  <aside id="controls">
    <h4>Display</h4>
    <label class="toggle-lbl"><input id="chk-name" type="checkbox" /> Name</label>
    <label class="toggle-lbl"><input id="chk-shape" type="checkbox" /> Shape</label>
    <label class="toggle-lbl"><input id="chk-dtype" type="checkbox" /> Dtype</label>
  </aside>
  <div id="canvas-wrap">
    <svg id="svg">
      <defs>
        <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 0 L 10 5 L 0 10 z" fill="#64748b" />
        </marker>
        <marker id="arrow-skip" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 0 L 10 5 L 0 10 z" fill="#0284c7" />
        </marker>
        <filter id="shadow" x="-10%" y="-10%" width="120%" height="120%">
          <feDropShadow dx="0" dy="3" stdDeviation="4" flood-color="#0f172a" flood-opacity="0.18" />
        </filter>
      </defs>
      <g id="viewport">
        {"".join(svg_groups_html)}
        <g id="name-popup" class="name-popup" style="display:none"></g>
      </g>
    </svg>
  </div>
  <aside id="inspector">
    <h3>Node Inspector</h3>
    <p style="color:#64748b">Scroll to pan, Ctrl+Wheel to zoom, click any node to expand its name &amp; inspect. Click <strong>+</strong> on a node to expand its constant path. Double-click a pink <strong>LoopBlock</strong> to inspect its <code>{{i}}</code> subgraph.</p>
  </aside>
</main>
<script>
const VIEWS = {views_json};
let currentView = 'main';
const svg = document.getElementById('svg');
const vp = document.getElementById('viewport');
const inspector = document.getElementById('inspector');
const namePopup = document.getElementById('name-popup');
let scale = 0.85, tx = 0, ty = 20, dragging = false, lx = 0, ly = 0;

function updateTransform() {{ vp.setAttribute('transform', `translate(${{tx}},${{ty}}) scale(${{scale}})`); }}

function resetToTop() {{
  const rect = svg.getBoundingClientRect();
  const meta = VIEWS[currentView];
  scale = 0.85;
  tx = (rect.width - meta.canvas_w * scale) / 2;
  ty = 20;
  updateTransform();
}}

function switchView(vid) {{
  if (!VIEWS[vid]) return;
  currentView = vid;
  namePopup.style.display = 'none';
  document.querySelectorAll('.view-group').forEach(g => {{ g.style.display = (g.dataset.view === vid) ? '' : 'none'; }});
  document.querySelectorAll('#tabs .tab').forEach(t => {{ t.classList.toggle('active', t.dataset.view === vid); }});
  resetToTop();
  runSearch();
}}

function setConstPopover(group, hostId, open) {{
  const pop = group.querySelector(`.const-popover[data-host="${{hostId}}"]`);
  const btn = group.querySelector(`.const-toggle[data-host="${{hostId}}"]`);
  if (!pop || !btn) return;
  pop.style.display = open ? '' : 'none';
  btn.classList.toggle('open', open);
  const sign = btn.querySelector('.plus-sign');
  if (sign) sign.textContent = open ? '−' : '+';
}}

function focusNode(lid) {{
  const meta = VIEWS[currentView];
  const p = meta.pos[lid];
  if (!p) return;
  const rect = svg.getBoundingClientRect();
  tx = rect.width / 2 - (p[0] + meta.node_w / 2) * scale;
  ty = rect.height / 2 - (p[1] + p[2] / 2) * scale;
  updateTransform();
}}

window.addEventListener('load', resetToTop);
document.getElementById('reset').addEventListener('click', resetToTop);
document.querySelectorAll('#tabs .tab').forEach(t => t.addEventListener('click', () => switchView(t.dataset.view)));

svg.addEventListener('wheel', e => {{
  e.preventDefault();
  if (e.ctrlKey || e.metaKey) {{
    const rect = svg.getBoundingClientRect();
    const mx = e.clientX - rect.left, my = e.clientY - rect.top;
    const factor = e.deltaY < 0 ? 1.15 : 0.87;
    const newScale = Math.max(0.08, Math.min(3.5, scale * factor));
    tx = mx - (mx - tx) * (newScale / scale);
    ty = my - (my - ty) * (newScale / scale);
    scale = newScale;
  }} else {{
    tx -= e.deltaX; ty -= e.deltaY;
  }}
  updateTransform();
}}, {{ passive: false }});

svg.addEventListener('mousedown', e => {{
  if (e.target.closest('.node')) return;
  dragging = true; lx = e.clientX; ly = e.clientY;
}});
window.addEventListener('mousemove', e => {{
  if (!dragging) return;
  tx += (e.clientX - lx); ty += (e.clientY - ly);
  lx = e.clientX; ly = e.clientY; updateTransform();
}});
window.addEventListener('mouseup', () => dragging = false);

function renderTable(obj) {{
  const entries = Object.entries(obj);
  if (!entries.length) return '<div style="color:#94a3b8">(none)</div>';
  return '<table>' + entries.map(([k, v]) => `<tr><td class="k">${{k}}</td><td>${{typeof v === 'object' ? JSON.stringify(v) : v}}</td></tr>`).join('') + '</table>';
}}

function showNamePopup(lid, n) {{
  const meta = VIEWS[currentView];
  const p = meta.pos[lid];
  if (!p) return;
  const text = `${{n.name}}`;
  const padX = 10, boxH = 24;
  const estW = Math.max(120, text.length * 6.8 + padX * 2);
  const bx = p[0] + meta.node_w / 2 - estW / 2;
  const by = p[1] + p[2] + 6;
  namePopup.innerHTML = `<rect x="${{bx}}" y="${{by}}" width="${{estW}}" height="${{boxH}}" /><text x="${{bx + padX}}" y="${{by + 16}}">${{text.replace(/&/g,'&amp;').replace(/</g,'&lt;')}}</text>`;
  namePopup.style.display = '';
}}

function selectNode(el) {{
  const wasSelected = el.classList.contains('selected');
  document.querySelectorAll('.node.selected').forEach(n => n.classList.remove('selected'));
  if (wasSelected) {{ namePopup.style.display = 'none'; return; }}
  el.classList.add('selected');
  const n = VIEWS[currentView].nodes[el.dataset.id];
  if (!n) return;
  showNamePopup(el.dataset.id, n);
  const ins = Object.fromEntries(Object.values(n.inputs || {{}}).map(p => [`port ${{p.id}}`, `${{p.precision}} ${{p.shape}}`.trim()]));
  const outs = Object.fromEntries(Object.values(n.outputs || {{}}).map(p => [`port ${{p.id}}`, `${{p.precision}} ${{p.shape}}`.trim()]));
  const subBtn = n.subgraph_id ? `<button class="open-sub-btn" onclick="switchView('${{n.subgraph_id}}')">Open Subgraph: ${{n.attrs.loop_family}}.{{i}}</button>` : '';
  inspector.innerHTML = `
    <h3>${{n.type}} <span style="color:#64748b">#${{n.id}}</span></h3>
    <div style="word-break:break-all"><strong>Name:</strong> ${{n.name}}</div>
    <div><strong>Opset:</strong> ${{n.version}}</div>
    ${{subBtn}}
    <h4>Attributes</h4>${{renderTable(n.attrs || {{}})}}
    <h4>Inputs</h4>${{renderTable(ins)}}
    <h4>Outputs</h4>${{renderTable(outs)}}
  `;
}}

document.querySelectorAll('.const-toggle').forEach(btn => {{
  btn.addEventListener('click', e => {{
    e.stopPropagation();
    const group = btn.closest('.view-group');
    if (group) setConstPopover(group, btn.dataset.host, !btn.classList.contains('open'));
  }});
}});

document.querySelectorAll('.node').forEach(el => {{
  el.addEventListener('click', e => {{
    if (e.target.closest('.const-toggle')) return;
    selectNode(el);
  }});
  if (el.dataset.subgraph) el.addEventListener('dblclick', () => switchView(el.dataset.subgraph));
}});

let matches = [], matchIdx = -1;
const matchCount = document.getElementById('match-count');
function runSearch() {{
  const q = document.getElementById('search').value.trim().toLowerCase();
  matches = []; matchIdx = -1;
  const group = document.querySelector(`.view-group[data-view="${{currentView}}"]`);
  if (!group) return;
  const nodes = VIEWS[currentView].nodes;
  group.querySelectorAll('.node').forEach(el => {{
    const n = nodes[el.dataset.id];
    const hit = q && n && (n.name.toLowerCase().includes(q) || n.type.toLowerCase().includes(q) || JSON.stringify(n.attrs).toLowerCase().includes(q));
    el.classList.toggle('highlight', Boolean(hit));
    if (hit) matches.push(el);
  }});
  matchCount.textContent = q ? `${{matches.length}} found` : '';
}}

function jumpMatch(delta) {{
  if (!matches.length) return;
  matchIdx = (matchIdx + delta + matches.length) % matches.length;
  const el = matches[matchIdx];
  const group = el.closest('.view-group');
  if (el.dataset.constHost && group) setConstPopover(group, el.dataset.constHost, true);
  selectNode(el);
  focusNode(el.dataset.id);
  matchCount.textContent = `${{matchIdx + 1}} / ${{matches.length}}`;
}}

document.getElementById('search').addEventListener('input', runSearch);
document.getElementById('search').addEventListener('keydown', e => {{ if (e.key === 'Enter') jumpMatch(e.shiftKey ? -1 : 1); }});
document.getElementById('next-match').addEventListener('click', () => jumpMatch(1));
document.getElementById('prev-match').addEventListener('click', () => jumpMatch(-1));

const chkName = document.getElementById('chk-name');
const chkShape = document.getElementById('chk-shape');
const chkDtype = document.getElementById('chk-dtype');

chkName.addEventListener('change', () => {{
  svg.classList.toggle('show-names', chkName.checked);
}});

function updateEdgeLabels() {{
  const showS = chkShape.checked, showD = chkDtype.checked;
  document.querySelectorAll('.edge-label').forEach(el => {{
    const lines = [];
    if (showD && el.dataset.dtype) lines.push(el.dataset.dtype);
    if (showS && el.dataset.shape) lines.push(el.dataset.shape);
    if (lines.length) {{
      const x = el.getAttribute('x');
      el.innerHTML = lines.map((line, i) => `<tspan x="${{x}}" dy="${{i === 0 ? 0 : 11}}">${{line.replace(/&/g,'&amp;').replace(/</g,'&lt;')}}</tspan>`).join('');
      el.style.display = '';
    }} else {{
      el.innerHTML = '';
      el.style.display = 'none';
    }}
  }});
}}
chkShape.addEventListener('change', updateEdgeLabels);
chkDtype.addEventListener('change', updateEdgeLabels);
</script>
</body>
</html>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html_doc)
    print(f"Saved interactive HTML graph: {out_path}")
    for line in stats_lines:
        print(line)


def main():
    parser = argparse.ArgumentParser(description="Universal OpenVINO IR (.xml) HTML graph visualizer")
    parser.add_argument("xml", help="Path to OpenVINO IR .xml file")
    parser.add_argument("-o", "--output", help="Output HTML file path (default: <xml_basename>.html)")
    parser.add_argument("--hide-consts", action="store_true", help="Drop Const nodes completely")
    parser.add_argument("--no-fold-consts", action="store_true", help="Do not fold constant branches into + buttons")
    parser.add_argument("--no-fold-loops", action="store_true", help="Disable automatic loop folding")
    parser.add_argument("--filter", type=str, default=None, help="Filter subgraph around matching node name/type/dtype")
    parser.add_argument("--hops", type=int, default=2, help="Neighborhood hops for --filter (default: 2)")
    args = parser.parse_args()

    net_name, ir_version, nodes, edges = parse_ov_ir(args.xml)
    total_orig_nodes = len(nodes)
    nodes, edges = filter_graph(nodes, edges, hide_consts=args.hide_consts, keyword=args.filter, hops=args.hops)

    if args.no_fold_loops:
        main_nodes, main_edges, subgraphs = nodes, edges, []
    else:
        main_nodes, main_edges, subgraphs = detect_and_fold_loops(nodes, edges)

    base = os.path.splitext(args.xml)[0]
    html_path = args.output or f"{base}.html"
    generate_html(
        net_name,
        ir_version,
        total_orig_nodes,
        main_nodes,
        main_edges,
        subgraphs,
        html_path,
        fold_consts=not args.no_fold_consts,
    )


if __name__ == "__main__":
    main()
