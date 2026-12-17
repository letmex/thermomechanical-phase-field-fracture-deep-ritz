"""Gmsh mesh reading: nodal coordinates, triangle connectivity, boundary groups.

Units: coordinates in mm.
Adapted from the public code of Manav et al. (2024), GPL-3.0:
source/utils.py::parse_mesh (gmshparser branch; vertices are returned) and
source/input_data_from_mesh.py::prep_input_data (tensor assembly).
"""

import re

import numpy as np
import torch
import gmshparser


def parse_mesh_vertices(filename):
    """Return (X, Y, T, area) of the triangle mesh (numpy, zero-based T).

    area = signed double area / 2 of each element (mm^2).
    """
    mesh = gmshparser.parse(filename)
    X, Y, T = gmshparser.helpers.get_triangles(mesh)
    assert T != [], "Discretization must have only triangular elements"
    X, Y, T = np.asarray(X), np.asarray(Y), np.asarray(T)

    area = (
        X[T[:, 0]] * (Y[T[:, 1]] - Y[T[:, 2]])
        + X[T[:, 1]] * (Y[T[:, 2]] - Y[T[:, 0]])
        + X[T[:, 2]] * (Y[T[:, 0]] - Y[T[:, 1]])
    )
    area = 0.5 * area
    return X, Y, T, area


def _physical_name_entity_id(physical_tag, name):
    match = re.search(r"boundary_(\d+)$", str(name))
    if match:
        return int(match.group(1))
    if int(physical_tag) >= 1000:
        return int(physical_tag) - 1000
    return int(physical_tag)


def parse_mesh_boundary_groups(filename):
    """Parse Gmsh v4 line-element groups into per-entity node id lists.

    The comp4 export names boundary physical groups ``comp4_boundary_000`` ...
    and stores line elements under entity tags 0..37.  Returned node ids are
    zero-based and index the nodal coordinate tensor of parse_mesh_vertices.
    """
    with open(filename, "r", encoding="utf-8") as handle:
        lines = [line.strip() for line in handle]

    physical_names_by_entity = {}
    physical_tags_by_entity = {}
    idx = 0
    while idx < len(lines):
        if lines[idx] != "$PhysicalNames":
            idx += 1
            continue
        count = int(lines[idx + 1])
        for offset in range(count):
            row = lines[idx + 2 + offset]
            match = re.match(r'(\d+)\s+(\d+)\s+"(.*)"$', row)
            if not match:
                continue
            dim, physical_tag, name = int(match.group(1)), int(match.group(2)), match.group(3)
            if dim != 1:
                continue
            entity_id = _physical_name_entity_id(physical_tag, name)
            physical_names_by_entity[entity_id] = name
            physical_tags_by_entity[entity_id] = physical_tag
        idx = idx + 2 + count
        break

    line_edges_by_entity = {}
    idx = 0
    while idx < len(lines):
        if lines[idx] != "$Elements":
            idx += 1
            continue
        header = lines[idx + 1].split()
        num_blocks = int(header[0])
        cursor = idx + 2
        for _block_index in range(num_blocks):
            entity_dim, entity_tag, element_type, num_elements = [
                int(value) for value in lines[cursor].split()[:4]
            ]
            cursor += 1
            edges = line_edges_by_entity.setdefault(entity_tag, []) if entity_dim == 1 else None
            for _element_index in range(num_elements):
                parts = [int(value) for value in lines[cursor].split()]
                cursor += 1
                if entity_dim != 1:
                    continue
                if element_type == 1:
                    node_tags = parts[1:3]
                elif element_type == 8:
                    node_tags = parts[1:3]
                else:
                    continue
                edges.append(tuple(node_tag - 1 for node_tag in node_tags))
        break

    line_edges_by_entity = {
        entity_id: edges
        for entity_id, edges in sorted(line_edges_by_entity.items())
        if edges
    }
    line_nodes_by_entity = {
        entity_id: sorted({node for edge in edges for node in edge})
        for entity_id, edges in line_edges_by_entity.items()
    }

    return {
        "line_edges_by_entity": line_edges_by_entity,
        "line_nodes_by_entity": line_nodes_by_entity,
        "physical_names_by_entity": physical_names_by_entity,
        "physical_tags_by_entity": physical_tags_by_entity,
    }


def load_mesh_tensors(mesh_file, device):
    """Load the mesh as torch tensors: (inp (n,2) float32, T_conn (e,3) long,
    area_T (e,) float32).  The initial damage is identically zero in
    every configuration (no initial crack), so no seed field is produced."""
    X, Y, T_conn, area_T = parse_mesh_vertices(mesh_file)
    inp = torch.from_numpy(np.column_stack((X, Y))).to(torch.float).to(device)
    T_conn = torch.from_numpy(T_conn).to(torch.long).to(device)
    area_T = torch.from_numpy(area_T).to(torch.float).to(device)
    return inp, T_conn, area_T
