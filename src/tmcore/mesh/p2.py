"""P2 (quadratic) phase discretization: topology, quadrature, interpolation.

Units: coordinates in mm.
Six-point degree-four quadrature.

The solver builds the phase field on P2 degrees of freedom
(vertices + globally shared edge midpoints) evaluated from the same phase
network; displacement and temperature stay P1.
"""

from dataclasses import dataclass

import torch

# Barycentric coordinates and weights of the 6-point degree-4 triangle rule.
_P2_QUADRATURE_BARYCENTRIC = (
    (0.816847572980459, 0.091576213509771, 0.091576213509771),
    (0.091576213509771, 0.816847572980459, 0.091576213509771),
    (0.091576213509771, 0.091576213509771, 0.816847572980459),
    (0.108103018168070, 0.445948490915965, 0.445948490915965),
    (0.445948490915965, 0.108103018168070, 0.445948490915965),
    (0.445948490915965, 0.445948490915965, 0.108103018168070),
)
_P2_QUADRATURE_WEIGHTS = (
    0.109951743655322,
    0.109951743655322,
    0.109951743655322,
    0.223381589678011,
    0.223381589678011,
    0.223381589678011,
)


@dataclass
class QuadraticPhaseData:
    """Immutable P2 discretization tensors for one mesh.

    coordinates: (n_v + n_edges, 2) P2 dof coordinates (vertices first).
    connectivity: (e, 6) local dofs [v1, v2, v3, m12, m23, m31].
    edge_vertices: (n_edges, 2) sorted vertex pairs of each midpoint dof.
    quadrature_weights: (6,) degree-4 rule weights.
    quadrature_shapes: (6, 6) shape values [point, shape].
    quadrature_shape_gradients: (e, 6, 6, 2) shape gradients [elem, point, shape, xy].
    barycentric_gradients: (e, 3, 2) gradients of the P1 barycentric functions.
    centroid_shape: (6,) shape values at the element centroid.
    centroid_shape_gradients: (e, 6, 2).
    """

    coordinates: torch.Tensor
    connectivity: torch.Tensor
    edge_vertices: torch.Tensor
    quadrature_barycentric: torch.Tensor
    quadrature_weights: torch.Tensor
    quadrature_shapes: torch.Tensor
    quadrature_shape_gradients: torch.Tensor
    barycentric_gradients: torch.Tensor
    centroid_shape: torch.Tensor
    centroid_shape_gradients: torch.Tensor
    vertex_count: int
    element_count: int

    def to_float64(self):
        """Copy with every floating tensor widened to float64 (used by the
        float64 best-candidate selection of the phase block)."""
        def wide(t):
            if torch.is_tensor(t) and t.is_floating_point():
                return t.to(torch.float64)
            return t
        return QuadraticPhaseData(
            coordinates=wide(self.coordinates),
            connectivity=self.connectivity,
            edge_vertices=self.edge_vertices,
            quadrature_barycentric=wide(self.quadrature_barycentric),
            quadrature_weights=wide(self.quadrature_weights),
            quadrature_shapes=wide(self.quadrature_shapes),
            quadrature_shape_gradients=wide(self.quadrature_shape_gradients),
            barycentric_gradients=wide(self.barycentric_gradients),
            centroid_shape=wide(self.centroid_shape),
            centroid_shape_gradients=wide(self.centroid_shape_gradients),
            vertex_count=self.vertex_count,
            element_count=self.element_count,
        )


def _quadratic_shape_values(barycentric):
    l1, l2, l3 = barycentric.unbind()
    return torch.stack(
        (
            l1 * (2.0 * l1 - 1.0),
            l2 * (2.0 * l2 - 1.0),
            l3 * (2.0 * l3 - 1.0),
            4.0 * l1 * l2,
            4.0 * l2 * l3,
            4.0 * l3 * l1,
        )
    )


def _quadratic_shape_gradients(barycentric, barycentric_gradients):
    l1, l2, l3 = barycentric.unbind()
    grad_l1 = barycentric_gradients[:, 0, :]
    grad_l2 = barycentric_gradients[:, 1, :]
    grad_l3 = barycentric_gradients[:, 2, :]
    return torch.stack(
        (
            (4.0 * l1 - 1.0) * grad_l1,
            (4.0 * l2 - 1.0) * grad_l2,
            (4.0 * l3 - 1.0) * grad_l3,
            4.0 * (l1 * grad_l2 + l2 * grad_l1),
            4.0 * (l2 * grad_l3 + l3 * grad_l2),
            4.0 * (l3 * grad_l1 + l1 * grad_l3),
        ),
        dim=1,
    )


def prepare_quadratic_phase_data(inp, T_conn):
    """Build shared-edge P2 topology and degree-four quadrature tensors."""
    if inp.ndim != 2 or inp.shape[1] != 2:
        raise ValueError("quadratic phase coordinates must have shape (n_nodes, 2)")
    if T_conn.ndim != 2 or T_conn.shape[1] != 3:
        raise ValueError("quadratic phase connectivity must have shape (n_elements, 3)")

    local_edges = torch.stack(
        (
            T_conn[:, [0, 1]],
            T_conn[:, [1, 2]],
            T_conn[:, [2, 0]],
        ),
        dim=1,
    )
    sorted_edges = torch.sort(local_edges, dim=2).values
    unique_edges, inverse = torch.unique(
        sorted_edges.reshape(-1, 2),
        dim=0,
        return_inverse=True,
    )
    midpoint_coordinates = 0.5 * (
        inp[unique_edges[:, 0]] + inp[unique_edges[:, 1]]
    )
    coordinates = torch.cat((inp, midpoint_coordinates), dim=0)
    midpoint_dofs = inp.shape[0] + inverse.reshape(-1, 3)
    connectivity = torch.cat((T_conn, midpoint_dofs), dim=1)

    element_coordinates = inp[T_conn]
    x1 = element_coordinates[:, 0, 0]
    y1 = element_coordinates[:, 0, 1]
    x2 = element_coordinates[:, 1, 0]
    y2 = element_coordinates[:, 1, 1]
    x3 = element_coordinates[:, 2, 0]
    y3 = element_coordinates[:, 2, 1]
    twice_signed_area = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
    if torch.any(torch.abs(twice_signed_area) <= torch.finfo(inp.dtype).tiny):
        raise ValueError("quadratic phase mesh contains a degenerate triangle")
    grad_x = torch.stack((y2 - y3, y3 - y1, y1 - y2), dim=1)
    grad_y = torch.stack((x3 - x2, x1 - x3, x2 - x1), dim=1)
    grad_x = grad_x / twice_signed_area[:, None]
    grad_y = grad_y / twice_signed_area[:, None]
    barycentric_gradients = torch.stack((grad_x, grad_y), dim=2)

    quadrature_barycentric = torch.as_tensor(
        _P2_QUADRATURE_BARYCENTRIC,
        device=inp.device,
        dtype=inp.dtype,
    )
    quadrature_weights = torch.as_tensor(
        _P2_QUADRATURE_WEIGHTS,
        device=inp.device,
        dtype=inp.dtype,
    )
    quadrature_shapes = torch.stack(
        [_quadratic_shape_values(row) for row in quadrature_barycentric],
        dim=0,
    )
    quadrature_shape_gradients = torch.stack(
        [
            _quadratic_shape_gradients(row, barycentric_gradients)
            for row in quadrature_barycentric
        ],
        dim=1,
    )
    centroid_barycentric = torch.full(
        (3,), 1.0 / 3.0, device=inp.device, dtype=inp.dtype
    )
    return QuadraticPhaseData(
        coordinates=coordinates,
        connectivity=connectivity,
        edge_vertices=unique_edges,
        quadrature_barycentric=quadrature_barycentric,
        quadrature_weights=quadrature_weights,
        quadrature_shapes=quadrature_shapes,
        quadrature_shape_gradients=quadrature_shape_gradients,
        barycentric_gradients=barycentric_gradients,
        centroid_shape=_quadratic_shape_values(centroid_barycentric),
        centroid_shape_gradients=_quadratic_shape_gradients(
            centroid_barycentric,
            barycentric_gradients,
        ),
        vertex_count=int(inp.shape[0]),
        element_count=int(T_conn.shape[0]),
    )


def quadratic_phase_interpolate(alpha_quadratic, data):
    """Evaluate a P2 nodal phase field at quadrature points and centroids.

    Returns (alpha_quadrature (e, q), gradient_quadrature (e, q, 2),
    alpha_centroid (e,), gradient_centroid (e, 2)).
    """
    alpha_quadratic = alpha_quadratic.reshape(-1)
    expected = data.coordinates.shape[0]
    if alpha_quadratic.numel() != expected:
        raise ValueError(
            "quadratic phase field must contain one value per P2 node; "
            f"got {alpha_quadratic.numel()} and expected {expected}"
        )
    local_alpha = alpha_quadratic[data.connectivity]
    alpha_quadrature = torch.einsum(
        "ei,qi->eq",
        local_alpha,
        data.quadrature_shapes,
    )
    gradient_quadrature = torch.einsum(
        "ei,eqik->eqk",
        local_alpha,
        data.quadrature_shape_gradients,
    )
    alpha_centroid = torch.einsum(
        "ei,i->e", local_alpha, data.centroid_shape
    )
    gradient_centroid = torch.einsum(
        "ei,eik->ek",
        local_alpha,
        data.centroid_shape_gradients,
    )
    return alpha_quadrature, gradient_quadrature, alpha_centroid, gradient_centroid
