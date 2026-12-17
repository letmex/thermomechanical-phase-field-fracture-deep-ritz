"""TrainableReLU MLP and Xavier initialization.

The same MLP class serves the mechanics, phase and temperature networks.

Units: none (pure parameterization).
Adapted from the public code of Manav et al. (2024), GPL-3.0:
source/network.py::TrainableReLU / NeuralNet / init_xavier.  The public
network outputs three channels (u, v, alpha); with a separate phase network
the mechanics network outputs only (N_u, N_v).
"""

import numpy as np
import torch
import torch.nn as nn


class TrainableReLU(nn.Module):
    """ReLU with a trainable slope: relu(coeff * x), coeff initialized at 3."""

    def __init__(self, init_coeff):
        super().__init__()
        self.coeff = nn.Parameter(torch.tensor(init_coeff))

    def forward(self, x):
        activation = nn.ReLU()
        return activation(self.coeff * x)


class MechanicsNet(nn.Module):
    """Plain MLP: input layer, (n_hidden - 1) hidden layers, output layer,
    each followed by an independent TrainableReLU (output layer has none)."""

    def __init__(self, input_dimension, output_dimension, n_hidden_layers, neurons,
                 init_coeff=3.0):
        super().__init__()
        self.input_dimension = input_dimension
        self.output_dimension = output_dimension
        self.neurons = neurons
        self.n_hidden_layers = n_hidden_layers
        self.init_coeff = init_coeff
        self.name_activation = "TrainableReLU"

        self.input_layer = nn.Linear(self.input_dimension, self.neurons)
        self.hidden_layers = nn.ModuleList(
            [nn.Linear(self.neurons, self.neurons) for _ in range(n_hidden_layers - 1)]
        )
        self.output_layer = nn.Linear(self.neurons, self.output_dimension)
        self.activations = nn.ModuleList(
            [TrainableReLU(init_coeff) for _ in range(n_hidden_layers)]
        )

    def forward(self, x):
        x = self.activations[0](self.input_layer(x))
        for j, layer in enumerate(self.hidden_layers):
            x = self.activations[j + 1](layer(x))
        return self.output_layer(x)


def init_xavier(model):
    """Activation-aware Xavier initialization (bias zero).

    TrainableReLU gain = leaky_relu gain with parameter sqrt(coeff^2 - 1),
    as in the public code.  All tmcore networks (mechanics, phase
    and temperature) use TrainableReLU.
    """
    activation = model.name_activation
    init_coeff = model.init_coeff

    def init_weights(m):
        if type(m) == nn.Linear and m.weight.requires_grad and m.bias.requires_grad:
            if activation == "TrainableReLU":
                g = nn.init.calculate_gain("leaky_relu", np.sqrt(init_coeff**2 - 1.0))
                torch.nn.init.xavier_uniform_(m.weight, gain=g)
                m.bias.data.fill_(0)

    model.apply(init_weights)


def zero_output_layer(model, bias_value=0.0):
    """Zero the output layer (weights and bias)."""
    output_layer = getattr(model, "output_layer", None)
    if not isinstance(output_layer, nn.Linear):
        raise ValueError("zero_output_layer requires a model with a linear output_layer")
    with torch.no_grad():
        output_layer.weight.zero_()
        if output_layer.bias is not None:
            output_layer.bias.fill_(float(bias_value))
