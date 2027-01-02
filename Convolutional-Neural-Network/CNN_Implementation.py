"""
Convolutional Layer Implementation From Scratch

Dependencies:
- Python Standard Library
- NumPy
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple
import numpy as np


def validate_positive(name: str, value: int) -> None:
    """Validate That A Parameter Is A Positive Integer."""
    if not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} Must Be A Positive Integer")


def validate_non_negative(name: str, value: int) -> None:
    """Validate That A Parameter Is A Non-Negative Integer."""
    if not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} Muse Be A Non-Negative Integer")


@dataclass
class InputLayer:
    """Represents The Input Image Dimensions"""
    height: int
    width: int
    channels: int

    def __post_init__(self) -> None:
        validate_positive("height", self.height)
        validate_positive("width", self.width)
        validate_positive("channels", self.channels)

    @property
    def shape(self) -> Tuple[int, int, int]:
        return self.height, self.width, self.channels

    def __str__(self) -> str:
        return f"Input Layer: {self.height}x{self.width}x{self.channels}"


# Convolution layer: stores configuration and parameters; the forward pass is not implemented yet.
class ConvolutionalLayer:
    """Configuration And Parameter Storage For A Convolution Layer"""

    def __init__(self, input_channels: int, filters: int, kernel_size: int, stride: int = 1, padding: int = 0, bias: bool = True) -> None:
        validate_positive("input_channels", input_channels)
        validate_positive("filters", filters)
        validate_positive("kernel_size", kernel_size)
        validate_positive("stride", stride)
        validate_non_negative("padding", padding)

        self.input_channels = input_channels
        self.filters = filters
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.use_bias = bias

        self.weights = np.zeros((filters, input_channels, kernel_size, kernel_size))
        self.bias = np.zeros(filters) if bias else None

    def output_shape(self, height: int, width: int) -> Tuple[int, int, int]:
        """Calculate Output Feature Map Dimensions"""
        out_height = ((height - self.kernel_size + 2 * self.padding) // self.stride) + 1
        out_width = ((width - self.kernel_size + 2 * self.padding) // self.stride) + 1

        if out_height <= 0 or out_width <= 0:
            raise ValueError("Invalid Convolution Parameters For Input Size")

        return out_height, out_width, self.filters

    def __str__(self) -> str:
        return (
            f"Conv Layer: {self.filters} Filters, "
            f"{self.kernel_size}x{self.kernel_size}, "
            f"Stride={self.stride}, Padding={self.padding}"
        )


class PoolingLayer:
    """Max or Average Pooling Layer Configuration"""

    VALID_TYPES = {"max", "avg", "max_global", "global_avg"}

    def __init__(self, kernel_size: int, stride: int = 2, padding: int = 0, pooling_type: str = "max") -> None:
        validate_positive("kernel_size", kernel_size)
        validate_positive("stride", stride)
        validate_non_negative("padding", padding)

        pooling_type = pooling_type.lower()

        if pooling_type not in self.VALID_TYPES:
            raise ValueError(f"Invalid Pooling Type. Choose From {self.VALID_TYPES}")

        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.pooling_type = pooling_type

    def output_shape(self, height: int, width: int) -> Tuple[int, int]:
        """Calculate Output Spatial Dimensions"""
        if self.pooling_type in {"max_global", "global_avg"}:
            return 1, 1

        out_height = ((height - self.kernel_size + 2 * self.padding) // self.stride) + 1
        out_width = ((width - self.kernel_size + 2 * self.padding) // self.stride) + 1

        if out_height <= 0 or out_width <= 0:
            raise ValueError("Invalid Pooling Parameters For Input Size")

        return out_height, out_width

    def __str__(self) -> str:
        return (
            f"Pooling Layer: {self.pooling_type}, "
            f"{self.kernel_size}x{self.kernel_size}, "
            f"stride={self.stride}"
        )


class FullyConnectedLayer:
    """Fully Connected Neural Network Layer"""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = True,
    ) -> None:
        validate_positive("input_size", input_size)
        validate_positive("output_size", output_size)

        self.input_size = input_size
        self.output_size = output_size
        self.use_bias = bias

        self.weights = np.random.randn(input_size, output_size) * 0.01

        self.bias = np.zeros(output_size) if bias else None

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Perform Flattening And Linear Transformation"""
        x = x.reshape(-1)

        if x.size != self.input_size:
            raise ValueError(
                f"Expected input size {self.input_size}, got {x.size}"
            )

        output = x @ self.weights

        if self.bias is not None:
            output += self.bias

        return output

    def __str__(self) -> str:
        return f"Fully Connected Layer: {self.input_size}->{self.output_size}"