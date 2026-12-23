import pytest
import torch

from preprocessing import NUM_PIXELS, ValidationError, validate_and_reshape


def test_valid_input_reshapes_correctly():
    pixels = [0.0] * NUM_PIXELS
    tensor = validate_and_reshape(pixels)
    assert tensor.shape == (1, 1, 28, 28)
    assert tensor.dtype == torch.float32


def test_wrong_length_rejected():
    with pytest.raises(ValidationError):
        validate_and_reshape([0.0] * 10)


def test_non_list_rejected():
    with pytest.raises(ValidationError):
        validate_and_reshape("not a list")


def test_non_numeric_value_rejected():
    pixels = [0.0] * (NUM_PIXELS - 1) + ["x"]
    with pytest.raises(ValidationError):
        validate_and_reshape(pixels)


def test_out_of_range_value_rejected():
    pixels = [0.0] * (NUM_PIXELS - 1) + [100.0]
    with pytest.raises(ValidationError):
        validate_and_reshape(pixels)


def test_boundary_values_accepted():
    pixels = [-6.0] * (NUM_PIXELS // 2) + [6.0] * (NUM_PIXELS - NUM_PIXELS // 2)
    tensor = validate_and_reshape(pixels)
    assert tensor.shape == (1, 1, 28, 28)
