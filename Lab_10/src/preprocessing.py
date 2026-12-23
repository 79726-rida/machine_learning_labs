import torch

IMG_SIZE = 28
NUM_PIXELS = IMG_SIZE * IMG_SIZE

# Input is expected pre-normalized with the same stats used in training
# (mean=0.2860, std=0.3530 on [0,1] pixels), so the theoretical range is
# about -0.81 to 2.02. A wider bound catches obviously wrong input (raw
# 0-255 pixels, garbage) without rejecting legitimate normalized values.
MIN_VAL = -6.0
MAX_VAL = 6.0


class ValidationError(ValueError):
    pass


def validate_and_reshape(pixels):
    if not isinstance(pixels, list):
        raise ValidationError("pixels must be a list")
    if len(pixels) != NUM_PIXELS:
        raise ValidationError(f"expected {NUM_PIXELS} values (28x28), got {len(pixels)}")

    for v in pixels:
        if not isinstance(v, (int, float)):
            raise ValidationError("all pixel values must be numeric")
        if v < MIN_VAL or v > MAX_VAL:
            raise ValidationError(f"pixel value {v} out of expected range [{MIN_VAL}, {MAX_VAL}]")

    tensor = torch.tensor(pixels, dtype=torch.float32).reshape(1, 1, IMG_SIZE, IMG_SIZE)
    return tensor
