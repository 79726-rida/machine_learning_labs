"""Expected shape/range schema for the raw Fashion-MNIST images and labels."""

IMAGE_SHAPE = (28, 28)
PIXEL_RANGE = (0, 255)  # raw PIL/uint8 range, before ToTensor/Normalize
LABEL_RANGE = (0, 9)
EXPECTED_TRAIN_ROWS = 60000
EXPECTED_TEST_ROWS = 10000
