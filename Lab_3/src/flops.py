"""Hand-calculated FLOPs using the Ch. 4 formulas from the lab manual.

Linear:  2 * in * out
Conv2d:  2 * K * K * C_in * C_out * H_out * W_out
Attention (per encoder layer, sequence length `seq`):
    QKV projections: 2 * seq * d_model * 3 * d_model
    Attention scores (Q @ K^T): 2 * seq^2 * d_model
    Weighted sum (scores @ V): 2 * seq^2 * d_model
    Output projection: 2 * seq * d_model * d_model
    Feed-forward (two linear layers): 2 * seq * d_model * dim_ff * 2
"""

from models import D_MODEL, NUM_PATCHES, PATCH_SIZE


def linear_flops(in_f, out_f):
    return 2 * in_f * out_f


def conv2d_flops(k, c_in, c_out, h_out, w_out):
    return 2 * k * k * c_in * c_out * h_out * w_out


def attention_layer_flops(seq, d_model, dim_ff):
    qkv_proj = 2 * seq * d_model * 3 * d_model
    attn_scores = 2 * seq * seq * d_model
    weighted_sum = 2 * seq * seq * d_model
    out_proj = 2 * seq * d_model * d_model
    ffn = 2 * seq * d_model * dim_ff * 2
    breakdown = {
        "qkv_proj": qkv_proj,
        "attn_scores": attn_scores,
        "weighted_sum": weighted_sum,
        "out_proj": out_proj,
        "ffn": ffn,
    }
    return sum(breakdown.values()), breakdown


def mlp_hand_flops():
    layers = {
        "fc1 (784->256)": linear_flops(784, 256),
        "fc2 (256->128)": linear_flops(256, 128),
        "fc3 (128->10)": linear_flops(128, 10),
    }
    return sum(layers.values()), layers


def cnn_hand_flops():
    layers = {
        "conv1 (1->16, 28x28)": conv2d_flops(3, 1, 16, 28, 28),
        "conv2 (16->32, 14x14)": conv2d_flops(3, 16, 32, 14, 14),
        "fc (1568->10)": linear_flops(32 * 7 * 7, 10),
    }
    return sum(layers.values()), layers


def attention_hand_flops(num_layers=2, nhead=4, dim_ff=128):
    patch_embed = 2 * NUM_PATCHES * (PATCH_SIZE * PATCH_SIZE) * D_MODEL
    layer_total, layer_breakdown = attention_layer_flops(NUM_PATCHES, D_MODEL, dim_ff)
    classifier = linear_flops(D_MODEL, 10)
    layers = {"patch_embed": patch_embed}
    for i in range(num_layers):
        for name, val in layer_breakdown.items():
            layers[f"encoder_layer{i}_{name}"] = val
    layers["classifier (64->10)"] = classifier
    total = patch_embed + num_layers * layer_total + classifier
    return total, layers


HAND_FLOPS = {
    "MLP": mlp_hand_flops,
    "CNN": cnn_hand_flops,
    "Attention": attention_hand_flops,
}

# One representative layer of each type, as asked for in the lab manual.
SINGLE_LAYER_EXAMPLES = {
    "Linear (784->256, from MLP fc1)": linear_flops(784, 256),
    "Conv2d (1->16, 3x3, 28x28, from CNN conv1)": conv2d_flops(3, 1, 16, 28, 28),
    "Attention encoder layer (seq=16, d_model=64, dim_ff=128)": attention_layer_flops(
        NUM_PATCHES, D_MODEL, 128
    )[0],
}
