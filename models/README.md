# Models

Trained weights (`.pt` files, 1 to 20 MB each) are **not pushed to GitHub** (see `.gitignore`).

`src/train.py` saves the best weights of each experiment here:

```
models/<model>_<protocol>[_<test variety>].pt
```

Examples: `efficientnet_b0_random.pt`, `efficientnet_b0_palm.pt`, `efficientnet_b0_variety_Khalas.pt`.

"Best" means the epoch with the highest **macro F1 on the validation set** (early stopping).

## Architectures

| Name in the code | Architecture | Pre-training | Parameters |
|---|---|---|---|
| `simple_cnn` | 4 blocks Conv-BN-ReLU-MaxPool (32→256 filters) + global average pooling + dropout + linear | none | ~0.4 M |
| `efficientnet_b0` | EfficientNet-B0, last layer replaced by a 7-class layer | ImageNet | ~4 M |
| `mobilenet_v3` | MobileNetV3-Small, last layer replaced by a 7-class layer | ImageNet | ~1.5 M |

To reuse the weights trained on Colab, download `models.zip` from Google Drive and unzip it here.
