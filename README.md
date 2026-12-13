# Bean leaf disease classification: CNN vs transfer learning vs Vision Transformer

Computer vision project comparing deep learning models on the **iBean** dataset
(3 classes: `angular_leaf_spot`, `bean_rust`, `healthy`), then designing a hybrid **EfficientNetB0 + CBAM** attention model.

![Model comparison](docs/model_comparison.png)

## Results

| Model | Approach | Val accuracy | Test accuracy |
|---|---|---|---|
| **ViT-B/16** | pretrained Vision Transformer (KerasHub), frozen backbone + trained head | 95.9 % | **93.1 %** |
| ResNet50 | transfer learning, frozen ImageNet base | 93.9 % | 89.3 % |
| VGG16 | transfer learning, frozen ImageNet base | 91.7 % | 86.5 % |
| CNN from scratch | 3 conv blocks + BatchNorm, tuned with Keras Tuner | 88.8 % | 86.2 % |
| EfficientNetB0 + CBAM | hybrid: EfficientNetB0 + channel and spatial attention | 85.7 % | 83.8 % |

Test set: 990 images never used for training or tuning.

**Honest notes on these numbers**
- A 5-fold cross-validation pipeline is implemented, but because of Colab GPU time limits the scores above
  come from **fold 1** (CNN, VGG16, ResNet50) or a **single training run** (ViT, hybrid).
- The ablation study (EfficientNetB0 alone, + channel attention, + spatial attention, + CBAM) only finished
  the first and last configurations, after 1 epoch each. With that budget, CBAM did not beat the plain EfficientNetB0 (83.8 % vs 85.4 %).

## Pipeline

1. **Data preparation**: images resized to 128 × 128, corrupted files checked, then copied from Google Drive to the Colab disk for speed.
2. **Augmentation** (torchvision): random resized crop, horizontal flip, rotation ±20°, color jitter.
   Each split is augmented from its own original images only, up to 8,834 images in total
   (train 6,839 / validation 1,005 / test 990).
3. **Hyperparameter search** with Keras Tuner (random search on filters, dense units, dropout, learning rate).
4. **Training** with early stopping and learning-rate reduction on plateau; best weights saved per fold.
5. **Hybrid model**: EfficientNetB0 features → CBAM block (channel attention with shared MLP over average and max pooling,
   then spatial attention with a 7 × 7 convolution) → dense head.

## Run it

Open `bean_leaf_classification.ipynb` in **Google Colab** with a GPU runtime.
Download the [iBean dataset](https://github.com/AI-Lab-Makerere/ibean) into your Drive with `train/`, `validation/` and `test/` folders,
then update the `ROOT`, `AUG` and `MODELS` paths in the *Config* cell.

Main libraries: TensorFlow / Keras, Keras Tuner, KerasHub, torchvision (augmentation only), scikit-learn.

## Context

Computer Vision exam project, 5th year, VR & Game Engineering, EPI Digital School (Sousse, Tunisia), December 2026.

## Credits

Dataset: iBean by the [AI Lab, Makerere University](https://github.com/AI-Lab-Makerere/ibean) (not included in this repository).

**Author:** Rawane Ben Ismail - [LinkedIn](https://www.linkedin.com/in/rawane-ben-ismail/)
