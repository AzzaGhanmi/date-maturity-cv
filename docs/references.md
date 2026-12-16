# References

## Dataset

1. H. Altaheri, M. Alsulaiman, M. Faisal, G. Muhammad. *Date Fruit Dataset for Automated Harvesting and Visual Yield Estimation*. IEEE DataPort, 2019. DOI: [10.21227/x46j-sk98](https://doi.org/10.21227/x46j-sk98). License: Creative Commons Attribution.
2. H. Altaheri, M. Alsulaiman, G. Muhammad, S. U. Amin, M. Bencherif, M. Mekhtiche. "Date Fruit Dataset for Intelligent Harvesting". *Data in Brief*, vol. 26, 104514, 2019. DOI: [10.1016/j.dib.2019.104514](https://doi.org/10.1016/j.dib.2019.104514)
3. H. Altaheri, M. Alsulaiman, G. Muhammad. "Date Fruit Classification for Robotic Harvesting in a Natural Environment Using Deep Learning". *IEEE Access*, vol. 7, pp. 117115-117133, 2019. DOI: [10.1109/ACCESS.2019.2936536](https://doi.org/10.1109/ACCESS.2019.2936536). *Defines the labelling rules of the 7 maturity stages and reports the reference results on this dataset.*

## Architectures

4. M. Tan, Q. V. Le. "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks". *ICML*, 2019. [arXiv:1905.11946](https://arxiv.org/abs/1905.11946)
5. A. Howard et al. "Searching for MobileNetV3". *ICCV*, 2019. [arXiv:1905.02244](https://arxiv.org/abs/1905.02244)
6. K. He, X. Zhang, S. Ren, J. Sun. "Deep Residual Learning for Image Recognition". *CVPR*, 2016. [arXiv:1512.03385](https://arxiv.org/abs/1512.03385) *(background on deep CNNs and transfer learning)*

## Explainability

7. R. R. Selvaraju et al. "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization". *ICCV*, 2017. [arXiv:1610.02391](https://arxiv.org/abs/1610.02391)

## Evaluation methodology and data leakage

8. S. Kapoor, A. Narayanan. "Leakage and the reproducibility crisis in machine-learning-based science". *Patterns*, vol. 4, no. 9, 2023. DOI: [10.1016/j.patter.2023.100804](https://doi.org/10.1016/j.patter.2023.100804) *(why images of the same group must not be split between training and testing)*

## Related data (future work)

9. "Dataset of Deglet Nour date palm bunches for smart harvesting". *Data in Brief*, vol. 63, 112217, 2025. DOI: [10.1016/j.dib.2025.112217](https://doi.org/10.1016/j.dib.2025.112217) *(Tunisian variety, labelled for branch and keypoint detection, not maturity: a possible target for testing generalization)*

## Software

10. A. Paszke et al. "PyTorch: An Imperative Style, High-Performance Deep Learning Library". *NeurIPS*, 2019. Also torchvision (pre-trained ImageNet weights).
11. F. Pedregosa et al. "Scikit-learn: Machine Learning in Python". *JMLR*, vol. 12, 2011. (metrics, stratified split)
12. G. Bradski. "The OpenCV Library". *Dr. Dobb's Journal*, 2000. (colour analysis, Grad-CAM overlay)
