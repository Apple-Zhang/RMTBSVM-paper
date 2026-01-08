# RMTBSVM-paper
This repository contains the MATLAB implementation of [Robust Twin Bounded Support Vector Classifier With Manifold Regularization](https://ieeexplore.ieee.org/document/9789264).

## Prerequisites

- MATLAB
- The provided compiled MEX files (`.mexw64`) are for **Windows 64-bit**.
    - `libsvmread.mexw64`: For reading LibSVM format data files.
    - `cqpsor.mexw64`: Likely a Continuous Quadratic Programming solver using Successive Over-Relaxation.

## Files Description

- `demo.m`: A demonstration script that loads data, trains the model, and evaluates it.
- `ovrRMTBSVM_train.m`: The main training function implementing the OvR strategy.
- `ovrRMTBSVM_test.m`: The testing function to predict labels and calculate accuracy.
- `kernelfun.m`: Helper function to compute kernel matrices (Linear, RBF, etc.).
- `cqpsor.mexw64`: Pre-compiled solver (Windows).
- `libsvmread.mexw64`: Pre-compiled data reader (Windows).

## Usage

1. **Prepare Data**: Ensure your data is available. The demo expects a dataset (e.g., `./data/dna_scale`). *Note: The `data` folder is not included in the root file list, you may need to provide your own LibSVM formatted datasets.*

2. **Configuration**: Set the parameters in `demo.m` or your own script.

3. **Run**: Execute `demo.m` in MATLAB.

## Parameters

The `param` structure controls the algorithm:

- `param.c`: Regularization parameter.
- `param.r`: Parameter specific to the algorithm (possibly controlling the margin or twin planes).
- `param.mu`: Small positive scalar (likely for numerical stability or regularization).
- `param.epsilon`: Tolerance parameter.
- `param.kernel.type`: Kernel type (e.g., `'rbf'`, `'lin'`).
- `param.kernel.pars`: Kernel parameters (e.g., gamma/sigma for RBF).

## Notes

Since the repository only contains `.mexw64` files, running this on Linux or macOS will require recompiling the C/C++ source code for `cqpsor` and `libsvmread` if available, or finding equivalent replacements.

If you find the code useful, please cite the paper via:
```[latex]
@article{RMTBSVM2023Zhang,
  author={Zhang, Junhong and Lai, Zhihui and Kong, Heng and Shen, Linlin},
  journal={IEEE Transactions on Cybernetics}, 
  title={Robust Twin Bounded Support Vector Classifier With Manifold Regularization}, 
  year={2023},
  volume={53},
  number={8},
  pages={5135-5150},
  doi={10.1109/TCYB.2022.3160013}
}
```

## See also
- [PR-2025] The efficient and memory friendly implementation for TWSVM: [LighTwSVM](https://github.com/Apple-Zhang/LighTwSVM-paper).
- [TPAMI-2025] Joint learning framework for feature extraction and SVM classifier:
[ODSVM](https://github.com/Apple-Zhang/ODSVM-paper).
- [ICML-2025] Unified framework for kernel models: [Joker](https://github.com/Apple-Zhang/Joker-paper)