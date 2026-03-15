# EyeDisease Workspace Deep Documentation

Generated on: 2026-03-15

## 1. PROJECT OVERVIEW
- **Inferred purpose:** Train and compare multiple deep-learning image classifiers for retinal disease recognition (4 classes: cataract, diabetic_retinopathy, glaucoma, normal).
- **Project type:** Deep Learning / Computer Vision / Medical Image Classification.
- **Primary use case:** Benchmark custom CNN, deformable CNN, and transfer-learning baselines (ResNet18/ResNet50) on the same dataset split and select best checkpoints by validation accuracy.
- **Tech stack summary:** PyTorch, torchvision, sklearn metrics, matplotlib, seaborn, tqdm, NumPy, Jupyter notebooks.



## 3. ENVIRONMENT & DEPENDENCIES
### 3.1 Imported Libraries (Union Across All Notebooks)
- `from pathlib import Path`
- `from sklearn.metrics import confusion_matrix, classification_report`
- `from torch.utils.data import DataLoader`
- `from torch.utils.data import DataLoader, random_split`
- `from torchvision import datasets, transforms`
- `from torchvision import datasets, transforms, models`
- `from torchvision.ops import DeformConv2d`
- `from tqdm import tqdm`
- `import matplotlib.pyplot as plt`
- `import numpy as np`
- `import os`
- `import random`
- `import seaborn as sns`
- `import shutil`
- `import torch`
- `import torch.nn as nn`
- `import torch.optim as optim`

### 3.2 Inferred Runtime Requirements
- Python 3.x (likely 3.9+ based on modern PyTorch/torchvision usage).
- PyTorch + torchvision compatible build.
- scikit-learn, matplotlib, seaborn, tqdm, numpy.
- Jupyter Notebook environment.

### 3.3 Dependency/Environment Files Present
- No `requirements.txt`, `environment.yml`, `pyproject.toml`, `Pipfile`, or `setup.py` were found.

### 3.4 Hardware Expectations
- All training notebooks use `torch.device("cuda" if torch.cuda.is_available() else "cpu")`.
- GPU is optional but strongly recommended for ResNet and DeformConv2d training speed.
- CUDA is used implicitly when available; no explicit mixed precision logic is present.

## 4. DATASET DETAILS
- **Raw dataset root:** `EyeDiseaseData/` with class folders `cataract`, `diabetic_retinopathy`, `glaucoma`, `normal`.
- **Split dataset root:** `dataset_split/` with `train/`, `val/`, `test/`, each containing the same 4 class folders.
- **Loaders:** `ImageFolder` with `DataLoader`.
- **Base image size:** `224x224` in all model notebooks.
- **Batch size:** `32` in all notebooks.
- **Augmentations:** CNN/DeformCNN use Resize+ToTensor; ResNet notebooks add RandomHorizontalFlip and RandomRotation(10).
- **Normalization:** None found.

### 4.1 Class Counts in Raw Dataset
| Class | Count |
|---|---:|
| cataract | 1038 |
| diabetic_retinopathy | 1098 |
| glaucoma | 1007 |
| normal | 1074 |

### 4.2 Split Counts
| Split/Class | Count |
|---|---:|
| train/cataract | 726 |
| train/diabetic_retinopathy | 768 |
| train/glaucoma | 704 |
| train/normal | 751 |
| val/cataract | 156 |
| val/diabetic_retinopathy | 165 |
| val/glaucoma | 151 |
| val/normal | 161 |
| test/cataract | 156 |
| test/diabetic_retinopathy | 165 |
| test/glaucoma | 152 |
| test/normal | 162 |

## 5. MODEL ARCHITECTURES (for every model found)
### 5.1 SimpleCNN (`CNN.ipynb`)
- Input: `[N,3,224,224]` -> Conv(3,32) + ReLU + Pool -> `[N,32,112,112]` -> Conv(32,64)+ReLU+Pool -> `[N,64,56,56]` -> Conv(64,128)+ReLU+Pool -> `[N,128,28,28]` -> Flatten -> Linear(100352,256) -> ReLU -> Dropout(0.5) -> Linear(256,4).
- Approx params: ~25.73M.
### 5.2 DeformableCNN (`DeformCNN.ipynb`)
- Three `DeformConvBlock`s with offset conv + DeformConv2d + ReLU + MaxPool.
- Shape progression: `[N,3,224,224]` -> `[N,32,112,112]` -> `[N,64,56,56]` -> `[N,128,28,28]` -> FC head identical to SimpleCNN.
- Dropout: 0.5, Approx params: ~25.75M.
### 5.3 ResNet18 (`resnet18.ipynb`)
- `models.resnet18(pretrained=True)` with `fc` replaced by `Linear(in_features,4)`; output logits `[N,4]`; approx params ~11.18M.
### 5.4 ResNet50 (`resnet50.ipynb`)
- `models.resnet50(pretrained=True)` with `fc` replaced by `Linear(in_features,4)`; output logits `[N,4]`; approx params ~23.52M.
### 5.5 Model Differences
- CNN baseline uses standard convolutions; DeformCNN uses learned offset sampling; ResNets use pretrained residual backbones.

## 6. TRAINING PIPELINE
- Common logic in all model notebooks: train loop + validation loop per epoch, save best checkpoint on validation accuracy improvement.
- Loss: `CrossEntropyLoss`; Optimizer: `Adam(lr=1e-4)`; Epochs: `15`; Batch size: `32`.
- Scheduler: none; explicit early stopping patience: none; checkpointing: best `val_acc` only.

## 7. EVALUATION & METRICS
- Best model checkpoint is loaded after training.
- Test predictions computed with `torch.no_grad()` and argmax over logits.
- Metrics: confusion matrix and classification report (precision/recall/F1/support).
- Visuals: seaborn heatmaps + training curves in most notebooks.
- Ensemble strategy: not implemented.

### 7.1 Model-Wise Test Metrics (from notebook classification reports)
| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Support |
|---|---:|---:|---:|---:|---:|---:|
| SimpleCNN (`CNN.ipynb`) | 0.84 | 0.83 | 0.83 | 0.83 | 0.83 | 635 |
| DeformableCNN (`DeformCNN.ipynb`) | 0.83 | 0.84 | 0.83 | 0.83 | 0.83 | 635 |
| ResNet18 (`resnet18.ipynb`) | 0.94 | 0.94 | 0.94 | 0.94 | 0.94 | 635 |
| ResNet50 (`resnet50.ipynb`) | 0.95 | 0.95 | 0.95 | 0.95 | 0.95 | 635 |

### 7.2 Quick Ranking by Accuracy
1. ResNet50: 0.95
2. ResNet18: 0.94
3. SimpleCNN: 0.84
4. DeformableCNN: 0.83

## 8. EVERY FUNCTION & CLASS
| Notebook | Class/Function | Purpose | Parameters | Return | Logic Summary |
|---|---|---|---|---|---|
| CNN.ipynb | `SimpleCNN.__init__` | Build feature extractor + classifier. | `num_classes=4` | None | Defines 3 conv blocks and FC head with dropout. |
| CNN.ipynb | `SimpleCNN.forward` | Forward inference. | `x` tensor | logits `[N,4]` | Pass through `features` then `classifier`. |
| DeformCNN.ipynb | `DeformConvBlock.__init__` | Build deformable block. | `in_channels,out_channels` | None | Defines offset conv, deform conv, ReLU, pool. |
| DeformCNN.ipynb | `DeformConvBlock.forward` | Apply deformable block ops. | `x` tensor | feature map | Offset prediction -> deform conv -> ReLU -> pool. |
| DeformCNN.ipynb | `DeformableCNN.__init__` | Build full deformable classifier. | `num_classes=4` | None | Stacks 3 deform blocks + FC head. |
| DeformCNN.ipynb | `DeformableCNN.forward` | Forward inference. | `x` tensor | logits `[N,4]` | Sequential blocks then FC layers. |
- No standalone helper functions (`def ...`) are defined outside class methods.

## 9. VARIABLE & CONSTANT REFERENCE
| Name | Purpose | Type/Shape |
|---|---|---|
| `device` | Compute backend selector | `torch.device` |
| `train_dir`,`val_dir`,`test_dir` | Data split paths | `str` |
| `transform` | Image preprocessing/augmentation | `transforms.Compose` |
| `train_loader`,`val_loader`,`test_loader` | Batch iterators | DataLoader (`bs=32`) |
| `model` | Current network | `nn.Module` |
| `criterion` | Loss function | `CrossEntropyLoss` |
| `optimizer` | Optimizer | Adam |
| `num_epochs` | Training epochs | `int` (`15`) |
| `best_val_acc` | Checkpoint trigger metric | `float` |
| `all_preds`,`all_labels` | Evaluation vectors | list[int] |
| `cm` | Confusion matrix | `ndarray[4,4]` |

**Hardcoded constants:** image size `(224,224)`, batch size `32`, LR `1e-4`, epochs `15`, dropout `0.5`, split ratios `(0.7,0.15,0.15)`.

## 10. DATA FLOW DIAGRAM (text-based)
```text
Raw images (EyeDiseaseData/<class>)
  -> Data.ipynb split logic (shuffle + copy files)
  -> dataset_split/{train,val,test}/<class>
  -> ImageFolder + transforms -> DataLoader batches
  -> Model forward (CNN / DeformCNN / ResNet18 / ResNet50)
  -> Loss + backward + Adam (train path)
  -> Validation accuracy each epoch
  -> Save best checkpoint (*.pth)
  -> Reload best checkpoint -> test inference
  -> Confusion matrix + classification report
```

## 11. FILE-BY-FILE DEEP ANALYSIS
### 11.1 .ipynb files
- `Data.ipynb`: handles dataset splitting and loader prototyping; writes folder-based split with class-preserving structure.
- `CNN.ipynb`: baseline custom CNN experiment with checkpointing and confusion-matrix/report evaluation.
- `DeformCNN.ipynb`: deformable convolution experiment, same train/eval workflow as baseline.
- `resnet18.ipynb`: transfer-learning baseline using pretrained ResNet18 and replaced classifier head.
- `resnet50.ipynb`: end-to-end one-cell transfer-learning pipeline using pretrained ResNet50.
### 11.2 .md files
- `info.md`: this documentation artifact.
### 11.3 .pth files
- `best_cnn_model.pth` (103142874 bytes): model state_dict checkpoint; loaded in corresponding notebook for evaluation.
- `best_dcnn_model.pth` (103209030 bytes): model state_dict checkpoint; loaded in corresponding notebook for evaluation.
- `best_resnet18_model.pth` (44794598 bytes): model state_dict checkpoint; loaded in corresponding notebook for evaluation.
- `best_resnet50_model.pth` (94386402 bytes): model state_dict checkpoint; loaded in corresponding notebook for evaluation.
### 11.4 Requested but absent file types
- No `.py`, `.txt`, `.yaml/.yml`, `.json` (standalone), or `.csv` files found.

## 12. MODEL FILES & CHECKPOINTS
| Checkpoint | Architecture | Produced in | Loaded in |
|---|---|---|---|
| `best_cnn_model.pth` | SimpleCNN | `CNN.ipynb` | `CNN.ipynb` |
| `best_dcnn_model.pth` | DeformableCNN | `DeformCNN.ipynb` | `DeformCNN.ipynb` |
| `best_resnet18_model.pth` | ResNet18 | `resnet18.ipynb` | `resnet18.ipynb` |
| `best_resnet50_model.pth` | ResNet50 | `resnet50.ipynb` | `resnet50.ipynb` |

## 13. KNOWN ISSUES & BUGS
1. Missing deterministic seed setup for split/training reproducibility.
2. Missing input normalization despite pretrained ResNet usage.
3. No LR scheduler or explicit early stopping (only best-val checkpoint).
4. Duplicate best-model load cell in `resnet18.ipynb`.
5. Heavy notebook-inline logic; low modularity/testability.
6. No class weighting or imbalance handling strategy.

## 14. IMPROVEMENT SUGGESTIONS
1. Add deterministic seeds and deterministic CUDA flags for reproducibility.
2. Add `Normalize(mean,std)` for all model pipelines.
3. Add LR scheduling and early stopping patience.
4. Refactor notebooks into reusable Python modules + config-driven experiments.
5. Add richer metrics (macro-F1, balanced accuracy, ROC-AUC) and persistent metric logs.
6. Add mixed precision and data-loader optimizations for GPU efficiency.

## 15. GLOSSARY
| Term | Meaning |
|---|---|
| CNN | Convolutional neural network for image representation learning. |
| Deformable Convolution | Convolution with learned offsets for adaptive receptive fields. |
| ResNet | Residual network using skip connections for deep architectures. |
| Transfer Learning | Fine-tuning a pretrained model on a new target dataset. |
| ImageFolder | Dataset class mapping subfolder names to labels. |
| DataLoader | Mini-batch iterator with optional shuffling. |
| CrossEntropyLoss | Multi-class classification objective. |
| Adam | Adaptive stochastic optimization algorithm. |
| Confusion Matrix | Table of predicted vs true class counts. |
| Classification Report | Precision/Recall/F1/support summary. |

## Appendix A: Per-Notebook Import/Class/Function Inventory
| Notebook | Imports | Classes | Functions |
|---|---|---|---|
| CNN.ipynb | from sklearn.metrics import confusion_matrix, classification_report; from torch.utils.data import DataLoader; from torchvision import datasets, transforms; from tqdm import tqdm; import matplotlib.pyplot as plt; import numpy as np; import seaborn as sns; import torch; import torch.nn as nn; import torch.optim as optim | SimpleCNN | __init__, forward |
| Data.ipynb | from pathlib import Path; from torch.utils.data import DataLoader, random_split; from torchvision import datasets, transforms; import os; import random; import shutil; import torch | (none) | (none) |
| DeformCNN.ipynb | from sklearn.metrics import confusion_matrix, classification_report; from torch.utils.data import DataLoader; from torchvision import datasets, transforms; from torchvision.ops import DeformConv2d; from tqdm import tqdm; import matplotlib.pyplot as plt; import numpy as np; import seaborn as sns; import torch; import torch.nn as nn; import torch.optim as optim | DeformableCNN, DeformConvBlock | __init__, forward |
| resnet18.ipynb | from sklearn.metrics import confusion_matrix, classification_report; from torch.utils.data import DataLoader; from torchvision import datasets, transforms, models; from tqdm import tqdm; import matplotlib.pyplot as plt; import numpy as np; import seaborn as sns; import torch; import torch.nn as nn; import torch.optim as optim | (none) | (none) |
| resnet50.ipynb | from sklearn.metrics import confusion_matrix, classification_report; from torch.utils.data import DataLoader; from torchvision import datasets, transforms, models; from tqdm import tqdm; import matplotlib.pyplot as plt; import numpy as np; import seaborn as sns; import torch; import torch.nn as nn; import torch.optim as optim | (none) | (none) |

