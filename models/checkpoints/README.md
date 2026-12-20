# Checkpoints

Trained weights of the final PMRT model (seed 42), 5-fold subject-wise cross-validation on the CAP Sleep Database.

```
models/checkpoints/seed42/
├── fold0/  best_stress.pt  best_dis.pt
├── fold1/  ...
├── fold2/  ...
├── fold3/  ...
└── fold4/  ...
```

- `best_stress.pt`: weights with the best validation stress score (HR and RMSSD heads, stage head).
- `best_dis.pt`: weights with the best subject-level validation disorder loss (disorder head).

Fold k was trained without the test subjects of fold k, so evaluate fold k on its own test subjects only. The folds are fixed by `FOLD_FILE_SEED = 42`.

Loading example:

```python
import torch
from models.model import PMRTTemporal

ck = torch.load("models/checkpoints/seed42/fold0/best_stress.pt", map_location="cpu")
model = PMRTTemporal(L=12, stage_head=True)
model.load_state_dict(ck["model"])     # the file stores {"model": state_dict, "epoch": int}
# forward(x, mask): x is (N, 2, 625) windows in row-major order of mask (B, 12); see src/eval.py predict()
model.eval()
```

Resume files (`last.pt`) are not included.
