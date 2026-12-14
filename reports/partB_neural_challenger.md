# Part B Stage 3 — PyTorch challenger

Architecture: input 37 → Linear(64) → BatchNorm → ReLU → Linear(32) → BatchNorm → ReLU → Linear(1). Hidden and output linear weights use Kaiming initialisation. Parameter count formula **4737**, PyTorch count **4737** (assertion passed). BCE-with-logits uses positive-class weighting; Adam; DataLoader batch 256; stratified 80/20 validation; ReduceLROnPlateau and early stopping (patience 8, cap 60).

| Epoch | Train loss | Validation PR-AUC | Learning rate |
|---:|---:|---:|---:|
| 1 | 1.3603 | 0.1564 | 0.001 |
| 2 | 1.1484 | 0.1935 | 0.001 |
| 3 | 1.0834 | 0.2262 | 0.001 |
| 4 | 1.0478 | 0.2421 | 0.001 |
| 5 | 1.0172 | 0.2412 | 0.001 |
| 6 | 0.9990 | 0.2526 | 0.001 |
| 7 | 0.9744 | 0.2556 | 0.001 |
| 8 | 0.9561 | 0.2534 | 0.001 |
| 9 | 0.9338 | 0.2525 | 0.001 |
| 10 | 0.9124 | 0.2517 | 0.001 |
| 11 | 0.9014 | 0.2420 | 0.0005 |
| 12 | 0.8870 | 0.2421 | 0.0005 |
| 13 | 0.8704 | 0.2382 | 0.0005 |
| 14 | 0.8764 | 0.2413 | 0.0005 |
| 15 | 0.8593 | 0.2433 | 0.00025 |

Stopped at epoch 15; best validation PR-AUC 0.2556. Reloaded state-dict logits match validation logits within 1e-6.

## Test comparison at the Stage 2 OOF-cost threshold (0.59)

| Model | PR-AUC | Recall | Precision | Cost INR / 1,000 |
|---|---:|---:|---:|---:|
| Neural network | 0.3131 | 0.6115 | 0.1758 | 5882.1 |
| Stage 2 model | 0.3408 | 0.5796 | 0.2345 | 5173.5 |


Recommendation: serve the Stage 2 XGBoost pipeline. It has higher test PR-AUC (0.3408 versus 0.3131), higher precision (0.2345 versus 0.1758) and lower operating cost (INR 5,173.5 versus INR 5,882.1 per 1,000). The neural model has slightly higher recall, but its extra operational complexity and lower precision/PR-AUC do not justify replacing the tree model; XGBoost also has the SHAP explanations from Stage 2.
