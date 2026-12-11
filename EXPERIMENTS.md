# Experiment log

It is already at the root of your repository; fill it in as you go.

**What counts as a step.** One change to the data handling, the network, the
training or the prediction, applied on top of the previous step, with the
reason you expected it to help. Another seed, a rerun or the same change twice
is not a step. An ensemble counts once, however many models are in it.

**What counts as an improvement.** The out-of-fold RMSE of the four
`group_strict` folds (the four `*_val.csv` files pooled, `eval_ok` rows) is
lower than the step before. The leaderboard does not count here.

The signature needs at least four steps that improved, in one chain from the
reference to your selected submission. Steps that did not help stay in the
table, marked "no", and the next step builds on the last one that did.

| # | change | why I expected it to help | config | fold 0 | fold 1 | fold 2 | fold 3 | out-of-fold | kept? |
|---|---|---|---|---|---|---|---|---|---|
| 0 | the reference, your own run (about 0.194) | the starting point | `configs/reference.yaml` | 0.1736 | 0.1845 | 0.2329 | 0.1755 | 0.1953 | yes |
| 1 | 30 epochs instead of 12 | at epoch 12 the training RMSE (0.186) is still above the validation RMSE: the network underfits, so it needs longer training | `configs/epochs.yaml` | 0.1624 | 0.1701 | 0.2172 | 0.1729 | 0.1845 | yes |
| 2 | twice the widths, stem stride 2, 50 epochs, lr 4e-3, weight decay 0.01 | more weights and more channels and a finer stem keep more of the blur detail, and the bigger net needs more epochs | `configs/width.yaml` | 0.1554 | 0.1688 | 0.2174 | 0.1653 | 0.1809 | yes |
| 3 | 1024 px input instead of 768 (stem stride 4, lr 2e-3) | the label is about fine blur, a higher resolution keeps more of it | `configs/high_res2.yaml` | 0.1528 | 0.1650 | 0.2084 | 0.1649 | 0.1765 | yes |
| 4 | residual blocks | skip connections make a deeper network easier to train | `configs/res50.yaml` | 0.1641 | 0.1682 | 0.2221 | 0.1647 | 0.1839 | no |
| 5 | residual blocks + dropout 0.2 | the residual network overfit | `configs/res50_drop.yaml` | 0.1554 | 0.1573 | 0.2161 | 0.1596 | 0.1769 | no |
| 6 | a ResNet from scratch (768 px, widths 32-256, dropout 0.2, batch 16) | a standard deeper architecture instead of the small CNN | `configs/resnet.yaml` | 0.1552 | 0.1671 | 0.2150 | 0.1630 | 0.1790 | no |
| 7 | ImageNet-pretrained ResNet-18 backbone (lr 3e-4, batch 8, dropout 0.2) | too few photos to learn good features from scratch, pretrained edge and texture filters transfer to blur detection | `configs/resnet_pre.yaml` | 0.1178 | 0.1382 | 0.1580 | 0.1230 | 0.1359 | yes |
| 8 | ResNet-34 backbone, EMA of the weights (decay 0.999), lr 2e-4 | validation jumped between epochs, so averaging the weights should smooth that out also bigger capacity | `configs/resnet_preema.yaml` | 0.1154 | 0.1252 | 0.1465 | 0.1216 | 0.1288 | yes |

Step 7 trained before `src/model.py` was switched to ResNet-34, it reproduces with the code at commit `b44793f`.

**Selected submission:** step 8, `submissions/resnet_preema.csv`, public RMSE 0.13982,
checkpoint `models/resnet_preema/smallcnn_1024_foldall_seed42.pt`.