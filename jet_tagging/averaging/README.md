# Averaging trained jet taggers

Run these commands in Bash from the repository root. Each model needs its
own environment and trained weights. For Table 6 without checkpoints, use
the [archived measurements](../../README.md#reproduce-the-jet-summaries-on-a-cpu).

## ParticleNet-Lite

Use Python 3.11 and the [EnergyFlow test split](../README.md#data-and-environment).
Set `QG` to the NPZ directory and `WEIGHTS` to the directory containing
`seed42/best.weights.h5` through `seed50/best.weights.h5`.

```bash
python -m pip install tensorflow==2.15.1 keras==2.15.0 numpy==1.26.4 scipy==1.17.1 scikit-learn==1.3.2
git clone https://github.com/wenjie271/ParticleNet.git ../ParticleNet
git -C ../ParticleNet checkout --detach 597f0c531a0829bee20b74763f3eac61ab1faae9

# Check one model on 64 jets
python jet_tagging/averaging/particlenet.py --model-dir ../ParticleNet \
  --data "$QG" --weights "$WEIGHTS/seed42/best.weights.h5" \
  --limit 64 --views 2 --out results/particlenet_quick

# Table 6 and the controls discussed below it
python jet_tagging/averaging/particlenet.py --model-dir ../ParticleNet \
  --data "$QG" --weights "$WEIGHTS"/seed{42..50}/best.weights.h5 \
  --out results/particlenet
```

The script assigns consecutive seed numbers in argument order, starting
at `--first-seed` (default 42). The full run uses 200,000 test jets per
checkpoint. Keep the 100 particles with the highest original transverse
momentum, padding short jets with zeros. The script preserves this order
and rebuilds features after each transformation.

| Method | Views and scoring |
| --- | --- |
| Rotations and boosts | Average 128 softmax predictions per method with the training convention for the sign of the pseudorapidity difference. |
| Lab controls | Use the identity alone, average it with the z reflection, or average all four views (identity, y, z, yz). |
| Collider frame | Align the jet, then use the identity or the same four views. |
| Rest frame | Use one or all four right-handed sign choices and boost to 525 GeV transverse momentum. For seven jets with undefined frames, the original run used the corresponding collider views. |

For the lab and both frames, omit the sign adjustment and average the
quark-minus-gluon logits before applying the sigmoid. [Transformation
lists](transforms.py) are fixed across jets and seeds. SO(2) angles are
equally spaced. SO(3) uses Haar rotations with a fixed lab beam and seed 42.
Longitudinal and transverse boosts use seeds 314 and 42. Draw rapidity from
a centered Gaussian, rejecting values outside the window. The standard
deviation and absolute bound are (0.3, 0.3) for Table 6 and (0.05, 0.2)
for its caption.

### Read the outputs

- `per_seed.csv` gives AUC, accuracy, gluon rejection at 30% and 50% quark
  efficiency, corrected errors, new errors and the net change. Rejection
  can be infinite on small samples.
- `summary.csv` gives means, sample standard deviations and paired changes
  with 95% Student-t intervals across seeds. Multiply AUC changes and limits
  by 10,000 for Table 6. Mean AUCs are 0.899058 for the baseline, 0.899606
  for four lab views and 0.899488 for four collider views.
- `contrasts.csv` gives the three paired log-odds AUC comparisons in the text.

The table displays the native softmax baseline. Frame and lab comparisons
use `frame_raw`, the same baseline reconstructed from log-odds. Accuracy
thresholds the float32 quark probability at 0.5. Error counts compare class
probabilities for rotations and boosts and use the logit sign for frames
and lab controls. Rounding at 0.5 can change one decision.

### Fit compatible weights

Use the external `get_particle_net_lite` factory with two point coordinates,
seven features, one mask channel and outputs ordered gluon then quark.
[features](particlenet.py) with `reflect_eta=True` gives the training inputs.
Particle IDs supply masses and masks only. For seeds 42–50, use categorical
cross-entropy, shuffled batches of 1,024 and AdamW with weight decay 0.0001.
Interpolate the learning rate linearly per update through 0.0005, 0.005,
0.0005 and 0.000001 over 12, 12 and 6 epochs. Save the first checkpoint
with the highest validation accuracy. Retraining can change the results.

## Particle Transformer

Use a CUDA GPU and the upstream Weaver environment. The original run used
Python 3.8 and PyTorch 2.4.1 with CUDA 12.1. The exact Weaver version was
not recorded. The command uses the upstream lower bound.

```bash
python -m pip install torch==2.4.1 numpy==1.24.4 pyarrow==17.0.0 uproot==5.1.2 \
  scikit-learn==1.3.2 'weaver-core>=0.4' requests tqdm
git clone https://github.com/wenjie271/particle_transformer.git ../particle_transformer
git -C ../particle_transformer checkout --detach 2925bdb249e8ef78560cc2b9b651eda3615da8c7
PART=$(cd ../particle_transformer && pwd)
(cd "$PART" && python get_datasets.py QuarkGluon)
```

Set `PREFIX` to the fine-tuned checkpoint path ending in `net`, without
`_best_epoch_state.pt`. To fit a replacement, remove `--in-memory` from the
upstream `train_QuarkGluon.sh` and run `bash train_QuarkGluon.sh ParT-FineTune kinpid`
in that checkout. This fine-tunes `models/ParT_kinpid.pt` on 18 files with
one ninth held out for validation. The paper used one checkpoint from epoch
15. Its training seed is unknown.

```bash
python jet_tagging/averaging/part.py --repo "$PART" \
  --data "$PART/datasets/QuarkGluon" --prefix "$PREFIX" --out results/part.csv
```

The two Parquet test files contain 199,998 jets with massless four-vectors
and particle identities. The script preserves particle order, updates the
kinematics and averages 32 quark probabilities per method on GPU 0 with
mixed precision. NaN score pairs receive equal probabilities. Allow space
beside the CSV for one transformed test set. AUC rounds to 0.9149 for the
baseline, SO(2) and both narrow boosts, and 0.9092 for SO(3).
