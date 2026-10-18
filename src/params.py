"""Fixed LightGBM hyper-parameters (chosen a priori, not tuned on folds)."""
from common import SEED
PARAMS = dict(objective="cross_entropy", learning_rate=0.05, num_leaves=63, min_data_in_leaf=100,
              feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              seed=SEED, deterministic=True, force_row_wise=True, num_threads=12, verbose=-1)
ROUNDS = 800
