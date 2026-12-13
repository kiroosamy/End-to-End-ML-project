# Ridge Regression (tuned version of the linear baseline)
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scipy.stats import loguniform
from sklearn.linear_model import Ridge

from reg_common import get_split
from reg_tuning import run_tuned_model

NAME = "Ridge_tuned"
PARAM_DIST = {
    "alpha": loguniform(1e-3, 1e3),   # regularization strength
}
N_ITER = 20


def run(data=None):
    return run_tuned_model(NAME, Ridge(), PARAM_DIST, data or get_split(), n_iter=N_ITER)


if __name__ == "__main__":
    run()
