import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.regression.xgboost_reg import reg_xgboost as chosen            # selected by lowest CV RMSE
from src.regression.reg_common import OUTPUT_DIR, REG_CAT, REG_NUM, TARGET, get_split

ARTIFACT_DIR = Path(__file__).resolve().parents[3] / "artifacts"
MODEL_FILE = ARTIFACT_DIR / "regression_model.joblib"


def main():
    best = json.loads((OUTPUT_DIR / f"{chosen.NAME}_best_params.json").read_text())["best_params"]
    X_train, X_test, y_train, y_test = get_split()

    pipe = chosen.build_model().set_params(**best)
    t0 = time.time()
    pipe.fit(X_train, y_train)
    fit_time = round(time.time() - t0, 1)

    pred = pipe.predict(X_test)
    metrics = {
        "model": chosen.NAME,
        "test_MAE": round(mean_absolute_error(y_test, pred), 3),
        "test_RMSE": round(float(np.sqrt(mean_squared_error(y_test, pred))), 3),
        "test_R2": round(r2_score(y_test, pred), 3),
        "n_train": len(X_train), "n_test": len(X_test),
        "final_fit_time_s": fit_time,
        "best_params": best,
    }
    print(metrics)

    # Save the metrics and the fitted pipeline (preprocessing + model together)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "final_test_metrics.json").write_text(json.dumps(metrics, indent=2))
    joblib.dump({"pipeline": pipe, "target": TARGET,
                 "num_features": REG_NUM, "cat_features": REG_CAT,
                 "model_name": chosen.NAME}, MODEL_FILE)

    # Sanity check: the saved artifact must load and reproduce the same predictions
    loaded = joblib.load(MODEL_FILE)["pipeline"]
    assert np.allclose(loaded.predict(X_test.head(50)), pred[:50]), "artifact mismatch"
    print(f"saved -> {MODEL_FILE}  (reload check passed)")


if __name__ == "__main__":
    main()