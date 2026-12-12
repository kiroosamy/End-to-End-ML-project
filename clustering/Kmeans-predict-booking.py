
from pathlib import Path
import sys

import joblib
import pandas as pd


# 1. PROJECT PATHS

# The prediction file is inside the clustering folder.
# Go one level up to reach the main project folder.

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Add the main project folder to Python path
# so we can import src.base_preprocessor.

sys.path.insert(0, str(PROJECT_ROOT))

RESULTS_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "clustering"
    / "results"
)

MODEL_PATH = RESULTS_DIR / "kmeans_model.pkl"

PREPROCESSOR_PATH = RESULTS_DIR / "kmeans_preprocessor.pkl"


# 2. IMPORT PREPROCESSING FUNCTIONS

from src.base_preprocessor import (
    add_base_features,
    MONTH_MAP,
)


# 3. SELECTED FEATURES
# Must be exactly the same features used during training.

NUM_FEATURES = [
    "LeadTime",
    "ADR",
    "TotalNights",
    "TotalGuests",
    "Children",
    "TotalOfSpecialRequests",
    "IsRepeatedGuest",
    "PrevCancelRatio",
    "RequiredCarParkingSpaces",
    "ArrivalMonthSin",
    "ArrivalMonthCos",
]

CAT_FEATURES = [
    "MarketSegment",
    "CustomerType",
    "DepositType",
    "Meal",
]


# 4. LOAD TRAINED MODEL AND PREPROCESSOR

def load_saved_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            "Trained K-Means model was not found. "
            "Run python clustering/kmeans.py first."
        )

    if not PREPROCESSOR_PATH.exists():

        raise FileNotFoundError(
            "Saved preprocessor was not found. "
            "Run python clustering/kmeans.py first."
        )

    model = joblib.load(MODEL_PATH)

    preprocessor = joblib.load(PREPROCESSOR_PATH)

    return model, preprocessor


# 5. GET NUMERICAL INPUT

def get_number(prompt, allow_float=False):

    while True:

        try:

            value = input(prompt)

            if allow_float:
                number = float(value)
            else:
                number = int(value)

            if number < 0:

                print("Please enter a non-negative value.")

                continue

            return number

        except ValueError:

            print("Invalid input. Please enter a valid number.")


# 6. GET CATEGORICAL INPUT

def get_category(prompt):

    while True:

        value = input(prompt).strip()

        if value:

            return value

        print("This field cannot be empty.")


# 7. ENTER NEW BOOKING DATA

def get_booking_data():

    print("\nEnter the new booking information:\n")

    booking = {}

    booking["LeadTime"] = get_number(
        "Lead Time (days): "
    )

    booking["ADR"] = get_number(
        "ADR (average daily rate): ",
        allow_float=True,
    )

    booking["StaysInWeekendNights"] = get_number(
        "Weekend Nights: "
    )

    booking["StaysInWeekNights"] = get_number(
        "Week Nights: "
    )

    booking["Adults"] = get_number(
        "Number of Adults: "
    )

    booking["Children"] = get_number(
        "Number of Children: "
    )

    booking["Babies"] = get_number(
        "Number of Babies: "
    )

    total_guests = (
        booking["Adults"]
        + booking["Children"]
        + booking["Babies"]
    )

    if total_guests == 0:

        raise ValueError(
            "A booking must contain at least one guest."
        )

    booking["TotalOfSpecialRequests"] = get_number(
        "Total Special Requests: "
    )

    while True:

        repeated = get_number(
            "Is Repeated Guest? (0 = No, 1 = Yes): "
        )

        if repeated in [0, 1]:

            booking["IsRepeatedGuest"] = repeated

            break

        print("Please enter 0 or 1.")

    booking["PreviousCancellations"] = get_number(
        "Previous Cancellations: "
    )

    booking["PreviousBookingsNotCanceled"] = get_number(
        "Previous Bookings Not Canceled: "
    )

    booking["RequiredCarParkingSpaces"] = get_number(
        "Required Car Parking Spaces: "
    )

    booking["ArrivalDateMonth"] = get_category(
        "Arrival Month (e.g. January): "
    ).capitalize()

    if booking["ArrivalDateMonth"] not in MONTH_MAP:

        raise ValueError(
            "Invalid month. Use a full English month name."
        )

    booking["MarketSegment"] = get_category(
        "Market Segment: "
    )

    booking["CustomerType"] = get_category(
        "Customer Type: "
    )

    booking["DepositType"] = get_category(
        "Deposit Type: "
    )

    booking["Meal"] = get_category(
        "Meal Type: "
    )

    # Required by add_base_features.
    # These columns are not selected as K-Means input features.

    booking["Agent"] = "No_Agent"

    booking["Company"] = "No_Company"

    return booking


# 8. PREPARE BOOKING FOR PREDICTION

def prepare_booking(booking, preprocessor):

    new_booking_df = pd.DataFrame([booking])

    # Apply the same feature engineering used during training.

    new_booking_df = add_base_features(new_booking_df)

    selected_features = NUM_FEATURES + CAT_FEATURES

    new_booking_df = new_booking_df[selected_features]

    # Use transform, NOT fit_transform.
    # We must use the already fitted training preprocessor.

    X_new = preprocessor.transform(new_booking_df)

    return X_new


# 9. PREDICT CLUSTER

def predict_booking():

    model, preprocessor = load_saved_model()

    booking = get_booking_data()

    X_new = prepare_booking(
        booking,
        preprocessor,
    )

    predicted_cluster = model.predict(X_new)[0]

   
    print(
        f"This booking belongs to Cluster {predicted_cluster}"
    )

   


# 10. MAIN

def main():

    predict_booking()


if __name__ == "__main__":

    main()
