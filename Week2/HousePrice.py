from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso, Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from scipy.stats import ttest_ind

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


def inspect_data() -> None:
    #Load the housing data and print the basic inspection results
    csv_path = Path(__file__).resolve().parent / "Housing.csv"
    data = pd.read_csv(csv_path)
    print(f"Loaded: {csv_path.name} from the script's directory")
    #Show the first five rows
    print("\nFirst five rows:")
    print(data.head())
    #Show the dataset shape
    print("\nDataset shape (rows, columns):")
    print(data.shape)
    #Show the column type
    print("\nColumn types:")
    print(data.dtypes)
    #Count missing values per column    
    print("\nMissing values per column:")
    print(data.isna().sum())
    #Count duplicate rows
    duplicate_count = data.duplicated().sum()
    print(f"\nDuplicate rows: {duplicate_count}")
    #State whether the results call for any cleaning
    if data.isna().sum().sum() == 0 and duplicate_count == 0:
        print("\nCleaning check: no missing values or duplicate rows found.")
    else:
        print("\nCleaning check: review missing values and duplicate rows above.")

    # Classify the four variables requested in the exercise
    print("\nVariable classifications:")
    print("bedrooms: discrete count (number of bedrooms)")
    print("area: continuous measurement (land area; recorded as whole numbers)")
    print("airconditioning: binary categorical variable (yes/no)")
    print("furnishingstatus: ordinal categorical variable")
    print("  Suggested order: unfurnished < semi-furnished < furnished")

    # Define a question and draw a reproducible random sample of 50 rows
    question = "Are homes with air conditioning associated with different prices?"
    print("\nResearch question:")
    print(question)
    sample = data.sample(n=50, random_state=42)
    print("\nRandom sample: selected 50 rows with random_state=42")
    print(sample.head())
    print(f"Sample shape: {sample.shape}")
    print(
        "Before generalising to all homes in a city, find out where and when "
        "these records were collected, how homes were selected, and whether "
        "the dataset covers the city's housing market representatively."
    )

    # Calculate price summary statistics and the mode of bedrooms
    prices = data["price"]
    print("\nPrice summary statistics:")
    print(f"Mean: {prices.mean():,.2f}")
    print(f"Median: {prices.median():,.2f}")
    print(f"Range: {prices.max() - prices.min():,.2f}")
    print(f"Sample standard deviation: {prices.std(ddof=1):,.2f}")
    bedroom_modes = data["bedrooms"].mode()
    print("\nMode of bedrooms:")
    print(", ".join(str(value) for value in bedroom_modes))

    # Draw a histogram to inspect the distribution of house prices
    if plt is not None:
        plt.figure(figsize=(8, 5))
        plt.hist(prices, bins=20, edgecolor="black")
        plt.title("Distribution of House Prices")
        plt.xlabel("Price (CSV units)")
        plt.ylabel("Number of homes")
        plt.tight_layout()
        plt.show()
    else:
        print("Matplotlib is not installed; skipping the histogram.")
        print("Install it with: python3 -m pip install matplotlib")

    print(
        "\nTypical price: the median is more representative than the mean. "
        "The histogram is right-skewed, with a tail of expensive homes; "
        "these higher prices pull the mean above the median."
    )

    # Compare price statistics for homes with and without air conditioning
    aircon_groups = data.groupby("airconditioning")["price"].agg(
        count="count", mean="mean", median="median"
    )
    print("\nPrice comparison by air conditioning:")
    print(aircon_groups.to_string(float_format=lambda value: f"{value:,.2f}"))
    overall_mean = prices.mean()
    average_group_means = aircon_groups["mean"].mean()
    print(f"\nOverall average price: {overall_mean:,.2f}")
    print(f"Average of the two group means: {average_group_means:,.2f}")
    print(
        "The overall mean weights each air conditioning group by its number "
        "of homes. The average of the two group means gives each group equal "
        "weight, so they differ when the group sizes or means differ."
    )

    mean_price_gap = aircon_groups.loc["yes", "mean"] - aircon_groups.loc["no", "mean"]
    print(f"\nObserved mean price gap (air conditioning yes minus no): {mean_price_gap:,.2f}")
    print(
        "This difference is an association between air conditioning and "
        "price; it does not show that installing air conditioning causes the "
        "full price increase. Homes with air conditioning may also differ in "
        "area, location, bedrooms, or other features. Investigate the gap by "
        "comparing similar homes or fitting a regression model that controls "
        "for these features. A stronger causal conclusion would also require "
        "a suitable study design and information about how the homes were selected."
    )

    # Define model inputs and target for price prediction
    feature_columns = ["area", "bedrooms", "bathrooms"]
    target_column = "price"
    first_home_features = data.loc[0, feature_columns].tolist()
    print("\nPrediction model inputs and target:")
    print(f"Inputs: {feature_columns}")
    print(f"Target: {target_column}")
    print(f"First home's feature vector [area, bedrooms, bathrooms]: {first_home_features}")
    print(
        "This is a regression task because price is a numerical value, and "
        "the model predicts a continuous quantity rather than a category."
    )

    # Split into training and test sets, shuffling because rows are price-ordered
    X = data[feature_columns]
    y = data[target_column]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        shuffle=True,
    )
    print("\nTrain/test split:")
    print("Shuffled split: rows are ordered by price and there is no date column.")
    print(f"Training rows: {len(X_train)} ({len(X_train) / len(data):.1%})")
    print(f"Test rows: {len(X_test)} ({len(X_test) / len(data):.1%})")

    # Use the training-set median as a constant baseline prediction
    baseline_price = y_train.median()
    baseline_predictions = [baseline_price] * len(y_test)
    baseline_mae = mean_absolute_error(y_test, baseline_predictions)
    print("\nBaseline prediction:")
    print(f"Training-set median price: {baseline_price:,.2f}")
    print(f"Baseline test MAE: {baseline_mae:,.2f}")

    # Fit linear regression and evaluate it on the same test set
    regression_model = LinearRegression()
    regression_model.fit(X_train, y_train)
    model_predictions = regression_model.predict(X_test)
    model_mae = mean_absolute_error(y_test, model_predictions)
    model_mse = mean_squared_error(y_test, model_predictions)
    print("\nLinear regression evaluation:")
    print(f"Test MAE: {model_mae:,.2f}")
    print(f"Test MSE: {model_mse:,.2f}")

    # Show the first two test residuals and calculate their L1 and L2 norms
    actual_first_two = y_test.iloc[:2].to_numpy()
    predicted_first_two = model_predictions[:2]
    residuals = actual_first_two - predicted_first_two
    print("\nFirst two test homes (residual = actual - predicted):")
    for i, (actual, predicted, residual) in enumerate(
        zip(actual_first_two, predicted_first_two, residuals), start=1
    ):
        print(
            f"Home {i}: actual={actual:,.2f}, predicted={predicted:,.2f}, "
            f"residual={residual:,.2f}"
        )

    residual_1, residual_2 = residuals
    l1_norm = abs(residual_1) + abs(residual_2)
    l2_norm = (residual_1**2 + residual_2**2) ** 0.5
    print("\nResidual norms for the first two test homes:")
    print(f"L1 = |{residual_1:,.2f}| + |{residual_2:,.2f}| = {l1_norm:,.2f}")
    print(
        f"L2 = sqrt(({residual_1:,.2f})^2 + ({residual_2:,.2f})^2) "
        f"= {l2_norm:,.2f}"
    )

    # Print a three-sentence conclusion based on the evaluation results
    mae_difference = abs(baseline_mae - model_mae)
    if model_mae < baseline_mae:
        conclusion = [
            "The linear regression model improved on the baseline.",
            f"Its test MAE was {mae_difference:,.2f} lower than the baseline MAE.",
            "Predictions for new homes may be less reliable when their features differ from the homes in this dataset."
        ]
    elif model_mae > baseline_mae:
        conclusion = [
            "The linear regression model did not improve on the baseline.",
            f"Its test MAE was {mae_difference:,.2f} higher than the baseline MAE.",
            "Predictions for new homes may be less reliable when their features differ from the homes in this dataset."
        ]
    else:
        conclusion = [
            "The linear regression model matched the baseline.",
            "Its test MAE was the same as the baseline MAE.",
            "Predictions for new homes may be less reliable when their features differ from the homes in this dataset."
        ]

    print("\nThree-sentence conclusion:")
    print(" ".join(conclusion))

    # Welch's two-sample t-test for mean prices by air conditioning status
    prices_with_aircon = data.loc[data["airconditioning"] == "yes", "price"]
    prices_without_aircon = data.loc[data["airconditioning"] == "no", "price"]
    t_statistic, p_value = ttest_ind(
        prices_with_aircon,
        prices_without_aircon,
        equal_var=False,
    )
    print("\nWelch two-sample t-test (two-sided):")
    print("H0: Mean price is the same for homes with and without air conditioning.")
    print("H1: Mean prices differ between the two air conditioning groups.")
    print(f"t-statistic: {t_statistic:,.3f}")
    print(f"p-value: {p_value:.6g}")
    if p_value < 0.05:
        print(
            "At the 0.05 significance level, reject H0; the data provide "
            "evidence that the group mean prices differ."
        )
    else:
        print(
            "At the 0.05 significance level, do not reject H0; the data do "
            "not provide sufficient evidence that the group mean prices differ."
        )
    print(
        "Generalising this result requires knowing how the records were "
        "sampled, whether homes were selected independently and represent "
        "the target population, and whether selection could have introduced bias."
    )

    # Tune Ridge and Lasso on the training set only, with scaled inputs
    alpha_values = np.logspace(-3, 5, 30)
    ridge_pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", Ridge()),
        ]
    )
    lasso_pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", Lasso(max_iter=100_000)),
        ]
    )
    ridge_search = GridSearchCV(
        ridge_pipeline,
        {"model__alpha": alpha_values},
        cv=5,
        scoring="neg_mean_absolute_error",
    )
    lasso_search = GridSearchCV(
        lasso_pipeline,
        {"model__alpha": alpha_values},
        cv=5,
        scoring="neg_mean_absolute_error",
    )
    ridge_search.fit(X_train, y_train)
    lasso_search.fit(X_train, y_train)

    ridge_predictions = ridge_search.predict(X_test)
    lasso_predictions = lasso_search.predict(X_test)
    ridge_mae = mean_absolute_error(y_test, ridge_predictions)
    lasso_mae = mean_absolute_error(y_test, lasso_predictions)
    print("\nRidge and Lasso regularisation (5-fold CV on training data):")
    print(f"Ridge best alpha: {ridge_search.best_params_['model__alpha']:g}")
    print(f"Ridge test MAE: {ridge_mae:,.2f} (linear regression: {model_mae:,.2f})")
    print(f"Lasso best alpha: {lasso_search.best_params_['model__alpha']:g}")
    print(f"Lasso test MAE: {lasso_mae:,.2f} (linear regression: {model_mae:,.2f})")

    lasso_coefficients = lasso_search.best_estimator_.named_steps["model"].coef_
    zero_coefficient_features = [
        feature
        for feature, coefficient in zip(feature_columns, lasso_coefficients)
        if np.isclose(coefficient, 0.0, atol=1e-8, rtol=0.0)
    ]
    if zero_coefficient_features:
        print("Lasso set these coefficients to zero:", ", ".join(zero_coefficient_features))
    else:
        print("Lasso did not set any coefficients to zero at the 1e-8 tolerance.")

    # Plot area against price, using colour to compare air conditioning groups
    print(
        "\nScatterplot: each dot represents one home; its x-coordinate is "
        "area and its y-coordinate is price. Colours distinguish homes with "
        "and without air conditioning, making their area-price patterns "
        "easier to compare."
    )
    if plt is not None:
        for status, group in data.groupby("airconditioning"):
            plt.scatter(
                group["area"],
                group["price"],
                alpha=0.65,
                label=f"Air conditioning: {status}",
            )
        plt.title("House Price vs Area by Air Conditioning")
        plt.xlabel("Area (CSV units)")
        plt.ylabel("Price (CSV units)")
        plt.legend()
        plt.tight_layout()
        plt.show()
    else:
        print("Install matplotlib to display the scatterplot.")

    # Calculate the sample covariance matrix and Pearson correlation
    area_price = data[["area", "price"]]
    covariance_matrix = area_price.cov()
    correlation = area_price["area"].corr(area_price["price"])
    print("\nSample covariance matrix for area and price:")
    print(covariance_matrix.to_string(float_format=lambda value: f"{value:,.2f}"))
    print(f"Variance of area: {covariance_matrix.loc['area', 'area']:,.2f}")
    print(f"Variance of price: {covariance_matrix.loc['price', 'price']:,.2f}")
    print(f"Covariance of area and price: {covariance_matrix.loc['area', 'price']:,.2f}")
    print(f"\nPearson correlation: {correlation:.3f}")
    magnitude = abs(correlation)
    if magnitude < 0.3:
        strength = "weak"
    elif magnitude < 0.7:
        strength = "moderate"
    else:
        strength = "strong"
    direction = "positive" if correlation > 0 else "negative"
    trend = "larger" if correlation > 0 else "smaller"
    print(
        f"Interpretation: area and price have a {strength} {direction} linear "
        f"relationship; {trend} areas tend to be associated with higher "
        "prices. Correlation describes association, not causation."
    )

if __name__ == "__main__":
    inspect_data()
