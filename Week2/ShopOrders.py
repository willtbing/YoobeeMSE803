import pandas as pd
# Bar chart of mean delivery time by shipping method.
import matplotlib.pyplot as plt
orders = pd.DataFrame({
    "Order": ["O01", "O02", "O03", "O04", "O05", "O06", "O07", "O08"],
    "Method": ["Standard", "Express", "Standard", "Express", "Standard", "Express", "Standard", "Express"],
    "Items": [1, 2, 3, 4, 2, 1, 4, 3],
    "Value": [12, 23, 31, 38, None, 15, 42, 29],
    "Delivery days": [4, 1, 3, 2, 5, 2, 4, 1],
    "Rating": ["Fair", "Excellent", "Good", "Good", "Poor", "Good", "Fair", "Excellent"],
    "Late?": ["Yes", "No", "No", "No", "Yes", "No", "Yes", "No"]
})
#Show the first five rows
print(orders.head())
#Check the column types
print(orders.dtypes)
#Count missing values
print(orders.isna().sum())
# Delivery-time summary by shipping method.
# pandas std() uses ddof=1 by default, so this is the sample standard deviation.
delivery_summary = orders.groupby("Method")["Delivery days"].agg(
    count="count",
    mean="mean",
    median="median",
    sample_std="std"
)
print("Delivery days by method:")
print(delivery_summary.round(2))
ax = delivery_summary["mean"].plot(kind="bar", color="steelblue")
ax.set_title("Mean Delivery Time by Method")
ax.set_xlabel("Shipping method")
ax.set_ylabel("Mean delivery time (days)")
ax.set_ylim(bottom=0)
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# Plot item count against order value and calculate the Pearson correlation.
complete_orders = orders[["Items", "Value"]].dropna()
correlation = complete_orders["Items"].corr(complete_orders["Value"])
orders_with_both_values = len(complete_orders)

print("Correlation between item count and order value:", round(correlation, 3))
print("Orders with both values:", orders_with_both_values)

plt.scatter(complete_orders["Items"], complete_orders["Value"])
plt.title("Item Count vs Order Value")
plt.xlabel("Number of items")
plt.ylabel("Order value")
plt.tight_layout()
plt.show()
