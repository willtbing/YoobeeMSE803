import pandas as pd
sales = pd.DataFrame({    
	"month": ["Jan", "Feb", "Mar", "Apr", "May", "Jun"],    
	"sales_k": [80, 85, 82, 95, 110, 130],
	"products_sold": [120, 128, 125, 143, 165, 190]
})
# Calculate sum sales
sum = sales["sales_k"].sum()
# Find the Lowest sales value
lowest_sales = sales["sales_k"].min()
# Find the row index of the highest sales
lowest_index = sales["sales_k"].idxmin()
# Find the corresponding month
lowest_month = sales.loc[lowest_index, "month"]
# Display results
print("Lowest-sales month:", lowest_month)
print("Sum of the sales:", sum)
sales["average_price"] = sales["sales_k"] * 1000 / sales["products_sold"]
print("Average sale price per product by month:")
for i, row in sales.iterrows():
    print(f"{row['month']}: ${row['average_price']:.2f}")

