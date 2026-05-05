import pandas as pd

data = {'Male': [18, 32, 25], 'Female': [22, 28, 30]}
df = pd.DataFrame(data, index=['Underweight', 'Target', 'Overweight'])

print(df)

total = df.values.sum()

print(f"Overweight: {df.loc['Overweight'].sum() / total:.2f}")
print(f"Male: {df['Male'].sum() / total:.2f}")
print(f"Overweight Male: {df.loc['Overweight', 'Male'] / total:.2f}")
print(f"Target or Female: {(df.loc['Target'].sum() + df['Female'].sum() - df.loc['Target', 'Female']) / total:.2f}")