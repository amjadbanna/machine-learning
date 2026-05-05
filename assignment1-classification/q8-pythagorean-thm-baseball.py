import pandas as pd
import numpy as np

df = pd.read_csv('standings.csv')

df['ScoringRatio'] = df['Runs Scored'] / df['Runs Allowed']
df['PredictedWinningPercentage'] = df['ScoringRatio']**2 / (1 + df['ScoringRatio']**2)
df['ActualWinningPercentage'] = df['Wins'] / (df['Wins'] + df['Losses'])
df['AbsoluteError'] = np.abs(df['PredictedWinningPercentage'] - df['ActualWinningPercentage'])

print(df.head())

mad = df['AbsoluteError'].mean()
print(f"\n{mad:.6f}")

if mad < 0.02:
    print("yes")
else:
    print("no")