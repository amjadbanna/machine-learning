import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("Population.csv")
canada = df[(df['Geographic name'] == 'Canada') & (df['Sex'] == 'Both sexes')].copy()

canada['0 to 14 years (counts)'] = pd.to_numeric(canada['0 to 14 years (counts)'])
canada['15 to 64 years (counts)'] = pd.to_numeric(canada['15 to 64 years (counts)'])
canada['65 years and over (counts)'] = pd.to_numeric(canada['65 years and over (counts)'])

canada['Total'] = canada['0 to 14 years (counts)'] + canada['15 to 64 years (counts)'] + canada['65 years and over (counts)']
canada['Pct_65+'] = (canada['65 years and over (counts)'] / canada['Total']) * 100
canada['Pct_0-14'] = (canada['0 to 14 years (counts)'] / canada['Total']) * 100
canada['Pct_15-64'] = (canada['15 to 64 years (counts)'] / canada['Total']) * 100

print(','.join(map(str, canada['Pct_65+'].round(2).values)))

max_year = canada.loc[canada['Pct_65+'].idxmax(), 'Census Years']
print(int(max_year))

is_increasing = (canada['Pct_65+'].diff().dropna() >= 0).all()
print('Yes' if is_increasing else 'No')

years = canada['Census Years'].values
plt.bar(years, canada['Pct_0-14'], label='0-14')
plt.bar(years, canada['Pct_15-64'], bottom=canada['Pct_0-14'], label='15-64')
plt.bar(years, canada['Pct_65+'], bottom=canada['Pct_0-14'] + canada['Pct_15-64'], label='65+')
plt.xlabel('Census Year')
plt.ylabel('Percentage of Population')
plt.title('Canadian Population Distribution by Age Group (1921-2011)')
plt.legend()
plt.show()