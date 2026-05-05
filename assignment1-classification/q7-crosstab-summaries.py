import pandas as pd

df = pd.read_csv('q7-crosstab-data.csv')
month_names = {1: 'Jan', 2: 'Feb', 3: 'Mar', 4: 'Apr', 5: 'May', 6: 'Jun',
               7: 'Jul', 8: 'Aug', 9: 'Sep', 10: 'Oct', 11: 'Nov', 12: 'Dec'}
df['month'] = df['month'].map(month_names)

crosstab1 = pd.crosstab(df['month'], df['duration'])
crosstab2 = pd.crosstab(df['year'], df['month'])

html = f"""<!DOCTYPE html>
<html>
<head>
    <title>Crosstab Summaries</title>
</head>
<body>
    <h2>Months by Duration</h2>
    {crosstab1.to_html()}
    
    <h2>Year by Month</h2>
    {crosstab2.to_html()}
</body>
</html>
"""

with open('q7-crosstab-summaries.html', 'w') as f:
    f.write(html)