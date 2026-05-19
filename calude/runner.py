import sys; sys.path.insert(0, '.')
import pandas as pd
from recommender import Recommender

df = pd.read_csv('sample_datasets/benchmark_10_products_with_exog_FIXED.csv')
df['ds'] = pd.to_datetime(df['ds'], format='%Y-%m-%d', errors='coerce')

rec = Recommender()
for category in df['product'].unique():
    print(f'\n>>> CATEGORY: {category}')
    subset = df[df['product'] == category].copy()
    result = rec.recommend(subset, target_col='y', datetime_col='ds',
                           exog_cols=["promo","price"], frequency='W')
    result.print_report()




### for single file 

# import sys; sys.path.insert(0, '.')
# import pandas as pd
# from recommender import Recommender

# df = pd.read_csv('sample_datasets\benchmark_10_products..csv')

# rec = Recommender()
# result = rec.recommend(df, target_col='y', datetime_col='ds', exog_cols=[], frequency='W')
# result.print_report()



# ### print report with exog_cols only data report
# import sys; sys.path.insert(0, '.')

# import pandas as pd
# from diagnostics import TimeSeriesDiagnostics

# df = pd.read_csv('sample_datasets/benchmark_10_products_with_exog_FIXED.csv')
# df['ds'] = pd.to_datetime(df['ds'],dayfirst=True, format='%Y-%m-%d', errors='coerce')

# diag = TimeSeriesDiagnostics()

# for category in df['product'].unique():
#     print(f'\n>>> CATEGORY: {category}')
    
#     subset = df[df['product'] == category].copy()

#     fp = diag.analyze(
#         source=subset,
#         target_col='y',
#         datetime_col='ds',
#         exog_cols=["promo", "price"],
#         frequency='W'
#     )

#     summary = diag.summary(fp)

#     print(summary)