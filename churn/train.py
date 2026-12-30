# %%
import pandas as pd
from sklearn import model_selection

pd.options.display.max_columns = 500
pd.options.display.max_rows = 500

df = pd.read_csv("../data/abt_churn.csv")
df.head()
# %%

oot = df[df['dtRef'] == df['dtRef'].max()].copy()
# %%

df_train =  df[df['dtRef'] < df['dtRef'].max()].copy()
# %%

features = df_train.columns[2:-1]
target = 'flagChurn'

X, y = df_train[features], df_train[target]
# %%

# SAMPLE
x_train, x_test, y_train, y_test = model_selection.train_test_split(X, y,
                                                                    random_state=42,
                                                                    train_size=0.2,
                                                                    stratify=y)

