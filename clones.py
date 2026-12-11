import pandas as pd
import pyarrow.parquet as pq

df = pq.read_table("data/dados_clones.parquet").to_pandas()
df.head()

df["General Jedi encarregado"].unique()

features = ["Massa(em kilos)", "Estatura(cm)"]
target = "Status "

x = pd.get_dummies(df[features])
y = df[target]

from sklearn import tree

model = tree.DecisionTreeClassifier(random_state=42)
model.fit(x, y)

import matplotlib.pyplot as plt

plt.figure(dpi=400)

tree.plot_tree(model,
               feature_names=features,
               class_names=model.classes_,
               max_depth=3,
               filled=True)
