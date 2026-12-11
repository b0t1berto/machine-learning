import pandas as pd

df = pd.read_excel("data/dados_cerveja.xlsx")
df.head()

features = ["temperatura", "copo", "espuma", "cor"]
target = "classe"

x = df[features]
y = df[target]

x = x.replace({
    "sim": 1, "não": 0,
    "mud": 1, "pint": 2,
    "clara": 1, "escura": 2
    })

from sklearn import tree

model = tree.DecisionTreeClassifier(random_state=42)
model.fit(x, y)

import matplotlib.pyplot as plt

plt.figure(dpi=400)

tree.plot_tree(model,
               feature_names=features,
               class_names=model.classes_,
               filled=True)
