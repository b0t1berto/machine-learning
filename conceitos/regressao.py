import pandas as pd
from sklearn import linear_model
from sklearn import tree
import matplotlib.pyplot as plt



df = pd.read_excel("data/dados_cerveja_nota.xlsx")
df.head()

X = df[['cerveja']]
y = df['nota']

reg = linear_model.LinearRegression()
reg.fit(X, y)

arvore_full = tree.DecisionTreeRegressor(random_state=42)
arvore_full.fit(X, y)
predict_arvore_full = arvore_full.predict(X.drop_duplicates())

arvore_D2 = tree.DecisionTreeRegressor(random_state=42, max_depth=2)
arvore_D2.fit(X, y)
predict_arvore_D2 = arvore_D2.predict(X.drop_duplicates())

a, b = reg.intercept_, reg.coef_[0]
print(a, b)

predict_reg = reg.predict(X.drop_duplicates())
predict_reg

plt.plot(X['cerveja'], y, 'o')
plt.grid = True
plt.title('Relação cerveja vs nota')
plt.xlabel('Cerveja')
plt.ylabel('Nota')

plt.plot(X.drop_duplicates(), predict_reg)
plt.plot(X.drop_duplicates(), predict_arvore_full)
plt.plot(X.drop_duplicates(), predict_arvore_D2)

plt.legend(['Observado', f'y = {a:.3f} + {b:.3f}x', 'Árvore Full', 'Árvore Depth = 2'])
