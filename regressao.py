# %%

import pandas as pd

df = pd.read_excel("data/dados_cerveja_nota.xlsx")
df.head()
# %%

from sklearn import linear_model

reg = linear_model.LinearRegression()
X = df[['cerveja']]
y = df['nota']

reg.fit(X, y)
# %%

a, b = reg.intercept_, reg.coef_[0]
print(a, b)
# %%

predict = reg.predict(X.drop_duplicates())
predict
# %%

import matplotlib.pyplot as plt

plt.plot(X['cerveja'], y, 'o')
plt.grid = True
plt.title('Relação cerveja vs nota')
plt.xlabel('Cerveja')
plt.ylabel('Nota')

plt.plot(X.drop_duplicates(), predict)

plt.legend(['Observado', f'y = {a:.3f} + {b:.3f}x'])
# %%
