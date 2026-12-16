# %%
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_excel("data/dados_cerveja_nota.xlsx")
df

df['Aprovado'] = (df['nota'] >= 6).astype(int)
df
# %%

plt.plot(df['cerveja'], df['Aprovado'], 'o', color='royalblue')
plt.title('Relação cerveja vs aprovação')
plt.xlabel('Cervejas')
plt.ylabel('Aprovado')
# %%

from sklearn import linear_model
from sklearn import tree
from sklearn import naive_bayes

reg = linear_model.LogisticRegression(penalty=None,
                                      fit_intercept=True,)
reg.fit(df[['cerveja']], df['Aprovado'])
reg_predict = reg.predict(df[['cerveja']].drop_duplicates())
reg_proba = reg.predict_proba(df[['cerveja']].drop_duplicates())[:,1]

arvore_full = tree.DecisionTreeClassifier(random_state=42)
arvore_full.fit(df[['cerveja']], df['Aprovado'])
arvore_full_predict = arvore_full.predict(df[['cerveja']].drop_duplicates())
arvore_full_proba = arvore_full.predict_proba(df[['cerveja']].drop_duplicates())[:,1]

arvore_d2 = tree.DecisionTreeClassifier(random_state=42, max_depth=2)
arvore_d2.fit(df[['cerveja']], df['Aprovado'])
arvore_d2_predict = arvore_d2.predict(df[['cerveja']].drop_duplicates())
arvore_d2_proba = arvore_d2.predict_proba(df[['cerveja']].drop_duplicates())[:,1]

nb = naive_bayes.GaussianNB()
nb.fit(df[['cerveja']], df['Aprovado'])
nb_predict = nb.predict(df[['cerveja']].drop_duplicates())
nb_proba = nb.predict_proba(df[['cerveja']].drop_duplicates())[:,1]
# %%

plt.figure(dpi=400)
plt.plot(df['cerveja'], df['Aprovado'], 'o', color='royalblue')
plt.title('Relação cerveja vs aprovação')
plt.xlabel('Cervejas')
plt.ylabel('Aprovado')

plt.plot(df[['cerveja']].drop_duplicates(), reg_predict, color='green')
plt.plot(df[['cerveja']].drop_duplicates(), reg_proba, color='orange')

#plt.plot(df[['cerveja']].drop_duplicates(), arvore_full_predict, color='purple')
#plt.plot(df[['cerveja']].drop_duplicates(), arvore_full_proba, color='brown')

#plt.plot(df[['cerveja']].drop_duplicates(), arvore_d2_predict, color='darkgreen')
#plt.plot(df[['cerveja']].drop_duplicates(), arvore_d2_proba, color='lightgreen')

plt.plot(df[['cerveja']].drop_duplicates(), nb_predict, color='darkblue')
plt.plot(df[['cerveja']].drop_duplicates(), nb_proba, color='lightblue')

plt.hlines(0.5, xmin=df['cerveja'].min(), xmax=df['cerveja'].max(), color='red', linestyles='--')
plt.legend(['Observado',
            'Regressão Logística',
            'Probabilidade Regressão Logística',
            #'Árvore Full Predict',
            #'Árvore Full Probabilidade',
            #'Árvore D2 Predict',
            #'Árvore D2 Probabilidade'
            'Naive Bayes',
            'Probabilidade Naive Bayes'])
# %%
