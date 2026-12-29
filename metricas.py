from sklearn import tree, metrics, naive_bayes, linear_model
import matplotlib.pyplot as plt
import pandas as pd

url = "https://docs.google.com/spreadsheets/d/1YQBQ3bu1TCmgrRch1gzW5O4Jgc8huzUSr7VUkxg0KIw/export?gid=283387421&format=csv"
df = pd.read_csv(url)
df = df.replace({'Sim': 1, 'Não': 0})

num_vars = [
    'Curte games?',
    'Curte futebol?',
    'Curte livros?',
    'Curte jogos de tabuleiro?',
    'Curte jogos de fórmula 1?',
    'Curte jogos de MMA?',
    'Idade'
]

dummy_vars = [
    'Como conheceu o Téo Me Why?',
    'Quantos cursos acompanhou do Téo Me Why?',
    'Estado que mora atualmente',
    'Área de Formação',
    'Tempo que atua na área de dados',
    'Posição da cadeira (senioridade)'
]

df_analise = pd.get_dummies(df[dummy_vars]).astype(int)
df_analise[num_vars] = df[num_vars].copy()
df_analise['Pessoa feliz'] = df['Você se considera uma pessoa feliz?'].copy()

features = df_analise.columns[:-1].tolist()
X = df_analise[features]
y = df_analise['Pessoa feliz']

arvore = tree.DecisionTreeClassifier(random_state=42,
                                     min_samples_leaf=7)

naive = naive_bayes.GaussianNB()
naive.fit(X, y)
arvore.fit(X, y)

reg = linear_model.LogisticRegression()
reg.fit(X, y)

arvore_predict = arvore.predict(X)
arvore_predict

df_predict = df_analise[['Pessoa feliz']].copy()

df_predict['predict'] = arvore_predict
df_predict['proba'] = arvore.predict_proba(X)[:,1]

df_predict['predict_naive'] = naive.predict(X)
df_predict['proba_naive'] = naive.predict_proba(X)[:,1]

df_predict['predict_reg'] = reg.predict(X)
df_predict['proba_reg'] = reg.predict_proba(X)[:,1]

acc_arvore = metrics.accuracy_score(df_predict['Pessoa feliz'], df_predict['predict'])
precisao_arvore = metrics.precision_score(df_predict['Pessoa feliz'], df_predict['predict'])
recall_arvore = metrics.recall_score(df_predict['Pessoa feliz'], df_predict['predict'])
roc = metrics.roc_curve(df_predict['Pessoa feliz'], df_predict['proba'])
auc = metrics.roc_auc_score(df_predict['Pessoa feliz'], df_predict['proba'])

acc_naive = metrics.accuracy_score(df_predict['Pessoa feliz'], df_predict['predict_naive'])
precisao_naive = metrics.precision_score(df_predict['Pessoa feliz'], df_predict['predict_naive'])
recall_naive = metrics.recall_score(df_predict['Pessoa feliz'], df_predict['predict_naive'])
roc_naive = metrics.roc_curve(df_predict['Pessoa feliz'], df_predict['proba_naive'])
auc_naive = metrics.roc_auc_score(df_predict['Pessoa feliz'], df_predict['proba_naive'])

acc_reg = metrics.accuracy_score(df_predict['Pessoa feliz'], df_predict['predict_reg'])
precisao_reg = metrics.precision_score(df_predict['Pessoa feliz'], df_predict['predict_reg'])
recall_reg = metrics.recall_score(df_predict['Pessoa feliz'], df_predict['predict_reg'])
roc_reg = metrics.roc_curve(df_predict['Pessoa feliz'], df_predict['proba_reg'])
auc_reg = metrics.roc_auc_score(df_predict['Pessoa feliz'], df_predict['proba_reg'])

plt.figure(dpi=400)

plt.plot(roc[0], roc[1])
plt.plot(roc_naive[0], roc_naive[1])
plt.plot(roc_reg[0], roc_reg[1])

plt.grid(True)
plt.title("ROC Curve")
plt.xlabel("1 - especificidade")
plt.ylabel("Recall")

plt.legend([f"Árvore: {auc:.2f}", f"Naive: {auc_naive:.2f}", f"Reg: {auc_reg:.2f}"])

pd.Series({"model": reg, "features": features}).to_pickle("model_feliz.pkl")
