"""Avalie ao menos tres metaestimadores (algoritmos) classificadores e selecione aquele com o melhor desempenho
Voce deve demonstrar:
        a)      O fluxo de procedimentos ate o treinamento do modelo (pipeline)
        b)      Acuracia global, acuracia por classes (use a matriz de confusao para tanto) e a medida f1-score
        c)      Justificar qual e o modelo mais adequado para possivel implantacao"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import classification_report, ConfusionMatrixDisplay, f1_score
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt

# CARREGAMENTO DOS DADOS
dados = pd.read_csv('winequality-merged.csv', sep=';')

# SEPARACAO DAS VARIAVEIS
target = 'quality'

X = dados.drop(columns=[target])
y = dados[target]

# TRAIN TEST SPLIT (holdout estratificado)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# MODELO 1: REGRESSAO LOGISTICA
# Usei o pipeline aqui pq o logistic regression precisa do StandardScaler
# Vai dar erro de convergencia pois as classes de qualidade 
# nao sao linearmente separaveis no espaco de features, não tem muito oq fazer

lr_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('lr', LogisticRegression(
        solver='saga',
        max_iter=5000, 
        C=1.0,
        class_weight='balanced',
        random_state=42
    ))
])

lr_pipeline.fit(X_train, y_train)
y_pred_lr = lr_pipeline.predict(X_test)

acuracia_lr = lr_pipeline.score(X_test, y_test)
f1_lr = f1_score(y_test, y_pred_lr, average='weighted')
f1_macro_lr = f1_score(y_test, y_pred_lr, average='macro')
mae_lr = np.mean(np.abs(y_test.values - y_pred_lr))

print(f"\n   Acuracia global:     {acuracia_lr:.4f}")
print(f"   F1-score weighted:  {f1_lr:.4f}")
print(f"   F1-score macro:     {f1_macro_lr:.4f}")
print(f"   MAE de classes:     {mae_lr:.4f}")
print("\n   Relatorio por classe (precisao, recall, f1):")
print(classification_report(y_test, y_pred_lr, zero_division=0))

# Salvar matriz de confusao
ConfusionMatrixDisplay.from_estimator(lr_pipeline, X_test, y_test, cmap='Blues', values_format='d')
plt.title("Matriz de Confusao - Regressao Logistica")
plt.savefig("regressao_logistica_confusion_matrix.png")
plt.close()

# MODELO 2: RANDOM FOREST
rf = RandomForestClassifier(
    n_estimators=200,
    max_features='sqrt',
    n_jobs=-1,
    class_weight='balanced',
    random_state=42
)

rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

acuracia_rf = rf.score(X_test, y_test)
f1_rf = f1_score(y_test, y_pred_rf, average='weighted')
f1_macro_rf = f1_score(y_test, y_pred_rf, average='macro')
mae_rf = np.mean(np.abs(y_test.values - y_pred_rf))

print(f"\n   Acuracia global:     {acuracia_rf:.4f}")
print(f"   F1-score weighted:  {f1_rf:.4f}")
print(f"   F1-score macro:     {f1_macro_rf:.4f}")
print(f"   MAE de classes:     {mae_rf:.4f}")
print("\n   Relatorio por classe (precisao, recall, f1):")
print(classification_report(y_test, y_pred_rf, zero_division=0))

# Salvar matriz de confusao
ConfusionMatrixDisplay.from_estimator(rf, X_test, y_test, cmap='Blues', values_format='d')
plt.title("Matriz de Confusao - Random Forest")
plt.savefig("random_forest_confusion_matrix.png")
plt.close()

# MODELO 3: HISTGRADIENTBOOSTINGCLASSIFIER
# Usei porque é um boosting moderno, eficiente e com bom desempenho em dados tabulares. 
# Ele constrói histogramas para acelerar o treinamento e reduzir o uso de memória, além de lidar bem com classes desbalanceadas usando class_weight='balanced'. 

hgb = HistGradientBoostingClassifier(
    max_iter=500,
    learning_rate=0.1,
    max_leaf_nodes=63,
    min_samples_leaf=10,
    early_stopping=False, # NAO TENHO MEDO DE OVERFITTING
    validation_fraction=0.15,
    n_iter_no_change=20,
    class_weight='balanced',
    random_state=42
)

hgb.fit(X_train, y_train)
y_pred_hgb = hgb.predict(X_test)

acuracia_hgb = hgb.score(X_test, y_test)
f1_hgb = f1_score(y_test, y_pred_hgb, average='weighted')
f1_macro_hgb = f1_score(y_test, y_pred_hgb, average='macro')
mae_hgb = np.mean(np.abs(y_test.values - y_pred_hgb))

print(f"\n   Acuracia global:     {acuracia_hgb:.4f}")
print(f"   F1-score weighted:  {f1_hgb:.4f}")
print(f"   F1-score macro:     {f1_macro_hgb:.4f}")
print(f"   MAE de classes:     {mae_hgb:.4f}")
print("\n   Relatorio por classe (precisao, recall, f1):")
print(classification_report(y_test, y_pred_hgb, zero_division=0))

# Salvar matriz de confusao
ConfusionMatrixDisplay.from_estimator(hgb, X_test, y_test, cmap='Blues', values_format='d')
plt.title("Matriz de Confusao - HistGradientBoosting")
plt.savefig("histgradientboosting_confusion_matrix.png")
plt.close()

# COMPARACAO FINAL E JUSTIFICATIVA
print("   COMPARACAO FINAL DOS TRES MODELOS")

print(f"\n   {'Modelo':<35} {'Acuracia':<10} {'F1-w':<8} {'F1-macro':<10} {'MAE':<8}")
print(f"   {'-'*35} {'-'*10} {'-'*8} {'-'*10} {'-'*8}")
print(f"   {'Regressao Logistica (Pipeline)':<35} {acuracia_lr:<10.4f} {f1_lr:<8.4f} {f1_macro_lr:<10.4f} {mae_lr:<8.4f}")
print(f"   {'Random Forest':<35} {acuracia_rf:<10.4f} {f1_rf:<8.4f} {f1_macro_rf:<10.4f} {mae_rf:<8.4f}")
print(f"   {'HistGradientBoosting':<35} {acuracia_hgb:<10.4f} {f1_hgb:<8.4f} {f1_macro_hgb:<10.4f} {mae_hgb:<8.4f}")

modelos = [
    ('Regressao Logistica', acuracia_lr, f1_lr, f1_macro_lr, mae_lr),
    ('Random Forest',       acuracia_rf, f1_rf, f1_macro_rf, mae_rf),
    ('HistGradientBoosting', acuracia_hgb, f1_hgb, f1_macro_hgb, mae_hgb),
]

# Criterio 1: elimina o pior F1-macro (trata as classes com peso igual)
modelos_por_f1macro = sorted(modelos, key=lambda m: m[3])
eliminado = modelos_por_f1macro[0]
finalistas = modelos_por_f1macro[1:]

# Criterio 2: entre os restantes, menor MAE vence (erros menos graves)
melhor = min(finalistas, key=lambda m: m[4])

print("   >>> JUSTIFICATIVA - MELHOR MODELO PARA IMPLANTACAO")
print(f"""
   Criterio 1 — F1-macro:
       Eliminado: {eliminado[0]} (F1-macro = {eliminado[3]:.4f})
       Finalistas: {finalistas[0][0]} (F1-macro = {finalistas[0][3]:.4f})
                   {finalistas[1][0]} (F1-macro = {finalistas[1][3]:.4f})

   Criterio 2 — MAE de classes (menor erro medio absoluto = melhor):
       {finalistas[0][0]}: MAE = {finalistas[0][4]:.4f}
       {finalistas[1][0]}: MAE = {finalistas[1][4]:.4f}

   Resultado:
        Modelo selecionado: {melhor[0]}
        Acuracia global:     {melhor[1]:.4f}
       F1-score macro:      {melhor[3]:.4f}
       F1-score weighted:   {melhor[2]:.4f}
       MAE de classes:      {melhor[4]:.4f}

   Justificativa:
       O {melhor[0]} foi escolhido por apresentar o menor erro
       medio absoluto entre classe real e predita (MAE = {melhor[4]:.4f})
       entre os dois finalistas com melhor F1-macro. O {eliminado[0]}
       foi eliminado no primeiro criterio por ter o pior F1-macro
       ({eliminado[3]:.4f}), indicando baixo desempenho nas classes
       minoritarias (quality 3, 4, 8 e 9).

       O MAE reflete a qualidade do erro: confundir quality 5 com 6
       (erro de 1) e mais toleravel que confundir 3 com 7 (erro de 4).
       Um modelo com MAE menor comete erros menos graves, mesmo que
       a acuracia global seja similar.
""")    