"""Tarefa: Treinar um classificador de acordo com as discussoes em sala de aula em um modulo de inferencia
para demonstrar o modelo treinado em funcionamento.
O seu sistema inteligente deve:
    - indicar qual e a categoria de produto (product_category) de acordo com a circunstancia na qual
      uma venda ocorra;
    - indicar qual sera a forma de pagamento (payment_method) mais provavel de acordo com a
      circunstancia da venda;
    - indicar qual e a faixa etaria (age_group) mais provavel do comprador de acordo com a
      circunstancia da venda;
Para todas as indicacoes acima, o seu sistema deve demonstrar um grau de certeza, com base no score
da classificacao.
Voce deve demonstrar, para cada indicacao do seu sistema inteligente:
    a) O fluxo de procedimentos ate o treinamento do modelo (pipeline);
    b) Acuracia global, acuracia por classes (use a matriz de confusao para tanto) e a medida
       f1-score;
    c) O funcionamento do sistema inteligente indicando categoria do produto, forma de pagamento e
       faixa etaria.
Medidas de acuracia a serem computadas e demonstradas:
    - Acuracia global   
    - Especificidade
    - Sensibilidade
    - F1-Score"""
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    ConfusionMatrixDisplay,
    f1_score,
    accuracy_score,
    recall_score,
    confusion_matrix,
)
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb

# CARREGAMENTO DOS DADOS
df = pd.read_csv("blackfriday.csv")

print(f">>> Dimensoes: {df.shape[0]} vendas, {df.shape[1]} atributos")
print("\n>>> Colunas do dataset:")
for i, c in enumerate(df.columns):
    print(f"    [{i:2d}] {c}")
print("\n>>> 5 primeiros registros:")
print(df.head().to_string())

# DESCRICAO DOS DADOS
print("\n>>> Distribuicao dos targets:")
for target in ["product_category", "payment_method", "age_group"]:
    print(f"\n    {target}:")
    for valor, contagem in df[target].value_counts().items():
        pct = contagem / len(df) * 100
        print(f"        {valor:<20s}: {contagem:6d} ({pct:.2f}%)")

# Extrair variaveis temporais antes de descartar purchase_date
df["purchase_date"] = pd.to_datetime(df["purchase_date"])
df["month"] = df["purchase_date"].dt.month
df["day_of_week"] = df["purchase_date"].dt.dayofweek

# LIMPEZA: colunas identificadoras nao entram no treino
df = df.drop(columns=["transaction_id", "customer_id", "product_id", "purchase_date"])
print(f"\n>>> Shape apos descarte de colunas identificadoras: {df.shape}")

# TRAIN_TEST SPLIT
df_train, df_test = train_test_split(
    df, test_size=0.2, random_state=42, stratify=df["product_category"]
)

# CODIFICACAO (fit apenas no treino, transform em ambos)
COLUNAS_CATEGORICAS = ["gender", "city", "customer_segment"]
TARGETS = ["product_category", "payment_method", "age_group"]

label_encoders = {}
for col in COLUNAS_CATEGORICAS:
    le = LabelEncoder()
    df_train[col] = le.fit_transform(df_train[col])
    unseen = ~df_test[col].isin(le.classes_)
    if unseen.any():
        df_test.loc[unseen, col] = le.classes_[0]
    df_test[col] = le.transform(df_test[col])
    label_encoders[col] = le

target_encoders = {}
for target in TARGETS:
    le = LabelEncoder()
    df_train[target + "_encoded"] = le.fit_transform(df_train[target])
    unseen = ~df_test[target].isin(le.classes_)
    if unseen.any():
        df_test.loc[unseen, target] = le.classes_[0]
    df_test[target + "_encoded"] = le.transform(df_test[target])
    target_encoders[target] = le

# FEATURES
FEATURES = [
    "gender", "city", "customer_segment",
    "original_price", "discount_pct", "final_price",
    "quantity", "purchase_amount", "purchase_hour",
    "is_weekend", "is_black_friday",
    "month", "day_of_week",
]
X_train = df_train[FEATURES]
X_test = df_test[FEATURES]


def especificidade_multiclasse(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    especificidades = []
    for i in range(len(cm)):
        tn = cm.sum() - cm[i].sum() - cm[:, i].sum() + cm[i, i]
        fp = cm[:, i].sum() - cm[i, i]
        esp = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        especificidades.append(esp)
    return np.mean(especificidades)


# TREINAMENTO COM XGBOOST
modelos = {}

XGB_PARAMS = {
    "n_estimators": 1200,
    "learning_rate": 0.1,
    "max_depth": 4,
    "min_child_weight": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "eval_metric": "mlogloss",
    "early_stopping_rounds": 30,
    "random_state": 42,
    "n_jobs": -1,
    "verbosity": 0,
}

metricas = {}
for target in TARGETS:
    print(f"\n--- TARGET: {target.upper()} ---")
    y_train = df_train[target + "_encoded"]
    y_test = df_test[target + "_encoded"]

    print(f"    Features: {X_train.shape[1]} colunas")
    modelo = xgb.XGBClassifier(**XGB_PARAMS)
    modelo.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    y_pred = modelo.predict(X_test)

    acuracia = accuracy_score(y_test, y_pred)
    sensibilidade = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    especificidade = especificidade_multiclasse(y_test, y_pred)
    iteracoes = modelo.best_iteration + 1 if modelo.best_iteration > 0 else XGB_PARAMS["n_estimators"]

    print(f"\n   >>> METRICAS GLOBAIS (iteracoes: {iteracoes})")
    print(f"       Acuracia: {acuracia:.4f} | Sensib.: {sensibilidade:.4f} | Especif.: {especificidade:.4f} | F1-w: {f1:.4f}")

    y_test_labels = target_encoders[target].inverse_transform(y_test)
    y_pred_labels = target_encoders[target].inverse_transform(y_pred)
    print("\n   >>> RELATORIO POR CLASSE")
    print(classification_report(y_test_labels, y_pred_labels, zero_division=0))

    # Matriz de confusao
    fig, ax = plt.subplots(figsize=(10, 8))
    ConfusionMatrixDisplay.from_estimator(
        modelo, X_test, y_test,
        display_labels=target_encoders[target].classes_,
        cmap="Blues", values_format="d", ax=ax, xticks_rotation=45,
    )
    ax.set_title(f"Matriz de Confusao - {target}")
    plt.tight_layout()
    caminho_matriz = f"matriz_{target}.png"
    plt.savefig(caminho_matriz)
    plt.close()

    # Top 8 features (apenas product_category)
    if target == "product_category":
        importancias = modelo.feature_importances_
        indices_top = np.argsort(importancias)[::-1][:8]
        print("\n   >>> TOP 8 FEATURES MAIS IMPORTANTES")
        for i, idx in enumerate(indices_top):
            print(f"       {i+1}. {FEATURES[idx]:25s}: {importancias[idx]:.4f}")

    caminho_modelo = f"modelo_{target}.pkl"
    pickle.dump(modelo, open(caminho_modelo, "wb"))
    modelos[target] = modelo

    metricas[target] = {
        "acuracia": acuracia,
        "sensibilidade": sensibilidade,
        "especificidade": especificidade,
        "f1": f1,
    }

caminho_encoders = "label_encoders.pkl"
pickle.dump({"features": label_encoders, "targets": target_encoders}, open(caminho_encoders, "wb"))

# RESUMO COMPARATIVO
print("\n--- RESUMO COMPARATIVO (XGBoost) ---")
print(f"   {'Target':<25s} {'Acuracia':<10s} {'Sens':<10s} {'Espec':<10s} {'F1-w':<8s} {'Classes':<7s}")
for target in TARGETS:
    m = metricas[target]
    n_classes = df_train[target].nunique()
    print(f"   {target:<25s} {m['acuracia']:<10.4f} {m['sensibilidade']:<10.4f} {m['especificidade']:<10.4f} {m['f1']:<8.4f} {n_classes:<7d}")

# MODULO DE INFERENCIA
print("\n--- INFERENCIA — PREDICOES COM GRAU DE CERTEZA ---")


def preprocessar_entrada(circunstancia):
    entrada = pd.DataFrame([circunstancia])
    for col, le in label_encoders.items():
        if col in entrada.columns:
            valor = entrada[col].iloc[0]
            if valor not in le.classes_:
                valor = le.classes_[0]
            entrada[col] = le.transform([valor])[0]
    return entrada[FEATURES]


def inferir(circunstancia, exibir=True):
    entrada = preprocessar_entrada(circunstancia)
    if exibir:
        print("\n   >>> PREDICOES DO SISTEMA INTELIGENTE\n")
    resultados = {}
    for nome, modelo in modelos.items():
        proba = modelo.predict_proba(entrada)[0]
        classe_idx = proba.argmax()
        classe = target_encoders[nome].inverse_transform([classe_idx])[0]
        certeza = proba.max()
        resultados[nome] = {"classe": classe, "certeza": certeza}
        if exibir:
            print(f"      {nome:<25s}: {classe:<25s} (certeza: {certeza:.1%})")
    return resultados


# EXEMPLOS DE INFERENCIA
exemplos = [
    {
        "nome": "Venda tipica em Dallas (Male, Loyal, Black Friday)",
        "dados": {
            "gender": "Male",
            "city": "Dallas",
            "customer_segment": "Loyal",
            "original_price": 120.0,
            "discount_pct": 10,
            "final_price": 108.0,
            "quantity": 1,
            "purchase_amount": 108.0,
            "purchase_hour": 14,
            "is_weekend": 0,
            "is_black_friday": 1,
            "month": 11,
            "day_of_week": 4,
        },
    },
    {
        "nome": "Compra de alto valor em NY (Female, VIP, fim de semana)",
        "dados": {
            "gender": "Female",
            "city": "New York",
            "customer_segment": "VIP",
            "original_price": 850.0,
            "discount_pct": 30,
            "final_price": 595.0,
            "quantity": 2,
            "purchase_amount": 1190.0,
            "purchase_hour": 20,
            "is_weekend": 1,
            "is_black_friday": 0,
            "month": 6,
            "day_of_week": 5,
        },
    },
    {
        "nome": "Compra de baixo valor em Miami (Other, Returning, Black Friday)",
        "dados": {
            "gender": "Other",
            "city": "Miami",
            "customer_segment": "Returning",
            "original_price": 25.0,
            "discount_pct": 5,
            "final_price": 23.75,
            "quantity": 3,
            "purchase_amount": 71.25,
            "purchase_hour": 10,
            "is_weekend": 0,
            "is_black_friday": 1,
            "month": 11,
            "day_of_week": 2,
        },
    },
    {
        "nome": "Eletronico caro em SF (Male, New, dia normal)",
        "dados": {
            "gender": "Male",
            "city": "San Francisco",
            "customer_segment": "New",
            "original_price": 1500.0,
            "discount_pct": 15,
            "final_price": 1275.0,
            "quantity": 1,
            "purchase_amount": 1275.0,
            "purchase_hour": 16,
            "is_weekend": 0,
            "is_black_friday": 0,
            "month": 3,
            "day_of_week": 1,
        },
    },
    {
        "nome": "Compra noturna em Chicago (Female, Returning, Black Friday)",
        "dados": {
            "gender": "Female",
            "city": "Chicago",
            "customer_segment": "Returning",
            "original_price": 75.0,
            "discount_pct": 25,
            "final_price": 56.25,
            "quantity": 4,
            "purchase_amount": 225.0,
            "purchase_hour": 23,
            "is_weekend": 1,
            "is_black_friday": 1,
            "month": 11,
            "day_of_week": 5,
        },
    },
]

for exemplo in exemplos:
    print(f"\n   >>> {exemplo['nome']}")
    print("   " + "-" * 60)
    inferir(exemplo["dados"])
