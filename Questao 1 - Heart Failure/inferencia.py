import pandas as pd
import pickle
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_validate, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score, classification_report
from imblearn.over_sampling import SMOTE

dados = pd.read_csv('heart_failure_clinical_records_dataset.csv')

print(f"\n>>> Dimensoes: {dados.shape[0]} pacientes, {dados.shape[1]} atributos")
print("\n>>> Colunas do dataset:")
for i, c in enumerate(dados.columns):
    print(f"    [{i:2d}] {c}")

print("\n>>> 5 primeiros registros:")
print(dados.head().to_string())

# LIMPEZA DOS DADOS

print("\n>>> Verificacao de valores ausentes:")
ausentes = dados.isnull().sum()
if ausentes.sum() == 0:
    print("    NENHUM valor ausente encontrado - dados completos.")
else:
    print(ausentes[ausentes > 0])

print("\n>>> Tipos dos dados:")
for c in dados.columns:
    qtde = len(dados[c].unique())
    if dados[c].dtype == 'object':
        tipo = "categorica"
    elif qtde == 2:
        tipo = "binaria"
    else:
        tipo = "numerica"
    print(f"    {c}: {dados[c].dtype} ({tipo})")

# SEPARACAO DAS VARIAVEIS

# Variavel alvo (grupo): DEATH_EVENT
#   0 = Paciente sobreviveu (Grupo 0)
#   1 = Paciente faleceu (Grupo 1)
target = 'DEATH_EVENT'

# Variaveis binarias (ja estao codificadas como 0/1, n requerem OneHotEncoder)
# Podem ser usadas diretamente junto com as variaveis numericas normalizadas
colunas_binarias = ['anaemia', 'diabetes', 'high_blood_pressure', 'sex', 'smoking']

# Variaveis numericas
colunas_numericas = [
    'age', 'creatinine_phosphokinase', 'ejection_fraction',
    'platelets', 'serum_creatinine', 'serum_sodium', 'time'
]

# Separar features e target
X = dados.drop(columns=[target])
y = dados[target]

X_binario = X[colunas_binarias].copy()
X_numerico = X[colunas_numericas].copy()

# PRE-PROCESSAMENTO: NORMALIZACAO
# MinMaxScaler:
scaler = MinMaxScaler()
X_numerico_scaled = scaler.fit_transform(X_numerico)
X_numerico_norm = pd.DataFrame(X_numerico_scaled, columns=colunas_numericas)

# Juntar variaveis normalizadas + binarias
X_processado = pd.concat([X_numerico_norm, X_binario], axis=1)
print(f"\n>>> Shape final apos pre-processamento: {X_processado.shape}")
print(f">>> Colunas finais: {list(X_processado.columns)}")

# BALANCEAMENTO DE CLASSES COM SMOTE

resampler = SMOTE(random_state=42)
X_res, y_res = resampler.fit_resample(X_processado, y)

# DIVISAO TREINO / TESTE
# Divisão de 30% para teste e 70% para treino, com estratificação para manter a proporção das classes

X_train, X_test, y_train, y_test = train_test_split(
    X_res, y_res, test_size=0.3, random_state=42, stratify=y_res
)

# TREINAMENTO - RANDOM FOREST (METAESTIMADOR)
# Hiperparametrizacao com RandomizedSearchCV
print(">>> Busca de hiperparametros (RandomizedSearchCV com 5-fold CV)...")

rf_grid = {
    'n_estimators': [100, 200, 300, 400],
    'max_depth': [10, 20, 30, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2', None]
}

rf_base = RandomForestClassifier(random_state=42)
rf_cv = RandomizedSearchCV(
    estimator=rf_base,
    param_distributions=rf_grid,
    n_iter=20,
    cv=5,
    verbose=0,
    n_jobs=-1,
    random_state=42
)
rf_cv.fit(X_train, y_train)
melhores_params = rf_cv.best_params_

# Treinar modelo final com os melhores hiperparametros
print("\n>>> Treinando modelo com os melhores hiperparametros...")
modelo = RandomForestClassifier(**melhores_params, random_state=42)
modelo.fit(X_train, y_train)
print("Modelo treinado com sucesso!")


# AVALIACAO DO MODELO

# Predicoes
y_pred = modelo.predict(X_test)
y_pred_proba = modelo.predict_proba(X_test)

# Matriz de confusao
tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
acuracia = accuracy_score(y_test, y_pred)
especificidade = tn / (tn + fp) if (tn + fp) > 0 else 0
sensibilidade = tp / (tp + fn) if (tp + fn) > 0 else 0

# Relatorio de classificacao
print("Relatorio de Classificacao:")
print(classification_report(y_test, y_pred, target_names=['Grupo 0 (Sobreviveu)', 'Grupo 1 (Obito)'], digits=4))

# Validacao cruzada usando 10-fold
print("Validação Cruzada: ")
scoring = ['precision_macro', 'recall_macro', 'f1_macro', 'accuracy']
scores = cross_validate(modelo, X_res, y_res, cv=10, scoring=scoring, n_jobs=-1)

metricas_labels = ['Precision', 'Recall', 'F1', 'Acuracia']
for m, label in zip(scoring, metricas_labels):
    media = scores[f'test_{m}'].mean()
    desvio = scores[f'test_{m}'].std()
    print(f"    {label:15s}: {media:.4f} +/- {desvio:.4f}")

# Matriz de confusao
ConfusionMatrixDisplay.from_estimator(modelo, X_test, y_test, cmap='Blues', values_format='d')
plt.title("Matriz de Confusao - Heart Failure")
plt.savefig("confusion_matrix.png")
plt.close()

# Salvando modelos
pickle.dump(modelo, open('heart_failure_model.pkl', 'wb'))
pickle.dump(scaler, open('heart_failure_scaler.pkl', 'wb'))

# Inferencia

# Novos pacientes para demonstracao
# Formato: [age, creatinine_phosphokinase, ejection_fraction, platelets,
#           serum_creatinine, serum_sodium, time,
#           anaemia, diabetes, high_blood_pressure, sex, smoking]
novos_pacientes = [
    {  # Paciente 1: Idoso, anemia, alta creatinina, hipertenso
        'idade': 78,
        'creatinina': 582,
        'fracao_ejecao': 20,
        'plaquetas': 265000,
        'creat_serica': 2.5,
        'sodio': 130,
        'tempo': 4,
        'anemia': 1,
        'diabetes': 0,
        'hipertensao': 1,
        'sexo': 1,
        'fumante': 0
    },
    {  # Paciente 2: Meia-idade, saudavel, sem comorbidades
        'idade': 45,
        'creatinina': 100,
        'fracao_ejecao': 60,
        'plaquetas': 250000,
        'creat_serica': 0.8,
        'sodio': 140,
        'tempo': 250,
        'anemia': 0,
        'diabetes': 0,
        'hipertensao': 0,
        'sexo': 0,
        'fumante': 0
    },
    {  # Paciente 3: Jovem, diabetes, fumante, baixa fracao de ejecao
        'idade': 50,
        'creatinina': 300,
        'fracao_ejecao': 25,
        'plaquetas': 320000,
        'creat_serica': 1.8,
        'sodio': 134,
        'tempo': 12,
        'anemia': 0,
        'diabetes': 1,
        'hipertensao': 0,
        'sexo': 1,
        'fumante': 1
    },
]

# Lista com os dados no formato correto
dados_novos = []
for p in novos_pacientes:
    dados_novos.append([
        p['idade'], p['creatinina'], p['fracao_ejecao'], p['plaquetas'],
        p['creat_serica'], p['sodio'], p['tempo'],
        p['anemia'], p['diabetes'], p['hipertensao'], p['sexo'], p['fumante']
    ])

colunas_completas = colunas_numericas + colunas_binarias

for i, (paciente, raw) in enumerate(zip(novos_pacientes, dados_novos)):
    print(f"\n  >>> PACIENTE {i + 1}")

    # Exibir dados clinicos
    print("  Dados do paciente:")
    print(f"    Idade:                       {paciente['idade']} anos")
    print(f"    Creatinina fosfoquinase:     {paciente['creatinina']} U/L")
    print(f"    Fracao de ejecao:            {paciente['fracao_ejecao']}%")
    print(f"    Plaquetas:                   {paciente['plaquetas']:.0f} /mcL")
    print(f"    Creatinina serica:           {paciente['creat_serica']} mg/dL")
    print(f"    Sodio serico:                {paciente['sodio']} mEq/L")
    print(f"    Tempo acompanhamento:        {paciente['tempo']} meses")
    print(f"    Anemia:                      {'Sim' if paciente['anemia'] else 'Nao'}")
    print(f"    Diabetes:                    {'Sim' if paciente['diabetes'] else 'Nao'}")
    print(f"    Hipertensao:                 {'Sim' if paciente['hipertensao'] else 'Nao'}")
    print(f"    Sexo:                        {'Masculino' if paciente['sexo'] else 'Feminino'}")
    print(f"    Fumante:                     {'Sim' if paciente['fumante'] else 'Nao'}")

    # Pre-processar o novo paciente
    df_paciente = pd.DataFrame([raw], columns=colunas_completas)

    # Separar numericas e binarias
    df_num = df_paciente[colunas_numericas]
    df_bi = df_paciente[colunas_binarias]

    # Normalizar variaveis numericas com o scaler treinado
    df_num_scaled = scaler.transform(df_num)
    df_num_norm = pd.DataFrame(df_num_scaled, columns=colunas_numericas)

    # Juntar tudo na mesma ordem do treinamento
    df_final = pd.concat([df_num_norm, df_bi], axis=1)

    # PREDICAO
    grupo = modelo.predict(df_final)[0]
    proba = modelo.predict_proba(df_final)[0]

    prob_grupo0 = proba[0] * 100
    prob_grupo1 = proba[1] * 100

    # Classificacao de risco
    if prob_grupo1 >= 70:
        risco = "ALTO"
    elif prob_grupo1 >= 30:
        risco = "MODERADO"
    else:
        risco = "BAIXO"

    grupo_str = "SOBREVIVEU" if grupo == 0 else "OBITO"
    print("\n  >>> RESULTADO:")
    print(f"     Grupo Predito: {grupo} - {grupo_str}")
    print(f"     Prob. Sobrevivencia: {prob_grupo0:.1f}%")
    print(f"     Prob. Obito:         {prob_grupo1:.1f}%")
    print(f"     Nivel de Risco:      {risco}")
