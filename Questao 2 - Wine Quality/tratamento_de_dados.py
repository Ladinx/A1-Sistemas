"""Três arquivos:
- um arquivo com os dados dos vinhos tintos -> winequality-red.csv
- um arquivo com os dados dos vinhos brancos -> winequality-white.csv
- um arquivo com os nomes das colunas -> winequality.names
Monte um arquivo com todos os dados (vinhos tintos e brancos) e com os nomes das colunas
O atributo alvo (classe) é a coluna quality
"""
import pandas as pd

# CARREGAMENTO DOS DADOS
red = pd.read_csv('winequality-red.csv', sep=';')
white = pd.read_csv('winequality-white.csv', sep=';')

# Adicionar uma coluna para identificar o tipo de vinho
#   0 = Branco (White)
#   1 = Tinto (Red)
red['type'] = 1
white['type'] = 0

# Juntar os dois datasets em um unico dataframe
dados = pd.concat([red, white], ignore_index=True)

# Exportar dataset mergeado
dados.to_csv('winequality-merged.csv', sep=';', index=False)

print(f"\n>>> Dimensoes: {dados.shape[0]} amostras, {dados.shape[1]} atributos")
print(f"    Vinhos tintos:  {red.shape[0]}")
print(f"    Vinhos brancos: {white.shape[0]}")

print("\n>>> Colunas do dataset:")
for i, c in enumerate(dados.columns):
    print(f"    [{i:2d}] {c}")

print("\n>>> 5 primeiros registros:")
print(dados.head().to_string())

print("\n>>> Distribuicao da variavel alvo (quality):")
print(dados['quality'].value_counts().sort_index().to_string())

