# Deteção de fraude em transações com Python

**Autor:** Aurélio João Sidumo  
**Formação:** Santander — Dados com Python e IA / DIO

## Problema
Identificar fraudes em transações de cartão de crédito. Como a fraude é rara,
a acurácia isolada é enganadora: um classificador que prevê sempre «normal»
não encontra fraudes. Avaliamos sobretudo recall, precisão, F1 e average precision (AP).
O F2 e a ROC-AUC são apresentados como informação complementar.

## Executar
1. Abra `deteccao_fraude.ipynb` no Google Colab (Ficheiro → Carregar notebook).
2. Escolha Ambiente de execução → Executar tudo.
3. Aguarde a instalação e execução de todas as células. É necessária Internet.

Em ambiente local com Python 3.12:
```bash
python -m pip install -r requirements.txt
jupyter notebook deteccao_fraude.ipynb
```
As versões utilizadas estão em `resultados/versoes.json`. As saídas desta entrega
foram obtidas executando o notebook completo. Tempos e pequenos pormenores numéricos
podem variar com o ambiente. O CSV é lido diretamente por `pd.read_csv(URL)`;
não integra o repositório, pois ultrapassa 100 MB.

## Dados e preparação
- Fonte indicada pela DIO: https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv
- Base original: 284807 linhas; 492 fraudes.
- Removidas 1081 linhas integralmente duplicadas antes da divisão.
- Base analisada: 283726 linhas; 473 fraudes (0,167%).
- Sem valores omissos nesta execução. O notebook interrompe se os encontrar.
- `LogAmount = log(1 + Amount)` substitui `Amount`; `Time` e `V1`–`V28` mantêm-se.
- Divisão estratificada: 60% treino, 20% validação, 20% teste; semente 2026.
- Padronização e reamostragem apenas dentro dos pipelines de treino.
- Pesos de classe, undersampling e oversampling aleatórios são comparados.

Sem um identificador de transação, a remoção de duplicados assume que linhas
integralmente iguais são repetições. Pode também eliminar transações legítimas iguais.
A PCA foi fornecida com a base; não foi estimada neste projeto.

## Escolha do modelo e limiar
O GridSearchCV ajusta `C` da regressão logística por recall, com três partições
estratificadas. Comparamos seis métodos, incluindo a referência «sempre normal».
A seleção final usa apenas a validação: maior recall com precisão mínima de 50%,
desempatando pela precisão e AP. A grelha contém limiares de 0,01 a 0,99.
Se nenhuma configuração satisfizer a regra, o código usa F2 e assinala a limitação.
Nesta execução, a regra foi cumprida.
A precisão mínima é pedagógica; uma aplicação real exige custos de fraude e de revisão.
O modelo não é reajustado depois de fixado o limiar.

## Resultados no teste
**Modelo escolhido na validação:** XGBoost, com limiar **0,75**. No teste, o recall foi **0,8737**, a precisão **0,5887** e o F1 **0,7034**. Foram detetadas **83 de 95 fraudes**, com **58 falsos alarmes**. As cinco variáveis com maior média de |SHAP| na amostra foram: V14, V4, V12, V10, V11.

| Modelo / configuração | Limiar | Recall | Precisão | F1 | AP |
|---|---:|---:|---:|---:|---:|
| Sempre normal — Limiar 0.50 | 0,50 | 0,0000 | 0,0000 | 0,0000 | 0,0017 |
| Sempre normal — Limiar 0.30 | 0,30 | 0,0000 | 0,0000 | 0,0000 | 0,0017 |
| Regressão logística — Limiar 0.50 | 0,50 | 0,9053 | 0,0677 | 0,1259 | 0,7043 |
| Regressão logística — Limiar 0.30 | 0,30 | 0,9579 | 0,0288 | 0,0560 | 0,7043 |
| Random Forest — Limiar 0.50 | 0,50 | 0,7684 | 0,9012 | 0,8295 | 0,8441 |
| Random Forest — Limiar 0.30 | 0,30 | 0,8316 | 0,8229 | 0,8272 | 0,8441 |
| XGBoost — Limiar 0.50 | 0,50 | 0,8947 | 0,2805 | 0,4271 | 0,7620 |
| XGBoost — Limiar 0.30 | 0,30 | 0,9053 | 0,1252 | 0,2199 | 0,7620 |
| LR + undersampling — Limiar 0.50 | 0,50 | 0,8000 | 0,8000 | 0,8000 | 0,7204 |
| LR + undersampling — Limiar 0.30 | 0,30 | 0,8211 | 0,7500 | 0,7839 | 0,7204 |
| LR + oversampling — Limiar 0.50 | 0,50 | 0,8526 | 0,5062 | 0,6353 | 0,7412 |
| LR + oversampling — Limiar 0.30 | 0,30 | 0,8842 | 0,2569 | 0,3981 | 0,7412 |
| XGBoost — Escolhida na validação | 0,75 | 0,8737 | 0,5887 | 0,7034 | 0,7620 |

O limiar e o modelo foram fixados antes da avaliação do teste. As restantes linhas
servem para comparação descritiva; não foram usadas para voltar a escolher o modelo.
AP significa average precision, não a área trapezoidal da curva precisão–recall.

![Curvas de avaliação](resultados/curvas_teste.png)

![Matriz de confusão](resultados/matriz_confusao.png)

## Explicação SHAP
Explicamos o modelo selecionado, com uma amostra aleatória de até 100 linhas de teste,
até 10 alertas adicionais e o alerta de maior score. A importância global é, portanto,
a importância nessa amostra e não uma estimativa ponderada para toda a população.
As variáveis mais relevantes na amostra foram: **V14, V4, V12, V10, V11**.
No alerta explicado, as maiores contribuições positivas foram **V14, V12, V10**;
as negativas foram **V13, V8, V28**.
O score deste exemplo foi 0,9993, com classe real 1.
As contribuições explicam a saída do modelo, não relações de causa e efeito.
Não podemos atribuir significado financeiro original a `V1`–`V28`.
A escala da explicação nesta execução é **log-odds da fraude**.

![Importância SHAP](resultados/shap_global.png)

![Explicação de um alerta](resultados/shap_local.png)

## O que acrescentei ao percurso descrito no desafio
- Conjunto de validação separado, mantendo o teste reservado.
- Tratamento explícito de duplicados antes da divisão.
- Comparação de pesos de classe com undersampling e oversampling.
- Seleção de limiar por recall com precisão mínima, em vez de assumir 0,30.
- Referência que prevê sempre «normal», comparação de 0,50 e 0,30 e exportação das métricas.
- Explicação SHAP do modelo selecionado e verificação da soma das contribuições.

## Limitações e próximos passos
A base tem poucas fraudes e cobre um período curto. Não calculámos intervalos de
confiança: as diferenças entre modelos podem resultar parcialmente da divisão usada.
A seleção numa única validação pode sobreajustar a escolha do modelo e do limiar.
Uma avaliação temporal e validação repetida são próximos passos. Sem identificadores
de cliente, não conseguimos separar clientes entre partições nem criar padrões individuais.
Os scores de modelos ponderados ou reamostrados não são probabilidades calibradas.
Seria útil calibrá-los, medir o custo monetário e testar em dados mais recentes.
A precisão mínima observada na validação pode não se manter em dados futuros.
Este projeto é educativo e não constitui um sistema operacional de bloqueio de pagamentos.

## Ficheiros
- `deteccao_fraude.ipynb`: código, explicações, tabelas e gráficos executados.
- `requirements.txt`: dependências com as versões utilizadas.
- `GUIA_GITHUB.md`: passos para publicar na sua conta.
- `.gitignore`: exclusão dos dados e de ficheiros temporários.
- `resultados/`: tabelas CSV, relatório, versões e imagens geradas pelo notebook.

## Referências
- [Desafio DIO](https://web.dio.me/track/santander-dados-com-python-e-ia)
- [Base de dados usada](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv)
- [scikit-learn: ajuste de limiar](https://scikit-learn.org/stable/modules/classification_threshold.html)
- [scikit-learn: precisão–recall](https://scikit-learn.org/stable/auto_examples/model_selection/plot_precision_recall.html)
- [imbalanced-learn: evitar fuga de informação](https://imbalanced-learn.org/stable/common_pitfalls.html)
- [SHAP TreeExplainer](https://shap.readthedocs.io/en/stable/generated/shap.TreeExplainer.html)


