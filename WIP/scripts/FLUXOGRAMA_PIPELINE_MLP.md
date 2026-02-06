# Fluxograma do Pipeline MLP - 3W Toolkit

Pipeline de Machine Learning para classificação de eventos em séries temporais do dataset 3W usando rede neural MLP.

---

## Fluxograma - Visão de Alto Nível

```mermaid
flowchart TD
    Start([Início]) --> Dataset["1 Carregamento de Dados<br/>Classes 8 e 9<br/>P-PDG, P-TPT, T-TPT"]
    
    Dataset --> Prep["2 Pré-processamento<br/>Imputação + Normalização L2<br/>Janelamento 150 amostras"]
    
    Prep --> Features["3 Extração de Features<br/>27 features estatísticas"]
    
    Features --> Split["4 Split Train/Test<br/>80% - 20%"]
    
    Split --> Train["5 Treinamento MLP<br/>128-64-32 neurônios"]
    
    Train --> Eval["6 Avaliação<br/>Métricas de classificação"]
    
    Eval --> End([Fim])
    
    style Start fill:#e8f5e9
    style End fill:#e8f5e9
    style Dataset fill:#bbdefb
    style Prep fill:#fff9c4
    style Features fill:#ffe0b2
    style Split fill:#f8bbd0
    style Train fill:#f8bbd0
    style Eval fill:#d1c4e9
```

---

## Descrição das Etapas

**1. Carregamento de Dados**
- Entrada: Dataset 3W (arquivos .parquet)
- Processo: Filtra eventos REAL das classes 8 e 9, carrega variáveis P-PDG, P-TPT, T-TPT
- Saída: Séries temporais brutas

**2. Pré-processamento**
- Imputação: Preenche valores faltantes com média da coluna
- Normalização: Aplica norma L2 por amostra
- Janelamento: Cria janelas de 150 amostras com labels por moda

**3. Extração de Features**
- Estatísticas calculadas (por variável, por janela): mean, median, std, min, max, quartis, skewness, kurtosis
- Total: 9 features x 3 variáveis = 27 features

**4. Divisão Train/Test**
- Método: Holdout estratificado
- Proporção: 80% treino, 20% teste
- Seed: 42 (reprodutibilidade)

**5. Treinamento**
- Arquitetura: MLP com camadas 128→64→32→3
- Otimização: Adam (lr=0.0005), CrossEntropyLoss
- Configuração: Batch size 64, 1 epoch

**6. Avaliação**
- Métricas: balanced_accuracy, precision, recall, f1
- Saída: Relatório de desempenho e predições

---

## Transformação dos Dados

```
Dados Brutos (por arquivo)
├─ P-PDG: [N amostras]
├─ P-TPT: [N amostras]  
└─ T-TPT: [N amostras]
         ↓
Após Janelamento
├─ Janela 1: [150 amostras × 3 vars]
├─ Janela 2: [150 amostras × 3 vars]
└─ ...
         ↓
Após Features
├─ var1_mean, var1_std, ..., var1_max (9)
├─ var2_mean, var2_std, ..., var2_max (9)
└─ var3_mean, var3_std, ..., var3_max (9)
         ↓
Total: 27 features → MLP → 3 classes
```

---

## Configuração do Pipeline

| Parâmetro | Valor |
|-----------|-------|
| Classes alvo | 8, 9 |
| Variáveis | P-PDG, P-TPT, T-TPT |
| Tamanho janela | 150 amostras |
| Features | 27 (9 × 3 variáveis) |
| Arquitetura MLP | 128-64-32-3 |
| Learning rate | 0.0005 |
| Batch size | 64 |
| Train/Test split | 80/20 |

---

**Documento para TCC - Pipeline 3W Toolkit**
