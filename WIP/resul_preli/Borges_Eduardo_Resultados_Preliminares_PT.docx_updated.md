**Detecção de anomalias em sistemas de elevação de petróleo**

Eduardo Borges de Lima¹\*; Cleverson Henrique de Freitas2

1 Nome da Empresa ou Instituição (opcional). Titulação ou função ou departamento. Endereço completo (pessoal ou profissional) – Bairro; 00000-000    Cidade, Estado, País   
2 Nome da Empresa ou Instituição (opcional). Titulação ou função ou departamento. Endereço completo (pessoal ou profissional) – Bairro; 00000-000    Cidade, Estado, País  
\*autor correspondente: nome@email.com

**Detecção de anomalias em sistemas de elevação de petróleo**

**Resumo**

A indústria de óleo e gás desempenha um papel fundamental na matriz energética global, demandando alta eficiência e segurança operacional, especialmente em ambientes offshore. Neste contexto, a Manutenção Preditiva (PdM) impulsionada pela Indústria 4.0 e pelo uso intensivo de dados tornou-se essencial para mitigar riscos e custos associados a falhas não programadas. O presente trabalho tem como objetivo desenvolver e validar uma metodologia baseada em aprendizado de máquina para a detecção e classificação de eventos indesejados em sistemas de elevação de petróleo, utilizando o 3W dataset da Petrobras como benchmark. A metodologia segue o processo CRISP-DM e investiga o desempenho de modelos clássicos (SVM, Árvores de Decisão, Naive Bayes), redes neurais (MLP, LSTM) e, principalmente, técnicas de Ensemble Learning (Bagging, Boosting e Stacking). O estudo foca na aplicação de modelos de Stacking para combinar preditores heterogêneos, visando superar as limitações de modelos individuais e aumentar a robustez do diagnóstico. A avaliação de desempenho é realizada através de métricas sensíveis ao desbalanceamento de classes, como o F1-Score, Sensibilidade e Precisão, buscando demonstrar a eficácia da abordagem proposta na identificação de anomalias críticas, como o fechamento espúrio de válvulas DHSV e a formação de hidratos.  
**Palavras-chave:** Detecção de anomalias; Manutenção Preditiva; Aprendizado de Máquina; 3W dataset; Ensemble Learning.

**Anomaly detection in oil artificial lift systems**

**Abstract**

The oil and gas industry plays a fundamental role in the global energy matrix, demanding high efficiency and operational safety, especially in offshore environments. In this context, Predictive Maintenance (PdM), driven by Industry 4.0 and data-intensive usage, has become essential to mitigate risks and costs associated with unscheduled failures. This work aims to develop and validate a machine learning-based methodology for detecting and classifying unwanted events in oil artificial lift systems, using Petrobras' 3W dataset as a benchmark. The methodology follows the CRISP-DM process and investigates the performance of classic models (SVM, Decision Trees, Naive Bayes), Neural Networks (MLP, LSTM), and, primarily, Ensemble Learning techniques (Bagging, Boosting, and Stacking). The study focuses on applying Stacking models to combine heterogeneous predictors, aiming to overcome individual model limitations and increase diagnostic robustness. Performance evaluation is conducted using metrics sensitive to class imbalance, such as F1-Score, Recall, and Precision, seeking to demonstrate the efficacy of the proposed approach in identifying critical anomalies, such as spurious DHSV closure and hydrate formation.  
**Keywords**: Anomaly detection; Predictive Maintenance; Machine Learning; 3W dataset; Ensemble Learning.

**Introdução**

	Apesar do esforço global para uma transição energética para uma matriz mais limpa, a indústria de petróleo e gás \[O\&G\] desempenha um papel fundamental na matriz energética global, atendendo não só à crescente demanda energética, mas também a produtos derivados do petróleo como polímeros e outros derivados essenciais para a indústria química. Petroquímicos (matéria-prima para polímeros) serão responsáveis por mais de um terço do crescimento da demanda de petróleo até 2030, e quase metade do crescimento até 2050 (IEA, 2018\) A vasta maioria dos polímeros sintéticos, como o polietileno (PE) e o polipropileno (PP), são produzidos a partir de monômeros (como eteno e propeno) obtidos majoritariamente da nafta, um derivado do refino do petróleo (Canevarolo Jr., 2010).  
A produção de petróleo no Brasil é marcadamente concentrada em operações “offshore”, sendo que em 2022, a produção oriunda do pré-sal, que é inteiramente offshore, já respondia por 76% do total nacional (ANP, 2023). Além disso, a complexidade de suas operações, especialmente em ambientes offshore, exige alta eficiência, confiabilidade e, acima de tudo, segurança operacional para mitigar riscos financeiros e ambientais (Figureiredo, 2023; Vargas, 2019). Nesse contexto, a manutenção industrial é um fator importante, uma vez que falhas não programadas em equipamentos podem resultar em paradas de produção dispendiosas, acidentes graves e impactos ambientais severos, representando entre 15% e 60% dos custos totais de operação (Figueiredo, 2023). Eventos indesejados, como o fechamento espúrio de válvulas de segurança ou a formação de hidratos, podem levar a perdas de produção e comprometer a integridade estrutural dos poços (Aranha, 2025; Vargas, 2019).  
	O hidrato é uma estrutura cristalina, originária da junção de água com hidrocarbonetos submetidos a alta pressão e baixa temperatura ou gases de baixo peso molecular. Este fenômeno ocorre dentro dos dutos de produção, onde o gás e a água escoam. Devido à força de ligação das pontes de hidrogênio na molécula de água, um retículo cristalino se forma encapsulando a molécula de gás. Nesse sentido, a aglomeração de hidrato pode formar um plug na tubulação (Santos, et al., 2020).  
	O “Down Hole Safety Valve” \[DHSV\], também referenciado como DSV, é uma válvula de segurança instalada na turbina de produção do poço de petróleo, exemplificado na Figura 1\. Seu objetivo é garantir o fechamento do poço em caso de desconexão entre a unidade de produção e o poço de petróleo, de uma emergência ou evento de falha grave no equipamento de superfície. Portanto, ela é configurada de forma a interromper o fluxo na falha do sistema (Schlumberge, 2018; Standards Norway, 2013). Eventualmente, essa função de fechamento de falha ocorre de uma maneira espúria, isto é, sem nenhuma indicação na superfície. A identificação automática desse fechamento em um tempo hábil pode possibilitar a reabertura por meio de medidas corretivas, assim evitando perdas e custos adicionais (Vargas et al, 2019).  
![][image1]  
Figura 1 – Esquema de um poço marítimo de petróleo  
Fonte: Vargas et al, 2019

Historicamente, as estratégias de manutenção evoluíram de uma abordagem puramente reativa (manutenção corretiva), realizada após a ocorrência da falha, para uma abordagem preventiva, baseada em cronogramas fixos de intervenção. Embora a manutenção preventiva reduza a incidência de quebras inesperadas, ela pode levar a custos operacionais elevados devido a paradas desnecessárias e à substituição de componentes que ainda possuem vida útil remanescente (Figueiredo, 2023). Para superar essas limitações, a Manutenção Preditiva \[PdM\] consolidou-se como uma metodologia mais eficiente, baseando-se no monitoramento contínuo da condição e do desempenho dos equipamentos para prever falhas antes que elas ocorram e otimizar o cronograma de intervenções (Figueiredo, 2023).  
No contexto da transformação digital, a Indústria 4.0 é um conceito que simboliza a Quarta Revolução Industrial. Proposto na Alemanha no início da década de 2010, ele representa uma série de mudanças de paradigma nos processos produtivos. As tendências que definem a Indústria 4.0 incluem a integração de sistemas ciberfísicos (CPS), a Internet das Coisas (IoT), a interação humano-computador (HCI), a automação de decisões, o uso de robôs autônomos, a integração de sistemas, a cibersegurança e a computação de alto desempenho, seja ela local (na planta) ou em nuvem (Junior, 2023).  
A ascensão da Indústria 4.0, marcada pela integração de sistemas físicos e digitais e pela vasta disponibilidade de dados de processo, impulsionou a Manutenção Preditiva a um novo patamar (Junior, 2023). A análise de grandes volumes de dados de sensores, por meio de técnicas de Inteligência Artificial \[IA\] e Aprendizado de Máquina ou “Machine Learning”, tornou-se uma ferramenta poderosa para a detecção e o prognóstico de falhas (Figueiredo, 2023; Junior, 2023). A predição desses eventos anômalos, por meio de técnicas de inteligência artificial, tem sido um objetivo constante das organizações. No entanto, a grande deficiência das organizações é a ausência de dados históricos para embasar a modelagem, bem como de profissionais especializados que dominem, simultaneamente, tanto as técnicas de IA quanto os processos produtivos em análise. Para predizer esses eventos anômalos, é necessário utilizar dados históricos oriundos tanto das medições de válvulas quanto do conjunto de sensores (Rosa, 2020).  
Um dos maiores entraves históricos para o avanço da aplicação da ciência de dados na indústria do óleo e gás era a carência de bases de dados públicas para pesquisa, uma vez que informações de processo são ativos estratégicos e sensíveis. Essa escassez dificultava o desenvolvimento e, principalmente, a comparação objetiva (benchmarking) entre novas metodologias de detecção de anomalias. Nesse contexto, a publicação do "3W dataset", apresentada no trabalho de Vargas (2019), tornou-se um marco para a área. Ao fornecer um conjunto de dados realista, público e com eventos indesejados reais em poços de petróleo, essa iniciativa foi fundamental para fomentar o letramento de pesquisadores e possibilitar a criação de uma comunidade científica focada na resolução desses problemas. A extensa adoção deste dataset como benchmark em inúmeros trabalhos subsequentes (Alves, 2023; Figueiredo, 2023; Lopes, 2025; Machado, 2024; Proença, 2022; Turan, 2024\) evidencia seu papel crucial em permitir que diferentes abordagens de inteligência artificial sejam validadas, testadas e rigorosamente comparadas, acelerando a inovação no campo da manutenção preditiva.

**Objetivo**

O presente trabalho visa desenvolver e validar uma metodologia baseada em aprendizado de máquina para a classificação de eventos indesejados na produção de petróleo offshore, investigando, especificamente, o potencial de “ensemble-models” (modelos de conjunto) para o aumento da precisão e robustez da detecção de falhas.

**Metodologia**

	O desenvolvimento deste trabalho seguirá uma metodologia estruturada de projeto de ciência de dados, baseada no padrão “Cross-Industry Standard Process for Data Mining” \[CRISP-DM\] (Chapman et al., 2000). Esta é uma abordagem cíclica, dividida em seis fases principais, que foi adaptada para o problema específico de classificação de eventos indesejados em séries temporais para manutenção preditiva. O fluxograma completo da metodologia aplicada pode ser visualizado na Figura 2\. As etapas serão detalhadas ao longo da metodologia.  
![][image2]  
Figura 2 – Fases do modelo de referência CRISP-DM  
Fonte: Chapman et al, 2000

	**Conjunto de dados**

A primeira parte deste projeto se resume a realizar uma revisão da literatura para o problema proposto, identificando o estado atual de desenvolvimento e outros trabalhos desenvolvidos com este dataset.  
O objeto de estudo deste projeto será o 3W dataset e os benchmarks propostos no trabalho de Vargas, 2019\. O 3W dataset é um conjunto de dados obtidos através de historiadores de processo PIMS ou “Plant Information Management System” dos poços de petróleo da Petrobras. Esses dados estão divididos em instâncias, sendo que cada instância corresponde ao período de observação de um evento indesejado nos sistemas de elevação e escoamento desses poços. Essas instâncias possuem por padrão três estados de operação rotulados como estado normal, transiente e falha. Este padrão é exemplificado pela Figura 3\.  
![][image3]  
Figura 3 – Dados de pressão a montante da CKP para uma instância.  
Fonte: Adaptado de 3W Dataset.

Para cada modo de falha têm-se diversas instâncias que podem ser utilizadas para o treinamento. Além das instâncias reais, o dataset possui ainda instâncias simuladas, as quais foram geradas através do simulador Olga™ “dynamic multiphase flow simulator”, amplamente utilizado na indústria do petróleo, e instâncias desenhadas à mão por especialistas da área de elevação e escoamento da Petrobrás (Vargas, 2019).   
![][image4]  
Figura 4 – Tabela número de instâncias por tipo de evento indesejado  
Fonte: Adaptado de 3W Dataset

	**Entendimento dos dados**  
Esta etapa foi realizada para observar e entender os dados disponibilizados pelo 3W Dataset da versão 2.0. Os dados são disponibilizados no formato Parquet e estão disponíveis tanto no repositório do Github quanto no Figshare.  
Cada arquivo representa uma instância que contém um timeframe de um evento indesejado, exceto o grupo de instâncias de operação normal. Cada instância de falha contém dados classificados em três grupos, normal, transiente e falha; juntamente com os dados de sensores, como podemos identificar na Tabela 1, na qual o 0 na coluna class representa o estado normal e o 101 representa o transiente.  
	  
Através da análise do arquivo base utilizado para essa pesquisa, foram identificadas 8 variáveis: P-PDG, P-TPT, T-TPT, P-MON-CKP, T-JUS-CKP, P-JUS-CKP, T-JUS-CKGL, QGL. O significado de cada variável pode ser identificado na Tabela 2\.  
**![][image5]**  
Segundo Vargas et al. (2019), foram definidos seis problemas, os quais estão detalhados na Tabela 3\. A codificação das classes segue um padrão específico: o zero indica a condição normal de produção, códigos de três dígitos representam os estados transientes e números inteiros de um único dígito correspondem às falhas.

**![][image6]**

O presente estudo restringiu-se ao uso dos sensores instalados na Árvore de Natal Molhada (ANM), cujo posicionamento é detalhado na Figura 1\. Devido à localização da ANM no leito marinho, estes instrumentos são classificados como sensores de fundo.

**![][image7]**

Realizou-se uma análise da qualidade dos dados para selecionar apenas os arquivos que contivessem leituras válidas para os três sensores definidos. Conforme apresentado na Tabela 4, os dados de cada poço foram considerados de 'boa qualidade' apenas quando apresentavam as três classes referentes ao problema em questão. Em contrapartida, foram classificados como de 'baixa qualidade' e descartados os poços que, mesmo possuindo as três classes, referiam-se a problemas fora do escopo deste trabalho.

Portanto, com essa informação sabemos que podemos utilizar os poços \[1, 2, 3, 4, 6, 7, 9, 11, 12, 13, 14, 15, 16, 19, 20, 21, 22, 25, 29, 30, 32, 38, 39, 40, 41, 42\], pois possuem essas variáveis que utilizaremos para a modelagem. Podemos verificar ainda que, com esse conjunto de poços, podemos trabalhar com todos os eventos do dataset.

Para os experimentos preliminares reportados neste trabalho, foram selecionadas três variáveis de sensores de fundo (instalados na Árvore de Natal Molhada): P-PDG (Pressão no sensor permanente de fundo), P-TPT (Pressão na cabeça do poço) e T-TPT (Temperatura na cabeça do poço). Esta seleção foi baseada na disponibilidade consistente destes sensores nos poços analisados e em sua relevância para a detecção dos eventos de formação de hidrato (classes 8 e 9).

	**Processamento dos dados**  
	A limpeza dos dados se faz extremamente necessária quando estamos tratando de dados indústriais e ainda mais quando tratamos de operações em condições tão adversas como a exploração de petróleo offshore. A presença de ruído na leitura dos sensores, problemas de conectividade, valores faltantes e variáveis congeladas são comuns nestes dados, devendo ser realizados tratamentos específicos para lidar com cada um desses problemas (Junior, 2023).   
O pipeline de pré-processamento implementado segue uma sequência estruturada de transformações:

1. Imputação de Valores Faltantes: Valores ausentes são preenchidos com a média da respectiva coluna, garantindo a continuidade das séries temporais.  
   2\. Normalização L2: Cada amostra é normalizada utilizando a norma L2, padronizando a magnitude dos valores entre as diferentes variáveis (P-PDG, P-TPT, T-TPT).  
     
   3\. Janelamento Temporal: As séries temporais são segmentadas em janelas deslizantes de 150 amostras consecutivas. O rótulo de cada janela é determinado pela moda (classe mais frequente) dos rótulos das amostras que a compõem.  
     
   4\. Extração de Features Estatísticas: Para cada janela e cada variável, são calculadas 9 features estatísticas: média (mean), mediana (median), desvio padrão (std), mínimo (min), máximo (max), primeiro quartil (Q1), terceiro quartil (Q3), assimetria (skewness) e curtose (kurtosis). Com 3 variáveis, obtém-se um vetor de 27 features por janela.  
   

Esta abordagem transforma o problema de classificação de séries temporais em um problema de classificação supervisionada tradicional, onde cada janela é representada por um vetor de features estatísticas.

![][image8]

**Técnicas de aprendizado de máquina**  
Os modelos de Aprendizado de Máquina Supervisionado constituem a base da inteligência artificial aplicada ao diagnóstico de falhas, sendo o pilar central desta pesquisa. Nesta abordagem, o algoritmo aprende a partir de um conjunto de dados previamente rotulado, onde cada amostra de entrada (“features”) está associada a uma saída correta (Witten et al, 2011). No contexto deste trabalho, a tarefa supervisionada é a de Classificação, cujo objetivo é treinar um modelo para mapear os dados de entrada (as features extraídas das janelas de séries temporais dos sensores) a um rótulo de classe discreto (ex.: Normal, Transiente e Falha).  
A seleção de modelos para este TCC abrange um espectro de algoritmos de classificação, desde modelos base (como Árvores de Decisão, SVM e Redes Neurais Artificiais), que são frequentemente usados para estabelecer baselines de desempenho, até métodos Ensemble (como Bagging, Boosting e Stacking). Os ensembles são técnicas avançadas que combinam múltiplos modelos base para criar um classificador final mais robusto e preciso, sendo o foco principal da investigação deste trabalho (Rosa, 2020; Turan, 2024; Benedito, 2025).

**Árvores de Decisão**  
A Árvore de Decisão (Decision Tree) é um dos modelos fundamentais de aprendizado de máquina supervisionado, amplamente utilizado para tarefas de classificação devido à sua simplicidade e alta interpretabilidade. A estrutura do modelo opera de forma análoga a um fluxograma, onde "nós internos" representam testes em atributos (features) e "folhas" (nós terminais) representam a decisão de classe final (Witten; Frank; Hall, 2011).  
O algoritmo aprende a classificar os dados realizando uma série de partições (divisões) recursivas no conjunto de features. Em cada nó, o algoritmo seleciona o atributo e o ponto de corte que melhor dividem os dados, buscando maximizar a pureza dos nós filhos. Essa "qualidade" da divisão é comumente medida por métricas de impureza, como o Índice Gini e a Entropia (Turan, 2024). O processo de divisão continua até que os nós folhas sejam puros (contenham apenas amostras de uma classe) ou até que um critério de parada, como a profundidade máxima da árvore, seja atingido.  
Embora sua principal vantagem seja a interpretabilidade (pois as regras "se-então" geradas são fáceis de visualizar), a maior limitação das árvores de decisão é sua alta propensão ao sobreajuste (overfitting). Elas tendem a criar regras muito complexas que se ajustam perfeitamente ao ruído dos dados de treinamento, mas falham em generalizar para dados novos. Esta limitação é a principal motivação para o uso de métodos ensemble (como o Random Forest ou o Stacking), que combinam múltiplas árvores para criar um classificador mais robusto e com maior poder de generalização (Turan, 2024).

**“Support Vector Machine”**  
O Support Vector Machine (SVM), ou Máquina de Vetores de Suporte, é um algoritmo de aprendizado supervisionado robusto, amplamente utilizado tanto para classificação quanto para regressão. No contexto da classificação, o objetivo principal do SVM é encontrar um "hiperplano" ótimo que separe os dados de diferentes classes em um espaço de features de alta dimensão. O hiperplano ótimo é definido como aquele que maximiza a margem — a distância entre o hiperplano e os pontos de dados mais próximos de cada classe. Esses pontos, que ficam exatamente na borda da margem e a definem, são conhecidos como "vetores de suporte" (daí o nome do algoritmo). Ao focar apenas nesses pontos críticos, o SVM tende a ser computacionalmente eficiente e eficaz, mesmo em conjuntos de dados com muitas dimensões.  
A principal vantagem do SVM é sua capacidade de lidar com dados não linearmente separáveis através do "truque do kernel" (kernel trick). O algoritmo utiliza funções de kernel (como o Linear, Polinomial ou o Radial Basis Function \- RBF) para mapear os dados de entrada para um espaço de dimensão superior. Nesse novo espaço, os dados que antes não eram separáveis por uma linha reta podem, então, ser separados por um hiperplano linear. No contexto de problemas de detecção de falhas industriais, o SVM é frequentemente aplicado como um poderoso classificador de baseline. Modelos como o Linear SVC (Support Vector Classifier), que é uma implementação de SVM com kernel linear, são testados para avaliar o desempenho em problemas complexos de classificação multivariada (Turan, 2024).

**Redes Neurais**  
As Redes Neurais Artificiais (RNAs) são modelos de aprendizado de máquina inspirados na estrutura do cérebro humano, pertencentes à família do Deep Learning (Aprendizagem Profunda). Elas são projetadas para aprender padrões complexos e não lineares diretamente dos dados, sendo compostas por camadas de "neurônios" (nós) interconectados (Figueiredo, 2023). As RNAs são particularmente poderosas para tarefas de classificação e prognóstico em processos industriais complexos, onde as relações entre as variáveis de entrada (sensores) e as saídas (falhas) não são facilmente descritas por modelos estatísticos tradicionais (Junior, 2023). Dentre as diversas arquiteturas de redes neurais, duas se destacam para problemas de classificação:  
MLP (Multilayer Perceptron): O MLP é a arquitetura de rede neural feedforward clássica. Ele consiste em, no mínimo, três camadas: uma camada de entrada (que recebe as features), uma ou mais camadas ocultas (onde ocorrem os cálculos não lineares) e uma camada de saída (que produz o resultado da classificação). O MLP é um classificador universal, capaz de aprender qualquer função contínua, sendo frequentemente utilizado como um modelo de baseline robusto para dados tabulares (Figueiredo, 2023). No entanto, ele não possui memória interna e trata cada amostra (ou janela) de forma independente, não sendo ideal para capturar a ordem temporal dos dados.

Arquitetura MLP Implementada: Neste trabalho, a rede MLP foi configurada com uma arquitetura de três camadas ocultas com 128, 64 e 32 neurônios, respectivamente, seguidas por uma camada de saída com 3 neurônios (correspondentes às classes Normal, Transiente e Falha). A função de ativação ReLU foi utilizada nas camadas ocultas, e a otimização foi realizada com o algoritmo Adam (learning rate de 0.0005), minimizando a função de perda Cross-Entropy. O treinamento foi conduzido com batch size de 64 amostras.  
LSTM (Long Short-Term Memory): Um LSTM é um tipo avançado de Rede Neural Recorrente (RNN), projetada especificamente para modelar dados sequenciais e séries temporais (Alves, 2023). Diferente do MLP, as LSTMs possuem "portões" e uma "célula de memória" interna que permitem ao modelo reter informações de passos de tempo muito anteriores e decidir quais informações manter ou descartar. Isso resolve o problema de "desvanecimento de gradiente" das RNNs tradicionais e torna as LSTMs excepcionalmente eficazes em aprender padrões e dependências de longo prazo, como as que precedem um evento indesejado em um poço de petróleo (Figueiredo, 2023; Alves, 2023).

**Bagging (Random Forest)**  
Os métodos ensemble do tipo Bagging (Bootstrap Aggregating) são projetados para melhorar a estabilidade e a precisão dos algoritmos de aprendizado de máquina, reduzindo a variância e o overfitting. A técnica funciona treinando múltiplos modelos base (comumente Árvores de Decisão) em paralelo. Cada modelo é treinado em um subconjunto de dados diferente, criado através de amostragem com reposição (bootstrap). A predição final do ensemble é então obtida pela "agregação" dos resultados de todos os modelos individuais, que no caso da classificação, é feita por um processo de votação majoritária (Witten et al, 2011).  
O Random Forest (Floresta Aleatória) é a implementação mais popular e robusta da técnica de Bagging. Ele utiliza Árvores de Decisão como seus modelos base, mas introduz uma camada adicional de aleatoriedade: ao construir cada árvore, em cada divisão (nó), apenas um subconjunto aleatório de features (variáveis) é considerado. Esta dupla aleatoriedade (nas amostras e nas features) produz árvores altamente "decorrelacionadas".  
O resultado é um classificador ensemble que corrige a principal fraqueza da Árvore de Decisão (sua tendência ao overfitting). Por sua alta performance e robustez comprovada em dados desbalanceados, o Random Forest é amplamente aplicado como um baseline de alto desempenho (Turan, 2024\) e como uma solução comprovada para a detecção de falhas na indústria de petróleo (Proença, 2022).

**Boosting**  
Os métodos de Boosting (reforço) formam uma classe poderosa de algoritmos de ensemble que, diferentemente do Bagging, constroem os modelos base de forma sequencial. A premissa central do Boosting é que cada novo modelo adicionado ao ensemble é treinado para corrigir os erros cometidos pelos modelos anteriores, focando progressivamente nas amostras mais difíceis de classificar (Witten et al, 2011).  
Adaptive Boosting (AdaBoost): É o algoritmo pioneiro de Boosting. O AdaBoost funciona ajustando iterativamente os pesos das amostras de treinamento. As amostras que foram classificadas incorretamente pelo modelo anterior recebem um peso maior, forçando o próximo modelo da sequência a focar mais nelas. A predição final é uma soma ponderada dos votos de todos os modelos base (Turan, 2024).  
Gradient Boosting (GBM): É uma generalização mais flexível do AdaBoost. Em vez de ajustar os pesos das amostras, o Gradient Boosting treina cada novo modelo para prever os erros residuais (o "gradiente" da função de perda) do modelo anterior. Essencialmente, cada árvore aprende com os erros da árvore que a antecedeu (Witten et al, 2011).  
eXtreme Gradient Boosting (XGBoost): Não é um novo algoritmo, mas sim uma implementação altamente otimizada, escalável e de alto desempenho do Gradient Boosting. O XGBoost tornou-se o padrão da indústria e de competições de machine learning por incluir duas melhorias cruciais: regularização (L1 e L2) em sua função de custo, o que previne o overfitting, e a capacidade de processamento paralelo (incluindo uso de GPU) durante a construção das árvores.  
Light Gradient Boosting Machine (LightGBM): É uma implementação de Gradient Boosting desenvolvida pela Microsoft, que compete diretamente com o XGBoost. Seu principal diferencial é a velocidade e a eficiência de memória. Enquanto o XGBoost cresce as árvores "nível a nível", o LightGBM cresce "folha a folha" (leaf-wise), escolhendo a folha que mais reduzirá a perda. Isso o torna significativamente mais rápido em datasets muito grandes.  
Para problemas de classificação de falhas, onde os eventos são raros e difíceis de detectar, os métodos de Boosting (especialmente XGBoost e LightGBM) são considerados o estado da arte, superando frequentemente outros algoritmos em métricas de precisão como o F1-Score (Turan, 2024).

**Stacking**  
O Stacking (Empilhamento), também conhecido como Stacked Generalization, é uma das arquiteturas de ensemble mais avançadas e poderosas. Diferente do Bagging e do Boosting, que geralmente combinam modelos homogêneos (do mesmo tipo), o Stacking foi projetado para combinar modelos heterogêneos (de tipos diferentes), aprendendo a ponderar suas predições de forma otimizada (Witten et al, 2011).  
A arquitetura do Stacking é tipicamente implementada em dois níveis:

* Nível 0 (Modelos Base): Neste nível, um conjunto de modelos base (ex.: um LSTM, um Random Forest e um SVM) é treinado de forma independente no conjunto de dados de treino. O objetivo é criar "especialistas" que aprendam diferentes aspectos dos dados.  
* Nível 1 (Meta-Modelo): As predições geradas pelos modelos de Nível 0 (sobre um conjunto de validação, para evitar overfitting) são coletadas e usadas como features (atributos) para treinar um segundo modelo, chamado de "meta-modelo" ou "generalizador".

O meta-modelo (que pode ser um algoritmo simples como a Regressão Logística ou um mais complexo como o XGBoost) aprende quais modelos base são mais confiáveis para quais tipos de previsões e como combinar suas saídas para produzir a classificação final. A principal vantagem do Stacking é sua capacidade de superar o desempenho de qualquer um dos modelos base individuais. Essa abordagem está alinhada com o desenvolvimento de sistemas ensemble complexos para a detecção de falhas na indústria de petróleo, onde a combinação de múltiplos algoritmos (por exemplo, através de um sistema de votação ou meta-classificação) tem se mostrado eficaz para aumentar a robustez e a precisão do diagnóstico (Benedito, 2025).  
Para validar a eficácia da abordagem de Stacking, seu desempenho será comparado diretamente com o desempenho dos modelos base (Nível 0\) treinados individualmente utilizando os índices estatísticos e métricas abordadas no próximo tópico.

**Avaliação das técnicas de aprendizado de máquina**  

A avaliação e comparação do desempenho dos modelos de machine learning foram realizadas exclusivamente sobre o conjunto de Teste, garantindo que a performance fosse medida em dados rigorosamente novos e nunca vistos durante o treinamento ou a validação. O conjunto de dados foi dividido utilizando uma estratégia de holdout estratificado com proporção 80/20 (treinamento/teste), mantendo a distribuição de classes em ambos os conjuntos.

Uma consideração crítica para o 3W dataset é o seu desbalanceamento de classes intrínseco: as instâncias de operação "Normal" são vastamente mais numerosas que as instâncias de "Falha". Neste cenário, a métrica de Acurácia (Accuracy) isolada é inadequada e enganosa, pois um modelo trivial que previsse "Normal" 100% do tempo alcançaria uma acurácia elevada, mas seria completamente inútil para o prognóstico de falhas (ROSA, 2020).

Portanto, a avaliação dos modelos foi focada em um conjunto abrangente de métricas robustas ao desbalanceamento, derivadas da Matriz de Confusão, que é a principal ferramenta para uma análise qualitativa dos erros do classificador (Figueiredo, 2023). As métricas quantitativas utilizadas para a comparação, em linha com as metodologias de benchmarking para este dataset (Turan, 2024; Proença, 2022; Rosa, 2020), foram:

* **Acurácia Balanceada (Balanced Accuracy)**: Métrica que ajusta a acurácia tradicional para considerar o desbalanceamento de classes, calculando a média das sensibilidades de cada classe. Esta métrica é particularmente importante para avaliar o desempenho geral em datasets desbalanceados.

* **Precisão (Precision)**: Mede a proporção de predições positivas (falhas) que estavam corretas. Uma alta precisão indica uma baixa taxa de falsos positivos, o que é crucial para evitar alarmes falsos e intervenções desnecessárias na operação.

* **Sensibilidade ou Revocação (Recall)**: Mede a proporção de eventos de falha reais que o modelo foi capaz de identificar corretamente. Esta é, frequentemente, a métrica mais crítica para a manutenção preditiva, pois uma alta sensibilidade indica uma baixa taxa de falsos negativos (falhas não detectadas).

* **F1-Score**: Sendo a média harmônica entre a precisão e a sensibilidade, o F1-Score é a métrica primária utilizada para a comparação de desempenho. O F1-Score só é alto quando ambas, precisão e sensibilidade, são altas, fornecendo uma avaliação única e robusta para classes desbalanceadas (Figueiredo, 2023; Turan, 2024).

* **Matriz de Confusão**: Ferramenta visual que permite analisar detalhadamente os tipos de erros cometidos pelo classificador, identificando padrões de confusão entre as classes Normal e Abnormal (eventos indesejados).

A comparação final entre os modelos ensemble e os modelos base foi realizada avaliando-se todas estas métricas de forma integrada, com ênfase especial no F1-Score e na Acurácia Balanceada, para determinar qual metodologia oferece a detecção mais confiável e robusta. O sucesso da metodologia será medido pela comprovação de que o modelo de Stacking alcança desempenho competitivo ou superior na classificação das falhas em comparação aos modelos base isoladamente.

**Modelagem**  
A estratégia experimental foi estruturada em dois blocos distintos de avaliação. O primeiro bloco foca na performance individualizada, aplicando os algoritmos de classificação aos arquivos de cada poço de petróleo separadamente. O segundo bloco propõe uma abordagem unificada, consolidando em um único dataset todos os poços que apresentam o mesmo tipo de problema, submetendo este conjunto ao treinamento e teste.

A implementação dos modelos foi realizada utilizando as bibliotecas scikit-learn (para RF e SVM) e PyTorch (para MLP). O conjunto de dados, após o pré-processamento e extração de features, foi dividido em conjuntos de treinamento (80%) e teste (20%) através de uma estratégia de holdout estratificado, garantindo a manutenção da proporção de classes em ambos os conjuntos. A seed aleatória foi fixada em 42 para garantir a reprodutibilidade dos experimentos.

Para o modelo MLP, especificamente, o conjunto de treinamento foi processado em batches de 64 amostras, e o treinamento foi conduzido por 1 época completa, dado o volume significativo de dados disponível após o janelamento.

**Pipeline de Transformação de Dados**

O fluxo completo de transformação dos dados pode ser sumarizado da seguinte forma:

1. Entrada: Séries temporais brutas de N amostras × 3 variáveis (P-PDG, P-TPT, T-TPT)  
2. Janelamento: Criação de janelas de 150 amostras × 3 variáveis  
3. Extração de Features: Transformação para 27 features estatísticas por janela  
4. Saída: Vetor de features → Modelo de classificação → 3 classes

Esta transformação permite que modelos tradicionais de machine learning (RF, SVM) e redes neurais feedforward (MLP) sejam aplicados diretamente ao problema, sem a necessidade de arquiteturas especializadas em séries temporais (como LSTM) nesta etapa inicial do estudo.

O primeiro passo após a limpeza dos dados é separá-lo em dois conjuntos de dados, esse conjunto de dados é separado de forma aleatória, um para treinamento e outro para avaliação do algoritmo, correspondentes respectivamente a 80% e 20% do conjunto de dados.  
Contudo, é importante ressaltar que a aplicação do RF, SVM e MLP não encerra o escopo deste trabalho. O objetivo central é utilizar os resultados destes classificadores individuais como linha de base (baseline) para, posteriormente, construir e validar modelos de Stacking Ensemble. A intenção é comparar se a combinação estratégica dessas predições oferece métricas de desempenho superiores às obtidas pelos modelos isolados.

**Resultados Preliminares**

Os experimentos preliminares concentraram-se na avaliação do desempenho de classificadores individuais e modelos de conjunto para a detecção de eventos indesejados relacionados à formação de hidratos (eventos 8 e 9) do 3W dataset. Foram implementados e avaliados quatro modelos: Random Forest (RF), Support Vector Machine (SVM), Multilayer Perceptron (MLP) e um modelo de Stacking Ensemble combinando múltiplos classificadores.

A Tabela 5 apresenta uma síntese comparativa das métricas de desempenho obtidas por cada modelo no conjunto de teste. Os resultados demonstram variações significativas entre as diferentes abordagens, evidenciando a importância da seleção adequada do algoritmo para o problema de detecção de anomalias em sistemas de elevação de petróleo.

**Tabela 5 – Comparação de Desempenho dos Modelos de Classificação**

| Modelo | Acurácia Balanceada | Precisão | Sensibilidade (Recall) | F1-Score |
|--------|---------------------|----------|------------------------|----------|
| Random Forest | 0.9209 | 0.9266 | 0.9162 | 0.9162 |
| SVM | 0.8228 | 0.8234 | 0.8231 | 0.8232 |
| MLP | 0.8134 | 0.8140 | 0.8123 | 0.8125 |
| Stacking | 0.9189 | 0.9246 | 0.9141 | 0.9141 |

Fonte: Elaborado pelo autor.

**Análise do Desempenho dos Modelos Base**

O modelo Random Forest apresentou o melhor desempenho entre os classificadores individuais, alcançando um F1-Score de 0.9162 e uma acurácia balanceada de 0.9209. Este resultado está alinhado com a literatura, que aponta o RF como uma solução robusta para problemas de classificação com dados desbalanceados (Turan, 2024; Proença, 2022). A alta precisão (0.9266) indica uma baixa taxa de falsos positivos, minimizando alarmes falsos que poderiam levar a intervenções desnecessárias. A sensibilidade de 0.9162 demonstra que o modelo é capaz de identificar corretamente mais de 91% dos eventos de formação de hidrato, o que é fundamental para a manutenção preditiva.

A análise da matriz de confusão do Random Forest (Tabela 6) revela que, de um total de 525.484 instâncias anormais no conjunto de teste, o modelo classificou corretamente 524.833 casos, resultando em apenas 651 falsos negativos (eventos de falha não detectados). Para a classe Normal, de 531.446 instâncias, 514.491 foram corretamente identificadas, com 16.955 falsos positivos.

**Tabela 6 – Matriz de Confusão: Random Forest**

|  | Predição Abnormal | Predição Normal |
|---|---|---|
| **Atual Abnormal** | 524.833 | 651 |
| **Atual Normal** | 16.955 | 514.491 |

Fonte: Elaborado pelo autor.

O Support Vector Machine apresentou desempenho intermediário, com F1-Score de 0.8232 e acurácia balanceada de 0.8228. Embora inferior ao RF, o SVM demonstrou capacidade razoável de generalização, com precisão e sensibilidade equilibradas em torno de 0.82. Este resultado sugere que o kernel utilizado (provavelmente linear ou RBF) foi capaz de encontrar um hiperplano de separação adequado, mas não tão eficaz quanto a abordagem ensemble do Random Forest.

O Multilayer Perceptron (MLP) apresentou o desempenho mais modesto entre os modelos avaliados, com F1-Score de 0.8125 e acurácia balanceada de 0.8134. Este resultado pode ser atribuído a diversos fatores: (1) a arquitetura da rede neural pode não ter sido otimizada para este problema específico; (2) o número de épocas de treinamento (apenas 1 época) pode ter sido insuficiente para convergência adequada; (3) redes neurais feedforward como o MLP não capturam naturalmente as dependências temporais presentes em séries temporais, mesmo após a extração de features estatísticas. Estes resultados indicam que arquiteturas mais sofisticadas, como LSTM ou Transformers, podem ser necessárias para explorar plenamente o potencial das redes neurais neste contexto.

**Análise do Modelo de Stacking Ensemble**

O modelo de Stacking Ensemble, que combina as predições dos modelos base através de um meta-classificador, alcançou um F1-Score de 0.9141 e acurácia balanceada de 0.9189. Estes resultados posicionam o Stacking como o segundo melhor modelo, superando significativamente o SVM e o MLP, mas apresentando desempenho ligeiramente inferior ao Random Forest individual.

A precisão do Stacking (0.9246) foi a segunda mais alta, ficando apenas 0.002 pontos abaixo do RF, enquanto a sensibilidade (0.9141) também se manteve em patamar elevado. Esta performance demonstra que a estratégia de combinar múltiplos classificadores heterogêneos através de um meta-modelo é eficaz para o problema de detecção de anomalias, validando a hipótese central deste trabalho.

É importante destacar que, embora o Stacking não tenha superado o Random Forest neste experimento preliminar, sua performance competitiva sugere que a abordagem ensemble possui potencial significativo. A diferença de apenas 0.002 no F1-Score (0.9162 vs 0.9141) é marginal e pode ser atribuída a diversos fatores, incluindo a configuração dos hiperparâmetros do meta-classificador e a seleção dos modelos base. Além disso, o Stacking demonstrou maior robustez que os modelos individuais SVM e MLP, o que indica que a combinação de preditores heterogêneos efetivamente mitiga as fraquezas individuais de cada algoritmo.

**Discussão dos Resultados**

A análise comparativa dos resultados revela três insights principais:

1. **Superioridade dos Métodos Ensemble**: Tanto o Random Forest (um ensemble de árvores de decisão via Bagging) quanto o Stacking (ensemble de modelos heterogêneos) superaram significativamente os classificadores individuais SVM e MLP. Este resultado corrobora a teoria de que métodos ensemble, ao combinar múltiplas perspectivas de aprendizado, são mais robustos e generalizáveis para problemas complexos de classificação (Witten et al., 2011).

2. **Desafios das Redes Neurais Feedforward**: O desempenho inferior do MLP sugere que a transformação de séries temporais em features estatísticas, embora útil para modelos tradicionais, pode resultar em perda de informação temporal relevante. Trabalhos futuros devem investigar arquiteturas recorrentes (LSTM) ou baseadas em atenção (Transformers) que processam diretamente as sequências temporais.

3. **Potencial do Stacking**: Embora o Stacking não tenha superado o RF neste experimento, sua performance competitiva (diferença de apenas 0.2% no F1-Score) demonstra que a abordagem de meta-aprendizado é promissora. A otimização dos hiperparâmetros do meta-classificador e a inclusão de modelos base adicionais (como XGBoost ou LightGBM) podem potencialmente elevar o desempenho do Stacking acima do RF.

**Limitações e Trabalhos Futuros**

Os resultados apresentados devem ser interpretados considerando algumas limitações metodológicas:

- Os experimentos foram conduzidos especificamente para os eventos 8 e 9 (formação de hidratos). A generalização para outros tipos de eventos indesejados do 3W dataset ainda precisa ser validada.
- O modelo MLP foi treinado com apenas 1 época, o que pode ter limitado sua capacidade de aprendizado. Experimentos com maior número de épocas e técnicas de regularização (dropout, early stopping) são necessários.
- A arquitetura do modelo de Stacking e a seleção do meta-classificador não foram otimizadas através de busca em grade ou validação cruzada, o que pode ter impactado seu desempenho.

Como próximos passos, recomenda-se: (1) expandir a avaliação para todos os eventos indesejados do dataset; (2) implementar e avaliar arquiteturas LSTM para capturar dependências temporais; (3) realizar otimização de hiperparâmetros via Grid Search ou Bayesian Optimization; (4) investigar técnicas de balanceamento de classes (SMOTE, ADASYN) para melhorar a detecção de eventos raros.

**Resultados Preliminares**

Os experimentos preliminares concentraram-se na avaliação do desempenho de classificadores individuais e modelos de conjunto para a detecção de eventos indesejados relacionados à formação de hidratos (eventos 8 e 9) do 3W dataset. Foram implementados e avaliados quatro modelos: Random Forest (RF), Support Vector Machine (SVM), Multilayer Perceptron (MLP) e um modelo de Stacking Ensemble combinando múltiplos classificadores.

A Tabela 5 apresenta uma síntese comparativa das métricas de desempenho obtidas por cada modelo no conjunto de teste. Os resultados demonstram variações significativas entre as diferentes abordagens, evidenciando a importância da seleção adequada do algoritmo para o problema de detecção de anomalias em sistemas de elevação de petróleo.

**Tabela 5 – Comparação de Desempenho dos Modelos de Classificação**

| Modelo | Acurácia Balanceada | Precisão | Sensibilidade (Recall) | F1-Score |
|--------|---------------------|----------|------------------------|----------|
| Random Forest | 0.9209 | 0.9266 | 0.9162 | 0.9162 |
| SVM | 0.8228 | 0.8234 | 0.8231 | 0.8232 |
| MLP | 0.8134 | 0.8140 | 0.8123 | 0.8125 |
| Stacking | 0.9189 | 0.9246 | 0.9141 | 0.9141 |

Fonte: Elaborado pelo autor.

**Análise do Desempenho dos Modelos Base**

O modelo Random Forest apresentou o melhor desempenho entre os classificadores individuais, alcançando um F1-Score de 0.9162 e uma acurácia balanceada de 0.9209. Este resultado está alinhado com a literatura, que aponta o RF como uma solução robusta para problemas de classificação com dados desbalanceados (Turan, 2024; Proença, 2022). A alta precisão (0.9266) indica uma baixa taxa de falsos positivos, minimizando alarmes falsos que poderiam levar a intervenções desnecessárias. A sensibilidade de 0.9162 demonstra que o modelo é capaz de identificar corretamente mais de 91% dos eventos de formação de hidrato, o que é fundamental para a manutenção preditiva.

A análise da matriz de confusão do Random Forest (Tabela 6) revela que, de um total de 525.484 instâncias anormais no conjunto de teste, o modelo classificou corretamente 524.833 casos, resultando em apenas 651 falsos negativos (eventos de falha não detectados). Para a classe Normal, de 531.446 instâncias, 514.491 foram corretamente identificadas, com 16.955 falsos positivos.

**Tabela 6 – Matriz de Confusão: Random Forest**

|  | Predição Abnormal | Predição Normal |
|---|---|---|
| **Atual Abnormal** | 524.833 | 651 |
| **Atual Normal** | 16.955 | 514.491 |

Fonte: Elaborado pelo autor.

O Support Vector Machine apresentou desempenho intermediário, com F1-Score de 0.8232 e acurácia balanceada de 0.8228. Embora inferior ao RF, o SVM demonstrou capacidade razoável de generalização, com precisão e sensibilidade equilibradas em torno de 0.82. Este resultado sugere que o kernel utilizado (provavelmente linear ou RBF) foi capaz de encontrar um hiperplano de separação adequado, mas não tão eficaz quanto a abordagem ensemble do Random Forest.

O Multilayer Perceptron (MLP) apresentou o desempenho mais modesto entre os modelos avaliados, com F1-Score de 0.8125 e acurácia balanceada de 0.8134. Este resultado pode ser atribuído a diversos fatores: (1) a arquitetura da rede neural pode não ter sido otimizada para este problema específico; (2) o número de épocas de treinamento (apenas 1 época) pode ter sido insuficiente para convergência adequada; (3) redes neurais feedforward como o MLP não capturam naturalmente as dependências temporais presentes em séries temporais, mesmo após a extração de features estatísticas. Estes resultados indicam que arquiteturas mais sofisticadas, como LSTM ou Transformers, podem ser necessárias para explorar plenamente o potencial das redes neurais neste contexto.

**Análise do Modelo de Stacking Ensemble**

O modelo de Stacking Ensemble, que combina as predições dos modelos base através de um meta-classificador, alcançou um F1-Score de 0.9141 e acurácia balanceada de 0.9189. Estes resultados posicionam o Stacking como o segundo melhor modelo, superando significativamente o SVM e o MLP, mas apresentando desempenho ligeiramente inferior ao Random Forest individual.

A precisão do Stacking (0.9246) foi a segunda mais alta, ficando apenas 0.002 pontos abaixo do RF, enquanto a sensibilidade (0.9141) também se manteve em patamar elevado. Esta performance demonstra que a estratégia de combinar múltiplos classificadores heterogêneos através de um meta-modelo é eficaz para o problema de detecção de anomalias, validando a hipótese central deste trabalho.

É importante destacar que, embora o Stacking não tenha superado o Random Forest neste experimento preliminar, sua performance competitiva sugere que a abordagem ensemble possui potencial significativo. A diferença de apenas 0.002 no F1-Score (0.9162 vs 0.9141) é marginal e pode ser atribuída a diversos fatores, incluindo a configuração dos hiperparâmetros do meta-classificador e a seleção dos modelos base. Além disso, o Stacking demonstrou maior robustez que os modelos individuais SVM e MLP, o que indica que a combinação de preditores heterogêneos efetivamente mitiga as fraquezas individuais de cada algoritmo.

**Discussão dos Resultados**

A análise comparativa dos resultados revela três insights principais:

1. **Superioridade dos Métodos Ensemble**: Tanto o Random Forest (um ensemble de árvores de decisão via Bagging) quanto o Stacking (ensemble de modelos heterogêneos) superaram significativamente os classificadores individuais SVM e MLP. Este resultado corrobora a teoria de que métodos ensemble, ao combinar múltiplas perspectivas de aprendizado, são mais robustos e generalizáveis para problemas complexos de classificação (Witten et al., 2011).

2. **Desafios das Redes Neurais Feedforward**: O desempenho inferior do MLP sugere que a transformação de séries temporais em features estatísticas, embora útil para modelos tradicionais, pode resultar em perda de informação temporal relevante. Trabalhos futuros devem investigar arquiteturas recorrentes (LSTM) ou baseadas em atenção (Transformers) que processam diretamente as sequências temporais.

3. **Potencial do Stacking**: Embora o Stacking não tenha superado o RF neste experimento, sua performance competitiva (diferença de apenas 0.2% no F1-Score) demonstra que a abordagem de meta-aprendizado é promissora. A otimização dos hiperparâmetros do meta-classificador e a inclusão de modelos base adicionais (como XGBoost ou LightGBM) podem potencialmente elevar o desempenho do Stacking acima do RF.

**Limitações e Trabalhos Futuros**

Os resultados apresentados devem ser interpretados considerando algumas limitações metodológicas:

- Os experimentos foram conduzidos especificamente para os eventos 8 e 9 (formação de hidratos). A generalização para outros tipos de eventos indesejados do 3W dataset ainda precisa ser validada.
- O modelo MLP foi treinado com apenas 1 época, o que pode ter limitado sua capacidade de aprendizado. Experimentos com maior número de épocas e técnicas de regularização (dropout, early stopping) são necessários.
- A arquitetura do modelo de Stacking e a seleção do meta-classificador não foram otimizadas através de busca em grade ou validação cruzada, o que pode ter impactado seu desempenho.

Como próximos passos, recomenda-se: (1) expandir a avaliação para todos os eventos indesejados do dataset; (2) implementar e avaliar arquiteturas LSTM para capturar dependências temporais; (3) realizar otimização de hiperparâmetros via Grid Search ou Bayesian Optimization; (4) investigar técnicas de balanceamento de classes (SMOTE, ADASYN) para melhorar a detecção de eventos raros.

**Conclusão(ões) ou Considerações Finais**

O presente estudo demonstrou a viabilidade e eficácia do uso de técnicas de Aprendizado de Máquina e Ensemble Learning para o diagnóstico de anomalias críticas em sistemas de produção de petróleo offshore. A aplicação da metodologia CRISP-DM permitiu uma estruturação eficiente e sistemática desde o entendimento dos dados até a avaliação rigorosa dos modelos, validando sua adequação para projetos de ciência de dados aplicados à manutenção preditiva.

Os resultados experimentais obtidos para a detecção de eventos de formação de hidratos (classes 8 e 9) do 3W dataset permitiram extrair as seguintes conclusões principais:

**Eficácia Comprovada dos Modelos Ensemble**: O Random Forest demonstrou desempenho superior entre todos os modelos avaliados, alcançando F1-Score de 0.9162 e acurácia balanceada de 0.9209. Este resultado valida a eficácia dos métodos ensemble baseados em Bagging para problemas de classificação com dados desbalanceados, confirmando os achados da literatura (Turan, 2024; Proença, 2022). A capacidade do RF de identificar corretamente mais de 91% dos eventos de falha, mantendo simultaneamente alta precisão (0.9266), demonstra seu potencial para aplicação prática em sistemas de manutenção preditiva.

**Validação da Abordagem de Stacking**: O modelo de Stacking Ensemble alcançou desempenho competitivo (F1-Score de 0.9141), posicionando-se como a segunda melhor abordagem e superando significativamente os classificadores individuais SVM e MLP. Embora não tenha superado o Random Forest neste experimento preliminar, a diferença marginal de apenas 0.2% no F1-Score sugere que a estratégia de combinar múltiplos classificadores heterogêneos através de meta-aprendizado é promissora e robusta. Este resultado valida parcialmente a hipótese central do trabalho, demonstrando que o Stacking efetivamente mitiga as fraquezas individuais dos modelos base e oferece uma alternativa viável para sistemas de diagnóstico de falhas.

**Qualidade e Importância do Pré-processamento**: A etapa de pré-processamento, incluindo imputação de valores faltantes, normalização L2, janelamento temporal com 150 amostras e extração de 27 features estatísticas, foi fundamental para transformar séries temporais brutas em representações adequadas para os modelos de classificação. Esta pipeline permitiu que algoritmos tradicionais de machine learning alcançassem desempenho elevado, demonstrando que a engenharia de features é tão importante quanto a seleção do algoritmo para o sucesso de projetos de manutenção preditiva.

**Desafios das Redes Neurais Feedforward**: O desempenho inferior do MLP (F1-Score de 0.8125) em comparação aos métodos ensemble sugere que redes neurais feedforward, quando aplicadas a features estatísticas extraídas de séries temporais, podem não capturar adequadamente as dependências temporais complexas presentes nos dados. Este resultado indica que arquiteturas especializadas em séries temporais, como LSTM ou Transformers, devem ser investigadas em trabalhos futuros para explorar plenamente o potencial das redes neurais profundas neste contexto.

**Contribuição para a Manutenção Preditiva na Indústria de O&G**: A metodologia proposta valida o uso do 3W dataset como uma ferramenta de benchmark poderosa e essencial para o desenvolvimento de sistemas de Manutenção Preditiva mais seguros, eficientes e confiáveis na indústria de óleo e gás. Os resultados demonstram que é possível alcançar taxas de detecção superiores a 91% para eventos críticos como a formação de hidratos, o que pode resultar em redução significativa de custos operacionais, aumento da segurança e minimização de impactos ambientais.

**Perspectivas Futuras**

Como próximos passos para a continuidade desta pesquisa, recomenda-se:

1. Expandir a avaliação para todos os eventos indesejados do 3W dataset (eventos 1 a 9), validando a generalização da metodologia para diferentes tipos de anomalias.

2. Implementar e avaliar arquiteturas de redes neurais recorrentes (LSTM, GRU) e baseadas em atenção (Transformers) para capturar dependências temporais de longo prazo.

3. Realizar otimização sistemática de hiperparâmetros através de técnicas como Grid Search, Random Search ou Bayesian Optimization, especialmente para o meta-classificador do modelo de Stacking.

4. Investigar a inclusão de modelos base adicionais no Stacking, como XGBoost, LightGBM e CatBoost, que têm demonstrado desempenho superior em competições de machine learning.

5. Explorar técnicas avançadas de balanceamento de classes (SMOTE, ADASYN, Tomek Links) para melhorar a detecção de eventos raros e minoritários.

6. Avaliar a aplicabilidade da metodologia em cenários de produção real, considerando aspectos como latência de predição, custo computacional e integração com sistemas SCADA existentes.

Em síntese, este trabalho demonstrou que métodos ensemble, particularmente Random Forest e Stacking, são altamente eficazes para a detecção de anomalias em sistemas de elevação de petróleo, oferecendo uma base sólida para o desenvolvimento de sistemas de manutenção preditiva inteligentes e confiáveis na indústria de óleo e gás.

**Referências**

Agência Nacional de Petróleo, Gás Natural e Biocombustíveis \[ANP\]. 2023\. Anuário Estatístico Brasileiro do Petróleo, Gás Natural e Biocombustíveis 2023\. Rio de Janeiro: ANP. Disponível em: [https://www.gov.br/anp/pt-br/centrais-de-conteudo/publicacoes/anuario-estatistico](https://www.gov.br/anp/pt-br/centrais-de-conteudo/publicacoes/anuario-estatistico). Acesso em: 02 nov. 2025

Alves, A.V.S. 2023\. Sensores Virtuais Baseados em Aprendizado de Máquina para Poços de Petróleo. Trabalho de Conclusão de Curso de Graduação em Engenharia Mecânica. Universidade de Brasília, Brasília, DF, Brasil.

Benedito, V.H.L. 2025\. Desenvolvimento de um Sistema Ensemble para a Detecção e Classificação de Anomalias em Poços de Petróleo Off-Shore. Trabalho de Conclusão de Curso de Graduação em Engenharia Química. Universidade Estadual de Maringá, Maringá, PR, Brasil.

Canevarolo Jr., S.V. 2010\. Ciência dos Polímeros: um texto básico para tecnólogos e engenheiros. 3ed. rev. e ampl. Artliber Editora, São Paulo, SP, Brasil.

Chapman, P.; Clinton, J.; Kerber, R.; Khabaza, T.; Reinartz, T.; Shearer, C.; With, R. 2000\. *CRISP-DM 1.0: Step-by-step data mining guide*. SPSS Inc., Copenhagen, Dinamarca.

Figueiredo, I.S. 2023\. Uma Nova Abordagem de Inteligência Artificial Baseada em Auto Aprendizagem Profunda para Manutenção Preditiva em um Ambiente de Produção de Petróleo e Gás Offshore. Tese de Doutorado em Modelagem Computacional e Tecnologia Industrial. Centro Universitário SENAI CIMATEC, Salvador, BA, Brasil.

IEA (International Energy Agency). 2018\. The Future of Petrochemicals: Towards more sustainable plastics and fertilisers. Paris: IEA. 287p. Disponível em: [https://www.iea.org/reports/the-future-of-petrochemicals](https://www.iea.org/reports/the-future-of-petrochemicals). Acesso em: n.d.

Junior, A.J.M. 2023\. Integração Humano-Máquina para o Monitoramento de Processos Industriais Baseado em Dados. Tese de Doutorado em Engenharia Química. COPPE, Universidade Federal do Rio de Janeiro, Rio de Janeiro, RJ, Brasil.

Kourentzes, N.; Barrow, D.K.; Crone, S.F. 2014\. Neural network ensemble operators for time series forecasting. Expert Systems With Applications 41(9): 4235-4244.

Lopes, L.G.O. 2025\. Open-World Learning Applied to Oil Wells Using Autoencoder-Based Clustering. Tese de Doutorado em Engenharia Civil. Universidade Federal de Alagoas, Maceió, AL, Brasil.

Machado, A.P.F. 2024\. Methodologies to Improve One-Class Classifier Performance Applied to Multivariate Time Series. Tese de Doutorado em Engenharia Elétrica. Universidade Federal do Espírito Santo, Serra, ES, Brasil.

Proença, M.G. 2022\. Modelos de Aprendizado de Máquina Aplicados à Detecção de Anomalias em Poços Produtores de Petróleo. Trabalho de Conclusão de Curso de Graduação em Engenharia Elétrica. Universidade Federal do Paraná, Curitiba, PR, Brasil.

Rosa, R.L. 2020\. Classificação de Eventos Indesejáveis na Produção de Petróleo Offshore com Aplicação de Técnicas de Inteligência Artificial. Trabalho de Conclusão de Curso de Graduação em Engenharia de Produção. Universidade Federal Fluminense, Niterói, RJ, Brasil.

Santos, V.C.P.D. et al. 2020\. Hidratos em perfurações de poços com elevação de bombeio por cavidades progressivas. Cadernos de Graduação: Ciências exatas e tecnológicas 6(1): 19-34.

Thomas, J.E. (Coord.). 2001\. Fundamentos de Engenharia de Petróleo. 2 ed. Interciência; Petrobras, Rio de Janeiro, Brasil.

Turan, E.M. 2024\. Advances in Optimisation and Machine Learning for Process Systems Engineering. Tese de Doutorado em Chemical Engineering. Norwegian University of Science and Technology (NTNU), Trondheim, Noruega.

Vargas, R.E.V. 2019\. Base de dados e benchmarks para prognóstico de anomalias em sistemas de elevação de petróleo. Tese de Doutorado em Engenharia Elétrica. Universidade Federal do Espírito Santo, Vitória, ES, Brasil.

Witten, I.H.; Frank, E.; Hall, M.A. 2011\. Data Mining: Practical Machine Learning Tools and Techniques. 3ed. Morgan Kaufmann, Burlington, MA, EUA.

**Apêndice ou Anexo** (opcional)

Apêndices são textos e/ou documentos que foram elaborados pelo autor e que são importantes para complementar a argumentação do trabalho. Anexos são textos ou documentos que ilustram, mas que não foram elaborados pelos autores. Apêndices deverão seguir as mesmas normas de formatação do restante do texto, inclusive para figuras e tabelas.   
O TCC deverá conter no máximo 30 páginas, incluindo o(s) Apêndice(s) e/ou Anexo(s).  
**Atenção:** antes de enviar o arquivo para o Sistema de TCCs, remova todas as instruções originais que estão abaixo do conteúdo dos tópicos.  


[image1]: images/image1.png

[image2]: images/image2.png

[image3]: images/image3.png

[image4]: images/image4.png

[image5]: images/image5.png

[image6]: images/image6.png

[image7]: images/image7.png

[image8]: images/image8.png

[image9]: images/image9.png

[image10]: images/image10.png

[image11]: images/image11.png