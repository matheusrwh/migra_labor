# Diagnósticos e robustez — Bloco A (2SLS de Card)

*Gerado com a skill econometric-diagnostics (módulo IV/shift-share) em 24/11/2026. Dados:
`data/processed/bloco_a.parquet`, `data/interim/exposicao_od.parquet` e `fluxos_od.parquet`.
Configs: `config_iv.json` (modelo do artigo) e `config_shift_share.json` (shift-share por grupo).
Nenhum arquivo do projeto foi alterado; tudo está nesta pasta.*

## 1. Veredito

| Desfecho | Coef. | Base (EP cluster) | Veredito (modelo do artigo) | AKM0 95% (shift-share, sem LOO) |
|---|---|---|---|---|
| Formalidade | b_L | 0,406 (0,325) | ROBUSTO, mas não significativo | [−0,198; 1,258] |
| | b_H | −0,325 (0,158)** | QUASE ROBUSTO (perde significância com y winsorizado) | [−0,430; 0,242] |
| Ln rendimento (aj.) | b_L | 1,707 (0,675)** | ROBUSTO | [−0,248; 2,403] |
| | b_H | −0,288 (0,273) | não significativo (o jackknife troca o sinal) | [−0,685; 0,592] |
| Ocupação | b_L | 0,977 (0,385)** | ROBUSTO | [−0,247; 1,403] |
| | b_H | −0,439 (0,177)** | ROBUSTO | [−0,497; 0,105] |
| Trabalho familiar (TF) | b_L | −1,528 (0,549)*** | ROBUSTO | **[−2,214; −0,108]** |
| | b_H | 0,742 (0,212)*** | ROBUSTO | **[0,115; 0,954]** |

Com os erros-padrão do artigo (cluster por mesorregião), os resultados resistem às escolhas
de estimador, a outliers no desfecho e à exclusão de mesorregiões. **Mas o diagnóstico que
importa no shift-share é a inferência no nível do choque, e por ela só os efeitos sobre o TF
sobrevivem**: os conjuntos AKM0 dos demais desfechos contêm zero. Há duas ressalvas técnicas,
que pesam nos dois sentidos: os conjuntos AKM0 vêm do instrumento sem leave-one-out, e o AKM
fica impreciso no grupo L, que tem 391 choques para 558 destinos (seção 4).

Duas mudanças recomendadas:
1. Reportar a inferência AKM/AKM0 ao lado dos EP agrupados e corrigir o cálculo AKM do
   projeto (seção 4.2): hoje ele superestima o EP.
2. Discutir que a identificação de b_L vem de poucos destinos com influxos extremos
   (seção 5) e que os pesos de Rotemberg negativos são grandes (seção 6).

## 2. Replicação

- **Modelo do artigo** (2SLS com m_L e m_H instrumentados por Z_L e Z_H, EF de UF, 12
  controles, peso P2010, cluster por mesorregião, N = 558, G = 137). Coeficientes e EP
  idênticos aos de `reports/bloco_a/a1_a4_resultados.csv` (conferência numérica contra o
  linearmodels: diferença de 1e-13). Os F de Sanderson-Windmeijer (26,3 e 38,3) e os p do DWH
  (0,494; 0,551; 0,023; <0,001) coincidem com `a2_primeiro_estagio.csv` e `a1_a4`.
- **Shift-share por grupo**: m_k instrumentado por Z0_k = Σₒ wₒd gₒ (sem leave-one-out),
  com Z do outro grupo (LOO) como controle, a mesma especificação do script
  `12_bloco_a_diagnosticos.py`. A skill reconstrói Z0_k a partir de `exposicao_od.csv` e
  `choques_{L,H}.csv` (`preparar_shift_share.py`). Os β coincidem com `beta_2sls_k` de
  `diag_rotemberg.csv` (por exemplo, ocupação L 0,4541) e **os pesos de Rotemberg batem com
  os do projeto origem a origem (diferença máxima de 1e-12)**.
- Fatoração usada: exposição wₒd = sₒd Pₒ / P_d e choque gₒ = Oₒ / Pₒ (a taxa de saída).
  Assim, a soma das participações é W_k, que já é controle; a skill confirmou que está
  controlada. O instrumento, o AKM e os pesos de Rotemberg não dependem da fatoração.

## 3. Testes de diagnóstico (modelo do artigo)

- **Primeiro estágio**: F de Sanderson-Windmeijer de 26,3 (m_L) e 38,3 (m_H), acima de 10.
  A skill não calcula o F efetivo com duas endógenas.
- **Forma reduzida (= teste AR conjunto de b = 0)**: rejeita para ocupação (p = 0,004), TF
  (<0,001) e ln rendimento (0,028); não rejeita para formalidade (0,116).
- **Endogeneidade (função de controle)**: rejeita para ocupação e TF; não rejeita para
  formalidade e rendimento. Isso não prova exogeneidade, porque o teste tem pouco poder.
- Exatamente identificado: não há teste de sobreidentificação.

Nos modelos por grupo (instrumento sem LOO): F efetivo de 40,0 (L) e 81,3 (H). **Com
variância AKM, porém, o F do primeiro estágio do grupo L cai para 17,6**, abaixo do valor
crítico de 23,1 (`WEAK_INSTRUMENTS`). Para L, a inferência tem de se apoiar em conjuntos
robustos (AR/AKM0), não no t de Wald.

## 4. Inferência: estimador e erros-padrão

### 4.1 O que a skill encontrou

| Modelo | β (sem LOO) | EP cluster | EP AKM | EP AKM (clusters de choques) | AR 95% (região) | AKM0 95% |
|---|---|---|---|---|---|---|
| Formalidade, L | 0,360 | 0,198 | 0,318 | 0,270 | [0,016; 0,853] | [−0,198; 1,258] |
| Formalidade, H | −0,227 | 0,098 | 0,099 | 0,088 | [−0,441; −0,042] | [−0,430; 0,242] |
| Ln rend., L | 1,112 | 0,409 | 0,603 | 0,506 | [0,394; 2,120] | [−0,248; 2,403] |
| Ln rend., H | −0,115 | 0,219 | 0,186 | 0,182 | [−0,559; 0,327] | [−0,685; 0,592] |
| Ocupação, L | 0,454 | 0,227 | 0,326 | 0,312 | [0,057; 1,017] | [−0,247; 1,403] |
| Ocupação, H | −0,184 | 0,086 | 0,090 | 0,086 | [−0,365; −0,016] | [−0,497; 0,105] |
| TF, L | −0,884 | 0,298 | 0,454 | 0,388 | [−1,670; −0,395] | [−2,214; −0,108] |
| TF, H | 0,342 | 0,119 | 0,101 | 0,106 | [0,137; 0,625] | [0,115; 0,954] |

Clusters de choques: mesorregião da origem. O AR por região ignora a correlação entre
destinos expostos às mesmas origens. No Monte Carlo de validação da skill, ele rejeitava
uma hipótese nula verdadeira 38% das vezes, contra 5% nominais. Por isso o AKM0 é a
referência aqui.

- Grupo L: o EP AKM é 1,4 a 1,6 vez o EP agrupado (`AKM_SE_LARGER_THAN_BASELINE`), e só TF
  mantém o AKM0 longe de zero.
- Grupo H: os EP AKM são próximos dos agrupados, mas os conjuntos AKM0, que impõem a nula e
  são robustos a instrumento fraco, só excluem zero para TF.

### 4.2 Comparação com o AKM do projeto (`ferramentas.erros_akm`)

A função do projeto usa o **choque bruto** Oₒ no lugar de X̂ₒ, o choque líquido dos
controles que entra na fórmula de AKM. Os choques têm média alta em relação à dispersão
(gₒ: média de 0,153 e desvio de 0,037 no grupo L), e essa média não identifica nada, já que
W_k é controle. Usar o choque bruto infla o EP. No modelo de ocupação L:

| Versão | EP |
|---|---|
| choque bruto (como em `erros_akm`) | 0,540 |
| AKM (X̂, skill) | 0,326 |
| choque menos a média ponderada pela exposição | 0,149 |
| choque líquido da média da UF de origem | 0,113 |

Ou seja, os `ep_AKM` de `diag_akm_ar.csv` provavelmente **superestimam** a incerteza. A
correção é substituir O por X̂, isto é, os coeficientes da regressão ponderada de Z
residualizado nas colunas de exposição, ou usar AKM0.

### 4.3 Limite do próprio AKM aqui

O grupo L tem K/N = 391/558 = 0,70 choques por destino (`AKM_MANY_SHOCKS_PER_OBS`). X̂ sai
de uma regressão com 391 colunas e 558 linhas: o ajuste é bom (R² = 0,89), mas a correlação
entre X̂ e gₒ é de só 0,15 e a matriz de exposição é mal condicionada. Por isso o EP AKM de L
fica entre a versão com choque demeaned (0,15) e a com choque bruto (0,54), e é impreciso.
No grupo H (K/N = 0,30) o problema é menor.

**Decisão recomendada**:
- Estimador: 2SLS de Card (o LIML/Fuller dá o mesmo).
- Inferência: EP agrupado por mesorregião **e** AKM/AKM0 com clusters de choques por
  mesorregião de origem, apresentados lado a lado.
- No texto, dizer que a conclusão sobre TF não depende da escolha, mas a sobre ocupação,
  formalidade e rendimento depende.

## 5. Robustez (modelo do artigo)

- **Inferência** (iid, robusto, cluster): não muda as conclusões.
- **Estimador**: Fuller(1) ≈ 2SLS. O MQO é bem menor em módulo (ocupação L: 0,35 contra
  0,98), coerente com a correção esperada do IV.
- **y winsorizado 1/99**: só a formalidade H perde significância (−0,27, p ≈ 0,08).
- **Trimming dos resíduos > 3 dp**: sem mudança relevante.
- **Jackknife por mesorregião**: nenhuma troca de sinal nos coeficientes significativos.
  Ocupação L fica entre 0,65 e 1,21; TF L entre −1,95 e −1,01.
- **Identificação nas caudas** (`IDENTIFICATION_FROM_TAILS`, em todos os desfechos):
  winsorizar ao mesmo tempo y, os influxos e os instrumentos derruba o F de
  Sanderson-Windmeijer de m_L de 26 para 4,6.
  - Doze destinos (1,2% da população), em sua maioria de fronteira agrícola, concentram os
    valores extremos de m_L e Z_L: 15019 (PA), 16001 (AP), 50005 (MS) e 51004, 51006 e 51007
    (MT). Os de m_H e Z_H ficam em SC, RS, RJ, SP e PE.
  - Sem esses 12 destinos, ocupação L passa a 1,37 (0,94) e H a −0,58 (0,38): o sinal e a
    magnitude se mantêm, mas a precisão cai muito.
  - Isso não é fragilidade no sentido usual. Mostra que **b_L é identificado sobretudo
    pelos destinos de fronteira** e deve ser dito no texto.

## 6. Heterogeneidade e pesos de Rotemberg

- **Soma dos pesos negativos**: −3,16 (L) e −1,70 (H) (`NEGATIVE_ROTEMBERG_WEIGHTS`). O
  2SLS não é uma média convexa dos efeitos por origem. Com efeitos heterogêneos, ele não
  pode ser lido como um efeito médio ponderado.
- **Origens com maior |α|**:
  - L: 16003 (α = −0,39), 51003 (0,23), 21008 (0,22);
  - H: **33018, Rio de Janeiro (α = −0,87)**, 53001, Brasília (0,53), 35061, São Paulo (0,39).

  As estimativas por origem (β_o) variam de sinal entre as principais origens de H (por
  exemplo, ocupação: −0,19, −0,09 e −0,83).
- **Número efetivo de choques**: 247 (L) e 31 (H). O grupo H depende de poucas origens
  (`CONCENTRATED_ROTEMBERG_WEIGHTS`: as 5 maiores somam 52% de |α|).
- **A regra de decisão do projeto** (`12_bloco_a_diagnosticos.py`, seção 5) exclui as
  origens com `alpha > 0.3`. Ela **ignora pesos negativos grandes**: a origem 33018, com
  α = −0,87, o maior peso em módulo de todo o Bloco A, fica no instrumento. Sugiro trocar
  por `abs(alpha) > 0.3`.

## 7. Recomendações para o artigo

1. Tabela principal: manter o EP agrupado e acrescentar, para cada coeficiente, o EP AKM e
   o conjunto AKM0 (`shift_share/table_iv_diagnostics.tex` traz os números por grupo).
2. Corrigir `ferramentas.erros_akm`, usando X̂ (ou AKM0) no lugar do choque bruto, e
   regenerar `diag_akm_ar.csv`.
3. Ajustar a regra das origens dominantes para |α| > 0,3 e reportar o 2SLS sem 33018 (RJ),
   16003 (AP) e 53001 (DF).
4. Dizer no texto que a identificação de b_L vem sobretudo de destinos de fronteira, e
   reportar no apêndice o 2SLS sem os 12 destinos extremos.
5. Discutir os pesos de Rotemberg negativos e o que eles implicam para a leitura de b_L e
   b_H como efeitos médios.
6. Apêndice: `iv/table_iv_diagnostics.tex` e `iv/table_iv_robustness.tex` (modelo do
   artigo); `shift_share/table_iv_*.tex` (modelos por grupo).

## 8. Parágrafo de metodologia (para colar)

> Os instrumentos são relevantes: os F condicionais de Sanderson e Windmeijer (2016) são
> 26,3 para o influxo de origens de baixa complexidade e 38,3 para o de alta complexidade.
> Os resultados são robustos à estimação por LIML, à winsorização do desfecho, à exclusão
> de resíduos extremos e à exclusão de cada mesorregião. Como o instrumento é do tipo
> shift-share, a inferência agrupada por região ignora a correlação entre destinos expostos
> às mesmas origens. Por isso reportamos também os erros-padrão de Adão, Kolesár e Morales
> (2019) e o conjunto de confiança AKM0, que impõe a hipótese nula e é robusto a
> instrumentos fracos, calculados para o instrumento sem leave-one-out. Por esse critério,
> os efeitos sobre o trabalho familiar se mantêm significativos para os dois grupos de
> origem, enquanto os efeitos sobre ocupação, formalidade e rendimento deixam de excluir
> zero. Os pesos de Rotemberg (Goldsmith-Pinkham, Sorkin e Swift, 2020) indicam que a
> identificação no grupo de alta complexidade se concentra em poucas origens (31 choques
> efetivos) e que há pesos negativos expressivos, de modo que as estimativas não devem ser
> lidas como médias convexas de efeitos por origem.

## 9. Limitações destes testes

- **Diferença entre o modelo do artigo e o shift-share**: a skill só aplica o módulo
  shift-share com uma endógena e um instrumento, sem leave-one-out. Por isso os modelos por
  grupo controlam pelo instrumento do outro grupo, em vez de instrumentar as duas
  endógenas, e usam Z0 (sem LOO). Os β diferem dos do artigo (ocupação L: 0,45 contra 0,98),
  e o AKM/AKM0 vale para essa versão. O AKM conjunto do modelo com duas endógenas continua
  dependendo do código do projeto, depois de corrigido.
- **Precisão do AKM**: K/N alto no grupo L (seção 4.3).
- **AR com duas endógenas**: não implementado na skill. O projeto já calcula por projeção
  (`diag_akm_ar.csv`), mas com a variância agrupada por região, sujeita ao mesmo problema
  do AR por região.
- **Não calculado**:
  - regressão no nível do choque e balanceamento dos choques (Borusyak, Hull e Jaravel);
  - recentralização: o projeto já constrói versões `_rc`, que não foram testadas aqui;
  - sensibilidade à exclusão (Conley, Hansen e Rossi).
- A restrição de exclusão é argumentada, não testada. O balanceamento de
  `diag_balanceamento.csv` é a evidência mais próxima disso.

## Arquivos

- `preparar_shift_share.py`: monta `exposicao_od.csv`, `choques_L.csv` e `choques_H.csv`.
- `config_iv.json` e `iv/`: modelo do artigo (`iv_diagnostics.json` e tabelas `.tex`);
  saída de tela em `iv_log.txt`.
- `config_shift_share.json` e `shift_share/`: modelos por grupo; saída de tela em `ss_log.txt`.
- Tabelas: precisam de `booktabs` e `graphicx`. Por exemplo,
  `\input{reports/diagnostics/bloco_a/iv/table_iv_robustness.tex}`.
