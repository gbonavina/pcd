# Random Forest em OpenMP

Código, dados e resultados do artigo *Explorando o Paralelismo em Random Forests:
Desempenho, Fidelidade Preditiva e Eficiência Energética com OpenMP*
(`report/template/artigo.pdf`).

O artigo mede o escalonamento forte de uma implementação OpenMP do Random Forest
(CART, Gini, bagging e subespaço aleatório de atributos) em quatro bases, de 1 a
32 threads, com tempo de treino e predição, acurácia de teste e energia do pacote
da CPU lida pelo Intel RAPL. Cada configuração é repetida em ordem embaralhada, e
os resultados trazem média, mediana e desvio padrão. As medições foram feitas num
Intel Core i5-12500H (4 núcleos P e 8 núcleos E, 16 threads lógicas) sob Windows 11.

## Estrutura

```text
RandomForest/
├── openmp/                     Implementação OpenMP usada no artigo
│   ├── Makefile
│   └── src/                    main.c, rf.c, rf.h
├── data/                       Bases do artigo
│   ├── iris.csv
│   ├── breast-cancer.csv       (WDBC)
│   ├── letter-recognition.data
│   └── covtype.csv
├── python/
│   ├── measure_energy.py       Leitura do RAPL (Windows PDH) usada pela varredura
│   ├── tune_params.py          Busca em grade dos hiperparâmetros
│   ├── sweep_small.csv         Resultado da busca: Iris e WDBC (inclui sales_data, fora do artigo)
│   └── sweep_letter.csv        Resultado da busca: Letter
├── run_openmp_experiments.py   Varredura 1, 2, 4, 8, 12, 16 e 32 threads com energia
├── run_openmp_experiments.sh   Atalho (bash)
├── run_openmp_experiments.bat  Atalho (Windows)
├── openmp_runs.csv             Dados brutos: uma linha por execução (bloco, posição, threads)
├── openmp_scaling.csv          Agregado (média, mediana, dp, speedups): Tabelas 2 a 4 e Figuras 1 e 2
├── report/
│   ├── LICENSE                 Licença do template SBC
│   └── template/
│       ├── artigo.tex          Fonte do artigo
│       ├── artigo.bib          Referências
│       ├── artigo.pdf          Artigo compilado
│       ├── sbc-template.sty, sbc.bst, caption2.sty   Estilo SBC
│       └── figuras/
│           ├── speedup.tex/.pdf       Figura 1 (pgfplots)
│           ├── edp.tex/.pdf           Figura 2 (pgfplots)
│           └── arvore_iris.dot/.pdf   Árvore ilustrativa (fora do artigo)
├── Makefile                    Atalhos para compilar, rodar e gerar o PDF
└── nao_utilizados/             Material que não entrou no artigo final
```

A pasta `nao_utilizados/` guarda o que foi desenvolvido no projeto mas não aparece
no artigo: as versões sequencial (`src/`) e CUDA (`cuda/`), os benchmarks
comparativos Seq/OpenMP/CUDA, a base `sales_data.csv`, saídas avulsas de árvores
em DOT e os arquivos de exemplo do template SBC. Veja `nao_utilizados/LEIA-ME.md`.

## Reprodução

Pré-requisitos: GCC com OpenMP, Python 3 e, para a energia, Windows com o contador
`Energy Meter` (RAPL) disponível no PDH. Para o PDF, uma distribuição LaTeX com
`latexmk` e `pgfplots`.

```bash
# 1. Compilar o binário OpenMP
make -C openmp

# 2. Varredura de escalonamento forte (gera openmp_runs.csv e openmp_scaling.csv; cerca de 1h30)
python run_openmp_experiments.py --overwrite
#    Recalcular só o agregado a partir dos dados brutos:
python run_openmp_experiments.py --aggregate-only

# 3. (Opcional) Busca em grade dos hiperparâmetros
python python/tune_params.py --threads 16 --export-csv python/sweep.csv

# 4. Compilar o artigo
cd report/template/figuras && lualatex speedup.tex && lualatex edp.tex
cd .. && latexmk -lualatex artigo.tex
```

Protocolo da varredura: cada base roda em blocos (30 em Iris e WDBC, 10 no Letter,
5 no Covertype); cada bloco executa uma vez cada número de threads, em ordem
embaralhada com `--order-seed` (padrão 20261103). Há uma execução de aquecimento
descartada por base, pausa de 1 s entre execuções e nenhum controle de afinidade
(o libgomp do MinGW não suporta `OMP_PLACES`/`OMP_PROC_BIND`). Sem `--append` ou
`--overwrite`, o script se recusa a sobrescrever um `openmp_runs.csv` existente.
O contador PDH do RAPL acumula picowatt-hora; `python/measure_energy.py` converte
para joules.

O `Makefile` da raiz expõe os mesmos passos: `make`, `make experimentos`,
`make tune` e `make artigo`.

Hiperparâmetros usados (semente 42, holdout de 20%):

| Base     | Árvores | Profundidade | `min_samples` | `mtry` |
| :------- | ------: | -----------: | ------------: | -----: |
| Iris     | 300     | 12           | 5             | 2      |
| WDBC     | 300     | 6            | 5             | 3      |
| Letter   | 300     | 30           | 2             | 4      |
| Covertype| 50      | 30           | 2             | 18     |

### Argumentos do binário

```text
  --data PATH         Arquivo CSV de dados (padrão: data/iris.csv)
  --target COL        Coluna alvo, por nome ou índice (padrão: última coluna)
  --trees N           Número de árvores (padrão: 100)
  --max-depth D       Profundidade máxima (padrão: 8)
  --min-samples M     Mínimo de amostras para dividir um nó (padrão: 2)
  --mtry K            Atributos sorteados por nó (0 = floor(sqrt(d)))
  --test-frac F       Fração de teste do holdout (padrão: 0.20)
  --seed S            Semente base do xorshift32 (padrão: 42)
  --dot FILE          Exporta uma árvore em Graphviz DOT
  --dot-tree N        Índice da árvore exportada (padrão: 0)
```

O número de threads vem de `OMP_NUM_THREADS`.

## Versão MPI

Requer `make`, `mpicc` e `mpirun` de uma instalação MPI. A partir de `RandomForest/`:

```bash
make -C openmp
make mpi
mpirun -np 4 ./mpi/rf --data data/iris.csv --trees 300 --max-depth 12 --min-samples 5 --mtry 2 --test-frac 0.2 --seed 42
```

`--trees` define o total de árvores; `--dot arquivo.dot --dot-tree N` exporta a árvore global N. Os tempos são os maiores entre os processos e a predição inclui a redução dos votos.

## Experimentos comparativos OpenMP e MPI no Ubuntu/WSL

Na branch `mpi`, abra o terminal do Ubuntu/WSL e entre em
`/mnt/c/Users/ohnom/OneDrive/Desktop/pcd/RandomForest`. Use Python 3.12,
GNU Make, GCC com OpenMP e Open MPI 4.1.6 com `mpicc` configurado para o mesmo
GCC. A bateria usa as quatro bases originais com os alvos última coluna
(Iris), `diagnosis`, `0` (Letter) e `Cover_Type`. São 30, 30, 10 e 2 blocos,
respectivamente. Cada bloco intercala todas as combinações selecionadas das
duas implementações em ordem pseudoaleatória, com semente experimental
20261103. O holdout é de 20%, a semente da floresta é 42 e os demais
hiperparâmetros seguem a tabela acima.

Para reduzir o custo computacional, a bateria comparativa usa dois blocos de
Covertype por padrão. A varredura OpenMP do artigo continua com cinco blocos
para essa base. Com sete contagens em todas as bases, são 504 medições por
implementação, 1.008 no total, e oito aquecimentos. Com
`--dataset-units covtype=1,2,4,8,12,16`, são 502 por implementação e 1.004 no
total, com a mesma seleção para OpenMP e MPI. Cada
par base/implementação aquece uma vez na maior contagem selecionada. A pausa
antes de cada medição é de 1 s. A adição de 24 unidades com `--include-24`
eleva o total padrão a 1.152 medições. Uma opção explícita `--dataset-units`
substitui a lista de sua base, inclusive a adição de 24. Os testes e as
campanhas definitivas usam diretórios distintos.

```bash
# 1. Compilação manual (-O2 em ambos os Makefiles)
make -B -C openmp rf
make -B -C mpi rf
mpicc --showme:command
file openmp/rf mpi/rf

# 2. Simulação completa (apenas imprime a contagem e os comandos)
python3 run_comparative_experiments.py --dry-run
python3 run_comparative_experiments.py --dry-run --dataset-units covtype=1,2,4,8,12,16

# 3. Teste mínimo de Iris (4 medições)
python3 run_comparative_experiments.py --datasets iris --units 1 4 --repeats 1 \
  --output-dir resultados_comparativos_iris

# 4. Bateria reduzida com as quatro bases (24 medições)
python3 run_comparative_experiments.py --units 1 2 4 --repeats 1 \
  --output-dir resultados_comparativos_reduzidos

# 5. Pilotos de memória do Covertype MPI, em ordem crescente.
# O laço para na primeira falha, inclusive se a memória for insuficiente.
for p in 8 12 16 24 32; do
  python3 run_comparative_experiments.py --datasets covtype --implementations mpi \
    --units "$p" --repeats 1 --memory required \
    --output-dir "resultados_comparativos_covtype_mpi_${p}" || break
done

# 6. Campanhas definitivas por base, após os pilotos
python3 run_comparative_experiments.py --memory required --datasets iris \
  --output-dir resultados_definitivos_iris
python3 run_comparative_experiments.py --memory required --datasets breast-cancer \
  --output-dir resultados_definitivos_breast_cancer
python3 run_comparative_experiments.py --memory required --datasets letter-recognition \
  --output-dir resultados_definitivos_letter
python3 run_comparative_experiments.py --memory required --datasets covtype \
  --dataset-units covtype=1,2,4,8,12,16 --output-dir resultados_definitivos_covtype

# 7. Exemplo de retomada do Covertype. Repita os argumentos da campanha original.
python3 run_comparative_experiments.py --memory required --datasets covtype \
  --dataset-units covtype=1,2,4,8,12,16 --output-dir resultados_definitivos_covtype --resume

# 8. Consolidar as quatro campanhas concluídas e gerar os agregados
python3 run_comparative_experiments.py --output-dir resultados_comparativos \
  --consolidate resultados_definitivos_iris resultados_definitivos_breast_cancer \
    resultados_definitivos_letter resultados_definitivos_covtype
python3 run_comparative_experiments.py --output-dir resultados_comparativos --aggregate-only
```

Se o piloto comprovar memória suficiente para 32 ranks, execute a campanha
Covertype em outro diretório, com as sete contagens padrão. Use esse diretório
como fonte de Covertype ao consolidar.

```bash
python3 run_comparative_experiments.py --memory required --datasets covtype \
  --output-dir resultados_definitivos_covtype_32
```

Use `--dataset-repeats iris=10 covtype=3` para ajustar blocos ao iniciar uma
campanha nova. Essas escolhas prevalecem sobre `--repeats` nas bases citadas.
Para acrescentar blocos com a mesma configuração de uma campanha concluída,
use `--resume --add-blocks DATASET=N` uma vez. Por exemplo, para acrescentar
um bloco ao Covertype limitado a 16:

```bash
python3 run_comparative_experiments.py --memory required --datasets covtype \
  --dataset-units covtype=1,2,4,8,12,16 --output-dir resultados_definitivos_covtype \
  --resume --add-blocks covtype=1
```

Blocos adicionais conservam a numeração anterior e a ordem reproduzível de
cada bloco. Se a extensão for interrompida, retome com `--resume` sem repetir
`--add-blocks`. A consolidação exige campanhas concluídas de bases distintas
com o mesmo protocolo, ambiente e binários. Ela aceita contagens e repetições
específicas de cada base, gera um índice de execução único e referencia os
logs nas pastas de origem. Para consolidar novamente após uma extensão,
escolha um novo diretório de saída.

Use `--help` para listar as opções. Para usar os binários da compilação manual
em uma campanha nova, acrescente `--no-build`. Normalmente o script compila
em uma pasta temporária com os Makefiles do projeto e guarda cópias dos
executáveis ELF em `bin/`. Erros de compilação encerram a preparação e ficam
em `logs/`. Se a compilação falhar antes de gravar `environment.json`, comece
em um novo diretório para conservar esses logs.

Com Open MPI 4.1.6, o padrão observado prende dois ranks a núcleos e permite
que quatro ranks usem toda a máscara de CPU. A bateria fixa a política em
`OMP_PROC_BIND=false` e `mpirun --use-hwthread-cpus --bind-to none`.
`OMP_NUM_THREADS` controla o tamanho da equipe e `OMP_DYNAMIC=false`
desativa o redimensionamento automático. Os dois programas herdam a máscara
de CPUs do terminal. O script acrescenta `--oversubscribe` acima do número de
CPUs lógicas disponíveis. No ambiente de 24 CPUs, 32 é oversubscription.
Consulte `environment.json` para os comandos exatos e as versões das
ferramentas.

O relógio monotônico externo mede desde o lançamento do executável ou de
`mpirun` até a saída, incluindo leitura, inicialização e finalização.
`distribution_wall_s` é exclusivo do MPI e inclui leitura e divisão dos dados
no rank 0, além da distribuição. As agregações usam o tempo externo para o
speedup total. Os speedups de treino, predição e total usam as medianas da
própria implementação em uma unidade como baseline. A eficiência divide o
speedup pela quantidade de unidades. `comparison.csv` usa a razão mediana
OpenMP/MPI para a mesma base e contagem. Valores acima de 1 indicam MPI mais
rápido naquele tempo. Com uma observação, desvio padrão amostral e coeficiente
de variação ficam em branco. Os agregados sinalizam acurácias divergentes
entre execuções das implementações selecionadas.

O modo de memória `auto` usa `memory.peak` de um escopo systemd/cgroup v2
quando disponível. O escopo inclui o lançador, todos os ranks locais e o
processo Python auxiliar. O pico em bytes inclui a memória contabilizada no
cgroup, como cache de arquivos e memória compartilhada. `--memory required`
interrompe a preparação se a coleta estiver indisponível. Com `auto` sem
suporte, ou com `--memory off`, essa coluna fica vazia. Energia fica fora da
bateria.

Antes de cada Covertype MPI, inclusive do aquecimento, o script compara a
memória disponível no WSL e nos cgroups ancestrais com um orçamento conservador
para dados replicados, árvores, estruturas auxiliares e MPI. O swap fica fora
da capacidade considerada. O dry-run mostra o orçamento por contagem. Com
aproximadamente 12 GiB disponíveis, a configuração de 32 ranks pode ser
bloqueada. Valide 16 e 32 progressivamente e confira a folga de memória antes
da bateria definitiva. Se o orçamento impedir a execução, a campanha para e
registra `memory_guard`. Qualquer seleção experimental menor deve usar um
novo diretório de saída.

As execuções são sequenciais. Os CSVs brutos e `warmups.csv` são atualizados
atomicamente após cada tentativa. O timeout padrão é de 1.800 s por comando e
pode ser definido com `--timeout`. Falhas, timeouts e interrupções durante
uma execução ficam nos logs e fora das estatísticas. `--resume` mantém as
linhas bem-sucedidas, retoma a primeira execução pendente e volta a tentar a
configuração que falhou, com um novo log. A retomada exige os mesmos
argumentos experimentais, revisão Git, fontes, conjuntos de dados, ambiente e
binários preservados. `--aggregate-only` usa a configuração registrada no
manifesto e atualiza `openmp_scaling.csv`, `mpi_scaling.csv` e
`comparison.csv` conforme as implementações da campanha.

## Campanha complementar de energia OpenMP × MPI

Execute `run_energy_experiments.py` com Python 3.11 ou superior **nativo do
Windows**. O runner usa o `wsl.exe` para executar no Ubuntu 24.04 (WSL 2) os
binários ELF preservados em `resultados_definitivos_letter/bin` e
`resultados_definitivos_covtype/bin`. Ele confere os SHA-256 dos binários e dos
datasets contra os manifestos originais e reaproveita seus argumentos e
variáveis de paralelismo. O WSL precisa de Open MPI, de escopos do systemd de
usuário e de CPUs lógicas suficientes para a seleção. Um processo mantém a
distribuição ativa desde a preparação até o final da sessão.

O plano padrão tem 168 medições válidas e quatro aquecimentos em uma sessão
sem interrupções. São 10 blocos para Letter Recognition e dois para Covertype,
cada um com as duas implementações em 1, 2, 4, 8, 12, 16 e 24 unidades. A ordem
dos pares em cada bloco é embaralhada com a semente histórica `20261103` e a
semente do algoritmo é `42`. Há um aquecimento por implementação na maior
contagem selecionada para cada base e uma pausa de 1 s antes de cada tentativa
medida. `--repeats N` substitui o número de blocos de cada base selecionada.

De um PowerShell aberto em `RandomForest`, valide o sensor e confira os planos.
Se o Python estiver disponível pelo alias da Microsoft Store, use
`python3.11` no lugar de `python`.

```powershell
python .\run_energy_experiments.py --sensor-check
python .\run_energy_experiments.py --dry-run
python .\run_energy_experiments.py --dry-run --campaign piloto --datasets letter-recognition --units 4 --repeats 1
python -m unittest discover -s tests -p test_energy_experiments.py
```

Execute o piloto de Letter Recognition para obter duas medições válidas e
dois aquecimentos, cobrindo as duas implementações com quatro unidades.

```powershell
python .\run_energy_experiments.py --campaign piloto --datasets letter-recognition --units 4 --repeats 1
python .\run_energy_experiments.py --campaign piloto --datasets letter-recognition --units 4 --repeats 1 --resume
```

Depois de avaliar o piloto, inicie ou retome a campanha definitiva.

```powershell
python .\run_energy_experiments.py --campaign definitiva
python .\run_energy_experiments.py --campaign definitiva --resume
```

O PDH monitora `RAPL_Package0_PKG` com a GPU desativada. A energia corresponde
ao **pacote físico da CPU** e inclui o trabalho do Windows, do WSL e de
processos em segundo plano. Antes dos aquecimentos de cada base, inclusive na
retomada de uma base pendente, o runner mede o repouso por cinco intervalos de
aproximadamente 1 s. A conversão de pWh para joules é aceita quando a potência
média derivada da energia fica a até 25% da média ponderada do contador de
potência em mW do mesmo pacote. Essa tolerância valida a escala do contador.
O runner verifica códigos de retorno e `CStatus` nas leituras PDH e amostra
também durante as execuções para detectar regressões do acumulador. Leituras
inválidas, regressões e janelas sem incremento positivo interrompem a sessão.

`windows_wall_s` é a duração monotônica entre as duas coletas PDH que delimitam
o comando `wsl.exe`, incluindo o lançamento do escopo e a finalização. A
potência média é `cpu_j / windows_wall_s`, o EDP em J·s é
`cpu_j * windows_wall_s` e a energia dinâmica estimada é
`max(0, cpu_j - idle_power_w * windows_wall_s)`. A subtração do repouso produz
uma estimativa para o pacote. Os tempos de treino, predição e distribuição MPI
vêm da saída dos binários da própria tentativa. As acurácias de treino e teste
são verificadas à precisão impressa pelos binários, 1,0000 e 0,9617 para Letter
Recognition, 0,9977 e 0,9599 para Covertype.

Em `resultados_energeticos/<campanha>`, `configuration.json` registra o plano
e a origem dos artefatos. `sessions/` registra o ambiente Windows e WSL e a
validação do repouso por sessão e base. Cada tentativa tem metadados e saídas
individuais em `logs/`. `attempts.csv` e `warmups.csv` preservam o histórico,
`runs.csv` contém as medições válidas e `summary.csv` agrega por base,
implementação e número de unidades. O resumo inclui tamanho da amostra, média,
mediana, desvio-padrão amostral, coeficiente de variação, mínimo e máximo. Com
uma única observação, o desvio-padrão e o coeficiente de variação ficam em
branco. Aquecimentos e falhas ficam fora do resumo.

Uma falha de sensor, de memória disponível, de acurácia, de inicialização MPI
ou um timeout interrompe a sessão e preserva a tentativa. Corrija a causa
registrada no log e retome com a mesma seleção. O runner reconstrói os CSVs a
partir dos logs, repete os aquecimentos das bases pendentes e executa apenas
as medições ainda sem uma tentativa válida. A trava do diretório de resultados
impede campanhas energéticas simultâneas no mesmo workspace.
