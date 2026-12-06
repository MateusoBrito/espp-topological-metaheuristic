#!/usr/bin/env bash
set -e

# ==============================================================================
# CONFIGURAÇÃO E EXECUÇÃO DO GRASP / BIASED GRASP (ALOCAÇÃO DE SERVIDORES)
# ==============================================================================
# Pré-requisito: já ter gerado o arquivo data/processed/instance_<uf>.npz
#                rodando ./scripts/run_graphs_main.sh <UF>
#
# Formas de uso:
#   1) Execução padrão (usa as variáveis configuradas abaixo):
#        ./scripts/run_grasp.sh
#
#   2) Passando o modo e a UF na linha de comando:
#        ./scripts/run_grasp.sh single SE       # 1 execução para Sergipe
#        ./scripts/run_grasp.sh single MG       # 1 execução para Minas Gerais
#        ./scripts/run_grasp.sh benchmark MG    # Compara Uniforme vs. Biased (4 centralidades) vs. Top-50
#        ./scripts/run_grasp.sh mock            # Teste rápido em instância sintética (N=30)
# ==============================================================================

MODO="${1:-single}"   # "single", "benchmark" ou "mock"
UF_PADRAO="SE"        # UF padrão quando não informada no 2º argumento ("SE", "MG", "BR", ...)
UF="${2:-$UF_PADRAO}"
UF=$(echo "$UF" | tr '[:lower:]' '[:upper:]')

# ------------------------------------------------------------------------------
# PARÂMETROS DO GRASP (altere aqui para testar diferentes configurações)
# ------------------------------------------------------------------------------
LOAD_FACTOR=1.0       # Fator de carga (gamma > 0): <1 abaixo | 1.0 exato | >1 com folga
TAU=0.20              # Fração de capacidade por servidor (0 < tau <= 1) -> p = ceil(LOAD_FACTOR / TAU)
P=""                  # Opcional: deixe vazio para calcular p automaticamente pela fórmula acima
GRASP_MAX=10          # Número de iterações multi-start do GRASP
ALPHAS=(0.05 0.1 0.2 0.3 0.5)  # Lista de alphas do GRASP Reativo (use 1 valor, ex: (0.2), para alpha fixo)
LOCAL_SEARCH="first"  # Estratégia de busca local 1-swap: "first" (mais rápida) ou "best"

# ------------------------------------------------------------------------------
# VIÉS TOPOLÓGICO NA LRC (Biased GRASP — mantém TODOS os N nós disponíveis)
# ------------------------------------------------------------------------------
# Opções de BIAS_METRIC:
#   "none"        -> GRASP clássico (sorteio uniforme dentro da LRC)
#   "betweenness" -> Prioriza torres-ponte (intermediação)
#   "degree"      -> Prioriza hubs locais (grau)
#   "closeness"   -> Prioriza torres de menor distância global (proximidade)
#   "eigenvector" -> Prioriza o núcleo principal / backbone (autovetor)
BIAS_METRIC="none"
BIAS_EXPONENT=1.0     # Intensidade do viés (gamma): 0 = uniforme | 1.0 = linear | 2.0 = viés forte

# ------------------------------------------------------------------------------
# PODA RÍGIDA OPCIONAL (descartar nós antes do GRASP — deixe "none" para usar todos)
# ------------------------------------------------------------------------------
FILTER="none"         # "none", "betweenness", "degree", "closeness" ou "eigenvector"
TOP_K=50              # Quantos nós manter quando FILTER != "none"

SEED=42               # Semente aleatória para reprodutibilidade

mkdir -p logs
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
P_TAG="${P:-lf${LOAD_FACTOR}_tau${TAU}}"
LOG="logs/grasp_${UF}_${MODO}_${BIAS_METRIC}_${P_TAG}_${TIMESTAMP}.log"

PYTHON_BIN="python3"
if [ -x ".venv/bin/python3" ]; then
    PYTHON_BIN=".venv/bin/python3"
fi

P_ARGS=(--load_factor "$LOAD_FACTOR" --tau "$TAU")
if [ -n "$P" ]; then
    P_ARGS+=(--p "$P")
fi

echo "=================================================================="
echo " Executando GRASP | UF=${UF} | modo=${MODO} | carga=${LOAD_FACTOR} | tau=${TAU} | alphas=(${ALPHAS[*]})"
echo " Viés=${BIAS_METRIC} (gamma=${BIAS_EXPONENT}) | busca=${LOCAL_SEARCH}"
echo " Log salvo em: ${LOG}"
echo "=================================================================="

case "$MODO" in
    single)
        "$PYTHON_BIN" -u -m src.metaheuristic.run_experiments \
            --uf "$UF" \
            "${P_ARGS[@]}" \
            --grasp_max "$GRASP_MAX" \
            --alphas "${ALPHAS[@]}" \
            --local_search "$LOCAL_SEARCH" \
            --bias_metric "$BIAS_METRIC" \
            --bias_exponent "$BIAS_EXPONENT" \
            --filter "$FILTER" \
            --top_k "$TOP_K" \
            --seed "$SEED" | tee -a "$LOG"
        ;;
    benchmark)
        "$PYTHON_BIN" -u -m src.metaheuristic.run_experiments \
            --uf "$UF" \
            --benchmark \
            --grasp_max "$GRASP_MAX" \
            --alphas "${ALPHAS[@]}" \
            --bias_exponent "$BIAS_EXPONENT" \
            --seed "$SEED" | tee -a "$LOG"
        ;;
    mock)
        "$PYTHON_BIN" -u -m src.metaheuristic.run_experiments \
            --mock \
            "${P_ARGS[@]}" \
            --grasp_max "$GRASP_MAX" \
            --alphas "${ALPHAS[@]}" \
            --local_search "$LOCAL_SEARCH" \
            --seed "$SEED" | tee -a "$LOG"
        ;;
    *)
        echo "Modo inválido: '$MODO'. Use: single, benchmark ou mock."
        exit 1
        ;;
esac
