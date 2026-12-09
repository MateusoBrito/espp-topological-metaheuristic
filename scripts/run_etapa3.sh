#!/usr/bin/env bash
set -e

# ==============================================================================
# BATERIA DA ETAPA 3 — GRASP REATIVO (5 VARIANTES DE VIÉS x 10 EXECUÇÕES)
# ==============================================================================
# Uso:
#   ./scripts/run_etapa3.sh SE
#   ./scripts/run_etapa3.sh MG
#
# Cada execução salva seu próprio JSON em:
#   reports/<uf>/grasp_results/grasp_<uf>_p<p>_<bias>_<ls>_seed<seed>_<ts>.json
# ==============================================================================

UF="${1:-MG}"
UF=$(echo "$UF" | tr '[:lower:]' '[:upper:]')
UF_LOWER=$(echo "$UF" | tr '[:upper:]' '[:lower:]')

# Parâmetros fixos para todas as 50 execuções
LOAD_FACTOR=1.0
TAU=0.20
GRASP_MAX=25
ALPHAS=(0.05 0.1 0.2 0.3 0.5)
LOCAL_SEARCH="first"
BIAS_EXPONENT=1.0

# As 5 configurações comparadas (sem viés + 4 centralidades)
BIAS_METRICS=("none" "betweenness" "degree" "closeness" "eigenvector")

# 10 execuções com seeds distintas (mesmas 10 seeds para os 5 métodos)
SEEDS=(1 2 3 4 5 6 7 8 9 10)

PYTHON_BIN="python3"
if [ -x ".venv/bin/python3" ]; then
    PYTHON_BIN=".venv/bin/python3"
fi

mkdir -p logs
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG="logs/etapa3_${UF}_lf${LOAD_FACTOR}_tau${TAU}_${TIMESTAMP}.log"

# Define automaticamente a próxima pasta disponível: reports/<uf>/grasp_results_1, _2, _3...
RUN_NUM=1
while [ -d "reports/${UF_LOWER}/grasp_results_${RUN_NUM}" ]; do
    RUN_NUM=$((RUN_NUM + 1))
done
OUTPUT_DIR="reports/${UF_LOWER}/grasp_results_${RUN_NUM}"
mkdir -p "$OUTPUT_DIR"

TOTAL=$(( ${#BIAS_METRICS[@]} * ${#SEEDS[@]} ))
COUNT=0

echo "==================================================================" | tee -a "$LOG"
echo " Etapa 3 | UF=${UF} | carga=${LOAD_FACTOR} | tau=${TAU} | GRASPMax=${GRASP_MAX}" | tee -a "$LOG"
echo " Alphas=(${ALPHAS[*]}) | busca=${LOCAL_SEARCH} | gamma=${BIAS_EXPONENT}" | tee -a "$LOG"
echo " Total de execuções: ${TOTAL} (${#BIAS_METRICS[@]} métodos x ${#SEEDS[@]} seeds)" | tee -a "$LOG"
echo " Pasta de saída: ${OUTPUT_DIR}" | tee -a "$LOG"
echo " Log consolidado: ${LOG}" | tee -a "$LOG"
echo "==================================================================" | tee -a "$LOG"

for SEED in "${SEEDS[@]}"; do
    for BIAS in "${BIAS_METRICS[@]}"; do
        COUNT=$((COUNT + 1))
        echo "" | tee -a "$LOG"
        echo ">>> [${COUNT}/${TOTAL}] UF=${UF} | seed=${SEED} | bias=${BIAS}" | tee -a "$LOG"

        "$PYTHON_BIN" -u -m src.metaheuristic.run_experiments \
            --uf "$UF" \
            --load_factor "$LOAD_FACTOR" \
            --tau "$TAU" \
            --grasp_max "$GRASP_MAX" \
            --alphas "${ALPHAS[@]}" \
            --local_search "$LOCAL_SEARCH" \
            --bias_metric "$BIAS" \
            --bias_exponent "$BIAS_EXPONENT" \
            --filter "none" \
            --seed "$SEED" \
            --output_dir "$OUTPUT_DIR" | tee -a "$LOG"
    done
done

echo "" | tee -a "$LOG"
echo "==================================================================" | tee -a "$LOG"
echo " Concluído! ${TOTAL} JSONs salvos em ${OUTPUT_DIR}/" | tee -a "$LOG"
echo "==================================================================" | tee -a "$LOG"
