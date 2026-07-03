"""
Backend Flask: expõe o algoritmo SOM como uma API REST
e também serve o frontend web.

Endpoints:
  GET  /                  -> serve a página principal
  GET  /api/status        -> testa se o backend está online
  GET  /api/frutas        -> lista as frutas disponíveis no dataset
  POST /api/treinar       -> treina o SOM e retorna os resultados
  GET  /imagens/<...>     -> serve as imagens das frutas
"""

import os
import sys
import traceback
from pathlib import Path
from collections import Counter

import numpy as np
from flask import Flask, jsonify, request, send_from_directory


# =============================================================
# Caminhos principais do projeto
# =============================================================

BACKEND_DIR = Path(__file__).resolve().parent
BASE_DIR = BACKEND_DIR.parent

DATASET_DIR = BASE_DIR / "dataset"
FRONTEND_DIR = BASE_DIR / "frontend"

# Permite importar som.py e features.py dentro da pasta backend
sys.path.insert(0, str(BACKEND_DIR))

from som import SOM
from features import extrair_caracteristicas_dataset


# =============================================================
# Configuração do Flask
# =============================================================

app = Flask(
    __name__,
    static_folder=str(FRONTEND_DIR),
    static_url_path=""
)


def log(mensagem):
    """Mostra mensagens nos logs do Render."""
    print(f"[frutas-som] {mensagem}", flush=True)


# =============================================================
# Rotas do frontend
# =============================================================

@app.route("/")
def index():
    """Serve a página principal do frontend."""
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/static/<path:caminho>")
def arquivos_estaticos(caminho):
    """
    Rota extra para compatibilidade.
    Funciona caso o HTML esteja chamando /static/style.css ou /static/app.js.
    """
    return send_from_directory(FRONTEND_DIR, caminho)


@app.route("/imagens/<fruta>/<nome_arquivo>")
def servir_imagem(fruta, nome_arquivo):
    """Serve imagens da pasta dataset para o frontend."""
    caminho_relativo = os.path.join(fruta, nome_arquivo)
    return send_from_directory(DATASET_DIR, caminho_relativo)


# =============================================================
# Rotas da API
# =============================================================

@app.route("/api/status")
def status():
    """Rota simples para testar se o backend está funcionando."""
    return jsonify({
        "status": "online",
        "backend_dir": str(BACKEND_DIR),
        "dataset_existe": DATASET_DIR.is_dir(),
        "frontend_existe": FRONTEND_DIR.is_dir()
    })


@app.route("/api/frutas")
def listar_frutas():
    """Retorna as pastas de frutas disponíveis no dataset."""
    try:
        if not DATASET_DIR.is_dir():
            log(f"Dataset não encontrado em: {DATASET_DIR}")
            return jsonify({"frutas": []})

        pastas = [
            nome for nome in sorted(os.listdir(DATASET_DIR))
            if (DATASET_DIR / nome).is_dir()
        ]

        return jsonify({"frutas": pastas})

    except Exception as erro:
        log("Erro em /api/frutas")
        log(traceback.format_exc())

        return jsonify({
            "erro": f"Erro ao listar frutas: {str(erro)}"
        }), 500


def cor_media_do_vetor(vetor_pesos, n_bins=16):
    """
    Converte um vetor de pesos do SOM em uma cor RGB aproximada.
    """
    largura_bin = 256 / n_bins
    centros_bin = (np.arange(n_bins) + 0.5) * largura_bin

    hist_r = vetor_pesos[0:n_bins]
    hist_g = vetor_pesos[n_bins:2 * n_bins]
    hist_b = vetor_pesos[2 * n_bins:3 * n_bins]

    def media_ponderada(hist):
        soma_pesos = hist.sum()

        if soma_pesos <= 1e-9:
            return 128

        return float(np.sum(hist * centros_bin) / soma_pesos)

    r = media_ponderada(hist_r)
    g = media_ponderada(hist_g)
    b = media_ponderada(hist_b)

    return [round(r), round(g), round(b)]


@app.route("/api/treinar", methods=["POST"])
def treinar():
    """
    Recebe os parâmetros da interface, executa a extração de características,
    treina o SOM e retorna os dados para visualização.
    """
    try:
        log("Iniciando rota /api/treinar")

        dados_requisicao = request.get_json(silent=True) or {}

        frutas_escolhidas = dados_requisicao.get("frutas", [])
        grid_size = int(dados_requisicao.get("grid_size", 8))
        epochs = int(dados_requisicao.get("epochs", 100))
        initial_lr = float(dados_requisicao.get("learning_rate", 0.5))
        n_bins = int(dados_requisicao.get("n_bins", 16))

        log(f"Frutas escolhidas: {frutas_escolhidas}")
        log(f"grid_size={grid_size}, epochs={epochs}, learning_rate={initial_lr}, n_bins={n_bins}")

        if len(frutas_escolhidas) < 2:
            return jsonify({"erro": "Selecione pelo menos 2 frutas."}), 400

        if not DATASET_DIR.is_dir():
            return jsonify({
                "erro": f"Pasta dataset não encontrada no servidor: {DATASET_DIR}"
            }), 500

        # Limites de segurança para não travar o Render
        if grid_size < 2 or grid_size > 30:
            return jsonify({
                "erro": "O tamanho do grid deve estar entre 2 e 30."
            }), 400

        if epochs < 1 or epochs > 1000:
            return jsonify({
                "erro": "O número de épocas deve estar entre 1 e 1000."
            }), 400

        if n_bins < 4 or n_bins > 64:
            return jsonify({
                "erro": "O número de bins deve estar entre 4 e 64."
            }), 400

        # 1. Extração de características
        log("Extraindo características das imagens...")

        X, y, caminhos = extrair_caracteristicas_dataset(
            str(DATASET_DIR),
            frutas_escolhidas,
            n_bins=n_bins
        )

        log(f"Total de amostras encontradas: {len(X)}")

        if len(X) == 0:
            return jsonify({
                "erro": "Nenhuma imagem encontrada para as frutas selecionadas."
            }), 400

        # 2. Treinamento do SOM
        log("Iniciando treinamento do SOM...")

        som = SOM(
            grid_rows=grid_size,
            grid_cols=grid_size,
            input_dim=X.shape[1],
            seed=42
        )

        snapshots = []

        def callback(epoch, weights, lr, radius):
            total_snapshots_desejados = 12
            intervalo = max(1, epochs // total_snapshots_desejados)

            if epoch % intervalo == 0 or epoch == epochs - 1:
                mapa_cores = [
                    [
                        cor_media_do_vetor(weights[i][j], n_bins)
                        for j in range(grid_size)
                    ]
                    for i in range(grid_size)
                ]

                snapshots.append({
                    "epoch": int(epoch),
                    "mapa_cores": mapa_cores
                })

        som.train(
            X,
            epochs=epochs,
            initial_lr=initial_lr,
            progress_callback=callback
        )

        log("Treinamento concluído. Mapeando amostras...")

        # 3. Mapeia cada imagem para seu neurônio vencedor
        bmus = som.map_samples(X)

        # 4. Monta as células do mapa
        celulas = {}

        for (linha, coluna), fruta, caminho in zip(bmus, y, caminhos):
            linha = int(linha)
            coluna = int(coluna)
            chave = f"{linha}_{coluna}"

            if chave not in celulas:
                celulas[chave] = {
                    "linha": linha,
                    "coluna": coluna,
                    "amostras": []
                }

            nome_arquivo = os.path.basename(caminho)

            celulas[chave]["amostras"].append({
                "fruta": str(fruta),
                "arquivo": nome_arquivo
            })

        # 5. Mapa de cores final
        mapa_cores_final = [
            [
                cor_media_do_vetor(som.weights[i][j], n_bins)
                for j in range(grid_size)
            ]
            for i in range(grid_size)
        ]

        # 6. Cálculo da pureza do agrupamento
        acertos = 0
        detalhes_pureza = []

        for chave, info in celulas.items():
            contagem = Counter(a["fruta"] for a in info["amostras"])
            fruta_dominante, qtd = contagem.most_common(1)[0]

            acertos += qtd

            detalhes_pureza.append({
                "celula": chave,
                "dominante": fruta_dominante,
                "composicao": dict(contagem)
            })

        pureza = acertos / len(y) if len(y) > 0 else 0

        log("Resultado final gerado com sucesso.")

        return jsonify({
            "grid_size": int(grid_size),
            "total_amostras": int(len(y)),
            "neuronios_ativados": int(len(celulas)),
            "neuronios_totais": int(grid_size * grid_size),
            "pureza": round(float(pureza) * 100, 1),
            "mapa_cores_final": mapa_cores_final,
            "celulas": celulas,
            "snapshots": snapshots,
            "detalhes_pureza": detalhes_pureza,
        })

    except Exception as erro:
        log("Erro interno em /api/treinar")
        log(traceback.format_exc())

        return jsonify({
            "erro": f"Erro interno no treinamento: {str(erro)}"
        }), 500


# =============================================================
# Inicialização local
# =============================================================

if __name__ == "__main__":
    porta = int(os.environ.get("PORT", 5000))

    app.run(
        host="0.0.0.0",
        port=porta,
        debug=False
    )