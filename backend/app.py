"""
Backend Flask: expõe o algoritmo SOM (implementado do zero em som.py)
e a extração de características (features.py) como uma API REST,
consumida pelo frontend web.

Endpoints:
  GET  /                  -> serve a página principal (index.html)
  GET  /api/frutas        -> lista as pastas de frutas disponíveis no dataset
  POST /api/treinar       -> recebe parâmetros, treina o SOM, retorna resultados
  GET  /imagens/<caminho> -> serve as imagens das frutas para o frontend exibir
"""

import os
import sys
import numpy as np
from flask import Flask, jsonify, request, send_from_directory

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from som import SOM
from features import extrair_caracteristicas_dataset

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "..", "dataset")
FRONTEND_DIR = os.path.join(BASE_DIR, "..", "frontend")

app = Flask(__name__, static_folder=None)


@app.route("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/static/<path:caminho>")
def arquivos_estaticos(caminho):
    return send_from_directory(FRONTEND_DIR, caminho)


@app.route("/imagens/<fruta>/<nome_arquivo>")
def servir_imagem(fruta, nome_arquivo):
    pasta_fruta = os.path.join(DATASET_DIR, fruta)
    return send_from_directory(pasta_fruta, nome_arquivo)


@app.route("/api/frutas")
def listar_frutas():
    """Retorna as pastas (categorias de frutas) disponíveis no dataset."""
    if not os.path.isdir(DATASET_DIR):
        return jsonify({"frutas": []})

    pastas = [
        nome for nome in sorted(os.listdir(DATASET_DIR))
        if os.path.isdir(os.path.join(DATASET_DIR, nome))
    ]
    return jsonify({"frutas": pastas})


def cor_media_do_vetor(vetor_pesos, n_bins=16):
    """
    Converte um vetor de pesos (histograma de cor aprendido por um neurônio)
    de volta numa cor RGB aproximada, para colorir visualmente o mapa do SOM.
    Calcula o centro de massa de cada histograma de canal.
    """
    largura_bin = 256 / n_bins
    centros_bin = (np.arange(n_bins) + 0.5) * largura_bin  # valor central de cada faixa

    hist_r = vetor_pesos[0:n_bins]
    hist_g = vetor_pesos[n_bins:2 * n_bins]
    hist_b = vetor_pesos[2 * n_bins:3 * n_bins]

    def media_ponderada(hist):
        soma_pesos = hist.sum()
        if soma_pesos <= 1e-9:
            return 128  # cinza neutro se o neurônio não aprendeu nada significativo
        return float(np.sum(hist * centros_bin) / soma_pesos)

    r = media_ponderada(hist_r)
    g = media_ponderada(hist_g)
    b = media_ponderada(hist_b)
    return [round(r), round(g), round(b)]


@app.route("/api/treinar", methods=["POST"])
def treinar():
    """
    Recebe os parâmetros escolhidos pelo usuário na interface, executa
    o pipeline completo (extração de características + treino do SOM)
    e retorna os resultados para visualização.
    """
    dados_requisicao = request.get_json()

    frutas_escolhidas = dados_requisicao.get("frutas", [])
    grid_size = int(dados_requisicao.get("grid_size", 8))
    epochs = int(dados_requisicao.get("epochs", 100))
    initial_lr = float(dados_requisicao.get("learning_rate", 0.5))
    n_bins = int(dados_requisicao.get("n_bins", 16))

    if len(frutas_escolhidas) < 2:
        return jsonify({"erro": "Selecione pelo menos 2 frutas."}), 400

    # 1. Extração de características
    X, y, caminhos = extrair_caracteristicas_dataset(
        DATASET_DIR, frutas_escolhidas, n_bins=n_bins
    )

    if len(X) == 0:
        return jsonify({"erro": "Nenhuma imagem encontrada para as frutas selecionadas."}), 400

    # 2. Treinamento do SOM (do zero)
    som = SOM(grid_rows=grid_size, grid_cols=grid_size, input_dim=X.shape[1], seed=42)

    snapshots = []  # guarda o mapa de cores em alguns pontos do treino, para animação

    def callback(epoch, weights, lr, radius):
        # Guarda snapshots em intervalos espaçados para não pesar a resposta da API
        total_snapshots_desejados = 12
        intervalo = max(1, epochs // total_snapshots_desejados)
        if epoch % intervalo == 0 or epoch == epochs - 1:
            mapa_cores = [
                [cor_media_do_vetor(weights[i][j], n_bins) for j in range(grid_size)]
                for i in range(grid_size)
            ]
            snapshots.append({"epoch": epoch, "mapa_cores": mapa_cores})

    som.train(X, epochs=epochs, initial_lr=initial_lr, progress_callback=callback)

    # 3. Mapeamento final de cada amostra para seu neurônio (BMU)
    bmus = som.map_samples(X)

    # 4. Monta estrutura de resultado: cada célula do grid e quais imagens caíram nela
    celulas = {}
    for (linha, coluna), fruta, caminho in zip(bmus, y, caminhos):
        chave = f"{linha}_{coluna}"
        if chave not in celulas:
            celulas[chave] = {"linha": int(linha), "coluna": int(coluna), "amostras": []}
        nome_arquivo = os.path.basename(caminho)
        celulas[chave]["amostras"].append({"fruta": fruta, "arquivo": nome_arquivo})

    # 5. Mapa de cores final (para colorir o grid de fundo)
    mapa_cores_final = [
        [cor_media_do_vetor(som.weights[i][j], n_bins) for j in range(grid_size)]
        for i in range(grid_size)
    ]

    # 6. Cálculo de pureza do agrupamento (avaliação)
    from collections import Counter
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

    return jsonify({
        "grid_size": grid_size,
        "total_amostras": len(y),
        "neuronios_ativados": len(celulas),
        "neuronios_totais": grid_size * grid_size,
        "pureza": round(pureza * 100, 1),
        "mapa_cores_final": mapa_cores_final,
        "celulas": celulas,
        "snapshots": snapshots,
        "detalhes_pureza": detalhes_pureza,
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
