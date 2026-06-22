"""
Extração de características de imagens via histograma de cores.

Implementado manualmente (sem usar cv2.calcHist ou funções prontas de
histograma de outras bibliotecas). Pillow é usado apenas para ABRIR a
imagem (decodificar o arquivo .jpg/.png), não para processar características.
"""

import os
import numpy as np
from PIL import Image


def carregar_imagem_como_array(caminho, tamanho=(64, 64)):
    """
    Abre a imagem, redimensiona para um tamanho padrão (acelera o processamento
    e garante que todas as imagens tenham a mesma resolução) e converte para
    um array NumPy de inteiros (0-255) com 3 canais (R, G, B).
    """
    img = Image.open(caminho).convert("RGB")
    img = img.resize(tamanho)
    return np.array(img)  # shape: (altura, largura, 3)


def histograma_de_cores(img_array, n_bins=16):
    """
    Calcula manualmente o histograma de cores de uma imagem.

    Para cada canal (R, G, B), divide o intervalo de 0-255 em n_bins faixas
    e conta quantos pixels caem em cada faixa. Depois normaliza pelo total
    de pixels, para o resultado não depender do tamanho da imagem.

    Retorna um vetor de tamanho (3 * n_bins) concatenando os 3 histogramas.
    """
    largura_bin = 256 / n_bins
    total_pixels = img_array.shape[0] * img_array.shape[1]

    histogramas_canais = []

    for canal in range(3):  # 0 = R, 1 = G, 2 = B
        valores = img_array[:, :, canal].flatten()

        contagem = np.zeros(n_bins)
        # Calcula em qual bin cada pixel cai (sem usar np.histogram pronto)
        indices_bin = np.minimum((valores / largura_bin).astype(int), n_bins - 1)
        for idx in indices_bin:
            contagem[idx] += 1

        contagem_normalizada = contagem / total_pixels
        histogramas_canais.append(contagem_normalizada)

    vetor_final = np.concatenate(histogramas_canais)  # tamanho: 3 * n_bins
    return vetor_final


def extrair_caracteristicas_dataset(pasta_dataset, frutas_escolhidas, n_bins=16,
                                     tamanho_imagem=(64, 64)):
    """
    Percorre as pastas das frutas escolhidas, extrai o histograma de cor de
    cada imagem, e retorna:
      - X: matriz (n_amostras, 3*n_bins) com os vetores de características
      - y: lista com o nome da fruta (rótulo real) de cada amostra
      - caminhos: lista com o caminho do arquivo de cada amostra (para exibir depois na interface)
    """
    X = []
    y = []
    caminhos = []

    for fruta in frutas_escolhidas:
        pasta_fruta = os.path.join(pasta_dataset, fruta)
        if not os.path.isdir(pasta_fruta):
            print(f"Aviso: pasta '{pasta_fruta}' não encontrada, pulando.")
            continue

        arquivos = [f for f in os.listdir(pasta_fruta)
                    if f.lower().endswith((".jpg", ".jpeg", ".png"))]

        for arquivo in arquivos:
            caminho_completo = os.path.join(pasta_fruta, arquivo)
            try:
                img_array = carregar_imagem_como_array(caminho_completo, tamanho_imagem)
                vetor = histograma_de_cores(img_array, n_bins)
                X.append(vetor)
                y.append(fruta)
                caminhos.append(caminho_completo)
            except Exception as e:
                print(f"Erro ao processar {caminho_completo}: {e}")

    return np.array(X), y, caminhos
