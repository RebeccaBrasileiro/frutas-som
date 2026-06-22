"""
Implementação do Self-Organizing Map (SOM / Rede de Kohonen) do ZERO.

Nenhuma biblioteca de Machine Learning é usada aqui. NumPy serve apenas
como álgebra linear (vetores e matrizes), não como atalho do algoritmo.

Conceitos implementados manualmente:
  - Inicialização da grade de neurônios (pesos aleatórios)
  - Cálculo do BMU (Best Matching Unit) via distância euclidiana
  - Função de vizinhança gaussiana no espaço do grid
  - Atualização dos pesos do BMU e vizinhos
  - Decaimento da taxa de aprendizado e do raio de vizinhança ao longo das épocas
"""

import numpy as np


class SOM:
    def __init__(self, grid_rows, grid_cols, input_dim, seed=42):
        """
        grid_rows, grid_cols: dimensões da grade de neurônios (ex: 8x8)
        input_dim: tamanho do vetor de características de cada amostra
        """
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.input_dim = input_dim

        rng = np.random.default_rng(seed)

        # Pesos: um vetor de tamanho input_dim para cada neurônio da grade.
        # Inicializados aleatoriamente entre 0 e 1.
        self.weights = rng.random((grid_rows, grid_cols, input_dim))
        
        # [Slides 8 e 9]: Normalização inicial para projetar pesos na hiperesfera unitária
        norms = np.linalg.norm(self.weights, axis=2, keepdims=True)
        self.weights = self.weights / (norms + 1e-9)

        # Coordenadas (linha, coluna) de cada neurônio na grade.
        # Usadas para calcular distância topológica entre neurônios.
        self.grid_coords = np.array(
            [[(i, j) for j in range(grid_cols)] for i in range(grid_rows)]
        )  # shape: (grid_rows, grid_cols, 2)

    def _find_bmu(self, sample):
        """
        Encontra o Best Matching Unit: o neurônio cujo vetor de pesos
        está mais próximo (menor distância euclidiana) da amostra.
        Retorna as coordenadas (linha, coluna) do neurônio vencedor.
        """
        # Distância euclidiana entre a amostra e TODOS os neurônios de uma vez.
        diff = self.weights - sample  # broadcast: (rows, cols, input_dim)
        dist_sq = np.sum(diff ** 2, axis=2)  # (rows, cols)

        # Índice do menor valor (menor distância)
        bmu_index = np.unravel_index(np.argmin(dist_sq), dist_sq.shape)
        return bmu_index  # (linha, coluna)

    def _neighborhood_decay(self, epoch, total_epochs, initial_radius):
        """
        Raio de vizinhança decrescente ao longo do treinamento.
        Decaimento exponencial: começa amplo (afeta muitos neurônios)
        e termina restrito (quase só o próprio BMU).
        """
        time_constant = total_epochs / np.log(initial_radius + 1e-9)
        return initial_radius * np.exp(-epoch / time_constant)

    def _learning_rate_decay(self, epoch, total_epochs, initial_lr):
        """
        Taxa de aprendizado decrescente: ajustes grandes no início,
        ajustes finos no final, para o mapa convergir e estabilizar.
        """
        return initial_lr * np.exp(-epoch / total_epochs)

    def train(self, data, epochs=200, initial_lr=0.5, initial_radius=None,
              progress_callback=None):
        """
        Treina o SOM com os dados fornecidos.

        data: array (n_amostras, input_dim), valores normalizados (0 a 1 idealmente)
        epochs: número de épocas de treinamento
        initial_lr: taxa de aprendizado inicial
        initial_radius: raio de vizinhança inicial (padrão: metade da maior dimensão da grade)
        progress_callback: função opcional chamada a cada época com (epoch, weights_snapshot)
                            útil para a interface mostrar o mapa se atualizando
        """
        # [Slide 8]: Nivelando o Tabuleiro
        # Normalizar todas as amostras de entrada para que tenham comprimento exatamente igual a 1.
        data_norms = np.linalg.norm(data, axis=1, keepdims=True)
        data = data / (data_norms + 1e-9)

        n_samples = data.shape[0]

        if initial_radius is None:
            initial_radius = max(self.grid_rows, self.grid_cols) / 2

        for epoch in range(epochs):
            lr = self._learning_rate_decay(epoch, epochs, initial_lr)
            radius = self._neighborhood_decay(epoch, epochs, initial_radius)

            # Embaralha a ordem das amostras a cada época (boa prática em SOM)
            indices = np.random.permutation(n_samples)

            for idx in indices:
                sample = data[idx]
                bmu_row, bmu_col = self._find_bmu(sample)

                # Distância topológica (no grid) de cada neurônio até o BMU
                bmu_coord = np.array([bmu_row, bmu_col])
                grid_dist_sq = np.sum((self.grid_coords - bmu_coord) ** 2, axis=2)

                # Função de vizinhança gaussiana: neurônios próximos do BMU
                # recebem atualização forte; neurônios distantes, quase nenhuma.
                influence = np.exp(-grid_dist_sq / (2 * (radius ** 2) + 1e-9))

                # Atualização dos pesos (Ajuste vetorial)
                influence_expanded = influence[:, :, np.newaxis]  # (rows, cols, 1)
                self.weights += lr * influence_expanded * (sample - self.weights)

                # [Slide 13]: Normalizar Vetores após o ajuste (Regra da Rotação)
                # Garante que os pesos nunca saiam da superfície da hiperesfera.
                norms = np.linalg.norm(self.weights, axis=2, keepdims=True)
                self.weights = self.weights / (norms + 1e-9)

            if progress_callback is not None:
                progress_callback(epoch, self.weights.copy(), lr, radius)

        return self.weights

    def map_samples(self, data):
        """
        Para cada amostra, retorna o BMU (linha, coluna) correspondente.
        Usado depois do treino para saber em qual neurônio cada imagem "caiu".
        """
        # [Slide 16]: Normalizar Vetor na Fase de Operação (Inferência)
        data_norms = np.linalg.norm(data, axis=1, keepdims=True)
        data = data / (data_norms + 1e-9)

        bmu_list = []
        for sample in data:
            bmu_list.append(self._find_bmu(sample))
        return bmu_list
