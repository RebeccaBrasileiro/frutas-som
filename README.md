# 🧠 Mapa Auto-Organizável (SOM / Kohonen) — Agrupamento de Frutas

Trabalho acadêmico com foco na implementação do algoritmo SOM (Self-Organizing Map / Rede de Kohonen) **do zero**, com uma interface web moderna para interação e visualização do aprendizado.

O objetivo do projeto é demonstrar o aprendizado não-supervisionado: a rede recebe imagens de frutas, extrai suas cores (sem saber os nomes ou categorias) e, através de competição vetorial, organiza espacialmente as frutas semelhantes em vizinhanças próximas.

---

## 🔬 O Algoritmo Implementado (Matemática e Arquitetura)

O algoritmo principal está em **`backend/som.py`** e foi construído seguindo rigorosamente os princípios matemáticos dos mapas de Kohonen, sem o uso de atalhos de bibliotecas prontas de Machine Learning (apenas NumPy para álgebra linear).

### Destaques da Implementação:
1. **Normalização Esférica (A Magia da Normalização):** 
   Tanto os vetores de entrada (características das imagens) quanto os pesos dos neurônios são normalizados para que sua norma Euclidiana (L2) seja exatamente igual a `1`. Todos os cálculos ocorrem na superfície de uma hiperesfera, garantindo que o aprendizado aconteça por "rotação" no espaço geométrico, impedindo que vetores com maior magnitude dominem o aprendizado.
2. **Competição (Winner-Take-All):**
   Utiliza a distância Euclidiana para encontrar a *Best Matching Unit (BMU)*, coroando o neurônio mais próximo da amostra analisada.
3. **Cooperação Espacial (Função Gaussiana):**
   A atualização de pesos não afeta apenas o BMU, mas sim uma "vizinhança" física na malha 2D. O decaimento dessa influência segue um operador Gaussiano baseado na distância topológica entre os neurônios na grade.
4. **Decaimento Contínuo:**
   A taxa de aprendizado e o raio de vizinhança sofrem decaimento exponencial a cada época, permitindo grandes ajustes no início (fase de ordenação global) e ajustes muito finos no final (fase de convergência e estabilização).

---

## 🎨 A Interface Web

O projeto conta com uma interface **Frontend** (`index.html`, `style.css`, `app.js`) desenvolvida para ser didática e visualmente impressionante:
- **Design Glassmorphism:** Elementos que simulam vidro fosco (`backdrop-filter`) sobre um fundo de gradientes animados e coloridos, transmitindo uma sensação tecnológica e viva.
- **Frutas Flutuantes:** Elementos dinâmicos no fundo representam as categorias do dataset.
- **Tradução Automática:** Embora o dataset utilize nomes em inglês para padronização técnica, a interface traduz automaticamente os termos em tempo real para o português.
- **Feedback Visual (Real-time):** Durante o treinamento, a barra de progresso e os textos dinâmicos relatam exatamente o que a rede está fazendo em cada época.

---

## 📊 Entendendo os Resultados

Após o fim do treinamento, o mapa estabiliza e três painéis de análise são exibidos:

- **Métrica de Pureza:** Para cada neurônio ativado, o código verifica qual foi a fruta que mais caiu nele (a dominante). A pureza mede a porcentagem de amostras que pertencem à classe dominante daquele neurônio. Quanto mais perto de 100%, melhor a rede conseguiu separar as frutas apenas baseada na cor.
- **Mapa de Cores Aprendidas:** Exibe uma grade 2D onde cada célula tem a cor exata do "centro de massa" (peso médio) aprendido pelo neurônio. Neurônios vizinhos exibem cores muito semelhantes, evidenciando a Topologia do Mapa.
- **Mosaico de Frutas (Mapas de Contexto):** Mostra qual fruta do mundo real dominou cada região topológica do mapa, permitindo ao "especialista humano" desenhar fronteiras de decisão (Diagrama de Voronoi invisível) em cima do mapa não-supervisionado. Clicar em uma célula revela todas as amostras que agruparam ali.

---

## 🚀 Como instalar e rodar

### 1. Pré-requisitos
Certifique-se de ter o Python 3.9+ instalado. Instale as bibliotecas base:
```bash
pip install flask numpy pillow
```

### 2. Preparando o Dataset
As imagens utilizadas no processamento devem ser colocadas na pasta `dataset/`. Cada categoria deve estar dentro da sua própria subpasta (uma pasta para cada tipo de fruta). Exemplo:
```text
dataset/
  Pineapple/
    001.jpg
    002.jpg
  Strawberry/
    001.jpg
    002.jpg
```
*A extração de características (`features.py`) criará histogramas de 16-bins baseados nas cores (RGB) dessas imagens, sem usar o nome das pastas durante o treino da rede SOM.*

### 3. Rodando a Aplicação
Entre na pasta do backend e inicie o servidor Flask:
```bash
cd backend
python app.py
```
Acesse no seu navegador: **http://127.0.0.1:5000**

---

## 📂 Estrutura de Diretórios
```text
som-frutas/
  backend/
    som.py        -> Motor da Rede Kohonen (Ajustes, Pesos, Distância Euclidiana, Normalização)
    features.py   -> Extração artesanal de histogramas de cor
    app.py        -> Servidor Flask para a API REST e rotas web
  frontend/
    index.html    -> Marcação semântica com seções interativas
    style.css     -> Tema Claro moderno com Glassmorphism e gradientes vivos
    app.js        -> Chamadas assíncronas para o Backend e animações dinâmicas
  context/
    Kohonen.pdf   -> Referencial teórico do algoritmo implementado
```
