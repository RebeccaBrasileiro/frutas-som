// =============================================================
// Lógica da interface: carrega frutas disponíveis, envia parâmetros
// para o backend treinar o SOM, e renderiza os resultados (mapa de
// cores e mosaico de imagens).
// =============================================================

const CORES_FRUTA = {
  banana: "#e8b923",
  morango: "#c23b3b",
  limao: "#8fae3c",
  uva: "#6b4a85",
  maca: "#b4452f",
};

const TRADUCAO_FRUTAS = {
  "Pineapple": "Abacaxi",
  "Pineapple Mini": "Mini Abacaxi",
  "Raspberry": "Framboesa",
  "Redcurrant": "Groselha",
  "Strawberry": "Morango",
  "Strawberry Wedge": "Pedaço de Morango",
  "Banana": "Banana",
  "Apple": "Maçã",
  "Lemon": "Limão",
  "Grape": "Uva",
  "Orange": "Laranja",
};

function traduzir(nome) {
  return TRADUCAO_FRUTAS[nome] || nome;
}

let frutasSelecionadas = new Set();
let ultimoResultado = null;

// ---------- Carregamento inicial: lista de frutas disponíveis ----------

async function carregarFrutas() {
  const container = document.getElementById("lista-frutas");
  try {
    const resposta = await fetch("/api/frutas");
    const dados = await resposta.json();

    if (!dados.frutas || dados.frutas.length === 0) {
      container.innerHTML = '<p class="carregando">Nenhuma fruta encontrada na pasta dataset/.</p>';
      return;
    }

    container.innerHTML = "";
    dados.frutas.forEach((fruta) => {
      const opcao = document.createElement("label");
      opcao.className = "opcao-fruta";
      opcao.innerHTML = `
        <input type="checkbox" value="${fruta}">
        <span>${traduzir(fruta)}</span>
      `;
      const checkbox = opcao.querySelector("input");

      opcao.addEventListener("click", (evento) => {
        evento.preventDefault();
        checkbox.checked = !checkbox.checked;
        if (checkbox.checked) {
          frutasSelecionadas.add(fruta);
          opcao.classList.add("selecionada");
        } else {
          frutasSelecionadas.delete(fruta);
          opcao.classList.remove("selecionada");
        }
      });

      container.appendChild(opcao);
    });
  } catch (erro) {
    container.innerHTML = '<p class="carregando">Erro ao carregar frutas. O servidor está rodando?</p>';
  }
}

// ---------- Disparo do treinamento ----------

document.getElementById("botao-treinar").addEventListener("click", async () => {
  const mensagemErro = document.getElementById("mensagem-erro");
  mensagemErro.textContent = "";

  if (frutasSelecionadas.size < 2) {
    mensagemErro.textContent = "Selecione pelo menos 2 frutas para treinar o mapa.";
    return;
  }

  const parametros = {
    frutas: Array.from(frutasSelecionadas),
    grid_size: document.getElementById("grid-size").value,
    epochs: document.getElementById("epochs").value,
    learning_rate: document.getElementById("learning-rate").value,
    n_bins: document.getElementById("n-bins").value,
  };

  mostrarPainelProgresso();

  try {
    const resposta = await fetch("/api/treinar", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(parametros),
    });

    const dados = await resposta.json();

    if (!resposta.ok) {
      mensagemErro.textContent = dados.erro || "Erro ao treinar o mapa.";
      esconderPainelProgresso();
      return;
    }

    ultimoResultado = dados;
    animarSnapshots(dados.snapshots, dados.grid_size, () => {
      exibirResultadoFinal(dados);
    });
  } catch (erro) {
    mensagemErro.textContent = "Não foi possível conectar ao servidor.";
    esconderPainelProgresso();
  }
});

function mostrarPainelProgresso() {
  document.getElementById("painel-progresso").classList.remove("oculto");
  document.getElementById("painel-resultado").classList.add("oculto");
  const btn = document.getElementById("botao-treinar");
  btn.disabled = true;
  btn.querySelector('.btn-text').textContent = "Treinando...";
  document.getElementById("barra-progresso").style.width = "5%";
  document.getElementById("texto-progresso").textContent = "Extraindo características das imagens…";
}

function esconderPainelProgresso() {
  document.getElementById("painel-progresso").classList.add("oculto");
  const btn = document.getElementById("botao-treinar");
  btn.disabled = false;
  btn.querySelector('.btn-text').textContent = "Iniciar Treinamento";
}

// ---------- Animação dos snapshots (mostra o mapa se organizando) ----------

function animarSnapshots(snapshots, gridSize, aoTerminar) {
  const miniMapa = document.getElementById("mini-mapa-animado");
  miniMapa.style.gridTemplateColumns = `repeat(${gridSize}, 1fr)`;
  const barra = document.getElementById("barra-progresso");
  const texto = document.getElementById("texto-progresso");

  if (!snapshots || snapshots.length === 0) {
    aoTerminar();
    return;
  }

  let i = 0;
  function passo() {
    if (i >= snapshots.length) {
      aoTerminar();
      return;
    }
    const snap = snapshots[i];
    renderizarMiniMapa(miniMapa, snap.mapa_cores);
    const progresso = Math.round(((i + 1) / snapshots.length) * 100);
    barra.style.width = `${progresso}%`;
    texto.innerHTML = `<strong>Época ${snap.epoch}</strong> — As cores estão sendo puxadas para formar os grupos…`;
    i++;
    setTimeout(passo, 250);
  }
  passo();
}

function renderizarMiniMapa(container, mapaCores) {
  container.innerHTML = "";
  mapaCores.forEach((linha) => {
    linha.forEach(([r, g, b]) => {
      const celula = document.createElement("div");
      celula.className = "celula-mini";
      celula.style.background = `rgb(${r}, ${g}, ${b})`;
      container.appendChild(celula);
    });
  });
}

// ---------- Exibição do resultado final ----------

function exibirResultadoFinal(dados) {
  esconderPainelProgresso();
  document.getElementById("painel-resultado").classList.remove("oculto");

  document.getElementById("metrica-pureza").textContent = `${dados.pureza}%`;
  document.getElementById("metrica-amostras").textContent = dados.total_amostras;
  document.getElementById("metrica-neuronios").textContent =
    `${dados.neuronios_ativados}/${dados.neuronios_totais}`;

  renderizarMapaCores(dados);
  renderizarMosaico(dados);
}

function renderizarMapaCores(dados) {
  const container = document.getElementById("mapa-cores");
  container.style.gridTemplateColumns = `repeat(${dados.grid_size}, 1fr)`;
  container.innerHTML = "";

  for (let i = 0; i < dados.grid_size; i++) {
    for (let j = 0; j < dados.grid_size; j++) {
      const [r, g, b] = dados.mapa_cores_final[i][j];
      const celula = document.createElement("div");
      celula.className = "celula-mapa";
      celula.style.background = `rgb(${r}, ${g}, ${b})`;
      celula.title = `Neurônio (${i}, ${j})`;
      celula.addEventListener("click", () => mostrarDetalhesCelula(i, j, dados));
      container.appendChild(celula);
    }
  }
}

function renderizarMosaico(dados) {
  const container = document.getElementById("mapa-mosaico");
  container.style.gridTemplateColumns = `repeat(${dados.grid_size}, 1fr)`;
  container.innerHTML = "";

  for (let i = 0; i < dados.grid_size; i++) {
    for (let j = 0; j < dados.grid_size; j++) {
      const chave = `${i}_${j}`;
      const info = dados.celulas[chave];
      const celula = document.createElement("div");
      celula.className = "celula-mapa";
      celula.addEventListener("click", () => mostrarDetalhesCelula(i, j, dados));

      if (info && info.amostras.length > 0) {
        const primeira = info.amostras[0];
        const img = document.createElement("img");
        img.src = `/imagens/${primeira.fruta}/${primeira.arquivo}`;
        img.alt = traduzir(primeira.fruta);
        celula.appendChild(img);

        const badge = document.createElement("span");
        badge.className = "contagem-badge";
        badge.textContent = info.amostras.length;
        celula.appendChild(badge);
      } else {
        celula.style.background = "#f7f7f4";
      }

      container.appendChild(celula);
    }
  }
}

function mostrarDetalhesCelula(linha, coluna, dados) {
  const chave = `${linha}_${coluna}`;
  const info = dados.celulas[chave];
  const painel = document.getElementById("painel-celula");
  const titulo = document.getElementById("titulo-celula");
  const listaAmostras = document.getElementById("amostras-celula");

  painel.classList.remove("oculto");

  if (!info || info.amostras.length === 0) {
    titulo.textContent = `Neurônio (${linha}, ${coluna}) — nenhuma imagem ativou esta célula`;
    listaAmostras.innerHTML = "";
    return;
  }

  titulo.textContent = `Neurônio (${linha}, ${coluna}) — ${info.amostras.length} imagem(ns)`;
  listaAmostras.innerHTML = "";

  info.amostras.forEach((amostra) => {
    const thumb = document.createElement("div");
    thumb.className = "amostra-thumb";
    thumb.innerHTML = `
      <img src="/imagens/${amostra.fruta}/${amostra.arquivo}" alt="${traduzir(amostra.fruta)}">
      <span>${traduzir(amostra.fruta)}</span>
    `;
    listaAmostras.appendChild(thumb);
  });

  painel.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

// ---------- Inicialização ----------

carregarFrutas();
