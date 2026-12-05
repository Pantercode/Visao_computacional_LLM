<div align="center">

<img src="docs/banner.svg" alt="Leitor de Expressões: expressão, olhar, gestos e objetos lidos pela webcam" width="100%" />

<br/>

[![Abrir o site](https://img.shields.io/badge/▶_Abrir_o_site-leitor--de--expressoes.vercel.app-8ccfff?style=for-the-badge&labelColor=0f151c)](https://leitor-de-expressoes.vercel.app)

![JavaScript](https://img.shields.io/badge/JavaScript-f7df1e?style=flat-square&logo=javascript&logoColor=000)
![Python](https://img.shields.io/badge/Python_3.10+-3776ab?style=flat-square&logo=python&logoColor=fff)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0097a7?style=flat-square&logo=google&logoColor=fff)
![OpenCV](https://img.shields.io/badge/OpenCV-5c3ee8?style=flat-square&logo=opencv&logoColor=fff)
![Gemini](https://img.shields.io/badge/Gemini-8e75b2?style=flat-square&logo=googlegemini&logoColor=fff)
![Three.js](https://img.shields.io/badge/Three.js-000?style=flat-square&logo=threedotjs&logoColor=fff)
![Vercel](https://img.shields.io/badge/Vercel-000?style=flat-square&logo=vercel&logoColor=fff)

</div>

<table>
  <tr>
    <td width="72%"><img src="docs/abertura.png" alt="Leitor de Expressões no computador: tela de abertura com giroscópio 3D azul e painel de leituras" /></td>
    <td width="28%"><img src="docs/celular.png" alt="Leitor de Expressões no celular: abertura com botão Ativar câmera e botões em grade" /></td>
  </tr>
  <tr>
    <td align="center"><sub>💻 Computador</sub></td>
    <td align="center"><sub>📱 Celular</sub></td>
  </tr>
</table>

## ✨ O que ele faz

<img src="docs/recursos.svg" alt="Recursos: expressão, olhar, mãos e gestos, qualquer objeto, calibração, voz, gravação e foto, responsivo" width="100%" />

<details>
<summary><b>Ver detalhes de cada recurso</b></summary>

| Recurso | Como funciona |
| --- | --- |
| 😀 **Expressão** | 52 *blendshapes* (músculos do rosto) comparados com o seu rosto neutro, suavizados ao longo do tempo |
| 👀 **Olhar** | Cabeça (em graus) e olhos (posição da íris) medidos separadamente |
| ✋ **Mãos** | 21 pontos por mão. Pontos vermelhos e linhas brancas finas. Gestos por regras de distância entre os dedos |
| 📦 **Objetos** | 80 categorias comuns marcadas ao vivo e **qualquer objeto** (caixa, chave, caneca…) identificado pelo Gemini |
| 🎯 **Calibração** | Anel animado em volta do rosto. Tecla `C` refaz |
| 📊 **Extras** | Piscadas por minuto, alerta de olhos fechados, % de atenção, vários rostos, gráfico e registro de eventos |

</details>

## 🧭 Como a direção do olhar é calculada

<img src="docs/direcao.svg" alt="Diagrama: pontos do nariz, bochechas, testa, queixo e íris usados para medir giro, elevação e olhos" width="100%" />

## ⚙️ Arquitetura

```mermaid
flowchart LR
    subgraph Local["💻 No seu dispositivo · o vídeo nunca sai daqui"]
        CAM([📷 Webcam]) --> MP[MediaPipe<br/>rosto · mãos · objetos]
        MP --> AN[Análise<br/>expressão · olhar · gestos]
        AN --> UI([🖥️ Tela · painel · 🔊 voz])
        MP --> W{Imagem parada<br/>e cena nova?}
    end
    W -- "1 foto de 640 px" --> API[api/analyze.js<br/>▲ Vercel]
    API --> G[(✦ Gemini<br/>Flash-Lite)]
    G -- "JSON: nome, detalhe e<br/>caixa de cada objeto" --> API
    API --> UI

    classDef local fill:#151d26,stroke:#8ccfff,color:#e4eaf0
    classDef cloud fill:#1a1530,stroke:#8e75b2,color:#e4eaf0
    class CAM,MP,AN,UI,W local
    class API,G cloud
```

<details>
<summary><b>O que acontece em cada quadro de vídeo</b></summary>

```mermaid
sequenceDiagram
    participant V as 📷 Vídeo
    participant D as 🧠 Detectores
    participant A as 📐 Análise
    participant R as 🎨 Desenho
    V->>D: quadro novo
    D->>A: 478 pontos do rosto + blendshapes, mãos, objetos
    A->>A: compara com o rosto calibrado e estabiliza (450 ms)
    A->>R: expressão, direção, gestos
    R->>R: canvas espelhado + painel (10×/s)
    Note over A: mudou de verdade? fala e registra
```

</details>

## 🌐 Site ou 🐍 Python

| | 🌐 **Site** | 🐍 **Python** |
| --- | --- | --- |
| Onde roda | Navegador (computador, tablet, celular) | Desktop (janela OpenCV) |
| Visão computacional | MediaPipe Tasks (WebAssembly + GPU) | MediaPipe Tasks (CPU) |
| Identificação de objetos | Gemini via `/api/analyze` (chave no servidor) | Gemini direto do programa |
| Voz | Web Speech API | pyttsx3 |
| Gravação | `.webm` + `.png` | `.mp4` + `.png` |
| Código | [public/app.js](public/app.js) | [python/visao.py](python/visao.py) |

## 🔒 Privacidade e segurança

| | |
| :---: | --- |
| 🎥 | O **vídeo é processado no seu dispositivo**. Só uma foto vai para a IA, quando você mostra algo ou pede uma análise |
| 🔑 | A chave do Gemini fica **só no servidor**, nunca no código do site nem no Git |
| 🛡️ | Limite por IP, tamanho máximo de imagem, origem permitida e filtro do contexto enviado à IA |
| 🙅 | A IA é instruída a não identificar a pessoa nem inferir atributos sensíveis |

## 💸 Economia de tokens

> Cada análise gasta cerca de **800 tokens**. O consumo de cada chamada aparece no log do servidor.

| Regra | Padrão | Onde mudar |
| --- | --- | --- |
| Modelo mais barato primeiro | `flash-lite` → `3.6-flash` → `3.8-flash` | `GEMINI_MODEL` |
| Raciocínio | `MINIMAL` | `GEMINI_THINKING` |
| Resposta máxima | 600 tokens | `GEMINI_MAX_OUTPUT_TOKENS` |
| Resolução da imagem | média | `GEMINI_MEDIA_RESOLUTION` |
| Foto enviada | 640 px, JPEG 80% | `CFG.aiImageWidth` |
| Identificação automática | máx. 4/min, 10 s entre elas | `CFG.autoPerMinute` |
| Por visitante | 8 análises/min | `RATE_LIMIT_PER_MINUTE` |

## 🚀 Começar

**1. Chave do Gemini.** Crie em [aistudio.google.com/apikey](https://aistudio.google.com/apikey) e coloque no `.env` da raiz (ele não vai para o Git):

```bash
cp .env.example .env        # Windows: copy .env.example .env
# GEMINI_API_KEY=sua-chave
```

<table>
<tr>
<th>🌐 Site (Node.js 20+)</th>
<th>🐍 Python (3.10+)</th>
</tr>
<tr>
<td>

```bash
npm run dev
```

Abra <http://localhost:3000> e clique em **Ativar câmera**.

Sem GPU estável? Use `/?cpu` na URL.

</td>
<td>

```bash
cd python
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python visao.py
```

Opções: `--camera 1` · `--image foto.png` · `--no-ai`

</td>
</tr>
</table>

> [!WARNING]
> Não abra o `index.html` com dois cliques: a câmera só funciona pelo servidor (ou HTTPS).

## ▲ Publicar no Vercel

```bash
npx vercel link
npx vercel env add GEMINI_API_KEY production
npx vercel deploy --prod
```

| Variável | | Para quê |
| --- | :---: | --- |
| `GEMINI_API_KEY` | ✅ | Sua chave do Gemini |
| `ALLOWED_ORIGIN` | ⭐ | URL do site: impede outros sites de usarem sua API |
| `RATE_LIMIT_PER_MINUTE` | | Análises por minuto por visitante (padrão 8) |
| `GEMINI_MODEL` · `GEMINI_THINKING` · `GEMINI_MAX_OUTPUT_TOKENS` · `GEMINI_MEDIA_RESOLUTION` | | Ajustes de custo |

> [!TIP]
> Site público tem custo: defina limites de uso e de cobrança no Google AI Studio.

## ⌨️ Atalhos

| | | | |
| :---: | --- | :---: | --- |
| <kbd>I</kbd> | Identificar objetos | <kbd>C</kbd> | Recalibrar |
| <kbd>Espaço</kbd> | Analisar a cena | <kbd>H</kbd> | Mãos |
| <kbd>A</kbd> | Identificação automática | <kbd>V</kbd> | Voz |
| <kbd>R</kbd> | Gravar / parar | <kbd>F</kbd> | Foto |
| <kbd>Q</kbd> / <kbd>Esc</kbd> | Sair (Python) | | |

## 🎛️ Ajustes finos

Tudo fica no objeto `CFG` no topo de [public/app.js](public/app.js) e de [python/visao.py](python/visao.py), com um comentário em cada valor:

```js
yawThreshold: 0.07,   // giro da cabeça para contar como esquerda/direita
emotionMin: 0.3,      // pontuação mínima para sair do "neutro"
stableMs: 450,        // tempo que um novo valor precisa se manter antes de ser anunciado
```

## 🗂️ Estrutura

```text
📁 public/                 site estático
   ├─ index.html          página
   ├─ style.css           visual e layout responsivo
   ├─ app.js              visão computacional, desenho, voz, gravação e IA
   └─ hero.js             giroscópio 3D da abertura (Three.js)
📁 api/analyze.js          função serverless: valida, limita e chama o Gemini
📁 lib/                    cliente do Gemini e erro com mensagem segura
📁 python/visao.py         versão desktop (OpenCV + MediaPipe + Gemini)
📁 docs/                   imagens deste README
📄 dev-server.mjs          servidor local
📄 vercel.json             deploy e cabeçalhos de segurança
```

> Todo o código é comentado: cada função, os cálculos de visão computacional e as decisões de segurança e de custo.

---

<div align="center">
<sub>Rosto e mãos: <a href="https://ai.google.dev/edge/mediapipe">MediaPipe</a> · Objetos e cena: <a href="https://ai.google.dev/gemini-api">Gemini</a> · Nenhum vídeo é armazenado</sub>
</div>
