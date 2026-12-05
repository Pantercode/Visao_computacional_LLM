<div align="center">

# Leitura facial em tempo real

**Visão computacional com webcam: expressão, direção do olhar, gestos das mãos e identificação de qualquer objeto.**

![JavaScript](https://img.shields.io/badge/JavaScript-ES2022-f7df1e?logo=javascript&logoColor=000)
![Python](https://img.shields.io/badge/Python-3.10+-3776ab?logo=python&logoColor=fff)
![MediaPipe](https://img.shields.io/badge/MediaPipe-1.3-0097a7?logo=google&logoColor=fff)
![OpenCV](https://img.shields.io/badge/OpenCV-5-5c3ee8?logo=opencv&logoColor=fff)
![Gemini](https://img.shields.io/badge/Gemini-Flash--Lite-8e75b2?logo=googlegemini&logoColor=fff)
![Three.js](https://img.shields.io/badge/Three.js-0.187-000?logo=threedotjs&logoColor=fff)
![Vercel](https://img.shields.io/badge/deploy-Vercel-000?logo=vercel&logoColor=fff)

<img src="docs/abertura.png" alt="Tela de abertura: título à esquerda e um giroscópio 3D azul animado à direita" width="860" />

</div>

---

## Duas versões, mesma análise

| | 🌐 **Site** | 🐍 **Python** |
| --- | --- | --- |
| Onde roda | Navegador (computador, tablet ou celular) | Desktop (janela OpenCV) |
| Visão computacional | MediaPipe Tasks (WebAssembly + GPU) | MediaPipe Tasks (CPU) |
| Identificação de objetos | Gemini via `/api/analyze` (chave no servidor) | Gemini direto do programa |
| Voz | Web Speech API | pyttsx3 |
| Gravação | Vídeo `.webm` e foto `.png` | Vídeo `.mp4` e foto `.png` |
| Código | [public/app.js](public/app.js) | [python/visao.py](python/visao.py) |

## O que ele faz

| Recurso | Como funciona |
| --- | --- |
| 😀 **Expressão** | Alegre, triste, surpreso, bravo ou neutro, a partir de 52 *blendshapes* (músculos do rosto), comparados com o seu rosto neutro |
| 👀 **Direção do olhar** | Esquerda, direita, cima, baixo ou frente. Cabeça (em graus) e olhos (posição da íris) medidos separadamente |
| ✋ **Mãos** | 21 pontos por mão, pontos vermelhos e linhas brancas finas. Gestos: mão aberta, punho, paz, joinha, apontando, rock, hang loose e contagem de dedos |
| 📦 **Objetos** | 80 categorias comuns marcadas ao vivo e **qualquer objeto** (caixa, chave, caneca…) identificado pelo Gemini quando você o segura parado em frente à câmera |
| 📊 **Extras** | Piscadas por minuto, alerta de olhos fechados, % de atenção, vários rostos, gráfico de expressão e registro de eventos |
| 🔊 **Voz** | Avisos falados em português ("Você está olhando para a esquerda") |
| 🎯 **Calibração** | Anel animado em volta do rosto mede a sua expressão neutra no início (tecla `C` refaz) |
| 📱 **Responsivo** | Layout para celular, tablet e desktop. No celular a área da câmera segue o vídeo vertical |

## Como funciona

```mermaid
flowchart LR
    subgraph Local["💻 No seu dispositivo (o vídeo nunca sai daqui)"]
        CAM[Webcam] --> MP[MediaPipe<br/>rosto · mãos · objetos]
        MP --> AN[Análise<br/>expressão · olhar · gestos]
        AN --> UI[Tela + painel + voz]
        MP --> W{Imagem parada<br/>e cena nova?}
    end
    W -- "1 foto reduzida (640 px)" --> API[api/analyze.js<br/>Vercel]
    API --> G[(Gemini<br/>Flash-Lite)]
    G -- "JSON: nome, detalhe,<br/>caixa de cada objeto" --> API
    API --> UI
```

### Por quadro de vídeo

```mermaid
sequenceDiagram
    participant V as Vídeo
    participant D as Detectores
    participant A as Análise
    participant R as Desenho
    V->>D: quadro novo
    D->>A: 478 pontos do rosto + blendshapes, mãos, objetos
    A->>A: compara com o rosto calibrado e estabiliza (450 ms)
    A->>R: expressão, direção, gestos
    R->>R: canvas espelhado + painel (10×/s)
    Note over A: mudou de verdade? fala e registra
```

### Como a direção é calculada

```text
        testa (10)                yaw   = posição do nariz entre as bochechas
           │                      pitch = posição do nariz entre testa e queixo
 (234) ── nariz (1) ── (454)      olhos = posição da íris dentro de cada olho
           │
       queixo (152)               tudo menos a média da calibração → limiar → direção
```

## Segurança e privacidade

- 🔒 O **vídeo é processado no navegador**. Só uma foto vai para a IA, quando você mostra algo ou pede uma análise.
- 🔑 A chave do Gemini fica **só no servidor** (variável de ambiente), nunca no código do site nem no Git.
- 🛡️ A API tem limite por IP, tamanho máximo de imagem, origem permitida opcional e filtro do contexto enviado ao prompt.
- 🙅 O prompt proíbe identificar a pessoa ou inferir atributos sensíveis.

## Economia de tokens do Gemini

| Regra | Valor padrão | Onde mudar |
| --- | --- | --- |
| Modelo mais barato primeiro | `gemini-3.5-flash-lite` → `3.6-flash` → `3.8-flash` | `GEMINI_MODEL` |
| Raciocínio | `MINIMAL` | `GEMINI_THINKING` |
| Tamanho máximo da resposta | 600 tokens | `GEMINI_MAX_OUTPUT_TOKENS` |
| Resolução da imagem para a IA | média | `GEMINI_MEDIA_RESOLUTION` |
| Foto enviada | 640 px, JPEG 80% | `CFG.aiImageWidth` |
| Identificações automáticas | no máximo 4 por minuto, 10 s entre elas | `CFG.autoPerMinute`, `CFG.autoObjectCooldownMs` |
| Chamadas por visitante | 8 por minuto | `RATE_LIMIT_PER_MINUTE` |

Na prática, cada análise gasta cerca de **800 tokens**. O consumo de cada chamada aparece no log do servidor.

## Começar

### 1. Chave do Gemini

Crie em [aistudio.google.com/apikey](https://aistudio.google.com/apikey) e coloque no arquivo `.env` na raiz (ele não vai para o Git):

```bash
cp .env.example .env    # Windows: copy .env.example .env
# edite:  GEMINI_API_KEY=sua-chave
```

### 2a. Site local

Requisito: Node.js 20 ou mais novo (sem dependências para instalar).

```bash
npm run dev
```

Abra **<http://localhost:3000>** e clique em **Ativar câmera**.

> ⚠️ Não abra o `index.html` com dois cliques: a câmera só funciona pelo servidor (ou HTTPS).
> Em máquinas sem GPU estável, use `http://localhost:3000/?cpu`.

### 2b. Versão Python

Requisito: Python 3.10 ou mais novo.

```bash
cd python
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python visao.py
```

| Opção | Efeito |
| --- | --- |
| `--camera 1` | Usa outra webcam |
| `--image foto.png` | Testa com uma imagem no lugar da câmera |
| `--no-ai` | Desliga o Gemini |

Os modelos do MediaPipe são baixados na primeira execução para `python/models/`. Vídeos e fotos ficam em `python/gravacoes/`.

## Publicar no Vercel

1. Suba o repositório para o GitHub.
2. Em [vercel.com](https://vercel.com) → **Add New… → Project**, importe o repositório (preset **Other**, sem build).
3. Em **Settings → Environment Variables**:

   | Variável | Obrigatória | Para quê |
   | --- | --- | --- |
   | `GEMINI_API_KEY` | ✅ | Sua chave do Gemini |
   | `ALLOWED_ORIGIN` | recomendada | URL do site (ex.: `https://seu-projeto.vercel.app`): impede outros sites de usarem sua API |
   | `RATE_LIMIT_PER_MINUTE` | | Análises por minuto por visitante (padrão 8) |
   | `GEMINI_MODEL` | | Ordem de tentativa dos modelos |
   | `GEMINI_THINKING`, `GEMINI_MAX_OUTPUT_TOKENS`, `GEMINI_MEDIA_RESOLUTION` | | Ajustes de custo (tabela acima) |

4. Faça o deploy. A câmera exige HTTPS, que o Vercel já fornece.

Pela linha de comando: `npx vercel env add GEMINI_API_KEY production` e depois `npx vercel deploy --prod`.

> 💸 **Site público tem custo.** Defina limites de uso e de cobrança no Google AI Studio / Google Cloud.

## Atalhos

| Tecla | Ação |
| :---: | --- |
| `I` | Identificar os objetos agora |
| `Espaço` | Analisar a cena |
| `A` | Ligar/desligar a identificação automática |
| `C` | Recalibrar (olhe para a câmera com o rosto neutro) |
| `H` | Leitura das mãos |
| `V` | Voz |
| `R` | Gravar / parar |
| `F` | Foto |
| `Q` / `Esc` | Sair (Python) |

## Ajustes finos

As sensibilidades ficam no objeto `CFG` no topo de [public/app.js](public/app.js) e de [python/visao.py](python/visao.py). Cada valor tem um comentário explicando o que faz. Por exemplo:

```js
yawThreshold: 0.07,   // giro da cabeça para contar como esquerda/direita
emotionMin: 0.3,      // pontuação mínima para sair do "neutro"
stableMs: 450,        // tempo que um novo valor precisa se manter antes de ser anunciado
```

## Estrutura

```text
📁 public/                 site estático
   ├─ index.html          página (cabeçalho, câmera, botões, painel de leituras)
   ├─ style.css           visual e layout responsivo
   ├─ app.js              visão computacional no navegador, desenho, voz, gravação, IA
   └─ hero.js             giroscópio 3D da tela de abertura (Three.js)
📁 api/
   └─ analyze.js          função serverless: valida, limita e pede a análise ao Gemini
📁 lib/
   ├─ provider-gemini.js  chamada ao Gemini (troca de modelo, economia de tokens)
   └─ provider-error.js   erro com mensagem segura para o visitante
📁 python/
   ├─ visao.py            versão desktop (OpenCV + MediaPipe + Gemini)
   └─ requirements.txt
📁 docs/                   imagens do README
dev-server.mjs            servidor local (substitui o Vercel no desenvolvimento)
vercel.json               configuração do deploy e cabeçalhos de segurança
```

Todos os arquivos de código têm comentários explicando cada função, os cálculos de visão computacional e as decisões de segurança e de custo.

---

<div align="center">
<sub>Rosto e mãos: <a href="https://ai.google.dev/edge/mediapipe">MediaPipe</a> · Objetos e cena: <a href="https://ai.google.dev/gemini-api">Gemini</a> · Nenhum vídeo é armazenado</sub>
</div>
