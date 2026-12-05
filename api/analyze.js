/**
 * POST /api/analyze — função serverless do Vercel (também usada pelo dev-server.mjs).
 *
 * Entrada (JSON):
 *   { image: "<JPEG em base64, sem o prefixo data:>",
 *     mode: "objeto" | "cena",
 *     context: { emocao, direcao, cabeca, ... }   // leituras do MediaPipe no navegador }
 *
 * Saída (200):
 *   { fala: string, objetos: [{ nome, detalhe, caixa: {x0,y0,x1,y1} }], provider: "Gemini" }
 *   As caixas vêm em 0–1000, relativas à imagem enviada (já espelhada).
 *
 * Erros: 400 (entrada inválida), 403 (origem), 405 (método), 429 (limite), 5xx (IA).
 *
 * Proteções: limite por IP, tamanho máximo da imagem, validação do base64, origem
 * opcional (ALLOWED_ORIGIN), contexto filtrado por lista branca e resposta saneada.
 * A chamada à IA (Gemini) fica isolada em lib/provider-gemini.js.
 */
import { ProviderError } from "../lib/provider-error.js";
import { analyzeImage, providerName } from "../lib/provider-gemini.js";

const MAX_IMAGE_B64 = 1_500_000; // ~1,1 MB de JPEG
const RATE_WINDOW_MS = 60_000;
const RATE_MAX = Number(process.env.RATE_LIMIT_PER_MINUTE || 8);
const hits = new Map(); // limite por IP (melhor esforço: vale por instância)

// Instruções curtas de propósito: são cobradas (em tokens) a cada chamada.
const RULES = `Não identifique a pessoa nem infira atributos sensíveis. "fala": português do Brasil, falando
com a pessoa ("você"), texto corrido sem markdown (será lido em voz alta).`;

const OBJECTS_SPEC = `"objetos": todos os objetos visíveis, inclusive do fundo, sem a pessoa nem partes do corpo;
do mais destacado ao menos, no máximo 8. "nome": curto e específico (ex.: "caixa de papelão").
"detalhe": até 5 palavras. "caixa": retângulo aproximado, 0 a 1000, origem no topo à esquerda.`;

const PROMPTS = {
  objeto: {
    system: `Webcam espelhada; a pessoa pode estar mostrando um objeto.
${OBJECTS_SPEC}
"fala": 1 frase curta dizendo o que é o objeto mostrado e para que serve; se nada for mostrado, cite os
principais objetos.
${RULES}`,
    question: "Que objetos estou mostrando?",
  },
  cena: {
    system: `Webcam espelhada (esquerda da imagem = esquerda da pessoa), com leituras de um detector facial.
${OBJECTS_SPEC}
"fala": até 2 frases curtas sobre expressão, direção do olhar e algo do ambiente.
${RULES}`,
    question: "O que você vê?",
  },
};

// Formato exigido da resposta (JSON Schema). O Gemini gera JSON que segue este esquema,
// então não é preciso "pedir" o formato no texto do prompt (economiza tokens).
const SCHEMA = {
  type: "object",
  properties: {
    fala: { type: "string" },
    objetos: {
      type: "array",
      maxItems: 8,
      items: {
        type: "object",
        properties: {
          nome: { type: "string" },
          detalhe: { type: "string" },
          caixa: {
            type: "object",
            properties: {
              x0: { type: "integer" },
              y0: { type: "integer" },
              x1: { type: "integer" },
              y1: { type: "integer" },
            },
            required: ["x0", "y0", "x1", "y1"],
            additionalProperties: false,
          },
        },
        required: ["nome", "detalhe", "caixa"],
        additionalProperties: false,
      },
    },
  },
  required: ["fala", "objetos"],
  additionalProperties: false,
};

// Campos de contexto aceitos do navegador → rótulo usado no prompt. Qualquer outro é ignorado.
const CONTEXT_KEYS = {
  emocao: "emoção",
  direcao: "olhando para",
  cabeca: "cabeça",
  olhos: "olhos",
  piscadas: "piscadas",
  rostos: "rostos",
  boca: "boca",
  inclinacao: "inclinação da cabeça (graus)",
  gesto: "gesto da mão",
  objetos: "objetos detectados localmente",
};

/** Responde em JSON, sem cache. */
function send(res, status, body) {
  res.statusCode = status;
  res.setHeader("Content-Type", "application/json; charset=utf-8");
  res.setHeader("Cache-Control", "no-store");
  res.end(JSON.stringify(body));
}

/**
 * Janela deslizante de 1 minuto por IP. Registra a chamada e diz se passou do limite.
 * @param {string} ip
 * @returns {boolean} true se esta chamada deve ser recusada.
 */
function rateLimited(ip) {
  const now = Date.now();
  const recent = (hits.get(ip) || []).filter((t) => now - t < RATE_WINDOW_MS);
  const limited = recent.length >= RATE_MAX;
  if (!limited) recent.push(now);
  hits.set(ip, recent);
  if (hits.size > 5000) hits.clear();
  return limited;
}

/**
 * Transforma as leituras do navegador em uma linha de texto para o prompt.
 * Só aceita campos conhecidos e valores curtos, sem símbolos: o texto vai para a IA,
 * então isso evita que alguém injete instruções pelo contexto.
 * @param {object} context
 * @returns {string} ex.: "emoção: alegre; olhando para: esquerda; piscadas: 12"
 */
function formatContext(context) {
  if (!context || typeof context !== "object") return "indisponível";
  const parts = [];
  for (const [key, label] of Object.entries(CONTEXT_KEYS)) {
    const value = context[key];
    if (typeof value === "number" && Number.isFinite(value)) {
      parts.push(`${label}: ${Math.round(value * 10) / 10}`);
    } else if (typeof value === "string" && value.length > 0) {
      parts.push(`${label}: ${value.replace(/[^\p{L}\p{N} .,%°-]/gu, "").slice(0, 60)}`);
    }
  }
  return parts.join("; ") || "indisponível";
}

/**
 * Saneia a resposta da IA antes de devolver ao navegador: tipos certos, textos curtos,
 * no máximo 8 objetos e caixas dentro de 0–1000 com x0 ≤ x1 e y0 ≤ y1.
 * @param {any} result JSON vindo do provedor.
 * @returns {{fala: string, objetos: Array<{nome: string, detalhe: string, caixa: object}>}}
 */
function clean(result) {
  const clampBox = (v) => Math.min(1000, Math.max(0, Math.round(Number(v) || 0)));
  const objetos = (Array.isArray(result?.objetos) ? result.objetos : [])
    .slice(0, 8)
    .map((o) => {
      const c = o?.caixa || {};
      const [x0, x1] = [clampBox(c.x0), clampBox(c.x1)].sort((a, b) => a - b);
      const [y0, y1] = [clampBox(c.y0), clampBox(c.y1)].sort((a, b) => a - b);
      return {
        nome: String(o?.nome || "").slice(0, 60),
        detalhe: String(o?.detalhe || "").slice(0, 80),
        caixa: { x0, y0, x1, y1 },
      };
    })
    .filter((o) => o.nome);
  return { fala: String(result?.fala || "").slice(0, 600), objetos };
}

/**
 * Handler HTTP (assinatura Node do Vercel). Valida, aplica limites, chama a IA e responde.
 * @param {import("node:http").IncomingMessage & {body?: any}} req
 * @param {import("node:http").ServerResponse} res
 */
export default async function handler(req, res) {
  if (req.method !== "POST") return send(res, 405, { error: "Use POST." });

  const allowed = process.env.ALLOWED_ORIGIN;
  if (allowed && req.headers.origin && req.headers.origin !== allowed) {
    return send(res, 403, { error: "Origem não permitida." });
  }

  const ip =
    String(req.headers["x-forwarded-for"] || "").split(",")[0].trim() || req.socket?.remoteAddress || "desconhecido";
  if (rateLimited(ip)) {
    return send(res, 429, { error: "Muitas análises seguidas. Espere um minuto e tente de novo." });
  }

  let body = req.body;
  if (typeof body === "string") {
    try {
      body = JSON.parse(body);
    } catch {
      return send(res, 400, { error: "JSON inválido." });
    }
  }

  const image = body?.image;
  if (
    typeof image !== "string" ||
    image.length === 0 ||
    image.length > MAX_IMAGE_B64 ||
    !/^[A-Za-z0-9+/]+={0,2}$/.test(image)
  ) {
    return send(res, 400, { error: "Imagem ausente, inválida ou grande demais." });
  }

  const p = PROMPTS[body.mode] || PROMPTS.cena;
  try {
    const result = await analyzeImage({
      system: p.system,
      prompt: `Leituras do detector local (podem ter erro): ${formatContext(body.context)}.\n\n${p.question}`,
      imageBase64: image,
      schema: SCHEMA,
    });
    return send(res, 200, { ...clean(result), provider: providerName });
  } catch (error) {
    if (error instanceof ProviderError) {
      console.error("Falha do provedor de IA:", error.message);
      return send(res, error.status, { error: error.publicMessage });
    }
    console.error("Erro inesperado:", error);
    return send(res, 500, { error: "Erro inesperado no servidor." });
  }
}
