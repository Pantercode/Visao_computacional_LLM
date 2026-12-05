// Provedor de IA: Gemini (Google), via API REST generateContent.
// Para trocar de provedor no futuro, crie outro arquivo com a mesma assinatura:
// analyzeImage({ system, prompt, imageBase64, schema, mimeType }) -> objeto JSON que segue `schema`
import { ProviderError } from "./provider-error.js";

// Ordem de tentativa: se um modelo estiver sobrecarregado (503/429) ou lento, tenta o próximo.
// Flash-Lite primeiro: ~2 s por resposta, ideal para identificação ao vivo.
const MODELS = (process.env.GEMINI_MODEL || "gemini-3.5-flash-lite,gemini-3.6-flash,gemini-3.8-flash")
  .split(",")
  .map((m) => m.trim())
  .filter(Boolean);
const endpoint = (model) => `https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent`;

export const providerName = "Gemini";

/**
 * Analisa uma imagem com o Gemini e devolve o JSON da resposta.
 * Tenta cada modelo de MODELS em ordem; só passa ao próximo em erros temporários
 * (rede, timeout, 503, 429, 404). Erros definitivos (chave inválida, imagem recusada) sobem na hora.
 *
 * @param {object} args
 * @param {string} args.system       Instrução de sistema (papel e regras).
 * @param {string} args.prompt       Pergunta + contexto do detector local.
 * @param {string} args.imageBase64  JPEG em base64, sem prefixo data:.
 * @param {object} args.schema       JSON Schema que a resposta deve seguir.
 * @param {string} [args.mimeType]   Padrão "image/jpeg".
 * @returns {Promise<object>} Objeto que segue `schema`.
 * @throws {ProviderError}
 */
export async function analyzeImage(args) {
  let lastError;
  for (const model of MODELS) {
    try {
      return await callModel(model, args);
    } catch (error) {
      lastError = error;
      if (!(error instanceof ProviderError) || !error.retryable) throw error;
      console.warn(`Gemini ${model} indisponível, tentando o próximo:`, error.message);
    }
  }
  throw lastError;
}

/**
 * Uma chamada a um modelo específico. Marca `error.retryable = true` quando vale tentar outro modelo.
 * Respostas bloqueadas por segurança viram uma `fala` educada, sem objetos (não é erro).
 * Registra no log o consumo de tokens (usageMetadata) de cada chamada.
 */
async function callModel(model, { system, prompt, imageBase64, schema, mimeType = "image/jpeg" }) {
  // trim(): uma quebra de linha colada junto com a chave deixaria o cabeçalho HTTP inválido.
  const apiKey = process.env.GEMINI_API_KEY?.trim();
  if (!apiKey) throw new ProviderError(500, "O servidor está sem uma chave de API válida.", "GEMINI_API_KEY ausente");

  const body = {
    systemInstruction: { parts: [{ text: system }] },
    contents: [
      {
        role: "user",
        parts: [{ inlineData: { mimeType, data: imageBase64 } }, { text: prompt }],
      },
    ],
    // Economia de tokens: resposta curta, raciocínio mínimo e imagem em resolução média.
    generationConfig: {
      responseMimeType: "application/json",
      responseJsonSchema: schema,
      maxOutputTokens: Number(process.env.GEMINI_MAX_OUTPUT_TOKENS || 600),
      thinkingConfig: { thinkingLevel: process.env.GEMINI_THINKING || "MINIMAL" },
      mediaResolution: process.env.GEMINI_MEDIA_RESOLUTION || "MEDIA_RESOLUTION_MEDIUM",
    },
  };

  let res;
  try {
    res = await fetch(endpoint(model), {
      method: "POST",
      headers: { "Content-Type": "application/json", "x-goog-api-key": apiKey },
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(12_000),
    });
  } catch (error) {
    const e = new ProviderError(502, "Falha ao falar com a IA. Tente de novo.", `${model} rede: ${error.message}`);
    e.retryable = true;
    throw e;
  }

  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = `${model} ${res.status} ${data?.error?.status || ""}: ${data?.error?.message || ""}`;
    if (res.status === 503 || res.status === 429 || res.status === 404) {
      const e = new ProviderError(
        res.status === 404 ? 502 : res.status,
        "A IA está ocupada agora. Tente em alguns segundos.",
        detail,
      );
      e.retryable = true;
      throw e;
    }
    if (res.status === 400 && /api key|API_KEY/i.test(detail)) {
      throw new ProviderError(500, "O servidor está sem uma chave de API válida.", detail);
    }
    if (res.status === 401 || res.status === 403) {
      throw new ProviderError(500, "O servidor está sem uma chave de API válida.", detail);
    }
    if (res.status === 400) throw new ProviderError(400, "A IA não aceitou esta imagem.", detail);
    throw new ProviderError(502, "Falha ao falar com a IA. Tente de novo.", detail);
  }

  const candidate = data.candidates?.[0];
  if (data.promptFeedback?.blockReason || !candidate || /SAFETY|BLOCKLIST|PROHIBITED|SPII/.test(candidate.finishReason || "")) {
    return { fala: "A IA preferiu não comentar esta imagem. Tente outro enquadramento.", objetos: [] };
  }

  const usage = data.usageMetadata;
  if (usage) {
    console.log(
      `Gemini ${model}: entrada ${usage.promptTokenCount ?? "?"}, saída ${usage.candidatesTokenCount ?? "?"}, ` +
        `raciocínio ${usage.thoughtsTokenCount ?? 0}, total ${usage.totalTokenCount ?? "?"} tokens`,
    );
  }
  if (candidate.finishReason === "MAX_TOKENS") {
    throw new ProviderError(502, "A resposta da IA ficou longa demais. Tente de novo.", `${model} MAX_TOKENS`);
  }

  const text = (candidate.content?.parts || [])
    .filter((p) => typeof p.text === "string" && !p.thought)
    .map((p) => p.text)
    .join("");
  try {
    return JSON.parse(text);
  } catch {
    throw new ProviderError(502, "A IA respondeu num formato inesperado. Tente de novo.", text.slice(0, 200));
  }
}
