// Servidor local para testar sem o Vercel: serve /public e a rota /api/analyze.
// Uso: npm run dev   (lê o .env automaticamente, se existir)
import http from "node:http";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import handler from "./api/analyze.js";

const PORT = Number(process.env.PORT || 3000);
const root = path.join(path.dirname(fileURLToPath(import.meta.url)), "public");
const types = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".ico": "image/x-icon",
};

http
  .createServer(async (req, res) => {
    const url = new URL(req.url, `http://localhost:${PORT}`);

    // Rota da IA: lê o corpo inteiro (o Vercel faz isso sozinho em produção) e chama o handler.
    if (url.pathname === "/api/analyze") {
      let raw = "";
      for await (const chunk of req) raw += chunk;
      req.body = raw;
      return handler(req, res);
    }

    // Arquivos estáticos. A checagem impede "../" de sair da pasta public/.
    const file = path.join(root, path.normalize(url.pathname === "/" ? "/index.html" : url.pathname));
    if (!file.startsWith(root)) {
      res.statusCode = 403;
      return res.end();
    }
    try {
      const data = await readFile(file);
      res.setHeader("Content-Type", types[path.extname(file)] || "application/octet-stream");
      res.end(data);
    } catch {
      res.statusCode = 404;
      res.end("Não encontrado");
    }
  })
  .listen(PORT, () => console.log(`Abra http://localhost:${PORT}`));
