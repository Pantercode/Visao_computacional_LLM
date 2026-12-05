// Erro comum aos provedores de IA: `status` vai para a resposta HTTP e
// `publicMessage` é o texto seguro para mostrar ao visitante.
// `retryable` (definido por quem lança) indica que outro modelo pode dar certo.
export class ProviderError extends Error {
  /**
   * @param {number} status         Código HTTP devolvido ao navegador.
   * @param {string} publicMessage  Mensagem amigável, sem detalhes internos.
   * @param {string} [detail]       Detalhe técnico, só para o log do servidor.
   */
  constructor(status, publicMessage, detail) {
    super(detail || publicMessage);
    this.status = status;
    this.publicMessage = publicMessage;
  }
}
