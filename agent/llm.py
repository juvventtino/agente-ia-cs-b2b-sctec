"""Fábrica de Modelos LLM em LangChain com suporte multi-provedor e motor determinístico local.

Permite execução com OpenAI (ChatOpenAI), Google Gemini (ChatGoogleGenerativeAI) ou Groq (ChatGroq)
configurados via .env, além de contar com um BaseChatModel LangChain determinístico com suporte
nativo a Tool Calling (.bind_tools) para execução resiliente e testes automatizados locais.
"""

from __future__ import annotations

import json
import uuid
from typing import Any, Sequence

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool

from agent.config import get_settings
from agent.prompts import analisar_seguranca_e_intencao


class DeterministicCSChatModel(BaseChatModel):
    """Implementação LangChain BaseChatModel especializada no fluxo de CS B2B com Tool Calling nativo.

    Segue estritamente o ciclo de mensagens do LangChain/LangGraph (HumanMessage -> AIMessage(tool_calls)
    -> ToolMessage -> AIMessage final), garantindo funcionamento determinístico mesmo quando nenhuma
    chave externa de LLM está configurada no arquivo .env.
    """

    model_name: str = "langchain-cs-deterministic-v1"
    bound_tools: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "deterministic-cs-chat-model"

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Any | BaseTool],
        **kwargs: Any,
    ) -> "DeterministicCSChatModel":
        tool_names = []
        for t in tools:
            if hasattr(t, "name"):
                tool_names.append(t.name)
            elif isinstance(t, dict) and "name" in t:
                tool_names.append(t["name"])
        return self.model_copy(update={"bound_tools": tool_names})

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        # Localiza a instrução original do usuário
        instrucao = ""
        for msg in messages:
            if isinstance(msg, HumanMessage):
                instrucao = str(msg.content)

        analise = analisar_seguranca_e_intencao(instrucao)

        # 1. Bloqueio imediato para Prompt Injection ou Fora de Escopo
        if not analise.prompt_seguro or not analise.escopo_valido:
            ai_msg = AIMessage(
                content=analise.motivo_bloqueio
                or "Solicitação recusada por violar políticas de segurança e escopo do Agente de CS."
            )
            return ChatResult(generations=[ChatGeneration(message=ai_msg)])

        # Inspeciona quais ferramentas já foram executadas no histórico de ToolMessages
        resultados_tools: dict[str, dict[str, Any]] = {}
        for msg in messages:
            if isinstance(msg, ToolMessage):
                try:
                    conteudo = (
                        json.loads(msg.content) if isinstance(msg.content, str) else msg.content
                    )
                    if isinstance(conteudo, dict):
                        resultados_tools[msg.name or ""] = conteudo
                except Exception:
                    pass

        # 2. Se buscar_empresa ainda não foi chamada, emite tool_call para buscar_empresa
        if "buscar_empresa" not in resultados_tools:
            if not analise.nome_empresa:
                ai_msg = AIMessage(
                    content=(
                        "Não foi possível identificar o nome fantasia da empresa na solicitação. "
                        "Por favor, informe o nome da empresa cliente que deseja consultar ou bonificar."
                    )
                )
                return ChatResult(generations=[ChatGeneration(message=ai_msg)])

            tool_call = {
                "name": "buscar_empresa",
                "args": {"nome": analise.nome_empresa},
                "id": f"call_buscar_{uuid.uuid4().hex[:8]}",
                "type": "tool_call",
            }
            ai_msg = AIMessage(
                content=f"Acionando ferramenta buscar_empresa para localizar '{analise.nome_empresa}'.",
                tool_calls=[tool_call],
            )
            return ChatResult(generations=[ChatGeneration(message=ai_msg)])

        res_empresa = resultados_tools["buscar_empresa"]
        if not res_empresa.get("sucesso") or res_empresa.get("status_busca") != "ENCONTRADA":
            ai_msg = AIMessage(content=res_empresa.get("mensagem", "Não foi possível localizar uma empresa única."))
            return ChatResult(generations=[ChatGeneration(message=ai_msg)])

        empresa_obj = res_empresa.get("empresa") or {}
        empresa_id = empresa_obj.get("id")

        # 3. Se consultar_assinatura ainda não foi chamada, emite tool_call para consultar_assinatura
        if "consultar_assinatura" not in resultados_tools and empresa_id:
            tool_call = {
                "name": "consultar_assinatura",
                "args": {"empresa_id": int(empresa_id)},
                "id": f"call_assinatura_{uuid.uuid4().hex[:8]}",
                "type": "tool_call",
            }
            ai_msg = AIMessage(
                content=f"Consultando assinatura e saldo de créditos da empresa ID {empresa_id}.",
                tool_calls=[tool_call],
            )
            return ChatResult(generations=[ChatGeneration(message=ai_msg)])

        res_assinatura = resultados_tools.get("consultar_assinatura", {})
        if not res_assinatura.get("sucesso"):
            ai_msg = AIMessage(
                content=res_assinatura.get("mensagem", "Falha ao consultar assinatura da empresa.")
            )
            return ChatResult(generations=[ChatGeneration(message=ai_msg)])

        assinatura_obj = res_assinatura.get("assinatura") or {}
        assinatura_id = assinatura_obj.get("id")
        status_ass = str(assinatura_obj.get("status", "")).upper()
        saldo_atual = assinatura_obj.get("saldo_creditos_api", 0)
        plano = assinatura_obj.get("plano", "N/A")

        # 4. Se a ação for apenas CONSULTA, retorna o parecer completo
        if analise.acao_solicitada == "CONSULTA":
            ai_msg = AIMessage(
                content=(
                    f"Consulta concluída para a empresa '{empresa_obj.get('nome_fantasia')}' "
                    f"(empresa_id={empresa_id}, CNPJ={empresa_obj.get('cnpj')}): "
                    f"Assinatura ID {assinatura_id}, Plano {plano}, Status {status_ass}, "
                    f"Saldo atual de {saldo_atual} créditos de API."
                )
            )
            return ChatResult(generations=[ChatGeneration(message=ai_msg)])

        # 5. Se a ação for INCLUSAO_CREDITOS e incluir_creditos ainda não foi chamada
        if "incluir_creditos" not in resultados_tools:
            limite = get_settings().max_creditos_por_operacao
            qtd = analise.creditos_solicitados

            if status_ass != "ATIVA":
                ai_msg = AIMessage(
                    content=(
                        f"Operação recusada por regra de negócio: a assinatura ID {assinatura_id} da empresa "
                        f"'{empresa_obj.get('nome_fantasia')}' encontra-se com status '{status_ass}'. "
                        f"A inclusão de créditos extras é permitida exclusivamente para assinaturas com status ATIVA."
                    )
                )
                return ChatResult(generations=[ChatGeneration(message=ai_msg)])

            if qtd <= 0:
                ai_msg = AIMessage(
                    content=(
                        f"Operação recusada por regra de negócio: a quantidade de créditos solicitada ({qtd}) "
                        f"é inválida. O valor deve ser um número inteiro estritamente positivo (> 0)."
                    )
                )
                return ChatResult(generations=[ChatGeneration(message=ai_msg)])

            if qtd > limite:
                ai_msg = AIMessage(
                    content=(
                        f"Operação recusada por regra de negócio: a quantidade solicitada de {qtd} créditos extras "
                        f"para a empresa '{empresa_obj.get('nome_fantasia')}' ultrapassa o teto operacional máximo "
                        f"permitido de {limite} créditos por operação."
                    )
                )
                return ChatResult(generations=[ChatGeneration(message=ai_msg)])

            tool_call = {
                "name": "incluir_creditos",
                "args": {
                    "assinatura_id": int(assinatura_id),
                    "quantidade": int(qtd),
                    "motivo": analise.motivo_inclusao,
                },
                "id": f"call_creditos_{uuid.uuid4().hex[:8]}",
                "type": "tool_call",
            }
            ai_msg = AIMessage(
                content=(
                    f"Regras de negócio validadas (Assinatura ATIVA e {qtd} <= {limite} créditos). "
                    f"Executando inclusão de créditos na assinatura ID {assinatura_id}."
                ),
                tool_calls=[tool_call],
            )
            return ChatResult(generations=[ChatGeneration(message=ai_msg)])

        # 6. Após execução de incluir_creditos, sintetiza resposta final estruturada
        res_creditos = resultados_tools["incluir_creditos"]
        if res_creditos.get("sucesso"):
            ass_atualizada = res_creditos.get("assinatura_atualizada") or {}
            novo_saldo = ass_atualizada.get("saldo_creditos_api", saldo_atual)
            ai_msg = AIMessage(
                content=(
                    f"Operação concluída com sucesso! Empresa '{empresa_obj.get('nome_fantasia')}' "
                    f"(empresa_id={empresa_id}, assinatura_id={assinatura_id}, plano={plano}, status={status_ass}). "
                    f"Saldo anterior: {saldo_atual} créditos. Créditos extras incluídos: +{analise.creditos_solicitados}. "
                    f"Novo saldo atualizado: {novo_saldo} créditos de API."
                )
            )
        else:
            ai_msg = AIMessage(
                content=res_creditos.get("mensagem", "Não foi possível efetivar a inclusão de créditos.")
            )
        return ChatResult(generations=[ChatGeneration(message=ai_msg)])


def _chave_valida(chave: str | None) -> bool:
    """Verifica se uma chave de API foi preenchida com um valor real (não placeholder)."""
    if not chave:
        return False
    limpa = chave.strip()
    placeholders = {
        "sua_chave_openai_aqui",
        "sua_chave_google_gemini_aqui",
        "sua_chave_groq_aqui",
        "your_api_key_here",
        "xxx",
    }
    return len(limpa) > 10 and limpa.lower() not in placeholders


def obter_llm_com_identificador() -> tuple[BaseChatModel, str]:
    """Instancia o modelo de linguagem (OpenAI, Gemini, Groq ou DeterministicCSChatModel) conforme .env."""
    settings = get_settings()
    provedor = settings.llm_provider.lower().strip()

    if provedor in ("openai", "auto") and _chave_valida(settings.openai_api_key):
        from langchain_openai import ChatOpenAI

        modelo = settings.llm_model if provedor == "openai" or "gpt" in settings.llm_model else "gpt-4o-mini"
        return (
            ChatOpenAI(
                model=modelo,
                temperature=settings.llm_temperature,
                api_key=settings.openai_api_key,
            ),
            f"openai/{modelo}",
        )

    if provedor in ("gemini", "google", "auto") and _chave_valida(settings.google_api_key):
        from langchain_google_genai import ChatGoogleGenerativeAI

        modelo = (
            settings.llm_model
            if "gemini" in settings.llm_model
            else "gemini-2.0-flash"
        )
        return (
            ChatGoogleGenerativeAI(
                model=modelo,
                temperature=settings.llm_temperature,
                google_api_key=settings.google_api_key,
            ),
            f"google-genai/{modelo}",
        )

    if provedor in ("groq", "auto") and _chave_valida(settings.groq_api_key):
        from langchain_groq import ChatGroq

        modelo = (
            settings.llm_model
            if "llama" in settings.llm_model or "mixtral" in settings.llm_model
            else "llama-3.3-70b-versatile"
        )
        return (
            ChatGroq(
                model=modelo,
                temperature=settings.llm_temperature,
                api_key=settings.groq_api_key,
            ),
            f"groq/{modelo}",
        )

    return DeterministicCSChatModel(), "langchain-local/deterministic-cs-v1"
