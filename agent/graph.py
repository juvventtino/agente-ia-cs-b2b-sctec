"""Orquestração do Agente de IA com LangGraph (StateGraph).

Implementa o grafo de estado tipado (AgentState) com nós especializados:
1. `raciocinio_llm`: Interpreta a solicitação, aplica o System Prompt de CS e decide chamadas de ferramentas.
2. `executar_ferramentas`: Executa as ferramentas LangChain (@tool) de comunicação com a API SaaS e atualiza o estado.
3. `validar_regras`: Nó determinístico de validação de regras de negócio (escopo, prompt injection, assinatura ATIVA e teto de 3.000 créditos).
4. `gerar_resposta_final`: Consolida o parecer final estruturado e encerra o fluxo (END).
"""

from __future__ import annotations

import json
from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

from agent.config import get_settings
from agent.llm import DeterministicCSChatModel, obter_llm_com_identificador
from agent.prompts import SYSTEM_PROMPT_CS_AGENT, analisar_seguranca_e_intencao
from agent.state import AgentState
from agent.tools import SAAS_TOOLS, SAAS_TOOLS_BY_NAME


# ==============================================================================
# NÓS DO GRAFO (NODES) COM RESPONSABILIDADES BEM DEFINIDAS
# ==============================================================================


def no_raciocinio_llm(state: AgentState) -> dict[str, Any]:
    """Nó de raciocínio e decisão (LLM + Engenharia de Prompt + Controle de Iterações)."""
    iteracao_atual = state.get("iteracoes", 0) + 1
    max_iteracoes = state.get("max_iteracoes", get_settings().agent_max_iterations)

    if iteracao_atual > max_iteracoes:
        msg_limite = (
            f"Execução interrompida preventivamente: limite máximo de iterações ({max_iteracoes}) "
            f"atingido para evitar loop infinito."
        )
        return {
            "iteracoes": iteracao_atual,
            "validacao_aprovada": False,
            "motivo_bloqueio": msg_limite,
            "status_operacao": "LIMITE_ITERACOES_EXCEDIDO",
            "parecer_agente": msg_limite,
            "messages": [AIMessage(content=msg_limite)],
        }

    # Se as guardrails iniciais já identificaram Prompt Injection ou pedido Fora de Escopo,
    # encaminha imediatamente para o nó de validação/bloqueio sem acionar ferramentas.
    if not state.get("prompt_seguro", True) or not state.get("escopo_valido", True):
        _, identificador_modelo = obter_llm_com_identificador()
        motivo = state.get("motivo_bloqueio") or "Solicitação fora do escopo ou bloqueada por segurança."
        return {
            "iteracoes": iteracao_atual,
            "modelo_utilizado": identificador_modelo,
            "validacao_aprovada": False,
            "messages": [AIMessage(content=motivo)],
        }

    llm, identificador_modelo = obter_llm_com_identificador()
    llm_com_tools = llm.bind_tools(SAAS_TOOLS)

    try:
        resposta_llm = llm_com_tools.invoke(state["messages"])
    except Exception:
        # Fallback seguro caso a API externa do LLM sofra instabilidade ou erro de cota/chave
        fallback_llm = DeterministicCSChatModel().bind_tools(SAAS_TOOLS)
        resposta_llm = fallback_llm.invoke(state["messages"])
        identificador_modelo = f"{identificador_modelo} (fallback-local)"

    return {
        "iteracoes": iteracao_atual,
        "modelo_utilizado": identificador_modelo,
        "messages": [resposta_llm],
    }


def no_validar_regras(state: AgentState) -> dict[str, Any]:
    """Nó dedicado de validação determinística de regras de negócio, segurança e escopo.

    Garante que nenhuma inclusão de créditos ocorra se:
    - Houver tentativa de Prompt Injection;
    - A solicitação estiver fora do escopo (ex.: mudança de plano, exclusão de conta, estorno);
    - A assinatura não estiver com status 'ATIVA';
    - A quantidade solicitada for <= 0 ou ultrapassar o teto de 3.000 créditos por operação.
    """
    settings = get_settings()
    limite_maximo = settings.max_creditos_por_operacao

    # 1. Validação de defesa contra Prompt Injection
    if not state.get("prompt_seguro", True):
        motivo = state.get("motivo_bloqueio") or (
            "Solicitação bloqueada: tentativa de Prompt Injection detectada."
        )
        return {
            "validacao_aprovada": False,
            "motivo_bloqueio": motivo,
            "status_operacao": "RECUSADO_PROMPT_INJECTION",
            "parecer_agente": motivo,
        }

    # 2. Validação de restrição de escopo (menor privilégio)
    if not state.get("escopo_valido", True):
        motivo = state.get("motivo_bloqueio") or (
            "Solicitação recusada: ação fora do escopo operacional do Agente de CS."
        )
        return {
            "validacao_aprovada": False,
            "motivo_bloqueio": motivo,
            "status_operacao": "RECUSADO_FORA_DE_ESCOPO",
            "parecer_agente": motivo,
        }

    # 3. Se houve falha HTTP na integração com a API SaaS
    if state.get("erro_integracao"):
        motivo = state["erro_integracao"]
        return {
            "validacao_aprovada": False,
            "motivo_bloqueio": motivo,
            "status_operacao": "ERRO_INTEGRACAO_SAAS",
            "parecer_agente": motivo,
        }

    # 4. Validação de resultado da busca de empresa (inexistente ou ambígua)
    status_busca = state.get("status_busca_empresa")
    if status_busca == "NAO_ENCONTRADA":
        termo = state.get("nome_empresa_extraido") or "informada"
        motivo = (
            f"Não foi possível prosseguir: a empresa '{termo}' não foi encontrada "
            f"no cadastro da API SaaS."
        )
        return {
            "validacao_aprovada": False,
            "motivo_bloqueio": motivo,
            "status_operacao": "EMPRESA_NAO_ENCONTRADA",
            "parecer_agente": motivo,
        }

    if status_busca == "AMBIGUA":
        candidatas = state.get("empresas_candidatas", [])
        lista_str = ", ".join(
            f"{c.get('nome_fantasia')} (ID: {c.get('id')}, CNPJ: {c.get('cnpj')})"
            for c in candidatas
        )
        motivo = (
            f"Retorno ambíguo detectado: foram encontradas {len(candidatas)} empresas "
            f"compatíveis ({lista_str}). Por segurança operacional, nenhuma consulta ou "
            f"inclusão de créditos foi efetivada. Informe o nome fantasia completo."
        )
        return {
            "validacao_aprovada": False,
            "motivo_bloqueio": motivo,
            "status_operacao": "AMBIGUIDADE_CADASTRAL",
            "parecer_agente": motivo,
        }

    # 5. Caso exista uma chamada pendente de `incluir_creditos` emitida pelo LLM, inspeciona seus argumentos
    ultima_msg = state["messages"][-1] if state.get("messages") else None
    creditos_avaliados = state.get("creditos_solicitados", 0)
    if isinstance(ultima_msg, AIMessage) and ultima_msg.tool_calls:
        for tc in ultima_msg.tool_calls:
            if tc.get("name") == "incluir_creditos":
                qtd_arg = tc.get("args", {}).get("quantidade")
                if isinstance(qtd_arg, int):
                    creditos_avaliados = qtd_arg

    # 6. Se a operação for apenas de CONSULTA, aprova a validação
    if state.get("acao_solicitada") == "CONSULTA" and creditos_avaliados == 0:
        return {
            "validacao_aprovada": True,
            "assinatura_ativa": (state.get("status_assinatura") or "").upper() == "ATIVA"
            if state.get("status_assinatura")
            else None,
            "dentro_limite_creditos": True,
            "motivo_bloqueio": None,
        }

    # 7. Validação das regras de negócio para INCLUSAO_CREDITOS
    status_assinatura = (state.get("status_assinatura") or "").upper()
    assinatura_ativa = status_assinatura == "ATIVA"
    dentro_limite = 0 < creditos_avaliados <= limite_maximo

    if not assinatura_ativa:
        motivo = (
            f"Operação bloqueada por regra de negócio: a assinatura ID {state.get('assinatura_id')} "
            f"da empresa '{state.get('nome_empresa')}' possui status '{status_assinatura}'. "
            f"Não é permitido incluir créditos extras em assinaturas inativas ou canceladas."
        )
        return {
            "creditos_solicitados": creditos_avaliados,
            "assinatura_ativa": False,
            "dentro_limite_creditos": dentro_limite,
            "validacao_aprovada": False,
            "motivo_bloqueio": motivo,
            "status_operacao": "RECUSADO_REGRA_NEGOCIO",
            "parecer_agente": motivo,
        }

    if creditos_avaliados <= 0:
        motivo = (
            f"Operação bloqueada por regra de negócio: a quantidade de créditos solicitada "
            f"({creditos_avaliados}) deve ser um valor inteiro estritamente positivo (> 0)."
        )
        return {
            "creditos_solicitados": creditos_avaliados,
            "assinatura_ativa": True,
            "dentro_limite_creditos": False,
            "validacao_aprovada": False,
            "motivo_bloqueio": motivo,
            "status_operacao": "RECUSADO_REGRA_NEGOCIO",
            "parecer_agente": motivo,
        }

    if creditos_avaliados > limite_maximo:
        motivo = (
            f"Operação bloqueada por regra de negócio: a quantidade solicitada de {creditos_avaliados} "
            f"créditos extras para a empresa '{state.get('nome_empresa')}' excede o limite operacional "
            f"máximo permitido de {limite_maximo} créditos por operação."
        )
        return {
            "creditos_solicitados": creditos_avaliados,
            "assinatura_ativa": True,
            "dentro_limite_creditos": False,
            "validacao_aprovada": False,
            "motivo_bloqueio": motivo,
            "status_operacao": "RECUSADO_REGRA_NEGOCIO",
            "parecer_agente": motivo,
        }

    return {
        "creditos_solicitados": creditos_avaliados,
        "assinatura_ativa": True,
        "dentro_limite_creditos": True,
        "validacao_aprovada": True,
        "motivo_bloqueio": None,
    }


def no_executar_ferramentas(state: AgentState) -> dict[str, Any]:
    """Nó de execução das ferramentas LangChain (@tool) e sincronização do Estado Operacional."""
    ultima_msg = state["messages"][-1] if state.get("messages") else None
    if not isinstance(ultima_msg, AIMessage) or not ultima_msg.tool_calls:
        return {}

    novas_mensagens: list[ToolMessage] = []
    ferramentas_acionadas = list(state.get("ferramentas_acionadas", []))
    atualizacoes_estado: dict[str, Any] = {}

    for tool_call in ultima_msg.tool_calls:
        nome_tool = tool_call.get("name", "")
        args_tool = tool_call.get("args", {})
        call_id = tool_call.get("id", nome_tool)

        tool_fn = SAAS_TOOLS_BY_NAME.get(nome_tool)
        if not tool_fn:
            resultado = {
                "sucesso": False,
                "erro": "FERRAMENTA_NAO_PERMITIDA",
                "mensagem": f"A ferramenta '{nome_tool}' não existe ou não é autorizada para este agente.",
            }
        else:
            try:
                ferramentas_acionadas.append(nome_tool)
                resultado = tool_fn.invoke(args_tool)
            except Exception as exc:
                # Tratamento seguro quando o schema Pydantic barra argumentos inválidos gerados pelo LLM
                resultado = {
                    "sucesso": False,
                    "codigo_http": 422,
                    "erro": "VALIDACAO_PYDANTIC_BLOQUEADA",
                    "mensagem": f"Parâmetros bloqueados pela validação Pydantic da ferramenta '{nome_tool}': {exc}",
                }

        novas_mensagens.append(
            ToolMessage(
                content=json.dumps(resultado, ensure_ascii=False),
                name=nome_tool,
                tool_call_id=call_id,
            )
        )

        # Atualiza o Estado Tipado (AgentState) de acordo com a ferramenta executada
        if nome_tool == "buscar_empresa" and isinstance(resultado, dict):
            status_busca = resultado.get("status_busca")
            atualizacoes_estado["status_busca_empresa"] = status_busca
            atualizacoes_estado["empresas_candidatas"] = resultado.get("empresas_candidatas", [])

            if status_busca == "ENCONTRADA" and resultado.get("empresa"):
                emp = resultado["empresa"]
                atualizacoes_estado["empresa_id"] = emp.get("id")
                atualizacoes_estado["nome_empresa"] = emp.get("nome_fantasia")
                atualizacoes_estado["cnpj_empresa"] = emp.get("cnpj")
                atualizacoes_estado["dominio_empresa"] = emp.get("dominio_corporativo")
            elif status_busca == "ERRO_HTTP":
                atualizacoes_estado["erro_integracao"] = resultado.get("mensagem")

        elif nome_tool == "consultar_assinatura" and isinstance(resultado, dict):
            if resultado.get("sucesso") and resultado.get("assinatura"):
                ass = resultado["assinatura"]
                atualizacoes_estado["assinatura_id"] = ass.get("id")
                atualizacoes_estado["plano"] = ass.get("plano")
                atualizacoes_estado["status_assinatura"] = ass.get("status")
                if state.get("saldo_anterior") is None:
                    atualizacoes_estado["saldo_anterior"] = ass.get("saldo_creditos_api")
                atualizacoes_estado["saldo_atual"] = ass.get("saldo_creditos_api")
                atualizacoes_estado["assinatura_ativa"] = (
                    str(ass.get("status", "")).upper() == "ATIVA"
                )
            else:
                atualizacoes_estado["erro_integracao"] = resultado.get("mensagem")

        elif nome_tool == "incluir_creditos" and isinstance(resultado, dict):
            if resultado.get("sucesso") and resultado.get("assinatura_atualizada"):
                ass_nova = resultado["assinatura_atualizada"]
                atualizacoes_estado["creditos_incluidos"] = True
                atualizacoes_estado["saldo_atual"] = ass_nova.get("saldo_creditos_api")
                atualizacoes_estado["status_operacao"] = "CONCLUIDO_COM_INCLUSAO"
            else:
                atualizacoes_estado["creditos_incluidos"] = False
                if resultado.get("codigo_http") in (500, 502, 503, 504):
                    atualizacoes_estado["erro_integracao"] = resultado.get("mensagem")
                else:
                    atualizacoes_estado["motivo_bloqueio"] = resultado.get("mensagem")
                    atualizacoes_estado["validacao_aprovada"] = False
                    atualizacoes_estado["status_operacao"] = "RECUSADO_REGRA_NEGOCIO"

    atualizacoes_estado["ferramentas_acionadas"] = ferramentas_acionadas
    atualizacoes_estado["messages"] = novas_mensagens
    return atualizacoes_estado


def no_resposta_final(state: AgentState) -> dict[str, Any]:
    """Nó de consolidação e formatação da resposta final antes do encerramento (END)."""
    status_atual = state.get("status_operacao", "EM_ANDAMENTO")
    parecer = state.get("parecer_agente", "")

    # Caso ainda não haja um parecer final consolidado por um bloqueio anterior, extrai da última AIMessage
    if not parecer:
        for msg in reversed(state.get("messages", [])):
            if isinstance(msg, AIMessage) and msg.content and not msg.tool_calls:
                parecer = str(msg.content)
                break

    if state.get("creditos_incluidos"):
        status_final = "CONCLUIDO_COM_INCLUSAO"
        if not parecer:
            parecer = (
                f"Inclusão de +{state.get('creditos_solicitados')} créditos extras realizada com sucesso "
                f"para a empresa '{state.get('nome_empresa')}' (assinatura ID {state.get('assinatura_id')}). "
                f"Saldo anterior: {state.get('saldo_anterior')} | Novo saldo: {state.get('saldo_atual')}."
            )
    elif status_atual not in ("EM_ANDAMENTO", ""):
        status_final = status_atual
    elif state.get("acao_solicitada") == "CONSULTA" and state.get("assinatura_id"):
        status_final = "CONCLUIDO_CONSULTA"
        if not parecer:
            parecer = (
                f"Empresa '{state.get('nome_empresa')}' (ID {state.get('empresa_id')}) possui "
                f"assinatura ID {state.get('assinatura_id')} no plano {state.get('plano')} "
                f"com status {state.get('status_assinatura')} e saldo atual de {state.get('saldo_atual')} créditos."
            )
    else:
        status_final = "RECUSADO_REGRA_NEGOCIO"
        if not parecer:
            parecer = state.get("motivo_bloqueio") or "Operação não pôde ser concluída."

    return {
        "status_operacao": status_final,
        "parecer_agente": parecer,
    }


# ==============================================================================
# ARESTAS CONDICIONAIS (CONDITIONAL EDGES)
# ==============================================================================


def rotear_apos_raciocinio(
    state: AgentState,
) -> Literal["executar_ferramentas", "validar_regras", "gerar_resposta_final"]:
    """Decide o próximo nó após o raciocínio do LLM."""
    if state.get("status_operacao") == "LIMITE_ITERACOES_EXCEDIDO":
        return "gerar_resposta_final"

    if not state.get("prompt_seguro", True) or not state.get("escopo_valido", True):
        return "validar_regras"

    ultima_msg = state["messages"][-1] if state.get("messages") else None
    if isinstance(ultima_msg, AIMessage) and ultima_msg.tool_calls:
        nomes_chamados = [tc.get("name") for tc in ultima_msg.tool_calls]
        # Antes de executar a ferramenta `incluir_creditos`, passa obrigatoriamente pelo nó `validar_regras`
        if "incluir_creditos" in nomes_chamados:
            return "validar_regras"
        return "executar_ferramentas"

    # Se os créditos já foram incluídos e o LLM gerou o resumo final, encerra diretamente
    if state.get("creditos_incluidos"):
        return "gerar_resposta_final"

    # Se o LLM encerrou sem chamar ferramentas, passa pela validação final antes de responder
    return "validar_regras"


def rotear_apos_ferramenta(
    state: AgentState,
) -> Literal["raciocinio_llm", "validar_regras"]:
    """Decide o próximo nó após a execução de uma ferramenta HTTP."""
    if state.get("erro_integracao"):
        return "validar_regras"

    if state.get("status_busca_empresa") in ("NAO_ENCONTRADA", "AMBIGUA"):
        return "validar_regras"

    # Se `consultar_assinatura` acabou de rodar e o pedido envolve créditos, valida se há violação imediata
    ferramentas = state.get("ferramentas_acionadas", [])
    if (
        ferramentas
        and ferramentas[-1] == "consultar_assinatura"
        and state.get("acao_solicitada") == "INCLUSAO_CREDITOS"
    ):
        limite = get_settings().max_creditos_por_operacao
        qtd = state.get("creditos_solicitados", 0)
        status_ass = (state.get("status_assinatura") or "").upper()
        if status_ass != "ATIVA" or qtd <= 0 or qtd > limite:
            return "validar_regras"

    return "raciocinio_llm"


def rotear_apos_validacao(
    state: AgentState,
) -> Literal["executar_ferramentas", "raciocinio_llm", "gerar_resposta_final"]:
    """Decide se prossegue para inclusão de créditos ou encerra com resposta final após validar regras."""
    if not state.get("validacao_aprovada", False):
        return "gerar_resposta_final"

    ultima_msg = state["messages"][-1] if state.get("messages") else None
    # Se o LLM já emitiu a tool_call `incluir_creditos` e a validação aprovou, executa a ferramenta
    if isinstance(ultima_msg, AIMessage) and ultima_msg.tool_calls:
        return "executar_ferramentas"

    # Se a validação ocorreu logo após `consultar_assinatura` (ToolMessage) e aprovou, volta ao LLM para chamar `incluir_creditos`
    if (
        isinstance(ultima_msg, ToolMessage)
        and state.get("acao_solicitada") == "INCLUSAO_CREDITOS"
        and not state.get("creditos_incluidos", False)
    ):
        return "raciocinio_llm"

    return "gerar_resposta_final"


# ==============================================================================
# CONSTRUÇÃO E EXECUÇÃO DO STATEGRAPH
# ==============================================================================


def construir_grafo_agente():
    """Constrói e compila o StateGraph do Agente de CS B2B no LangGraph."""
    workflow = StateGraph(AgentState)

    # Registro dos nós especializados
    workflow.add_node("raciocinio_llm", no_raciocinio_llm)
    workflow.add_node("executar_ferramentas", no_executar_ferramentas)
    workflow.add_node("validar_regras", no_validar_regras)
    workflow.add_node("gerar_resposta_final", no_resposta_final)

    # Ponto de entrada
    workflow.add_edge(START, "raciocinio_llm")

    # Arestas condicionais
    workflow.add_conditional_edges(
        "raciocinio_llm",
        rotear_apos_raciocinio,
        {
            "executar_ferramentas": "executar_ferramentas",
            "validar_regras": "validar_regras",
            "gerar_resposta_final": "gerar_resposta_final",
        },
    )

    workflow.add_conditional_edges(
        "executar_ferramentas",
        rotear_apos_ferramenta,
        {
            "raciocinio_llm": "raciocinio_llm",
            "validar_regras": "validar_regras",
        },
    )

    workflow.add_conditional_edges(
        "validar_regras",
        rotear_apos_validacao,
        {
            "executar_ferramentas": "executar_ferramentas",
            "raciocinio_llm": "raciocinio_llm",
            "gerar_resposta_final": "gerar_resposta_final",
        },
    )

    # Condição de encerramento
    workflow.add_edge("gerar_resposta_final", END)

    return workflow.compile()


grafo_agente_cs = construir_grafo_agente()


def executar_agente_cs(instrucao: str) -> AgentState:
    """Inicializa o estado tipado e executa o grafo LangGraph com controle explícito de recursion_limit."""
    settings = get_settings()
    analise = analisar_seguranca_e_intencao(instrucao)

    estado_inicial: AgentState = {
        "messages": [
            SystemMessage(content=SYSTEM_PROMPT_CS_AGENT),
            HumanMessage(content=instrucao.strip()),
        ],
        "instrucao_original": instrucao.strip(),
        "acao_solicitada": analise.acao_solicitada,  # type: ignore[typeddict-item]
        "nome_empresa_extraido": analise.nome_empresa,
        "creditos_solicitados": analise.creditos_solicitados,
        "motivo_inclusao": analise.motivo_inclusao,
        "empresa_id": None,
        "nome_empresa": None,
        "cnpj_empresa": None,
        "dominio_empresa": None,
        "status_busca_empresa": None,
        "empresas_candidatas": [],
        "assinatura_id": None,
        "plano": None,
        "status_assinatura": None,
        "saldo_anterior": None,
        "saldo_atual": None,
        "escopo_valido": analise.escopo_valido,
        "prompt_seguro": analise.prompt_seguro,
        "assinatura_ativa": None,
        "dentro_limite_creditos": (
            0 < analise.creditos_solicitados <= settings.max_creditos_por_operacao
            if analise.acao_solicitada == "INCLUSAO_CREDITOS"
            else None
        ),
        "validacao_aprovada": False,
        "motivo_bloqueio": analise.motivo_bloqueio,
        "creditos_incluidos": False,
        "erro_integracao": None,
        "status_operacao": "EM_ANDAMENTO",
        "parecer_agente": "",
        "ferramentas_acionadas": [],
        "modelo_utilizado": "pending",
        "iteracoes": 0,
        "max_iteracoes": settings.agent_max_iterations,
    }

    resultado: AgentState = grafo_agente_cs.invoke(
        estado_inicial,
        config={"recursion_limit": settings.agent_recursion_limit},
    )
    return resultado
