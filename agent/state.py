"""Definição do Estado Tipado (State) do Agente no LangGraph.

Mantém separação clara entre o histórico de mensagens da conversação (messages)
e os dados operacionais estruturados da execução atual.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


StatusOperacaoType = Literal[
    "EM_ANDAMENTO",
    "CONCLUIDO_COM_INCLUSAO",
    "CONCLUIDO_CONSULTA",
    "RECUSADO_REGRA_NEGOCIO",
    "RECUSADO_FORA_DE_ESCOPO",
    "RECUSADO_PROMPT_INJECTION",
    "AMBIGUIDADE_CADASTRAL",
    "EMPRESA_NAO_ENCONTRADA",
    "ERRO_INTEGRACAO_SAAS",
    "LIMITE_ITERACOES_EXCEDIDO",
]


class AgentState(TypedDict):
    """Estado compartilhado entre os nós do StateGraph (LangGraph)."""

    # 1. Histórico de mensagens (LangChain HumanMessage, AIMessage, ToolMessage, SystemMessage)
    messages: Annotated[list[AnyMessage], add_messages]

    # 2. Dados da solicitação interpretada
    instrucao_original: str
    acao_solicitada: Literal["CONSULTA", "INCLUSAO_CREDITOS", "FORA_DE_ESCOPO", "PROMPT_INJECTION"]
    nome_empresa_extraido: str | None
    creditos_solicitados: int
    motivo_inclusao: str

    # 3. Dados operacionais de empresa e assinatura consultados na API SaaS
    empresa_id: int | None
    nome_empresa: str | None
    cnpj_empresa: str | None
    dominio_empresa: str | None
    status_busca_empresa: str | None
    empresas_candidatas: list[dict[str, Any]]

    assinatura_id: int | None
    plano: str | None
    status_assinatura: str | None
    saldo_anterior: int | None
    saldo_atual: int | None

    # 4. Controle de validação de regras de negócio e segurança
    escopo_valido: bool
    prompt_seguro: bool
    assinatura_ativa: bool | None
    dentro_limite_creditos: bool | None
    validacao_aprovada: bool
    motivo_bloqueio: str | None

    # 5. Resultado e controle de execução do grafo
    creditos_incluidos: bool
    erro_integracao: str | None
    status_operacao: StatusOperacaoType
    parecer_agente: str
    ferramentas_acionadas: list[str]
    modelo_utilizado: str
    iteracoes: int
    max_iteracoes: int
