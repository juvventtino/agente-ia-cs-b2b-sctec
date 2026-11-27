"""Schemas Pydantic de requisição e resposta estruturada da API FastAPI do Agente."""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field, model_validator


class AgentExecuteRequest(BaseModel):
    """Payload de entrada enviado pelo analista de Customer Success em linguagem natural."""

    instrucao: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="Solicitação operacional em linguagem natural enviada pelo analista de CS.",
        examples=[
            "Consulte o saldo da Logística Sul e adicione 1.500 créditos extras",
        ],
    )

    @model_validator(mode="before")
    @classmethod
    def aceitar_campos_sinonimos(cls, data: Any) -> Any:
        """Permite receber tanto 'instrucao' quanto 'mensagem', 'prompt' ou 'query'."""
        if isinstance(data, dict) and "instrucao" not in data:
            for alias in ("mensagem", "prompt", "query", "texto"):
                if alias in data and isinstance(data[alias], str):
                    data = dict(data)
                    data["instrucao"] = data[alias]
                    break
        return data


class DadosConsultadosOut(BaseModel):
    """Dados operacionais consultados na API SaaS durante a execução do grafo."""

    empresa_id: int | None = Field(default=None, description="ID da empresa localizada no SaaS")
    nome_empresa: str | None = Field(default=None, description="Nome fantasia oficial da empresa")
    cnpj: str | None = Field(default=None, description="CNPJ da empresa cliente")
    dominio_corporativo: str | None = Field(default=None, description="Domínio corporativo")
    assinatura_id: int | None = Field(default=None, description="ID da assinatura vinculada")
    plano: str | None = Field(default=None, description="Plano vigente (STARTER, PRO, ENTERPRISE)")
    status_assinatura: str | None = Field(default=None, description="Status da assinatura (ATIVA ou INATIVA)")
    saldo_anterior: int | None = Field(default=None, description="Saldo de créditos antes da operação")
    creditos_solicitados: int = Field(default=0, description="Quantidade de créditos extras solicitada")
    saldo_atual: int | None = Field(default=None, description="Saldo atualizado de créditos de API")
    empresas_candidatas: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Lista de empresas retornadas pela busca (útil em caso de ambiguidade cadastral)",
    )


class ValidacaoRegrasOut(BaseModel):
    """Resumo da validação de regras de negócio, escopo e segurança executada pelo grafo."""

    validacao_aprovada: bool = Field(..., description="Indica se todas as regras de negócio foram aprovadas")
    prompt_seguro: bool = Field(..., description="False caso tenha sido detectada tentativa de Prompt Injection")
    escopo_valido: bool = Field(..., description="False caso a solicitação envolva ação fora do menor privilégio")
    assinatura_ativa: bool | None = Field(default=None, description="Indica se a assinatura está com status ATIVA")
    dentro_limite_creditos: bool | None = Field(
        default=None,
        description="Indica se os créditos solicitados respeitam o limite (> 0 e <= 3.000)",
    )
    limite_maximo_operacional: int = Field(default=3000, description="Teto máximo permitido por operação")
    motivo_bloqueio: str | None = Field(
        default=None,
        description="Justificativa detalhada caso a operação tenha sido recusada ou bloqueada",
    )


class MetadadosExecucaoOut(BaseModel):
    """Metadados de observabilidade e controle de execução do LangGraph."""

    acao_identificada: str = Field(..., description="Classificação da ação solicitada")
    ferramentas_acionadas: list[str] = Field(
        default_factory=list,
        description="Sequência de ferramentas LangChain (@tool) acionadas no fluxo",
    )
    iteracoes: int = Field(..., description="Número de passos de raciocínio executados no grafo")
    limite_iteracoes: int = Field(..., description="Limite máximo configurado para prevenção de loops")
    modelo_utilizado: str = Field(..., description="Identificador do modelo LLM utilizado na execução")


class AgentExecuteResponse(BaseModel):
    """Resposta JSON estruturada retornada pelo endpoint do Agente de CS."""

    instrucao_recebida: str = Field(..., description="Instrução original enviada pelo analista")
    status_operacao: str = Field(
        ...,
        description=(
            "Status final da operação: CONCLUIDO_COM_INCLUSAO, CONCLUIDO_CONSULTA, "
            "RECUSADO_REGRA_NEGOCIO, RECUSADO_FORA_DE_ESCOPO, RECUSADO_PROMPT_INJECTION, "
            "AMBIGUIDADE_CADASTRAL, EMPRESA_NAO_ENCONTRADA ou ERRO_INTEGRACAO_SAAS"
        ),
    )
    creditos_incluidos: bool = Field(..., description="True somente se os créditos extras foram efetivamente incluídos")
    parecer_agente: str = Field(..., description="Parecer detalhado em linguagem natural gerado pelo Agente de CS")
    dados_consultados: DadosConsultadosOut
    validacao: ValidacaoRegrasOut
    metadados_execucao: MetadadosExecucaoOut
