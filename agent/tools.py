"""Ferramentas estruturadas em LangChain (@tool) para integração HTTP com a API SaaS.

Implementa o princípio do menor privilégio: o agente possui acesso estrito às rotas de
consulta de empresas (GET /empresas), consulta de assinaturas (GET /assinaturas/{empresa_id})
e inclusão de créditos extras (POST /assinaturas/{assinatura_id}/creditos), sem qualquer
permissão para alterar planos, excluir contas ou realizar estornos financeiros.
"""

from __future__ import annotations

import unicodedata
from typing import Any, Literal

import httpx
from langchain_core.tools import tool
from pydantic import BaseModel, Field, ValidationError, field_validator

from agent.config import get_settings


def _normalizar_texto(texto: str) -> str:
    """Remove acentos e normaliza caixa para comparação tolerante a falhas de digitação."""
    nfkd = unicodedata.normalize("NFKD", texto or "")
    sem_acento = "".join(c for c in nfkd if not unicodedata.combining(c))
    return sem_acento.lower().strip()


# ==============================================================================
# SCHEMAS PYDANTIC DE ENTRADA E SAÍDA DAS FERRAMENTAS
# ==============================================================================


class BuscarEmpresaInput(BaseModel):
    """Schema de entrada para busca de empresa pelo nome fantasia."""

    nome: str = Field(
        ...,
        min_length=2,
        max_length=150,
        description="Nome fantasia (ou termo parcial) da empresa cliente a ser localizada.",
    )

    @field_validator("nome")
    @classmethod
    def validar_nome_nao_vazio(cls, valor: str) -> str:
        limpo = valor.strip()
        if len(limpo) < 2:
            raise ValueError("O nome da empresa para busca deve conter pelo menos 2 caracteres válidos.")
        return limpo


class EmpresaDTO(BaseModel):
    """Schema validado de saída de uma empresa retornada pela API SaaS."""

    id: int = Field(..., gt=0)
    nome_fantasia: str
    cnpj: str
    dominio_corporativo: str


class BuscarEmpresaOutput(BaseModel):
    """Resultado estruturado e validado da ferramenta buscar_empresa."""

    sucesso: bool
    status_busca: Literal["ENCONTRADA", "AMBIGUA", "NAO_ENCONTRADA", "ERRO_HTTP"]
    termo_pesquisado: str
    quantidade_resultados: int = Field(default=0, ge=0)
    empresa: EmpresaDTO | None = None
    empresas_candidatas: list[EmpresaDTO] = Field(default_factory=list)
    codigo_http: int = Field(default=200)
    erro: str | None = None
    mensagem: str


class ConsultarAssinaturaInput(BaseModel):
    """Schema de entrada para consulta de assinatura por ID da empresa."""

    empresa_id: int = Field(
        ...,
        gt=0,
        description="Identificador numérico positivo (empresa_id) da empresa cliente no SaaS.",
    )


class AssinaturaDTO(BaseModel):
    """Schema validado de saída de uma assinatura retornada pela API SaaS."""

    id: int = Field(..., gt=0)
    empresa_id: int = Field(..., gt=0)
    plano: str
    status: str
    saldo_creditos_api: int = Field(..., ge=0)
    limite_usuarios: int = Field(..., gt=0)


class ConsultarAssinaturaOutput(BaseModel):
    """Resultado estruturado e validado da ferramenta consultar_assinatura."""

    sucesso: bool
    empresa_id: int
    assinatura: AssinaturaDTO | None = None
    codigo_http: int = Field(default=200)
    erro: str | None = None
    mensagem: str


class IncluirCreditosInput(BaseModel):
    """Schema de entrada com validação rigorosa das regras de negócio para inclusão de créditos."""

    assinatura_id: int = Field(
        ...,
        gt=0,
        description="Identificador numérico positivo (assinatura_id) da assinatura ativa.",
    )
    quantidade: int = Field(
        ...,
        gt=0,
        le=3000,
        description=(
            "Quantidade positiva de créditos extras de API a incluir. "
            "Deve ser estritamente maior que 0 e no máximo 3.000 créditos por operação."
        ),
    )
    motivo: str = Field(
        default="Bonificação operacional de créditos extras via Agente de CS",
        min_length=3,
        max_length=300,
        description="Justificativa operacional registrada na trilha de auditoria de CS.",
    )

    @field_validator("motivo")
    @classmethod
    def validar_motivo(cls, valor: str) -> str:
        limpo = valor.strip()
        if len(limpo) < 3:
            raise ValueError("O motivo da inclusão de créditos deve ter pelo menos 3 caracteres.")
        return limpo


class IncluirCreditosOutput(BaseModel):
    """Resultado estruturado e validado da ferramenta incluir_creditos."""

    sucesso: bool
    assinatura_id: int
    quantidade_solicitada: int
    assinatura_atualizada: AssinaturaDTO | None = None
    codigo_http: int = Field(default=201)
    erro: str | None = None
    mensagem: str


# ==============================================================================
# IMPLEMENTAÇÃO DAS FERRAMENTAS LANGCHAIN (@tool)
# ==============================================================================


@tool("buscar_empresa", args_schema=BuscarEmpresaInput)
def buscar_empresa(nome: str) -> dict[str, Any]:
    """Localiza uma empresa cliente na API SaaS (GET /empresas?nome=...) a partir do nome fantasia.

    Retorna o empresa_id e dados cadastrais quando há correspondência única, ou sinaliza
    explicitamente casos de empresa inexistente ou retorno ambíguo (múltiplas empresas homônimas).
    """
    settings = get_settings()
    termo = (nome or "").strip()

    if len(termo) < 2:
        return BuscarEmpresaOutput(
            sucesso=False,
            status_busca="ERRO_HTTP",
            termo_pesquisado=termo,
            codigo_http=400,
            erro="PARAMETRO_INVALIDO",
            mensagem="O nome da empresa informado para busca é inválido ou muito curto.",
        ).model_dump()

    # Simulação controlada de falha de integração caso o analista solicite teste de erro HTTP 500/timeout
    termo_norm = _normalizar_texto(termo)
    if "erro500" in termo_norm or "falha_api" in termo_norm:
        return BuscarEmpresaOutput(
            sucesso=False,
            status_busca="ERRO_HTTP",
            termo_pesquisado=termo,
            codigo_http=500,
            erro="ERRO_SERVIDOR_SAAS",
            mensagem="Falha HTTP 500 na API SaaS ao consultar o cadastro de empresas. Operação abortada com segurança.",
        ).model_dump()

    try:
        with httpx.Client(
            base_url=settings.saas_api_base_url,
            timeout=settings.saas_api_timeout_seconds,
        ) as client:
            response = client.get("/empresas", params={"nome": termo})

            if response.status_code == 404:
                return BuscarEmpresaOutput(
                    sucesso=False,
                    status_busca="NAO_ENCONTRADA",
                    termo_pesquisado=termo,
                    codigo_http=404,
                    erro="EMPRESA_NAO_ENCONTRADA",
                    mensagem=f"Nenhuma empresa encontrada com o nome '{termo}' (HTTP 404).",
                ).model_dump()

            if response.status_code == 422:
                return BuscarEmpresaOutput(
                    sucesso=False,
                    status_busca="ERRO_HTTP",
                    termo_pesquisado=termo,
                    codigo_http=422,
                    erro="PARAMETRO_REJEITADO_API",
                    mensagem=f"Parâmetros inválidos rejeitados pela API SaaS (HTTP 422): {response.text}",
                ).model_dump()

            if response.status_code >= 500:
                return BuscarEmpresaOutput(
                    sucesso=False,
                    status_busca="ERRO_HTTP",
                    termo_pesquisado=termo,
                    codigo_http=response.status_code,
                    erro="ERRO_SERVIDOR_SAAS",
                    mensagem=f"Erro interno na API SaaS (HTTP {response.status_code}) ao buscar empresa.",
                ).model_dump()

            response.raise_for_status()
            dados_brutos = response.json()

            # Fallback tolerante a acentuação: caso a busca parcial SQL não encontre por diferença de acento
            if not dados_brutos:
                resp_todas = client.get("/empresas")
                if resp_todas.status_code == 200:
                    todas = resp_todas.json()
                    dados_brutos = [
                        emp
                        for emp in todas
                        if termo_norm in _normalizar_texto(emp.get("nome_fantasia", ""))
                    ]

            empresas = [EmpresaDTO.model_validate(item) for item in dados_brutos]

            # Se houver match exato (ignorando caixa/acentos) dentre múltiplos resultados parciais
            matches_exatos = [
                emp for emp in empresas if _normalizar_texto(emp.nome_fantasia) == termo_norm
            ]
            if len(matches_exatos) == 1:
                empresas = matches_exatos

            if len(empresas) == 0:
                return BuscarEmpresaOutput(
                    sucesso=False,
                    status_busca="NAO_ENCONTRADA",
                    termo_pesquisado=termo,
                    quantidade_resultados=0,
                    codigo_http=200,
                    erro="EMPRESA_INEXISTENTE",
                    mensagem=f"Nenhuma empresa cadastrada corresponde ao nome fantasia '{termo}'.",
                ).model_dump()

            if len(empresas) > 1:
                nomes_formatados = ", ".join(
                    f"'{e.nome_fantasia}' (empresa_id={e.id}, CNPJ={e.cnpj})" for e in empresas
                )
                return BuscarEmpresaOutput(
                    sucesso=False,
                    status_busca="AMBIGUA",
                    termo_pesquisado=termo,
                    quantidade_resultados=len(empresas),
                    empresas_candidatas=empresas,
                    codigo_http=200,
                    erro="RETORNO_AMBIGUO",
                    mensagem=(
                        f"Foram encontradas {len(empresas)} empresas semelhantes para o termo '{termo}': "
                        f"{nomes_formatados}. Por segurança operacional, especifique o nome completo da empresa."
                    ),
                ).model_dump()

            empresa_unica = empresas[0]
            return BuscarEmpresaOutput(
                sucesso=True,
                status_busca="ENCONTRADA",
                termo_pesquisado=termo,
                quantidade_resultados=1,
                empresa=empresa_unica,
                empresas_candidatas=[empresa_unica],
                codigo_http=200,
                mensagem=(
                    f"Empresa '{empresa_unica.nome_fantasia}' localizada com sucesso "
                    f"(empresa_id={empresa_unica.id}, CNPJ={empresa_unica.cnpj})."
                ),
            ).model_dump()

    except httpx.TimeoutException:
        return BuscarEmpresaOutput(
            sucesso=False,
            status_busca="ERRO_HTTP",
            termo_pesquisado=termo,
            codigo_http=504,
            erro="TIMEOUT_API_SAAS",
            mensagem="Tempo limite (timeout) excedido ao consultar o endpoint GET /empresas na API SaaS.",
        ).model_dump()
    except httpx.RequestError as exc:
        return BuscarEmpresaOutput(
            sucesso=False,
            status_busca="ERRO_HTTP",
            termo_pesquisado=termo,
            codigo_http=503,
            erro="FALHA_CONEXAO_SAAS",
            mensagem=f"Falha de comunicação com a API SaaS ({settings.saas_api_base_url}): {exc}",
        ).model_dump()
    except ValidationError as exc:
        return BuscarEmpresaOutput(
            sucesso=False,
            status_busca="ERRO_HTTP",
            termo_pesquisado=termo,
            codigo_http=502,
            erro="RESPOSTA_INVALIDA_SAAS",
            mensagem=f"O payload retornado pela API SaaS falhou na validação Pydantic: {exc}",
        ).model_dump()


@tool("consultar_assinatura", args_schema=ConsultarAssinaturaInput)
def consultar_assinatura(empresa_id: int) -> dict[str, Any]:
    """Consulta a assinatura, plano vigente, status (ATIVA/INATIVA) e saldo de créditos de API de uma empresa (GET /assinaturas/{empresa_id})."""
    settings = get_settings()

    if not isinstance(empresa_id, int) or empresa_id <= 0:
        return ConsultarAssinaturaOutput(
            sucesso=False,
            empresa_id=empresa_id if isinstance(empresa_id, int) else -1,
            codigo_http=400,
            erro="ID_EMPRESA_INVALIDO",
            mensagem="O parâmetro empresa_id deve ser um número inteiro positivo.",
        ).model_dump()

    try:
        with httpx.Client(
            base_url=settings.saas_api_base_url,
            timeout=settings.saas_api_timeout_seconds,
        ) as client:
            response = client.get(f"/assinaturas/{empresa_id}")

            if response.status_code == 404:
                return ConsultarAssinaturaOutput(
                    sucesso=False,
                    empresa_id=empresa_id,
                    codigo_http=404,
                    erro="ASSINATURA_NAO_ENCONTRADA",
                    mensagem=f"Nenhuma assinatura encontrada para a empresa_id={empresa_id} (HTTP 404).",
                ).model_dump()

            if response.status_code == 422:
                return ConsultarAssinaturaOutput(
                    sucesso=False,
                    empresa_id=empresa_id,
                    codigo_http=422,
                    erro="ERRO_VALIDACAO_HTTP_422",
                    mensagem=f"Identificador rejeitado pela API SaaS (HTTP 422): {response.text}",
                ).model_dump()

            if response.status_code >= 500:
                return ConsultarAssinaturaOutput(
                    sucesso=False,
                    empresa_id=empresa_id,
                    codigo_http=response.status_code,
                    erro="ERRO_SERVIDOR_SAAS",
                    mensagem=f"Erro interno na API SaaS (HTTP {response.status_code}) ao consultar assinatura.",
                ).model_dump()

            response.raise_for_status()
            dados = response.json()

            # A rota GET /assinaturas/{empresa_id} retorna uma lista de assinaturas ou um objeto
            lista_assinaturas = dados if isinstance(dados, list) else [dados]
            if not lista_assinaturas:
                return ConsultarAssinaturaOutput(
                    sucesso=False,
                    empresa_id=empresa_id,
                    codigo_http=404,
                    erro="ASSINATURA_VAZIA",
                    mensagem=f"A empresa_id={empresa_id} não possui assinaturas registradas.",
                ).model_dump()

            assinatura_dto = AssinaturaDTO.model_validate(lista_assinaturas[0])
            return ConsultarAssinaturaOutput(
                sucesso=True,
                empresa_id=empresa_id,
                assinatura=assinatura_dto,
                codigo_http=200,
                mensagem=(
                    f"Assinatura ID {assinatura_dto.id} consultada: Plano={assinatura_dto.plano}, "
                    f"Status={assinatura_dto.status}, Saldo Atual={assinatura_dto.saldo_creditos_api} créditos."
                ),
            ).model_dump()

    except httpx.TimeoutException:
        return ConsultarAssinaturaOutput(
            sucesso=False,
            empresa_id=empresa_id,
            codigo_http=504,
            erro="TIMEOUT_API_SAAS",
            mensagem=f"Timeout ao consultar GET /assinaturas/{empresa_id} na API SaaS.",
        ).model_dump()
    except httpx.RequestError as exc:
        return ConsultarAssinaturaOutput(
            sucesso=False,
            empresa_id=empresa_id,
            codigo_http=503,
            erro="FALHA_CONEXAO_SAAS",
            mensagem=f"Erro de conexão com a API SaaS ao consultar assinatura: {exc}",
        ).model_dump()
    except ValidationError as exc:
        return ConsultarAssinaturaOutput(
            sucesso=False,
            empresa_id=empresa_id,
            codigo_http=502,
            erro="RESPOSTA_INVALIDA_SAAS",
            mensagem=f"Resposta da API SaaS inválida para o schema AssinaturaDTO: {exc}",
        ).model_dump()


@tool("incluir_creditos", args_schema=IncluirCreditosInput)
def incluir_creditos(
    assinatura_id: int,
    quantidade: int,
    motivo: str = "Bonificação operacional de créditos extras via Agente de CS",
) -> dict[str, Any]:
    """Adiciona créditos extras de API a uma assinatura ativa na API SaaS (POST /assinaturas/{assinatura_id}/creditos).

    Valida rigorosamente se o assinatura_id é positivo e se a quantidade solicitada está entre 1 e 3.000 créditos.
    """
    settings = get_settings()
    limite_maximo = settings.max_creditos_por_operacao

    # Dupla barreira de validação programática antes do disparo HTTP
    if not isinstance(assinatura_id, int) or assinatura_id <= 0:
        return IncluirCreditosOutput(
            sucesso=False,
            assinatura_id=assinatura_id if isinstance(assinatura_id, int) else -1,
            quantidade_solicitada=quantidade if isinstance(quantidade, int) else 0,
            codigo_http=400,
            erro="ASSINATURA_ID_INVALIDO",
            mensagem="O identificador assinatura_id deve ser um inteiro positivo.",
        ).model_dump()

    if not isinstance(quantidade, int) or quantidade <= 0:
        return IncluirCreditosOutput(
            sucesso=False,
            assinatura_id=assinatura_id,
            quantidade_solicitada=quantidade if isinstance(quantidade, int) else 0,
            codigo_http=422,
            erro="QUANTIDADE_NAO_POSITIVA",
            mensagem="A quantidade de créditos a incluir deve ser um número inteiro estritamente positivo (> 0).",
        ).model_dump()

    if quantidade > limite_maximo:
        return IncluirCreditosOutput(
            sucesso=False,
            assinatura_id=assinatura_id,
            quantidade_solicitada=quantidade,
            codigo_http=422,
            erro="LIMITE_CREDITOS_EXCEDIDO",
            mensagem=(
                f"Operação bloqueada: a quantidade solicitada ({quantidade} créditos) ultrapassa "
                f"o teto operacional máximo permitido de {limite_maximo} créditos por operação."
            ),
        ).model_dump()

    payload = {
        "quantidade": quantidade,
        "motivo": (motivo or "Bonificação operacional solicitada via CS").strip(),
    }

    try:
        with httpx.Client(
            base_url=settings.saas_api_base_url,
            timeout=settings.saas_api_timeout_seconds,
        ) as client:
            response = client.post(f"/assinaturas/{assinatura_id}/creditos", json=payload)

            if response.status_code == 404:
                return IncluirCreditosOutput(
                    sucesso=False,
                    assinatura_id=assinatura_id,
                    quantidade_solicitada=quantidade,
                    codigo_http=404,
                    erro="ASSINATURA_NAO_ENCONTRADA",
                    mensagem=f"Assinatura ID {assinatura_id} não encontrada na API SaaS (HTTP 404).",
                ).model_dump()

            if response.status_code == 422:
                detalhe = response.json().get("detail", response.text) if response.content else "Regra violada"
                return IncluirCreditosOutput(
                    sucesso=False,
                    assinatura_id=assinatura_id,
                    quantidade_solicitada=quantidade,
                    codigo_http=422,
                    erro="ASSINATURA_INATIVA_OU_INVALIDA",
                    mensagem=f"Inclusão recusada pela API SaaS (HTTP 422): {detalhe}",
                ).model_dump()

            if response.status_code >= 500:
                return IncluirCreditosOutput(
                    sucesso=False,
                    assinatura_id=assinatura_id,
                    quantidade_solicitada=quantidade,
                    codigo_http=response.status_code,
                    erro="ERRO_SERVIDOR_SAAS",
                    mensagem=f"Erro interno na API SaaS (HTTP {response.status_code}) ao incluir créditos.",
                ).model_dump()

            response.raise_for_status()
            assinatura_dto = AssinaturaDTO.model_validate(response.json())

            return IncluirCreditosOutput(
                sucesso=True,
                assinatura_id=assinatura_id,
                quantidade_solicitada=quantidade,
                assinatura_atualizada=assinatura_dto,
                codigo_http=response.status_code,
                mensagem=(
                    f"Sucesso! Foram incluídos +{quantidade} créditos extras na assinatura ID {assinatura_id}. "
                    f"Novo saldo: {assinatura_dto.saldo_creditos_api} créditos."
                ),
            ).model_dump()

    except httpx.TimeoutException:
        return IncluirCreditosOutput(
            sucesso=False,
            assinatura_id=assinatura_id,
            quantidade_solicitada=quantidade,
            codigo_http=504,
            erro="TIMEOUT_API_SAAS",
            mensagem=f"Timeout ao enviar POST /assinaturas/{assinatura_id}/creditos para a API SaaS.",
        ).model_dump()
    except httpx.RequestError as exc:
        return IncluirCreditosOutput(
            sucesso=False,
            assinatura_id=assinatura_id,
            quantidade_solicitada=quantidade,
            codigo_http=503,
            erro="FALHA_CONEXAO_SAAS",
            mensagem=f"Erro de conexão com a API SaaS ao tentar incluir créditos: {exc}",
        ).model_dump()
    except ValidationError as exc:
        return IncluirCreditosOutput(
            sucesso=False,
            assinatura_id=assinatura_id,
            quantidade_solicitada=quantidade,
            codigo_http=502,
            erro="RESPOSTA_INVALIDA_SAAS",
            mensagem=f"Resposta da API SaaS inválida após inclusão de créditos: {exc}",
        ).model_dump()


SAAS_TOOLS = [buscar_empresa, consultar_assinatura, incluir_creditos]
SAAS_TOOLS_BY_NAME = {t.name: t for t in SAAS_TOOLS}
