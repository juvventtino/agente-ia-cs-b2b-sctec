"""Configurações centralizadas e carregamento seguro de variáveis de ambiente."""

from functools import lru_cache
from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()


class AgentSettings(BaseSettings):
    """Configurações operacionais do Agente de CS B2B carregadas via .env."""

    # Configurações da API SaaS Base
    saas_api_base_url: str = Field(
        default="http://localhost:8002",
        description="URL base do serviço administrativo SaaS B2B",
    )
    saas_api_timeout_seconds: float = Field(
        default=10.0,
        gt=0,
        le=60.0,
        description="Timeout máximo em segundos para chamadas HTTP à API SaaS",
    )

    # Configurações de LLM
    llm_provider: str = Field(
        default="auto",
        description="Provedor de LLM: auto, openai, gemini, groq ou local",
    )
    llm_model: str = Field(
        default="gpt-4o-mini",
        description="Identificador do modelo de linguagem",
    )
    llm_temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Temperatura do modelo (0.0 recomendado para determinismo operacional)",
    )

    # Chaves de API (carregadas exclusivamente via ambiente / .env)
    openai_api_key: str = Field(default="", description="Chave de API da OpenAI")
    google_api_key: str = Field(default="", description="Chave de API do Google Gemini")
    groq_api_key: str = Field(default="", description="Chave de API da Groq")

    # Limites operacionais e regras de negócio
    max_creditos_por_operacao: int = Field(
        default=3000,
        gt=0,
        le=3000,
        description="Teto operacional máximo de créditos extras por solicitação",
    )
    agent_recursion_limit: int = Field(
        default=15,
        ge=5,
        le=30,
        description="Limite máximo de recursão do StateGraph no LangGraph",
    )
    agent_max_iterations: int = Field(
        default=6,
        ge=2,
        le=15,
        description="Número máximo de passos/iterações de raciocínio por execução",
    )

    # Servidor FastAPI do Agente
    agent_api_host: str = Field(default="0.0.0.0")
    agent_api_port: int = Field(default=8000, gt=0, le=65535)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )


@lru_cache
def get_settings() -> AgentSettings:
    """Retorna instância singleton das configurações do agente."""
    return AgentSettings()
