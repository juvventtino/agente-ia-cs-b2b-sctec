"""Utilitário para inicializar a API SaaS Base localmente na porta 8002 (com seed idêntico ao Docker).

Permite executar o backend SaaS oficial (`api-saas/app/main.py`) tanto via Docker Compose
(PostgreSQL) quanto localmente via SQLite quando o Docker Engine não estiver ativo na máquina.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
SAAS_DIR = ROOT_DIR / "api-saas"
DB_FILE = ROOT_DIR / "saas_local.db"


def inicializar_banco_saas(reset: bool = True) -> None:
    """Cria as tabelas e popula a massa de dados inicial idêntica à migration 001_init_and_seed.py."""
    os.environ["DATABASE_URL"] = f"sqlite:///{DB_FILE}"
    if str(SAAS_DIR) not in sys.path:
        sys.path.insert(0, str(SAAS_DIR))

    from app.database import Base, SessionLocal, engine
    from app import models

    engine.dispose()
    if reset:
        Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)

    with SessionLocal() as db:
        empresas = [
            models.Empresa(
                id=1,
                nome_fantasia="Logística Sul",
                cnpj="11.222.333/0001-44",
                dominio_corporativo="logisticasul.com.br",
            ),
            models.Empresa(
                id=2,
                nome_fantasia="TechFlow Soluções",
                cnpj="22.333.444/0001-55",
                dominio_corporativo="techflow.io",
            ),
            models.Empresa(
                id=3,
                nome_fantasia="Alpha Varejo Brasil",
                cnpj="33.444.555/0001-66",
                dominio_corporativo="alphavarejo.com.br",
            ),
            models.Empresa(
                id=4,
                nome_fantasia="Alpha Cloud Sistemas",
                cnpj="44.555.666/0001-77",
                dominio_corporativo="alphacloud.com.br",
            ),
        ]
        db.add_all(empresas)
        db.flush()

        assinaturas = [
            models.Assinatura(
                id=10,
                empresa_id=1,
                plano="STARTER",
                status="ATIVA",
                saldo_creditos_api=1200,
                limite_usuarios=10,
            ),
            models.Assinatura(
                id=11,
                empresa_id=2,
                plano="PRO",
                status="INATIVA",
                saldo_creditos_api=300,
                limite_usuarios=25,
            ),
            models.Assinatura(
                id=12,
                empresa_id=3,
                plano="STARTER",
                status="ATIVA",
                saldo_creditos_api=500,
                limite_usuarios=5,
            ),
            models.Assinatura(
                id=13,
                empresa_id=4,
                plano="ENTERPRISE",
                status="ATIVA",
                saldo_creditos_api=10000,
                limite_usuarios=100,
            ),
        ]
        db.add_all(assinaturas)
        db.flush()

        auditoria = models.AuditoriaCS(
            id=1,
            assinatura_id=10,
            acao="ATIVACAO_INICIAL",
            detalhes="Carga inicial de 1.200 créditos na contratação do plano STARTER.",
        )
        db.add(auditoria)
        db.commit()


if __name__ == "__main__":
    import uvicorn

    inicializar_banco_saas(reset=True)
    from app.main import app as saas_app

    print("Iniciando API SaaS Base em http://localhost:8002 (Swagger: http://localhost:8002/docs)...")
    uvicorn.run(saas_app, host="0.0.0.0", port=8002)
